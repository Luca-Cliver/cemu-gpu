import importlib.util
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from native_kv_client import (
    BUFFER_APPEND, BUFFER_APPEND_BATCH, BUFFER_DRAIN, BUFFER_READ, BUFFER_REGISTER,
    BUFFER_STATUS, INFO, READ, REGISTER, RELEASE_EXPERIMENT, VERSION, WRITE, coordinates,
)
from test_instattention_native_qtest import NativeQtest, ROOT, DATA, IOCQ, QEMU


CONFIG = ROOT / "tests/cemu/instattention/experiments/configs/native_csd_smoke.json"


def store_module(client):
    path = Path(__file__).parent / "cemu_flexgen/fdm_kvbuffer_store.py"
    spec = importlib.util.spec_from_file_location("fdm_store_under_test", path)
    module = importlib.util.module_from_spec(spec)
    binding = SimpleNamespace(CemuClient=client, MemoryRange=lambda *args: args, URING_DEPTH=64)
    with patch.dict(sys.modules, {"_cemu_client": binding}):
        spec.loader.exec_module(module)
    return module


def new_store(module, **kwargs):
    parameters = dict(
        layout=SimpleNamespace(head_dim=128, channels_per_page=8, page_bytes=4096,
                               dtype=SimpleNamespace(itemsize=2)),
        batches=1, layers=1, heads=2, max_tokens=32, microbatch_size=1,
        fdm_directory="/unused/fdm", meta_bytes=65536, data_bytes=2 * 1024 * 1024,
        input_bytes=128 * 1024,
    )
    with patch.dict(os.environ, CEMU_FDM_FRAGMENT_BYTES="131072"):
        store = module.FDM_KVbuffer(**(parameters | kwargs))
    store.session_id = 0x46444D01
    return store


class FdmBindingClientTest(unittest.TestCase):
    def test_async_binding_and_completion_polling(self):
        client = Mock()
        with patch.dict(os.environ, CEMU_FDM_IO_MODE="async", CEMU_IO_BACKEND="uring",
                        CEMU_FDM_MAX_INFLIGHT="3"):
            store = new_store(store_module(Mock(return_value=client)), input_slots=2).open()
        descriptor = client.bind_fdm_kv_buffer.call_args.args[0]
        self.assertEqual(len(descriptor), 120)
        self.assertEqual(struct.unpack_from("<I", descriptor, 4)[0], 4)
        self.assertEqual(struct.unpack_from("<4I3Q", descriptor, 80),
                         (2, 3, 2, 65536, 32, 0, 0))
        client.create_memory_ranges.assert_called_once_with(store.ranges, pinned=True)
        store.check_ready()
        client.poll_writes.assert_called_once()
        store.flush()
        client.drain_writes.assert_called_once()
        store.close()

    def test_async_configuration_does_not_silently_fall_back(self):
        for slots, backend, depth in ((2, "ioctl", "2"),
                                      (2, "uring", "1"), (2, "uring", "4097")):
            with self.subTest(slots=slots, backend=backend, depth=depth):
                with patch.dict(os.environ, CEMU_FDM_IO_MODE="async", CEMU_IO_BACKEND=backend,
                                CEMU_FDM_MAX_INFLIGHT=depth), self.assertRaises(ValueError):
                    new_store(store_module(Mock()), input_slots=slots)

    def test_async_completion_error_still_closes_client(self):
        client = Mock()
        with patch.dict(os.environ, CEMU_FDM_IO_MODE="async", CEMU_IO_BACKEND="uring"):
            store = new_store(store_module(Mock(return_value=client)), input_slots=2).open()
        client.release_memory_ranges.side_effect = RuntimeError("completion failed")
        client.memory_range_count = 0
        with self.assertRaisesRegex(RuntimeError, "completion failed"):
            store.close()
        client.close.assert_called_once()
        self.assertFalse(store.registered)
        self.assertIsNone(store._client)

    def test_tagged_binding_uses_pinned_mrs_and_versioned_descriptor(self):
        client = Mock()
        store = new_store(store_module(Mock(return_value=client)), input_slots=2).open()
        client.create_memory_ranges.assert_called_once_with(store.ranges, pinned=True)
        descriptor = client.bind_fdm_kv_buffer.call_args.args[0]
        self.assertEqual(len(descriptor), 120)
        self.assertEqual(struct.unpack_from("<I", descriptor, 4)[0], 4)
        self.assertEqual(struct.unpack_from("<2I", descriptor, 80), (2, 3))
        store.close()
        client.release_memory_ranges.assert_called_once()

    def test_tagged_binding_rejects_slot_count_and_input_pool_overflow(self):
        for count in (-1, 3, True, 1.5):
            with self.subTest(count=count), self.assertRaises(ValueError):
                new_store(store_module(Mock()), input_slots=count)
        with self.assertRaisesRegex(ValueError, "all FDM input slots"):
            new_store(store_module(Mock()), input_slots=2, data_bytes=128 * 1024)

    def test_tagged_registration_failure_closes_without_legacy_fallback(self):
        client = Mock()
        client.bind_fdm_kv_buffer.side_effect = OSError("unsupported registration")
        store = new_store(store_module(Mock(return_value=client)), input_slots=2)
        with self.assertRaisesRegex(OSError, "unsupported registration"):
            store.open()
        self.assertFalse(store.registered)
        client.bind_fdm_kv_buffer.assert_called_once()
        client.close.assert_called_once()

    def test_payload_contiguous_buffers_preserve_wire_bits_and_ownership(self):
        from phase_profiler import PhaseProfiler

        store = new_store(store_module(Mock()))
        for dtype in (np.float16, np.float32):
            word_type = np.uint16 if dtype == np.float16 else np.uint32
            words = np.array([0, 1, 0x8000, 0x7c00, 0x7e01, 0xffff,
                              0x7f800001, 0x80000000], dtype=np.uint32).astype(word_type)
            base = np.resize(words, 7 * 8 * 128).view(dtype).reshape(7, 8, 128)
            for keys in (base, base[:1], base[:, :1], base[:, ::2],
                         base[::-1, :, ::-1], np.asfortranarray(base)):
                values = keys.copy()
                expected = b"".join(array.transpose(1, 0, 2).tobytes()
                                    for array in (keys, values))
                for profiler in (None, PhaseProfiler(stack=True)):
                    with self.subTest(dtype=dtype, shape=keys.shape, strides=keys.strides,
                                      profiled=profiler is not None):
                        payload = store._pack_payload(keys, values, "prefill", profiler)
                        self.assertIsInstance(payload, bytes)
                        self.assertEqual(payload, expected)
                        values.fill(0)
                        self.assertEqual(payload, expected)
                        values[...] = keys

    def test_large_data_splits_files_without_changing_input_packets(self):
        from cemu_flexgen.sparf_group_layout import SparfGroupLayout

        packets = []
        for data_bytes in (3840 * 1024**2, 8 * 1024**3):
            client = Mock()
            module = store_module(Mock(return_value=client))
            store = new_store(module, data_bytes=data_bytes, max_tokens=64,
                              layout=SparfGroupLayout(128, 8, dtype=np.float16)).open()
            ranges = client.create_memory_ranges.call_args.args[0]
            self.assertEqual(sum(region[2] for region in ranges[1:]), data_bytes)
            self.assertTrue(all(region[1] == 0 and 0 < region[2] < 2**32 for region in ranges))
            self.assertEqual(len({region[0] for region in ranges}), len(ranges))
            self.assertEqual(len(ranges), 2 if data_bytes < 2**32 else 4)
            self.assertEqual(store.input_bytes, 128 * 1024)
            keys = np.ones((35, 2, 128), dtype=np.float16)
            store.append_batch(0, 0, keys, -keys)
            store.drain()
            packets.append([call.args for call in client.write_range.call_args_list])
            store.close()
        self.assertEqual(packets[0], packets[1])

    def test_packet_trace_preserves_wire_and_records_failure(self):
        from cemu_flexgen.sparf_group_layout import SparfGroupLayout

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "packets.jsonl"
            captured = []
            for destination in ("", str(path)):
                client = Mock()
                with patch.dict(os.environ, CEMU_PWRITE_PACKET_TRACE=destination):
                    store = new_store(store_module(Mock(return_value=client)),
                        layout=SparfGroupLayout(128, 8, dtype=np.float16)).open()
                keys = np.ones((2, 2, 128), dtype=np.float16)
                store.append_batch(0, 0, keys, -keys)
                store.drain()
                captured.append([call.args for call in client.write_range.call_args_list])
                store.close()
            self.assertEqual(captured[0], captured[1])
            records = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual([record["phase"] for record in records], ["prefill", "drain"])
            self.assertTrue(all(record["success"] for record in records))
            self.assertTrue(all(record["end_ns"] >= record["start_ns"] for record in records))
            with patch.dict(os.environ, CEMU_PWRITE_PACKET_TRACE=str(path)):
                store = new_store(store_module(Mock(return_value=client)),
                    layout=SparfGroupLayout(128, 8, dtype=np.float16)).open()
            client.write_range.side_effect = OSError("injected write failure")
            with self.assertRaisesRegex(OSError, "injected write failure"):
                store.append_batch(0, 0, keys, -keys)
            store.close()
            self.assertFalse(json.loads(path.read_text().splitlines()[-1])["success"])

    def test_profiled_packets_match_unprofiled_and_split_prefill_decode_drain(self):
        from phase_profiler import PhaseProfiler
        from cemu_flexgen.sparf_group_layout import SparfGroupLayout

        captured = []
        profiler = PhaseProfiler(stack=True)
        basic = PhaseProfiler()
        for active in (None, basic, profiler):
            client = Mock()
            client.write_range.side_effect = lambda *args, **kwargs: (None, dict(
                binding_prepare_wall=1, buffer_prepare_wall=2, io_wait_wall=3,
                buffer_finish_wall=0, binding_finish_wall=4, io_bytes=len(args[1]))) if kwargs else None
            store = new_store(store_module(Mock(return_value=client)),
                layout=SparfGroupLayout(128, 8, dtype=np.float16), max_tokens=64,
                profiler=active).open()
            keys = np.arange(35 * 4 * 128, dtype=np.float32).reshape(35, 4, 128).astype(np.float16)[:, ::2]
            store.append_batch(0, 0, keys, -keys)
            store.append_batch(0, 35, keys[:1], -keys[:1])
            store.drain()
            captured.append([call.args for call in client.write_range.call_args_list])
            store.close()
        self.assertEqual(captured[0], captured[1])
        self.assertEqual(captured[0], captured[2])
        self.assertEqual(basic.metadata_snapshot(), {})
        self.assertFalse(any("kv_payload_pack" in metric.name for metric in basic.snapshot()))
        metrics = {metric.name: metric for metric in profiler.snapshot()}
        header = store_module(Mock()).APPEND_HEADER
        phases = ["drain" if header.unpack_from(packet)[3] == 2 else
                  "decode" if header.unpack_from(packet)[13] == 35 else "prefill"
                  for _, packet, _ in captured[1]]
        for phase in ("prefill", "decode", "drain"):
            self.assertEqual(metrics[phase + ".fdm_write.io_wait_wall"].count, phases.count(phase))
        self.assertEqual(sum(metric.byte_count for name, metric in metrics.items()
                             if name.endswith(".io_wait_wall")), sum(len(packet) for _, packet, _ in captured[1]))
        for phase, tokens in (("prefill", 35), ("decode", 1)):
            children = [metrics[phase + ".kv_payload_pack." + name]
                        for name in ("k_copy_wall", "v_copy_wall", "join_wall")]
            self.assertEqual([metric.count for metric in children], [1, 1, 1])
            self.assertEqual([metric.byte_count for metric in children],
                             [tokens * 2 * 128 * 2, tokens * 2 * 128 * 2, tokens * 2 * 128 * 4])
            self.assertLessEqual(sum(metric.total_ns for metric in children),
                                 metrics[phase + ".kv_payload_pack_wall"].total_ns)
            layout = profiler.metadata_snapshot()[phase + ".kv_payload_layout"]["arrays"]["keys"]
            self.assertEqual(layout["shape"], [tokens, 2, 128])
            self.assertTrue(layout["c_contiguous"])
            self.assertEqual(layout["transposed_c_contiguous"], tokens == 1)

    def test_payload_breakdown_uses_four_clock_reads_and_keeps_first_layout(self):
        from phase_profiler import PhaseProfiler

        with patch.dict(os.environ, CEMU_PROFILE_INTERVALS="/tmp/unused-packing-intervals"):
            profiler = PhaseProfiler(stack=True)
        module = store_module(Mock())
        store = new_store(module)
        keys = np.arange(3 * 2 * 128, dtype=np.float16).reshape(3, 2, 128)
        values = -keys
        expected = b"".join(array.transpose(1, 0, 2).tobytes() for array in (keys, values))
        with patch.object(module.time, "perf_counter_ns", side_effect=[100, 120, 150, 190]) as clock:
            self.assertEqual(store._pack_payload(keys, values, "prefill", profiler), expected)
        self.assertEqual(clock.call_count, 4)
        metrics = {metric.name: metric.total_ns for metric in profiler.snapshot()}
        self.assertEqual(metrics, {"prefill.kv_payload_pack.k_copy_wall": 20,
                                  "prefill.kv_payload_pack.v_copy_wall": 30,
                                  "prefill.kv_payload_pack.join_wall": 40})
        self.assertEqual([(entry["start_ns"], entry["end_ns"]) for entry in profiler._intervals],
                         [(100, 120), (120, 150), (150, 190)])
        store._pack_payload(keys[:1], values[:1], "prefill", profiler)
        metadata = profiler.metadata_snapshot()["prefill.kv_payload_layout"]
        self.assertEqual(metadata["numpy_version"], np.__version__)
        self.assertEqual(metadata["arrays"]["keys"]["shape"], [3, 2, 128])
        self.assertEqual(metadata["arrays"]["keys"]["strides"], [512, 256, 2])
        self.assertEqual(metadata["arrays"]["keys"]["transposed_strides"], [256, 512, 2])
        with patch.object(module.time, "perf_counter_ns", side_effect=AssertionError("disabled clock")):
            self.assertEqual(store._pack_payload(keys, values, "prefill", None), expected)

    def test_layer_packet_coordinates_layout_and_terminal_drain(self):
        from cemu_flexgen.sparf_group_layout import SparfGroupLayout

        client = Mock()
        module = store_module(Mock(return_value=client))
        store = new_store(module, layout=SparfGroupLayout(128, 8, dtype=np.float16),
                          batches=4, layers=2, heads=3, max_tokens=96, microbatch_size=2,
                          input_bytes=None)
        store.open()
        keys = np.arange(35 * 6 * 128, dtype=np.float32).reshape(35, 6, 128).astype(np.float16)
        values = -keys
        first_stream = 12 + 6
        store.append_batch(first_stream, 0, keys, values)
        self.assertEqual(client.write_range.call_count, 1)
        reconstructed_k = np.zeros_like(keys)
        reconstructed_v = np.zeros_like(values)
        for sequence, call in enumerate(client.write_range.call_args_list, 1):
            index, packet, offset = call.args
            fields = module.APPEND_HEADER.unpack_from(packet)
            self.assertEqual((index, offset, fields[3], fields[6]), (1, 0, 1, sequence))
            self.assertEqual(fields[7], len(packet))
            self.assertEqual(len(packet) % 512, 0)
            self.assertLessEqual(len(packet), store.input_bytes)
            self.assertEqual(fields[1], 2)
            self.assertEqual(fields[15], 2)
            self.assertEqual(fields[10], 1)
            count, head_count = fields[14], fields[12]
            self.assertEqual(count, 35)
            head_count *= fields[15]
            column = (fields[9] - 2) * 3 + fields[11]
            payload = np.frombuffer(packet, np.float16, fields[8] // 2, 512).reshape(2, head_count, count, 128)
            start = fields[13]
            reconstructed_k[start:start + count, column:column + head_count] = payload[0].transpose(1, 0, 2)
            reconstructed_v[start:start + count, column:column + head_count] = payload[1].transpose(1, 0, 2)
            self.assertFalse(any(packet[88:512]))
            self.assertFalse(any(packet[512 + fields[8]:]))
        np.testing.assert_array_equal(reconstructed_k, keys)
        np.testing.assert_array_equal(reconstructed_v, values)
        store.append_batch(first_stream, 35, keys[:1], values[:1])
        self.assertEqual(client.write_range.call_count, 2)
        decoded = module.APPEND_HEADER.unpack_from(client.write_range.call_args.args[1])
        self.assertEqual((decoded[9], decoded[10], decoded[12], decoded[13], decoded[14], decoded[15]),
                         (2, 1, 3, 35, 1, 2))
        with self.assertRaises(ValueError):
            store.append_batch(first_stream, 0, keys, values)
        store.drain()
        header = module.APPEND_HEADER.unpack_from(client.write_range.call_args.args[1])
        self.assertEqual(header[3], 2)
        self.assertEqual(header[7], 512)
        self.assertTrue(all(value == 0 for value in header[8:]))
        count = client.write_range.call_count
        store.drain()
        self.assertEqual(client.write_range.call_count, count)
        with self.assertRaises(ValueError):
            store.append_batch(first_stream, 35, keys[:1], values[:1])
        store.close()
        client.release_memory_ranges.assert_called_once()
        client.execute.assert_not_called()

    def test_whole_layer_input_capacity_and_no_silent_split(self):
        from cemu_flexgen.sparf_group_layout import SparfGroupLayout

        client = Mock()
        module = store_module(Mock(return_value=client))
        store = new_store(module, layout=SparfGroupLayout(128, 8, dtype=np.float16),
                          batches=4, heads=40, max_tokens=1040, microbatch_size=4,
                          input_bytes=None, data_bytes=3840 * 1024**2)
        self.assertEqual(store.input_bytes, 512 + 2 * 4 * 40 * 1040 * 128 * 2)
        small = new_store(module, layout=SparfGroupLayout(128, 8, dtype=np.float16),
                          input_bytes=4608).open()
        with self.assertRaisesRegex(ValueError, "input capacity"):
            small.append_batch(0, 0, np.ones((16, 2, 128)), np.zeros((16, 2, 128)))
        client.write_range.assert_not_called()
        self.assertFalse(small._accepted)
        small.close()

    def test_layer_packet_rejects_cross_layer_range(self):
        from cemu_flexgen.sparf_group_layout import SparfGroupLayout

        client = Mock()
        store = new_store(store_module(Mock(return_value=client)),
            layout=SparfGroupLayout(128, 8, dtype=np.float16),
            batches=4, layers=2, microbatch_size=2).open()
        with self.assertRaisesRegex(ValueError, "layer/microbatch"):
            store.append_batch(2, 0, np.ones((1, 4, 128)), np.zeros((1, 4, 128)))
        client.write_range.assert_not_called()
        store.close()

    def test_failed_append_is_not_retried_or_accepted_and_delete_failure_is_visible(self):
        from cemu_flexgen.sparf_group_layout import SparfGroupLayout

        client = Mock()
        store = new_store(store_module(Mock(return_value=client)),
                          layout=SparfGroupLayout(128, 8, dtype=np.float16)).open()
        client.write_range.side_effect = OSError("write failed")
        with self.assertRaisesRegex(OSError, "write failed"):
            store.append_batch(0, 0, np.ones((1, 2, 128)), np.zeros((1, 2, 128)))
        self.assertFalse(store._accepted)
        with self.assertRaises(RuntimeError):
            store.append_batch(0, 0, np.ones((1, 2, 128)), np.zeros((1, 2, 128)))
        self.assertEqual(client.write_range.call_count, 1)
        client.release_memory_ranges.side_effect = RuntimeError("MRS still busy")
        with self.assertRaisesRegex(RuntimeError, "MRS still busy"):
            store.close()
        client.close.assert_not_called()
        self.assertIs(store._client, client)

    def test_open_loads_once_and_binds_without_execute(self):
        client = Mock()
        client.create_memory_ranges.return_value = 7
        module = store_module(Mock(return_value=client))
        store = new_store(module)
        self.assertIs(store.open(), store)
        self.assertIs(store.open(), store)
        self.assertEqual([call[0] for call in client.method_calls],
                         ["create_memory_ranges", "load_program", "activate_program",
                          "bind_fdm_kv_buffer"])
        client.load_program.assert_called_once_with(
            f"fdm_kv_{store.session_id:016x}", "./build/fdm_kv_aggregate.so", "fdm_kv_aggregate")
        client.execute.assert_not_called()
        wire = client.bind_fdm_kv_buffer.call_args.args[0]
        self.assertEqual(len(wire), 120)
        self.assertEqual(struct.unpack_from("<4I3Q4IQ4I", wire), (
            0x31424B46, 4, 1, 256, store.session_id, 1, 131072,
            1, 1, 2, 128, 32, 8, 2, 4096, 0,
        ))
        store.close()
        store.close()
        client.close.assert_called_once()
        self.assertFalse(store.registered)
        with self.assertRaises(RuntimeError):
            store.open()

    def test_failed_binding_releases_mrs_and_preserves_error(self):
        client = Mock()
        client.bind_fdm_kv_buffer.side_effect = RuntimeError("bind rejected")
        store = new_store(store_module(Mock(return_value=client)))
        with self.assertRaisesRegex(RuntimeError, "bind rejected"):
            store.open()
        client.close.assert_called_once()
        self.assertFalse(store.registered)
        self.assertIsNone(store._client)

    def test_invalid_capacity_and_dimensions_before_io(self):
        factory = Mock()
        module = store_module(factory)
        for parameters in (
            {"batches": 0}, {"heads": 2**32}, {"microbatch_size": 2},
            {"input_bytes": 513}, {"input_bytes": 512},
            {"input_bytes": 4 * 1024 * 1024}, {"data_bytes": 1025},
            {"nvm_namespace_id": 0}, {"batch_pages": False},
            {"meta_bytes": 2**32}, {"data_bytes": 2**40},
        ):
            with self.subTest(parameters=parameters), self.assertRaises(ValueError):
                new_store(module, **parameters)
        factory.assert_not_called()


@unittest.skipUnless(QEMU.exists(), "build qemu-system-x86_64 first")
class FdmBindingDeviceTest(unittest.TestCase):
    def setUp(self):
        self.completions = {}

    def collect_completions(self):
        while self.device.completion(1) is not None:
            entry = self.device.read(IOCQ + self.device.heads[1] * 16, 16)
            command_id = struct.unpack_from("<H", entry, 12)[0]
            self.assertNotIn(command_id, self.completions)
            self.completions[command_id] = self.device.wait(1)

    def wait_completion(self, command_id, step_ns=100000):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            self.collect_completions()
            if command_id in self.completions:
                return self.completions.pop(command_id)
            self.device.command(f"clock_step {step_ns}")
            time.sleep(0.001)
        self.fail(f"completion timeout cid={command_id}; {self.device.read_log()}")

    def assert_pending(self, command_id):
        self.collect_completions()
        self.assertNotIn(command_id, self.completions, self.device.read_log())

    def call(self, queue, opcode, fields, namespace=3, payload=None, rejected=False,
             expected_status=None, command2=0, command4=0):
        self.device.write(DATA, payload if payload is not None else bytes(4096))
        prp2 = self.payload_prp2(payload)
        self.device.submit(queue, opcode, fields, namespace=namespace, prp2=prp2,
                           command2=command2, command4=command4)
        status, result = (self.device.wait(0) if queue == 0 else
                          self.wait_completion(self.device.cid))
        if expected_status is not None:
            self.assertEqual(status, expected_status, self.device.read_log())
        elif rejected:
            self.assertNotEqual(status, 0)
        else:
            self.assertEqual(status, 0, self.device.read_log())
        return result

    def payload_prp2(self, payload):
        if payload is None or len(payload) <= 4096:
            return 0
        if len(payload) <= 8192:
            return DATA + 4096
        pages = (len(payload) + 4095) // 4096
        address = DATA + 128 * 1024
        self.device.write(address, struct.pack(f"<{pages - 1}Q",
                          *(DATA + page * 4096 for page in range(1, pages))))
        return address

    def create(self, descriptors=None):
        if descriptors is None:
            descriptors = ((2, 65536, 0), (2, 2 * 1024 * 1024, 65536))
        payload = b"".join(struct.pack("<IIQQQ", *descriptor, 0, 0)
                           for descriptor in descriptors)
        return self.call(0, 0x21, (0, len(descriptors), 0, 0, 0, 0), payload=payload)

    def bind(self, rsid, wire=None, rejected=False, program=0):
        self.call(0, 0x21, (2 | (rsid << 16), 80, program, 0, 0, 0),
                  payload=self.wire if wire is None else wire, rejected=rejected)

    def delete(self, rsid):
        self.call(0, 0x21, (1 | (rsid << 16), 0, 0, 0, 0, 0))

    def read_memory(self, offset, length=512):
        self.call(1, 2, (offset, 0, length, 0, 0, 0), namespace=2)
        return self.device.read(DATA, length)

    def load_aggregate(self, directory):
        library = Path(directory) / "aggregate.so"
        subprocess.run([
            "cc", "-std=c11", "-shared", "-fPIC", "-O2", "-Wall", "-Wextra", "-Werror",
            str(ROOT / "tests/cemu/kernel/fdm_kv_aggregate.c"),
            str(ROOT / "hw/femu/fdm_kv_layout.c"),
            str(ROOT / "hw/femu/fdm_kv_fragment.c"), "-o", str(library),
        ], check=True, timeout=60)
        payload = str(library).encode() + b"\0fdm_kv_aggregate\0"
        self.call(1, 0x22, (1 | (2 << 16), len(payload), 0, 0, len(payload), 0),
                  payload=payload)
        self.call(0, 0x23, (1 | (1 << 16), 0, 0, 0, 0, 0))

    @staticmethod
    @staticmethod
    def element(head, token, dimension, value=False):
        return ((head + 1) * 1024 + token * 17 + dimension + (32768 if value else 0)) % 65536

    def kv_packet(self, store, request_id, first, count):
        payload = b"".join(struct.pack("<H", self.element(head, token, dimension, value))
                           for value in (False, True) for head in range(store.heads)
                           for token in range(first, first + count) for dimension in range(128))
        header = struct.pack("<4I5Q4IQ2I", 0x31564B46, 1, 512, 1,
                             store.session_id, 1, request_id, 512 + len(payload), len(payload),
                             0, 0, 0, store.heads, first, count, 0)
        return header.ljust(512, b"\0") + payload

    def writer_directory(self, prefix):
        directory = tempfile.TemporaryDirectory(prefix=prefix)
        self.addCleanup(directory.cleanup)
        return directory.name

    def snapshot(self, frozen=False, meta_base=None):
        address = DATA + 256 * 1024
        prp_list = DATA + 384 * 1024
        length = 65536
        self.device.write(address, b"\xff" * length)
        self.device.write(prp_list, struct.pack("<15Q", *(
            address + page * 4096 for page in range(1, 16))))
        self.device.submit(1, 2, (0, 0, length, 0, 0, 0), namespace=2,
                           prp1=address, prp2=prp_list)
        command_id = self.device.cid
        if frozen:
            deadline = time.monotonic() + 5
            while self.device.read(address + length - 4, 4) == b"\xff" * 4:
                self.assertLess(time.monotonic(), deadline, self.device.read_log())
                time.sleep(0.001)
        else:
            self.assertEqual(self.wait_completion(command_id), (0, length))
        memory = self.device.read(address, length)
        self.assertEqual(struct.unpack_from("<2I", memory), (5, 392))
        base = meta_base if meta_base is not None else struct.unpack_from("<Q", memory, 352)[0] - 392
        head_offset, page_offset, block_offset, hash_offset, writeback_offset = (
            pointer - base for pointer in struct.unpack_from("<5Q", memory, 200))
        pool_pages, free_page, free_pages, hash_size, domains, channels, block_pages = \
            struct.unpack_from("<7I", memory, 148)
        head_count = struct.unpack_from("<Q", memory, 88)[0]
        capacity = struct.unpack_from("<I", memory, 140)[0]
        stats = SimpleNamespace(**dict(zip((
            "append_commands", "appended_head_tokens", "staged_pages", "write_bytes",
            "read_bytes", "write_batches", "write_blocks", "partial_blocks",
            "inflight_blocks", "peak_inflight_blocks", "pending_ready_ns",
        ), struct.unpack_from("<11Q", memory, 264))))
        initialized, draining, sealed, failed, leases = struct.unpack_from("<5I", memory, 176)
        return SimpleNamespace(
            memory=memory, pool_pages=pool_pages, free_page=free_page, free_pages=free_pages,
            channels=channels, block_pages=block_pages, stats=stats,
            initialized=initialized, draining=draining, sealed=sealed, failed=failed, leases=leases,
            heads=[struct.unpack_from("<4Q2I", memory, head_offset + index * 40)
                   for index in range(head_count)],
            pages=[struct.unpack_from("<Q4IQ6I", memory, page_offset + index * 56)
                   for index in range(pool_pages + 1)],
            blocks=[struct.unpack_from("<4I", memory, block_offset + index * 16)
                    for index in range(domains)],
            hashes=struct.unpack_from(f"<{hash_size}I", memory, hash_offset),
            writebacks=[struct.unpack_from("<Q4I", memory, writeback_offset + index * 24)
                        for index in range(1, capacity + 1)],
            data_offset=65536 + struct.unpack_from("<Q", memory, 256)[0] -
                        struct.unpack_from("<Q", memory, 240)[0],
        )

    def await_snapshot(self, predicate):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            current = self.snapshot()
            self.assertEqual(current.failed, 0, self.device.read_log())
            if predicate(current):
                return current
            time.sleep(0.001)
        self.fail(f"writer state timeout: {vars(current.stats)}; {self.device.read_log()}")

    def verify_resident(self, snapshot):
        resident = set()
        for slot, first in enumerate(snapshot.hashes):
            while first:
                self.assertLessEqual(first, snapshot.pool_pages)
                self.assertNotIn(first, resident)
                resident.add(first)
                page = snapshot.pages[first]
                hashed = (page[0] * 0x9E3779B97F4A7C15) & (2**64 - 1)
                self.assertEqual((hashed ^ (hashed >> 32)) & (len(snapshot.hashes) - 1), slot)
                self.assertGreater(page[8], 0)
                first = page[10]
        free = set()
        first = snapshot.free_page
        while first:
            self.assertLessEqual(first, snapshot.pool_pages)
            self.assertNotIn(first, resident | free)
            free.add(first)
            first = snapshot.pages[first][9]
        self.assertEqual(len(free), snapshot.free_pages)
        dirty = sum(snapshot.pages[index][11] != 2 for index in resident)
        self.assertEqual(dirty, snapshot.stats.staged_pages)
        self.assertEqual(resident | free, set(range(1, snapshot.pool_pages + 1)))
        inflight = set()
        active = [entry for entry in snapshot.writebacks if entry[4]]
        self.assertEqual(len(active), snapshot.stats.inflight_blocks)
        for deadline, first, count, _, _ in active:
            self.assertGreater(deadline, 0)
            for position in range(count):
                self.assertIn(first, resident)
                self.assertNotIn(first, inflight)
                inflight.add(first)
                self.assertEqual(snapshot.pages[first][11], 1)
                first = snapshot.pages[first][9]
            self.assertEqual(first, 0)
        return resident, inflight

    def expected_page(self, head, kind, token, channel, valid):
        capacity = 256 if kind == 1 else 16
        expected = bytearray(4096)
        for position in range(valid):
            for dimension in range(8 if kind == 1 else 128):
                target = dimension * capacity + position if kind == 1 else position * 128 + dimension
                value = self.element(head, token + position,
                                     channel + dimension if kind == 1 else dimension, kind == 2)
                struct.pack_into("<H", expected, 2 * target, value)
        return expected

    def verify_flash(self, store, tokens):
        for head in range(store.heads):
            for kind in (0, 1, 2):
                capacity = 256 if kind == 1 else 16
                for token in range(0, tokens, capacity):
                    for channel in (range(0, 128, 8) if kind == 1 else (0,)):
                        valid = min(capacity, tokens - token)
                        with self.subTest(head=head, kind=kind, token=token, channel=channel):
                            self.call(1, READ, coordinates(store.session_id, head=head, kind=kind,
                                      token=token + valid - 1, channel=channel), namespace=1)
                            self.assertEqual(self.device.read(DATA, 4096),
                                             self.expected_page(head, kind, token, channel, valid))

    def start_fragment_writer(self, directory, window=32):
        with patch.dict(os.environ, {"CEMU_FDM_AGGREGATE_MODE": "poll",
                                     "CEMU_FDM_ASYNC_AGGREGATE": "1"}):
            self.device = NativeQtest(directory, CONFIG,
                                      cuda=os.environ.get("CEMU_NATIVE_QTEST_CUDA") == "1")
        self.addCleanup(self.device.close)
        self.load_aggregate(directory)
        store = new_store(store_module(Mock()), input_slots=2)
        wire = bytearray(store._binding_descriptor())
        struct.pack_into("<2I3Q", wire, 88, 2, 32, window, 0, 0)
        rsid = self.create()
        self.call(0, 0x21, (2 | (rsid << 16), len(wire), 1, 0, 0, 0), payload=wire)
        return store, rsid

    def test_fragment_public_bind_prp_consume_and_reset(self):
        for completion in (1, 2):
            with self.subTest(completion=completion):
                self.completions = {}
                directory = Path(self.writer_directory("fdm-fragment-public-"))
                with patch.dict(os.environ, {"CEMU_FDM_AGGREGATE_MODE": "poll",
                                             "CEMU_FDM_ASYNC_AGGREGATE": "1",
                                             "CEMU_FDM_SLOT_TRACE": str(directory / "slots.jsonl")}):
                    self.device = NativeQtest(directory, CONFIG)
                self.addCleanup(self.device.close)
                self.load_aggregate(directory)
                store = new_store(store_module(Mock()), input_slots=2)
                wire = bytearray(store._binding_descriptor())
                struct.pack_into("<I", wire, 4, 4)
                struct.pack_into("<I", wire, 84, 3)
                struct.pack_into("<2I3Q", wire, 88, completion, 32, 32, 0, 0)
                rsid = self.create()
                for offset, value in ((88, 0), (92, 1), (96, 0), (104, 1)):
                    invalid = bytearray(wire)
                    struct.pack_into("<I", invalid, offset, value)
                    self.call(0, 0x21, (2 | (rsid << 16), len(invalid), 1, 0, 0, 0),
                              payload=invalid, rejected=True)
                self.call(0, 0x21, (2 | (rsid << 16), len(wire), 1, 0, 0, 0), payload=wire)
                snapshot = self.snapshot()
                self.assertEqual(snapshot.failed, 0)
                payload = self.kv_packet(store, 1, 0, 16)[512:]
                pending = []
                # 倒序发送 V/K 片段；每条命令只有标准地址/长度/PRP，没有包标签。
                for ordinal, offset in enumerate(reversed(range(0, len(payload), 2048))):
                    data = payload[offset:offset + 2048]
                    header = struct.pack("<4I6Q8I", 0x31464b46, 1, 512, 1,
                        store.session_id, 1, len(payload), offset, len(data), 0,
                        0, 0, 0, store.heads, 16, 1, 128, 2).ljust(512, b"\0")
                    address = 4 * 1024 * 1024 + ordinal * 8192
                    self.device.write(address + 3584, header)
                    self.device.write(address + 4096, data)
                    length = 512 + len(data)
                    self.device.submit(1, 5, (65536, 0, length, 0, 0, 0), namespace=2,
                        prp1=address + 3584, prp2=address + 4096)
                    pending.append((self.device.cid, length))
                for command, length in pending:
                    self.assertEqual(self.wait_completion(command), (0, length), self.device.read_log())
                snapshot = self.await_snapshot(lambda state: all(head[0] == 16 for head in state.heads))
                self.assertEqual(snapshot.stats.append_commands, len(pending))
                self.assertEqual(snapshot.stats.appended_head_tokens, 32)
                self.verify_resident(snapshot)
                self.fragment_drain(store)
                drained = self.snapshot()
                self.assertEqual((drained.sealed, drained.failed), (1, 0))
                self.assertEqual((drained.stats.staged_pages, drained.stats.inflight_blocks), (0, 0))
                clean, _ = self.verify_resident(drained)
                self.assertTrue(clean)
                self.assertTrue(all(drained.pages[index][11] == 2 for index in clean))
                self.assertTrue(all(head[:4] == (16, 16, 16, 16) for head in drained.heads))
                self.delete(rsid)
                self.verify_flash(store, 16)
                analyzer = ROOT / "tests/cemu/instattention/experiments/analyze_fdm_fragments.py"
                subprocess.run([sys.executable, str(analyzer), str(directory / "slots.jsonl"),
                                "--output", str(directory / "slots-summary.json"), "--require-complete"],
                               check=True, stdout=subprocess.DEVNULL)
                report = json.loads((directory / "slots-summary.json").read_text())
                self.assertEqual(report["append_commands"], len(pending))
                self.assertEqual(report["drain_commands"], 1)
                self.device.initialize()
                self.completions.clear()
                self.assertIsNone(self.device.completion(1))
                self.create()

    def fragment_drain(self, store, rejected=False):
        header = struct.pack("<4I2Q", 0x31464b46, 1, 512, 2,
                             store.session_id, store.generation).ljust(512, b"\0")
        return self.call(1, 5, (65536, 0, 512, 0, 0, 0), namespace=2,
                         payload=header, rejected=rejected)

    def test_release_three_rounds_without_controller_reset(self):
        directory = self.writer_directory("fdm-repeat-")
        self.device = NativeQtest(directory, CONFIG, placement="balanced")
        self.addCleanup(self.device.close)
        self.load_aggregate(directory)

        def release(session, *, reject=False):
            self.device.submit(1, RELEASE_EXPERIMENT,
                (VERSION, session & 0xffffffff, session >> 32, 1, 0, 0), namespace=1, prp1=0)
            status, _ = self.wait_completion(self.device.cid)
            self.assertEqual(bool(status), reject, self.device.read_log())

        def counters():
            self.call(1, INFO, (VERSION, 0, 0, 0, 0, 0), namespace=1)
            return struct.unpack_from("<4Q", self.device.read(DATA, 4096), 40)

        for ordinal, policy in enumerate((1, 2, 1)):
            store = new_store(store_module(Mock()), input_slots=2)
            store.session_id += ordinal << 32
            wire = bytearray(store._binding_descriptor())
            struct.pack_into("<2I3Q", wire, 88, policy, 32, 32, 0, 0)
            rsid = self.create()
            self.call(0, 0x21, (2 | (rsid << 16), len(wire), 1, 0, 0, 0), payload=wire)
            payload = self.kv_packet(store, 1, 0, 1)[512:]
            header = struct.pack("<4I6Q8I", 0x31464b46, 1, 512, 1, store.session_id,
                1, len(payload), 0, len(payload), 0, 0, 0, 0, store.heads, 1, 1, 128, 2)
            fragment = header.ljust(512, b"\0") + payload
            self.call(1, 5, (65536, 0, len(fragment), 0, 0, 0), namespace=2, payload=fragment)
            self.fragment_drain(store)
            release(store.session_id, reject=True)
            self.delete(rsid)
            release(store.session_id + 1, reject=True)
            self.assertGreater(counters()[1], 0)
            if ordinal == 0:
                self.verify_flash(store, 1)
            release(store.session_id)
            self.assertEqual(counters(), (0, 0, 0, 0))
            if ordinal == 0:
                self.call(1, READ, coordinates(store.session_id), namespace=1, rejected=True)
            release(store.session_id, reject=True)

    def test_fragment_drain_rejects_unpaired_kv(self):
        directory = self.writer_directory("fdm-fragment-hole-")
        store, rsid = self.start_fragment_writer(directory)
        payload = self.kv_packet(store, 1, 0, 1)[512:]
        half = len(payload) // 2
        header = struct.pack("<4I6Q8I", 0x31464b46, 1, 512, 1,
            store.session_id, store.generation, len(payload), 0, half, 0,
            0, 0, 0, store.heads, 1, 1, 128, 2).ljust(512, b"\0")
        self.call(1, 5, (65536, 0, half + 512, 0, 0, 0), namespace=2,
                  payload=header + payload[:half])
        self.fragment_drain(store, rejected=True)
        self.assertEqual(self.snapshot().failed, 1)
        self.delete(rsid)
        self.device.submit(1, RELEASE_EXPERIMENT, (VERSION, store.session_id, 0, 1, 0, 0),
                           namespace=1, prp1=0)
        self.assertNotEqual(self.wait_completion(self.device.cid)[0], 0)

    def test_fragment_exec_before_kv_q_mean_and_generation_reuse(self):
        self.run_fragment_attention()

    def test_deferred_channel_exec_uses_token_tail(self):
        with patch.dict(os.environ, CEMU_FDM_DEFER_CHANNEL_K="1"):
            self.run_fragment_attention()
        self.assertRegex(self.device.read_log(), r"deferred channel K: pages=2, fallback_bytes=[1-9]\d*")

    def test_fragment_reset_while_attention_waits_for_q(self):
        self.run_fragment_attention(reset=True)

    def run_fragment_attention(self, reset=False):
        from cemu_flexgen.kv_layout import KvLayoutConfig, SparfKvCacheLayout
        from cemu_flexgen.sparf_workflow_abi import SPARF_WORKFLOW_COMMAND

        directory = self.writer_directory("fdm-async-exec-")
        timeline = Path(directory) / "attention.jsonl"
        with patch.dict(os.environ, {"CEMU_SPARF_AUTONOMOUS_TIMELINE": str(timeline)}):
            store, rsid = self.start_fragment_writer(directory)
        cuda = os.environ.get("CEMU_NATIVE_QTEST_CUDA") == "1"
        kernel = ROOT / "tests/cemu/build/sparf_attention_devptr.so" if cuda else Path(directory) / "attention.so"
        if not cuda:
            subprocess.run(["c++", "-shared", "-fPIC", "-O2", "-std=c++17",
                str(ROOT / "tests/cemu/kernel/sparf_attention.cc"), "-o", str(kernel)], check=True)
        program = str(kernel).encode() + b"\0sparf_attention\0"
        self.call(1, 0x22, (2 | (2 << 16) | (int(cuda) << 29), len(program), 0, 0, len(program), 0), payload=program)
        self.call(0, 0x23, (2 | (1 << 16), 0, 0, 0, 0, 0))
        offsets = [4 * 1024**2 + index * 4096 for index in range(11)]
        attention = self.create([(2, 4096, offset) for offset in offsets])
        self.device.submit(0, 0x21, (3 | (attention << 16), 0, 0, 0, 0, 0), namespace=3, prp1=0)
        self.assertEqual(self.device.wait(0)[0], 0)
        store.registered = True
        layout = SparfKvCacheLayout(KvLayoutConfig(1, 32, 1, 2, 128, np.float16))
        metadata = store.pack_workflow(layout, 0, 2, 2, 1, 1, 0,
            approximate_runtime_ns=1000, exact_qk_runtime_ns=1000, pv_runtime_ns=1000)

        other_offsets = [offset + 65536 for offset in offsets]
        other_attention = self.create([(2, 4096, offset) for offset in other_offsets])
        self.device.submit(0, 0x21, (3 | (other_attention << 16), 0, 0, 0, 0, 0), namespace=3, prp1=0)
        self.assertEqual(self.device.wait(0)[0], 0)
        slots = ((attention, offsets), (other_attention, other_offsets))
        for iteration, (generation, (attention, offsets)) in enumerate(
                (generation, slot) for generation in (1, 2) for slot in slots):
            self.device.write(DATA, metadata)
            self.device.submit(1, 1, (SPARF_WORKFLOW_COMMAND & 0xffffffff,
                SPARF_WORKFLOW_COMMAND >> 32, generation, 0, 0, 0), namespace=3,
                command2=2 | (attention << 16), command4=len(metadata))
            execute = self.device.cid
            self.device.command("clock_step 1000000")
            time.sleep(0.02)
            self.assert_pending(execute)
            self.assertEqual(self.snapshot().leases, 0)  # 等 Q 时只固定 binding，不取 KV 读租约。
            if iteration == 0:
                self.call(0, 0x21, (1 | (rsid << 16), 0, 0, 0, 0, 0), rejected=True)
            if reset:
                self.device.initialize()
                self.completions.clear()
                self.assertIsNone(self.device.completion(1))
                for selected, _ in slots:
                    self.call(0, 0x21, (1 | (selected << 16), 0, 0, 0, 0, 0))
                return
            for role in (0, 4):
                values = np.full((1, 2, 128), generation if role == 4 else 0, np.float16)
                wire = (struct.pack("<IIQQII", 0x31494146, 1, generation, values.nbytes, role, 0)
                        .ljust(512, b"\0") + values.tobytes()).ljust(4096, b"\0")
                # 首片最后到；旧代次 MR 内容不能让 EXEC 提前通过。
                for start in reversed(range(0, 4096, 512)):
                    self.call(1, 5, (offsets[role] + start, 0, 512, 0, 0, 0),
                              namespace=2, payload=wire[start:start + 512])
                if role == 0:
                    self.device.command("clock_step 10000000")
                    time.sleep(0.02)
                    self.assert_pending(execute)
            if iteration == 0:
                self.await_snapshot(lambda snapshot: snapshot.leases == 1)
                self.assert_pending(execute)  # Q/mean 已到，KV 未到，父命令不能完成。
                tokens = 3
                keys = np.zeros((tokens, 2, 128), dtype=np.float16)
                values = np.ones_like(keys)
                values[2] = 100  # accepted 跳过目标 2，第三个 token 不能参与前缀计算。
                payload = keys.transpose(1, 0, 2).tobytes() + values.transpose(1, 0, 2).tobytes()
                kind_bytes = keys.nbytes
                for offset in (kind_bytes, 0):
                    header = struct.pack("<4I6Q8I", 0x31464b46, 1, 512, 1,
                        store.session_id, store.generation, len(payload), offset, kind_bytes, 0,
                        0, 0, 0, 2, tokens, 1, 128, 2).ljust(512, b"\0")
                    self.call(1, 5, (65536, 0, 512 + kind_bytes, 0, 0, 0), namespace=2,
                              payload=header + payload[offset:offset + kind_bytes])

            self.assertEqual(self.wait_completion(execute), (0, 256))
            self.call(1, 2, (offsets[9], 0, 512, 0, 0, 0), namespace=2)
            output = np.frombuffer(self.device.read(DATA, 512), np.float16)
            np.testing.assert_allclose(output, (1 + generation) / 2, atol=0.002, rtol=0)
        # 代次 3 不能接受旧代次 2；错误必须停止该 MRS，而不是读旧 Q。
        stale = struct.pack("<IIQQII", 0x31494146, 1, 2, 512, 0, 0).ljust(4096, b"\0")
        self.call(1, 5, (offsets[0], 0, 4096, 0, 0, 0), namespace=2, payload=stale, rejected=True)
        complete = [row for row in map(json.loads, timeline.read_text().splitlines())
                    if row["event"] == "complete"]
        self.assertEqual(len(complete), 4)
        self.assertTrue(complete[0]["waited_kv"])
        for row in complete:
            self.assertLessEqual(row["kv_prefix_to_ready_ns"], row["kv_wait_virtual_ns"])
            self.assertLessEqual(row["kv_lock_aggregate_ns"] + row["kv_lock_writeback_ns"],
                                 row["kv_lock_virtual_ns"])
        for attention, _ in slots:
            self.call(0, 0x21, (1 | (attention << 16), 0, 0, 0, 0, 0))
        self.fragment_drain(store)
        self.assertEqual(self.snapshot().sealed, 1)
        self.delete(rsid)

if __name__ == "__main__":
    unittest.main()
