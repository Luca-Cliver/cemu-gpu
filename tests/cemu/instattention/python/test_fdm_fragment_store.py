import importlib.util
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

import numpy as np


PYTHON = Path(__file__).resolve().parent
SCRIPTS = PYTHON.parents[3] / "femu-scripts"


def load_store(client):
    spec = importlib.util.spec_from_file_location(
        "fragment_store_under_test", PYTHON / "cemu_flexgen/fdm_kvbuffer_store.py")
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"_cemu_client": SimpleNamespace(
            CemuClient=Mock(return_value=client), MemoryRange=lambda *args: args)}):
        spec.loader.exec_module(module)
    return module


class FragmentStoreTest(unittest.TestCase):
    def setUp(self):
        environment = {name: value for name, value in os.environ.items()
                       if not name.startswith("CEMU_")}
        environment.update(CEMU_FDM_KV_PROTOCOL="fragment", CEMU_FDM_IO_MODE="sync")
        patcher = patch.dict(os.environ, environment, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.client = Mock()
        self.module = load_store(self.client)

    def store(self, **kwargs):
        parameters = dict(
            layout=SimpleNamespace(head_dim=128, channels_per_page=8,
                                   page_bytes=4096, dtype=np.dtype(np.float16)),
            batches=1, layers=1, heads=2, max_tokens=32, microbatch_size=1,
            fdm_directory="/unused/fragment", meta_bytes=65536,
            data_bytes=4 * 1024**2, input_bytes=None)
        return self.module.FDM_KVbuffer(**(parameters | kwargs))

    def test_v4_descriptor_sync_async_and_bind_kwargs(self):
        for mode, completion, depth in (("sync", 1, 1), ("async", 2, 3)):
            for slots in (0, 1, 2):
                with self.subTest(mode=mode, slots=slots), patch.dict(
                        os.environ, CEMU_FDM_IO_MODE=mode, CEMU_IO_BACKEND="uring",
                        CEMU_FDM_MAX_INFLIGHT="3"):
                    self.client.reset_mock()
                    store = self.store(input_slots=slots).open()
                    descriptor = store._binding_descriptor()
                    self.assertEqual(len(descriptor), 120)
                    self.assertEqual(self.module.BIND_DESCRIPTOR.unpack_from(descriptor), (
                        self.module.BIND_MAGIC, 4, 1, 256,
                        store.session_id, 1, 1310720, 1, 1, 2, 128, 32, 8, 2, 4096, 0))
                    self.assertEqual(struct.unpack_from("<2I", descriptor, 80), (slots or 2, 3))
                    self.assertEqual(struct.unpack_from("<2I3Q", descriptor, 88),
                                     (completion, 65536, 32, 0, 0))
                    self.client.bind_fdm_kv_buffer.assert_called_once_with(
                        descriptor, write_bytes=store.input_bytes, max_inflight=depth)
                    self.client.create_memory_ranges.assert_called_once_with(store.ranges, pinned=True)
                    store.check_ready()
                    self.assertEqual(self.client.poll_writes.call_count, int(mode == "async"))
                    store.flush()
                    self.assertEqual(self.client.drain_writes.call_count, int(mode == "async"))
                    store.close()

    def test_legacy_default_keeps_versions_and_positional_bind(self):
        del os.environ["CEMU_FDM_KV_PROTOCOL"]
        os.environ["CEMU_FDM_FRAGMENT_BYTES"] = "invalid-ignored-by-legacy"
        for slots, mode, version, size in ((0, "sync", 1, 80), (1, "sync", 2, 88),
                                           (2, "sync", 2, 88), (2, "async", 3, 120)):
            with self.subTest(slots=slots, mode=mode), patch.dict(
                    os.environ, CEMU_FDM_IO_MODE=mode, CEMU_IO_BACKEND="uring"):
                self.client.reset_mock()
                store = self.store(input_slots=slots).open()
                descriptor = store._binding_descriptor()
                self.assertEqual((len(descriptor), struct.unpack_from("<I", descriptor, 4)[0]),
                                 (size, version))
                self.assertEqual(struct.unpack_from("<Q", descriptor, 32)[0], store.input_bytes)
                self.assertEqual(store.protocol, "legacy")
                self.client.bind_fdm_kv_buffer.assert_called_once_with(descriptor)
                store.close()

    def test_fragment_bind_failure_does_not_fall_back(self):
        self.client.bind_fdm_kv_buffer.side_effect = RuntimeError("unsupported v4")
        store = self.store()
        with self.assertRaisesRegex(RuntimeError, "unsupported v4"):
            store.open()
        self.client.bind_fdm_kv_buffer.assert_called_once()
        self.client.close.assert_called_once()
        self.assertFalse(store.registered)

    def test_application_packet_larger_than_slot_and_terminal_drain(self):
        with patch.dict(os.environ, CEMU_FDM_FRAGMENT_BYTES="4608"):
            store = self.store(input_bytes=None, data_bytes=128 * 1024).open()
        self.assertEqual(store.input_bytes, 128 * 1024)
        self.assertEqual(store.slot_bytes * store.input_slots, 9216)
        keys = np.ones((32, 2, 128), dtype=np.float16)
        store.append_batch(0, 0, keys, -keys)
        self.client.write_range.assert_called_once()
        packet = self.client.write_range.call_args.args[1]
        self.assertGreater(len(packet), store.slot_bytes)
        self.assertEqual(len(packet), 512 + 2 * keys.nbytes)
        store.drain()
        drain = self.client.write_range.call_args.args[1]
        self.assertEqual(len(drain), 512)
        self.assertEqual(self.module.APPEND_HEADER.unpack_from(drain)[3], 2)
        store.drain()
        self.assertEqual(self.client.write_range.call_count, 2)
        with self.assertRaises(ValueError):
            store.append_batch(0, 32, keys[:1], -keys[:1])
        store.close()

    def test_default_application_capacity_still_uses_full_layer(self):
        store = self.store(batches=4, microbatch_size=4, heads=40, max_tokens=1040,
                           data_bytes=128 * 1024**2)
        self.assertEqual(store.input_bytes, 512 + 2 * 4 * 40 * 1040 * 128 * 2)
        self.assertEqual(store.slot_bytes, 1310720)

    def test_original_write_and_fragment_pool_each_must_fit_mr1(self):
        with patch.dict(os.environ, CEMU_FDM_FRAGMENT_BYTES="4608"):
            with self.assertRaisesRegex(ValueError, "within MR1"):
                self.store(data_bytes=65536, input_bytes=128 * 1024)
            with patch.object(self.module, "DATA_MR_BYTES", 65536):
                with self.assertRaisesRegex(ValueError, "within MR1"):
                    self.store(data_bytes=131072, input_bytes=131072, input_slots=1)

    def test_invalid_configuration_and_pool_overflow(self):
        for value in ("0", "4096", "4609", "-512", "1.5", "garbage"):
            with self.subTest(value=value), patch.dict(os.environ, CEMU_FDM_FRAGMENT_BYTES=value):
                with self.assertRaises(ValueError):
                    self.store()
        with self.assertRaisesRegex(ValueError, "all FDM input slots"):
            self.store(data_bytes=2 * 1024**2)
        with patch.dict(os.environ, CEMU_FDM_FRAGMENT_BYTES=str(self.module.DATA_MR_BYTES)):
            with self.assertRaisesRegex(ValueError, "all FDM input slots"):
                self.store(data_bytes=2 * self.module.DATA_MR_BYTES)
        for name, value in (("CEMU_FDM_KV_PROTOCOL", "third"), ("CEMU_FDM_IO_MODE", "fragment")):
            with patch.dict(os.environ, {name: value}), self.assertRaises(ValueError):
                self.store()
        with patch.dict(os.environ, CEMU_FDM_IO_MODE="async", CEMU_IO_BACKEND="ioctl"):
            with self.assertRaisesRegex(ValueError, "uring"):
                self.store()

    def test_application_capacity_remains_enforced(self):
        store = self.store(input_bytes=4608).open()
        keys = np.ones((16, 2, 128), dtype=np.float16)
        with self.assertRaisesRegex(ValueError, "input capacity"):
            store.append_batch(0, 0, keys, keys)
        self.client.write_range.assert_not_called()
        store.close()

    def test_statistics_separate_fragment_counts_and_use_slot_bitmap(self):
        for mode in ("sync", "async"):
            for protocol in ("fragment", "legacy"):
                with self.subTest(mode=mode, protocol=protocol), patch.dict(
                        os.environ, CEMU_FDM_IO_MODE=mode, CEMU_IO_BACKEND="uring",
                        CEMU_FDM_KV_PROTOCOL=protocol):
                    store = self.store(input_slots=2).open()
                    keys = np.ones((16, 2, 128), dtype=np.float16)
                    store.append_batch(0, 0, keys, keys)
                    store.drain()
                    header = bytearray(512)
                    struct.pack_into("<2I", header, 0, 4, 424)
                    struct.pack_into("<2I", header, 184, 1, 0)
                    count = 8 if protocol == "fragment" else 1
                    struct.pack_into("<11Q", header, 264, count, 32, *([0] * 9))
                    offset = (424 + 152 + (store.slot_bytes // 4 + 7) // 8 + 7) // 8 * 8
                    head = bytearray(1024)
                    struct.pack_into("<4Q", head, offset % 512, 16, 16, 16, 16)
                    self.client.read_range_bytes.side_effect = [header, head]
                    stats = store.statistics()
                    self.assertEqual(self.client.read_range_bytes.call_args.args,
                                     (0, (offset % 512 + 40 + 511) // 512 * 512, offset // 512 * 512))
                    self.assertEqual(stats["client_append_commands"], 1)
                    self.assertEqual(stats["append_commands"], count)
                    self.assertEqual(stats["device_fragment_commands"], count if protocol == "fragment" else 0)
                    self.assertEqual(stats["protocol"], protocol)
                    self.assertEqual(stats["input_pool_bytes"], 2 * store.slot_bytes)
                    self.assertEqual(stats["accepted_stream0"], 16)
                    self.assertEqual(stats["completion_policy"], "consumed" if mode == "async" else "received")
                    store.close()

    def test_packet_trace_ids_are_application_scoped(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "application.jsonl"
            with patch.dict(os.environ, CEMU_PWRITE_PACKET_TRACE=str(path)):
                store = self.store().open()
            keys = np.ones((1, 2, 128), dtype=np.float16)
            store.append_batch(0, 0, keys, keys)
            store.drain()
            store.close()
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual([row["packet_id"] for row in rows], [1, 2])
            self.assertTrue(all(row["packet_id_scope"] == "application" for row in rows))
            self.assertTrue(all(row["protocol"] == "fragment" for row in rows))

    def test_session_requests_slots_for_fragment_sync_and_async(self):
        from vllm_adapter.session import Config, Session

        for mode in ("sync", "async"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                store, device = MagicMock(), MagicMock()
                store.__enter__.return_value = store
                store.ranges = ()
                store.statistics.return_value = dict(sealed=1, failed=0)
                device.__enter__.return_value = device
                device._config = dict(ranges=())
                factory = Mock(return_value=store)
                modules = {
                    "cemu_flexgen.fdm_kvbuffer_store": SimpleNamespace(FDM_KVbuffer=factory),
                    "cemu_flexgen.cemu_sparf_device": SimpleNamespace(CemuSparfDevice=Mock(return_value=device)),
                }
                with patch.dict(sys.modules, modules), patch.dict(os.environ, CEMU_FDM_IO_MODE=mode):
                    session = Session(Config(str(Path(directory) / "session"), "attention", "aggregate",
                                             max_tokens=32), 1, 2, 2, 128, 1.0).open()
                    self.assertEqual(factory.call_args.kwargs["input_slots"], 2)
                    session.close()


class FragmentGuestScriptTest(unittest.TestCase):
    def shell(self, source, **environment):
        clean = {name: value for name, value in os.environ.items() if not name.startswith("CEMU_")}
        return subprocess.run(["bash", "-c", "set -euo pipefail\n" + source],
                              env=clean | environment, text=True, capture_output=True, check=True).stdout

    def test_defaults_validation_and_small_fragment_capacity(self):
        for name in ("vllm-opt", "flexgen-b8"):
            source = (SCRIPTS / (name + "-guest-test.sh")).read_text()
            prefix = source.split("if (( $# > 1 ));", 1)[0] if name == "vllm-opt" else source.split("stack_trace=", 1)[0]
            for mode in ("sync", "async"):
                with self.subTest(name=name, mode=mode):
                    output = self.shell(prefix + '\nprintf "%s %s" "$CEMU_FDM_KV_PROTOCOL" "$CEMU_FDM_FRAGMENT_BYTES"',
                                        CEMU_FDM_IO_MODE=mode)
                    self.assertEqual(output, "legacy 1310720")
                    output = self.shell(prefix + '\nprintf "%s %s" "$CEMU_FDM_KV_PROTOCOL" "$CEMU_FDM_FRAGMENT_BYTES"',
                                        CEMU_FDM_IO_MODE=mode, CEMU_FDM_KV_PROTOCOL="fragment")
                    self.assertEqual(output, "fragment 1310720")
            for variable, value in (("CEMU_FDM_KV_PROTOCOL", "invalid"), ("CEMU_FDM_FRAGMENT_BYTES", "4609")):
                with self.subTest(name=name, variable=variable), self.assertRaises(subprocess.CalledProcessError):
                    self.shell(prefix, **({"CEMU_FDM_KV_PROTOCOL": "fragment"} | {variable: value}))
            if name == "flexgen-b8":
                output = self.shell(prefix + '\nprintf "%s %s %s" "$CEMU_FLEXGEN_FDM_INPUT_SLOTS" '
                                    '"$CEMU_FLEXGEN_FDM_INPUT_BYTES" "$extra_input_bytes"',
                                    CEMU_FDM_KV_PROTOCOL="fragment")
                self.assertEqual(tuple(map(int, output.split())),
                                 (2, 512 + 2 * 8 * 40 * 1040 * 128 * 2, 1310720))

    def test_fragment_keeps_raw_trace_but_skips_legacy_matchers(self):
        with tempfile.TemporaryDirectory() as directory:
            settings = Path(directory) / "settings"
            settings.write_text("fdm_slot_trace=/trace\nfdm_async_aggregate=1\n")
            (Path(directory) / "fdm-slots.jsonl").touch()
            for name in ("vllm-opt", "flexgen-b8"):
                source = (SCRIPTS / (name + "-guest-test.sh")).read_text()
                block = source.split('cp -- /root/cemu-logs/device-timeline.jsonl "$run/device-timeline.jsonl"', 1)[1]
                block = block.split('python "$ADAPTER/experiments/analyze_sparf_autonomous.py"', 1)[0] if name == "vllm-opt" else block.split('python3 instattention/experiments/analyze_sparf_autonomous.py', 1)[0]
                for mode in ("sync", "async"):
                    for protocol in ("fragment", "legacy"):
                        with self.subTest(name=name, mode=mode, protocol=protocol):
                            output = self.shell('python() { printf "python %s\\n" "$*"; }\n'
                                                'python3() { python "$@"; }\n'
                                                'cp() { printf "copy %s\\n" "$*"; }\n' + block,
                                                CEMU_FDM_IO_MODE=mode, CEMU_FDM_KV_PROTOCOL=protocol,
                                                trace="1", stack_trace="1", settings=str(settings),
                                                run=directory, ADAPTER="/adapter")
                            self.assertIn("fdm-slots.jsonl", output)
                            self.assertEqual("pwrite_stack_trace.py analyze" in output,
                                             mode == "sync" and protocol == "legacy")
                            self.assertEqual("analyze_fdm_slots.py" in output,
                                             name == "vllm-opt" and mode == "async" and protocol == "legacy")

    def test_fragment_acceptance_does_not_equate_device_and_application_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            summary = Path(directory) / "slot-summary.json"
            summary.write_text("legacy output must not be read in fragment mode")
            for name in ("vllm-opt", "flexgen-b8"):
                source = (SCRIPTS / (name + "-guest-test.sh")).read_text()
                block = "assert stats['protocol']" + source.split("assert stats['protocol']", 1)[1]
                block = block.split("assert stats['client_appended_head_tokens']", 1)[0]
                count = 8 * 40 * 17 if name == "vllm-opt" else 40 * 17
                stats = dict(protocol="fragment", client_append_commands=count,
                             append_commands=count * 3, device_fragment_commands=count * 3,
                             device_append_command_unit="fragment")
                context = dict(stats=stats, append_requests=count, os=os, json=json, Path=Path,
                               sys=SimpleNamespace(argv=["check", str(Path(directory) / "result.json")]))
                with self.subTest(name=name), patch.dict(os.environ, CEMU_FDM_KV_PROTOCOL="fragment"):
                    exec(block, context)
                stats.update(protocol="legacy", device_fragment_commands=0,
                             device_append_command_unit="application_packet")
                with patch.dict(os.environ, CEMU_FDM_KV_PROTOCOL="legacy"), self.assertRaises(AssertionError):
                    exec(block, context)

    def test_vllm_fragment_window_budget_uses_fragment_not_application_extra_slot(self):
        source = (SCRIPTS / "vllm-opt-guest-test.sh").read_text()
        capacity = "export CEMU_VLLM_FDM_META_BYTES=" + source.split(
            "export CEMU_VLLM_FDM_META_BYTES=", 1)[1].split("mkdir -p /root/models", 1)[0]
        for mode in ("sync", "async"):
            with self.subTest(mode=mode):
                output = self.shell(capacity + '\nprintf "%s %s" "$CEMU_VLLM_FDM_META_BYTES" "$CEMU_VLLM_FDM_DATA_BYTES"',
                                    CEMU_FDM_IO_MODE=mode, CEMU_FDM_KV_PROTOCOL="fragment",
                                    CEMU_FDM_FRAGMENT_BYTES="1310720")
                self.assertEqual(tuple(map(int, output.split())),
                                 (256 * 1024**2, 12 * 1024**3 + 1310720))


if __name__ == "__main__":
    unittest.main()
