"""Native packet leases, and a byte-for-byte CUDA check when a GPU is available."""

from types import SimpleNamespace
from tempfile import TemporaryFile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from vllm_adapter.prefill_pack import PrefillPacketPacker

try:
    from _cemu_client import KvPacketPool
except ImportError:
    KvPacketPool = None


@unittest.skipIf(KvPacketPool is None, "build the native client first")
class PacketTest(unittest.TestCase):
    def test_ssd_store_emits_per_sequence_prefill_header(self):
        from _cemu_client import check_ssd_input
        from vllm_adapter import ssd_store
        with TemporaryFile() as ordinary_file:
            with self.assertRaisesRegex(ValueError, "fdmfs_ssd"):
                check_ssd_input(ordinary_file.fileno())
        pool = KvPacketPool(1)
        packet = pool.reserve(4, 2, 128 * 2)
        with patch.object(ssd_store.os, "open", return_value=37), \
                patch.object(ssd_store, "check_ssd_input"), patch.object(ssd_store.fcntl, "ioctl"):
            store = ssd_store.SsdPrefillStore("/unused", 40, 2, 128, 512)
        with patch.object(ssd_store.os, "pwrite", side_effect=lambda fd, view, offset: len(view)) as write:
            store.append_batch((3 * 40 + 7) * 2, 0, range(4), None, prepared=packet)
            fd, view, offset = write.call_args.args
            self.assertEqual((fd, offset), (37, 0))
            fields = ssd_store.APPEND_HEADER.unpack_from(view)
            self.assertEqual(fields[7:], (512 + 4096, 4096, 3, 7, 0, 2, 0, 4, 1))
        store.drain()
        self.assertEqual(store.statistics()["kv_payload_bytes"], 4096)
        self.assertTrue(store.statistics()["sealed"])

    def test_ssd_wire_view_aliases_payload_and_keeps_it_alive(self):
        pool = KvPacketPool(1)
        packet = pool.reserve(1, 2, 128)
        payload = packet.payload_view()
        payload[:] = 53
        wire = packet.ssd_wire_view(bytes([7]) * 512)
        self.assertEqual(wire.ctypes.data + 512, payload.ctypes.data)
        self.assertEqual(wire[:512].tobytes(), bytes([7]) * 512)
        self.assertEqual(wire[512:512 + len(packet)].tobytes(), payload.tobytes())
        del packet, payload
        with self.assertRaisesRegex(RuntimeError, "in use"):
            pool.reserve(1, 2, 128)
        del wire
        self.assertGreater(len(pool.reserve(1, 2, 128)), 0)

    def test_view_retains_aligned_source(self):
        pool = KvPacketPool(1)
        packet = pool.reserve(3, 2, 256)
        view = packet.payload_view()
        address = view.ctypes.data
        self.assertEqual(address % 4096, 0)
        self.assertEqual(view.nbytes, len(packet))
        del packet
        with self.assertRaisesRegex(RuntimeError, "in use"):
            pool.reserve(3, 2, 256)
        del view
        self.assertEqual(pool.reserve(3, 2, 256).payload_view().ctypes.data, address)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_strided_qkv_on_cuda_matches_cpu_packet(self):
        fused = torch.randn(11, 3, 8, 128, dtype=torch.float16, device="cuda")
        keys, values = fused[:, 1], fused[:, 2]
        work = [SimpleNamespace(offset=0, count=4), SimpleNamespace(offset=4, count=7)]
        packer = PrefillPacketPacker(2)
        packets = packer.enqueue(work, keys, values, None)
        torch.cuda.current_stream().synchronize()
        reference = KvPacketPool(1)
        for item, (packet, host) in zip(work, packets, strict=True):
            self.assertTrue(torch.from_numpy(host).is_pinned())
            section = slice(item.offset, item.offset + item.count)
            expected = reference.pack(*(np.ascontiguousarray(src[section].cpu().numpy())
                                        for src in (keys, values)))
            np.testing.assert_array_equal(packet.payload_view(), expected.payload_view())
            del expected
