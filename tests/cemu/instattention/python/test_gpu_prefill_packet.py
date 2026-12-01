"""Native packet leases, and a byte-for-byte CUDA check when a GPU is available."""

from types import SimpleNamespace
import unittest

import numpy as np
import torch

from vllm_adapter.prefill_pack import PrefillPacketPacker

try:
    from _cemu_client import KvPacketPool
except ImportError:
    KvPacketPool = None


@unittest.skipIf(KvPacketPool is None, "build the native client first")
class PacketTest(unittest.TestCase):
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
