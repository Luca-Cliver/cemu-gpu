"""Pack one head-major K/V payload per request, directly into the host I/O source."""

import torch
from phase_profiler import profile_tensor_scope


class PrefillPacketPacker:
    def __init__(self, slots):
        from _cemu_client import KvPacketPool
        self.pool = KvPacketPool.pinned(slots)
        self.scratch = None

    def enqueue(self, work, key, value, detailed):
        if (key.dtype != torch.float16 or value.dtype != key.dtype or key.ndim != 3
                or value.shape != key.shape or key.device != value.device):
            raise ValueError("GPU prefill requires matching FP16 [token, head, dim] K/V")
        views = []
        try:
            for item in work:
                section = slice(item.offset, item.offset + item.count)
                keys, values = key[section], value[section]
                tokens, heads, dim = keys.shape
                packet = self.pool.reserve(tokens, heads, dim * keys.element_size())
                host = packet.payload_view().view("float16").reshape(2, heads, tokens, dim)
                views.append((packet, host))
                size = 2 * keys.numel()
                if self.scratch is None or self.scratch.numel() < size:
                    self.scratch = key.new_empty((size,))
                packed = self.scratch[:size].view(2, heads, tokens, dim)
                with profile_tensor_scope(detailed, "prefill.gpu_payload_pack", key.device):
                    torch.stack((keys.transpose(0, 1), values.transpose(0, 1)), out=packed)
                with profile_tensor_scope(detailed, "prefill.packet_d2h", key.device):
                    torch.from_numpy(host).copy_(packed, non_blocking=True)
        except BaseException:
            # 非 PyTorch 分配的 pinned 页：异常路径也要等已发出的 D2H 结束。
            torch.cuda.current_stream(key.device).synchronize()
            raise
        return views


class DualPrefillPacketPacker:
    def __init__(self, slots, count=2):
        self.packers = [PrefillPacketPacker(slots) for _ in range(count)]

    def enqueue(self, work, key, value, detailed):
        shards = []
        try:
            count = len(self.packers)
            for packer, keys, values in zip(self.packers, key.chunk(count, dim=1),
                                            value.chunk(count, dim=1), strict=True):
                shards.append(packer.enqueue(work, keys, values, detailed))
            return [tuple(zip(*pair)) for pair in zip(*shards, strict=True)]
        except BaseException:
            torch.cuda.current_stream(key.device).synchronize()
            raise
