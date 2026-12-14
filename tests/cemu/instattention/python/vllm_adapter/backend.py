"""Dense GPU prefill; device-owned KV and autonomous SparF decode."""

from dataclasses import dataclass
import os
import re
import time

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import scaled_dot_product_attention
from vllm.v1.attention.backend import (
    AttentionBackend, AttentionImpl, AttentionMetadataBuilder, AttentionType,
)

from .worker import runtime
from .model_config import SUPPORTED_HEAD_SIZES
from .profiling import batch_phase
from .prefill_pack import DualPrefillPacketPacker, PrefillPacketPacker
from phase_profiler import profile_scope, profile_tensor_scope, stack_profiler, profile_request


class CemuAttentionBackend(AttentionBackend):
    supported_dtypes = [torch.float16]
    supported_kv_cache_dtypes = ["auto", "float16"]
    forward_includes_kv_cache_update = True

    @staticmethod
    def get_name():
        return "CEMU"

    @staticmethod
    def get_impl_cls():
        return CemuAttentionImpl

    @staticmethod
    def get_builder_cls():
        return CemuAttentionMetadataBuilder

    @classmethod
    def get_supported_head_sizes(cls):
        return list(SUPPORTED_HEAD_SIZES)

    @classmethod
    def supports_kv_connector(cls):
        return False

    @classmethod
    def supports_device_cpu_query_lens_mismatch(cls):
        return False


@dataclass(frozen=True)
class Metadata:
    work: tuple | None


class CemuAttentionMetadataBuilder(AttentionMetadataBuilder):
    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        r = runtime()
        for name in layer_names:
            match = re.search(r"(?:^|\.)layers\.(\d+)\.", name)
            if match is None or not 0 <= int(match[1]) < r.session.layers:
                raise ValueError(f"unrecognized Attention layer: {name}")
            r.layer_ids[name] = int(match[1])

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        r = runtime()
        if r.work is None:
            if r.active:
                raise RuntimeError("real CEMU step missing request metadata")
            return Metadata(None)
        starts = common_attn_metadata.query_start_loc_cpu.tolist()
        expected = [w.offset for w in r.work]
        expected.append(sum(w.count for w in r.work))
        if common_prefix_len or starts != expected:
            raise ValueError("CEMU request/token mapping disagrees with vLLM metadata")
        return Metadata(r.work)


class Staging:
    """Reusable pinned buffers shared across sequential layers in one worker."""

    def __init__(self, tokens, requests, kv_heads, query_heads, dim):
        self.kv_shape = (kv_heads, dim)
        self.keys = None
        if tokens:
            self.ensure_kv(tokens)
        self.gpu_packer = None
        self.queries = torch.empty((requests, query_heads, dim), dtype=torch.float16, pin_memory=True)
        # Page alignment lets C++ pread directly into this pinned buffer. Keep
        # the backing storage alive through the tensor view and its NumPy view.
        result_bytes = requests * query_heads * dim * 2
        storage = torch.empty(result_bytes + 4095, dtype=torch.uint8, pin_memory=True)
        offset = -storage.data_ptr() % 4096
        self.results = storage[offset:offset + result_bytes].view(torch.float16).view(
            requests, query_heads, dim)
        self.query_array, self.result_array = self.queries.numpy(), self.results.numpy()
        self.ready = torch.cuda.Event()
        self.reusable = torch.cuda.Event()
        self.pending = False

    def ensure_kv(self, tokens):
        if self.keys is None or len(self.keys) < tokens:
            self.keys = torch.empty((tokens, *self.kv_shape), dtype=torch.float16, pin_memory=True)
            self.values = torch.empty_like(self.keys, pin_memory=True)
            self.key_array, self.value_array = self.keys.numpy(), self.values.numpy()

    def wait(self):
        if self.pending:
            self.reusable.synchronize()
            self.pending = False


class CemuAttentionImpl(AttentionImpl):
    def __init__(self, num_heads, head_size, scale, num_kv_heads=None,
                 alibi_slopes=None, sliding_window=None, kv_cache_dtype="auto",
                 logits_soft_cap=None, attn_type=AttentionType.DECODER,
                 kv_sharing_target_layer_name=None, **extra):
        if (alibi_slopes is not None or sliding_window is not None or
                logits_soft_cap not in (None, 0) or attn_type != AttentionType.DECODER or
                kv_sharing_target_layer_name is not None or extra):
            raise ValueError("CEMU supports plain causal Llama/OPT Attention only")
        self.num_heads, self.head_size, self.scale = num_heads, head_size, scale
        self.num_kv_heads = num_kv_heads or num_heads
        self.kv_cache_dtype = kv_cache_dtype
        self.delivery_event = (torch.cuda.Event()
                               if os.getenv("CEMU_VLLM_SYNC_DELIVERY") == "1" else None)
        r = runtime()
        s = r.session
        if (num_heads, self.num_kv_heads, head_size, scale) != (
                s.query_heads, s.kv_heads, s.head_dim, s.scale):
            raise ValueError("Attention geometry/scale disagrees with CEMU session")

    def forward(self, layer, query, key, value, kv_cache, attn_metadata,
                output, output_scale=None, output_block_scale=None):
        profiler = runtime().session.profiler
        work = attn_metadata.work if attn_metadata is not None else None
        if profiler is None or work is None:
            return self._forward(layer, query, key, value, kv_cache, attn_metadata,
                                 output, output_scale, output_block_scale)
        phase = batch_phase(w.prefill for w in work)
        context = None
        if profiler.interval_path:
            context = runtime().session.profile_context(work, runtime().layer_ids[layer.layer_name])
        with profile_request(profiler, context), profile_scope(profiler, phase + ".attention_host_wall"):
            return self._forward(layer, query, key, value, kv_cache, attn_metadata,
                                 output, output_scale, output_block_scale)

    def _forward(self, layer, query, key, value, kv_cache, attn_metadata,
                 output, output_scale=None, output_block_scale=None):
        r = runtime()
        if attn_metadata is None or attn_metadata.work is None:
            if r.active:
                raise RuntimeError("real Attention call has no CEMU request identity")
            output.zero_()  # vLLM allocation/profile probe: no device I/O.
            return output
        if output_scale is not None or output_block_scale is not None:
            raise ValueError("CEMU does not support quantized output")
        work = attn_metadata.work
        profiler = r.session.profiler
        detailed = stack_profiler(profiler)
        phase = batch_phase(w.prefill for w in work) if profiler is not None else ""
        n = sum(w.count for w in work)
        if query.dtype != torch.float16 or key is None or value is None:
            raise ValueError("CEMU requires FP16 Q and unfused K/V inputs")
        if not query.is_cuda:
            raise ValueError("vLLM CEMU prefill requires a Guest CUDA GPU")
        if self.delivery_event is not None:
            if detailed is None or not detailed.interval_path:
                raise RuntimeError("sync delivery measurement requires request intervals")
            self.delivery_event.record(torch.cuda.current_stream(query.device))
            self.delivery_event.synchronize()
            observed = time.perf_counter_ns()
            detailed.trace_interval(phase + ".kv_ready_observed", observed, observed)
        if r.staging is None:
            with profile_scope(profiler, "staging.allocate_wall"):
                staging_tokens = 0 if r.session.pack_mode == "gpu_prefill" else r.max_batch_tokens
                r.staging = Staging(staging_tokens, r.max_requests,
                                    self.num_kv_heads, self.num_heads, self.head_size)
        stage = r.staging
        decodes = [w for w in work if not w.prefill]
        gpu_prefill = r.session.pack_mode == "gpu_prefill" and not decodes
        if gpu_prefill and stage.gpu_packer is None:
            with profile_scope(profiler, "session.open_wall"):
                r.session.open()
            slots = r.max_requests + r.session.store.client_queue_depth
            count = r.session.config.csd_count
            stage.gpu_packer = DualPrefillPacketPacker(slots, count) if count > 1 else PrefillPacketPacker(slots)
        with profile_scope(profiler, phase + ".staging_reuse_wait_wall"):
            stage.wait()
        packets = None
        if gpu_prefill:
            with profile_scope(profiler, "prefill.pack_and_d2h_enqueue_wall"):
                packets = stage.gpu_packer.enqueue(work, key, value, detailed)
        else:
            stage.ensure_kv(n)
            with profile_scope(profiler, phase + ".d2h_enqueue_wall"), \
                    profile_tensor_scope(detailed, phase + ".d2h", query.device):
                stage.keys[:n].copy_(key[:n], non_blocking=True)
                stage.values[:n].copy_(value[:n], non_blocking=True)
                if len(decodes) == len(work):
                    stage.queries[:len(decodes)].copy_(query[:n], non_blocking=True)
                else:
                    for i, w in enumerate(decodes):
                        stage.queries[i].copy_(query[w.offset], non_blocking=True)
                stage.ready.record()
        try:
            if packets is not None:
                stage.ready.record()
            for w in work:
                if w.prefill:
                    sl = slice(w.offset, w.offset + w.count)
                    # Require Flash SDPA: no accidental quadratic math fallback.
                    with profile_tensor_scope(detailed, "prefill.dense_attention", query.device), \
                            sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                        result = scaled_dot_product_attention(
                            query[sl].transpose(0, 1)[None],
                            key[sl].transpose(0, 1)[None], value[sl].transpose(0, 1)[None],
                            is_causal=True, scale=self.scale,
                            enable_gqa=self.num_heads != self.num_kv_heads)
                    output[sl].copy_(result[0].transpose(0, 1))
        except BaseException:
            if packets is not None:
                torch.cuda.current_stream(key.device).synchronize()
            raise
        with profile_scope(profiler, phase + ".d2h_wait_wall"):
            stage.ready.synchronize()  # Existing D2H wait, not an extra profiling sync.
        layer_id = r.layer_ids[layer.layer_name]
        try:
            # 纯 Prefill 先提交整层，每条序列保留自己的 V 视图，不复制数据。
            pending_values = [] if not decodes else None
            append = r.session.submit_append if not decodes else r.session.append
            with profile_scope(profiler if not decodes else None, "prefill.layer_append_span_wall"):
                if r.session.group_decode(work):
                    r.session.append_decode_layer(work, layer_id, stage.key_array[:n], stage.value_array[:n])
                else:
                    for index, w in enumerate(work):
                        if packets is not None:
                            packet, host = packets[index]
                            if isinstance(packet, tuple):
                                keys, values = zip(*(part.transpose(0, 2, 1, 3) for part in host))
                            else:
                                keys, values = host.transpose(0, 2, 1, 3)
                            append(w, layer_id, keys, values, prepared=packet)
                        else:
                            sl = slice(w.offset, w.offset + w.count)
                            values = stage.value_array[sl]
                            append(w, layer_id, stage.key_array[sl], values)
                        if pending_values is not None:
                            pending_values.append(values)
            if pending_values is not None:
                for item, values in zip(work, pending_values):
                    r.session.update_value_sum(item, layer_id, values)
            result_array = stage.result_array
            if decodes:
                r.session.decode_batch(decodes, layer_id, stage.query_array[:len(decodes)],
                                       output=result_array[:len(decodes)])
        except BaseException as error:
            r.session.failure = error
            raise
        if decodes:
            with profile_scope(profiler, phase + ".h2d_enqueue_wall"), \
                    profile_tensor_scope(detailed, phase + ".h2d", query.device):
                if len(decodes) == len(work):
                    output[:n].copy_(stage.results[:n], non_blocking=True)
                else:
                    for i, w in enumerate(decodes):
                        output[w.offset].copy_(stage.results[i], non_blocking=True)
                stage.reusable.record()
                stage.pending = True
        return output
