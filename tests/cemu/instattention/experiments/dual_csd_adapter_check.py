"""Run the vLLM session against two CSDs in the GPU-free functional Guest."""

from contextlib import ExitStack, closing
from functools import partial
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from _cemu_client import KvPacketPool
from cemu_flexgen.cemu_sparf_device import CemuSparfDevice
from cemu_flexgen.sparf import sparf_attention
from native_kv_client import LinuxTransport, release_experiment, require_fresh_namespace
from vllm_adapter.session import Config
from vllm_adapter.serial_heads import SerialHeadSession


def run(indices):
    if ("cemu_dual_kv=1" not in Path("/proc/cmdline").read_text().split() or
            len(indices) != 2 or len(set(indices)) != 2 or not all(index.isdecimal() for index in indices)):
        raise SystemExit("requires two dedicated smoke controllers")
    endpoints = [dict(fdm_directory=f"/mnt/dual-kv-{disk}/session-check", control_path=f"/dev/nvme{index}c3",
                      namespace_path=f"/dev/ng{index}n3") for disk, index in zip(("a", "b"), indices)]
    config = Config(**endpoints[0], second_csd=endpoints[1], program_path="./operators/sparf_attention.so",
                    aggregate_program="./operators/fdm_kv_aggregate.so", request_capacity=2, max_tokens=17,
                    meta_bytes=2 << 20, data_bytes=16 << 20, top_r=1, compression_ratio=2)
    random = np.random.default_rng(2001)
    keys, values = [random.normal(size=(17, 2, 20, 128)).astype(np.float16) for _ in range(2)]
    query = np.zeros((2, 40, 128), np.float16)
    query[:, np.arange(40), np.arange(40)] = 1
    with ExitStack() as stack:
        transports = [stack.enter_context(closing(LinuxTransport(f"/dev/ng{index}n1"))) for index in indices]
        for transport in transports:
            require_fresh_namespace(transport)
        stack.enter_context(patch.dict(os.environ, CEMU_VLLM_DECODE_APPEND="layer", CEMU_VLLM_KV_PACK="gpu_prefill"))
        stack.enter_context(patch("cemu_flexgen.cemu_sparf_device.CemuSparfDevice",
                                  partial(CemuSparfDevice, cuda_target=False)))
        session = SerialHeadSession(config, 1, 40, 20, 128, 1.0)
        stack.callback(session.close)
        pool = KvPacketPool(4)
        for row, work in enumerate(session.plan(["a", "b"], [0, 0], [16, 16], [16, 16])):
            parts = [np.split(array[:16, row], 2, axis=1) for array in (keys, values)]
            packets = tuple(pool.pack(np.ascontiguousarray(key), np.ascontiguousarray(value))
                            for key, value in zip(*parts))
            session.append(work, 0, *map(tuple, parts), prepared=packets)
        work = session.plan(["b", "a"], [16, 16], [16, 16], [1, 1])
        session.append_decode_layer(work, 0, keys[16, ::-1], values[16, ::-1])
        output = np.empty_like(query)
        session.decode_batch(work, 0, query, output=output)
        expected = sparf_attention(query, keys[:, ::-1], values[:, ::-1], 1, 9)
        np.testing.assert_allclose(output, expected.output, atol=.002, rtol=.001)
        session.close()
        for transport, stats in zip(transports, session.final_statistics["shards"], strict=True):
            if (stats["client_gpu_prefill_packets"], stats["client_grouped_decode_packets"],
                    stats["appended_head_tokens"]) != (2, 1, 340):
                raise AssertionError(f"incomplete shard: {stats}")
            release_experiment(transport, stats)
    print("PASS: serial vLLM session, prepared Prefill, reordered grouped Decode and GQA reference")


if __name__ == "__main__":
    run(sys.argv[1:])
