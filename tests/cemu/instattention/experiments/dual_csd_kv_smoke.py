"""Two independent FDM stores and synchronous SPARF, without a model or GPU."""

from contextlib import ExitStack, closing, contextmanager
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

from cemu_flexgen.cemu_sparf_device import CemuSparfDevice
from cemu_flexgen.fdm_kvbuffer_store import FDM_KVbuffer
from cemu_flexgen.kv_layout import KvLayoutConfig, SparfKvCacheLayout
from cemu_flexgen.sparf import sparf_attention
from cemu_flexgen.sparf_group_layout import SparfGroupLayout
from native_kv_client import LinuxTransport, release_experiment, require_fresh_namespace


HEADS = 20
DIM = 128
PROMPT = 16


def inputs():
    random = np.random.default_rng(2026)
    shape = (PROMPT + 1, 2 * HEADS, DIM)
    keys = random.uniform(-1, 1, shape).astype(np.float16)
    values = (random.uniform(-1, 1, shape) +
              np.arange(2 * HEADS)[None, :, None] / 4).astype(np.float16)
    query = np.zeros((1, 2 * HEADS, DIM), dtype=np.float16)
    query[0, np.arange(2 * HEADS), np.arange(2 * HEADS)] = 1
    return query, keys, values


@contextmanager
def open_shard(disk, index, transport):
    endpoints = dict(control_path=f"/dev/nvme{index}c3", namespace_path=f"/dev/ng{index}n3")
    with tempfile.TemporaryDirectory(prefix="kv-", dir=f"/mnt/dual-kv-{disk}") as folder:
        with FDM_KVbuffer(SparfGroupLayout(DIM, 8), 1, 1, HEADS, PROMPT + 1, 1,
                          folder, 2 << 20, 16 << 20, input_bytes=256 << 10,
                          aggregate_program="./operators/fdm_kv_aggregate.so",
                          full_head_appends=True, **endpoints) as store:
            layout = SparfKvCacheLayout(KvLayoutConfig(1, PROMPT + 1, 1, HEADS, DIM))
            with CemuSparfDevice(layout, "unused", "unused", "unused", folder,
                                 "./operators/sparf_attention.so", HEADS, 1, compression_ratio=2,
                                 grouped_store=store, autonomous=True, ragged=True,
                                 cuda_target=False, read_trace=False, **endpoints) as device:
                yield store, device
            store.drain()
            stats = store.statistics()
            tokens = PROMPT + int(disk == "b")
            packets = 1 + int(disk == "b")
            if (stats["appended_head_tokens"] != HEADS * tokens or
                    stats["client_append_commands"] != packets or
                    stats["device_fragment_commands"] <= packets or
                    any(stats[name] != tokens for name in ("token_k", "channel_k", "token_v"))):
                raise AssertionError(f"{disk}: incomplete drained shard: {stats}")
            print(f"{disk}: session={stats['session_id']} APPEND={stats['client_append_commands']} "
                  f"fragments={stats['device_fragment_commands']} head_tokens={stats['appended_head_tokens']}")
    release_experiment(transport, stats)
    print(f"{disk}: released and verified fresh")


def check_prefix(store, tokens):
    deadline = time.monotonic() + 10
    while True:
        stats = store.statistics()
        if not stats["failed"] and stats["accepted_stream0"] == tokens and stats["appended_head_tokens"] == HEADS * tokens:
            return
        if stats["failed"] or time.monotonic() >= deadline:
            raise AssertionError(f"expected {tokens} tokens per head: {stats}")
        time.sleep(.005)


def execute(device, query, values):
    tokens = len(values)
    mean = values.mean(axis=0, dtype=np.float32).astype(np.float16)[None]
    return device.run_decode(query, 0, tokens, mean, batch_rows=[(0, tokens, (tokens + 1) // 2)])


def run(indices):
    if len(indices) != 2 or indices[0] == indices[1] or not all(index.isdecimal() for index in indices):
        raise ValueError("expected distinct controller indices from dual-csd-kv-guest-test.sh")
    query, keys, values = inputs()
    reference = sparf_attention(query, keys[:PROMPT, None], values[:PROMPT, None], 1, PROMPT // 2)
    np.testing.assert_array_equal(reference.channel_indices[:, 0], np.arange(2 * HEADS))
    with ExitStack() as stack:
        transports = [stack.enter_context(closing(LinuxTransport(f"/dev/ng{index}n1"))) for index in indices]
        identities = [require_fresh_namespace(transport) for transport in transports]
        if len(set(identities)) != 2 or any(nsid != 1 for _, nsid in identities):
            raise ValueError(f"expected two distinct native CSDs: {identities}")
        print("Native controllers (A, B):", identities)
        with open_shard("b", indices[1], transports[1]) as (store_b, device_b):
            with open_shard("a", indices[0], transports[0]) as (store_a, device_a):
                store_a.append_batch(0, 0, keys[:PROMPT, :HEADS], values[:PROMPT, :HEADS])
                check_prefix(store_a, PROMPT)
                check_prefix(store_b, 0)
                print("A accepted 16 tokens per head; B still empty")
                store_b.append_batch(0, 0, keys[:PROMPT, HEADS:], values[:PROMPT, HEADS:])
                check_prefix(store_b, PROMPT)
                check_prefix(store_a, PROMPT)
                output_a = execute(device_a, query[:, :HEADS], values[:PROMPT, :HEADS])
                output_b = execute(device_b, query[:, HEADS:], values[:PROMPT, HEADS:])
                np.testing.assert_allclose(np.concatenate((output_a, output_b), axis=1),
                                           reference.output, atol=.008, rtol=.001)
                print("A+B: all 40 output heads match the SPARF reference")
            store_b.append_batch(0, PROMPT, keys[PROMPT:, HEADS:], values[PROMPT:, HEADS:])
            check_prefix(store_b, PROMPT + 1)
            output_b = execute(device_b, query[:, HEADS:], values[:, HEADS:])
            expected_b = sparf_attention(query[:, HEADS:], keys[:, None, HEADS:],
                                         values[:, None, HEADS:], 1, (PROMPT + 2) // 2).output
            np.testing.assert_allclose(output_b, expected_b, atol=.008, rtol=.001)
            print("B: APPEND and EXEC after releasing A match the reference")
    print("PASS: dual CSD synchronous KV routing, SPARF outputs and independent release")


if __name__ == "__main__":
    if "cemu_dual_kv=1" not in Path("/proc/cmdline").read_text().split():
        raise SystemExit("requires the dedicated dual-CSD Guest")
    run(sys.argv[1:])
