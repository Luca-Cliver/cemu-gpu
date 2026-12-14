"""Compare single-CSD and serial head-sharded B32/P512 in the same GPU Guest."""

from contextlib import ExitStack, closing
import json
import os
from pathlib import Path
import subprocess
import sys

from native_kv_client import LinuxTransport, release_experiment, require_fresh_namespace
from .experiment import shard_endpoints
from .session import Config, load_runtime


def verify(report, prompts, count):
    drain, = report["drain"]
    phases = report["timing"]["phases"]
    if (report["runtime_model"] != "sparf_gemv_filter_softmax_ratio" or
            [phases[name]["steps"] for name in ("prefill", "decode", "mixed")] != [1, 16, 0] or
            not drain["closed"] or drain["attention_exec_count"] != 640):
        raise ValueError("incomplete calibrated B32/P512/D16 workload")
    shards = drain["statistics"]["shards"] if count > 1 else [drain["statistics"]]
    expected = dict(client_gpu_prefill_packets=1280, client_grouped_decode_packets=640,
                    client_append_commands=1920, appended_head_tokens=32 * 528 * 40 * (40 // count),
                    sealed=1, failed=0)
    if count > 1:
        expected["attention_exec_count"] = 640
    if len(shards) != count or any(shard[key] != value for shard in shards for key, value in expected.items()):
        raise ValueError("incomplete per-CSD APPEND, EXEC or drain coverage")
    rows = report["outputs"]
    if [row["prompt_token_ids"] for row in rows] != prompts or any(len(row["token_ids"]) != 17 for row in rows):
        raise ValueError("missing or reordered generation")
    return shards, [row["token_ids"] for row in rows]


def main(directory, model):
    base = json.loads((directory / "adapter.json").read_text())
    prompt_file = directory / "prompt.json"
    prompts = json.loads(prompt_file.read_text())
    if len(prompts) != 32 or any(len(prompt) != 512 for prompt in prompts):
        raise ValueError("expected 32 prompts of 512 tokens")
    ratios = load_runtime(Config(**base)).softmax_ratios
    settings = dict(line.split("=", 1) for line in (directory / "launch-settings.txt").read_text().splitlines() if "=" in line)
    target = int(settings["csds"])
    label = {2: "dual", 4: "quad"}[target]
    for heads in (40, 40 // target):
        ratios.require_sparf(32, heads, 512, 16, 8)
    outputs = []
    summary = []
    grouped = os.getenv("CEMU_DUAL_B32_GROUP") == "1"
    arms = ((label, target), (f"{label}-group", target)) if grouped else (("single", 1), (label, target))
    if grouped:
        import _cemu_client
        if not _cemu_client.io_uring_available() or not hasattr(_cemu_client, "execute_attention_group"):
            raise RuntimeError("group barrier requires the rebuilt io_uring Guest client")
    with ExitStack() as stack:
        transports = [stack.enter_context(closing(LinuxTransport(f"/dev/ng{index}n1"))) for index in range(target)]
        for mode, count in arms:
            if len({require_fresh_namespace(transport) for transport in transports}) != target:
                raise ValueError("expected independent fresh CSD namespaces")
            config = dict(base, fdm_directory=f"/mnt/fdm0/{directory.name}-{mode}")
            if count > 1:
                config.update(meta_bytes=base["meta_bytes"] // count,
                              data_bytes=base["data_bytes"] // (4096 * count) * 4096,
                              additional_csds=shard_endpoints(count, f"{directory.name}-{mode}"))
            path = directory / f"{mode}-config.json"
            path.write_text(json.dumps(config, indent=2))
            result = directory / f"{mode}.json"
            group = mode.endswith("-group")
            environment = dict(os.environ, CEMU_DUAL_TRANSPORT="group" if group else "serial",
                               CEMU_IO_BACKEND="uring" if group else "ioctl",
                               CEMU_FDM_IO_MODE="async" if group else "sync")
            subprocess.run([sys.executable, "-u", "-m", "vllm_adapter.run", "--config", str(path),
                            "--model", str(model), "--prompt-token-ids", str(prompt_file),
                            "--max-tokens", "17", "--max-num-batched-tokens", "16384",
                            "--profile", "basic", "--output", str(result)], env=environment, check=True)
            report = json.loads(result.read_text())
            shards, tokens = verify(report, prompts, count)
            outputs.append(tokens)
            for transport, shard in zip(transports[:count], shards, strict=True):
                if shard["completion_policy"] != ("consumed" if group else "received"):
                    raise ValueError(f"{mode}: unexpected KV completion policy")
                release_experiment(transport, shard)
            timing = report["timing"]
            opened = timing["metrics"]["session.open_wall"]["total_ns"] / 1e9
            prefill = timing["phases"]["prefill"]["seconds"] - opened
            decode = timing["phases"]["decode"]["seconds"]
            summary.append((mode, prefill, decode, report["generate_seconds"] - opened,
                            report["drain_rpc_seconds"], report["generate_and_drain_seconds"]))
    if outputs[0] != outputs[1]:
        mismatches = [index for index in range(32) if outputs[0][index] != outputs[1][index]]
        raise ValueError(f"greedy token mismatch for requests {mismatches}; inspect {directory}")
    print("mode      net_prefill     decode   net_generate    drain   raw_generate+drain (seconds)")
    for mode, *times in summary:
        print(f"{mode:8}" + "".join(f"{seconds:12.4f}" for seconds in times))
    print(f"PASS: B32/P512/D16 {arms[0][0]}/{arms[1][0]} greedy tokens match for all 32 prompts; results: {directory}")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
