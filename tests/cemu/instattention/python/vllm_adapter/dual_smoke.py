"""Compare identical greedy generations on one CSD and on the sharded topology."""

from contextlib import ExitStack, closing
import json
from pathlib import Path
import subprocess
import sys

from native_kv_client import LinuxTransport, release_experiment, require_fresh_namespace
from .experiment import checkpoint_config, shard_endpoints
from .model_config import model_geometry


def main(directory, model):
    settings = dict(line.split("=", 1) for line in
                    (directory.parent / "launch-settings.txt").read_text().splitlines() if "=" in line)
    target = int(settings["csds"])
    label = {2: "dual", 4: "quad"}[target]
    program = Path(settings["program"])
    layers, _, heads, _, _ = model_geometry(checkpoint_config(model))
    prompts = [[12, 37, 59, 83, 47, 25, 18, 36], [33, 52, 74, 38, 15, 67, 44, 21]]
    prompt_file = directory / "prompts.json"
    prompt_file.write_text(json.dumps(prompts))
    config = dict(program_path=str(program), aggregate_program=str(program.with_name("fdm_kv_aggregate.so")),
                  request_capacity=2, fixed_batch_size=2, max_tokens=16, top_r=8, compression_ratio=2,
                  meta_bytes=64 << 20, data_bytes=256 << 20)
    outputs = []
    with ExitStack() as stack:
        transports = [stack.enter_context(closing(LinuxTransport(f"/dev/ng{index}n1"))) for index in range(target)]
        if len({require_fresh_namespace(transport) for transport in transports}) != target:
            raise RuntimeError("expected independent native namespaces")
        for mode, count in (("single", 1), (label, target)):
            config["fdm_directory"] = f"/mnt/fdm0/{directory.name}-{mode}"
            config["additional_csds"] = shard_endpoints(count, f"{directory.name}-{mode}")
            path = directory / f"{mode}-config.json"
            path.write_text(json.dumps(config, indent=2))
            result = directory / f"{mode}.json"
            subprocess.run([sys.executable, "-m", "vllm_adapter.run", "--config", str(path),
                            "--model", str(model), "--prompt-token-ids", str(prompt_file),
                            "--max-tokens", "4", "--profile", "off", "--output", str(result)], check=True)
            report = json.loads(result.read_text())
            drain, = report["drain"]
            stats = drain["statistics"]
            shards = stats["shards"] if count > 1 else [stats]
            if drain["attention_exec_count"] != 3 * layers or len(shards) != count:
                raise AssertionError(f"{mode}: missing layer EXECs or shards")
            for index, shard in enumerate(shards):
                if ((count > 1 and shard["attention_exec_count"] != 3 * layers) or
                        shard["client_gpu_prefill_packets"] != 2 * layers or
                        shard["client_grouped_decode_packets"] != 3 * layers or
                        shard["client_append_commands"] != 5 * layers or
                        shard["appended_head_tokens"] != 2 * 11 * layers * (heads // count)):
                    raise AssertionError(f"{mode} shard {index}: incomplete APPEND coverage")
                release_experiment(transports[index], shard)
            rows = report["outputs"]
            if [row["prompt_token_ids"] for row in rows] != prompts or any(len(row["token_ids"]) != 4 for row in rows):
                raise AssertionError(f"{mode}: incomplete generation")
            outputs.append([row["token_ids"] for row in rows])
    if outputs[0] != outputs[1]:
        raise AssertionError(f"single/{label} greedy tokens differ: {outputs}")
    print(f"PASS: single/{label} greedy outputs match for both prompts; results: {directory}")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
