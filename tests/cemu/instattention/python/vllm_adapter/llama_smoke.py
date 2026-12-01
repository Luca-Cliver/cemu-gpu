"""Guest-only all-selected GQA check against native greedy vLLM."""

import json
import os
from pathlib import Path
import subprocess
import sys

from .experiment import checkpoint_config
from .model_config import model_geometry


def check_smoke(native, cemu, layers):
    reference, = native["outputs"]
    actual, = cemu["outputs"]
    if (reference["prompt_token_ids"] != actual["prompt_token_ids"] or
            len(actual["token_ids"]) != 4 or reference["token_ids"] != actual["token_ids"]):
        raise ValueError(f"Native/CEMU greedy mismatch: {reference['token_ids']} vs {actual['token_ids']}")
    drain, = cemu["drain"]
    stats = drain["statistics"]
    if (drain["attention_exec_count"] != 3 * layers or stats["client_append_commands"] != 4 * layers
            or stats["sealed"] != 1 or stats["failed"] != 0):
        raise ValueError("Incomplete CEMU smoke EXEC, APPEND or terminal drain")


def main(directory, adapter, model):
    settings = dict(line.split("=", 1) for line in
                    (directory.parent / "launch-settings.txt").read_text().splitlines() if "=" in line)
    program = Path(settings["program"])
    layers, _, _, dim, _ = model_geometry(checkpoint_config(model))
    config = json.loads((adapter / "experiments/configs/vllm_llama_cemu.json").read_text())
    config.update(fdm_directory=str(Path("/mnt/fdm0") / directory.name),
                  program_path=str(program), aggregate_program=str(program.with_name("fdm_kv_aggregate.so")),
                  request_capacity=1, max_tokens=128, top_r=dim, compression_ratio=1,
                  meta_bytes=int(os.environ["CEMU_VLLM_FDM_META_BYTES"]),
                  data_bytes=int(os.environ["CEMU_VLLM_FDM_DATA_BYTES"]))
    config_path = directory / "adapter.json"
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    args = [sys.executable, "-m", "vllm_adapter.run", "--config", str(config_path),
            "--model", str(model), "--prompt", "The capital of France is",
            "--max-tokens", "4", "--profile", "off"]
    for name, flags in (("native", ["--native"]), ("cemu", [])):
        subprocess.run([*args, *flags, "--output", str(directory / f"{name}.json")], check=True)
    check_smoke(json.loads((directory / "native.json").read_text()),
                json.loads((directory / "cemu.json").read_text()), layers)
    print(f"PASS: native/CEMU greedy tokens match; {3 * layers} Decode EXECs; results: {directory}")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
