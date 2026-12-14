"""Build the batch-specific timing configuration without changing the OPT reference."""

import json
from pathlib import Path
import shutil

from .model_config import model_geometry


def shard_endpoints(count, name):
    return [dict(fdm_directory=f"/mnt/fdm{index}/{name}", control_path=f"/dev/nvme{index}c3",
                 namespace_path=f"/dev/ng{index}n3") for index in range(1, count)]


def checkpoint_config(model_directory):
    return json.loads((Path(model_directory) / "config.json").read_text())


def validate_local_snapshot(model_directory):
    root = Path(model_directory)
    if not (root / "config.json").is_file():
        raise ValueError(f"missing local model config: {root / 'config.json'}")
    download_cache = root / ".cache/huggingface/download"
    for path in root.rglob("*.incomplete"):
        if not path.is_relative_to(download_cache):
            raise ValueError(f"incomplete local model file: {path}")
    for index in root.glob("*.index.json"):
        shards = set(json.loads(index.read_text()).get("weight_map", {}).values())
        if not shards:
            raise ValueError(f"empty weight map in {index}")
        for name in sorted(shards):
            shard = root / name
            if not shard.is_file() or not shard.stat().st_size:
                raise ValueError(f"missing or empty model shard listed in {index.name}: {name}")
    if not any(path.is_file() and path.stat().st_size
               for pattern in ("*.safetensors", "*.bin") for path in root.glob(pattern)):
        raise ValueError(f"no local model weights in {root}")


def write_b8_runtime(template, model_directory, destination, prompt_length=1024, batch_size=8):
    checkpoint = checkpoint_config(model_directory)
    layers, heads, kv_heads, dim, _ = model_geometry(checkpoint)
    runtime = json.loads(Path(template).read_text())
    model = dict(name=Path(model_directory).name, num_layers=layers,
                            hidden_size=checkpoint["hidden_size"], num_query_heads=heads,
                            num_kv_heads=kv_heads, head_dim=dim, dtype="float16",
                            intermediate_size=checkpoint["ffn_dim" if checkpoint["model_type"] == "opt"
                                                         else "intermediate_size"],
                            max_sequence_length=checkpoint["max_position_embeddings"])
    if prompt_length < 1 or prompt_length + 17 > checkpoint["max_position_embeddings"]:
        raise ValueError("Prompt plus 17 output tokens must fit the checkpoint context")
    if (batch_size == 8 and checkpoint["model_type"] == "opt" and prompt_length == 1024 and
            all(model[key] == value for key, value in runtime["model"].items() if key != "name")):
        shutil.copyfile(template, destination)
        return
    runtime["model"] = model
    workload = runtime["workload"]
    workload.update(batch_sizes=[batch_size], prompt_length=prompt_length, decode_length=16,
                    top_r=min(dim, workload["top_r"]))
    Path(destination).write_text(json.dumps(runtime, indent=2) + "\n")
