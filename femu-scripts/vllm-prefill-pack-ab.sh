#!/bin/bash
# 在同一 Guest、同一 I/O 配置下，仅切换 Prefill 的布局转换位置。
set -euo pipefail
if (( $# > 1 )); then echo "Usage: bash $0 [matching-softmax.json]" >&2; exit 1; fi
runner=$(dirname -- "${BASH_SOURCE[0]}")/vllm-opt-guest-test.sh
export CEMU_KV_REUSE_VM=1 CEMU_VLLM_STACK_TRACE=1
export CEMU_FDM_IO_MODE=${CEMU_FDM_IO_MODE:-async}
export CEMU_FDM_LARGE_FRAGMENTS=${CEMU_FDM_LARGE_FRAGMENTS:-1}
export CEMU_FDM_SYNC_BANKS=${CEMU_FDM_SYNC_BANKS:-1}
export CEMU_FDM_MAX_INFLIGHT=${CEMU_FDM_MAX_INFLIGHT:-2}
work=$(mktemp -d /tmp/cemu-pack-ab.XXXXXX)
args=("$@")
results=()
for pack in direct gpu_prefill; do
    CEMU_VLLM_KV_PACK=$pack bash "$runner" "${args[@]}" | tee "$work/$pack.log"
    run=$(sed -n 's/^Experiment complete: //p' "$work/$pack.log")
    test -s "$run/result.json" && test -s "$run/softmax.json" || exit 1
    results+=("$run/result.json")
    args=("$run/softmax.json")
done
python3 - "${results[@]}" <<'PY'
import json
import sys
from pathlib import Path

tokens = []
for mode, filename in zip(("direct", "gpu_prefill"), sys.argv[1:]):
    result = json.loads(Path(filename).read_text())
    timing = result["timing"]
    stats = result["drain"][0]["statistics"]
    assert stats["client_kv_pack_mode"] == mode
    tokens.append([(row["prompt_token_ids"], row["token_ids"]) for row in result["outputs"]])
    print(f"{mode}: Prefill={timing['phases']['prefill']['seconds']:.4f}s "
          f"Decode={timing['phases']['decode']['seconds']:.4f}s "
          f"generate+drain={result['generate_and_drain_seconds']:.4f}s; {filename}")
    for name in ("prefill.layer_append_span_wall", "prefill.value_sum_wall",
                 "prefill.kv_payload_pack_wall", "prefill.d2h.cuda_stream",
                 "prefill.gpu_payload_pack.cuda_stream", "prefill.packet_d2h.cuda_stream"):
        metric = timing["metrics"].get(name) or timing["cuda_diagnostics"].get(name)
        if metric:
            print(f"  {name}: {metric['total_ns']/1e6:.2f} ms")
assert len(tokens[0]) == 8 and tokens[0] == tokens[1], "A/B token mismatch"
print("PASS: all eight prompt/output token sequences match")
PY
