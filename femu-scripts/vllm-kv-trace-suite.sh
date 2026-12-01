#!/bin/bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
mode=${1:-both}
case "$mode" in
    sync|async) modes=("$mode") ;;
    both) modes=(sync async) ;;
    *) echo "Usage: bash $0 [both|sync|async] [256|512|1024|2048 ...]" >&2; exit 2 ;;
esac
if (( $# )); then shift; fi
lengths=("$@")
declare -A seen
for length in "${lengths[@]}"; do
    case "$length" in 256|512|1024|2048) ;; *) echo "Unsupported length: $length" >&2; exit 2 ;; esac
    [[ ! -v "seen[$length]" ]] || { echo "Duplicate length: $length" >&2; exit 2; }
    seen[$length]=1
done

root=/root/cemu-logs
[[ $(id -u) == 0 && -b /dev/nvme0m2 ]] || { echo 'Run as root inside the configured vLLM GPU Guest.' >&2; exit 1; }
mkdir -p "$root"
mountpoint -q "$root" || mount -t 9p -o trans=virtio,version=9p2000.L logsrc "$root"
model=$(sed -n 's/^model=//p' "$root/launch-settings.txt")
model=${CEMU_VLLM_GUEST_MODEL:-$model}
[[ $model =~ ^[[:alnum:]][[:alnum:]_.-]*$ ]] || { echo 'Invalid checkpoint directory name.' >&2; exit 1; }
mkdir -p /root/models
mountpoint -q /root/models || mount -t 9p -o ro,trans=virtio,version=9p2000.L modelsrc /root/models
context=$(python3 -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["max_position_embeddings"]))' "/root/models/$model/config.json")
defaults=()
for length in 256 1024 2048; do
    if (( length + 17 <= context )); then defaults+=("$length")
    elif [[ -v "seen[$length]" ]]; then echo "$model: P$length + 17 exceeds context $context" >&2; exit 2; fi
done
(( ${#defaults[@]} )) || { echo "$model: no trace length fits context $context" >&2; exit 2; }
if grep -qx 'profile=b16-p1024-d16' "$root/launch-settings.txt"; then
    if (( ! ${#lengths[@]} )); then lengths=(1024); fi
    if [[ "${lengths[*]}" != 1024 && ! ( "${lengths[*]}" == 512 && "$model" == OPT-13B ) ]]; then
        echo 'Choose P1024 for B16, or P512 for OPT-13B B32.' >&2; exit 1
    fi
elif ! grep -qx 'profile=b8-p1024-d16' "$root/launch-settings.txt"; then
    echo 'Expected B8 or B16 trace profile.' >&2; exit 1
elif [[ -v 'seen[512]' ]]; then
    echo 'B32/P512 requires the B16 device profile.' >&2; exit 1
fi
if (( ! ${#lengths[@]} )); then lengths=("${defaults[@]}"); fi
fixed_ratio=${CEMU_VLLM_FIXED_SOFTMAX:-}
if [[ -n $fixed_ratio ]]; then
    [[ ${#lengths[@]} == 1 && -f $fixed_ratio && -r $fixed_ratio && -s $fixed_ratio ]] ||
        { echo 'CEMU_VLLM_FIXED_SOFTMAX requires one prompt length and a readable calibration file.' >&2; exit 2; }
    fixed_ratio=$(realpath -- "$fixed_ratio")
fi
grep -qxF 'fdm_fragment_copy_only=on' "$root/launch-settings.txt" || { echo 'Enable fragment copy-only on Host.' >&2; exit 1; }
grep -q '^fdm_slot_trace=.' "$root/launch-settings.txt" || { echo 'Enable CEMU_NATIVE_SLOT_TRACE=1 on Host.' >&2; exit 1; }
suite=$(mktemp -d "$root/kv-trace-suite.$model.XXXXXX")
echo "Trace suite: $suite"
printf 'model\tprompt_tokens\tmode\traw_directory\tcompact_directory\n' > "$suite/index.tsv"
export CEMU_KV_REUSE_VM=1 CEMU_VLLM_STACK_TRACE=1 CEMU_VLLM_KV_PACK=gpu_prefill
export CEMU_FDM_SYNC_BANKS=1 CEMU_FDM_MAX_INFLIGHT=2 CEMU_FDM_LARGE_FRAGMENTS=1 CEMU_FDM_FRAGMENT_BYTES=4198400
for length in "${lengths[@]}"; do
    ratio=()
    previous_run=
    if [[ -n $fixed_ratio ]]; then ratio=("$fixed_ratio"); fi
    for current in "${modes[@]}"; do
        compact="$suite/p$length-$current"
        mkdir "$compact"
        backend=ioctl
        if [[ $current == async ]]; then backend=uring; fi
        CEMU_FDM_IO_MODE=$current CEMU_IO_BACKEND=$backend CEMU_VLLM_PROMPT_LENGTH=$length \
            CEMU_VLLM_SYNC_DELIVERY=0 bash "$repo/femu-scripts/vllm-opt-guest-test.sh" "${ratio[@]}" \
            2>&1 | tee "$compact/driver.log"
        run=$(sed -n 's/^Experiment complete: //p' "$compact/driver.log")
        test -s "$run/result.json"
        grep -qxF "fdm_io_mode=$current" "$run/workload-settings.txt"
        python3 "$repo/tests/cemu/instattention/experiments/export_vllm_kv_trace.py" "$run" "$compact"
        if grep -qx 'profile=b16-p1024-d16' "$root/launch-settings.txt"; then
            python3 "$repo/tests/cemu/instattention/experiments/check_b8_exec_kv.py" "$run" "$current" | tee "$compact/exec-waits.txt"
        fi
        if [[ -n $previous_run ]]; then
            python3 - "$previous_run/result.json" "$run/result.json" <<'PY'
import json
import sys
from pathlib import Path

def sequences(path):
    return [(row["prompt_token_ids"], row["token_ids"])
            for row in json.loads(Path(path).read_text())["outputs"]]

if sequences(sys.argv[1]) != sequences(sys.argv[2]):
    raise SystemExit("Sync/async prompt or output tokens differ")
PY
        fi
        printf '%s\t%s\t%s\t%s\t%s\n' "$model" "$length" "$current" "${run##*/}" "${compact##*/}" >> "$suite/index.tsv"
        ratio=("$run/softmax.json")
        previous_run=$run
    done
    if [[ "$mode" == both ]]; then
        python3 "$repo/tests/cemu/instattention/experiments/report_kv_trace_pair.py" "$suite" \
            --length "$length" | tee "$suite/p$length-comparison.txt"
    fi
done
echo "Trace suite complete: $suite/index.tsv (raw directories relative to $root)"
