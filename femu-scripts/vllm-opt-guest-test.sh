#!/bin/bash
set -euo pipefail
if [[ ${CEMU_FDM_KV_PROTOCOL:-fragment} != fragment ]]; then
    echo 'The whole-packet KV protocol was removed.' >&2; exit 1
fi
case "${CEMU_FDM_LARGE_FRAGMENTS:-0}" in
    0) default_fragment_bytes=1310720 ;;
    1) default_fragment_bytes=4198400 ;; # 4 MiB KV + 一页余量（含 512 B 头）
    *) echo 'CEMU_FDM_LARGE_FRAGMENTS must be 0 or 1' >&2; exit 1 ;;
esac
export CEMU_FDM_FRAGMENT_BYTES=${CEMU_FDM_FRAGMENT_BYTES:-$default_fragment_bytes}
if {
    [[ ! "$CEMU_FDM_FRAGMENT_BYTES" =~ ^[1-9][0-9]*$ ]] ||
    (( CEMU_FDM_FRAGMENT_BYTES < 4608 || CEMU_FDM_FRAGMENT_BYTES % 512 != 0 ));
}; then
    echo 'CEMU_FDM_FRAGMENT_BYTES must be 512-byte aligned and >= 4608' >&2; exit 1
fi
export CEMU_FDM_IO_MODE=${CEMU_FDM_IO_MODE:-sync}
case "$CEMU_FDM_IO_MODE" in
    sync) export CEMU_IO_BACKEND=${CEMU_IO_BACKEND:-ioctl} ;;
    async) export CEMU_IO_BACKEND=uring ;;
    *) echo 'CEMU_FDM_IO_MODE must be sync or async' >&2; exit 1 ;;
esac

if (( $# > 1 )); then
    echo 'Usage: vllm-opt-guest-test.sh [matching-B8-softmax.json]' >&2
    exit 1
fi
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
if [[ $(id -u) != 0 || ! -b /dev/nvme0m2 || ! -c /dev/ng0n3 ]]; then
    echo 'Run inside the configured CEMU Guest as root.' >&2
    exit 1
fi
if [[ -n ${CEMU_GUEST_ENV_FILE:-} ]]; then
    source "$CEMU_GUEST_ENV_FILE"
    : "${CEMU_CLIENT_BUILD_DIR:?Custom Guest environment must set CEMU_CLIENT_BUILD_DIR}"
    client_build_dir=$CEMU_CLIENT_BUILD_DIR
else
    source /root/cemu-vllm-env.sh
    client_build_dir=/root/cemu-vllm-build
fi
cd /root
if [[ "$CEMU_FDM_IO_MODE" == async ]]; then
    export CEMU_IO_BACKEND=uring
fi
export CEMU_VLLM_FDM_META_BYTES=$((256 * 1024 * 1024))
extra_input_bytes=$(((CEMU_FDM_FRAGMENT_BYTES + 4095) / 4096 * 4096))
export CEMU_VLLM_FDM_DATA_BYTES=$((12 * 1024 * 1024 * 1024 + extra_input_bytes))
mkdir -p /root/models /root/cemu-logs /mnt/fdm0
mountpoint -q /root/models || mount -t 9p -o ro,trans=virtio,version=9p2000.L modelsrc /root/models
mountpoint -q /root/cemu-logs || mount -t 9p -o trans=virtio,version=9p2000.L logsrc /root/cemu-logs
mountpoint -q /mnt/fdm0 || mount -t fdmfs /dev/nvme0m2 /mnt/fdm0
test "$(findmnt -n -o FSTYPE /mnt/fdm0)" = fdmfs
test "$(findmnt -n -o SOURCE /mnt/fdm0)" = /dev/nvme0m2
if [[ -n $(find /mnt/fdm0 -mindepth 1 -maxdepth 1 -print -quit) ]]; then
    echo 'FDM is not empty; close/drain the previous session. Nothing will be deleted.' >&2
    exit 1
fi
settings=/root/cemu-logs/launch-settings.txt
source "$repo/femu-scripts/kv-experiment-round.sh"
model=$(sed -n 's/^model=//p' "$settings")
model=${CEMU_VLLM_GUEST_MODEL:-${model:-OPT-13B}}
[[ $model =~ ^[[:alnum:]][[:alnum:]_.-]*$ ]] || { echo 'Invalid checkpoint directory name.' >&2; exit 1; }
prompt_length=${CEMU_VLLM_PROMPT_LENGTH:-1024}
launch_profile=$(sed -n 's/^profile=//p' "$settings")
case "$prompt_length" in
    1024) ;;
    512)
        [[ "$launch_profile:$model" == b16-p1024-d16:OPT-13B ]] || { echo 'B32/P512 requires the OPT-13B B16 device profile.' >&2; exit 1; } ;;
    256|2048)
        [[ "$launch_profile" == b8-p1024-d16 ]] || { echo 'Length sweep needs B8.' >&2; exit 1; } ;;
    *) echo 'Unsupported prompt length (expected 256, 512, 1024 or 2048).' >&2; exit 1 ;;
esac
batch_size=8
if [[ "$launch_profile" == b16-p1024-d16 ]]; then
    case "$model:$prompt_length" in
        OPT-13B:1024|TinyLlama-1.1B:1024) batch_size=16 ;;
        OPT-13B:512) batch_size=32 ;;
        *) echo 'Expected B16/P1024 or OPT-13B B32/P512.' >&2; exit 1 ;;
    esac
    export CEMU_VLLM_FDM_META_BYTES=$((512 * 1024 * 1024))
    export CEMU_VLLM_FDM_DATA_BYTES=$((24 * 1024 * 1024 * 1024 + extra_input_bytes))
fi
export CEMU_VLLM_RUN_BATCH=$batch_size
dual_perf=0
csds=$(sed -n 's/^csds=//p' "$settings")
csds=${csds:-1}
case "$csds" in 1|2|4) ;; *) echo 'Invalid CSD count' >&2; exit 1 ;; esac
for ((index=1; index<csds; index++)); do
    mount_dir=/mnt/fdm$index
    device=/dev/nvme${index}m2
    mkdir -p "$mount_dir"
    mountpoint -q "$mount_dir" || mount -t fdmfs "$device" "$mount_dir"
    test "$(findmnt -n -o SOURCE "$mount_dir")" = "$device"
    test "$(findmnt -n -o FSTYPE "$mount_dir")" = fdmfs
    test -z "$(find "$mount_dir" -mindepth 1 -maxdepth 1 -print -quit)"
done
if [[ "$launch_profile" != smoke ]] && (( csds > 1 )); then
    [[ "${CEMU_DUAL_B32_AB:-0}:$model:$batch_size:$prompt_length:$CEMU_FDM_IO_MODE:$CEMU_IO_BACKEND" == 1:OPT-13B:32:512:sync:ioctl ]] ||
        { echo 'Use dual-b32-perf.sh guest or guest-group for sharded B32.' >&2; exit 1; }
    dual_perf=1
fi
token_budget=$((batch_size * prompt_length))
case "$model" in
    OPT-13B) run_prefix=vllm-b${batch_size}-p${prompt_length}-d16 ;;
    Meta-Llama-3.1-8B) run_prefix=vllm-llama31-8b-b8-p${prompt_length}-d16 ;;
    *) run_prefix=vllm-${model,,}-b${batch_size}-p${prompt_length}-d16 ;;
esac
export CEMU_VLLM_MODEL_DIR="/root/models/$model"
case "$launch_profile:$model" in
    smoke:*)
        [[ ${CEMU_FDM_LARGE_FRAGMENTS:-0} == 0 ]] || { echo 'Large-fragment test requires the B8 profile.' >&2; exit 1; }
        [[ $# == 0 ]] || { echo 'Functional smoke does not use a Softmax ratio file.' >&2; exit 1; }
        export CEMU_VLLM_FDM_META_BYTES=$((64 * 1024 * 1024))
        export CEMU_VLLM_FDM_DATA_BYTES=$((256 * 1024 * 1024))
        diagnostics=0
        ;;
    b8-p1024-d16:*|b16-p1024-d16:*) diagnostics=1 ;;
    *) echo "Unsupported Guest experiment: $launch_profile:$model" >&2; exit 1 ;;
esac
for setting in csd_target=cuda native_kv_placement=balanced "read_diagnostics=$diagnostics"; do
    grep -qxF "$setting" "$settings" || { echo "Missing setting: $setting" >&2; exit 1; }
done
trace=${CEMU_VLLM_STACK_TRACE:-$diagnostics}
export CEMU_VLLM_STACK_TRACE="$trace"
if [[ ${CEMU_VLLM_SYNC_DELIVERY:-0} == 1 ]]; then
    if [[ "$launch_profile:$CEMU_FDM_IO_MODE:$CEMU_IO_BACKEND:$trace" != b8-p1024-d16:sync:ioctl:1 ||
          -z $(sed -n 's/^fdm_slot_trace=//p' "$settings") ]]; then
        echo 'Delivery measurement needs synchronous pwrite, detailed trace and Host CEMU_NATIVE_SLOT_TRACE=1.' >&2
        exit 1
    fi
fi
case "$trace" in 0|1) ;; *) echo 'CEMU_VLLM_STACK_TRACE must be 0 or 1' >&2; exit 1 ;; esac
if [[ "$trace" == 1 ]]; then
    mountpoint -q /sys/kernel/tracing || mount -t tracefs tracefs /sys/kernel/tracing
    grep -q 'coverage=2' /sys/kernel/tracing/events/nvme/nvme_cemu_io/format
    test -n "$(sed -n 's/^fdm_io_trace=//p' "$settings")"
fi
cmake -S "$ADAPTER" -B "$client_build_dir" \
    -DPython3_EXECUTABLE="$(command -v python)" -DBUILD_TESTING=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build "$client_build_dir" --target _cemu_client -j4
if [[ ${CEMU_FDM_SYNC_BANKS:-0} == 1 ]]; then
    [[ "$launch_profile" != smoke ]] ||
        { echo 'Packed banks require an experiment profile.' >&2; exit 1; }
    # 增加的是两块输入槽，不从基线的暂存页池借容量。
    bank_extra=$(python - "$prompt_length" "$CEMU_FDM_FRAGMENT_BYTES" <<'PY'
import os, sys
from cemu_flexgen.fdm_kvbuffer_store import sync_bank_bytes
from vllm_adapter.experiment import checkpoint_config, model_geometry
_, _, heads, dim, _ = model_geometry(checkpoint_config(os.environ["CEMU_VLLM_MODEL_DIR"]))
prompt, command = map(int, sys.argv[1:])
write = max(128 * 1024, 512 + 2 * heads * dim * 2 * (prompt + 17))
pool = 2 * sync_bank_bytes(write, command)
print(((pool + 4095) // 4096 - (2 * command + 4095) // 4096) * 4096)
PY
)
    export CEMU_VLLM_FDM_DATA_BYTES=$((CEMU_VLLM_FDM_DATA_BYTES + bank_extra))
fi
modprobe nvidia_uvm
clock=/sys/devices/system/clocksource/clocksource0/current_clocksource
echo hpet > "$clock"
test "$(cat "$clock")" = hpet
python - "$launch_profile" "$prompt_length" <<'PY'
import json
import os
import sys
from pathlib import Path
from vllm_adapter.experiment import checkpoint_config, validate_local_snapshot
from vllm_adapter.model_config import model_geometry
from cemu_flexgen.sparf_group_capacity import grouped_attention_reserve_bytes
from experiments.pwrite_stack_trace import EVENTS
from native_kv_client import LinuxTransport, require_fresh_namespace
import _cemu_client
import torch
transport = LinuxTransport('/dev/ng0n1')
try:
    require_fresh_namespace(transport)
finally:
    transport.close()
assert getattr(_cemu_client, 'IO_PROFILE_VERSION', 0) == 1, 'Rebuild the Guest client before tracing'
assert torch.cuda.is_available(), 'Guest CUDA unavailable'
config = json.loads(Path('/root/cemu-logs/device-config.json').read_text())
nand = next(ns['parameters'] for ns in config['namespaces'] if ns['type'] == 'nvm')
smoke = sys.argv[1] == 'smoke'
if not smoke:
    assert (nand['nchs'], nand['luns_per_ch'], nand['pg_rd_lat']) == (8, 4, 11703)
validate_local_snapshot(os.environ['CEMU_VLLM_MODEL_DIR'])
checkpoint = checkpoint_config(os.environ['CEMU_VLLM_MODEL_DIR'])
layers, heads, kv_heads, dim, _ = model_geometry(checkpoint)
if sys.argv[1] == 'b16-p1024-d16':
    from cemu_flexgen.sparf_group_capacity import plan_group_capacity
    batch = int(os.environ['CEMU_VLLM_RUN_BATCH'])
    max_tokens = int(sys.argv[2]) + 17
    pool = plan_group_capacity(num_layers=layers, batch_size=batch, num_kv_heads=kv_heads,
        head_dim=dim, element_bytes=2, page_bytes=4096, channels_per_page=8, max_seq_len=max_tokens)
    settings = dict(line.split('=', 1) for line in Path('/root/cemu-logs/launch-settings.txt').read_text().splitlines() if '=' in line)
    assert pool.pages <= int(settings['native_page_limit']), 'Workload exceeds native NVM page limit'
    assert pool.pool_bytes <= int(Path('/sys/class/block/nvme0n1/size').read_text()) * 512, 'NVM too small'
    gpu_blocks = ((max_tokens + 15) // 16) * batch + 1
    print(f'B{batch} native KV logical pages: {pool.pages}; GPU compatibility KV cache: '
          f'{gpu_blocks * 16 * layers * kv_heads * dim * 4 / 2**30:.2f} GiB (excludes weights and activations)')
if not smoke and int(sys.argv[2]) + 17 > checkpoint['max_position_embeddings']:
    sys.exit('Prompt plus 17 output tokens exceeds checkpoint context')
required = int(os.environ['CEMU_VLLM_FDM_DATA_BYTES']) + int(os.environ['CEMU_VLLM_FDM_META_BYTES']) + grouped_attention_reserve_bytes(
    attention_slots=1, batch_size=1 if smoke else int(os.environ['CEMU_VLLM_RUN_BATCH']), query_heads=heads, kv_heads=kv_heads, head_dim=dim,
    element_bytes=2, max_seq_len=128 if smoke else int(sys.argv[2]) + 17, top_r=dim if smoke else min(16, dim), compression_ratio=1 if smoke else 8)
space = os.statvfs('/mnt/fdm0')
available = space.f_bavail * space.f_frsize if space.f_blocks else int(
    Path('/sys/class/block/nvme0m2/size').read_text()) * 512
assert available >= required, 'Insufficient empty FDM capacity'
if os.environ['CEMU_VLLM_STACK_TRACE'] == '1':
    root = Path('/sys/kernel/tracing/events')
    assert all((root / event / 'enable').exists() for event in EVENTS), 'Missing Guest tracepoints'
print('Guest GPU:', torch.cuda.get_device_name(0), 'required FDM bytes:', required, flush=True)
PY
if [[ ${CEMU_VLLM_KV_PACK:-direct} == gpu_prefill ]]; then
    python -m unittest -v test_gpu_prefill_packet
fi
if [[ "$launch_profile" == smoke ]]; then
    smoke_prefix=${run_prefix%-b8-p*-d16}
    smoke_run=$(mktemp -d "/root/cemu-logs/$smoke_prefix-smoke.XXXXXX")
    echo "Functional smoke directory: $smoke_run"
    if (( csds > 1 )); then
        export CEMU_FDM_IO_MODE=sync CEMU_IO_BACKEND=ioctl CEMU_KV_REUSE_VM=1
        export CEMU_VLLM_KV_PACK=gpu_prefill CEMU_VLLM_DECODE_APPEND=layer
        python -m vllm_adapter.dual_smoke "$smoke_run" "$CEMU_VLLM_MODEL_DIR" 2>&1 | tee "$smoke_run/driver.log"
        exit 0
    fi
    python -m vllm_adapter.llama_smoke "$smoke_run" "$ADAPTER" "$CEMU_VLLM_MODEL_DIR" \
        2>&1 | tee "$smoke_run/driver.log"
    exit 0
fi
run=$(mktemp -d "/root/cemu-logs/$run_prefix.XXXXXX")
echo "Experiment directory: $run"
exec > >(tee "$run/driver.log") 2>&1
cp -- "$settings" /root/cemu-logs/device-config.json "$run/"
printf 'fdm_io_mode=%s\nio_backend=%s\nasync_max_inflight=%s\n' \
    "$CEMU_FDM_IO_MODE" "$CEMU_IO_BACKEND" "${CEMU_FDM_MAX_INFLIGHT:-2}" > "$run/workload-settings.txt"
printf 'model=%s\n' "$model" >> "$run/workload-settings.txt"
printf 'fdm_kv_protocol=%s\nfdm_fragment_bytes=%s\n' \
    fragment "$CEMU_FDM_FRAGMENT_BYTES" >> "$run/workload-settings.txt"
printf 'prompt_length=%s\nbatch_size=%s\nmax_num_batched_tokens=%s\n' "$prompt_length" "$batch_size" "$token_budget" >> "$run/workload-settings.txt"
printf 'sync_banks=%s\n' "${CEMU_FDM_SYNC_BANKS:-0}" >> "$run/workload-settings.txt"
printf 'kv_pack_mode=%s\n' "${CEMU_VLLM_KV_PACK:-direct}" >> "$run/workload-settings.txt"
printf 'decode_append=%s\n' "${CEMU_VLLM_DECODE_APPEND:-sequence}" >> "$run/workload-settings.txt"
printf 'batch_mean=%s\n' "${CEMU_VLLM_BATCH_MEAN:-0}" >> "$run/workload-settings.txt"
if [[ ${CEMU_FDM_LARGE_FRAGMENTS:-0} == 1 ]]; then
    source "$repo/femu-scripts/fdm-fragment-queue.sh"
    fdm_raise_fragment_queue /sys/class/nvme/nvme0 "$CEMU_FDM_FRAGMENT_BYTES" "$run/workload-settings.txt"
fi
printf 'fdm_meta_bytes=%s\nfdm_data_bytes=%s\n' \
    "$CEMU_VLLM_FDM_META_BYTES" "$CEMU_VLLM_FDM_DATA_BYTES" | tee -a "$run/workload-settings.txt"
if [[ -f /root/cemu-logs/host-execution-context.json ]]; then
    cp -- /root/cemu-logs/host-execution-context.json "$run/"
fi
python - "$ADAPTER/experiments/configs/opt13b_sparf_1csd.json" "$CEMU_VLLM_MODEL_DIR" "$run/runtime.json" "$prompt_length" "$batch_size" <<'PY'
from vllm_adapter.experiment import write_b8_runtime
import sys
write_b8_runtime(*sys.argv[1:4], prompt_length=int(sys.argv[4]), batch_size=int(sys.argv[5]))
PY
unset CEMU_PROFILE_INTERVALS CEMU_PWRITE_PACKET_TRACE
if [[ -n ${1:-} ]]; then
    cp -- "$1" "$run/softmax.json"
else
    calibration_batches=("$batch_size")
    if (( dual_perf )); then calibration_batches+=("$((batch_size / csds))"); fi
    python -u "$ADAPTER/experiments/bench_softmax_ratio.py" \
        --config "$run/runtime.json" --device cuda:0 --batch-sizes "${calibration_batches[@]}" \
        --prompt-length "$prompt_length" --decode-steps 16 --compression-ratio 8 \
        --output "$run/softmax.json"
fi
python - "$run" "$ADAPTER" "$prompt_length" <<'PY'
import json
import os
from pathlib import Path
import sys
from opt_inputs import prepare_prompt
from vllm_adapter.experiment import checkpoint_config
from vllm_adapter.model_config import model_geometry
from vllm_adapter.session import Config, load_runtime
root, adapter = map(Path, sys.argv[1:3])
prompt_length = int(sys.argv[3])
model = Path(os.environ['CEMU_VLLM_MODEL_DIR'])
_, heads, _, dim, _ = model_geometry(checkpoint_config(model))
config = json.loads((adapter / 'experiments/configs/vllm_opt13b_b8_p1024_d16.json').read_text())
config["top_r"] = min(config["top_r"], dim)
settings = dict(line.split('=', 1) for line in (root / 'launch-settings.txt').read_text().splitlines() if '=' in line)
batch = int(os.environ['CEMU_VLLM_RUN_BATCH'])
config.update(request_capacity=batch, fixed_batch_size=batch,
              max_tokens=prompt_length + 17, runtime_config=str(root / 'runtime.json'), softmax_ratio_file=str(root / 'softmax.json'),
              fdm_directory='/mnt/fdm0/' + root.name, program_path=settings['program'],
              aggregate_program=str(Path(settings['program']).with_name('fdm_kv_aggregate.so')),
              meta_bytes=int(os.environ['CEMU_VLLM_FDM_META_BYTES']),
              data_bytes=int(os.environ['CEMU_VLLM_FDM_DATA_BYTES']))
load_runtime(Config(**config)).softmax_ratios.require_sparf(batch, heads, prompt_length, 16, 8)
(root / 'adapter.json').write_text(json.dumps(config, indent=2) + '\n')
prompt, _ = prepare_prompt(model, batch, prompt_length, 16)
(root / 'prompt.json').write_text(json.dumps(prompt.tolist()) + '\n')
PY
if (( dual_perf )); then
    python -u -m vllm_adapter.dual_b32 "$run" "$CEMU_VLLM_MODEL_DIR"
    exit 0
fi
record=()
profile=basic
if [[ "$trace" == 1 ]]; then
    profile=detailed
    if [[ "$CEMU_FDM_IO_MODE" == sync ]]; then
        record=(python -u "$ADAPTER/experiments/pwrite_stack_trace.py" record --output "$run/trace" --)
    fi
fi
if [[ "$CEMU_FDM_IO_MODE" == async && "$trace" == 1 ]]; then
    export CEMU_URING_TRACE="$run/uring"
    export CEMU_PWRITE_PACKET_TRACE="$run/application-packets.jsonl"
else
    unset CEMU_URING_TRACE
fi
kv_round_begin
"${record[@]}" python -u -m vllm_adapter.run \
    --config "$run/adapter.json" --model "$CEMU_VLLM_MODEL_DIR" \
    --prompt-token-ids "$run/prompt.json" --max-tokens 17 --max-num-batched-tokens "$token_budget" \
    --profile "$profile" --output "$run/result.json" \
    2>&1 | tee "$run/run.log"
printf '[vllm-clock] final=%s\n' "$(cat "$clock")" | tee -a "$run/run.log"
test "$(cat "$clock")" = hpet
kv_copy_trace device-timeline.jsonl
if [[ "$trace" == 1 ]]; then
    kv_copy_trace fdm-io-device.jsonl
fi
if [[ -n $(sed -n 's/^fdm_slot_trace=//p' "$settings") ]]; then
    kv_copy_trace fdm-slots.jsonl
fi
if [[ -f "$run/fdm-slots.jsonl" ]]; then
    python "$ADAPTER/experiments/analyze_fdm_fragments.py" "$run/fdm-slots.jsonl" \
        --output "$run/fragment-summary.json" --latest-session --require-complete | tee "$run/fragment-analysis.txt"
fi
if [[ "$CEMU_FDM_IO_MODE" == async ]]; then
    if [[ "$trace" == 1 ]]; then
        python "$ADAPTER/experiments/analyze_uring_trace.py" "$run"/uring.*.jsonl \
            --output "$run/uring-summary.json" | tee "$run/uring-analysis.txt"
    fi
    echo '[async-io] Submission timing is not syscall completion latency; raw traces retained, synchronous pwrite attribution skipped.'
fi
python "$ADAPTER/experiments/analyze_sparf_autonomous.py" "$run/device-timeline.jsonl" \
    --latest-session --min-tokens "$((prompt_length + 1))" --max-tokens "$((prompt_length + 16))" \
    --require-read-diagnostics --require-native-read-reference \
    --output "$run/read-requests.json" --read-summary "$run/read-summary.json" \
    --read-loss-summary "$run/read-loss.json" --boundary-summary "$run/boundaries.json" \
    2>&1 | tee "$run/analysis.txt"
python - "$run/result.json" "$prompt_length" <<'PY'
import json
import os
import sys
from pathlib import Path
from vllm_adapter.experiment import checkpoint_config
from vllm_adapter.model_config import model_geometry
result = json.load(open(sys.argv[1]))
prompt_length = int(sys.argv[2])
layers, _, kv_heads, _, _ = model_geometry(checkpoint_config(os.environ['CEMU_VLLM_MODEL_DIR']))
drain = result['drain'][0]
stats = drain['statistics']
assert result['request_admission'] == 'barrier'
batch = int(os.environ['CEMU_VLLM_RUN_BATCH'])
assert len(result['outputs']) == batch and all(len(row['token_ids']) == 17 for row in result['outputs'])
assert all(len(row['prompt_token_ids']) == prompt_length for row in result['outputs'])
assert result['timing']['phases']['prefill']['steps'] == 1
assert result['timing']['phases']['decode']['steps'] == 16
assert result['timing']['phases']['mixed']['steps'] == 0
assert drain['attention_exec_count'] == layers * 16
assert stats['protocol'] == 'fragment'
grouped = os.environ.get('CEMU_VLLM_DECODE_APPEND', 'sequence') == 'layer'
assert stats.get('client_grouped_decode_packets', 0) == (layers * 16 if grouped else 0)
assert stats['client_append_commands'] == batch * layers + (1 if grouped else batch) * layers * 16
assert stats['device_append_command_unit'] == 'fragment'
assert stats['device_fragment_commands'] == stats['append_commands'] > 0
print(f"protocol={stats['protocol']}; application APPEND packets={stats['client_append_commands']}; "
      f"device APPEND commands={stats['append_commands']}; fragments={stats['device_fragment_commands']}")
fragment_summary = Path(sys.argv[1]).with_name('fragment-summary.json')
if fragment_summary.is_file():
    fragments = json.loads(fragment_summary.read_text())
    assert not fragments['issues']
    assert fragments['append_commands'] == stats['device_fragment_commands']
    assert fragments['drain_commands'] == 1
assert stats['client_appended_head_tokens'] == batch * layers * kv_heads * (prompt_length + 16)
if os.environ.get('CEMU_VLLM_KV_PACK') == 'gpu_prefill':
    assert stats['client_kv_pack_mode'] == 'gpu_prefill'
    assert stats['client_gpu_prefill_packets'] == batch * layers
    print(f"GPU-packed Prefill APPENDs: {stats['client_gpu_prefill_packets']}")
assert stats['sealed'] == 1 and stats['failed'] == 0
assert all(stats[name] == 0 for name in ('staged_pages', 'inflight_blocks', 'pending_ready_ns'))
assert result['device_timing']['available'], result['device_timing']
assert result['device_timing']['compute_union_seconds'] > 0, 'Missing modeled compute budget'
print('Workload/drain/timing coverage passed; this does not certify full-model numerical accuracy.')
PY
if [[ ${CEMU_VLLM_SYNC_DELIVERY:-0} == 1 ]]; then
    python "$ADAPTER/experiments/sync_kv_delivery.py" "$run" --require-ready --prefill-costs | tee "$run/delivery.txt"
fi
kv_round_finish python
printf '\nExperiment complete: %s\n' "$run"
