#!/bin/bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
[[ $(id -u) == 0 && -b /dev/nvme0m2 && -c /dev/ng0n3 ]] || {
    echo 'Run as root in the configured GPU CEMU Guest.' >&2; exit 1;
}
source "${CEMU_GUEST_ENV_FILE:-/root/cemu-vllm-env.sh}"
export CEMU_IO_BACKEND=ioctl CEMU_FDM_IO_MODE=sync CEMU_KV_REUSE_VM=1
export CEMU_FDM_SYNC_BANKS=${CEMU_FDM_SYNC_BANKS:-1}
export CEMU_FDM_FRAGMENT_BYTES=${CEMU_FDM_FRAGMENT_BYTES:-4198400}
source "$repo/femu-scripts/kv-experiment-round.sh"
mkdir -p /mnt/fdm0 /root/cemu-logs
mountpoint -q /mnt/fdm0 || mount -t fdmfs /dev/nvme0m2 /mnt/fdm0
mountpoint -q /root/cemu-logs || mount -t 9p -o trans=virtio,version=9p2000.L logsrc /root/cemu-logs
mountpoint -q /sys/kernel/tracing || mount -t tracefs tracefs /sys/kernel/tracing
[[ $(findmnt -n -o SOURCE /mnt/fdm0) == /dev/nvme0m2 && $(findmnt -n -o FSTYPE /mnt/fdm0) == fdmfs ]]
[[ -z $(find /mnt/fdm0 -mindepth 1 -maxdepth 1 -print -quit) ]] || { echo 'FDM is not empty.' >&2; exit 1; }
settings=/root/cemu-logs/launch-settings.txt
for field in program fdm_io_trace fdm_slot_trace; do
    grep -q "^${field}=." "$settings" || { echo "Missing $field in $settings" >&2; exit 1; }
done
sweep=${1:-}
probe_args=()
if [[ $sweep == --refresh-test ]]; then
    sweep=--stage-test
    probe_args=(--refresh-probe)
fi
if [[ $sweep == --copy-sweep || $sweep == --order-sweep || $sweep == --gap-test || $sweep == --stage-test ]]; then
    shift
    python -c 'import json; import sys; sys.exit(0 if json.load(open("/root/cemu-logs/host-execution-context.json"))["fdm_defer_channel_k"] else "Sweep needs Host CEMU_FDM_DEFER_CHANNEL_K=1")'
fi
if [[ $sweep == --stage-test ]]; then
    if (( ${#probe_args[@]} )); then
        test -s "$repo/tests/cemu/build/fdm_refresh_probe.so" || {
            echo 'Build the Host operator: make -C CEMU/tests/cemu/kernel kv-refresh-probe' >&2; exit 1;
        }
    elif ! grep -aFq 'threads,layer,token,vectors,' "$repo/tests/cemu/build/fdm_copy1.so"; then
        echo 'Rebuild the layer-aware Host operator: make -C CEMU/tests/cemu/kernel kv-copy-bench' >&2; exit 1;
    fi
fi
if [[ $sweep == --gap-test ]]; then
    reference=${1:?Usage: --gap-test BASELINE_DIRECTORY [--decode-gap-ms 10] [workload options]}
    shift
    for file in result.json summary.json trace/guest.trace fdm-slots.jsonl; do
        test -s "$reference/$file" || { echo "Missing baseline $reference/$file" >&2; exit 1; }
    done
fi
if [[ $sweep == --copy-sweep ]]; then
    for workers in 0 1 2 4; do
        test -s "$repo/tests/cemu/build/fdm_copy$workers.so" || {
            echo 'First build the Host operators: make -C CEMU/tests/cemu/kernel kv-copy-bench' >&2; exit 1;
        }
    done
fi
bench="$ADAPTER/experiments/kv_delivery_microbench.py"
build=${CEMU_CLIENT_BUILD_DIR:-/root/cemu-vllm-build}
cmake -S "$ADAPTER" -B "$build" -DPython3_EXECUTABLE="$(command -v python)" -DBUILD_TESTING=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build "$build" --target _cemu_client -j4
export PYTHONPATH="$build:$ADAPTER/python:$ADAPTER${PYTHONPATH:+:$PYTHONPATH}"
modprobe nvidia_uvm
clock=/sys/devices/system/clocksource/clocksource0/current_clocksource
previous=$(cat "$clock")
trap 'echo "$previous" > "$clock"' EXIT
echo hpet > "$clock"
run_round() {
    run=$(mktemp -d /root/cemu-logs/kv-delivery.XXXXXX)
    echo "Output: $run"
    cp -- "$settings" "$run/"
    kv_round_begin
    (
        source "$repo/femu-scripts/fdm-fragment-queue.sh"
        fdm_raise_fragment_queue /sys/class/nvme/nvme0 "$CEMU_FDM_FRAGMENT_BYTES" "$run/queue.txt"
        python "$ADAPTER/experiments/pwrite_stack_trace.py" record --output "$run/trace" -- \
            python "$bench" write "$run" "$@"
    )
    kv_copy_trace fdm-slots.jsonl
    kv_copy_trace fdm-io-device.jsonl
    kv_round_finish "$(command -v python)"
    python "$bench" report "$run" | tee "$run/summary.txt"
}
if [[ $sweep == --order-sweep || $sweep == --gap-test || $sweep == --stage-test ]]; then
    (
        queue_timeout=/sys/class/nvme/nvme0/nvme0n1/queue/io_timeout
        original=$(cat "$queue_timeout")
        if (( original < 180000 )); then
            trap 'echo "$original" > "$queue_timeout"' EXIT
            echo 180000 > "$queue_timeout"
        fi
        if [[ $sweep == --stage-test ]]; then
            run_round "$@" --order step-major --copy-threads 1 "${probe_args[@]}"
            echo "Decode stage report: $run/summary.txt"
            exit 0
        elif [[ $sweep == --gap-test ]]; then
            run_round --decode-gap-ms 10 "$@" --order step-major
            python "$bench" compare-gap "$reference" "$run" | tee "$run/gap-comparison.txt"
            echo "Paced run: $run"
            exit 0
        fi
        runs=()
        for order in layer-major step-major; do
            echo "40-layer synchronous Decode: $order"
            run_round "$@" --order "$order"
            runs+=("$run")
        done
        python "$bench" compare-order "${runs[@]}" | tee "${runs[0]}/order-sweep.txt"
        printf 'Order sweep directories (layer-major/step-major): %s %s\n' "${runs[@]}"
    )
elif [[ $sweep == --copy-sweep ]]; then
    runs=()
    for workers in 0 1 2 4; do
        run_round "$@" --copy-threads "$workers"
        runs+=("$run")
    done
    python "$bench" compare "${runs[@]}" | tee "${runs[0]}/copy-sweep.txt"
    printf 'Sweep directories (0/1/2/4): %s\n' "${runs[*]}"
else
    run_round "$@"
fi
