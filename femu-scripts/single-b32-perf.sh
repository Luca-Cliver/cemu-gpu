#!/bin/bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
workspace=$(dirname -- "$repo")
case "${1:-}" in
host)
    parent=${CEMU_NATIVE_TEST_PARENT:-$workspace/cemu-vllm-runtime/runs}
    mkdir -p -- "$parent"
    (( $(df -B1 --output=avail "$parent" | tail -1) >= 35 * 1024**3 )) ||
        { echo 'Need 35 GiB free on the output volume.' >&2; exit 1; }
    export CEMU_NATIVE_TEST_PARENT="$parent" CEMU_VLLM_CSDS=1 CEMU_FDM_DEFER_CHANNEL_K=1
    export CEMU_FDM_FRAGMENT_COPY_ONLY=on CEMU_NATIVE_SLOT_TRACE=1 CEMU_SPARF_ASYNC_BEGIN=1
    export CEMU_VLLM_MODEL=OPT-13B CEMU_VLLM_TEST_PROFILE=b16-p1024-d16
    export CEMU_NATIVE_KERNEL="${CEMU_NATIVE_KERNEL:-$workspace/linux-cemu/arch/x86/boot/bzImage}"
    exec bash "$repo/femu-scripts/run-vllm-opt-test.sh"
    ;;
guest)
    queue=/sys/class/nvme/nvme0/nvme0n1/queue/io_timeout
    [[ $EUID == 0 && -b /dev/nvme0m2 && -w $queue ]] ||
        { echo 'Run as root in the single-CSD CEMU Guest.' >&2; exit 1; }
    [[ ! -b /dev/nvme1m2 ]] || { echo 'Expected a single CSD.' >&2; exit 1; }
    old=$(<"$queue")
    trap 'echo "$old" > "$queue"' EXIT
    if (( old < 180000 )); then echo 180000 > "$queue"; fi
    export CEMU_VLLM_DECODE_APPEND=layer CEMU_VLLM_BATCH_MEAN=1
    bash "$repo/femu-scripts/vllm-kv-trace-suite.sh" both 512
    ;;
*) echo "Usage: bash $0 host|guest" >&2; exit 2 ;;
esac
