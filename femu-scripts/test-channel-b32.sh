#!/bin/bash
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
case "${1:-}" in
host)
    layout=${2:?expected 0 for inline or 1 for deferred}
    [[ $EUID == 0 && $layout =~ ^[01]$ ]]
    ws=$(dirname "$repo")
    parent=${CEMU_NATIVE_TEST_PARENT:-$ws/cemu-logs/channel-b32-$layout}
    mkdir -p "$parent"
    avail=$(df -B1 --output=avail "$parent" | tail -1)
    if (( avail < 35 * 1024**3 )); then
        echo "输出盘可用空间不足 35 GiB；请先腾空间或指定 CEMU_NATIVE_TEST_PARENT。未启动 Guest。" >&2
        exit 1
    fi
    calibration=${CHANNEL_B32_CALIBRATION:?Set CHANNEL_B32_CALIBRATION to the OPT-13B B32/P512 calibration JSON}
    install -m 0644 -- "$calibration" "$repo/build/channel-b32-softmax.json"
    export CEMU_NATIVE_TEST_PARENT=$parent CEMU_FDM_DEFER_CHANNEL_K=$layout
    export CEMU_FDM_FRAGMENT_COPY_ONLY=on CEMU_NATIVE_SLOT_TRACE=1 CEMU_SPARF_ASYNC_BEGIN=1
    export CEMU_VLLM_MODEL=OPT-13B CEMU_VLLM_TEST_PROFILE=b16-p1024-d16
    export CEMU_NATIVE_KERNEL="$ws/linux-cemu/arch/x86/boot/bzImage"
    exec bash "$repo/femu-scripts/run-vllm-opt-test.sh"
    ;;
guest)
    queue=/sys/class/nvme/nvme0/nvme0n1/queue/io_timeout
    old=$(cat "$queue")
    trap 'echo "$old" > "$queue"' EXIT
    if (( old < 180000 )); then echo 180000 > "$queue"; fi
    export CEMU_VLLM_DECODE_APPEND=layer CEMU_VLLM_BATCH_MEAN=1
    export CEMU_VLLM_FIXED_SOFTMAX="$repo/build/channel-b32-softmax.json"
    bash "$repo/femu-scripts/vllm-kv-trace-suite.sh" both 512
    ;;
*) echo "Usage: bash $0 host 0|1 (Host, sudo), or guest (Guest, root)" >&2; exit 2 ;;
esac
