#!/bin/bash
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
case "${1:-}" in
host)
    parent=${CEMU_NATIVE_TEST_PARENT:-/data/lihan/cemu-dual-vllm}
    mkdir -p "$parent"
    (( $(df -B1 --output=avail "$parent" | tail -1) >= 64 * 1024**3 )) ||
        { echo 'Need 64 GiB free on the experiment output volume.' >&2; exit 1; }
    (( $(awk '/^MemAvailable:/ {print $2}' /proc/meminfo) >= 105 * 1024**2 )) ||
        { echo 'Need 105 GiB available Host RAM; power off the old Guest first.' >&2; exit 1; }
    export CEMU_NATIVE_TEST_PARENT=$parent CEMU_VLLM_CSDS=${CEMU_VLLM_CSDS:-2} CEMU_VLLM_MODEL=OPT-13B
    case "$CEMU_VLLM_CSDS" in 2|4) ;; *) echo "Expected two or four CSDs" >&2; exit 1 ;; esac
    export CEMU_VLLM_TEST_PROFILE=b16-p1024-d16 CEMU_FDM_DEFER_CHANNEL_K=1
    export CEMU_NATIVE_KERNEL="${CEMU_NATIVE_KERNEL:-$(dirname "$repo")/linux-cemu/arch/x86/boot/bzImage}"
    export CEMU_FDM_FRAGMENT_COPY_ONLY=on CEMU_SPARF_ASYNC_BEGIN=1
    exec bash "$repo/femu-scripts/run-vllm-opt-test.sh"
    ;;
guest|guest-group)
    export CEMU_DUAL_B32_GROUP=0
    if [[ $1 == guest-group ]]; then export CEMU_DUAL_B32_GROUP=1; fi
    mkdir -p /root/cemu-logs
    mountpoint -q /root/cemu-logs || mount -t 9p -o trans=virtio,version=9p2000.L logsrc /root/cemu-logs
    settings=/root/cemu-logs/launch-settings.txt
    csds=$(sed -n 's/^csds=//p' "$settings")
    case "$csds" in 2|4) ;; *) echo "Expected two or four CSDs" >&2; exit 1 ;; esac
    for setting in profile=b16-p1024-d16 model=OPT-13B fdm_fragment_copy_only=on; do
        grep -qx "$setting" "$settings" || { echo "Wrong VM: expected $setting" >&2; exit 1; }
    done
    saved=()
    paths=()
    restore() {
        for index in "${!paths[@]}"; do echo "${saved[index]}" > "${paths[index]}"; done
    }
    trap restore EXIT
    for ((index=0; index<csds; index++)); do
        path=/sys/class/nvme/nvme$index/nvme${index}n1/queue/io_timeout
        saved+=("$(<"$path")"); paths+=("$path")
        if (( $(<"$path") < 180000 )); then echo 180000 > "$path"; fi
    done
    export CEMU_DUAL_B32_AB=1 CEMU_VLLM_PROMPT_LENGTH=512 CEMU_VLLM_STACK_TRACE=0
    export CEMU_FDM_IO_MODE=sync CEMU_IO_BACKEND=ioctl CEMU_KV_REUSE_VM=1
    export CEMU_VLLM_KV_PACK=gpu_prefill CEMU_VLLM_DECODE_APPEND=layer CEMU_VLLM_BATCH_MEAN=1
    export CEMU_FDM_SYNC_BANKS=1 CEMU_FDM_LARGE_FRAGMENTS=1 CEMU_FDM_FRAGMENT_BYTES=4198400
    source "$repo/femu-scripts/fdm-fragment-queue.sh"
    with_peer_queues() (
        trap - EXIT
        local index=$1
        if (( index == csds )); then
            bash "$repo/femu-scripts/vllm-opt-guest-test.sh"
        else
            fdm_raise_fragment_queue "/sys/class/nvme/nvme$index" "$CEMU_FDM_FRAGMENT_BYTES" /dev/null
            with_peer_queues "$((index + 1))"
        fi
    )
    with_peer_queues 1
    ;;
*) echo "Usage: bash $0 host|guest|guest-group" >&2; exit 2 ;;
esac
