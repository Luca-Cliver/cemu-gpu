#!/bin/bash
set -euo pipefail

if [[ $(id -u) != 0 || ! -b /dev/nvme0m2 ]]; then
    echo 'Run as root inside an idle CEMU Guest with the FDM namespace.' >&2
    exit 1
fi
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
experiments=$repo/tests/cemu/instattention/experiments
mkdir -p /mnt/fdm0 /root/cemu-logs
mountpoint -q /mnt/fdm0 || mount -t fdmfs /dev/nvme0m2 /mnt/fdm0
test "$(findmnt -n -o FSTYPE /mnt/fdm0)" = fdmfs
test "$(findmnt -n -o SOURCE /mnt/fdm0)" = /dev/nvme0m2
mountpoint -q /root/cemu-logs || mount -t 9p -o trans=virtio,version=9p2000.L logsrc /root/cemu-logs
mountpoint -q /sys/kernel/tracing || mount -t tracefs tracefs /sys/kernel/tracing
clock=/sys/devices/system/clocksource/clocksource0/current_clocksource
previous=$(cat "$clock")
if [[ $previous != hpet ]]; then
    echo hpet > "$clock"
    trap 'echo "$previous" > "$clock"' EXIT
fi

run=$(mktemp -d /root/cemu-logs/fdm-pwrite.XXXXXX)
file=/mnt/fdm0/${run##*/}
bench=(python3 "$experiments/fdm_pwrite_microbench.py")
echo "Output: $run"
CEMU_IO_BACKEND=ioctl python3 "$experiments/pwrite_stack_trace.py" record --output "$run/trace" -- \
    "${bench[@]}" write "$file" "$run" "$@"
"${bench[@]}" report "$file" "$run" "$@"
