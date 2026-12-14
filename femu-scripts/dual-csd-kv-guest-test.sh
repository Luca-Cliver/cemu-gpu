#!/bin/bash
set -euo pipefail
mountpoint -q /proc || mount -t proc proc /proc
[[ $EUID == 0 ]] && grep -qw cemu_dual_kv=1 /proc/cmdline || {
    echo 'Run only in the dedicated dual-CSD smoke Guest.' >&2; exit 1;
}
mountpoint -q /sys || mount -t sysfs sysfs /sys
exec 9>/run/cemu-kv-experiment.lock
flock -n 9 || { echo 'Another KV experiment is running.' >&2; exit 1; }
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
adapter="$repo/tests/cemu/instattention"
python=${CEMU_DUAL_PYTHON:-/root/vllm-cu129/.venv/bin/python}
build=${CEMU_CLIENT_BUILD_DIR:-/root/cemu-vllm-build}
cmake -S "$adapter" -B "$build" -DPython3_EXECUTABLE="$python" -DBUILD_TESTING=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build "$build" --target _cemu_client -j2
export PYTHONPATH="$build:$adapter/python" CEMU_FDM_IO_MODE=sync CEMU_IO_BACKEND=ioctl
export CEMU_KV_REUSE_VM=1 CEMU_FDM_SYNC_BANKS=1 CEMU_FDM_FRAGMENT_BYTES=66048
controllers=()
for disk in a b; do
    matches=()
    for entry in /sys/class/nvme/nvme*; do
        if [[ $(cat "$entry/subsysnqn") == "nqn.2019-08.org.qemu:dual-kv-$disk" ]]; then
            matches+=("${entry##*/}")
        fi
    done
    [[ ${#matches[@]} == 1 ]] || { echo "Missing or ambiguous dual-kv-$disk" >&2; exit 1; }
    ctrl=${matches[0]}
    index=${ctrl#nvme}
    for ns in 1 3; do
        [[ -c /dev/ng${index}n$ns && /sys/class/nvme-generic/ng${index}n$ns -ef /sys/class/nvme/$ctrl/ng${index}n$ns ]] ||
            { echo "Wrong namespace for $ctrl: ng${index}n$ns" >&2; exit 1; }
    done
    [[ -b /dev/${ctrl}m2 && -c /dev/${ctrl}c3 ]] || { echo "Missing FDM/control for $ctrl" >&2; exit 1; }
    target="/mnt/dual-kv-$disk"
    mkdir -p "$target"
    mountpoint -q "$target" || mount -t fdmfs "/dev/${ctrl}m2" "$target"
    [[ $(findmnt -n -o SOURCE,FSTYPE -M "$target" | xargs) == "/dev/${ctrl}m2 fdmfs" &&
       -z $(find "$target" -mindepth 1 -print -quit) ]] || { echo "Wrong or nonempty $target" >&2; exit 1; }
    controllers+=("$index")
done
"$python" -u "$adapter/experiments/dual_csd_kv_smoke.py" "${controllers[@]}"
exec "$python" -u "$adapter/experiments/dual_csd_adapter_check.py" "${controllers[@]}"
