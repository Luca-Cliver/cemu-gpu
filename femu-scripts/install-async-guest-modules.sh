#!/bin/bash
set -euo pipefail
export LC_ALL=C LANG=C
[[ $(id -u) == 0 && -c /dev/nvme0c3 && -b /dev/nvme0m2 ]] || {
    echo 'Run only inside the CEMU Guest as root, never on the Host.' >&2; exit 1;
}
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
mkdir -p /mnt/linux-cemu
mountpoint -q /mnt/linux-cemu || mount -t 9p -o ro,trans=virtio,version=9p2000.L linuxsrc /mnt/linux-cemu
kernel=/mnt/linux-cemu
if [[ -r /sys/module/module/parameters/sig_enforce ]] &&
   grep -Eq '^(Y|1)$' /sys/module/module/parameters/sig_enforce; then
    echo 'Guest enforces module signatures; do not install this unsigned module bundle.' >&2
    exit 1
fi
release=$(uname -r)
archive="$repo/build/guest-modules-${release}.tar.gz"
python3 - "$kernel" "$archive" <<'PY'
import hashlib
import json
import os
from pathlib import Path
import sys
kernel, archive = map(Path, sys.argv[1:])
manifest = json.loads(archive.with_suffix(archive.suffix + '.json').read_text())
assert manifest['release'] == os.uname().release, 'Kernel release mismatch'
assert manifest['uts_version'] == os.uname().version, 'Running kernel is not this build; reboot using the new bzImage'
for path, key in ((kernel / 'Module.symvers', 'symvers_sha256'),
                  (kernel / 'arch/x86/boot/bzImage', 'bzimage_sha256'), (archive, 'archive_sha256')):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest[key], f'Build/archive changed: {path}'
PY
if lsmod | awk '{print $1}' | grep -E '^(nvidia|drm)' >/dev/null; then
    echo 'GPU/DRM modules are already loaded. Do not replace live modules; reboot the Guest without loading NVIDIA first.' >&2
    exit 1
fi
command -v dkms >/dev/null
version=${CEMU_GUEST_NVIDIA_VERSION:-550.163.01}
if [[ ! -d "/usr/src/nvidia-current-$version" ]]; then
    echo "Missing /usr/src/nvidia-current-$version; check dkms status and set CEMU_GUEST_NVIDIA_VERSION." >&2
    exit 1
fi
backup=$(mktemp -d /root/cemu-modules-backup.XXXXXX)
modules="/lib/modules/$release"
mkdir -p "$modules"
if [[ -d "$modules/kernel" ]]; then mv -- "$modules/kernel" "$backup/kernel"; fi
if [[ -d "$modules/updates/dkms" ]]; then cp -a -- "$modules/updates/dkms" "$backup/dkms"; fi
for name in modules.order modules.builtin modules.builtin.modinfo; do
    if [[ -f "$modules/$name" ]]; then cp -a -- "$modules/$name" "$backup/"; fi
done
printf 'Backup: %s\n' "$backup"
tar -xzf "$archive" -C "$modules"
ln -sfn "$kernel" "$modules/build"
ln -sfn "$kernel" "$modules/source"
depmod -a "$release"
dkms build --force -m nvidia-current -v "$version" -k "$release"
dkms install --force -m nvidia-current -v "$version" -k "$release"
depmod -a "$release"
modprobe nvidia
modprobe nvidia_uvm
nvidia-smi -L
echo 'Matching in-tree modules and NVIDIA DKMS installed. Guest GPU check passed.'
