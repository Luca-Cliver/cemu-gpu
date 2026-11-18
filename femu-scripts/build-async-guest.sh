#!/bin/bash
set -euo pipefail
export LC_ALL=C LANG=C
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
kernel=$(dirname -- "$repo")/linux-cemu
jobs=${CEMU_BUILD_JOBS:-8}
[[ "$jobs" =~ ^[1-9][0-9]*$ ]] || { echo 'Invalid CEMU_BUILD_JOBS' >&2; exit 1; }
if grep -qx 'CONFIG_MODULE_SIG_FORCE=y' "$kernel/.config"; then
    echo 'This unsigned Guest module workflow cannot be used with enforced module signing.' >&2
    exit 1
fi
make -C "$repo/build" -j"$jobs"
make -C "$repo/tests/cemu/kernel" ../build/fdm_kv_aggregate.so ../build/sparf_attention_devptr.so
make -C "$kernel" -j"$jobs" bzImage modules
release=$(cat "$kernel/include/config/kernel.release")
stage=$(mktemp -d "$repo/build/guest-modules-stage.XXXXXX")
trap 'rm -rf -- "$stage"' EXIT
# 只影响安装阶段，不修改 .config/ABI；避免空签名密钥造成 sign-file 失败。
make -C "$kernel" modules_install INSTALL_MOD_PATH="$stage" INSTALL_MOD_STRIP=1 \
    CONFIG_MODULE_SIG_ALL= DEPMOD=/bin/true
bundle="$repo/build/guest-modules-${release}.tar.gz"
tar -C "$stage/lib/modules/$release" -czf "$bundle.tmp" \
    kernel modules.order modules.builtin modules.builtin.modinfo
mv -- "$bundle.tmp" "$bundle"
python3 - "$kernel" "$bundle" <<'PY'
import hashlib
import json
from pathlib import Path
import re
import sys
kernel, archive = map(Path, sys.argv[1:])
digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
manifest = dict(release=(kernel / 'include/config/kernel.release').read_text().strip(),
    uts_version=re.search(r'"(.*)"', (kernel / 'include/generated/utsversion.h').read_text())[1],
    symvers_sha256=digest(kernel / 'Module.symvers'),
    bzimage_sha256=digest(kernel / 'arch/x86/boot/bzImage'), archive_sha256=digest(archive))
archive.with_suffix(archive.suffix + '.json').write_text(json.dumps(manifest, indent=2) + '\n')
PY
printf '\nGuest modules: %s\nBoot kernel: %s\n' "$bundle" "$kernel/arch/x86/boot/bzImage"
echo 'Stop rebuilding this kernel tree while the Guest uses it for DKMS.'
