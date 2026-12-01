#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
kernel=${1:?Usage: bash test-fdmfs-ssd-image.sh /path/to/bzImage /path/to/kernel-build/usr/gen_init_cpio}
cpio=${2:?missing gen_init_cpio}
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
mkdir "$tmp/linux"
cp "$repo/../linux-cemu/include/uapi/linux/"{fdm_ssd_sink,cemu_fdm}.h "$tmp/linux/"
cc -D_GNU_SOURCE -static -O2 -I"$tmp" \
    "$repo/tests/cemu/instattention/guest/test_ssd_prefill.c" -o "$tmp/test"
truncate -s 32M "$tmp/scratch.img"
sgdisk -n 1:2048:0 -c 1:CEMU-KV-SCRATCH "$tmp/scratch.img" >/dev/null
cat > "$tmp/init" <<'INIT'
#!/bin/busybox sh
set -eu
export PATH=/bin
/bin/busybox --install -s /bin
mount -t devtmpfs none /dev
mount -t sysfs none /sys
for attempt in 1 2 3 4 5; do test ! -b /dev/nvme0n1p1 || break; sleep 1; done
if mount -t fdmfs_ssd -o scratch /dev/nvme0n1 /mnt; then exit 1; fi
mount -t fdmfs_ssd -o scratch /dev/nvme0n1p1 /mnt
/test
umount /mnt
echo FDM_SSD_SMOKE_DONE
poweroff -f
INIT
cat > "$tmp/list" <<LIST
dir /bin 0755 0 0
dir /mnt 0755 0 0
dir /sys 0755 0 0
dir /dev 0755 0 0
nod /dev/console 0600 0 0 c 5 1
file /bin/busybox $(command -v busybox) 0755 0 0
file /test $tmp/test 0755 0 0
file /init $tmp/init 0755 0 0
LIST
"$cpio" "$tmp/list" | gzip -1 > "$tmp/initrd.gz"
timeout 90 "$repo/build/qemu-system-x86_64" -L "$repo/pc-bios" -machine q35,accel=tcg \
    -cpu max -m 256 -display none -serial stdio -monitor none -no-reboot -nic none \
    -kernel "$kernel" -initrd "$tmp/initrd.gz" -append 'console=ttyS0 panic=1' \
    -drive "if=none,id=scratch,format=raw,file=$tmp/scratch.img" -device nvme,drive=scratch,serial=KVTEST \
    > "$tmp/boot.log" 2>&1 || { tail -60 "$tmp/boot.log"; exit 1; }
grep -q FDM_SSD_SMOKE_DONE "$tmp/boot.log" || { tail -60 "$tmp/boot.log"; exit 1; }
python3 - "$tmp/scratch.img" <<'PY'
from pathlib import Path
import struct
import sys

seen = set()
with Path(sys.argv[1]).open("rb") as image:
    image.seek((2048 + 8) * 512)
    for _ in range(6):
        header = image.read(512)
        magic, version, length, operation = struct.unpack_from("<4I", header)
        assert (magic, version, length, operation) == (0x31464b46, 1, 512, 1)
        session, generation, size, offset, count = struct.unpack_from("<5Q", header, 16)
        layer = struct.unpack_from("<I", header, 68)[0]
        assert (session, generation, size, count) == (7, 1, 12288, 4096)
        assert image.read(count) == bytes([layer * 16 + offset // 4096]) * count
        seen.add((layer, offset))
assert seen == {(layer, offset) for layer in (1, 2) for offset in (0, 4096, 8192)}
print("PASS: two pwrite calls at offset zero, six standard NVMe fragments verified on disk")
PY
