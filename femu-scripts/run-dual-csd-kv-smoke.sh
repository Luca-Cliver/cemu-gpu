#!/bin/bash
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
workspace=$(dirname "$repo")
qemu=${CEMU_QEMU_BINARY:-$repo/build/qemu-system-x86_64}
image_tool=${CEMU_QEMU_IMG:-$repo/build/qemu-img}
kernel=${CEMU_NATIVE_KERNEL:-$workspace/linux-cemu/arch/x86/boot/bzImage}
initrd=${CEMU_NATIVE_INITRD:-$workspace/dqib_amd64-pc/initrd}
os_image=$(realpath -e "${CEMU_NATIVE_OS_IMAGE:-$workspace/cemu-vllm-runtime/guest.qcow2}")
config="$repo/tests/cemu/instattention/experiments/configs/fdm_opt13b_smoke.json"
for file in "$kernel" "$initrd" "$config" "$repo/tests/cemu/build/"{fdm_kv_aggregate,sparf_attention}.so; do
    [[ -r $file ]] || { echo "Missing $file" >&2; exit 1; }
done
case ${CEMU_DUAL_ACCEL:-kvm} in
    kvm) machine=q35,accel=kvm; cpu=host ;;
    tcg) machine=q35,accel=tcg; cpu=Nehalem ;;
    *) echo 'Expected CEMU_DUAL_ACCEL=kvm or tcg' >&2; exit 1 ;;
esac
parent=${CEMU_NATIVE_TEST_PARENT:-$workspace/cemu-logs}
mkdir -p "$parent"
run=$(mktemp -d "$(realpath "$parent")/dual-csd-kv.XXXXXX")
"$image_tool" create -q -f qcow2 -F qcow2 -b "$os_image" "$run/guest.qcow2"
cd "$run"
ln -s "$repo/tests/cemu/build" operators
devices=()
for disk in a b; do
    python3 - "$config" "$disk" <<'PY'
import json
import sys
from pathlib import Path

source, disk = sys.argv[1:]
config = json.loads(Path(source).read_text())
config["parameters"]["serial"] = "dual-kv-" + disk
Path(disk + ".json").write_text(json.dumps(config, indent=2) + "\n")
PY
    devices+=(-device "femu,ftl_mode=instattention,config_file=$run/$disk.json,nvm_backend_file=$run/$disk.img")
done
echo "Run: $run (two fresh sparse NVM files; disposable Guest overlay; no GPU)"
echo 'At the Guest root shell: mkdir -p /root/CEMU; mount -t 9p -o ro,trans=virtio,version=9p2000.L cemusrc /root/CEMU'
echo 'Then: bash /root/CEMU/femu-scripts/dual-csd-kv-guest-test.sh'
env CEMU_CUDA_SYNC=0 CEMU_FDM_DEFER_CHANNEL_K=1 CEMU_FDM_SLOT_TRACE="$run/slots.jsonl" \
    "$qemu" -machine "$machine" -cpu "$cpu" -smp 2 -m 2G -nographic -nic none \
    -kernel "$kernel" -initrd "$initrd" -append 'root=LABEL=rootfs console=ttyS0 rw init=/bin/bash cemu_dual_kv=1' \
    -drive "file=$run/guest.qcow2,if=virtio,format=qcow2" "${devices[@]}" \
    -fsdev "local,path=$repo,security_model=none,readonly=on,id=cemusrc" \
    -device virtio-9p-pci,fsdev=cemusrc,mount_tag=cemusrc 2>&1 | tee "$run/console.log"
