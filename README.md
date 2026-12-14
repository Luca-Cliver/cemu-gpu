# CEMU：从零搭建 vLLM / KV 实验环境

本仓库是 [CEMU 上游](https://github.com/cs-qyzhang/CEMU) 的实验分支，包含 FDMFS 片段写入、KV 聚合、SPARF Attention 和按 Head 分盘的 vLLM 适配层。本文以 **x86-64 Ubuntu 22.04 Host + Debian Guest + OPT-13B** 为例。主机上编译的是 **Guest 内核**，不替换物理机正在运行的内核。

## 0. 按手里的硬件选择终点

| 目标 | 需要什么 | 执行章节 | 成功标志 |
|---|---|---|---|
| 验证模拟存储路径 | CPU、KVM 或 TCG，不占 GPU，不下载模型 | 1–5 | 两条双 CSD 的 PASS |
| 一张 A100 + FPGA，先准备 vLLM | A100 可独占直通；Host CPU 模拟 CSD | 1–8，选单卡入口 | Guest CUDA、插件和 C++ 扩展检查通过 |
| 复现已有 QEMU 完整推理 | 一张 GPU 直通 Guest，**另有**一张留在 Host 做 CUDA 算子 | 1–10，选双 GPU 入口 | 单盘与分盘 greedy token 一致，再跑性能测试 |
| 真 FPGA 写板载 DRAM | 需要另外实现和验证传输后端 | 见第 11 节 | 本仓库目前没有这个验收结果 |

**GPU 数量不是 CSD 数量。** 双盘、四盘是 QEMU 模拟的控制器数量，不需要两块或四块物理 SSD。只有一张卡时，不要让 Host CUDA 和 Guest VFIO 同时占用它。若计划在物理机直接使用 A100，做到第 5 节即可，暂不绑定 VFIO。

- **Host**：物理机普通用户的 Bash。示例工作目录是 `$HOME/cemu`，可改，路径避免空格、逗号和过长的 Unix socket 路径。新终端先 `cd ~/cemu`。
- **Guest**：虚拟机串口中的 root。看到 `root@debian` 后才执行 Guest 命令；关机等待 QEMU 退出后，终端才回到 Host。
- 第一次按顺序执行。某步失败就停在该步，不跳过检查。日常运行直接看第 9、10 节。
- 这里列出的是源码对应的部署步骤，不代表新机器已实测。Guest 安装和下载需要网络；校内镜像、驱动版本、软件源和仓库访问权限需自行确认。

## 1. Host：盘点资源和安装依赖

```bash
uname -m
cat /etc/os-release
free -h
df -h "$HOME" /tmp
ls -l /dev/kvm
command -v nvidia-smi && nvidia-smi -L
```

B32 全流程分配 **64 GiB Guest RAM**，不含 Host 模拟设备、驱动和文件缓存。建议主机至少 128 GiB RAM，并检查实际可用量。多盘脚本要求 Host 可用 RAM ≥105 GiB，输出盘可用 ≥64 GiB；单盘脚本要求输出盘可用 ≥35 GiB。系统盘会扩至 80 GiB 虚拟容量，模型约 24 GiB，内核模块、源码和日志另计。建议为完整工作区预留 250 GiB 以上，重复实验另留空间。

```bash
sudo apt-get update
sudo apt-get install -y git ca-certificates curl wget xz-utils zstd bc build-essential \
  python3 python3-venv python3-pip python3-dev python3-numpy cmake ninja-build \
  pkg-config numactl psmisc pciutils kmod rsync dwarves libncurses-dev
mkdir -p "$HOME/cemu"
cd "$HOME/cemu"
```

KVM 需要 BIOS 开启 CPU 虚拟化且当前用户有权访问 `/dev/kvm`。仅 CPU 冒烟可改用 TCG；GPU 直通还要求 IOMMU 和可用的独立设备组。不要为此替换 Host 内核或自动解绑设备。

## 2. Host：取得同一套源码

使用本项目的三个 fork，**不要**把上游原版内核和这里的 QEMU 混用。下面假设 GitHub SSH 已配置；也可换成有权限的 HTTPS 地址。已有目录不要重复克隆或覆盖，先检查 `git status -sb`。

```bash
cd ~/cemu
git clone -b main git@github.com:Luca-Cliver/cemu-gpu.git CEMU
git clone -b main git@github.com:Luca-Cliver/linux-cemu-gpu.git linux-cemu
git clone -b main --recurse-submodules git@github.com:Luca-Cliver/ubpf-cemu-gpu.git ubpf-cemu
git -C ubpf-cemu submodule update --init --recursive
sudo bash CEMU/femu-scripts/pkgdep.sh
```

目录名和相对位置参与构建，例如 [FEMU 的 Meson 文件](hw/femu/meson.build) 直接引用相邻的 `ubpf-cemu/build`。不要把三个仓库嵌套在一起。

```text
~/cemu/
├── CEMU/                     QEMU、设备算子、Guest 客户端、vLLM 适配层
├── linux-cemu/               Linux 6.8、FDMFS、块层和 NVMe 扩展
├── ubpf-cemu/                uBPF 静态库
├── dqib_amd64-pc/            下载的原始 Debian 系统盘和 initrd
├── cemu-vllm-runtime/        可长期复用的 guest.qcow2、每轮独立的 runs/
├── vllm/                     第 6 节，带 .git 的源码仓库
└── models/OPT-13B/           第 6 节，模型权重和 tokenizer
```

### 2.1 尚未推送时：可选的离线补丁

如果已经从远端取得多盘和聚合 ABI v3，跳过本节。旧基线 `872fdfa85` 不包含全部文件；单独复制 README、只做 `git diff` 或搬几个旧的二进制文件都不够。以下针对当前 **只有 CEMU 有改动** 的情况。先在旧机检查 `git -C CEMU status --short` 和 `git -C CEMU diff HEAD`；确认没有凭证、个人配置或无关修改后再打包。

**旧 Host**：用临时 Git 索引把已跟踪的改动和指定目录下的新文件一起导出，不改真实暂存区，不提交。检查打印的文件清单；本轮新增文件中应有 `fdm_kv_channel.h` 和 `serial_heads.py`，不应出现镜像、日志、私钥、模型或 `cemu_dump_config_*`。

```bash
cd ~/cemu
(
  set -eu
  umask 077
  out=$(mktemp -d "$PWD/cemu-transfer.XXXXXX")
  cd CEMU
  git rev-parse HEAD > "$out/base.sha"
  export GIT_INDEX_FILE="$out/transfer.index"
  git read-tree HEAD
  git add -u -- .
  git add -- femu-scripts tests/cemu/kernel tests/cemu/instattention
  git diff --cached --name-status HEAD
  git diff --cached --binary HEAD > "$out/cemu.patch"
  test -s "$out/cemu.patch"
  (cd "$out" && sha256sum base.sha cemu.patch > SHA256SUMS)
  echo "$out"
)
```

通过可信的私有渠道只传 `base.sha`、`cemu.patch`、`SHA256SUMS` 三个文件到新机的 `~/cemu/transfer/`。不要传 `transfer.index`。**新 Host** 在第 2 节刚克隆的干净 CEMU 中执行：

```bash
cd ~/cemu
(
  set -eu
  (cd transfer && sha256sum -c SHA256SUMS)
  test -z "$(git -C CEMU status --porcelain)"
  test "$(git -C CEMU rev-parse HEAD)" = "$(cat transfer/base.sha)"
  git -C CEMU apply --check ../transfer/cemu.patch
  git -C CEMU apply ../transfer/cemu.patch
  git -C CEMU status -sb
)
```

如果版本不一致或补丁检查失败，停止并核对两机版本，不强制覆盖。应用后新机出现未提交文件是预期行为。此时再安装第 2 节的依赖或确认已安装。

### 2.2 两种方式都要核对

```bash
(
  set -eu
  for repo in CEMU linux-cemu ubpf-cemu; do
    echo "=== $repo ==="
    git -C "$repo" rev-parse HEAD
    git -C "$repo" status -sb
  done
  git -C ubpf-cemu submodule status --recursive
  for file in tests/cemu/kernel/fdm_kv_channel.h \
    tests/cemu/instattention/python/vllm_adapter/serial_heads.py \
    femu-scripts/run-dual-csd-kv-smoke.sh femu-scripts/dual-csd-kv-guest-test.sh \
    femu-scripts/single-b32-perf.sh femu-scripts/dual-b32-perf.sh; do
    test -s "CEMU/$file" || { echo "缺少 CEMU/$file"; exit 1; }
  done
  grep -q fdm_kv_aggregate_init_v3 CEMU/hw/femu/fdm_kv_binding.c
  grep -q fdm_kv_aggregate_init_v3 CEMU/tests/cemu/kernel/fdm_kv_aggregate.c
  grep -qx CONFIG_NVME_CEMU=y linux-cemu/.config
  grep -qx CONFIG_FDMFS_FS=y linux-cemu/.config
)
```

本轮配套参考：linux-cemu `4462ecd4b281d5e76593d5ac6b2551bbf97cbf4c`，ubpf-cemu `d6cc9ecf44ce3e14aa49d8832e76c0de52e60289`。复现实验请记录三仓库的完整 SHA、未提交改动和子模块版本，而非只记录 `main`。

## 3. Host：编译 uBPF、QEMU、CPU 算子和 Guest 内核

从空构建目录开始。先构建 uBPF，再配置 QEMU；[build-async-guest.sh](femu-scripts/build-async-guest.sh) 本身**不做** QEMU 的 configure。示例限制编译并发，避免占满共享机器。

```bash
cd ~/cemu
(
  set -eu
  jobs=8
  cmake -S ubpf-cemu -B ubpf-cemu/build -DUBPF_ENABLE_TESTS=OFF
  cmake --build ubpf-cemu/build -j "$jobs"
  test -s ubpf-cemu/build/lib/libubpf.a
  mkdir -p CEMU/build
  (cd CEMU/build && ../configure --with-git-submodules=ignore \
    --disable-werror --enable-virtfs --enable-kvm --enable-slirp \
    --target-list=x86_64-softmmu)
  make -C CEMU/build -j"$jobs" qemu-system-x86_64 qemu-img
  make -C CEMU/tests/cemu/kernel ../build/fdm_kv_aggregate.so ../build/sparf_attention.so
  nm -D CEMU/tests/cemu/build/fdm_kv_aggregate.so | grep ' T fdm_kv_aggregate_init_v3$'
  make -C linux-cemu olddefconfig
  grep -E '^CONFIG_(NVME_CEMU|FDMFS_FS|9P_FS|NET_9P_VIRTIO|VIRTIO_BLK|EXT4_FS)=y' linux-cemu/.config
  make -C linux-cemu -j"$jobs" bzImage
  test -s linux-cemu/arch/x86/boot/bzImage
  CEMU/build/qemu-system-x86_64 -device help | grep -i femu
)
```

上面的 6 项配置都应为 `y`。使用仓库自带 `linux-cemu/.config`，别用 `defconfig` 或 `mrproper` 覆盖；不要在 Host 上执行 `make install` 或直接 `modules_install`。算子是 **Host 进程动态加载的库**，有 `-march=native`，必须在新机重编。变更聚合 ABI 后，QEMU 和聚合库要一起更新、重启进程。

## 4. Host → Guest：首次建立可复用的 Debian 系统盘

### 4.1 Host 下载并复制系统盘

沿用原 CEMU README 的 [DQIB 预制镜像](https://pub-1ace83dce33440adb973f7f684e6456d.r2.dev/dqib.tar.xz)。下列校验值是原实验机保留的压缩包指纹，不是上游签名。如果不同先确认来源和版本，不自动解压覆盖。

```bash
cd ~/cemu
(
  set -eu
  umask 077
  test ! -e dqib_amd64-pc
  test ! -e cemu-vllm-runtime/guest.qcow2
  test -s dqib.tar.xz || wget -O dqib.tar.xz https://pub-1ace83dce33440adb973f7f684e6456d.r2.dev/dqib.tar.xz
  echo 'bdf6c77045abf6fdb46ee538b8af2db6d2eb1727455e98d5b5bcf381242d5695  dqib.tar.xz' | sha256sum -c -
  tar -xJf dqib.tar.xz
  test -s dqib_amd64-pc/initrd
  CEMU/build/qemu-img info dqib_amd64-pc/image.qcow2
  mkdir -p cemu-vllm-runtime/runs
  CEMU/build/qemu-img convert -p -f qcow2 -O qcow2 \
    dqib_amd64-pc/image.qcow2 cemu-vllm-runtime/guest.qcow2
  CEMU/build/qemu-img resize -f qcow2 cemu-vllm-runtime/guest.qcow2 80G
  CEMU/build/qemu-img info cemu-vllm-runtime/guest.qcow2
)
```

本例只适用于原始小于 80 GiB 的镜像。已解压则从检查文件开始；已有系统盘则跳过整个复制与扩容步骤。只在停机状态操作 qcow2。以后启动的是独立副本，不是下载的原盘。每轮自动生成的 `nvm.img` 是模拟 NAND 数据文件，**不是系统盘**。

### 4.2 Host 第一次启动：只挂系统盘，不挂 CSD / GPU

以下是用于安装依赖的维护启动，不是性能测试。通过串口登录，账号信息查看随镜像提供的 `dqib_amd64-pc/readme.txt`。使用自己编译的 bzImage 和镜像的 initrd。不要把预置密码或密钥暴露到公网，首次登录后更换密码并检查预置 SSH 授权。

```bash
cd ~/cemu
CEMU/build/qemu-system-x86_64 \
  -machine q35,accel=kvm -cpu host -smp 4 -m 8G -nographic \
  -kernel linux-cemu/arch/x86/boot/bzImage -initrd dqib_amd64-pc/initrd \
  -append 'root=LABEL=rootfs console=ttyS0 rw' \
  -drive file=cemu-vllm-runtime/guest.qcow2,if=virtio,format=qcow2 \
  -netdev user,id=net0 -device virtio-net-pci,netdev=net0 \
  -fsdev "local,path=$PWD/CEMU,security_model=none,readonly=on,id=cemusrc" \
  -device virtio-9p-pci,fsdev=cemusrc,mount_tag=cemusrc
```

无 KVM 时维护启动可改为 `-machine q35,accel=tcg -cpu Nehalem`；第 5 节也要指定 TCG。若 Guest 未联网，先看 `ip -br a`、`ip route` 和 `getent hosts deb.debian.org`，检查 virtio 网卡的 DHCP 和 DNS。

### 4.3 Guest 首次登录：扩展根文件系统、准备软件包

```bash
uname -a
cat /etc/os-release
lsblk -f
findmnt -no SOURCE,FSTYPE /
df -h /
apt-get update
apt-get install -y cloud-guest-utils e2fsprogs
```

**仅当根是 `/dev/vda1` 的 ext4、其后有未分配空间且系统未自动扩容时**执行下面的块。不是这种布局就停下核对；不要对物理盘或 `nvme*` 做此操作。

```bash
(
  set -eu
  test "$(findmnt -no SOURCE /)" = /dev/vda1
  test "$(findmnt -no FSTYPE /)" = ext4
  growpart /dev/vda 1
  resize2fs /dev/vda1
  df -h /
)
```

若 `growpart` 报 NOCHANGE，先用 `lsblk` 确认分区是否已扩展；分区已经扩大而文件系统未扩大时，仅执行 `resize2fs /dev/vda1`。安装公共依赖并替换镜像内的旧脚本：

```bash
apt-get install -y ca-certificates curl git cmake build-essential pkg-config \
  python3 python3-dev python3-numpy pybind11-dev libnuma1 liburing-dev \
  linux-libc-dev kmod util-linux pciutils
mkdir -p /root/CEMU
mountpoint -q /root/CEMU || mount -t 9p -o ro,trans=virtio,version=9p2000.L cemusrc /root/CEMU
test ! -f /root/cemu-mount.sh || cp -an /root/cemu-mount.sh /root/cemu-mount.sh.original
install -m 0755 /root/CEMU/femu-scripts/cemu-mount.sh /root/cemu-mount.sh
python3 -c 'import numpy, sys; print(sys.version, numpy.__version__)'
```

**只复制，不执行 `cemu-mount.sh`。** 它在缺少 `cemu_native_opt_smoke=1` 时有旧的格式化分支。新 KV 测试脚本自行挂载 FDMFS，不需要手动格式化或挂载 NVM。请同时检查 `/etc/fstab` 和自启动服务，不要在启动时自动运行旧测试。

如果以后需要 GPU，此时可先按第 7 节的 **Guest 软件包** 小节准备 NVIDIA DKMS 源码，或之后用本节维护命令再启动一次。安装完关机：

```bash
sync
poweroff
```

## 5. 不借 GPU 的第一项验收：两个模拟 CSD

**Host**（等待上个 Guest 完全退出）：

```bash
cd ~/cemu
bash CEMU/femu-scripts/run-dual-csd-kv-smoke.sh
```

无 KVM 时在命令前加 `CEMU_DUAL_ACCEL=tcg`。该脚本创建一次性系统盘 overlay、两个独立 NVM 文件，用 `init=/bin/bash` 直接进入 Guest，不联网。不能在这里做需要永久保留的软件安装。

**Guest**（不是普通登录环境，内核启动完成后按一次 Enter）：

```bash
mountpoint -q /proc || mount -t proc proc /proc
mountpoint -q /sys || mount -t sysfs sysfs /sys
mountpoint -q /dev || mount -t devtmpfs devtmpfs /dev
mkdir -p /root/CEMU /run
mountpoint -q /root/CEMU || mount -t 9p -o ro,trans=virtio,version=9p2000.L cemusrc /root/CEMU
CEMU_DUAL_PYTHON=/usr/bin/python3 CEMU_CLIENT_BUILD_DIR=/root/cemu-cpu-build \
  bash /root/CEMU/femu-scripts/dual-csd-kv-guest-test.sh
```

这里显式指定系统 Python，避免脚本默认寻找尚未安装的 vLLM 虚拟环境。应看到：

```text
PASS: dual CSD synchronous KV routing, SPARF outputs and independent release
PASS: serial vLLM session, prepared Prefill, reordered grouped Decode and GQA reference
```

它验证真实的 Guest 文件接口、两盘路由、设备聚合、CPU SPARF 和适配层，不代表已跑模型或 FPGA。日志在 Host 输出的 `dual-csd-kv.*/console.log`。仅在这个没有 systemd 的 Guest 中用 `sync; /sbin/poweroff -f` 退出。

## 6. Host：准备 GPU 环境、模型和完整内核模块

以下步骤只在要运行 Guest GPU 时做。**先关机，再编译**。不要在 Guest 通过 9p 用这棵内核树做 DKMS 时重编它。

### 6.1 固定 vLLM 和模型

Host 只提供 vLLM 源仓库，实际 Python 环境装在 Guest。[Guest 安装脚本](femu-scripts/setup-vllm-opt-guest.sh) 要求特定 commit、Python 3.12 和 cu129 扩展。不要只复制源码文件或浅克隆最新分支；Guest 会从共享的 Git 仓库再次 clone。

```bash
cd ~/cemu
git clone https://github.com/vllm-project/vllm.git vllm
git -C vllm cat-file -e '77154ca6116ae34cbfe314beef1016bde9b63989^{commit}'
python3 -m venv hf-env
hf-env/bin/python -m pip install -U huggingface_hub
mkdir -p models
hf-env/bin/python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("facebook/opt-13b", revision="e515202d1e7750da62d245fbccb2723b9c1790f5",
                  token=False, local_dir="models/OPT-13B", max_workers=2,
                  allow_patterns=["config.json", "generation_config.json", "pytorch_model*.bin",
                                  "pytorch_model.bin.index.json", "tokenizer*.json", "vocab.json",
                                  "merges.txt", "special_tokens_map.json", "LICENSE*"])
PY
PYTHONPATH=CEMU/tests/cemu/instattention/python python3 - <<'PY'
from vllm_adapter.experiment import checkpoint_config, validate_local_snapshot
from vllm_adapter.model_config import model_geometry
root = "models/OPT-13B"
validate_local_snapshot(root)
geometry = model_geometry(checkpoint_config(root))
assert geometry[:4] == (40, 40, 40, 128), geometry
print("OPT-13B:", geometry)
PY
```

使用 [OPT-13B 指定快照](https://huggingface.co/facebook/opt-13b/tree/e515202d1e7750da62d245fbccb2723b9c1790f5)，遵守模型许可。已有完整模型可跳过下载，保留最后的校验。默认目录区分大小写，权重分片和索引必须完整。若更换模型盘，在后面 Host 启动命令中显式传 `CEMU_NATIVE_MODEL_ROOT=/绝对路径/models`，不要传到模型子目录。

### 6.2 编译模块及设备 CUDA 算子

先在 Host 检查 `nvidia-smi`、`nvcc --version`。**驱动可用不等于已安装 Toolkit**。本机编译参考为 CUDA Toolkit 12.4，Guest 使用 cu129，是两个独立环境。若 Host 已有可用驱动，请只按 [NVIDIA Linux 安装指南](https://docs.nvidia.com/cuda/archive/12.4.1/cuda-installation-guide-linux/index.html) 准备兼容的 Toolkit，避免更换共享服务器的驱动。

```bash
cd ~/cemu
export CUDA_HOME=/usr/local/cuda-12.4
export PATH="$CUDA_HOME/bin:$PATH"
nvcc --version
ls -l "$CUDA_HOME/lib64/libcudart.so"
CEMU_BUILD_JOBS=8 bash CEMU/femu-scripts/build-async-guest.sh
release=$(cat linux-cemu/include/config/kernel.release)
ls -lh linux-cemu/arch/x86/boot/bzImage linux-cemu/Module.symvers \
  "CEMU/build/guest-modules-$release.tar.gz" "CEMU/build/guest-modules-$release.tar.gz.json" \
  CEMU/tests/cemu/build/{fdm_kv_aggregate,sparf_attention_devptr}.so
```

按新机器实际安装目录调整 `CUDA_HOME`。该构建脚本即使只想用单卡安装入口，也会调用 nvcc 编译设备库；**编译不需要借卡**。归档包含内核模块，旁边的清单包含内核版本和散列。不要单独混用旧的 bzImage、模块包、Module.symvers 或算子库。

## 7. 驱动准备和 GPU 直通

### 7.1 Guest 软件包：在第 4 节的无 GPU 维护 Guest 里做

这一小节可以在第 4.3 节关机前做。若已关机，重新运行第 4.2 节的维护命令。先确认 `cat /etc/os-release` 和 APT 源。Debian 的发行版源需启用 `main contrib non-free non-free-firmware`：在已有 `.sources` 的 `Components:` 或传统 `deb` 行中补齐对应分量，不要混用不同发行版。参考 [Debian NVIDIA DKMS 软件包](https://packages.debian.org/trixie/nvidia-kernel-dkms)。

```bash
apt-get update
apt-cache policy nvidia-kernel-dkms nvidia-driver nvidia-smi
apt-get install -y dkms build-essential libelf-dev libssl-dev \
  nvidia-kernel-dkms nvidia-driver nvidia-smi
ls -d /usr/src/nvidia-current-*
dkms status
dpkg --audit
```

本实验使用 Debian 的 `nvidia-current` DKMS 布局，不是 Host 驱动目录，也不是 NVIDIA 的 `.run` 安装方式。此时没有直通卡，不要求 `nvidia-smi` 成功。自定义内核缺少 build 链接时，发行版安装阶段可能跳过它；第 8 节会安装匹配模块并显式重建。若 APT 报错或 `dpkg --audit` 显示未完成包，先处理，不要带着损坏的软件包状态继续。完成后 `sync; poweroff`。

### 7.2 Host 挑选 GPU，记录原驱动

先获得机器管理员授权和空闲时间窗口。以下不要求也不建议把 FPGA 一并解绑。检查 BIOS 虚拟化、IOMMU、GPU 所在组与其他进程；涉及 Host 启动参数或重启由管理员处理。参见 [Linux VFIO 文档](https://docs.kernel.org/driver-api/vfio.html)。

```bash
cd ~/cemu
nvidia-smi --query-gpu=index,pci.bus_id,uuid,name,memory.total --format=csv
nvidia-smi
lspci -Dnn | grep -Ei 'NVIDIA|Xilinx|AMD.*FPGA'
ls -l /dev/kvm
ls /sys/kernel/iommu_groups | head
```

在同一个 Host Bash 终端设置下面的变量。用 `lspci -D` 的四位域号 BDF，如 `0000:xx:yy.z`；不要复制旧机器的地址或按 GPU 序号猜。输出目录可换到独立数据盘。

```bash
cd ~/cemu
read -rp '直通给 Guest 的 GPU BDF: ' GUEST_GPU
export GUEST_GPU
export RUNS="$PWD/cemu-vllm-runtime/runs"
export CUDA_HOME=/usr/local/cuda-12.4
mkdir -p "$RUNS"
df -h "$RUNS"
lspci -Dnnk -s "$GUEST_GPU"
ls -l "/sys/bus/pci/devices/$GUEST_GPU/iommu_group/devices/"
readlink -f "/sys/bus/pci/devices/$GUEST_GPU/driver"
```

**仅双 GPU 全流程**还需要在解绑之前，记下**另一张**留在 Host 的 GPU 的完整 `GPU-...` UUID。这里用 UUID 避免解绑导致索引变化。

```bash
read -rp '留在 Host 的另一张 GPU UUID: ' HOST_GPU
export HOST_GPU
nvidia-smi -i "$HOST_GPU" --query-gpu=pci.bus_id,uuid,name --format=csv
```

确认直通卡原驱动是 `nvidia`、无显示或计算任务、独占 IOMMU 组，且不是 Host 留用卡。若共享方仍在使用，**停在这里**。下面会改变 Host 驱动绑定；脚本拒绝不满足条件的设备，不要绕过检查。

```bash
sudo env CEMU_VFIO_GPU="${GUEST_GPU:?先指定直通卡}" bash CEMU/femu-scripts/bind-vfio-gpu.sh
lspci -Dnnk -s "$GUEST_GPU"
```

必须看到 `Kernel driver in use: vfio-pci`。绑定不是永久部署手段；借卡结束后按第 10 节归还。若启动失败也要检查绑定状态。

### 7.3 Host 启动安装用 Guest：以下两个入口只选一个

**A. 只有一张 A100**：让 Host 使用第 3 节编译的 CPU SPARF 库，给 Guest 提供 GPU、模型、内核和 vLLM 共享目录。此命令是基于底层启动器的环境准备路径，不是已经验收的单卡全流程。当前 `vllm-opt-guest-test.sh` 会要求 `csd_target=cuda`，在这里做到第 8 节即可。

```bash
cd ~/cemu
sudo env CEMU_VFIO_GPU="${GUEST_GPU:?}" CEMU_NATIVE_CSD_TARGET=cpu \
  CEMU_NATIVE_KERNEL="$PWD/linux-cemu/arch/x86/boot/bzImage" \
  CEMU_NATIVE_VLLM_ROOT="$PWD/vllm" CEMU_NATIVE_TEST_PARENT="${RUNS:?}" \
  CEMU_NATIVE_BOOT_MODE=normal CEMU_NATIVE_OS_IMAGE="$PWD/cemu-vllm-runtime/guest.qcow2" \
  CEMU_NATIVE_PROFILE=smoke CEMU_NATIVE_PAGE_LIMIT=262144 CEMU_NATIVE_VCPUS=8 \
  CEMU_NATIVE_KV_PLACEMENT=balanced CEMU_DEVICE_INIT_ORDER=femu-first \
  CEMU_NATIVE_CONFIG="$PWD/CEMU/tests/cemu/instattention/experiments/configs/vllm_opt13b_device_smoke.json" \
  bash CEMU/femu-scripts/run-native-opt-test.sh OPT-13B
```

**B. 有两张可用 GPU**：先在 Host 定义一个仅对当前 Bash 有效的启动函数。重开终端要重新设置变量、定义函数。这里覆盖启动器旧的 PCI 地址、GPU 序号和 `nvidia-575-libs` 路径，**不需要**复制旧机的驱动软链接。

```bash
cd ~/cemu
cemu_gpu() (
  set -eu
  cd "$HOME/cemu"
  test -r "${CUDA_HOME:?}/lib64/libcudart.so"
  test "$(basename "$(readlink -f "/sys/bus/pci/devices/${GUEST_GPU:?}/driver")")" = vfio-pci
  nvidia-smi -i "${HOST_GPU:?}" --query-gpu=pci.bus_id,uuid,name --format=csv
  sudo env CEMU_VFIO_GPU="$GUEST_GPU" CUDA_VISIBLE_DEVICES="$HOST_GPU" \
    CEMU_CUDA_LIBRARY_PATH="$CUDA_HOME/lib64" CEMU_NATIVE_TEST_PARENT="${RUNS:?}" \
    CEMU_NATIVE_KERNEL="$PWD/linux-cemu/arch/x86/boot/bzImage" "$@"
)
cemu_gpu CEMU_VLLM_CSDS=2 CEMU_VLLM_MODEL=OPT-13B CEMU_VLLM_TEST_PROFILE=smoke \
  bash CEMU/femu-scripts/run-vllm-opt-test.sh
```

两种入口都启动持久化系统盘，默认使用 KVM、64 GiB Guest 内存和本地 `127.0.0.1:2222` 转发。不要同时打开两个使用同一张卡或同一个系统盘的 Guest。记下 Host 控制台的 `Native OPT test directory:`。Guest 正常登录后继续。

## 8. Guest：安装匹配的模块、vLLM 和 CEMU 插件

### 8.1 每次登录先挂载源码

```bash
grep -w cemu_native_opt_smoke=1 /proc/cmdline
mkdir -p /root/CEMU
mountpoint -q /root/CEMU || mount -t 9p -o ro,trans=virtio,version=9p2000.L cemusrc /root/CEMU
ls -l /dev/nvme0n1 /dev/nvme0m2 /dev/nvme0c3 /dev/ng0n3
uname -a
```

没有标记或缺少设备先停止。`n1` 是模拟 NVM，`m2` 是 FDMFS 对应块设备，`c3` 是 CEMU 控制节点，`ng0n3` 是计算命名空间的通用字符设备。它们**不是真实 FPGA 或 Host NVMe**。

### 8.2 首次或更换 Guest 内核后：安装模块

```bash
lsmod | grep -E '^(nvidia|drm)' || true
ls -d /usr/src/nvidia-current-*
(
  set -eu
  sources=(/usr/src/nvidia-current-*)
  test "${#sources[@]}" -eq 1 && test -d "${sources[0]}" || exit 1
  CEMU_GUEST_NVIDIA_VERSION="${sources[0]##*/nvidia-current-}" \
    bash /root/CEMU/femu-scripts/install-async-guest-modules.sh
)
nvidia-smi -L
```

如有多个版本，核对 `dkms status` 和用户态驱动后手动选择对应的 `CEMU_GUEST_NVIDIA_VERSION`。脚本通过 `linuxsrc` 挂载只读内核树，核对版本、Module.symvers、镜像和模块包，备份旧模块，执行 DKMS 并加载驱动。只看 `uname -r` 相同不够。

若已安装同一构建且 `nvidia-smi` 正常，不要每次重装。若确实要更新而 NVIDIA/DRM 已加载，先正常关机；由管理员准备一次禁止驱动自动加载的维护启动，不能在使用中覆盖或强卸模块。遇到强制签名策略不要绕过，改走管理员批准的签名流程。

### 8.3 首次联网安装

```bash
bash /root/CEMU/femu-scripts/setup-vllm-opt-guest.sh
source /root/cemu-vllm-env.sh
git -C "$VLLM" rev-parse HEAD
python -c 'import torch, vllm, _cemu_client; print(torch.__version__, torch.version.cuda, vllm.__version__, torch.cuda.get_device_name(0))'
grep '^CEMU_HAVE_URING:INTERNAL=' /root/cemu-vllm-build/CMakeCache.txt
```

安装脚本从 `vllmsrc` 克隆源码，固定 commit，使用 uv 安装同版本的 [vLLM GPU 扩展](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/)，编译 pybind11 客户端并验证插件和 GPU 矩阵乘法。成功标志是 `CEMU plugin + pybind imports and Guest CUDA check passed`。若对应 wheel 不可下载，保留报错并恢复同版本制品，不能直接拿另一版本的二进制混用。

异步测试还要求 `CEMU_HAVE_URING:INTERNAL=1`。如果 CMake 显示 `io_uring transport unavailable`，同步编译仍可能成功；检查 Guest 的 `liburing-dev` 和 `linux-libc-dev`，修好后在 Guest 执行 `cmake -U CEMU_HAVE_URING -S "$ADAPTER" -B /root/cemu-vllm-build`，重新构建 `_cemu_client` 并复查。此处检查的是编译能力，不代替运行验证。

单卡准备路径到这里结束：`poweroff`，等待 Host QEMU 退出，再按第 10 节归还卡。双 GPU 路径可在同一 Guest 继续。

## 9. 双 GPU：从短输入到 B32 全流程

### 9.1 先验收单盘与分盘正确性

在第 7.3 B 的 **Guest** 中执行：

```bash
bash /root/CEMU/femu-scripts/vllm-opt-guest-test.sh
```

同一虚拟机里对两条短 prompt 先跑单盘，再跑双盘，期待 `PASS: single/dual greedy outputs match for both prompts`。这是相同输入下的输出一致性检查，不是与原生 vLLM 所有数值完全相等的证明。若要对照四盘，关机后把第 7.3 B 启动命令改为 `CEMU_VLLM_CSDS=4`，Guest 重新执行第 8.1 节和本步。每次更换设备拓扑或 Host profile 都要先 `poweroff`，等待 QEMU 退出。

### 9.2 单盘同步 / 异步，OPT-13B B32/P512/D16

**Host**：使用第 7.3 B 中定义的函数。Guest 还在运行时不要再次启动。

```bash
cemu_gpu bash CEMU/femu-scripts/single-b32-perf.sh host
```

**Guest**：重新执行第 8.1 节的挂载命令，然后运行：

```bash
bash /root/CEMU/femu-scripts/single-b32-perf.sh guest
```

Host 打印的 `b16-p1024-d16` 是大容量**设备配置**。Guest 指定 P512 后选择 B32，不是误跑了 B16。脚本先同步、再异步，复用本套标定并校验输出。应看到 `Trace suite complete: .../index.tsv`。切换拓扑前正常关机。

### 9.3 双盘 / 四盘

**Host**：下面是四盘；双盘改成 `CEMU_VLLM_CSDS=2`。脚本名保留历史上的 `dual`。

```bash
cemu_gpu CEMU_VLLM_CSDS=4 bash CEMU/femu-scripts/dual-b32-perf.sh host
```

**Guest**：执行第 8.1 节，再按目的选一条。为便于复现，初次验收可分两次启动，分别跑两组。

```bash
# 单盘串行 vs 多盘串行
bash /root/CEMU/femu-scripts/dual-b32-perf.sh guest
```

```bash
# 多盘串行 vs 同盘数的 io_uring 分组提交、显式等待
bash /root/CEMU/femu-scripts/dual-b32-perf.sh guest-group
```

以 40 个 Head 为例，双盘各 20 个，四盘各 10 个。每组应核对 32 条请求的输出 token 和每盘计数。分组模式不是完全不等：各盘异步提交后在阶段边界收齐。当前同步 KV 按 `received` 完成，异步按 `consumed` 完成，耗时差不能全部归因于提交接口。

## 10. 结果、关机与归还 GPU

**Guest**：先记录结果目录，再执行 `sync; poweroff`，确认 Host 命令已返回。不要仅关闭终端，也不要把 `Ctrl-a x` 当作正常关机。**Host** 的 `$RUNS/opt-13b.*/guest-logs/` 对应这一轮 Guest 的 `/root/cemu-logs/`；有多个目录时，以启动时打印的那一个为准。

| 文件 | 用途 |
|---|---|
| `qemu.log`、`guest-logs/launch-settings.txt`、`host-execution-context.json`（在 guest-logs 内） | 串口、配置、NUMA 和主机上下文 |
| `kv-trace-suite.*/index.tsv`、`p512-stage-summary.csv`、`p512-stage-detail.csv` | 单盘原始目录索引和阶段计时 |
| `result.json`、`single.json`、`dual.json`、`quad-group.json` 等 | 各模式生成结果、计时和计数，按所选测试产生 |
| `fdm-io-device.jsonl`、`fdm-slots.jsonl`、`device-timeline.jsonl` | 按启动开关记录设备命令、槽和计算时间；多盘没有自动合并的时间线 |

第一次复现先看正确性再看速度。净 Prefill 与净 generate 各自在原始值中扣一次 `session.open_wall`；不要重复扣，末尾 drain 单列。异步提交耗时不是设备收完的时间。记录本次 Git SHA、GPU UUID、驱动、Torch 和 vLLM 版本；保留结果和配置，不把系统镜像、密钥、模型、构建产物、`nvm.img` 或自动生成的 `cemu_dump_config_*.json` 提交到 Git。

**Host 归还借用的 GPU**：仅适用于第 7 节由自己从 `nvidia` 临时改绑的独占卡，原来无自定义 driver override。若原来就是 VFIO、有其他管理程序或不确定归属，交由管理员处理。以下步骤只针对已确认的 BDF，不卸载整机的 NVIDIA 模块。

```bash
(
  set -eu
  gpu=${GUEST_GPU:?请先核对原直通卡 BDF}
  [[ "$gpu" =~ ^[[:xdigit:]]{4}:[[:xdigit:]]{2}:[[:xdigit:]]{2}\.[0-7]$ ]]
  dev="/sys/bus/pci/devices/$gpu"
  test "$(basename "$(readlink -f "$dev/driver")")" = vfio-pci
  group=$(basename "$(readlink -f "$dev/iommu_group")")
  test -c "/dev/vfio/$group"
  command -v fuser >/dev/null
  sudo -v
  sudo test -r "/dev/vfio/$group"
  if sudo fuser -v "/dev/vfio/$group"; then echo '仍有进程占用，停止'; exit 1; fi
  read -rp "确认虚拟机已退出；输入要还给 nvidia 的 BDF: " confirm
  test "$confirm" = "$gpu"
  sudo modprobe nvidia
  printf '\n' | sudo tee "$dev/driver_override" >/dev/null
  printf '%s\n' "$gpu" | sudo tee /sys/bus/pci/drivers/vfio-pci/unbind >/dev/null
  printf '%s\n' "$gpu" | sudo tee /sys/bus/pci/drivers_probe >/dev/null
  lspci -Dnnk -s "$gpu"
  test "$(basename "$(readlink -f "$dev/driver")")" = nvidia
  nvidia-smi -L
)
```

只有驱动显示 `nvidia` 且原卡 UUID 重新出现在 `nvidia-smi -L` 后才算归还完成。若探测失败，不要在共享机上重置其他设备，保留 `lspci -Dnnk` 和内核日志交管理员。

## 11. FPGA 到场后，哪些可以沿用？

现有软件基线的数据路径是：

```text
Guest vLLM Attention → GPU 整序 → D2H → pybind11 / C++ 客户端
→ FDMFS → iomap / BIO → Guest NVMe 片段头与 PRP
→ QEMU CSD Input Buffer → 前台 KV 聚合 → 后台 Channel K 转置 / 写回
```

计划的首项硬件实验只计到 **FPGA 板载 DRAM 输入区完成接收**。先确认板卡型号、bitstream、PCI ID、BAR 地址图、XDMA/QDMA 类型及 Host 裸机或 Guest 直通方案。可在 Host 只读记录 `lspci -Dnnk`，不需要为上述软件验收加载或绑定 FPGA 驱动。

- 本仓库不会自动把 FPGA 注册为 FDMFS 设备。仅安装 [Xilinx DMA 驱动](https://github.com/Xilinx/dma_ip_drivers) 也不会让 `/dev/xdma*` 变成 `/dev/nvme0m2`。不要直接挂载。
- 需要分别处理 FDMFS 挂载时的容量/地址接口、块请求到 DMA 描述符的转换、传输完成通知，以及上层 Session 的仅写模式。现有完整 Session 还会创建 SPARF 资源。
- 若选择物理机裸跑，本文编译的 Guest 内核不会自动生效在 Host 上。若选择直通 FPGA，当前启动脚本也只直通 GPU。两条路线都需另行适配，不能把 QEMU 的 DMA 计时当作硬件带宽。

## 常见问题

| 现象 | 先检查 |
|---|---|
| `No rule to make target 'fdm_kv_channel.h'` 或 v3 加载失败 | 第 2 节检查源码齐全；从同一版本重编 QEMU 和聚合库，重启旧 VM |
| `Guest image is already in use` | 确认原 Guest 已正常关机；检查 `sudo fuser -v cemu-vllm-runtime/guest.qcow2`，不要强行共享 |
| `CEMU_CUDA_LIBRARY_PATH is not a directory` | 使用第 7.3 B 的显式目录，核实 `libcudart.so` 以及系统 `libcuda.so.1`，不要照搬旧机器驱动路径 |
| `GPU ... is not bound to vfio-pci` | 检查实际 BDF、驱动、进程和 IOMMU 分组，参见第 7.2 节 |
| `Missing setting: csd_target=cuda` | 使用了单卡 CPU 安装入口；不能用这个入口跑现有 GPU 全流程 |
| `Kernel release mismatch` 或模块散列不匹配 | 关机后重建匹配的镜像和模块包，检查 Host 启动的 bzImage 和 Guest 的 linuxsrc 是同一棵树 |
| `FDM is not empty`、上轮 DRAIN 超时 | 留存日志，确认旧实验已退出并完成释放；异常退出则正常关机再启动新实验，不要格式化 NVM |
| 模型不完整、Tokenizer 找不到 | 检查 `modelsrc` 的挂载、路径大小写、索引中的每个分片和分词器文件 |
| `Unexpected Host memory policy` | 检查 numactl 和容器/调度器限制；若明确改用 `CEMU_NATIVE_NUMA_POLICY=default`，记录策略差异，不与绑定组直接混算 |

## 进一步阅读与致谢

- [KV 实验和历史配置](tests/cemu/instattention/README.md) · [片段协议](tests/cemu/instattention/FDM_KV_FRAGMENT_DESIGN.md) · [vLLM 接入](docs/cemu/VLLM_INSTATTENTION_INTEGRATION.md)
- [CEMU 代码结构](docs/cemu/code-structure.md) · [计算存储应用开发](docs/cemu/application-development.md)
- 原始 CEMU 由 [Qiuyang Zhang](https://github.com/cs-qyzhang) 和 [Jiapin Wang](https://github.com/Emilio597) 等维护，基于 [FEMU](https://github.com/MoatLab/FEMU) 与 QEMU。感谢 [Sicen Li](https://github.com/L-LYR) 早期实现 FDMFS。Debian 系统盘来自上游提供的 [DQIB](https://people.debian.org/~gio/dqib/) 镜像。
