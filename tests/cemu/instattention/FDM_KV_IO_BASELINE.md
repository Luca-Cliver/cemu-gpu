# FDM KV I/O 基线与构建记录

整理日期：2026-11-17。本文只保存新改造前的实现/测试事实和必要操作说明，
**不是后续片段协议设计**。下一阶段以 [片段传输与增量聚合设计](FDM_KV_FRAGMENT_DESIGN.md)
为准。两份早期整包设计稿已移除，避免历史“待实现”内容与最新方向冲突。

## 当前基线，不要误认为新方案已落地

- 同步 pwrite 和 io_uring 异步两种路径已经存在；设备常驻聚合服务可轮询。
- 当前 KV 命令仍有包级 transfer_id、整包长度，异步还携带准入描述 DMA 地址；
  当前 input 按包管理。它们是下一阶段替换对象，不是新方案要求。
- 当前异步两个 input 槽为一个普通槽、一个补洞槽；新方案拟统一为命令片段槽。
- 2026-11-16 用户态 Dispatcher 待提交队列已删除。调用线程直接填 SQE、
  调用 io_uring_submit，后台完成线程回收 CQE/源缓冲，不保证 submit 返回时
  所有 NVMe 命令都已进入设备 SQ。
- 异步文件 WRITE 使用 IOSQE_ASYNC 交给 io-wq；不因名字叫 async 就绕过源
  生命周期、额度、对齐和错误处理。现有同步模式继续可用。
- Q/mean generation 及 KV accepted 依赖已接入；其数值/失败边界需继续回归。

## 已有验证证据

- 同步双槽 Guest smoke：17 个 APPEND、accepted/committed=1552、failed=0、
  drain/清理通过。设备第三包曾记录约 8.010ms 的 input 等待。不是完整模型对照。
- 2026-11-13 小几何回归：Guest 正式客户端的 io_uring/FDMFS/NVMe、
  Prefill+16 Decode、Host CUDA 算子数值和 drain 通过；不等于 Guest OPT 全模型通过。
- 2026-11-16 隔离 TCG Guest CPU 小闭环：18 个包的槽位七阶段记录完整，
  无槽复用重叠。日志 /tmp/cemu-slot-trace-tcg.NpY4w0/；临时路径可能不再存在，
  TCG 耗时不能与正式 KVM 结果比较。
- 用户随后提供的 vLLM OPT-13B/B8/P1024/D16 异步正式日志：
  /root/cemu-logs/vllm-b8-p1024-d16.oIAcZE。5440 APPEND+1 DRAIN、640 EXEC，
  槽位记录5441/5441完整，uring失败0，槽占用峰值2、等待包峰值1。
  Prefill=13.658402s，Decode=14.177589s，generate=27.865033s，
  terminal_drain_rpc=2.569140s；生成加drain约30.434173s，不含初始化。
  这是工作流/排空/计时覆盖通过，不认证全模型 logits 数值精度。
- 上述测试均早于 payload 片段头方案，不可用来宣称新方案已实现或通过。

## 诊断与计时入口

- Host 设置 CEMU_NATIVE_SLOT_TRACE=1，设备产生 fdm-slots.jsonl；
  当前 analyze_fdm_slots.py 检查的是旧包级生命周期。新片段模式需要另外适配。
- CEMU_URING_TRACE 记录用户态准备、提交、CQE 观察及缓冲释放。
  旧记录中的 dispatcher 字段可能属于历史实现，不能据此恢复应用待提交队列。
- 异步正式脚本不能套用同步 pwrite recorder。I/O 生命周期包含设备和等待，
  不是纯软件 CPU 时间；Guest HPET 与设备 virtual time 也不能直接相减。
- 当前 vLLM 异步容量：12GiB KV 数据区加额外 input 对齐空间、256MiB 元数据；
  max_tokens=1041 的初始化回归需要2713600暂存页。同步配置仍有其独立预算。
  新片段 input 与元数据布局需要重新计算，不机械沿用旧容量。
- 测试命令、当前运行开关和导出方法统一见 [README](README.md)；不要在非空
  NVM session 连续执行互相污染的对照实验，也不要自行删除仍被使用的 FDM 文件。

## 模块更新说明的适用范围

以下构建/安装说明迁自2026-11-13记录，保留以便更新现有 Guest。路径和 NVIDIA
版本要以实际环境及脚本校验为准；新片段代码实施后仍需重新编译匹配的全部组件。
相同 uname -r 不表示内核/模块 ABI 一致；不得为修 Guest 模块而替换 Host 驱动。

## Host 编译和打包（先关闭旧 Guest）

新增 `femu-scripts/build-async-guest.sh` 构建 QEMU、聚合/Attention 算子、bzImage、全部内核模块；仅把模块安装到临时目录，**不安装到 Host `/lib/modules`**。当前配置签名密钥为空，脚本仅在打包安装时传 `CONFIG_MODULE_SIG_ALL=`，不修改 `.config` 或 ABI；强制签名内核拒绝使用该流程。

```bash
cd /home/lihan/cemu/CEMU
CEMU_BUILD_JOBS=8 bash femu-scripts/build-async-guest.sh
```

生成 `build/guest-modules-6.8.0+.tar.gz` 及 `.json` 清单，记录 kernel release、UTS_VERSION、Module.symvers、bzImage 和 archive 的 SHA256。不要在 Guest 安装/DKMS 期间继续重编同一个 kernel 源码目录。

```bash
# Host：沿用原 B8/MB4、32-LUN 等效 11.2 GB/s 配置启动
sudo env CEMU_FDM_ASYNC_AGGREGATE=1 CEMU_FDM_AGGREGATE_MODE=poll \
  CEMU_NATIVE_KERNEL=/home/lihan/cemu/linux-cemu/arch/x86/boot/bzImage \
  bash femu-scripts/run-flexgen-b8-microbatch-test.sh
```

QEMU 保持运行；不要在它的终端按 Ctrl-C。可另开 Host 终端 `ssh -p 2222 root@127.0.0.1` 进入 Guest。

## Guest 更新模块并运行

新增 `install-async-guest-modules.sh` 只允许在有 CEMU namespace 的 root Guest 运行。先核对 `uname -v` 与清单及共享构建文件 hash，再备份旧 kernel/模块，安装匹配模块、重编并安装 NVIDIA DKMS，最后加载并检查 Guest GPU。若 GPU/DRM 模块已加载，则拒绝原地替换；停止推理并重启至新内核、暂不加载 NVIDIA 后再运行。

```bash
export LC_ALL=C LANG=C
mkdir -p /root/CEMU
mountpoint -q /root/CEMU || mount -t 9p -o ro,trans=virtio,version=9p2000.L cemusrc /root/CEMU
bash /root/CEMU/femu-scripts/install-async-guest-modules.sh

# 默认重编 nvidia-current/550.163.01；如 Guest 实际版本不同，先 dkms status，
# 用 CEMU_GUEST_NVIDIA_VERSION 指定已有 /usr/src/nvidia-current-* 的版本。
env CEMU_FDM_IO_MODE=async CEMU_FDM_MAX_INFLIGHT=2 \
  bash /root/CEMU/femu-scripts/flexgen-b8-microbatch-guest-test.sh
```

安装脚本的 Guest 全部模块/DKMS 流程本批未在用户 OS 镜像执行，需用户执行并确认；没有操作 Host 驱动。若 DKMS 失败，应保存输出和 `/var/lib/dkms/nvidia-current/.../build/make.log`，不要继续测试或忽略错误。备份保存在 `/root/cemu-modules-backup.*`。
