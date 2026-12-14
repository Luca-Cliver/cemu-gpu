# QEMU 单 CSD 全流程基线：OPT-13B B32/P512/D16（2026-12-09）

本轮比较的是**同一个模拟 CSD、同一种优化后的聚合算法，改变 Guest 的 I/O 提交方式**。从 vLLM 生成 KV 开始，经过 FDMFS、模拟 NVMe、接收与聚合，实际执行 Decode Attention，直到返回 token 并 drain。不是只测写的微基准，不是真实 SSD、FPGA 或多盘实验。GPU 是 A100 80 GB PCIe；设备端接收 DMA 是 QEMU 模拟。Host 把实验文件放在 `/data/lihan`，不意味着 Guest 的 KV APPEND 改写到真实 SSD。

## 阶段总结：在原生 CEMU 上新增了什么

![单盘 CEMU 的 Prefill KV 写入路径和 Decode 计算回传路径](figures/single-csd-kv.svg)

CEMU 原本能模拟带设备内存和计算能力的 CSD，Guest 可以通过 FDMFS 访问设备内存，也可以向设备提交算子。我们没有另造一条绕过文件系统的 KV 通道，而是在这个基础上回答三个问题：vLLM 在什么时候、以什么粒度交出 KV；通用文件写被内核拆分后，设备怎样辨认每个片段；Attention 怎样知道某层、某条序列需要的历史 KV 已经可读。以下以本轮单盘测试为例。

| 层次 | 沿用的机制 | 我们增加的设计 |
|---|---|---|
| 应用：vLLM 与 GPU | vLLM 调度、OPT 层循环、GPU QKV 投影、输出投影与采样 | 在 Attention 后端的 `forward` 接入 CEMU session。Prefill 的 dense attention 仍在 GPU；适配层另外把 K/V 从按 token 排列整序为 `[K/V, head, token, dim]`，直接 D2H 到最终写缓冲。Prefill 每层按序列发 APPEND；Decode 则按层合包，用行描述标明每条序列及 token 位置。 |
| Guest：传输软件栈 | 文件接口、FDMFS、iomap/direct I/O、bio/块层、NVMe 队列与 PRP | Python 适配层通过 pybind11 暴露的 `_cemu_client` 接口，把应用包头和已备好的 KV 缓冲交给 C++ 客户端，不在绑定层复制 KV 正文。客户端用同步 `pwrite` 或异步 `io_uring` 提交写请求。FDMFS 将原包上下文挂到 bio；块层确定最终请求边界后，NVMe 驱动为每条 APPEND 命令生成 512 B 片段头，使设备能识别该片的逻辑坐标、原包偏移和有效长度。 |
| 设备：接收、聚合与计算 | 模拟控制器从 SQ 取命令、按 PRP 搬数据、通过 CQ 通知完成；CEMU 提供设备算子执行环境 | 在 FDM 内区分短期接收的 input buffer 和保存历史 KV 的分页暂存区。双槽可连续接收片段；常驻聚合服务增量写入 token-K/V 并发布连续可读前缀。后台再整理 channel-K，尚未转置的源页禁止回收。Decode 的 SPARF worker 检查所需 Q 和 KV；未就绪才等，就绪后计算并把结果返回给上层。 |

**沿一条请求看这三层如何衔接。** 本轮 Prefill 中，GPU 完成某层投影后，一条序列的 512 个 token、40 个 head 形成 10 MiB KV。对应用是一次 APPEND；对设备是若干带独立头的 NVMe 命令。本轮两种模式的片段分布均为 2560 个 4 MiB 和 1280 个 2 MiB，不是应用发了 3840 次写。设备先把片段接到 input buffer，聚合算子再写暂存区。到了 Decode，每条序列每步只新增一个 token，32 条序列在同层合成 640 KiB；设备按行找到各自的历史 KV，完成 Attention，GPU 拿到输出后继续模型计算。最后输出 token 和终端 drain 分开计时。

**这套设计让我们能分清三个完成点：上层提交返回、设备接收完成、KV 可供 Attention 读取。** 因此，异步发包耗时缩短不等于 DMA 更快，设备收到片段也不等于聚合已完成。这轮净 Prefill 从 17.422 s 降到 11.963 s；其中 4.874 s 的差值出现在上层发包循环，约占总降幅的 89%。32 条请求的同步/异步输出 token 逐条一致。这个结果验证了完整推理能吃到减少逐包阻塞的收益；它不证明文件系统是唯一瓶颈，也不是 FPGA 性能预测。

实现入口：[vLLM Attention 适配层](python/vllm_adapter/backend.py)、[C++ 客户端](guest/cemu_client.cpp)、[片段协议与聚合](FDM_KV_FRAGMENT_DESIGN.md)、[SPARF 执行和就绪检查](SPARF_AUTONOMOUS.md)。

## 一轮实验怎么走

1. **启动与输入**：Host 启动一个带 GPU 的 Guest、一个 CSD；Guest 加载 OPT-13B，排入 32 条各 512 token 的 prompt 再开始调度。同一 Guest 内先运行 sync，清理 session，再运行 async；两轮各自初始化模型，使用同一份 Softmax 标定和输入。vLLM 都用同步调度、贪心采样；“异步”指 CEMU I/O，不是 vLLM 调度方式。
2. **Prefill，GPU → 主存**：每层 QKV 投影产生 K/V；适配层在 GPU 把每条序列的 KV 整理成包布局，D2H 到最终 pinned payload，CPU 等本层数据就绪并填包头。40 层 × 32 条序列 = 1280 个逻辑 APPEND；每包 KV 为 `2 × 512 token × 40 head × 128 dim × 2 B = 10 MiB`，共 12.5 GiB。CPU 另算 SPARF 需要的 `value_sum`，不把它当 I/O。
3. **主存 → 模拟 CSD**：sync 逐包发同步 `pwrite`；async 用 `io_uring` 提交，提交返回不代表 DMA 已完成。两者都走 FDMFS → iomap/direct I/O → bio/块层 → NVMe 驱动。驱动为最终片段填头和 PRP，QEMU 控制器准入、授予 input slot，调用 `dma_write_prp` 从 Guest 内存读到 input buffer。同步写完成不要求这次聚合也已经完成。
4. **设备聚合与可读性**：前台聚合把 K/V 写入 token 布局并发布就绪状态；后台再整理 channel K，未转置完时保留相应 token 页供读取。两轮都有 `FDM KV deferred channel K: pages=1689600`，证实走了这条路径。收到片段、聚合完成、Attention 可以读，是不同的观测点。
5. **采样与 Decode**：Prefill 结束从 logits 选各序列的第一个输出 token。随后执行 16 个 Decode 步；每层把 32 条序列的新增 KV 合成一包，而非 32 次写：40 层 × 16 步 = 640 个 APPEND，每包 640 KiB、共 400 MiB。适配层准备 Q 和 value mean、发 Attention EXEC，设备读取所需 KV 并执行 SPARF，结果回到上层供 GPU 继续。每轮 640 个 Decode EXEC，每条序列共 17 个输出 token。
6. **结束与验收**：`generate` 返回输出后单独调用 terminal drain RPC，收尾并释放 session，验证 FDM 可用于下轮。套件完成了标定、输入和两种模式输出 token 的逐条一致性检查；这是本负载的对照通过，不是对任意输入的数值证明。

## 复现（当前实验机）

前提：现有 Guest 镜像未被其他 VM 占用，内核、Guest 模块、GPU 环境和 OPT-13B 权重已准备好。历史工作区有本地改动；基线仓库 HEAD 为 CEMU `872fdfa85`、linux-cemu `4462ecd4b`，不能仅凭这两个提交认定产物相同。下面用的是**本机已有的** `CEMU/build/test-channel-b32.sh` 和标定文件，不是假定新 clone 自带 build 目录。

Host：

```bash
cd /home/lihan/cemu
sudo env CEMU_VLLM_CSDS=1 \
  CEMU_NATIVE_TEST_PARENT=/data/lihan/cemu-single-fdm-retest \
  bash CEMU/build/test-channel-b32.sh host 1
```

Guest（root；执行一次即顺序跑两轮）：

```bash
mkdir -p /root/CEMU
mountpoint -q /root/CEMU || mount -t 9p -o ro,trans=virtio,version=9p2000.L cemusrc /root/CEMU
bash /root/CEMU/build/test-channel-b32.sh guest
```

参数释义：`CSDS=1` 是单盘；`host 1` 的 1 是开启 deferred channel K。Host 用 `b16-p1024-d16` **设备容量配置**，Guest 的 [trace 套件](../../../femu-scripts/vllm-kv-trace-suite.sh) 以 `both 512` 运行，实际模型负载是 **B32/P512**。Host 开启 fragment copy-only、slot trace、I/O trace 和设备时间线；Guest 开启 detailed profile、栈 trace、GPU Prefill 打包、Decode 按层合包和 batch mean。队列有效上限 4100 KiB、硬件上限 8192 KiB、最多 128 段。运行后恢复 Guest 队列设置。

## 实测结果

单位：秒。净 Prefill = 原始 Prefill − `session.open_wall`；净 generate 同样只扣一次 session.open。初始化不计入 generate；drain 在 generate 之后。阶段墙钟用 Guest HPET，排除功能模拟的冻结区间。

| 指标 | sync | async |
|---|---:|---:|
| initialize | 222.310 | 227.956 |
| session.open（已含在原始 Prefill） | 8.724 | 2.535 |
| 原始 Prefill | 26.146 | 14.498 |
| **净 Prefill** | **17.422** | **11.963** |
| Decode（16 步） | 8.019 | 7.500 |
| 净 generate | 25.482 | 19.502 |
| terminal drain RPC | 30.725 | 29.415 |
| 原始 generate + drain | 64.931 | 51.452 |

| Prefill 诊断区间 | sync | async | 如何读 |
|---|---:|---:|---|
| 整层发包循环（40 层累计） | 5.102 | 0.228 | sync 含写返回；async 不是等所有片段收完 |
| 采样函数 Host 墙钟（1 次） | 1.193 | 0.573 | 包含结果取回和可能的 GPU 同步，不是纯采样 kernel |
| CPU 显式等 D2H | 2.246 | 2.214 | 可含前序 GPU 工作，不等于纯拷贝 |
| CPU 提交整序和 D2H | 0.330 | 0.420 | 提交调用的墙钟 |
| CPU value_sum | 8.281 | 8.308 | 算法计算，不是数据传输 |
| D2H 拷贝（CUDA stream 诊断） | 0.561 | 0.603 | 不与上面 Guest 墙钟相加 |

**复现结论**：净 Prefill 少了 5.459 s（31.3%），其中发包循环少了 4.874 s，约占降幅的 89%。上次同配置的发包收益 5.423 s，本次仍可见；上次采样差距 4.975 s，本次仅 0.620 s。不能把旧的采样差值算作稳定的异步 I/O 收益。固定先 sync 后 async，且每轮只有一次 Prefill 采样。

## 设备 trace 和待补结果

两轮均完成 4480 个 APPEND 片段和 1 个 DRAIN，命令汇总无缺失。Prefill 分布完全相同：**2560 片 × 4 MiB + 1280 片 × 2 MiB**（有效 KV，每片另有 512 B 头）。Decode 为 640 片 × 640 KiB。整轮 session 的累计准入等待 sync 为 0.914 s、async 为 10.716 s；它可能重叠，既不是 Prefill 墙钟，也不是 DMA 时间。

**本轮纯 DMA 带宽尚未从原始日志提取。** 分母取 Prefill APPEND 的设备虚拟时钟 `Σ(dma_end − dma_begin)`，分子取 12.5 GiB；另按 2/4 MiB 比较均值、P50、P95。不要用准入等待、整层发包或 SQ→CQ 作分母。旧轮 3.82 / 2.04 GiB/s（sync / async）只作为待复核的历史值，不是本轮结果。

原始数据定位：

- Host 根目录：`/data/lihan/cemu-single-fdm-retest/opt-13b.FEBeeA/guest-logs`；Guest 对应 `/root/cemu-logs`。
- 套件：`kv-trace-suite.OPT-13B.na47g2/index.tsv` 索引两轮；同目录 `p512-stage-summary.csv`、`p512-stage-detail.csv` 为阶段汇总和明细。
- 同步：`vllm-b32-p512-d16.0adkhS`；异步：`vllm-b32-p512-d16.lmgV0M`。每轮 `result.json` 保留输出与计时，`fdm-io-device.jsonl` 记录设备命令及 DMA，`fdm-slots.jsonl` 记录准入、接收和消费。

Host 只读提取本轮 DMA 对照，不需启动 Guest：

```bash
cd /home/lihan/cemu
sudo python3 CEMU/build/review-single-prefill-dma.py \
  /data/lihan/cemu-single-fdm-retest/opt-13b.FEBeeA/guest-logs/kv-trace-suite.OPT-13B.na47g2
```
