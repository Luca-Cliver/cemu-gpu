# FDM KV 命令片段传输与增量聚合设计

状态（2026-11-18）：**片段路径已完成 vLLM 双模式正式验收。** 此结论不覆盖 FlexGen 全模型或任意几何配置。

**当前工作树**：FDM KV APPEND/DRAIN 仅使用命令 payload 内的片段头，不再按包编号收齐或分配补洞槽。只选择 `CEMU_FDM_IO_MODE=sync|async`。同步 APPEND 在收到片段并满足模型时间后确认；异步 APPEND 在消费后确认；两者的 DRAIN 均须等写回。槽位 trace v3 的 `command_id` 仅是设备诊断序号，分析器也可读基线的 v2 日志。
聚合模块绑定入口为 `fdm_kv_aggregate_init_v3`，旧模块在绑定时即被拒绝。MR0 元数据仍为 v5，保留每个 head 的 K/V 就绪位图。以下分批记录描述历史提交；正式性能数字属于清理前的 CEMU `b3a5f1447` / linux-cemu `6ea4d927c`，不是清理后的 GPU 复测。

本文是下一阶段 KV 片段传输改造的唯一设计依据。编码前先读本文；不得从已删除的
旧整包设计恢复包 ID 入槽、补洞专用槽、命令保留字段或独立准入描述 DMA 方案。
与现有代码不同的地方是待改项，不得将现有行为直接当成新需求。
当前可运行基线及构建说明独立放在 [基线记录](FDM_KV_IO_BASELINE.md)，不作为新协议规范。

## 聚合模块与设备的职责边界（服务 ABI v3）

从服务 v2 升级只需配套重建 QEMU 与 `tests/cemu/build/fdm_kv_aggregate.so`。Guest 片段头、
NVMe 命令、MR 布局和两种 APPEND 确认时机不变。绑定时校验版本、操作表大小和必要回调；
每个 binding 独立分配一次算子状态，包括轮转游标和可选的后台队列、转置索引。前后台线程及
writer 退出后，设备调用 `destroy`，再解除程序引用。

1. **选槽**：常驻算子通过 `poll` 进入设备，设备检查停止、失败及 DRAIN 条件，再调用
   `dispatch`。它在元数据锁、接收锁下查看仅本轮有效的只读槽窗口，不得缓存槽指针或阻塞。
   算子按自己的策略调用 `try_consume`；仅 `SKIP` 允许继续扫描，每轮最多实际消费一片。
   默认轮转；`MORE` 表示同槽有续片，下轮优先尝试该槽。
2. **交接**：设备复核槽状态、封槽并取得当前槽的 payload 锁，释放接收锁后才调用
   `consume`。此时保留元数据锁，另一槽仍可接收 DMA。设备按结果暂停或归还槽，更新原请求、
   唤醒写回与 Attention，CQ 仍由 poller 发布。算子不持有 NVMe 请求。
3. **后台**：算子成对提供 `background_pending` 和 `background_step` 才启动后台线程。
   设备负责条件变量、锁和脏页通知，算子维护转置队列。执行一步时以持有元数据锁进入和返回；
   仅在复制受保护的页时暂时解锁，直到重新持锁发布前，正在执行的工作也必须计为 pending。
4. **DRAIN**：输入、读引用、Attention 和已有后台工作均结束后，设备调用一次可选的
   `flush`。延迟转置模式校验连续前缀并将尾页入队。有缺口则失败，有新任务则等待后台完成，
   最后才能进入 writer 和封存。SPARF 的 token 回退读取和写回时的页复用保护仍在设备侧。

## 实验：把 channel-K 转置移出 APPEND（2026-11-30）

在 **Host 启动 QEMU** 的环境加 `CEMU_FDM_DEFER_CHANNEL_K=1` 开启；不设置则保持原来的三布局同步聚合。
它是设备实现对照，不是第三种传输协议。只须重建 QEMU 和 `tests/cemu/build/fdm_kv_aggregate.so`，
不改 Guest 内核、NVMe、PRP DMA、片段格式和 input 槽。两种设置分别可跑同步和异步。

- 前台消费片段只写 token-K/V；同一流的连续 K/V 都到后推进 `accepted`。
  此模式下 `consumed` 是 token 布局已处理，不是 channel 转置完成。
- 每个 binding 有一个后台线程。token-K 页开始填就禁止复用；整页写满只排一次页号，
  不持有 input 槽、不再分配目标页。锁内解析已预留的 stripe，锁外从 token 页转置，
  全部 stripe 写好再在锁内发布。token 页可并行下放；写回与转置两者都完成才进入可回收队列。
- SPARF 的 Q 和 KV 等待条件不变；读 channel 时已转置部分按原布局读，未转置部分在受保护的
  token-K 页中按指定维度取数。不等凑满页；这部分 gather 仍然有开销，不能计入软件传输开销。
- 最终 DRAIN 等整页队列清空，检查半页属于连续前缀，再转置尾页并走原三布局写回校验。
  比较时分别看 input 消费、EXEC 等待、生成及最终 DRAIN；QEMU 解绑日志的
  `pages` 是转置的源页数，`fallback_bytes` 是 SPARF 从 token 布局提取的 channel 元素字节数。

## 同步双槽连续接收实验（2026-11-25）

默认仍是一槽一片。两个 input 槽时可设置 `CEMU_FDM_SYNC_BANKS=1`（沿用历史变量名），同步和异步均可启用。
每槽至少容纳一次最大应用写产生的全部线缆字节：原包去掉一个 512 B 头，按每
4 KiB 数据最坏一个片头（含最后一个非整页片段）预留；单命令长度、片段协议、
应用写次数均不变。容量是保证，不是要求同一写必须进入同一槽；也不按包 ID 等齐。

- 接收端优先往尚未封闭的槽尾预留连续空间，PRP DMA 直接写到该位置，不再搬一次 KV。
  一次命令一条片头，物理槽内偏移只用来找这条片头；逻辑 KV 坐标和 payload 偏移仍以片头为准。
- 算子空闲时只要槽首已就绪就封槽，不等攒满。已开始的尾片 DMA 结束后，算子依次消费
  这个槽的各片；另一槽可以连续接收。消费最后一片后才整槽复用。
  这是一次交接多个片段，不是把多个片段重新拼包，也不改变现有缺页/忙时的重试。
- APPEND 的同步命令仍在收到并满足自己的模型时间后确认；不等槽内其他片或聚合。
  异步模式复用同一槽尾接收路径，但每条尾片保留自己的待完成命令，提升为槽首并消费成功后才允许回该命令的 CQE，不等整槽清空。
  DRAIN 仍等消费及写回。双槽的容量和描述条目都是有界的，聚合持续落后时仍会背压。

**复测**：Host 关闭旧 QEMU 后用 `bash CEMU/femu-scripts/build-async-guest.sh` 构建
配套 QEMU、算子、内核和模块，按原 Llama B8 启动配置换用新内核/模块；保留原先的
copy-only 设置及 `CEMU_NATIVE_SLOT_TRACE=1`。Guest B8/P1024/D16 使用与对照相同的标定和参数：

```bash
CEMU_FDM_SYNC_BANKS=1 CEMU_FDM_IO_MODE=sync CEMU_IO_BACKEND=ioctl \
CEMU_FDM_LARGE_FRAGMENTS=1 CEMU_VLLM_KV_PACK=direct CEMU_VLLM_STACK_TRACE=1 \
CEMU_VLLM_SYNC_DELIVERY=1 bash /root/CEMU/femu-scripts/vllm-opt-guest-test.sh \
  /root/CEMU/build/copy-only-direct-softmax.json
```

对照轮只把 `CEMU_FDM_SYNC_BANKS` 改成 `0`，两轮均需干净的 NVM namespace；
Guest 启动脚本为扩槽补足 data MR 总量，避免挤占暂存页。检查输出 token、APPEND 数、
每片聚合次数和 DRAIN 后，再比较 Prefill 与 `fragment-summary.json` 的会话指标：
`tail_fragments` 表示追加进槽尾的片数，`tail_received_during_other_consume` 表示
接收完成落在另一槽消费区间的尾片数，`peak_resident_fragments` 是同时驻留的片段峰值。
用 `queued → granted` 衡量准入等待；尾片的 `ready` 是提升为槽首并可消费的时间，
不要把 `received → ready` 当成 DMA。分片数受物理页布局影响，对比应同时报告命令数。

<a id="vllm-fragment-baseline"></a>
## vLLM 片段基线验收（2026-11-18）

日志组 `fragment-ab.N1aTh2`：OPT-13B，B8/P1024/D16，两个 input 槽，32 LUN，
同一份 Softmax ratio；每轮使用独立的新 QEMU/NVM。两轮各 5440 个应用 APPEND、
640 个 EXEC，最终 drain 通过，8 条输入及其输出 token 逐条一致（不是完整 logits 参考对照）。

| 模式 / 日志后缀 | 设备完成边界 | APPEND 片段 | Prefill (s) | Decode (s) | generate + drain (s) |
|---|---|---:|---:|---:|---:|
| sync / VM0uBo | 接收及写入模型 deadline | 11182 | 34.2430 | 13.4894 | 52.0704 |
| async / jCoFBv | 片段消费完成及 deadline | 10652 | 17.8549 | 14.0799 | 35.6361 |

按各自 session 对照前台 input APPEND 和后台聚合记录：同步 Prefill/Decode 各
6062/5120 条，异步各 5532/5120 条，所有后台记录的 `aggregate_calls` 都为 1，
两轮 `busy_retries`、`space_retries` 均为 0。两轮有效 KV 都是 6500 MiB；
片段条数差异全部发生在 Prefill。这是本次观测，不是有背压时禁止重试的协议要求。

以上是开启各模式诊断时的一对测量，不含权重加载；不是无 trace 的性能均值，也不能把差值单独归因给锁。

## 可选实验：放宽 Guest 队列的片段字节上限

B8 正式测试默认仍使用 1280 KiB 槽，不修改 Guest 队列。独立启动一轮相同配置的全新 Guest/NVM 后，可在 Guest 执行：

```bash
CEMU_FDM_LARGE_FRAGMENTS=1 CEMU_FDM_IO_MODE=sync CEMU_IO_BACKEND=ioctl \
  bash /root/CEMU/femu-scripts/vllm-opt-guest-test.sh /path/to/matching-softmax.json
```

把最后的路径换成基线同模型的标定文件。此开关不改变应用 APPEND 数或完成边界；把槽扩为 4100 KiB，并在必要时调高 FDM 实际转发到的控制器 NSID 1 队列的 `max_sectors_kb`。这在运行期间影响该 Guest 队列的所有 I/O，不应在共享业务盘上做；脚本退出时恢复原有效值。超过硬件限制则拒绝运行。实际读回的队列设置在 `workload-settings.txt`。

块层取队列上限与槽长的较小值，扣除 512 B 片头，非尾片再按页对齐。新值允许容纳一个 Llama Prefill 包的 4 MiB KV，但 iomap 已分出的 bio 不会重新合并，SG 段数等限制仍有效。应在相同 trace 设置下对比应用 APPEND 数、设备 APPEND 片段数、片长分布和 Prefill 时间，不能仅凭配置断言每包一条命令。

## 同步/异步与协议迁移的关系

本次片段协议用于替换旧整包协议，不新增第三套长期 I/O 模式。最终同步 pwrite
和 io_uring/io-wq 都经 FDMFS 的 write_iter 进入同一片段实现，仅保留必要的
同步等待/异步回调以及设备完成边界区别。普通 FDM 文件仍走普通读写路径。
目前新旧分支是过渡状态：新路径未闭环前保留可运行基线，完整验证后删除旧包 ID、
准入描述和整包收齐路径，不能让它们成为新片段模式的隐式依赖。

## 已确认的设计边界

1. **不扩展设备可见的 NVMe 命令格式。** 不新增 opcode/flags，不用保留字段、
   MPTR 或 PRP 表藏入 KV 语义。坐标、逻辑偏移和有效长度全部放在 payload 片段头。
2. 应用继续提供整层/序列的 KV 语义头；内核复制必要元数据并填写最终片段范围，
   不负责解释 KV 坐标到暂存页的映射。
3. 利用已有 C++ 复制调整源对齐。内核单独生成片段头，通过合法 SG/PRP 引用
   原 KV 页，目标是不再增加一次大块 KV 复制。
4. 设备每条命令领取任意空闲 input 槽；不按整包 ID 归组，不设普通/补洞槽之分。
5. 算子处理一个已收到的命令片段，按坐标写入暂存区；本片段不再被访问后即可
   归还 input，不能等其他 K/V 片段或整个应用包。
6. 暂存区继续按坐标提前分页/预留缺口位置。K 写 Token-K/Channel-K，V 写
   Token-V；三种布局完整后才允许对应 token/head 就绪并推进连续 accepted。
7. 第一版约束完整向量边界并显式校验；部分向量覆盖表仅先记录，后续独立实现。
8. 同步/异步可选择；同步写以接收完成为边界，异步写以片段消费完成为边界，
   原始写的完成汇总、失败及 drain 必须闭环。普通 FDM/Q/mean/EXEC 不因 KV
   封装被误加片段头，已有 Attention 算法与 NAND 放置规则不改。
9. 上述决定不能静默替换。发现限制或冲突，应先定位、更新本文并说明差异，
   不以新增 NVMe 私有字段、额外整段复制或恢复整包等待作为隐含绕过。

## 计划与验收门槛

下表记录实际实现状态；旧路径的 PASS 不能勾选新路径的进度。

| 阶段 | 状态 | 交付和验收 |
|---|---|---|
| P0 接口冻结 | 已接线 | APPEND/DRAIN payload、120B v4 设备绑定与32B主机注册 ioctl 已实现并校验 ABI；不扩展 NVMe I/O 命令 |
| P1 源布局与单命令 | 已接线 | 同步/uring 共用页末原头布局；内核注册启用、头页+原 KV 页 PRP、原写长度回传与源回收已接；真实 Guest DMA 待验 |
| P2 多片段与接收槽 | 进行中 | request→空槽→PRP DMA→RECEIVED 已接入生产 poller；满槽排队、复用、两种完成策略通过模块测试及 QEMU qtest，Guest 完整链路待验 |
| P3 增量聚合与就绪 | 已接线 | 常驻消费者、K/V 位图、accepted/committed、NAND drain 和提前 EXEC 等待已连接；qtest 检查实际 Flash 内容及缺洞拒绝 |
| P4 完成与故障 | 进行中 | 两种 CQ 边界、取消/reset、原写汇总、终止式 drain 和失败清理已接并测试；真实 Guest 超时/并发失败及回收仍待验 |
| P5 完整测试 | 入口已接，待实跑 | vLLM/FlexGen 同步/异步显式选择 fragment；命令级槽 trace 和传输量已接；旧包级软件栈分析不能直接套用 |
| P6 部分向量扩展 | 后续 | 有界覆盖表、重复/交叠处理、非完整向量片段和新尺寸，不能在第一版静默启用 |

每阶段记录实际改动文件、测试命令/结果和仍未验证内容。不得把只编译通过写成
完整模型验收；不删除尚用于同步/异步基线的旧代码以掩盖回归。

### 2026-11-17 第一批实现记录

- `hw/femu/fdm_kv_fragment.h/.c`：512B 小端 APPEND 片段头、无动态分配的
  范围规划/校验、完整向量坐标反解。迭代返回同一 kind/batch/head 的连续 token
  区间，不逐元素迭代；不复制 KV，也不访问 NVMe 命令保留字段。
- `linux-cemu/include/uapi/linux/cemu_fdm_fragment.h`：匹配的内核 ABI 声明；
  单测逐字段检查偏移和总大小。第一批仅声明；第二批开始由驱动构造此头，
  FDMFS 生产调用仍未接入。
- `guest/owned_write_buffer.h`：拥有分配基址、独立数据视图；只复制一次源数据，
  只清零尾部填充。同步 `write_range()` 与异步 `uring_submit_write()` 复用它。
  异步请求独占源分配，避免原来额外的 shared_ptr 源缓冲控制块。
- `uring_submit_write(..., prefix_bytes)` 支持显式将 512B 应用头放在页末，
  令紧随其后的 KV 页对齐。**生产调用默认仍传 0**；只有协议绑定成功后才能
  接入新布局。此参数不是协议开关，不改变 payload 内容，也不修改设备语义。
- 新测试：`guest/test_fdm_fragment.c`、`guest/test_owned_write_buffer.cpp`、
  `python/test_fdm_fragment.py`；已有 `test_io_transport.cpp` 增加页末头的异步
  写回读及源内存生命周期测试。

已验证：新 Python 驱动的 3 项测试（含跨仓库 ABI）、旧协议 9 项测试及旧 ingress
测试通过；ioctl/uring 两种客户端构建通过。CTest 的片段、源缓冲、Future handles、
client profile 测试通过。Host 的 io_uring_queue_init 返回 EPERM，真实 ring/提交失败
测试跳过，不能声称已经验证实际异步 DMA。此批没有运行 Guest 全模型测试。
新增 C/C++ 基础模块的 ASan/UBSan 检查通过；LeakSanitizer 受当前 ptrace 环境限制，
运行时关闭泄漏检测，该结果不包含泄漏扫描。

复现基础测试：

```bash
cd /home/lihan/cemu
python3 -m unittest discover -s CEMU/tests/cemu/instattention/python -p test_fdm_fragment.py -v
python3 -m unittest discover -s CEMU/tests/cemu/instattention/python -p test_fdm_protocol.py -v
python3 -m unittest discover -s CEMU/tests/cemu/instattention/python -p test_fdm_ingress.py -v
```

### 2026-11-17 第二批：块层拆分与驱动片段准备

- `linux-cemu/include/linux/cemu_fdm_fragment.h`：原写共享的只读描述上下文、
  字节范围校验和头部填充。只处理字节，不解释 KV 到暂存页的映射。
- `linux-cemu/include/linux/blk_types.h`：bio 内部增加只读上下文指针；沿用
  bio 初始化、克隆和拆分时的清零/复制。这不是设备可见的 NVMe 字段。
- `linux-cemu/block/blk-merge.c`：仅对片段标记的 bio 预留 512B 头部额度，
  非末尾片段按 4096B 边界拆分，禁止合并片段请求；容量不足时明确失败，
  不产生零长度拆分，不改变普通文件 I/O 的限制。
- `linux-cemu/drivers/nvme/host/pci.c`：每个最终 request 从现有 coherent 页池
  分配头页，512B 头放在页末。PRP1 指向头；PRP2 直接引用首个 KV 页或引用
  原驱动生成的 PRP List。原 KV 页继续使用原 SG/DMA 映射，没有再复制 KV。
  头页占用 4096B 分配，但线上只传 512B；没有为整个 payload 分配副本。
  请求完成及构造/映射失败时回收头页，保留现有数据映射清理路径。
- 新路径写入原有 MemoryWrite 的 `sb`、`length` 和 PRP，保留字段清零；
  `sb` 预期为显式绑定的接收入口，实际 KV 偏移只存在 payload 头里。
  旧整包分支保留，不把旧协议私有字段混入新片段路径。
- `guest/test_fdm_fragment_prp.c` / `python/test_fdm_fragment_prp.py`：提取
  当前实际块层拆分及 NVMe 构造/回收函数，以 mock DMA 检查拆分、PRP2、
  小表/多页链表、队列上限、分配失败、错位拒绝、池回收及普通 PRP 回归。
  测试链接设备端真实片段解析器，核验生成头的兼容性；另跑 ASan/UBSan。

**第二批结束时的接通边界**：FDMFS 尚不生成 `bi_cemu.fragment`，客户端也未启用新布局；
驱动路径暂不进入实际工作负载。尚未完成新绑定、设备按命令入槽、增量聚合、
完成汇总及 drain。模拟 DMA 测试不代表真实 DMA/Guest/vLLM 已通过。

复现第二批检查：

```bash
cd /home/lihan/cemu
python3 -m unittest discover -s CEMU/tests/cemu/instattention/python -p test_fdm_fragment_prp.py -v
make -C linux-cemu -j4 drivers/nvme/host/pci.o block/blk-merge.o fs/fdmfs/file.o
```

两项模拟测试（普通和 ASan/UBSan）通过；模拟池检查资源回收，ASan 运行仍关闭
当前环境不支持的 LeakSanitizer。内核对象编译通过；未安装模块、重启 Guest 或跑模型。

### 2026-11-17 第三批：FDMFS 原写提交与完成

- `linux-cemu/fs/fdmfs/fragment.c`：独立实现片段写入路径，避免继续扩大旧整包
  `file.c` 的分支。读取应用既有 88B 语义头，检查会话、长度及源对齐，跳过原
  512B 头，只把原始 KV 页及尾部填充交给 `iomap_dio_rw()`。没有新包 ID、
  没有准入描述 DMA 分配，没有再次复制整段 KV。
- 每个原写只分配一个带 512B 不可变头模板的上下文，所有 bio 共享其指针。
  `fdmfs_submit_fragment()` 检查 iomap 自己拆出的 bio 边界，并设置
  `bi_cemu.fragment`，连接第二批的块层拆分和驱动头页/PRP 构造。
- 共用同步/异步提交实现；按原写占用在途额度。同步等待 DIO，异步接受
  `-EIOCBQUEUED` 并在完成回调收尾。DIO 只计数据字节，成功后恢复应用原写的
  字节数（含原头），不能把每条命令新增的头算成应用写入量。短写或已提交 I/O
  出错会标记绑定失败，避免应用将部分聚合当成完整成功。
- 提交方/完成方分别持有引用，覆盖“完成回调先于提交函数返回”的情况；最后一份
  引用才释放上下文和 file 引用。新路径不再分配旧的 coherent 准入描述。
- `fdmfs.h` / `file.c` / `Makefile`：加入内部注册接口、入口路由及编译对象；
  注销等待在途写结束后清理片段配置。注册默认保持 failed/未启用，必须等设备
  对应协议绑定成功才能调用现有 enable 接口。**目前还没有绑定调用者启用它**，
  不会因使用 io_uring 或旧同步绑定而误切换协议。

当前显式限制：只接受 APPEND 和连续用户地址视图（现有 pwrite/IORING_OP_WRITE
所用的 ITER_UBUF），KV 起点须 4096B 对齐；不支持 WRITE_FIXED/多段 writev 的
迭代器，不用额外复制兜底。绑定要求向量字节数整除 4096，片段上限至少 4608B。
原写逻辑范围暂要求落在已固定文件范围内，单片段传输上限与原写上限分开记录。
DRAIN、接收窗口的设备协商和端到端错误清理仍待连接；不能用普通写替代 drain。

新增 `guest/test_fdm_fragment_write.c` / `python/test_fdm_fragment_write.py`，
直接编译实际 FDMFS 实现，以 mock iomap/bio 覆盖同步、异步立即完成、异步延后
回调、回调先于返回、短写/错误、分配/取头失败、在途背压/中断、禁止未启用写入、
非法 bio 边界及尾部填充。测试同时调用实际片段头构造 helper，检查 KV 源地址不变、
只复制 88B 小头、无包 ID/描述地址、上下文和文件引用恰好回收一次。

```bash
cd /home/lihan/cemu
python3 -m unittest discover -s CEMU/tests/cemu/instattention/python -p 'test_fdm_fragment*.py' -v
make -C linux-cemu -j4 fs/fdmfs/ drivers/nvme/host/pci.o block/blk-merge.o
```

第三批验证结果：7 项片段测试（含两组 ASan/UBSan）、旧协议 9 项及 ingress 1 项
通过；客户端构建及相关 6 项 CTest 通过。FDMFS 目录与块层/驱动对象编译通过，
仅见已有未使用函数警告。没有安装模块，没有把 mock iomap/DMA 测试当成真实
内核并发或设备 DMA 验收；新路径尚未运行 Guest 模型。

**下一步**：接通新接收窗口/绑定与客户端源布局选择；设备按命令领取槽、
消费片段，并补齐原写完成与 drain。必须先完成协议协商再启用新路径，不能直接把
加头后的命令发给仍按整包接收的旧设备入口。

### 2026-11-17 第四批：复用现有槽状态的命令片段接收接口

- `hw/femu/fdm_kv_receive.c/.h`：新增 `fdm_kv_fragment_acquire/record/release`。
  入槽只扫描空闲槽，一条命令独占一个槽；不查包 ID，不区分普通/补洞槽，
  不读取额外准入描述。返回 input 目的地址供后续真实 DMA 使用，满槽返回 BUSY。
  两条命令可以同时处于 RECEIVING，完成先后顺序不受整包 token 顺序限制。
- record 在调用者完成整条命令 DMA 后校验原有片段解析器、会话、几何、长度和
  尾部填充，输出坐标并将槽标记 RECEIVED。此处不更新 received_heads/accepted，
  不等待原应用写的其余片段。非法头或 DMA 长度不一致使绑定失败，不能发布就绪。
- 直接复用原 `slot_publish()` 的模型时间检查，以及 `slot_begin_unordered()` /
  `slot_pause_unordered()` 的轮询消费交接。消费完成必须为 RX_AGGREGATED，
  才能经新 release 回收；一个片段释放时无需等待另一个片段收齐或消费。
  共用旧槽结构只是 ABI 迁移手段：片段路径的 transfer_id 始终为零，不参与协议。
- 热路径无动态分配、无额外 KV 复制；不扫描/清空旧整包接收位图，回收只重置
  定长控制字段，不清空 input 数据。小头和最多 511B 的填充仍严格校验。
- `hw/femu/meson.build` 将实际片段解析器加入设备构建。接收单测链接实际
  receive/fragment/ingress/admission；验证并发、反序 DMA 完成、满槽背压、
  模型时间、消费暂停、槽复用、跨 K/V 边界、错误锁存和旧整包接收回归。
  额外检查 1000 次复用、不写旧位图/就绪计数，并运行 ASan/UBSan。

**边界**：这些接口已加入设备编译，但实际 `fdm_kv_request.c` 尚未调用它们；
测试的 DMA 是内存复制，聚合结束由测试设置，不能算真实 I/O 或增量算子验收。
仍需接入新绑定、request 的槽所有权/错误完成、K/V 分离聚合与位图、CQ 完成策略
和 drain，再启用客户端新对齐布局。目前完整模型仍走旧基线，不增加第三个运行模式。

```bash
python3 -m unittest discover -s CEMU/tests/cemu/instattention/python -p 'test_fdm_fragment*.py' -v
ninja -C CEMU/build qemu-system-x86_64
```

第四批验证：9 项片段测试（含三组 ASan/UBSan）、旧协议 9 项和 ingress 1 项通过；
QEMU 编译链接通过，仅见已有 compute.c 未使用变量警告。ASan 仍关闭当前环境
不支持的泄漏扫描。未安装内核模块、重启 Guest 或执行真实模型。
使用 QEMU 实际编译参数的片段接收、旧 ingress 接收、布局/聚合与 reorder 四项
测试也通过；已有直接编译 receive.c 的测试及聚合 microbench 补入 fragment.c
链接依赖，避免新增解析调用造成这些独立目标缺少符号。

### 2026-11-17 第五批：命令片段增量聚合与 K/V 就绪

- `hw/femu/fdm_kv_fragment_aggregate.h`：MR0 尾部独立的片段进度结构，
  各 `(batch, layer, head)` 两张持久位图，K 完成表示 Token-K/Channel-K 都已写好，
  V 完成表示 Token-V 已写好。每个 input 槽只记录一个消费字节游标，不按包 ID
  查找。位图占 `2 * head_count * ceil(max_tokens/8)` 字节，另加定长控制结构；
  不分配全量每元素位图，不改变原有 424B buffer ABI。
- `hw/femu/fdm_kv_buffer.c/.h`：初始化时从 MR0 arena 一次分配并清零上述结构，
  片段窗口沿用既有三布局暂存页预算。旧整包 reorder 和片段进度不能同时配置。
  新 `fdm_kv_fragment_drain_valid()` 检查无占用 input、无未消费进度、K/V 都恰为
  accepted 前缀、页面有效量一致；不能把只有 K 或后序缺口当作可成功 drain。
  这是供后续屏障调用的校验函数，**不是已完成线上 drain 接线**。
- `tests/cemu/kernel/fdm_kv_aggregate.c`：新增 `fdm_kv_aggregate_fragment_v1()`。
  使用真实片段解析器反解坐标，直接读 input 中的 payload，不拼回原整包。
  无背压时一次调用消费整条命令：函数内部逐段跨越 K/V、batch/head 边界。
  若途中遇到暂存空间或读者等背压，仅保存已完成字节数，发布已有进展后让出；
  恢复时从阻塞段继续，不再次复制前段。完成命令不等于 NAND 已写回。
- 复用原 page hash、提前分页、Token-K/V memcpy、Channel-K 转置和 ready page
  入队逻辑；源地址改为显式片段指针。每轮先为三布局及前序缺口一起预检空间，
  再分配与复制。K 两份数据落好才置 K 位，V 落好才置 V 位；两者均完成才推进
  连续 accepted。重复/交叠的已完成同类向量明确拒绝，不能重复累计页面有效量。
- 位图在页写回后仍保留。accepted 前进时重检各 kind 的 committed，防止某种
  布局提前下放后因没有新 writer 完成事件而滞留；仍在暂存区/写回途中的页不会
  被当作已提交。原 writer 的完成事件推进逻辑保留。
- 此入口的 `append_commands` 暂按完成的**命令片段**计数；
  `appended_head_tokens` 只统计首次 K/V 同时完成的 head-token，不按 K/V 双计。
  后续接入客户端/报告时必须区分应用写次数与 NVMe 片段次数，不能沿用旧的
  两端 append_commands 相等断言。新入口尚未接入旧逐阶段 profiler。

新增 `guest/test_fdm_fragment_aggregate.c`，从真实 buffer 初始化、片段入槽/发布、
算子动态库执行到 input 回收串联测试。覆盖 FP16/FP32、K/V 分离/反序、跨 K/V
和 batch/head、前序缺口、模拟写回、committed 重检、重复拒绝、模型时间、读者与
空间背压，以及多轮中间暂停恢复。逐元素核验三种布局；ASan/UBSan 一并执行。
测试 writer/NAND 由内存模型模拟，不代表真正 DMA/NAND/Attention 已端到端验证。

```bash
python3 CEMU/tests/cemu/instattention/python/test_instattention_qemu_io.py \
  InstattentionQemuIoTest.test_fdm_fragment_aggregate \
  InstattentionQemuIoTest.test_fdm_fragment_aggregate_sanitized \
  InstattentionQemuIoTest.test_fdm_kv_layout \
  InstattentionQemuIoTest.test_fdm_reorder \
  InstattentionQemuIoTest.test_fdm_consume \
  InstattentionQemuIoTest.test_fdm_writer_reorder -v
```

**仍未启用实际负载**：还要连接 binding 初始化/符号加载、真实 request 与 DMA、
常驻轮询的新聚合入口、同步收到/异步消费后的 CQ、错误/解绑及最终 drain，
再启用客户端源布局并更新统计检查。窗口越界和暂存资源耗尽的端到端前进性仍需
在上述接线时验证，不能仅凭“提前分页”宣布不存在背压或死锁。
模块测试只接受完整向量；半向量覆盖仍为后续计划。
第一版还要求原应用写的单流 `token_count <= fragment_window_tokens`，否则明确
拒绝，而不是处理到窗口中途后等待同一命令尚未消费的 V。绑定启用时必须按实际
Prefill 长度核对该窗口及对应暂存预算；这不代表“任意窗口配置都能前进”。

第五批验证结果：9 项片段基础测试、`test_instattention_qemu_io.py` 的 12 项
测试及 5 项片段 CTest 通过，包含新聚合 ASan/UBSan、旧整包聚合/常驻消费/真实
writer 完成函数回归。新增初始化失败无副作用、窗口不足拒绝及 drain 缺口检查。

### 2026-11-17 第六批：绑定、真实请求路径与消费/CQ 接线

本批将已有片段模块接入设备正常入口，不再仅由测试直接调用聚合函数。
**旧客户端仍使用旧绑定，未自动切换 Guest 工作负载。**

#### 设备绑定

`hw/femu/fdm_kv_buffer_abi.h` 新增 120B `FDMKV_BindFragmentParams_t`：
base.version=4、transfer_protocol=3；前 88B 沿用基础配置与槽数量，后 32B 为：

| 偏移 | 内容 |
|---|---|
| 88 | completion_policy，1=接收完成、2=消费完成 |
| 92 | max_pending_commands，包含待入槽、已接收及待完成命令 |
| 96 | window_tokens，64 位暂存预留窗口 |
| 104/112 | 两个保留的 64 位字段，必须为零 |

这是通过既有绑定入口传递的**初始化数据**，不是 NVMe I/O 命令新增字段。
`fdm_kv_binding.c` 识别 v4，初始化 fragment_progress、加载
`fdm_kv_aggregate_fragment_v1()`，启动原常驻服务。窗口与暂存预算复用 buffer
初始化检查；命令上限必须覆盖已建 SQ 的请求池总容量，后建 SQ 也检查预算。
不创建旧 ingress/admission 表、不加载补洞算子、不解析描述 DMA 地址。
同一片段协议支持两种完成策略；v1/v2/v3 旧绑定暂留作基线回归。

#### 接收与完成路径

`fdm_kv_request.c`、新增 `fdm_kv_fragment_request.c`：

```text
原 NVMe poller 取 SQ 命令
  → fdm_kv_request_claim：依据已绑定 input 入口识别片段模式
  → fdm_kv_fragment_submit_locked：登记原 NvmeRequest，暂不 DMA
  → fdm_kv_requests_poll / step_locked
  → 任意 EMPTY 槽：直接 dma_write_prp 到 slot.input
  → 校验 payload 内 512B 片段头和尾部 padding
  → RECEIVED，保留模型完成时间
  → 常驻服务发布 READY、调用片段算子
  → 消费完成：标记原 request.consumed，再断开槽引用、允许槽复用
  → 原 poller 的 queue_io_completion → 原 NVMe CQ 路径
```

- 每条命令独占一个槽；请求链保留原 SQ 请求池对象，不按包 ID 查表、
  不分配额外准入命令描述符、不复制整段 KV。启用诊断时仅给后台记录保存
  64B 命令快照，避免 CQ 后引用已复用的请求。普通 FDM/Q/mean/EXEC 不走此入口。
- 无槽时命令在有界 request 链轮转；一次最多推进预算内的命令，有多个空槽就能
  在同一轮装入多条命令。不会沿用旧路径在 SQ 头等槽。
- 同步策略：实际 PRP 拷贝完成且模型 deadline 到达即可提交 CQ；后台仍占有槽。
  清除槽对原 request 的引用，后台只使用自己的记录和 input 数据。
- 异步策略：同样必须经过接收 deadline，另外要求该命令已经被算子消费。
  **不等待另一条命令里的 V/K，不等待整个应用写收齐。**
- 消费事实存于原 request，而非通过“当前槽是否为空”推断。槽提前复用后，
  旧请求仍能正确完成，且不会清掉新请求的槽引用。
- 命令预算超限、非法头、DMA 失败、Abort 明确失败本会话；停止后沿原取消/reset
  入口归还所有 request。解绑检查请求计数，不能在已失败但尚有请求时释放 binding。

`fdm_kv_consume.c` 复用常驻轮转、host 可见性准备、模型时间门限、writer 唤醒与
Attention 发布。新分支调用片段入口，按结果执行 release/pause，不 pin 包、不等
包序号。BUSY/NO_SPACE 保留游标与 input，不能冒充成功或释放数据。
- 每个 input 槽在设备运行时有独立的 payload 锁；不改变 Guest 可见的 FDM 布局。
  队列、槽的认领与状态发布、pending 引用由共享的交接锁保护。认领后释放交接锁，
  PRP DMA 只占目标槽。聚合在 CONSUMING 槽上持本槽锁和暂存区元数据锁，不持交接锁。
  两条路径都先放开本槽锁，再重新取得交接锁发布结果；此间槽尚不可复用。
  接收端不再依据并行窗口标志选择锁，也不等待聚合的元数据锁。同步仍在 received
  并满足 deadline 后完成，异步仍等 consumed；采集 trace 时应比较空槽闲置总量及
  rx_lock 等待，而不是仅看 metadata_lock 是否为零。

`fdm_kv_attention.c` 将片段模式也纳入“KV 尚未到 input 仍允许 EXEC 等待 accepted”
的路径与 30 秒有界等待，避免错误套用旧整包槽快照检查；Attention 算法不变。
片段模式下每个请求涉及的 (batch, layer, KV head) 都必须有 accepted ≥ 该行的
valid_tokens；已超前不报错，补洞时跳过目标值也会唤醒等待者。读取上界仍是
EXEC 请求的 valid_tokens，不是最新的 accepted。旧整包模式保持精确匹配。
`fdm_kv_writer.c` 在开始 drain 前检查无在途片段且 K/V 完成事实为连续前缀。
**这里只接了 writer 前置校验，尚未实现新的主机最终屏障/触发协议。**

#### 验证与当前边界

- `guest/test_fdm_fragment_pipeline.c`：生产 request/receive/consume + 实际算子动态库，
  DMA/NAND 用测试替身。覆盖接收 deadline、同步先 CQ 后聚合、异步聚合后 CQ、
  满槽、槽先复用再完成旧请求、单 K 完成即释放槽但 accepted 不前进、reader 背压、
  坏头/DMA/准备失败、命令预算超限、Abort/cancel。完成回调立即释放源数据，
  ASan/UBSan 检查后台没有继续借用源缓冲区。双线程回归暂停槽 0 的算子，让槽 1
  在其返回前完成 DMA 和 READY，分别检查两种 CQ 策略，并覆盖并行 DMA 失败。
- `python/test_fdm_kv_binding.py` 新 qtest：启动临时真实 QEMU，从标准 64B 命令
  入 SQ，PRP1 指向页末 512B 头、PRP2 指向下一页 KV，倒序传 V/K 片段，验证
  两种完成策略、三布局内容、统计、非法绑定拒绝和控制器 reset。
- 新 Attention qtest：EXEC 先于 KV/Q/mean 提交，片段就绪后继续计算，对比输出，
  检查双 Attention MRS 与代次复用。使用 CPU 算子，不代表完整模型或 GPU 已验收。
- 原同步接收/聚合、旧异步整包 drain/Flash、SQ 扩容/reset、旧 Attention qtest
  同时回归。原逐阶段 aggregate profiler 与包 ID 分组统计没有自动变成片段口径。
  当前基础 I/O/后台日志可按 qid/cid 与时间关联，packet_id=0；片段槽 trace 和正式
  报告适配仍需补，不能用旧包 ID 分析器把这些记录合并为一个包。

复测入口：

```bash
ninja -C CEMU/build qemu-system-x86_64
python3 CEMU/tests/cemu/instattention/python/test_instattention_qemu_io.py -v
python3 CEMU/tests/cemu/instattention/python/test_fdm_kv_binding.py \
  FdmBindingDeviceTest.test_fragment_public_bind_prp_consume_and_reset \
  FdmBindingDeviceTest.test_fragment_exec_before_kv_q_mean_and_generation_reuse \
  FdmBindingDeviceTest.test_unordered_public_bind_dma_aggregate_drain_and_flash \
  FdmBindingDeviceTest.test_unordered_public_queue_growth_and_inflight_reset \
  FdmBindingDeviceTest.test_unordered_exec_before_kv_q_mean_and_generation_reuse \
  FdmBindingDeviceTest.test_native_write_aggregates_without_execute -v
```

本批 QEMU 构建通过；14 项模块集成测试（含两组 ASan/UBSan）、9 项片段基础
测试、6 项片段 CTest 及上述 6 项 QEMU qtest 通过。未安装内核模块、重启现有 Guest、使用 GPU
或运行 vLLM/FlexGen 完整模型。

**第六批结束时的待办（第七批已接线，完整 Guest 验收仍保留）：**

1. Guest 内核识别 v4 初始化描述，调用已有 `fdmfs_register_fragment_input()`，
   区分原应用写容量和每条命令 wire 容量；设备绑定失败必须撤销本地注册。
2. 客户端选择 v4 与页末原头布局；同步/uring 共用新 payload 协议，不再填旧
   包 ID/描述地址；启动参数继续只表达同步或异步，不长期保留第三套软件栈。
3. 最终 drain：先禁止后续提交、收齐原写 CQ，再确认设备片段消费与 K/V 无洞，
   再触发 NAND drain；失败、超时与资源释放都必须有明确结果。不能将旧 512B
   DRAIN 包直接发到当前只接受 APPEND 的片段入口。
4. 按实际 Prefill 长度/并发流核对窗口与暂存预算，验证窗口/资源耗尽的前进性；
   超窗口后所有槽被占用的情况不能仅凭“提前分页”宣称不会死锁。
5. 更新片段 trace/统计口径，执行 vLLM 优先、FlexGen 回归的完整同步/异步测试；
   此后才清理旧包 ID、描述 DMA、整包准入/收齐实现。
QEMU 编译链接通过，只有已有未使用变量警告；未更新 Guest 模块或运行真实模型。
ASan 检查仍关闭当前环境不支持的 LeakSanitizer。

### 2026-11-17 第七批：主机入口、最终 drain 和正式测试接线

#### 调用链与模式

```text
Python 原整层/序列 KV 包（仍为原语义头 + K + V）
  → bind_fdm_kv_buffer(v4, write_bytes=原写上限, max_inflight=原写在途上限)
  → C++ 唯一一次源复制：原头在页末512B，KV 首地址4K对齐
      sync  → pwrite，等全部子命令接收完成
      async → 带 IOSQE_ASYNC 的 SQE，调用线程提交后返回，完成线程保留/回收源
  → FDMFS fragment_write_iter：额度、原头模板、固定源页、iomap DIO
  → bio/request 最终分片；驱动给每条命令独立头页，PRP 引用原 KV 页
  → 普通 memorywrite 命令，sb 固定为注册入口；逻辑偏移只放 payload 头
  → 任意空 input 槽 → DMA/模型 deadline → 常驻算子 → K/V done → accepted
  → sync CQ 在接收完成；async CQ 在消费完成；DIO 汇总为原写字节数
```

- `guest/cemu_client.cpp`、`io_transport.h/.cpp`、`pybind_module.cpp`：v4
  同步/异步共用提交前沿及源所有权实现。`UringWriteQueue::submit` 把 `prefix_bytes=512`
  传到已有 owned buffer，未添加 dispatcher 或第二次大块 KV 复制。
  sync 仍调用 pwrite，使用队列类不意味着同步模式也启动 uring 工作线程。
- `tests/cemu/cemu_ioctl.h` 与内核 UAPI：新增仅主机使用的
  `IOCTL_CEMU_BIND_FDM_KV_FRAGMENT`（0x09，32B）。前16B是原注册信息，
  offset16 为原写上限、offset24为在途原写数、offset28保留零。
  **这不是 NVMe 命令扩展，也不是设备准入描述 DMA**。设备仍只收到原120B
  v4 初始化配置；设备保留字段保持零。
- 内核 `cemu-kv.c` 注册调用 `fdmfs_register_fragment_input()`；设备绑定成功后
  才启用文件入口，失败撤销注册。关闭入口先唤醒额度等待者并等待已有 I/O 结束。
  `fragment.c` 的 APPEND/DRAIN 都支持同步返回和 `-EIOCBQUEUED` 完成回调，
  提交方/完成方双引用避免早完成导致上下文或 bio 元数据提前释放。
- Python 原包容量 `input_bytes` 和设备每命令 `slot_bytes` 分开。默认片段槽为
  1310720B（1.25MiB），两个同等槽；MR0 偏移按实际槽容量计算。
  vLLM/FlexGen 正式脚本的片段模式使用全长窗口、256MiB metadata、约12GiB data。
  初始化按全部逻辑页预算校验，容量不足在绑定阶段拒绝，不依赖“后台总能刷掉”
  的假设。当前 C++ 入口要求 `window_tokens == max_tokens`，不开放未经验证的小窗口。

#### 最终 DRAIN 是独立的终止屏障

1. C++ 在提交锁下封闭后续写，等已有原写 CQ（同步写在返回前已完成该等待）。
2. 将 Python 原512B DRAIN转换为片段控制头：相同新 magic/version，operation=2，
   session/generation 有效，其余字段全零。它是普通 memorywrite 的512B payload，
   不再次附加片段头，也没有 KV 数据、包 ID 或坐标描述地址。
3. 内核校验控制头，关闭新 APPEND 并等已有原写结束，然后下发控制写。
4. 设备达到模型 deadline 后释放 DRAIN 的 input 槽；待其他片段全部消费且
   K/V 无洞，再启动原 NAND writer。缺 K/V/前缀缺洞明确失败，不静默 flush。
5. 两种模式的 DRAIN CQ **都等 `sealed=1`**，即最后暂存页/在途 NAND 写完成。
   C++ 等此 CQ 后返回；APPEND 的“同步接收即返回”规则不适用于最终 DRAIN。

#### Trace 与统计

`fdm_io_trace.c` 的片段槽行使用 version=2、protocol=fragment；`transfer_id`
在这里仅是设备内诊断命令序号，不在 NVMe 命令/payload 中传递，也不参与分槽。
记录 queued/granted/received/ready/consume_begin/consumed/completed。
同步 completed 可早于 consumed，分析器不再强制两者为单调的包级阶段。
DRAIN 的 consumed 表示控制槽释放，completed 才表示最终写回完成。

`experiments/analyze_fdm_fragments.py` 提供每命令大小分布、命令数量、实际传输
MiB、有效 KV MiB、片段头及填充 KiB、每会话槽占用/等待峰值和阶段累计值；
检测提前复用、缺记录及失败。`--latest-session` 防止同一 QEMU 上多次实验混算。
这些累计区间可能重叠，**不是软件栈占比**；旧按包 ID 的 syscall 归因暂不使用。
脚本保留原始 uring、文件 I/O、设备及模型 trace，片段日志另存
`fragment-summary.json` / `fragment-analysis.txt`。

#### 已执行验证与边界

- QEMU 构建、客户端/pybind 构建、内核 cemu/cemu-kv/FDMFS 定向编译通过。
- 41项片段/内核实际函数mock/ABI/注册/脚本测试通过；14项设备模块集成测试通过，
  包含 ASan/UBSan。内核 mock 校验 APPEND/DRAIN 回调、padding、失败回滚。
- 7项真实 QEMU qtest 通过：两种完成策略、倒序K/V、slot trace、最终 drain/Flash
  内容、单边K/V drain拒绝、提前EXEC等待KV/Q/mean，以及旧协议回归/reset。
- CTest 20项中15项执行通过，5项因宿主无可用 io_uring/Guest 环境跳过。
  **未安装 Guest 内核/模块、未重启实际 VM、未运行真实 io_uring 或 GPU 完整模型。**
  软件连接完成不代表这些验收可省略。
- 半向量覆盖仍是后续计划；本版仅接受向量宽度整除4K的完整向量片段。
  旧整包路径暂留作 A/B 基线，完整 Guest 验收后再删除，不再往新路径添加旧依赖。

#### 下一次实际运行

新 ioctl 和 bio 元数据需要**匹配的新内核、全部模块、QEMU 和算子**，只重编
Python 扩展不够。沿用 [基线文档的构建/模块安装步骤](FDM_KV_IO_BASELINE.md)，
Host 启动时保留 poll 并打开槽 trace：

```bash
# Host：先关闭旧 Guest；不要在本命令中替换 Host 驱动。
cd /home/lihan/cemu/CEMU
CEMU_BUILD_JOBS=8 bash femu-scripts/build-async-guest.sh
sudo env CEMU_FDM_ASYNC_AGGREGATE=1 CEMU_FDM_AGGREGATE_MODE=poll \
  CEMU_NATIVE_SLOT_TRACE=1 \
  CEMU_NATIVE_KERNEL=/home/lihan/cemu/linux-cemu/arch/x86/boot/bzImage \
  bash femu-scripts/run-flexgen-b8-microbatch-test.sh
```

在 Guest 安装匹配模块并确认 GPU 后，优先 vLLM：

```bash
env CEMU_FDM_KV_PROTOCOL=fragment CEMU_FDM_IO_MODE=async \
  CEMU_IO_BACKEND=uring CEMU_FDM_MAX_INFLIGHT=2 CEMU_VLLM_STACK_TRACE=1 \
  bash /root/CEMU/femu-scripts/vllm-opt-guest-test.sh

# 同步对照：同一片段布局，只改变提交/完成边界。
env CEMU_FDM_KV_PROTOCOL=fragment CEMU_FDM_IO_MODE=sync \
  CEMU_IO_BACKEND=ioctl CEMU_VLLM_STACK_TRACE=1 \
  bash /root/CEMU/femu-scripts/vllm-opt-guest-test.sh

# FlexGen B8/MB4 回归
env CEMU_FDM_KV_PROTOCOL=fragment CEMU_FDM_IO_MODE=async \
  CEMU_IO_BACKEND=uring CEMU_FDM_MAX_INFLIGHT=2 CEMU_FLEXGEN_STACK_TRACE=1 \
  bash /root/CEMU/femu-scripts/flexgen-b8-microbatch-guest-test.sh
```

上述命令逐个运行；任意失败先保留日志/排查，不自动删 FDM 文件或继续下一项。
当前版本未更新内核或绑定失败时不会回落到整包协议。小规模无模型验收可沿用
`python/fdm_multislot_guest_smoke.py`，同样设置 fragment 和相应 sync/async 环境；
它验证文件固定、拆片、槽复用、accepted/committed 与 drain，不替代模型数值对照。

## 具体方案与修改位置

### 目标与各层职责

每条最终 NVMe KV 写命令传输 `[片段头][KV 片段][必要填充]`。不再借用
CDW2/3、CDW13/14/15 传准入描述地址、包编号和整包长度；不扩展命令大小，
不新增专用 opcode/flags，不把 `sb` 当作 KV 逻辑偏移，也不借 MPTR/PRP List
藏入坐标。PRP1/PRP2 只按原规则定位实际 payload，length 包含实际传输的头和
填充。修改驱动的分片、SG/DMA 组织代码不等于扩展设备可见的命令格式。
此处“不改命令”是相对于 CEMU 既有 Memory Write 协议，不表示原版普通 SSD
已能理解 CEMU/FDM。设备自动选内部槽对应接收窗口/队列接口；其地址语义须
显式协商，不能冒充普通 FDM 任意地址写入，也不能用隐藏的命令字段解决它。

| 层次 | 拟议职责 |
|---|---|
| 应用/Python | 提供原有 KV 语义头及原始 K/V payload，不改变模型、Attention 算法及 KV 的逻辑布局 |
| C++ | 利用现有源缓冲区复制调整对齐；保留异步源内存到最终完成，不额外增加整包复制 |
| 内核 | 读取/校验应用头格式，将其语义内容复制到各片段头；按最终分片填写逻辑偏移和有效长度，组织 DMA 页和完成汇总 |
| 设备接收路径 | 对已配置的片段接收入口领取任意空闲槽，DMA 接收头和数据；不按包 ID 归组，不需要先解析 KV 坐标来区分普通/补洞槽 |
| 常驻聚合算子 | 解析片段头，恢复 KV 坐标，直接聚合本片段到暂存布局，不等待原始大包收齐 |

内核只需理解协议封装、payload 起点/总长、对齐和字节范围，不必理解
batch/layer/head/token 如何映射到暂存页。应用层改动主要在 C++ 源缓冲布局和
所有权接口；不能据此认为内核和设备也只需要小改动。

### 片段头与统一偏移口径

每条命令都有完整的必要元数据，不能只给原包的第一条命令加头。

- 应用提供：batch 起点/count、layer、head 起点/count、token 起点/count，以及
  原应用头中的必要语义和校验信息。head_dim、元素字节数可携带或由绑定配置提供。
- 内核填写：`payload_offset` 和 `payload_length`，分别是该片段在原始 KV payload
  中的字节偏移、该片段有效 KV 字节数。还要有明确的片段头长度、版本及总量边界校验。
- 偏移 0 明确定义为原始 K 区的第一个字节，不含原应用包头、新增片段头或填充。
  原应用头提供元数据，不能再作为 KV 数据重复计入逻辑范围。
- `payload_length` 不等于命令传输长度：后者还包括片段头和必要填充。
- 不需要命令在整包中的序号。设备聚合不再要求按整包 ID 归组；旧 request_id 若
  保留在元数据中，可作诊断，不能再把它作为定位所必需的字段。
- Host 仍必须关联每个原始写请求和其子命令，汇总完成并回收源内存；设备仍需
  session/generation 或等效绑定身份，防止旧会话、复用槽及迟到片段污染新数据。

当前已编码的 APPEND v1 头（所有多字节字段小端，总长 512B）：

| 字节偏移 | 字段 |
|---|---|
| 0 / 4 / 8 / 12 | magic=`0x31464b46` / version=1 / header_bytes=512 / operation=APPEND |
| 16 / 24 | session_id / generation（各 64bit） |
| 32 / 40 / 48 | payload_bytes / payload_offset / payload_length（各 64bit） |
| 56 | token_first（64bit） |
| 64 / 68 / 72 / 76 | batch / layer / head_first / head_count（各 32bit） |
| 80 / 84 / 88 / 92 | token_count / batch_count / head_dim / element_bytes（各 32bit） |
| 96..511 | 保留，必须为零 |

线缆长度为 `align_up(512 + payload_length, 512)`。校验同时检查会话、绑定几何、
总数据量、范围溢出和完整向量边界。当前不接受 DRAIN 冒充 APPEND，未来的 drain
协议必须另行接通；不能删除旧路径 drain 后声称原有语义自然保留。

原始 KV payload 布局保持 `[全部 K][全部 V]`，每部分为
`[batch][head][token][head_dim]`，不是 K/V 逐 token 交错。令 B/H/T/D/E
分别为包内 batch/head/token 数、维度和元素字节数，则 K 区长度为
`B*H*T*D*E`。算子先判断 K/V 区，再对区内元素序号按 D、T、H 分解，
加上应用头中的坐标起点。片段跨 K/V、head、token 或页边界时必须分段处理；
优先保证元素对齐，不能把一个片段只当成一个 token。

### 复用现有复制，SG/PRP 组合独立头与原 KV 页

当前 `guest/io_transport.cpp` 的 `uring_submit_write()` 已分配 4096B 对齐
源缓冲并 memcpy 整包；同步 `CemuClient::write_range()` 也有自己的对齐复制。
拟调整这一次已有复制的目标布局，而不是在内核再复制一遍完整 KV：

```text
示例：控制器页 P=4096B，APPEND v1 头 H=512B（已定义，设备路径待接通）

应用侧 owned allocation：
[前 3584B 不传输][应用头 512B][页对齐 K][V……]
                    ↑ 数据视图起点
owned base 与提交地址分开保存，完成后释放 owned base。

内核为每个最终片段单独构造头部页：
[前 3584B 不传输][片段头 512B]
                    ↑ PRP1：头部页 DMA 地址 + 3584

后续 PRP → 原源缓冲中的 KV 页，不把 KV 复制到头部页后面。
```

PRP1 可有页内偏移，首段读到页末正好是片段头；后续数据 PRP 必须页对齐。
头之后的数据不超过一页时 PRP2 直接指向数据页，否则指向 PRP List，列表逐项
指向各数据页的 DMA 地址。SG 是内核组织内存段的结构，不是任意 SG 都能直接
转换为合法 PRP；实际还要检查控制器页大小、DMA 映射和最大传输/段数限制。

内核读取/复制小头、填片段头及 PRP 表仍然存在；目标是避免新增大块 KV memcpy，
不是声称整个链路无复制。源数据页必须保持有效且不可修改，直到 DMA 结束；
片段头和映射也不能提前释放。C++ 已在显式 fragment 模式启用这个布局；
legacy 基线继续使用原来的页首对齐源视图。

片段源起点应页对齐，非末尾片段尽量取整页 KV，尾片段按有效长度及传输对齐
要求处理。加入头后要重新核算命令大小。加头点必须与最终分片边界协调，保证
后续拆分/合并/重试不会使某条命令失去片段头；不能只在 Python 大包中插头。
Decode 若每次单序列 KV 为 20KiB，传 512B 头额外占 2.5%，传完整 4KiB 头则
占 20%；因此“分配一页放头”不等于“传输一页头”。

### 接收、增量聚合与就绪维护

```text
命令到达 → 设备领取任意空闲片段槽
         → DMA [片段头 + 有效数据 + 填充] 到该槽
         → 发布槽就绪
         → 常驻算子解析坐标及 payload_offset/payload_length
         → 按坐标预留/分配暂存页、填入本片段的目标区域
         → 更新 K/V 完成状态（后续支持部分向量时更新覆盖记录）
         → 本片段消费结束，满足引用条件后回收接收槽

独立的就绪判断：K/V 覆盖完整 → 三种布局完成 → 推进连续 accepted
不以整个 token 或原应用大包完成作为 input 槽释放的条件。
```

沿用按坐标提前分页/缺口资源预留原则，原补洞专用槽及按整包 ID 预留的实现
需要改造，不能作为新协议的必需机制保留。部分数据落入暂存区后在那里等待，
不留在 input 等其他片段。原 token 位图只能表示完整就绪；旧整包算子先等整包
收齐，再一起写三种布局，新的片段路径不能直接沿用这个前提。

原页下放后保留 token 就绪事实、accepted 连续前缀、KV 读取依赖等原则继续保留。
input 满时仍有正常容量背压，但不再有整包留槽等待其他包的依赖。仍须验证暂存
预留、乱序窗口和接收调度能推进缺失数据，尤其不能让大量 K 消耗全部资源后
阻止对应 V 到达。这个检查不意味着恢复补洞专用 input 槽。

**暂存页池（同步和异步共用）：** bind 时按 MR 分段一次清零实际页池，保留空闲链；
不为全部逻辑坐标固定分配页号。每条流维护独立的 `reserved_end`，只对新跨过的
页组从池中取页，为三种布局及前方缺口建立映射；之后按坐标查表写入。
`reserved_end` 不是就绪位，不能用于推进 `accepted`。

NAND 写回成功后，页仍在驻留哈希表中，加入干净页 FIFO。聚合先用空闲页，
不足才覆盖最早完成写回的页，并在元数据锁下摘掉旧映射、清零和绑定新坐标。
Attention 在同一把锁下查表并复制，不会持有已淘汰的物理页地址。
`staged_pages` 统计尚待完成写回的页，不包含干净副本；drain 不重复下刷它们。
测量时，页池首次清零算在初始化，不算作 Prefill 加速；比较端到端时应单列 bind。

### 第一版：完整向量分片与 K/V 完成位

“向量”指一个 `(batch, layer, KV head, token)` 的 K 或 V，不是该 token 的
全部 heads。当前 OPT 的向量为 `128 * 2 = 256B`，页为 4096B；KV 起点对齐、
片段有效偏移/长度按向量对齐时，不会切开向量。内核的 bio_vec 可以引用页内
部分范围，块层按逻辑块和队列限制拆分，不天然保证按整页或 KV 向量拆分。
最终传输必须校验实际边界，不可只根据使用 bio/PRP 就假定成立。

- K 片段聚合到 Token-K 和 Channel-K 后，为对应 token/head 设置 `K_done`。
- V 片段聚合到 Token-V 后设置 `V_done`。每种各为每条流每 token 一个 bit。
- 两位都完成才允许该 token 就绪；可直接检查二者推进 accepted，避免重复保存
  第三套总就绪位图。是否保留现有 token_bitmap 作为缓存由实现决定。
- 页完整计数可在完整向量且不重复累计的前提下复用；不能把 K 完成直接当作
  V 完成。页完整下放与整个 token 的三种布局就绪仍是不同条件。
- 不满足向量边界的布局/片段，第一版明确拒绝或重新规划分片，不静默处理。

本次 B8/L40/H40/max_tokens=1041：每流每种位图 `ceil(1041/8)=131B`，
K/V 两套共 3353600B，约 3.20MiB；若另保留总就绪位图，共约 4.80MiB。

### 后续：部分向量覆盖表（详细记录，暂不实现）

**2026-11-26 决定：P6 作为模型适配性工作暂缓，不阻塞当前多模型同步/异步 trace 采集。**
目标不是继续枚举 64、128 等头维度，而是让同一 Attention/KV 语义的模型在建会话时提供几何参数
（层数、Q/KV 头数、头维度、元素类型和上下文容量），设备按参数寻址和计算，不按模型名分支。
不同的 KV 表示或 Attention 语义不在这项尺寸适配的范围内。

恢复 P6 时，同时检查 FDMFS 的整向量注册条件、设备片段偏移校验，以及暂存页和 NAND 的读写布局；
仅放宽 vLLM 的维度检查不够。线上仍传紧密排列的有效 KV 字节，不为适配尺寸把 96 维填成 128 维，
不改 NVMe 命令格式。完整向量继续走原路径；只有跨片段的向量才需下面的细粒度覆盖记录。

验收用例：FP16 的 96 维向量占 192 B。页对齐的紧密数据中，第 22 个向量横跨第一个 4 KiB 边界
（64 B + 128 B）。刻意让前后两片反序到达，验证缺半时不发布就绪，补齐后 Token-K、Channel-K、
Token-V 坐标及 Attention 输出与参考一致；同步、异步均通过，并回归现有 64/128 维路径。

目标是让算子支持“一个向量分散在多个命令中”，而不是把所有模型硬编码成
当前 OPT 的形状。布局解析由坐标、head_dim、元素大小和明确的布局版本驱动。
同一布局下的尺寸变化可参数化；量化打包、K/V 交错等新布局需另加解析规则。
源片段能解析不代表当前目标页布局已支持任意维度，还需检查/扩展
`fdm_kv_layout.c` 中页大小与行大小的整除条件。

**当前片段能算出覆盖范围，但不能算出历史到达情况。** 向量大小 R 字节时，
按 K/V 区内 offset 除以 R 找到向量编号，余数给出向量内偏移。例如 R=256B，
片段覆盖 `[128,896)`，首向量只覆盖后半，两个中间向量完整，末向量只覆盖前半。
对于当前紧凑、定长的连续源布局，一片段至多首尾向量部分覆盖；若首尾是同一
向量只建一条记录。更复杂布局不能直接套用这一结论。

覆盖表建议按 `(session/generation, batch, layer, head, token, K或V)` 定位，
不以原始包 ID 为 key。首次部分到达建表，后续合并覆盖；完整向量正常快路径
不必分配记录，但仍需检查已有部分状态和粗粒度完成位，避免重复/冲突更新。
K 元素只有在 Token-K 和 Channel-K 两处均写好后才发布相应覆盖位；V 元素在
Token-V 写好后发布。目标位置按坐标计算，不能按到达顺序累加地址。

覆盖粒度按协议的最小合法边界选取：

| 粒度 | 前提与用途 |
|---|---|
| 固定子块一位 | 所有合法片段都按子块对齐，开销最小；不能表达子块内部缺口 |
| 元素一位 | 允许半向量，但不拆单个元素；FP16 128维每种覆盖表为16B |
| 字节位图/区间 | 若连单元素也可能拆开，需先收齐元素才能安全写两种 K 布局；还需小型边界暂存，不能把半个元素当完整元素 |

不建议为所有向量永久分配细位图。全量“每元素一位”的 K/V 覆盖会占
`8*40*40*1041*(128/8)*2 = 426393600B ≈ 406.6MiB`，不含索引。
拟只为尚未补齐的部分向量保留有界记录；完整后先发布持久粗粒度 K/V 完成事实，
再归还覆盖记录。存储量取决于同时未补齐向量数和表管理开销，而非必然406.6MiB。
不能把“每条片段至多两个边界”误当成全会话至多两条未完成记录。

```text
片段头/范围校验
    → 解出 K/V 区、向量和向量内覆盖范围
    → 完整向量：写目标布局，检查重复后发布对应 K/V 完成
    → 部分向量：查询/建立覆盖记录，写对应目标范围，合并新覆盖
                  → 覆盖完整：发布 K_done 或 V_done，回收细记录
    → K_done && V_done：推进 accepted
    → 本片段不再被访问：释放 input；不等未到的其他片段
```

覆盖和页面状态更新必须满足：

- 先写数据，后以锁/适当内存顺序发布完成；部分失败不能发布虚假覆盖位。
- 只对首次完成的范围累计页面有效量；重复/重叠片段明确拒绝或幂等处理，不能
  仅用累计接收字节数判断完整。旧会话/复用槽的迟到请求也不能重新置位。
- 页面全部所需位置完整才允许写回，不能直接对半向量执行旧的
  `valid_tokens += take`；可维护独立页面完整计数，但需有不重复累计的依据。
- 页面写回/回收不清除已发布的向量完成事实。覆盖记录销毁、页映射变更、writer
  和 Attention 并发读取之间要有一致的锁和生命周期规则。
- 覆盖表有上限；优先允许已经登记的部分向量继续补齐，避免新建记录耗尽额度
  后把能够释放记录的片段也挡住。容量背压和失败路径不能依赖恢复整包占槽。

### 路线图与实施顺序（最新进度见第七批）

| 模块/位置 | 要改什么 | 保留什么 |
|---|---|---|
| Python `cemu_flexgen/fdm_kvbuffer_store.py`、框架适配层 | 协商片段协议/布局版本；明确应用头与纯 KV payload 的边界，按需要调整接口 | 模型生成、原 K/V 顺序、原上层整层/序列提交粒度 |
| `guest/cemu_client.cpp`、`guest/io_transport.cpp` | 调整已有复制的目标对齐，分开 owned base、数据视图和 KV 起点；源内存池/完成回收适配 | uring 调用线程直接提交、完成线程回收；同步模式仍可选择 |
| `linux-cemu/fs/fdmfs/file.c`、`drivers/nvme/host/cemu-kv.c` | 应用头校验、片段头模板、逻辑范围/传输长度分离、协议绑定、原写与子请求的完成汇总；新路径去掉准入 descriptor DMA 生命周期 | 文件/MRS 资源管理、页引用安全、错误和最终 drain |
| `linux-cemu/block/blk-merge.c`、`drivers/nvme/host/pci.c` 等最终 request 路径 | 协调加头与最终分片，保持边界；合法 SG/PRP 映射独立头及原 KV 页，替换新路径原标签填充 | 既有命令格式、opcode、CID、PRP、长度编码和 SQ/CQ 机制，不新增 KV 字段 |
| 设备 `fdm_kv_request.c`、`fdm_kv_ingress.c`、`fdm_kv_admission.c`、`fdm_kv_receive.c` | 新路径去除整包 ID 查槽/同包链/整包收齐依赖，接入片段接收入口和统一空闲槽 | 有界资源、校验、DMA 安全、正常完成及错误完成 |
| `fdm_kv_binding.c/.h`、`fdm_kv_consume.c` | 配置片段槽，常驻轮询消费一个已接收片段；收到/消费/可复用状态分离 | 常驻聚合服务，不改回逐请求唤醒方式 |
| `tests/cemu/kernel/fdm_kv_aggregate.c`、`fdm_kv_buffer*`、`fdm_kv_reorder.h` | 按片段范围恢复坐标，复用提前分页；先接 K/V 完成位，后续接有界部分覆盖表 | 暂存地址按逻辑坐标确定、连续 accepted 的语义 |
| `fdm_kv_writer.c`、`fdm_kv_attention.c` | 核对部分聚合后的页完整、committed 重检、依赖等待/失败传播；只改必要的就绪衔接 | NAND 放置策略、Attention 算法、Q/mean generation 机制 |
| 测试/trace/分析脚本 | 从包级 input 生命周期改为命令片段生命周期，保留原写关联；分别统计头/填充/KV 字节数、槽/覆盖表峰值 | 同步/异步 A/B、现有模型入口和明确的时钟口径 |

顺序建议：先冻结接收入口/完成语义和片段 ABI；再做源对齐与单命令 SG/PRP
闭环；随后做多片段/乱序、K/V 完成及原写汇总；接回同步和异步完整测试。
半向量覆盖作为后续独立阶段，不在第一版暗中以“完整 token”假设处理非法片段。
当前记录不删除旧路径代码；后续通过版本/模式选择迁移，不能破坏已通过的基线。

### 实施前必须确定的接口边界

1. **接收入口与内部槽。** 已选择由设备分配任意空闲片段槽，Host 不必先取得
   内部槽号，设备不再按包 ID 查找槽。需明确配置的接收窗口/队列与普通 FDM
   地址空间的边界，定义 `sb` 对该入口的有效地址规则；逻辑 KV 偏移仅在 payload
   头内，禁止再次借用命令保留字段。此入口允许内部选槽，但不能宣称它与普通
   精确地址内存写语义完全相同；这一接口尚待实现前冻结。
2. **完成语义。** 接收完成、聚合完成、源缓冲可释放、input 可复用是不同事件。
   同步接收后返回、异步完成及最终 drain 的具体对应关系要重新定义，不自动复用
   旧整包最后一条命令的完成机制。整个文件写只能在其全部子请求满足约定后完成。
3. **长度与完成计数。** 原始应用字节数、KV 有效字节数和实际传输字节数要分别
   维护；正常 write 返回值仍须对应调用者提交的字节数，不能返回增加片段头后的
   线缆长度。部分提交失败、取消、超时及重试不能重复聚合或提前释放仍在用的页。
4. **兼容与验证。** 保留现有同步/异步基线；新协议须有显式版本/能力协商。
   覆盖 K/V 分界、部分 token、乱序/重复片段、缺口补齐、资源耗尽、槽复用、失败
   清理与完整 vLLM/FlexGen 测试。对比头部传输量、额外分配/映射开销及 KV 复制量。

拟涉及位置：`guest/io_transport.cpp`、`guest/cemu_client.cpp` 的源缓冲所有权；
`linux-cemu/fs/fdmfs/file.c` 及 `drivers/nvme/host/pci.c` 的分片、头部/SG/DMA
组织和完成汇总；设备接收/槽管理文件及 `tests/cemu/kernel/fdm_kv_aggregate.c`
的片段定位、增量写入和就绪发布。具体在哪一层加头须先审查最终 request 拆分边界，
不预先认定只改某一个函数就能完成。
