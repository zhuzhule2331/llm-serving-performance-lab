# 七阶段技术演进

## 01 模型与 Workload，EXP-002/003/005

EXP-002 的图像缩至 85% 后，prompt token 3833→2765，输出维持 15，TTFT 中位 2205.95→1478.81 ms。EXP-005 对应 Vision FA2 仍启动 27 次，Grid X 119→86，累计 595.719→300.863 ms。这是处理的视觉工作量减少。吞吐、拥塞和 kernel 自身效率要用等 shape 实验校准。EXP-003 高分辨率表格中 TTFT 下降而长输出 E2E 上升，检查行列和细字准确性，再决定缩放策略。[图像实验](../results/workload/image_resize.csv)

## 02 GPU 分析与 LM Head，EXP-006/007/012/013

EXP-006 使用无 profiler latency 对照，EXP-007 对相同 K=4096、N=12288 的 BF16 M=1/128/1024 用 NCU 报告。L2 hit 约 2.20%/67.57%/91.53%，实测占用率 8.28%/16.63%/16.67%，DRAM throughput 84.70%/50.53%/15.98%。结合 tensor 利用和 stall 判断 memory→compute 转移。EXP-012 Nsight Systems 用时间轴定位 decode hotspots，EXP-013 从 logits processor 追到 tied LM Head GEMM。其 873.22 GB/s 来自权重字节除以 kernel 时长，属于逻辑有效带宽。早期 int8 vec4 ABBA 和 native BF16 probe 提供 LM Head 对照，未被用于 09C2 的 MLP 性能收益。[NCU 原字段](../results/kernel/exp007_ncu.csv)

### LM Head 追溯（独立）

完整归档补回了 LM Head 的 V2/char4/vec4 源码与 12 轮同进程结果。BF16 2.244608 ms、V2 1.459128 ms、vec4 1.039640 ms，BF16/vec4 = 2.159×；8 个激活向量 `top1_all=true`。NCU global-load 指令数 V2 39,047,552 → vec4 9,875,840（−74.7%），但三者 DRAM 读取都约 623 MB，且 char4-only 的 L1/L2 sectors 膨胀。该结果只作为单算子证据，不进入 MLP Serving 表，也不写成全模型加速。详见 [LM Head Kernel](lm_head_kernel.md)。

## 03 INT8 MLP 与 Runtime，EXP-015–087

| 证据段 | 技术决策 |
|---|---|
| 015–019 | 合成和实 MLP 权重，W8A16 解码、W8A8 prefill、INT8 dot 与 per-token scale。检查 K/N layout 与整数参考。 |
| 021–028 | 层数、空壳 hook、decode/prefill 路径隔离、Single Resident 与 36 层 ABBA。EXP-026 的 eager 试验已见 16.65→11.59 GiB，与后续 graph 证据独立。 |
| 030–046 | GPU/进程归属，worker trace 修复，CUDA API、decode step 与 gap 对齐。日志缺失或无法证明归属时收窄解释。 |
| 047–055 | V2 decode 归约未达到双 shape gate，改查小批量、Triton tile、图路径命中和 KV 容量。 |
| 056–064 | Native config 失败后审查 schema；长上下文和 KV 受限干预区分 memory capacity、调度等待与 kernel 效率。 |
| 075–085 | 无 profiler ABBA、驻留覆盖剂量、层位置、功率与时钟、graph feasibility 与 full shape 对照。 |
| 086–087 | Native W8/runtime 插件、舍入与精度排查、固定 ChartQA、层回退/配对、dynamic-M kernel、ABBA、复测与 holdout。B2 最终使用经过验证的 quiet 快照，少量日志清理用 AST 等价审计。 |

## 04 Scheduler 与联合优化，SCHED/JOINT

Continuous batching 在每步更新活跃请求，prefill 与 decode 竞争 token budget。Chunked prefill 把长 prompt 切分，通常降低长 prefill 阻塞 decode 的风险，也会改变 TTFT 与 kernel shape。KV block 容量控制并发上限。SCHED01/02 做预算、基线与 admission 对照，SCHED03 用 renderer、worker/engine trace 和 NVTX 定位边界，SCHED04/05 对预算矩阵、数据交叉检查和 CPU audit，SCHED06 核查 renderer，SCHED07 从闭环转向开环容量、拒绝、固定与自适应 cap、基于类别的加权 admission。记录 raw offered、rejected 与 completed，避免仅报告 admitted SLO 造成选择偏差。

JOINT01 固定 ChartQA 队列并比较 BF16/W8/并发；JOINT02 组合 Runtime、8192/2048 token budget、native/cap4；JOINT03 核对 factorial 证据。J0 与 J1 同样为 8192+native，窗口 goodput 平均 0.2000→1.5875 req/s。固定 40 秒、2 req/s、80 请求含 32 image/24 short text/12 long text/12 long output。四类 TTFT/E2E 阈值分别为 1000/2500、1000/3000、4000/6500、1500/10000 ms。1,280 offered 历史请求属于该 factorial。[JOINT-02 分窗口数据](../results/serving/joint02.csv)

## 05 Kernel01 工程化，01–07

从访问合并、warp reduction、INT8/scale 到 V6 多 warp、Gluon、CUTLASS int8 Tensor Core 和 V7 SwiGLU 融合。04 的 Gluon 对照、05 的 copy/mma 小实验、06B NCU 实测、07 图时间和融合候选一起建立 evidence。M=192 的 3.51 倍来自 PACED 单 MLP，对应 A8_SL。B4/B5 的 runtime 各自使用实采 policy，并需独立审核。[Kernel 证据](kernel_design.md)

## 06 编译与集成，08–09B

08A runtime/buffer 框架，08B 明确 mutating out schema、fake 和地址 guard，08C 检查 AOT/Dynamo/Inductor 以及 Strict SwiGLU。09A 注入 vLLM MLP，09B 验证 36 层、72 投影驻留替换及 runtime 身份。WSL2 的 V2/UVA 失败和 B6 capture 分派门禁保留为反例。[编译集成](runtime_integration.md)

## 07 服务与硬件复核，09C–Final Auto

09C1 质量、09C2 五组性能、09C3 policy 消融、09H 时钟和遥测恢复、09Q 冻结质量复核、09D 开环压力进入最终流程。B4 适合讨论 C1 TPOT，B2 展示这一高负载下的 SLO goodput，B5 检查 M≥2 分派对比。Final Auto v1 的 24/24 ledger 与 unlocked 的 11 个完整硬件/CPU job 快照各自保留；unlocked 仍有 1 个 RUNNING、12 个 NOT_RUN，质量/压力 job 未运行，不能写成两批 48 项全部通过。[完整性能报告](performance_report.md)
