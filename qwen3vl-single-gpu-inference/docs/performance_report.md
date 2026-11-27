# 性能与质量报告

历史设备为 RTX 3090，服务运行于 WSL2/vLLM V1。每项核心主张的实验号、原始路径、SHA256、工作负载和限制见 [证据表](../results/claims_evidence.csv)。[归档证据清单](../results/evidence_manifest.json) 可用于向持有原始归档的读者验证来源。

## 09C2 五组服务对照

| Arm | 模式 | TEXT C1 tok/s | TEXT C8 tok/s | TEXT C1 TPOT p50 ms |
|---|---|---:|---:|---:|
| B0 | BF16 Eager | 22.681 | 158.577 | 42.127 |
| B1 | BF16 Graph | 37.074 | 273.533 | 26.056 |
| B2 | Dynamic Graph | 58.682 | 411.075 | 16.132 |
| B3 | Hybrid Eager | 18.785 | 107.036 | 51.723 |
| B4 | Hybrid Graph | 60.691 | 386.829 | 15.257 |

B1→B2 C1 与 C8 分别增加约 58.3% 和 50.3%。模型加载显存 16.65→11.59 GiB，降幅约 30.4%；B1 两轮均 9,600 KV token，B2 两轮为 46,400 和 46,384，约 4.83 倍。冷启动编译与 cache 复用影响 startup time。原始请求重算覆盖 490 条，图片与逐轮指标见 [合并结果](../results/serving/closed_loop.csv)、[分轮结果](../results/serving/closed_loop_phases.csv) 和 [引擎加载记录](../results/serving/runtime_memory.csv)。

## 09C3 及 Final Auto 的 B2/B4/B5

09C3 正式样本 294 条。B4 相对 B2 的 TEXT C1 p50 TPOT 为 16.167→15.146 ms，降低约 6.31%，TTFT 从 57.348 增到 70.109 ms。C8 吞吐 B2/B4/B5 为 409.798/386.044/400.533 tok/s。B5 的低并发收益在 Final Auto v1 第二轮未复现，固定并发逐 job 结果见 [请求复算](../results/serving/final_fixed_concurrency.csv)。

Final Auto v1 的 9 offered req/s 下，B2 两轮 window goodput 为 4.50/4.20 req/s，B4 为 2.45/2.60，B5 为 2.75/2.45。SLO 达标率分别为 50.0%/46.7%、27.2%/28.9%、30.6%/27.2%。2 和 5 req/s 下三组本批达标率均为 100%。[开环表](../results/serving/open_loop.csv)

09H 用 mtime 近似恢复时钟，16 个 phase 的时间锚均被接受，208 波里 201 波有遥测采样。Final Auto 直接保存 wall/monotonic 对，固定并发波比值接近 1。B4 两轮在测量子集的 SM 中位数约 1080 MHz，软件功率限制标志约 91.7%；B2 为 1200 MHz，标志约 13.3%/21.4%；B5 为 1200 MHz、约 30.8%/30.8%。传感器采样、窗口覆盖与 clock mode 需随结果保留。OMP=1/2/8 相对上一硬件块的 OMP=4 未表现出稳定优势，控制与 CPU 扫描有时间差。[09H 对齐](../results/hardware/09h_coverage.json) · [硬件采样](../results/hardware/final_auto.csv)

## 质量与完成状态

| 批次 | Exact（每臂 64 题） | Relaxed（每臂 64 题） |
|---|---:|---:|
| 09C1 Q0 / Q1 / Q2 / Q3 | 42 / 43 / 41 / 41 | 46 / 48 / 46 / 47 |
| Final Auto B2 C1 / C4 | 41 / 41 | 45 / 45 |
| Final Auto B4 C1 / C4 | 42 / 42 | 47 / 47 |
| Final Auto B5 C1 / C4 | 42 / 40 | 47 / 46 |

[分臂统计](../results/quality/arm_scores.csv) 与 [配对表](../results/quality/paired.csv) 保存分母、翻转数和精确检验。结果适用于固定 64 题筛查。Final Auto v1 历史 24/24 PASS，复算 588 条固定并发、384 条质量预测与 1,920 条 offered。unlocked 在导出时仅有 11 条已记录的 PASS 状态，未进入正式性能汇总。[运行账本](../results/serving/run_ledgers.json)

JOINT-02 的 J0→J1 是两个 40 s 窗口平均 window goodput 0.2000→1.5875 req/s。配置均使用 8192 budget/native，运行时 BF16→Dynamic，适用独立 trace/SLO。[2×2×2 表](../results/serving/joint02.csv)

同一析因中另外两档（均 2 req/s × 40 s × 2 窗口）：

| 档位 | Window goodput | Offered SLO | 拒绝 | 超时 |
|---|---:|---:|---:|---:|
| J0 BF16 / 8192 / native | 0.20 req/s | 10%（16/160） | 0 | 20 |
| J4 W8 / 2048 / native | 1.60 req/s | 85%（136/160） | 0 | 0 |
| J7 W8 / 2048 / cap4 | 1.6125 req/s | 83.125%（133/160） | 27/160 | 0 |

J7 的 8.06× 对 J0 是 Window Goodput，不是无代价吞吐；J4 是高接纳零拒绝档。W8 与 Admission 的交互项为 −0.9125，说明两个优化不能直接相加。

## LM Head 独立实验

完整私有归档恢复了 INT8 LM Head 的 V2/char4/vec4 源码与结果。**该实验不属于 09C2 MLP 服务结果**：

| 同进程单 Kernel | 中位数 | 比值 |
|---|---:|---:|
| BF16 `torch.mm` | 2.244608 ms | — |
| INT8 V2 GEMV | 1.459128 ms | BF16/V2 = 1.538× |
| INT8 vec4 GEMV | 1.039640 ms | BF16/vec4 = 2.159× |

NCU 的 global-load 指令数为 V2 39,047,552 → vec4 9,875,840（−74.7%），是**指令计数**而非 DRAM 字节减少；三者 DRAM 读取都在约 623 MB。实验使用合成 BF16 舍入激活、12 轮 × 64 次，未做全模型或 Serving 测试。详见 [LM Head 说明](lm_head_kernel.md) 与 [脱敏结果](../results/lm_head/)。

## 封版证据补充

[Final Auto 封版审阅](final_auto_review.md) 记录 current 的 9 req/s 两轮窗口均值、旧 unlocked 的硬件观测及双时钟告警。完整归档新增核验了 unlocked 的 11 个硬件/CPU job 原始目录：报告级为 11 PASS + 1 RUNNING + 12 NOT_RUN，质量与压力 job 未运行；因此仍不能写 24/24 的第二轮或 48 项全面验收。正式用作履历的 B2 服务与 A8_SL 单 MLP 指标保持原协议；LM Head 2.159× 只作为独立单算子证据。
