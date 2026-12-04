# LLM Serving Performance Lab（中文入口）

本仓库包含三组相互独立的推理性能研究：

1. **vLLM Scheduler / Prefix Cache 实验**：研究 `max_num_batched_tokens` 与并发、前缀复用之间的交互。
2. **INT8 LM Head CUDA 优化**：权重 INT8 + 手写 CUDA GEMV，并分别测算子级与服务级。
3. **多卡推理与通信（MG04 R7）**：双 RTX 3090 的 TP/PP/DP、通信与 W8 分片；见 [`multi_gpu/README.zh-CN.md`](multi_gpu/README.zh-CN.md)。

完整英文说明见 [`README.md`](README.md)。

<!-- LATENCY_BENCHMARK_BEGIN -->

## 延迟与吞吐对照

| Comparison | Concurrency | Avg Input Tokens | Output Tokens | Output tok/s | TTFT P95 (ms) | TPOT P95 (ms/tok) | E2E P95 (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Single GPU B1→B2 TEXT C1 | 1 | 34.00 | 48 | 37.07 → 58.68 (+58.3%) | 73.10 → 60.87 (-16.7%) | 27.37 → 16.25 (-40.6%) | 1356.92 → 824.21 (-39.3%) |
| Single GPU B1→B2 TEXT C8 | 8 | 33.50 | 48 | 273.53 → 411.07 (+50.3%) | 163.71 → 100.64 (-38.5%) | 27.54 → 17.85 (-35.2%) | 1411.00 → 938.68 (-33.5%) |
| TP2 BF16→W8 G16 TEXT C8 | 8 | 190.03 | 32 | 230.20 → 302.62 (+31.5%) | 507.28 → 422.83 (-16.6%) | 31.63 → 23.41 (-26.0%) | 1147.88 → 877.11 (-23.6%) |
| TP2 BF16→W8 long C8 | 8 | 1221.81 | 32 | 77.34 → 99.11 (+28.1%) | 2479.66 → 2005.74 (-19.1%) | 99.55 → 78.35 (-21.3%) | 3944.89 → 3099.85 (-21.4%) |
| TP2 BF16→W8 image C8 | 8 | 474.53 | 32 | 107.41 → 122.49 (+14.0%) | 2052.39 → 1743.47 (-15.1%) | 61.50 → 58.96 (-4.1%) | 2738.08 → 2293.85 (-16.2%) |
| DP2 RR→COST G32 mixed C32 | 32 | 590.93 | 32 | 239.45 → 266.25 (+11.2%) | 2989.82 → 2439.89 (-18.4%) | 199.42 → 112.48 (-43.6%) | 7820.36 → 4823.99 (-38.3%) |

历史聚合指标：P95 为描述性结果。不同协议不可直接计算加速比；DP 混合负载 C32 的中位延迟有所上升。

规模：452 行聚合性能记录、28,304 条请求执行记录、18.69M 累计输入输出 Token；范围仅 09C2、09C3、R6、R7 公开聚合矩阵（执行工作量，非跨池 Sample-ID 去重口径）。

### 实验工作负载

| Protocol | Workload | Avg input tokens | Fixed output tokens | Formal requests (executed) |
| --- | --- | --- | --- | --- |
| 09C2 / 09C3 | TEXT | 33.62 | 48 | 624 |
| 09C2 / 09C3 | IMAGE | 95.00 | 32 | 160 |
| R6 | text | 190.03 | 32 | 1,760 |
| R6 | long | 1221.81 | 32 | 1,760 |
| R6 | image | 474.53 | 32 | 1,760 |
| R6 | mixed | 598.66 | 32 | 1,760 |
| R7 saturation | sat_text | 328.98 | 32 | 4,096 |
| R7 saturation | sat_long | 1249.73 | 32 | 4,096 |
| R7 saturation | sat_image | 485.96 | 32 | 4,096 |
| R7 saturation | sat_mixed | 590.93 | 32 | 4,096 |

R7 饱和的筛选区间（[mg04_supervisor.py.txt](multi_gpu/benchmarks/reference/mg04_supervisor.py.txt)）：`SAT_BINS={'sat_text':(16,512),'sat_long':(768,3500)}`；`CTX_BINS={'ctx4k':(3072,4000),'ctx8k':(6144,8100),'ctx16k':(12288,16200),'ctx32k':(24576,32600)}`（context 家族）。这些是筛选（准入）区间，不是实测样本最小/最大长度；上表平均长度由 CSV prompt 总量计算。未做跨池 Sample-ID 去重。

### 服务质量目标与性能门禁

**Final Auto 绝对 SLO**（20 秒窗口；`scripts/kernel01_final_auto.py`；四项全部满足才算达标）：

| Final Auto SLO | Threshold | Window |
| --- | --- | --- |
| TTFT | ≤500 ms | 20 s |
| TPOT | ≤40 ms/token | 20 s |
| E2E | ≤3000 ms | 20 s |
| Max SSE content gap | ≤250 ms | 20 s |

**JOINT-02 分类 SLO**（40 秒窗口，2 req/s，80 请求/窗口）：

| Class | Traffic share | Requests / 40 s window | TTFT SLO (ms) | E2E SLO (ms) |
| --- | --- | --- | --- | --- |
| image | 40% | 32 | ≤1000 | ≤2500 |
| short_text | 30% | 24 | ≤1000 | ≤3000 |
| long_text | 15% | 12 | ≤4000 | ≤6500 |
| long_output | 15% | 12 | ≤1500 | ≤10000 |

**R6/R7 相对回归门禁**：

| R6/R7 gate | Threshold | Scope |
| --- | --- | --- |
| Throughput speedup | ≥1.05× | both waves |
| TTFT P95 ratio | ≤1.10 | both waves |
| TPOT P95 ratio | ≤1.10 | both waves |
| Observed pass | R6 18/20; R7 DP2 RR→COST 5/16 | paired runs |

**指标区分**：

| Concept | Definition |
| --- | --- |
| SLI | measured latency/throughput quantity (TTFT, TPOT, E2E, content gap) |
| Per-request SLO decision | threshold check on one request |
| Offered SLO Attainment | SLO-good / all offered requests, including rejections and timeouts |
| Window Goodput | in-window SLO-good requests / window seconds |
| Cohort Goodput | SLO-good requests / (window + drain) |
| Relative performance gate | paired ratio test across matched runs (R6/R7), not an absolute SLO |

J7 对 J0：8.06× Window Goodput、27/160 主动拒绝、83.125% Offered SLO；J4：0 拒绝、85.00% Offered SLO、8.00× Window Goodput。仅 20 秒 / 40 秒测试窗口，未验证生产级 99%/99.9% 长期承诺；JOINT-02 阈值制定依据未恢复，详见[开环报告](qwen3vl-single-gpu-inference/docs/latency_open_loop.md)。

[完整延迟矩阵、图表、实验口径](docs/latency_benchmark/README.md)

![09C2 latency](docs/latency_benchmark/single_gpu.svg)

![R6 TP2 latency](docs/latency_benchmark/tp2.svg)

![Average input length](docs/latency_benchmark/workload_lengths.svg)

<!-- LATENCY_BENCHMARK_END -->

## 多卡推理与通信（MG04 R7）

另一条双 RTX 3090、WSL2、无可用 GPU P2P 的研究线，覆盖 Host staging、TP2 rank-local W8、
PP2 层划分和 DP2 路由。完整模块见 [`multi_gpu/README.zh-CN.md`](multi_gpu/README.zh-CN.md)，
原有单卡成果保持不变。

| 观察 | 范围 |
|---|---|
| TP2 W8 每 Rank 加载 8.49 → 5.96 GiB；逻辑 KV 142,384 → 179,232 | R6 日志（A） |
| TP2 同 G16 纯 W8 文本 C=8 230.1965 → 302.6170 tok/s；C=16 322.9091 → 393.5454 | R6 原始归档；18/20 门禁 |
| R7 DP2 W8 RR G32 文本 C=64 509.06 tok/s；TP1 W8 G32 347.05 | 同一 R7 协议、不同拓扑 |
| R7 mixed C=32 RR → COST 239.45 → 266.25 tok/s | 1.112×，依赖负载 |
| R6 归档 236/236 artifact 哈希通过；11 PASS / 1 SKIPPED | R6 原始归档已验证 |
| R7 15 项任务 11 PASS / 4 SKIPPED；20,480 formal requests | R7 聚合证据 |

旧口径 `104.89 → 302.62` / `181.28 → 393.55` 把 R5 BF16 基线与 R6 W8+G16 混在一起，不再
作为主结果；R6 同 G16 两臂才是纯 W8 消融。自研通信 V3 相对自身 V1 的微基准降低
38.35%–46.42%，但同程序 NCCL 在八个配置中都更快；MG02/MG03 源码已恢复，但运行身份
未验证。R7 NCCL 消融未通过模型级门禁。40K 是合成分层**推理容量**，不是训练 Context
Parallel。引用任何数字前先读 [`multi_gpu/docs/limitations.md`](multi_gpu/docs/limitations.md)。



---

## 最新：INT8 LM Head vec4

在 `Qwen3-VL-8B-Instruct` 的单 token decode 路径上，对 LM Head `[151936, 4096]` 做
**weight-only INT8** 与 **char4+float4 vectorized GEMV**：

| 层级 | 结果 | 口径 |
|---|---|---|
| 算子 | BF16 **2.245 ms** → V2 **1.459 ms** → vec4 **1.040 ms**；BF16→vec4 **2.159×** | 单算子，RTX 3090 GPU0 |
| NCU | global-load 指令 **−74.7%**；LSU **94.9%→27.2%**；naïve char4 sectors **3.39× ideal**；final 恢复 ideal；DRAM **≈882 GB/s**（**96.8%** sustained peak） | 单 kernel probe |
| 服务 | BF16 **25.5922 ms** → vec4 **24.7129 ms**；客户端近似 TPOT **−3.44%** | 32-request ABBA，描述性 |

**边界：**

- `2.159×` 是 LM Head operator 级，不是整模型或 serving 加速。
- `−3.44%` 是 32-request ABBA 的客户端近似 TPOT；这是描述性观测，未做显著性检验，
  不宣称显著收益。
- BF16 A1→A2 漂移约 3.61%；CUDA Graph + `torch.compile` 是测量路径的一部分。
- BF16 LM Head 权重仍驻留；INT8 是额外副本，不宣称显存节省。
- 不是 W8A8 / Tensor-Core INT8；不宣称量化无损；不是 vLLM upstream。

详见：

- [`int8-lm-head/vec4/README.md`](int8-lm-head/vec4/README.md)
- [`operator/final_bench_results.json`](int8-lm-head/vec4/operator/final_bench_results.json)
- [`ncu/ncu_key_metrics.json`](int8-lm-head/vec4/ncu/ncu_key_metrics.json)
- [`serving/results.csv`](int8-lm-head/vec4/serving/results.csv)

---

## 历史 V2

`int8-lm-head/` 中的 V2 是较早的实验，保留为历史基线：

- 算子级四次运行：**1.229×–1.978×**，三次复测中位 **≈1.303×**；
- 96-request ABBA/BAAB 客户端近似 TPOT：**≈−4.14%**。

V2 与 vec4 是不同实验，不能直接比较、相加，也不能把 V2 的数字替换成 vec4 的数字。

---

## Scheduler 实验

顶层 `experiments/`、`results/`、`figures/` 与 `docs/` 保留 Exp08 / Exp12 / Exp11 的
Scheduler 与 Prefix Cache 实验；这些数据与 INT8 LM Head 的结论相互独立。

---

## 许可

本仓库未添加统一的 `LICENSE` 文件。没有 `LICENSE` **不构成 GitHub 公开仓库的技术阻塞**；
默认版权仍然适用，此时不授予复用许可。作者如未来希望授予复用权，可另行选择
MIT、Apache-2.0 或其它许可证。当前状态与第三方组件说明见 [`LICENSE_NOTE.md`](LICENSE_NOTE.md)。
