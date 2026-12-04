# Qwen3-VL 单卡推理优化

**选择性 INT8 MLP 常驻、按 shape 分派的 CUDA/Triton/CUTLASS Kernel、vLLM Runtime 集成，以及 RTX 3090 上的 SLO-aware Serving。**

这是一个个人 AI Infra 工程研究项目，不是生产集群部署。项目关注四个问题：

- 在 24 GB 显卡上，如何减少 MLP 权重驻留，同时保持 Attention 与 LM Head 原路径；
- 小 M Decode 何时应使用专用 GEMV，而不是 Tensor-Core GEMM；
- 如何证明量化 Runtime 真正进入了 CUDA Graph 执行路径；
- 当主动拒绝被计入 offered 分母后，Scheduling 对 SLO Goodput 的影响是什么。

历史 GPU 结果与本地验证状态严格分开。仓库包含可恢复源码、聚合证据、CPU 审计与 model-free 复现工具；许可和第三方边界见 [LICENSE](LICENSE)、[NOTICE](NOTICE) 和 [许可审查](docs/license_review.md)。

<!-- LATENCY_BENCHMARK_BEGIN -->

## 延迟与吞吐对照

| Workload / concurrency | TTFT P50 (ms) | TTFT P95 (ms) | TPOT P50 (ms/tok) | TPOT P95 (ms/tok) | E2E P50 (ms) | E2E P95 (ms) | Output tok/s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| TEXT C1 | 68.51 → 60.00 | 73.10 → 60.87 | 26.06 → 16.13 | 27.37 → 16.25 | 1293.94 → 815.77 | 1356.92 → 824.21 | 37.074 → 58.682 |
| TEXT C4 | 95.39 → 75.94 | 106.78 → 84.24 | 25.77 → 16.92 | 27.91 → 17.15 | 1304.71 → 871.18 | 1418.35 → 883.16 | 144.832 → 218.998 |
| TEXT C8 | 145.87 → 98.22 | 163.71 → 100.64 | 26.69 → 17.75 | 27.54 → 17.85 | 1401.86 → 932.71 | 1411.00 → 938.68 | 273.533 → 411.075 |
| IMAGE C1 | 88.13 → 61.48 | 88.36 → 62.20 | 24.88 → 15.97 | 24.93 → 16.01 | 859.12 → 556.79 | 861.18 → 558.37 | 37.273 → 57.469 |
| IMAGE C4 | 215.21 → 119.44 | 225.03 → 128.65 | 25.81 → 16.73 | 29.40 → 17.28 | 1012.22 → 636.68 | 1079.89 → 647.85 | 124.396 → 199.622 |

同 Compile + CUDA Graph，B1 → B2；短文本固定48输出 token、图文32。P95 为小样本描述性结果。 工作负载长度（closed_loop.csv）：TEXT 每请求输入 33.62、输出 48 token；IMAGE 95.00 / 32。09C2 共 490 条正式请求（5 个 arm），09C3 294 条（3 个 arm）；每个 arm-block 49 条。

[全部延迟结果](docs/latency_benchmark.md) · [逐轮与复测](docs/latency_rounds.md) · [开环与 SLO](docs/latency_open_loop.md)

<!-- LATENCY_BENCHMARK_END -->

## 结果一览

### 1. 09C2 端到端服务对照

| 指标 | B1 BF16 Graph | B2 Dynamic W8 Graph | 变化 |
|---|---:|---:|---:|
| TEXT 吞吐 C=1 | 37.074 tok/s | 58.682 tok/s | **+58.3%** |
| TEXT 吞吐 C=8 | 273.533 tok/s | 411.075 tok/s | **+50.3%** |
| 模型加载显存 | 16.65 GiB | 11.59 GiB | **−30.4%** |
| 启动 KV token 容量 | 9,600 | 46,400 / 46,384 | **约 4.83×** |

口径：单卡 RTX 3090、WSL2、vLLM V1、TEXT、34 输入 / 48 输出 token、两个反序轮次。KV 是 token 容量，不是并发。**+58.3%/+50.3% 归因于 B2 Triton W8A16/W8A8，而不是 CUDA V7/CUTLASS。** 原始表：[`closed_loop.csv`](results/serving/closed_loop.csv)、[`runtime_memory.csv`](results/serving/runtime_memory.csv)。

### 2. 单 MLP Kernel 微基准

| Shape | BF16 | 观测最快候选 | 加速 | 解释 |
|---|---:|---:|---:|---|
| M=1, K=4096 | 494.589 µs | 180.582 µs, A16_V7 | **2.74×** | shape 特定候选 |
| M=192 | 1,870.643 µs | 532.838 µs, A8_SL | **3.51×** | 候选峰值，不是最终策略 |

这是单 MLP PACED 微基准，不是端到端推理。最终 runtime 使用更保守分派。见 [`shape_dispatch.csv`](results/kernel/shape_dispatch.csv) 与 [`docs/kernel_design.md`](docs/kernel_design.md)。

### 3. JOINT-02 Serving 结果

| 配置点 | Window Goodput | Offered SLO | 主动拒绝 | 超时 |
|---|---:|---:|---:|---:|
| J0：BF16 / 8192 / native | 0.20 req/s | 10%（16/160） | 0 | 20 |
| J4：W8 / 2048 / native | 1.60 req/s | 85%（136/160） | 0 | 0 |
| J7：W8 / 2048 / cap4 | 1.6125 req/s | 83.125%（133/160） | 27/160 | 0 |

J7 对 J0 的 8.06× 是 Window Goodput，并包含 **27/160 主动拒绝**；J4 是零拒绝档。40 秒窗口，不是长期容量。数据：[`joint02.csv`](results/serving/joint02.csv)。

### 4. LM Head 独立单 Kernel 实验

| 同进程对照 | 中位数 | 比值 |
|---|---:|---:|
| BF16 `torch.mm` | 2.244608 ms | — |
| INT8 V2 GEMV | 1.459128 ms | BF16/V2 = 1.538× |
| INT8 vec4 GEMV | 1.039640 ms | BF16/vec4 = **2.159×** |

V2/vec4 = **1.403×**，更直接体现 INT8 后端实现差异；BF16/vec4 还包含精度与实现变化。NCU global-load 指令数 **39,047,552 → 9,875,840（−74.708%）**，但三个变体 DRAM 读取量都约 **623 MB**；这是指令数下降，不是 DRAM 字节下降。使用合成 BF16-rounded 激活、12 轮 × 64 次，**不是 MLP Serving 结果**，本次未独立 GPU 复跑。见 [`docs/lm_head_kernel.md`](docs/lm_head_kernel.md)。

## 架构

### Transformer Block：残差与归一化顺序

以下为 Qwen3 风格 pre-norm 块：RMSNorm 在 Attention/MLP 之前，Sublayer 输出与输入相加。

```mermaid
flowchart TB
    X[hidden states x] --> N1[RMSNorm]
    N1 --> A[Self-attention<br/>paged KV]
    A --> R1[Add residual]
    X --> R1
    R1 --> H[post-attention hidden]
    H --> N2[RMSNorm]
    N2 --> M[Language MLP]
    M --> R2[Add residual]
    H --> R2
    R2 --> Y[next hidden]
```

MLP 为 `Gate/Up → SiLU×Up → Down`。V7 可以融合 Gate/Up 与 SwiGLU，但 Down 仍是独立 Kernel；实际 pre-norm 顺序应以 pinned Qwen3-VL 源码为准。见 [`docs/architecture.md`](docs/architecture.md)。

### MLP 后端分派

`M` 是当前矩阵乘法的 **Token 行数**，不等于所有 Decode，不等于请求并发数；Graph padding、batching 和 prefill 都会改变它。

```mermaid
flowchart TD
    P[Language MLP] --> B2[B2: Linear post-load/apply hook]
    B2 --> B2A[M=1: Triton W8A16<br/>INT8 W + BF16 X + FP32 累加]
    B2 --> B2B[M>1: Triton Dynamic W8A8<br/>INT32 累加 + FP32 反量化]
    B2 --> B2C[通用推荐后端<br/>09C2 +58.3%/+50.3%]

    P --> B4[B4: Hybrid MLP Custom Op]
    B4 --> B4A[M=1: CUDA V7 Gate/Up + 独立 V6C Down]
    B4 --> B4B[M>1: shape policy<br/>Triton/CUTLASS Small/Large]

    P --> B5[B5: Hybrid MLP Custom Op]
    B5 --> B5A[M=1: CUDA V7 + V6C]
    B5 --> B5B[M>1: Triton A8_TT]

    P --> B6[B6: 实验候选]
    B6 --> B6X[真实 Graph 覆盖失败<br/>不进入最终排名]
```

关键点：

- **B2** 是通用推荐后端，也是 +58.3%/+50.3% 主结果；它不调用 CUDA V7。
- **B4** 只有 M=1 才使用 V7 Gate/Up/SwiGLU + 独立 Down；M>1 按 shape 选择 Triton/CUTLASS。
- **B5** 是 M=1 V7 + M>1 A8_TT 的对照臂。
- **B6** 因真实 Graph 覆盖失败被排除；HTTP 可用不等于 Kernel 被捕获。
- **CUTLASS** 输出 INT32 accumulator，FP32 反量化/ BF16 输出是后续独立 Epilogue 路径，不是 CUTLASS 主 GEMM 内融合；调用者持有 INT32 输出 Tensor，Workspace 与输出不是同一概念。见 [`docs/cutlass_backend.md`](docs/cutlass_backend.md)。

### 量化与累加精度

| 路径 | 权重 | 激活 | 累加 | 输出 |
|---|---|---|---|---|
| W8A16 Decode | INT8 per-output-channel | BF16 | **FP32** | BF16 |
| W8A8 Large-M | INT8 per-output-channel | INT8 per-token | **INT32** | FP32 反量化 → BF16 |

只量化语言 MLP；Attention、视觉塔、LM Head 保持原路径。不是全模型 INT8，不是无损量化。见 [`docs/quantization.md`](docs/quantization.md)。

### Serving 准入控制的位置

Fixed Cap、Adaptive TTFT Feedback、Cost-weighted Admission 都在**客户端/负载生成器的 admission entry**实现，复用 vLLM 原生 Scheduler、Paged KV 和 Chunked Prefill；没有重写 vLLM 内部 Scheduler。见 [`docs/serving_scheduler.md`](docs/serving_scheduler.md)。

## 按方向阅读

### GPU Kernel Engineering

- [`kernels/cuda/`](kernels/cuda/) 与 [`docs/cuda_kernel.md`](docs/cuda_kernel.md)
- [`docs/triton_kernel.md`](docs/triton_kernel.md)
- [`docs/cutlass_backend.md`](docs/cutlass_backend.md)
- V7 源码：[`w8_v7.cu`](kernels/cuda/w8_v7.cu)

### Inference Runtime & Compiler

- [`docs/quantization.md`](docs/quantization.md)
- [`docs/runtime_integration.md`](docs/runtime_integration.md)
- B2 Hook：[`mlp_w8_pilot/__init__.py`](integration/vllm/dynamic/mlp_w8_pilot/__init__.py)
- Portable Harness：[`repro/`](repro/)

### Serving Performance & Scheduling

- [`docs/serving_scheduler.md`](docs/serving_scheduler.md)
- [`results/serving/joint02.csv`](results/serving/joint02.csv)
- [`docs/final_auto_review.md`](docs/final_auto_review.md)
- [`docs/failure_analysis.md`](docs/failure_analysis.md)

## 快速开始

需要 Python 3.11+。

```sh
python3 -B tests/audit_release.py
python3 -B -m unittest discover -s repro/tests -v
python3 -B -m repro build --target v7 --dry-run
python3 -B -m repro serve --backend b2 --mode graph --dry-run
```

CPU 审计只使用标准库，不导入 torch、Triton、vLLM 或 CUDA；当前覆盖 **185/185** 个受控文件、65 个 source snapshot、130 个 evidence。

### Native 编译

```sh
bash scripts/build/build_native.sh
```

这是本项目的 CMake 打包层，不是历史构建文件。它在不创建 CUDA Context 的情况下编译 `libw8_backend.so`、`libw8_v7.so`、`libw8_v6c.so`（sm_86）。CUTLASS 需要 pinned include：

```sh
cmake -S . -B build/cmake \
  -DQWEN3VL_BUILD_CUTLASS=ON \
  -DCUTLASS_INCLUDE_DIR=/path/to/cutlass/include
cmake --build build/cmake --parallel 2
```

### GPU 命令

本工作区未运行 GPU correctness、CUTLASS、vLLM 服务或完整 Benchmark。请先阅读 [`docs/reproducibility.md`](docs/reproducibility.md) 和 服务器最小验证包；不得抢占正在训练的 GPU。

## 复现状态

| 检查 | 状态 |
|---|---|
| 历史 GPU 结果 | 可用，附聚合证据 |
| 65 个源码快照 | 已核验 |
| 130 个原始证据引用 | 已核验 |
| CPU 审计 | PASS（185 files） |
| Offline tests | 9/9 PASS |
| Native 编译 | 3 个目标 PASS |
| ABI symbols | PASS |
| CUDA device correctness | NOT_TESTED |
| vLLM 集成 | NOT_TESTED |
| CUTLASS 编译 | NOT_TESTED（无 pinned headers） |
| 完整 Benchmark 复现 | NOT_RUN |
| Current Final Auto | 24/24 报告级；588 / 384 / 1,920 |
| Unlocked Final Auto | 11/24 快照；1 RUNNING，12 NOT_RUN |
| 48 项两批验收 | 不声明 |

## 限制与决策点

- 单卡 RTX 3090、WSL2、220 W 级环境；没有多卡/NCCL/RDMA 结果。
- ChartQA 64 题是回归筛查，不是总体非劣效。
- 3.51× A8_SL 是微基准候选，不是最终策略。
- J7 的 8.06× 有 27/160 主动拒绝，不是免费吞吐。
- unlocked 不完整，不能写成第二个 24/24。
- LM Head 2.159× 独立于 MLP Serving；不能合并。
- 历史源码快照并非全部独立重写；见 [`docs/source_provenance.md`](docs/source_provenance.md)。
- 项目采用非商业研究/作品集许可；第三方组件、模型和数据集保持各自条款。

## 使用声明

本项目为个人 AI Infra 工程研究项目，仅授权非商业学习、学术研究、技术交流及作品集展示等用途。

未经作者书面授权，不得将作者原创代码及材料用于商业用途。

第三方组件、模型及数据集遵守各自原有许可证和使用条款，本声明不限制第三方许可证已经授予的权利。

项目中的性能数据为特定实验环境下的历史测量结果，仅供技术研究和参考，不代表生产环境性能承诺。

Copyright © 2026 zhuzhule2331.

## 深入阅读

- [架构与源码入口](docs/architecture.md)
- [性能报告](docs/performance_report.md)
- [优化历史与负结果](docs/optimization_history.md)
- [数值正确性](docs/numerical_correctness.md)
- [Claim 证据映射](docs/claims_and_evidence.md)
- [源码来源](docs/source_provenance.md)
- [许可审查](docs/license_review.md)

[English README](README.md)
