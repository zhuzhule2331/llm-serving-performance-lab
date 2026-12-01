# Qwen3-VL-8B 多卡推理与通信

本目录把 MG04 / R5–R7 的双 RTX 3090、WSL2、无 NVLink/无可用 P2P 研究，整合到已有的
Qwen3-VL 单卡推理仓库。它是**证据优先的工程记录**：包含真实 R7 源码、冻结聚合表、
CPU 可复现检查、明确失败结果和来源映射，而不是一套可移植的生产训练/推理引擎。

单卡项目仍在 [`../qwen3vl-single-gpu-inference/`](../qwen3vl-single-gpu-inference/README.md)。

## 结果快照

| 方向 | 结果 | 口径 |
|---|---|---|
| TP2 W8 显存 | 每 Rank **8.49 → 5.96 GiB** | R6 记录，H 级 |
| TP2 KV | **142,384 → 179,232 logical tokens** | 容量，不是并发 |
| TP2 W8 + G16 | text C=8 **104.89 → 302.62 tok/s**；C=16 **181.28 → 393.55** | R6；含 Graph 捕获范围扩大 |
| R7 DP 饱和 | DP2 W8 RR G32 text C=64 **509.06**；TP1 W8 G32 **347.05** | 同一 R7 协议，不同拓扑 |
| R7 路由 | mixed C=32 RR **239.45** → COST **266.25** | 1.112×；非全负载通用 |
| R7 NCCL | 20/20 几何均值低于 1，中位 0.9597 | 保留默认 NCCL |
| R7 任务 | 15 项中 **11 PASS / 4 SKIPPED**；20,480 formal requests | 跳过不等于成功 |

## 关键问题

两张 24 GiB 卡之间没有可用 P2P，collective 必须经过主机内存与 NCCL SHM。项目将四个
问题拆开：

1. **通信**：Host staging、NCCL SHM、Graph launch gap、自研 host-mapped AllReduce；
2. **张量并行**：Column/Row Parallel MLP、rank-local W8 scale、外层 AllReduce；
3. **流水线并行**：层划分、vLLM 上游 architecture-config 修复；
4. **数据并行**：两个完整副本、RR 与 in-flight cost 路由、饱和负载。

这些拓扑不能混用。40K 容量实验是**分层推理**，不是训练 Context Parallel；DP 副本之间
不共享 KV；TP2 不是“一张卡拥有双倍显存”。

## 目录

```text
communication/       通信记录与只读指标工具（原始源码 MISSING）
tensor_parallel/     TP2 shape、真实 W8 overlay、rank-local scale 说明
pipeline_parallel/   上游 patch、层划分、trace 边界
data_parallel/       RR/COST 路由的 CPU 教学实现
benchmarks/          冻结 CSV 聚合、脱敏 supervisor 参考
data/                小型聚合表与 provenance
figures/             由冻结数据生成的 SVG 图
docs/                架构、方法、性能、失败与限制
repro/               源码-证据映射
tests/               仅 CPU 的单元测试
```

## CPU 快速检查

```bash
cd multi_gpu
PYTHONPATH=. python -m unittest discover -s tests -v
python scripts/make_figures.py
```

不会启动 vLLM、加载模型权重、分配 GPU 或执行历史 supervisor。`benchmarks/reference/`
和 `tensor_parallel/overlay/` 是历史参考；测试不会执行它们。

## 证据与缺口

- **ORIGINAL_VERIFIED**：R7 `mg04_supervisor.py`、TP W8 overlay、生成的 Triton kernel；
- **PORTED / REDACTED**：PP 的 patch 与去绝对路径的 hook；未复制 117 KiB 的完整上游
  patched model 文件；
- **MISSING**：MG02/MG03 通信源码、原生 `.cu/.cpp/.so`；通信表是 H 级记录；
- **NOT COMPLETED**：真实 32K/40K 语料训练、PP microbatch、TP2 G32 饱和（遥测失联）、
  全局 scale TP W8。

不包含模型权重、原始语料、Checkpoint、Nsight SQLite 或私人请求日志。更多边界见
[`docs/limitations.md`](docs/limitations.md)。
