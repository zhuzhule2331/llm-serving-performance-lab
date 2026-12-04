# Qwen3-VL-8B 多卡推理与通信

本目录把 MG04 / R5–R7 的双 RTX 3090、WSL2、无 NVLink/无可用 P2P 研究，整合到已有的
Qwen3-VL 单卡推理仓库。它是**证据优先的工程记录**：包含真实 R7 源码、冻结聚合表、
CPU 可复现检查、明确失败结果和来源映射，而不是一套可移植的生产训练/推理引擎。

单卡项目仍在 [`../qwen3vl-single-gpu-inference/`](../qwen3vl-single-gpu-inference/README.md)。

<!-- LATENCY_BENCHMARK_BEGIN -->

## 延迟与吞吐对照

| Workload / concurrency | TTFT P50 (ms) | TTFT P95 (ms) | TPOT P50 (ms/tok) | TPOT P95 (ms/tok) | E2E P50 (ms) | E2E P95 (ms) | Output tok/s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| text C8 | 424.35 → 373.83 | 507.28 → 422.83 | 22.30 → 14.47 | 31.63 → 23.41 | 1117.85 → 829.92 | 1147.88 → 877.11 | 230.20 → 302.62 |
| sat_mixed C32 | 922.38 → 1272.73 | 2989.82 → 2439.89 | 57.54 → 63.42 | 199.42 → 112.48 | 3068.38 → 3398.06 | 7820.36 → 4823.99 | 239.45 → 266.25 |

第一行 R6 TP2 BF16 → W8，第二行 R7 DP2 RR → COST；不同协议。第二行改善尾延迟但中位延迟上升。 工作负载长度：R6 text 190.03、long 1221.81、image 474.53、mixed 598.66；R7 饱和 text 328.98、long 1249.73、image 485.96、mixed 590.93；输出均为 32 token/请求。执行总量重复冻结工作负载池，详见工作负载表。饱和矩阵混合 G16 与 G32 图捕获配置；R7 准入区间为筛选范围，不是样本最小/最大长度。

[完整 TP/DP/PP 对照与矩阵](docs/latency_benchmark.md)

<!-- LATENCY_BENCHMARK_END -->

## 结果快照

| 方向 | 结果 | 口径 |
|---|---|---|
| TP2 W8 显存 | 每 Rank **8.49 → 5.96 GiB** | R6 日志，A 级 |
| TP2 KV | **142,384 → 179,232 logical tokens** | 容量，不是并发 |
| TP2 同 G16 纯 W8 | text C=8 **230.1965 → 302.6170 tok/s**；C=16 **322.9091 → 393.5454** | R6 原始归档，18/20 门禁 |
| R7 DP 饱和 | DP2 W8 RR G32 text C=64 **509.06**；TP1 W8 G32 **347.05** | 同一 R7 协议，不同拓扑 |
| R7 路由 | mixed C=32 RR **239.45** → COST **266.25** | 1.112×；非全负载通用 |
| R7 NCCL | 20/20 几何均值低于 1，中位 0.9597 | 保留默认 NCCL |
| R7 任务 | 15 项中 **11 PASS / 4 SKIPPED**；20,480 formal requests | 跳过不等于成功 |
| R6 归档 | **236/236** artifact 哈希通过；11 PASS / 1 SKIPPED | R6 原始归档 |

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
communication/       通信记录、只读指标工具、恢复的 MG02/MG03 源码
tensor_parallel/     TP2 shape、真实 W8 overlay、依赖预检
pipeline_parallel/   上游 patch、层划分、trace 边界
data_parallel/       RR/COST 实现、R7 实际路由摘录
benchmarks/          冻结 CSV 聚合、R6/R7 supervisor 参考
data/                小型聚合表、R6 证据与 provenance
figures/             由冻结数据生成的 SVG 图
docs/                架构、方法、R6 证据、失败与限制
repro/               源码-证据映射
tests/               仅 CPU 的单元测试
```

## CPU 快速检查

```bash
cd multi_gpu
PYTHONPATH=. python -m unittest discover -s tests -v
python tensor_parallel/check_env.py --json   # 无 serve 环境时应 FAIL
python scripts/make_figures.py
```

不会启动 vLLM、加载模型权重、分配 GPU 或执行历史 supervisor。`benchmarks/reference/`
和 `tensor_parallel/overlay/` 是历史参考；测试不会执行它们。

## 证据与缺口

- **ORIGINAL_VERIFIED**：R7/R6 supervisor 参考、TP W8 overlay、生成的 Triton kernel、
  MG03 worker/torch 源码；
- **ORIGINAL_SANITIZED**：R6 supervisor、带路径/头注释修改的 MG02/MG03 driver；
- **PORTED / REDACTED**：PP 的 patch、去绝对路径的 hook、清洗后的 R7 router；未复制
  117 KiB 的完整上游 patched model 文件；
- **SOURCE_RECOVERED_RUNTIME_HASH_UNVERIFIED**：MG02 生成器/driver；私有
  `custom.cu`/`watch.py` 和原始 run hash 仍缺失；
- **SOURCE_PAYLOAD_VERIFIED_RUNTIME_UNVERIFIED**：MG03 源码与 launcher payload 一致，
  但没有 GPU 日志/结果；
- **A**：R6 聚合与日志证据（已对 R6 归档验证）、R7 聚合证据；
- **H**：R5 记录、继承的 R5 对照、MG02 通信表；
- **NOT COMPLETED**：真实 32K/40K 语料训练、PP microbatch、TP2 G32 饱和（遥测失联）、
  全局 scale TP W8。

本地 R7 容器是 **245,004,235 bytes**，不是 223 GB。不包含模型权重、原始语料、
Checkpoint、Nsight SQLite 或私人请求日志。更多边界见
[`docs/limitations.md`](docs/limitations.md)、[`docs/evidence/r6_runtime_evidence.md`](docs/evidence/r6_runtime_evidence.md)
和 [`tensor_parallel/DEPENDENCIES.md`](tensor_parallel/DEPENDENCIES.md)。
