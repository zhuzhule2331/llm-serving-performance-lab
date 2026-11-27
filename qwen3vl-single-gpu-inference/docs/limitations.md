# 适用范围

- 主要历史指标来自特定 RTX 3090、WSL2、Qwen3-VL-8B-Instruct 与 vLLM V1 运行。clock mode 是操作员声明，功率限频观察属于关联。
- 每个主要固定并发对照有两轮。图片并发上限 C=4。服务 C 与实际 M 不可等同，尾延迟对样本数和模型预热敏感。
- ChartQA 只有固定 64 题的质量回归筛查。B4/B5 在该集的分差不能建立总体非劣。
- CPU 审计验证源字节、表结构、证据索引与脱敏后的输入算术。真实 GPU correctness、capture 和服务压力在本次交付中为 NOT_TESTED。
- 原 ZIP 跳过权重、图像、部分 profiler 二进制和共享库。嵌套 ledger 的若干图片工件不可在本地重验。
- 源码保留历史目录假设及 SHA 钉扎。以 [复现指南](reproducibility.md) 查阅缺项与需要确认的 ABI。
- Native `w8_backend` / `w8_v7` / `w8_v6c` 已在本机成功编译并核对 ABI 符号，但这只是主机编译，不是 CUDA 数值或 Serving 验收。CUTLASS 目标因缺 pinned headers 为 NOT_TESTED。
- LM Head 的 2.159× 来自单 Kernel、合成激活、同进程 BF16/vec4 对照；不是全模型或 Serving 数字。global-load −74.7% 是指令计数，不是 DRAM 字节减少。
- 服务器有两张 RTX 3090，但项目未做多卡/NCCL/RDMA 实测；不能将单卡结果写成双卡并行。

## 封版范围

完整私有归档补回了 unlocked 的 11 个硬件/CPU job 原始目录：报告级为 11 PASS + 1 RUNNING + 12 NOT_RUN；质量与压力 job 未运行。unlocked 不是第二个 24/24，也不是 48 项全面验收。少量遥测标签的样本占比只表示采样结果。带 TIMEBASE_REVIEW_REQUIRED 的波保留为诊断证据，排除在稳健迁移性能主张之外。
