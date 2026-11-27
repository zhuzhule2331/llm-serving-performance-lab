# Benchmark protocol

## Kernel 与固定并发

Microbench 在 CUDA Event 上计时，分 DENSE 与 PACED。先检查 INT32 样本和反量化后输出，再比较分 phase 的中位数。两种 pacing 和不同 shape 各自排名。Profile 使用独立的 NCU/NSYS 记录分析机制。

09C2 使用两个反序服务块。历史配置为 TP=1、max model length 4096、token budget 2048、max seqs 8、chunked prefill、显存利用率 0.85、关闭 prefix caching。Graph 组使用 FULL_AND_PIECEWISE，capture sizes 1/2/4/8。每 phase 共 49 条正式请求，TEXT C=1/4/8 各 3 波，每条输出 48 token；IMAGE C=1/4 各 2 波，每条输出 32 token。每波同步提交，吞吐按 `sum(完成 token) / sum(波时长)`。延迟百分位按请求合并并线性插值。对照审核 payload hash、prompt token 和 completion token。09C3 同协议三组，B6 在 preflight 退出。Final Auto 固定并发有 6 个硬件 phase 与 6 个 CPU phase，合计 588 条。

TTFT 从请求启动到首 SSE 内容，TPOT 用首末 SSE 内容时间差除以 max(completion tokens - 1, 1)，E2E 到请求完成。内容事件可能包含多个 token，内容 gap 与模型逐 token 时间存在差异。冷启动含编译，R2 复用缓存。

## ChartQA

冻结 64 题，校验 case ID、图片 hash、gold 和请求 hash。09C1 四组正式 256 次，另有 16 次 warmup。Final Auto 09Q 六组正式 384 次，warmup 在正式文件之外。Exact 使用 NFKC、casefold、空白归一，Relaxed 对可解析数字允许 5% 相对误差。比较使用同题 lost/gained 和双侧精确 McNemar。不同置信区间或等效性结论需要额外设计。

## 开环

09D 的 2/5/9 offered req/s 各 20 秒，按固定时刻到达，其中 20% IMAGE。客户端最多 32 个 outstanding，拒绝与失败纳入 offered 分母。TTFT/E2E 包含客户端调度等待。SLO 分别为 TTFT ≤ 500 ms、TPOT ≤ 40 ms、E2E ≤ 3,000 ms、最大 SSE 内容 gap ≤ 250 ms。Window goodput 为截止窗口前完成且达标的请求除以 20 s。Cohort goodput 为该批达标请求除以窗口及 drain 的总时长。

JOINT-02 使用 2 req/s × 40 s，四种请求类别分别设置 TTFT/E2E 阈值，在 BF16/Dynamic、2048/8192 token budget 和 native/cap4 上做 2×2×2，16 个窗口共 1,280 offered。它的 SLO 和负载见 [七阶段演进](optimization_history.md)。
