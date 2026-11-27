# Final Auto release review

Current 为历史 Final Auto v1 完整运行。报告和原始明细支持 24/24 PASS、588 条固定并发、384 次 ChartQA、1,920 条 offered/成功开环响应、零拒绝与错误。原始 unlocked 归档为 11/24 PASS 的截止点，最新增量证据待核。报告级 status 与请求工件级复核分别记录。

| 9 offered req/s · current | 两轮 window goodput 均值 (req/s) | SLO 达标 |
|---|---:|---:|
| B2 | 4.350 | 174/360 |
| B4 | 2.525 | 101/360 |
| B5 | 2.600 | 104/360 |

窗口为 20 秒；每轮按窗口内完成且达 SLO 的请求除以 20 秒。压力轮次的结束起止计时另有 wall/mono 偏差，20 秒协议计数与异常同时保留。采用相对偏差超过 2% 的筛查，current 18 条压力窗口 10 条标记。原 unlocked 固定并发原件可定位三条严重偏差波，状态为 TIMEBASE_REVIEW_REQUIRED。这些波不进入稳健提升结论。

旧 unlocked 对照的 SM 中位 MHz 仍是 B4 低于 B2/B5，软件限频标记覆盖 92.3% 至 100% 的有效采样。这些固定并发组仅有每轮 12–14 个样本，报告采样比例及分母。跨批次差异只表达时间和硬件条件下的观测关联。OMP=4 为工程默认，剩余时间、系统线程和 affinity 不足以支持全局最优。

B5 在 current 并发 1/4 的 ChartQA Exact 为 42/64、40/64，损失两题，无得分迁移。模型、渲染、量化和调度改动可能影响输出，须保留题对及错误类型。B2 Dynamic-Quiet 为当前通用候选，B4 为低并发优化候选，B5 为实验方案。独立 GPU tests 和服务验收仍为 NOT_TESTED。

![Final Auto v1 与旧 unlocked 的审阅图](../repro/figures/final_review.png)

[两轮 9 req/s 原始摘要复算](../results/serving/final_pressure_9rps.csv) · [压力双时钟](../results/serving/final_pressure_clock_review.csv) · [固定并发告警](../results/serving/final_fixed_timebase_flags.csv) · [硬件采样](../results/serving/final_hardware_samples.csv) · [质量得分](../results/quality/arm_scores.csv) · [报告原件哈希](../results/evidence_manifest.json)
