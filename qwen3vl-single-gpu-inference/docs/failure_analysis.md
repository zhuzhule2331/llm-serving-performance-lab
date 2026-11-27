# 失败案例

| 案例 | 定位与处置 |
|---|---|
| EXP-047 W8 decode V2 | Gate/Up 0.999×、Down 0.957× 对照，以 CUDA Event 中位数看不支持替换。记录保留为 kernel 归约实验。 |
| EXP-056 Native W8 | 原命令的 quantization config 结构导致 vLLM 参数校验失败。EXP-056A 检查实际 schema，后续 EXP-086/087 使用真实插件加载及推理验证。 |
| 08C BF16 舍入差异 | 分割 gate 输出、激活、激活量化、scale 和 down，追踪到激活边界。[strict 源码](../integration/vllm/hybrid/strict_activation.py) |
| 09B1 WSL2 UVA | V2 GPU runner 初始化时直接抛出 UVA unavailable。关闭 V2 与 WSL2 pin memory 路径后用 V1 重新交叉验证 EngineCore。 |
| 09C1 初次回放与恢复 | 已保存 Q1 incomplete 目录以及 PID/quiet 修订前控制器。正式证据以 qualified 汇总与 Q0–Q3 明细为准。 |
| 09C3 B6 | 早期 ablation log 在 graph preflight 的 dispatch coverage assert 退出。B5 通过后进入正式对照，B6 排除，没有可引用的服务收益。 |
| 09D 高负载退化 | B4 在 C1 的 TPOT 改善与高负载吞吐退化并存。低 M 加速、prefill TTFT、动态调度、kernel 组合与功率状态均影响请求级结果。 |
| Final Auto unlocked | 账本仅存 11 项 PASS。clock mode 是声明字段，归档里缺少完整对照与验证结论。 |
| 09H WSL2 时钟关联 | 旧时间偏移跨阶段漂移，以 phase-local 锚校验有效窗口；保留未采样波。新控制器记录 wall/mono 双时钟，缩小重建不确定性。 |

日志、identity 和性能证据的归档路径与哈希见 [证据清单](../results/evidence_manifest.json)。

## 双时钟筛查与质量迁移

归档 unlocked 原始固定并发波中，三个已定位的 wall/monotonic 比值为 4.255、6.480 和 4.051，公开聚合保留时长与样本键，标为 TIMEBASE_REVIEW_REQUIRED。current 的压力起止对也有多条异常。旧档 B5 C1→C4 的 Exact 净降两题，固定样本属于回归筛查。对照见 [封版审阅](final_auto_review.md)。
