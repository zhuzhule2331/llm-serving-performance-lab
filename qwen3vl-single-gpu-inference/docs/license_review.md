# 许可与发布审查

导出元数据标注 `private_review_only`。候选源码清单记录了归档来源、候选角色及哈希。归档没有提供覆盖本候选版的项目许可证或充分的权属证明。当前包用于人工审阅。

当前 [LICENSE](../LICENSE) 为 **Non-Commercial Research and Portfolio License (LicenseRef-NC-Research-1.0)**；仅覆盖作者原创代码与材料，不覆盖第三方组件、模型或数据集。`NOTICE` 列出第三方边界。

| 资产 | 核对事项 | 当前状态 |
|---|---|---|
| 自有 CUDA、Triton、控制器与文档 | 对照原提交确认作者、共同作者及单位权属，核对引入片段和生成代码 | 已选非商业许可；第三方版本/边界待固定 |
| vLLM 适配 | Apache-2.0；比较精确 upstream commit 与本地修改，记录版权、NOTICE 和分发义务 | 未固定完整 commit；不内置 vLLM 源码；PENDING_VERSION_PIN |
| CUTLASS/CuTe | BSD-3-Clause；`python/CuTeDSL` 另有 NVIDIA EULA；核查桥接源码与上游示例的关系，固定 vendor 版本及 notices | CUTLASS headers 外部依赖，未 vendor；PENDING_VERSION_PIN |
| Triton/PyTorch | Triton MIT；PyTorch BSD-3；未 vendor 上游源码 | 版本/commit 未固定；适配/导入文件仍需 notice 审查 |
| 模型和数据 | Qwen3-VL 模型卡为 Apache-2.0；ChartQA 仓库/数据卡为 GPL-3.0；OmniDocBench 代码 Apache-2.0、数据 research-only/non-commercial | 不含权重/图片；ChartQA 只保留聚合分数；逐题布尔表已从公开候选排除；数据条款仍 PENDING_VERSION_PIN |
| 日志和 telemetry | 原生输出留在私有归档，复核剩余相对路径、hash 及聚合数据能否公开 | 仓库不含原始 telemetry |
| LM Head 结果 | 检查 artifact、模型 shard、benchmark 输出的再分发权 | 只放脱敏聚合结果，不放 artifact/shard |

发布前必须完成：

1. 确认自有源码与实习/项目相关代码的权属；
2. 固定 vLLM/PyTorch/Triton/CUTLASS 的精确版本或 commit；
3. 检查 `kernels/cutlass/validated_cutlass_lab.cu` 与上游示例的差异和归属；
4. 确认 ChartQA/OmniDocBench/Qwen3-VL 的条款；
5. 由所有者批准 LICENSE、NOTICE、远程仓库名和公开范围。

在这些步骤完成前，不创建公开远程仓库、不上传、不推送。
