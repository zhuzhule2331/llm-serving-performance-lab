# PyTorch Compiler 与 vLLM

**08A** 在 [HybridRuntime](../integration/vllm/hybrid/hybrid_runtime.py) 中固定权重、形状 guard、workspace 和输出缓冲。可变 M 通过 policy 选项和 fallback 测试。Graph capture 需要稳定地址，预热和 capture 需保持 stream 依赖。C++/ctypes 指针、CUTLASS runner 和 Torch 张量的生命周期必须覆盖异步 kernel 与 replay，临时张量释放过早会产生数据竞争。

**08B** [hybrid_ops.py](../integration/vllm/hybrid/hybrid_ops.py) 先看 `cutlass_i32_out`、`v7_mlp_out` 与相应 fake 注册。Out 写入需声明 mutates_args，通过 dtype、device、layout 和 alias guard 保护。Functional 包装创建输出并暴露返回值，FakeTensor 用符号尺寸推导元数据。shape guard 成功、fake 实现成功、数值通过和实际 dispatch 覆盖是四个独立检查。

**08C** `torch.compile` 由 Dynamo 捕获图，经后端与 Inductor lowering。原始编译组合在 BF16 激活边界出现位级差异，隔离 gate、quant、scale 和 down 后定位到激活。[strict_swiglu](../integration/vllm/hybrid/strict_activation.py) 保留精度边界和 fake 定义。08C fix 归档记录 isolated activation 原先不逐位一致而 strict full 对照逐位一致，校验范围见 precision_diagnosis 原始数据。

**09A/09B** [Hybrid adapter](../integration/vllm/hybrid/hybrid_adapter.py) 检查 Qwen3 MLP 类映射及 TP=1，按 layer prefix 选择 36 层。插件 `post` 在权重加载完成后量化和置换。启动阶段用 [sitecustomize](../integration/vllm/hybrid/sitecustomize.py) 检查插件路径、hash 和进程导入。通过 EngineCore PID 关联 72 投影释放、Dynamo 编译、graph capture 和 replay，区分 APIServer 健康与 worker 真正加载。服务压测关闭高频 graph diagnostic 打印。09B1 V2 在 WSL2 中触发 UVA 错误，09B2 采用 V1 runner 并关闭 WSL2 pinned memory 选项。

**09C** [B2 Dynamic](../integration/vllm/dynamic/mlp_w8_pilot/__init__.py) 走 linear 层和原生动态 M Triton；[B4 Hybrid](../integration/vllm/hybrid/hybrid_entry.py) 把 MLP 路由写在 Custom Op 中，使用 V7、Triton 和 CUTLASS；[B5 overlay](../integration/vllm/b5/hybrid_entry.py) 保留 M=1 的 V7 路由并在其余 M 使用 A8_TT。B5 preflight 观察到 228 个 capture 完成及 M=1/2/4/8 的对应覆盖。B6 对完整 V7 的覆盖 gate 失败，见 [失败分析](failure_analysis.md)。
