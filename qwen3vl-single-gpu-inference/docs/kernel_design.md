# CUDA、Triton 与 CUTLASS

## 量化边界

设权重矩阵按输出行存放。对第 j 行取 `sw[j]=max(abs(W[j,:]))/127`，舍入并裁剪得到 `Wq[j,k]`。激活沿 K 方向为每个 token 计算 `sx[m]` 和 `Xq[m,k]`。W8A16 路径保留 BF16 激活，以 **FP32 浮点累加**，归约后乘权重 scale；不是 INT32 累加。W8A8 路径以 INT32 计算 `I[m,j]=sum_k Xq[m,k]*Wq[j,k]`，再由独立 epilogue 乘 `sx[m]*sw[j]` 并写 BF16。零 scale、舍入及溢出边界以归档代码为准。Gate/Up 拆分成 `g,u`，SwiGLU 计算 `SiLU(g)*u`，再执行 Down。

[量化及 epilogue](../integration/vllm/hybrid/w8a8_common.py) 依次看 `quantize_weight`、`quant_kernel`、`triton_gemm`、`epilogue_kernel`、`integer_reference`。[CUTLASS bridge](../kernels/cutlass/cutlass_bridge.cu) 持有 runner，按当前 stream 发射。真实 CUTLASS gate/up 和 down 尺寸分别为 N=24576、K=4096 与 N=4096、K=12288。

## 演进与证据

| 阶段 | 改动与取舍 |
|---|---|
| 01A–01E | Vector add 和访问合并用于建立基线。INT8 投影依次练习共享内存归约、warp shuffle、宽加载。向量访存要求对齐和 K 尾部处理。 |
| 02 | 接入实权重与 ctypes，检查数值、layout 和 stream。CUDA backend 提供后续可对照的历史 ABI。 |
| 03 | 用 event 和 graph 跟踪 launch 开销。V6 族测试 ILP、warp/row 和多 warp 归约。V6D 提升部分 shape 的占用率，但相近的 DRAM 吞吐限制了时延差距。 |
| 04 | 比较 Triton、Gluon 布局和激活算子。单独增加 CUDA 激活步骤对 DENSE 全 MLP 的收益有限。 |
| 05 | CUTLASS SMALL/LARGE 的 Tile 和寄存器代价随 M 变化。05F fix 保留实际 shape、整数参考、独立反量化和 graph 计时。[对照时延](../results/kernel/cutlass_microbench.csv) · [正确性](../results/kernel/cutlass_correctness.csv) |
| 06B | NCU 保存实测 DRAM GB/s、L2 hit、占用率与每发射槽 stall 比率。[计数器表](../results/kernel/06b_ncu.csv) |
| 07 | V7 融合 Gate/Up 与 SwiGLU 后再调用 Down。PACED 对 Triton 有小幅收益，DENSE 对照可倒退。按协议选用 V7 于 M=1。[融合对照](../results/kernel/v7_fusion.csv) |
| 05 Final | 按 M 比较 A16_V7、W8A16 Triton、W8A8 Triton/CUTLASS 组合。PACED M=192 的 A8_SL 为 532.838 µs，BF16 为 1,870.643 µs。运行时 policy 表由后续检查约束。[shape 原值](../results/kernel/shape_dispatch.csv) |

Warp shuffle 在寄存器间交换 lane 部分和。增加 warp 数可降低单 warp K 归约长度，但会增加跨 warp 合并、寄存器和 block 资源。例子中 Gate/Up V6D 和 Triton 的实测 DRAM 为 852.73 和 844.27 GB/s，duration 为 118.69 和 119.87 µs。应同时观察 L2、占用率和 scoreboard，避免用 occupancy 单指标排名。单条 NCU capture 与无 profiler CUDA Event 的分布属于不同观测。

Roofline 用 `min(Ppeak, BWpeak*算术强度)` 给出上界。GEMV 权重主导时 BF16 的逻辑强度约 1 FLOP/byte。GEMM 沿 M 复用权重，实际 DRAM 字节受 cache、split-K 和中间缓冲影响。理论权重字节除以时长得到有效带宽，NCU DRAM 字节计数器提供实测带宽。
