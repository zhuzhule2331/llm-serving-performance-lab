# 单卡独立复现

`repro/` 可脱离历史实验目录运行。最小 B2 路径无 CUTLASS、外部 CUDA 共享库或 checkpoint import。合成测试与 benchmark 使用与真实 MLP 一致的维度，无需模型。vLLM 服务使用用户指定的完整本地模型 snapshot，CPU 离线检查使用 Python 标准库。

```mermaid
flowchart LR
    C[TOML config] --> S[vLLM V1 worker]
    C --> K[Synthetic MLP test]
    S --> W[Post-load INT8 weights]
    W --> D{Backend and M}
    K --> D
    D -->|B2 M=1| T16[Triton W8A16]
    D -->|B2 M>1| T8[Dynamic Triton W8A8]
    D -->|B4/B5 M=1| V[V7 Gate/Up + V6C Down]
    D -->|B4 M>1| H[Triton or CUTLASS + Strict SwiGLU]
    D -->|B5 M>1| F[A8_TT + Strict SwiGLU]
```

| 后端 | M=1 | M≥2 | native ABI |
|---|---|---|---|
| B2 | Triton W8A16，沿两个投影调用 | E5J dynamic-M Triton W8A8 | 无外部共享库 |
| B4 | CUDA V7 Gate/Up 与 V6C Down | [历史 Hybrid policy](runtime/policies/b4.json)，Triton 和 CUTLASS 组合 | `libw8_v7.so`、`libw8_v6c.so`、`libcutlass_int8.so` |
| B5 | 同 B4 | [历史对照 policy](runtime/policies/b5.json)，A8_TT | `libw8_v7.so`、`libw8_v6c.so` |

M 是一次 GPU 调用的 token 行数。服务并发 C、图 padding、prefill 和实际 M 各自记录。主动保留历史 A8_SL 单 MLP 样本的实验边界。

## CPU 快速开始

从仓库根目录执行。Python 3.11+ 用于配置与离线审计，历史服务器使用 Python 3.12。无需修改配置即可运行 dry-run。

```sh
python -B -m unittest discover -s repro/tests -v
python -B tests/audit_release.py
python -B -m repro build --target v7 --dry-run
python -B -m repro serve --backend b2 --mode graph --dry-run
python -B -m repro doctor --backend b2
```

`doctor` 只查模块元数据、模型文件、GPU UUID 格式和 CPU 侧 ABI 符号。缺项返回退出码 2。复制 [示例 TOML](config.example.toml) 到 `repro/config.local.toml`，在当地填入模型目录、实际 GPU UUID、NVCC 和 CUTLASS include。相对路径以 TOML 所在目录为基准。归档观察环境为 RTX 3090/sm_86、Torch 2.13.0+cu129、Triton 3.7.1、vLLM 0.28.0；取回具体 build 和补丁后复验。可用 `--config PATH` 或 `QWEN3VL_REPRO_CONFIG` 选择配置。

## GPU 入口，待服务器验证

```sh
export QWEN3VL_REPRO_CONFIG="$PWD/repro/config.local.toml"

python -m repro correctness --backend b2 --m 1 4 --graph
python -m repro build --target v7
python -m repro correctness --backend b5 --m 1 4 --graph
python -m repro build --target hybrid
python -m repro correctness --backend b4 --m 1 4 --graph

python -m repro bench --backend b2 --m 4 --mode graph --samples 30
python -m repro bench --backend b4 --m 192 --mode graph --pace-ms 10 --method A8_SL
python -m repro bench --backend b4 --m 192 --mode graph --pace-ms 10 --baseline-bf16
```

正确性检查使用全尺寸、含负值和零行的合成数据，对照 CPU 参考，Graph replay 修改静态输入验证输出更新。B4 检查 SMALL/LARGE 的 INT32 结果。随机单 MLP benchmark 使用 CUDA Events，输出新测量 median；`--pace-ms` 是该工具的受控等待参数。历史 3.51 倍来自归档的真实权重、原 PACED 协议及 phase medians。

开服务时先用一层、短文本验证新路径。另一个终端使用同一 TOML 运行 probe 和 worker 验证。

```sh
mkdir -p local_runs/repro
python -m repro serve --backend b2 --mode graph 2>&1 | tee local_runs/repro/b2-server.log
```

```sh
python -m repro probe
python -m repro verify-worker --backend b2 --log local_runs/repro/b2-server.log --require-graph
```

服务仅监听 loopback，模型及 tokenizer 走离线本地路径。启动器在运行目录生成 vLLM 插件 entry point metadata，由 EngineCore 的独立进程加载，无需安装插件。验收检查注册 SHA 与真实 worker PID 的 projection coverage；图 marker 与 replay 验收另看 correctness 结果。扩展到 `layers="all"` 时预期 72 个投影释放。B4/B5 重跑时使用独立干净日志并依次关闭前一服务。

[派生源码双哈希](derived_sources.json) · [历史性能证据](../results/claims_evidence.csv) · [历史运行协议](../docs/benchmark_protocol.md)
