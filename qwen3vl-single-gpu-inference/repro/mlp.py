"""Model-free GPU correctness checks and single-MLP timings (explicit opt-in)."""
from functools import partial
import json
import os
import statistics
import time

from .config import GPU_UUID
from .service import check_libraries

H, I, G = 4096, 12288, 24576


def prepare(config, backend):
    if not GPU_UUID.fullmatch(config.uuid):
        raise ValueError("Set gpu.uuid to a real GPU UUID before a GPU run")
    check_libraries(config, backend)
    os.environ.update(CUDA_VISIBLE_DEVICES=config.uuid, CUDA_DEVICE_ORDER="PCI_BUS_ID",
                      REPRO_BACKEND=backend, REPRO_LIB_DIR=str(config.library))
    import torch
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability(0) != (8, 6):
        raise RuntimeError("This runtime requires one visible sm_86 GPU")
    return torch


def select_mlp(backend, method=None):
    if backend == "b2":
        if method:
            raise ValueError("--method requires the B4/B5 Hybrid kernel family")
        import torch
        from .runtime.dynamic import project

        def mlp(x, wg, sg, wd, sd):
            g, u = project(x, wg, sg).chunk(2, dim=-1)
            return project(torch.nn.functional.silu(g) * u, wd, sd)

        return mlp
    from .runtime.hybrid_entry import dispatch_mlp
    if method is None:
        return dispatch_mlp
    from .runtime.hybrid_ops import hybrid_mlp
    return partial(hybrid_mlp, method=method)


def fixture(torch, m):
    # Sparse deterministically signed data, including a zero row, with full production dimensions.
    x = torch.zeros(m, H, dtype=torch.bfloat16)
    x[:, :4] = torch.tensor([1.0, -0.46875, 0.21875, -0.15625])
    x[1::2, :4] *= -1
    if m > 2:
        x[-1].zero_()
    gate = (torch.arange(G * 4, dtype=torch.int32).reshape(G, 4) % 17 - 8).to(torch.int8)
    down = (torch.arange(H * 4, dtype=torch.int32).reshape(H, 4) % 19 - 9).to(torch.int8)
    sg = torch.full((G,), 0.125)
    sd = torch.full((H,), 0.25)
    qg = torch.zeros(G, H, dtype=torch.int8, device="cuda")
    qd = torch.zeros(H, I, dtype=torch.int8, device="cuda")
    qg[:, :4] = gate.to("cuda")
    qd[:, :4] = down.to("cuda")
    return (x.to("cuda"), qg, sg.to("cuda"), qd, sd.to("cuda")), (x, gate, sg, down, sd)


def sparse_reference(torch, fixture_cpu, activation_bits):
    x, wg, sg, wd, sd = fixture_cpu

    def project(a, w, sw):
        if activation_bits == 16:
            return ((a[:, :4].float() @ w.float().T) * sw).bfloat16()
        sx = a.float().abs().amax(dim=1).clamp_min(1e-8) / 127.0
        aq = (a[:, :4].float() / sx[:, None]).round().clamp(-127, 127).int()
        acc = aq @ w.int().T
        return (acc.float() * sx[:, None] * sw).bfloat16()

    g, u = project(x, wg, sg).chunk(2, dim=-1)
    mid = torch.nn.functional.silu(g) * u
    return project(mid, wd, sd)


def capture(torch, fn, args):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn(*args)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = fn(*args)
    return graph, output


def correctness(config, backend, shapes, graph):
    torch = prepare(config, backend)
    fn = select_mlp(backend)
    with torch.inference_mode():
        for m in shapes:
            args, reference_input = fixture(torch, m)
            expected = sparse_reference(torch, reference_input, 16 if m == 1 else 8)
            measured = fn(*args)
            # BF16 accumulation order, rounding boundaries and INT8 rounding can differ.
            torch.testing.assert_close(measured.cpu(), expected, rtol=0.04, atol=0.015)
            peak = (measured.cpu().float() - expected.float()).abs().max().item()
            print(f"PASS {backend} M={m} synthetic all-output BF16 check max_abs={peak:.6g}")
            if not graph:
                continue
            captured, output = capture(torch, fn, args)
            captured.replay()
            torch.testing.assert_close(output, measured, rtol=0.0, atol=0.0)
            args[0].neg_()
            captured.replay()
            changed = fn(*args)
            if torch.equal(changed, measured):
                raise RuntimeError("Graph fixture did not exercise changed inputs")
            torch.testing.assert_close(output, changed, rtol=0.0, atol=0.0)
            print(f"PASS {backend} M={m} CUDA Graph replay with updated static input")
        if backend == "b4":
            check_int32_bridge(torch)


def check_int32_bridge(torch):
    a = (torch.arange(4*128, dtype=torch.int32).reshape(4,128) % 17 - 8).to(torch.int8)
    w = (torch.arange(128*128, dtype=torch.int32).reshape(128,128) % 23 - 11).to(torch.int8)
    expected = a.int() @ w.int().T
    output = torch.empty(4, 128, dtype=torch.int32, device="cuda")
    a_cuda, w_cuda = a.cuda(), w.cuda()
    for kind in (0, 1):
        torch.ops.hybrid_mlp.cutlass_i32_out(a_cuda, w_cuda, output, kind)
        torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)
    print("PASS both CUTLASS bridges against exact CPU INT32 GEMM")


def benchmark(config, backend, m, samples, mode, pace_ms, method, baseline):
    needs_cutlass = method is not None and any(c in method[3:] for c in "SL")
    if needs_cutlass and backend != "b4":
        raise ValueError("Use --backend b4 for CUTLASS method overrides")
    torch = prepare(config, backend)
    fn = select_mlp(backend, method)
    rng = torch.Generator(device="cuda").manual_seed(2026)
    with torch.inference_mode():
        x = torch.randn(m, H, device="cuda", dtype=torch.bfloat16, generator=rng) / 8
        wg = torch.randint(-127, 128, (G, H), device="cuda", dtype=torch.int8, generator=rng)
        wd = torch.randint(-127, 128, (H, I), device="cuda", dtype=torch.int8, generator=rng)
        sg = torch.full((G,), 0.001, device="cuda")
        sd = torch.full((H,), 0.001, device="cuda")
        if baseline:
            wg = (wg.float() * sg[:, None]).bfloat16()
            wd = (wd.float() * sd[:, None]).bfloat16()

            def fn(x, wg, sg, wd, sd):
                g, u = (x @ wg.T).chunk(2, dim=-1)
                return (torch.nn.functional.silu(g) * u) @ wd.T

        args = (x, wg, sg, wd, sd)
        if mode == "graph":
            graph, output = capture(torch, fn, args)
            operation = graph.replay
        else:
            operation = partial(fn, *args)
        for _ in range(10):
            operation()
        torch.cuda.synchronize()
        timings = []
        for _ in range(samples):
            if pace_ms:
                time.sleep(pace_ms / 1000)
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            operation()
            end.record()
            end.synchronize()
            timings.append(1000 * start.elapsed_time(end))
    selected = "bf16" if baseline else (method or backend)
    print(json.dumps(dict(scope="synthetic single MLP", selected=selected, backend=backend, m=m,
                          mode=mode, pace_ms=pace_ms, samples=samples, median_us=statistics.median(timings),
                          device=torch.cuda.get_device_name(0), torch=torch.__version__,
                          cuda=torch.version.cuda), indent=2))
