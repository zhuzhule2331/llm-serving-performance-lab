import torch
import triton

from .b2_kernels import quantize_activations, w8_decode
from .dynamic_gemm import w8a8_matmul_dynamic


def project(x, q, s):
    m, k = x.shape
    n = q.shape[0]

    x = x.contiguous()

    # Decode: BF16 activation, INT8 weight
    if m == 1:
        out = torch.empty(
            (n,),
            device=x.device,
            dtype=torch.bfloat16,
        )

        w8_decode[(triton.cdiv(n, 4),)](
            x, q, s, out,
            n, k, 4, 1024,
            num_warps=4,
        )

        result = out.view(1, n)

    # Prefill / batched GEMM
    else:
        xq = torch.empty(
            (m, k),
            device=x.device,
            dtype=torch.int8,
        )
        xs = torch.empty(
            (m,),
            device=x.device,
            dtype=torch.float32,
        )
        result = torch.empty(
            (m, n),
            device=x.device,
            dtype=torch.bfloat16,
        )

        quantize_activations[(m,)](
            x, xq, xs,
            k, triton.next_power_of_2(k),
            num_warps=8 if k > 4096 else 4,
        )

        w8a8_matmul_dynamic[(
            triton.cdiv(m, 64)
            * triton.cdiv(n, 128),
        )](
            xq, xs, q, s, result,
            m, n, k,
            64, 128, 128, 4,
            num_warps=4,
            num_stages=3,
        )


    return result
