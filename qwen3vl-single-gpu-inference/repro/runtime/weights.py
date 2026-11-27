"""Weight-only quantization with the historical per-output-channel rule."""
import torch


def quantize_weight(weight):
    n, k = weight.shape
    q = torch.empty((n, k), device=weight.device, dtype=torch.int8)
    s = torch.empty(n, device=weight.device, dtype=torch.float32)
    with torch.no_grad():
        for start in range(0, n, 128):
            block = weight[start:start+128].float()
            scale = block.abs().amax(dim=1).clamp_min(1e-8) / 127.0
            q[start:start+128].copy_(
                torch.round(block / scale[:, None]).clamp(-127, 127).to(torch.int8)
            )
            s[start:start+128].copy_(scale)
    return q, s
