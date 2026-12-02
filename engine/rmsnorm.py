"""RMSNorm, as used by Qwen3 (4 places, 113 calls per forward pass).

    input_layernorm           x [seq, 1024]       weight [1024]   (28x)
    post_attention_layernorm  x [seq, 1024]       weight [1024]   (28x)
    q_norm / k_norm (QK-norm) x [seq, heads, 128] weight [128]    (56x, per head)
    model.norm (final)        x [seq, 1024]       weight [1024]   (1x)
"""

from __future__ import annotations

from torch import Tensor
import torch

def rms_norm(x: Tensor, weight: Tensor, eps: float) -> Tensor:
    """Normalize `x` over its last dimension, then scale by `weight`.

        rms = sqrt(mean(x^2 over the last dim) + eps)
        out = (x / rms) * weight

    Args:
        x: any shape [..., d]. Each length-d vector along the last dim is
            normalized independently; leading dims are untouched
            (e.g. [seq, 1024] for hidden states, [seq, 16, 128] for QK-norm).
        weight: [d], learned per-channel scale from the checkpoint.
        eps: added inside the sqrt to avoid division by zero
            (config.json rms_norm_eps = 1e-6).

    Returns:
        Tensor with the same shape as `x`.

    Precision (decided 2026-12-02, same cast points as HF Qwen3RMSNorm):
        x is cast to fp32; square, mean, +eps, rsqrt and multiply run in fp32;
        the result is cast back to x's dtype; then it is multiplied by
        `weight` in that dtype. Reasons: (1) matches HF bit-for-bit in most
        cases, so bf16 logit diffs come from elsewhere; (2) does not rely on
        the backend: PyTorch's bf16 .mean() already accumulates in fp32
        (measured on MPS and CPU), but a naive bf16 running sum of 1024
        squares loses ~14% when a few channels are ~300 and the rest ~6
        (small squares round away). Matters if the reduction is ever
        hand-written (Stage 5). In fp32 the casts are no-ops.
        x * rsqrt(ms) instead of x / sqrt(ms) (changed 2026-12-02): same math,
        but the two round differently in the last fp32 bit; a value on a bf16
        rounding midpoint then lands one bf16 step from HF (found by
        bench/localize_bf16.py: layer 0 k_norm, 2 elements, which spread to
        ~half the logits on a 16-token prompt).
    """
    # Compute the root mean square (RMS) of the input tensor along the last dimension
    x32 = x.to(torch.float32)
    denom = eps + (x32 * x32).mean(dim=-1, keepdim=True) # [seq, 1] or [seq, 16, 1] or [seq, 8, 1]
    inv_rms = torch.rsqrt(denom) # 1 / sqrt(denom); multiply instead of divide, same rounding path as HF
    return (x32 * inv_rms).to(x.dtype) * weight