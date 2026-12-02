"""engine.rmsnorm.rms_norm vs. HF Qwen3RMSNorm, with real checkpoint weights.

Same input, same weight, same dtype on both sides. fp32 checks the logic
(torch.testing.assert_close defaults: rtol=1.3e-6, atol=1e-5); bf16 checks
precision choices: rms_norm upcasts to fp32 for the normalize and casts back
before the weight multiply, like HF, so bf16 also uses the bf16 defaults.
"""

from __future__ import annotations

import pytest
import torch
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

from engine.rmsnorm import rms_norm

SEQ = 7

# (checkpoint weight, input shape): hidden-state norms and per-head QK-norms
CASES = [
    ("model.layers.0.input_layernorm.weight", (SEQ, 1024)),
    ("model.layers.0.post_attention_layernorm.weight", (SEQ, 1024)),
    ("model.norm.weight", (SEQ, 1024)),
    ("model.layers.0.self_attn.q_norm.weight", (SEQ, 16, 128)),
    ("model.layers.0.self_attn.k_norm.weight", (SEQ, 8, 128)),
]

# Input kinds. "unit" and "x100" span small to large magnitudes. "massive"
# mimics the real residual stream entering layer 27 (measured 2026-12-02):
# typical channels ~6, channel 35 ~7900 on the first token. Keeps an
# extreme-magnitude input in the checks. Note: PyTorch's bf16 .mean()
# accumulates in fp32, so this does not trigger swamping in torch kernels.
INPUTS = ["unit", "x100", "massive"]
MASSIVE_CHANNEL, MASSIVE_VALUE, TYPICAL_SCALE = 35, 7900.0, 6.0
MIN_IDENTICAL = 0.999  # bf16: fraction of output elements bit-identical to HF


def make_input(kind: str, shape: tuple[int, ...]) -> torch.Tensor:
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(shape, generator=gen)
    if kind == "unit":
        return x
    if kind == "x100":
        return x * 100.0
    x = x * TYPICAL_SCALE
    x[..., MASSIVE_CHANNEL] = MASSIVE_VALUE
    return x


def hf_reference(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    ref = Qwen3RMSNorm(weight.shape[0], eps=eps).to(device=x.device, dtype=x.dtype)
    with torch.no_grad():
        ref.weight.copy_(weight)
        return ref(x)


def run_case(name, shape, kind, dtype, device, config, get_weight):
    eps = config["rms_norm_eps"]
    weight = get_weight(name, dtype, device)
    x = make_input(kind, shape).to(device=device, dtype=dtype)

    out = rms_norm(x, weight, eps)
    expected = hf_reference(x, weight, eps)

    assert out.shape == x.shape
    assert out.dtype == expected.dtype
    return out, expected


@pytest.mark.parametrize("kind", INPUTS)
@pytest.mark.parametrize("name,shape", CASES)
def test_rms_norm_fp32(name, shape, kind, device, config, get_weight):
    out, expected = run_case(name, shape, kind, torch.float32, device, config, get_weight)
    torch.testing.assert_close(out, expected)


@pytest.mark.parametrize("kind", INPUTS)
@pytest.mark.parametrize("name,shape", CASES)
def test_rms_norm_bf16(name, shape, kind, device, config, get_weight):
    """Same cast points as HF (fp32 normalize, cast back, bf16 weight multiply).

    A max-diff tolerance cannot tell a missing fp32 upcast apart from a correct
    implementation (measured 2026-12-02: correct is 0-2 bf16 steps from HF,
    no-upcast is 2-3). The fraction of bit-identical elements can: correct
    >= 99.98%, no-upcast <= 94.9%. So: nearly all elements identical, and the
    rest within the default bf16 tolerance.
    """
    out, expected = run_case(name, shape, kind, torch.bfloat16, device, config, get_weight)
    identical = (out == expected).float().mean().item()
    assert identical >= MIN_IDENTICAL, f"only {identical:.2%} of elements bit-identical to HF"
    torch.testing.assert_close(out, expected)  # bf16 defaults: rtol=1.6e-2, atol=1e-5
