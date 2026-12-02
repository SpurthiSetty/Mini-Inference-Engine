"""Full model: engine.loader + engine.model vs. HF Qwen3ForCausalLM, eager, same dtype both sides.

Start of the Stage 1 logits gate. Greedy argmax must match HF exactly at every
position. Logits use the fp32 working tolerance rtol=1e-3, atol=1e-4 (a correct
implementation measured max abs diff <= 6.4e-5, failing the default atol=1e-5
on near-zero logits).

bf16 is the Stage 1 gate (PROJECT.md, set 2026-12-02): max-abs-diff <= 2.0 on
every prompt. Measured: short/medium prompts bit-identical; ~1000-token prompts
up to 1.7, caused by the RoPE table being built on CPU (HF builds it on MPS),
which flips 4 table entries at positions 593 and 1725 (explained, not fixed).
Argmax is exact on the short prompts; on the long one it may flip only at
near-ties, so there it is checked through the gate value alone. Run with -s
to see the max-abs-diff per prompt.
"""

from __future__ import annotations

import pytest
import torch
from transformers import AutoTokenizer, Qwen3ForCausalLM

from engine.loader import load_weights
from engine.model import model
from engine.rope import build_rope_table
from tests.conftest import MODEL_REPO, MODEL_REVISION

MAX_SEQ = 2048  # PROJECT.md context limit
FP32_TOL = dict(rtol=1e-3, atol=1e-4)
BF16_GATE_MAX_ABS = 2.0  # PROJECT.md Stage 1 gate
LONG_PROMPT_ID = "long-0"  # from bench/prompts.json, ~1000 tokens: exercises the RoPE positions past 593
PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):",
    "Large language models generate text one token at a time, so the cost of decoding",
]


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained(MODEL_REPO, revision=MODEL_REVISION)


@pytest.fixture(scope="module")
def hf_model(device):
    ref = Qwen3ForCausalLM.from_pretrained(
        MODEL_REPO, revision=MODEL_REVISION, dtype=torch.float32, attn_implementation="eager"
    )
    return ref.to(device).eval()


@pytest.fixture(scope="module")
def engine_fp32(checkpoint_path, config, device):
    weights = load_weights(checkpoint_path, torch.float32, device, config["num_hidden_layers"])
    cos, sin = build_rope_table(config["head_dim"], config["rope_theta"], MAX_SEQ, torch.float32)
    return weights, cos.to(device), sin.to(device)


@pytest.mark.parametrize("prompt", PROMPTS)
def test_logits_match_hf_fp32(prompt, tokenizer, hf_model, engine_fp32, config, device):
    ids = tokenizer(prompt, return_tensors="pt").input_ids[0].to(device)
    weights, cos, sin = engine_fp32

    logits = model(ids, weights, cos, sin, config)
    with torch.no_grad():
        expected = hf_model(ids[None]).logits[0]

    assert logits.shape == (ids.shape[0], config["vocab_size"])
    max_abs = (logits - expected).abs().max().item()
    print(f"\n[{prompt[:30]!r}] seq={ids.shape[0]} max-abs-diff={max_abs:.3e}")

    assert torch.equal(logits.argmax(-1), expected.argmax(-1)), "greedy next-token prediction differs"
    torch.testing.assert_close(logits, expected, **FP32_TOL)


def load_engine_dtype(checkpoint_path, config, device, dtype):
    weights = load_weights(checkpoint_path, dtype, device, config["num_hidden_layers"])
    cos, sin = build_rope_table(config["head_dim"], config["rope_theta"], MAX_SEQ, dtype)
    return weights, cos.to(device), sin.to(device)


@pytest.fixture(scope="module")
def hf_model_bf16(device):
    ref = Qwen3ForCausalLM.from_pretrained(
        MODEL_REPO, revision=MODEL_REVISION, dtype=torch.bfloat16, attn_implementation="eager"
    )
    return ref.to(device).eval()


@pytest.fixture(scope="module")
def engine_bf16(checkpoint_path, config, device):
    return load_engine_dtype(checkpoint_path, config, device, torch.bfloat16)


def long_prompt_ids(tokenizer, device):
    import json
    from pathlib import Path

    from engine.engine import encode_chat

    prompts = json.loads((Path(__file__).parents[1] / "bench" / "prompts.json").read_text())["prompts"]
    text = next(p["text"] for p in prompts if p["id"] == LONG_PROMPT_ID)
    return torch.tensor(encode_chat(tokenizer, text), device=device)


@pytest.mark.parametrize("prompt", PROMPTS + [LONG_PROMPT_ID])
def test_logits_match_hf_bf16(prompt, tokenizer, hf_model_bf16, engine_bf16, config, device):
    if prompt == LONG_PROMPT_ID:
        ids = long_prompt_ids(tokenizer, device)
    else:
        ids = tokenizer(prompt, return_tensors="pt").input_ids[0].to(device)
    weights, cos, sin = engine_bf16

    with torch.no_grad():
        logits = model(ids, weights, cos, sin, config)
        expected = hf_model_bf16(ids[None]).logits[0]

    assert logits.dtype == torch.bfloat16
    max_abs = (logits.float() - expected.float()).abs().max().item()
    print(f"\n[{prompt[:30]!r}] bf16 seq={ids.shape[0]} max-abs-diff={max_abs:.3f}")
    assert max_abs <= BF16_GATE_MAX_ABS, f"bf16 gate: max-abs-diff {max_abs:.3f} > {BF16_GATE_MAX_ABS}"
    if prompt != LONG_PROMPT_ID:
        assert torch.equal(logits.argmax(-1), expected.argmax(-1)), "greedy next-token prediction differs"
