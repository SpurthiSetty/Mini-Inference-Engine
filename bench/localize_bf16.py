"""Find where the engine's numbers first stop being bit-identical to HF.

    .venv/bin/python bench/localize_bf16.py                       default 16-token prompt, bf16
    .venv/bin/python bench/localize_bf16.py --prompt "..." --dtype fp32

Measures only; changes nothing in engine/.

Pass 1 (coarse): run engine layers one at a time on the engine's own residual
stream and compare each layer's output with HF's (captured with forward
hooks). Only the FIRST differing layer means anything: everything after it
starts from different inputs.

Pass 2 (fine): inside that layer, feed every step the exact input HF's
module received, so a difference there is caused by that step alone, not
inherited from an earlier one. Steps: input_layernorm, q/k/v projections,
QK-norm, the whole attention block, o_proj, post_attention_layernorm, gate/up/down
projections, the whole MLP.
"""

from __future__ import annotations

import argparse

import torch
from torch import Tensor
from transformers import Qwen3ForCausalLM

from engine.attention import attention
from engine.decoder import decoder_layer
from engine.engine import MODEL_REPO, MODEL_REVISION, load_engine
from engine.mlp import mlp
from engine.rmsnorm import rms_norm

DEFAULT_PROMPT = "Large language models generate text one token at a time, so the cost of decoding"
DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}


def compare(a: Tensor, b: Tensor) -> tuple[int, float]:
    """(number of elements that are NOT bit-identical, max abs diff)."""
    a, b = a.float(), b.float()
    return int((a != b).sum()), float((a - b).abs().max())


class Capture:
    """Forward hooks that record each named module's first input and its output."""

    def __init__(self, modules: dict[str, torch.nn.Module]):
        self.inputs: dict[str, Tensor] = {}
        self.outputs: dict[str, Tensor] = {}
        self.handles = [m.register_forward_hook(self._hook(name), with_kwargs=True) for name, m in modules.items()]

    def _hook(self, name):
        def fn(module, args, kwargs, out):
            x = args[0] if args else kwargs["hidden_states"]
            self.inputs[name] = x.detach()[0]                      # drop batch dim
            self.outputs[name] = (out[0] if isinstance(out, tuple) else out).detach()[0]
        return fn

    def remove(self):
        for h in self.handles:
            h.remove()


def coarse(eng, hf, ids) -> int | None:
    layers = hf.model.layers
    cap = Capture({f"layer{i}": m for i, m in enumerate(layers)})
    with torch.no_grad():
        hf(ids[None])
    cap.remove()

    w, cfg = eng["weights"], eng["config"]
    h = w["embed_tokens"][ids]
    first_bad = None
    print(f"{'layer':>5}  {'differ':>15}  {'max-abs':>9}")
    n, mx = compare(h, cap.inputs["layer0"])
    print(f"{'embed':>5}  {n:>6}/{h.numel():<8}  {mx:9.4f}")
    for i in range(len(layers)):
        with torch.no_grad():
            h = decoder_layer(h, w["layers"][i], eng["cos"], eng["sin"], cfg)
        n, mx = compare(h, cap.outputs[f"layer{i}"])
        print(f"{i:>5}  {n:>6}/{h.numel():<8}  {mx:9.4f}")
        if first_bad is None and n > 0:
            first_bad = i
    return first_bad


def fine(eng, hf, ids, i: int) -> None:
    hl = hf.model.layers[i]
    a = hl.self_attn
    names = {
        "input_layernorm": hl.input_layernorm,
        "q_proj": a.q_proj, "k_proj": a.k_proj, "v_proj": a.v_proj,
        "q_norm": a.q_norm, "k_norm": a.k_norm,
        "self_attn": a, "o_proj": a.o_proj,
        "post_attention_layernorm": hl.post_attention_layernorm,
        "gate_proj": hl.mlp.gate_proj, "up_proj": hl.mlp.up_proj, "down_proj": hl.mlp.down_proj,
        "mlp": hl.mlp,
    }
    cap = Capture(names)
    with torch.no_grad():
        hf(ids[None])
    cap.remove()

    L, cfg, eps = eng["weights"]["layers"][i], eng["config"], eng["config"]["rms_norm_eps"]
    x = cap.inputs
    with torch.no_grad():
        mine = {
            "input_layernorm": rms_norm(x["input_layernorm"], L["input_layernorm"], eps),
            "q_proj": x["q_proj"] @ L["self_attn.q_proj"].T,
            "k_proj": x["k_proj"] @ L["self_attn.k_proj"].T,
            "v_proj": x["v_proj"] @ L["self_attn.v_proj"].T,
            "q_norm": rms_norm(x["q_norm"], L["self_attn.q_norm"], eps),
            "k_norm": rms_norm(x["k_norm"], L["self_attn.k_norm"], eps),
            "self_attn": attention(
                x["self_attn"],
                q_proj=L["self_attn.q_proj"], k_proj=L["self_attn.k_proj"],
                v_proj=L["self_attn.v_proj"], o_proj=L["self_attn.o_proj"],
                q_norm_w=L["self_attn.q_norm"], k_norm_w=L["self_attn.k_norm"],
                eps=eps, cos=eng["cos"], sin=eng["sin"], head_dim=cfg["head_dim"],
                num_heads=cfg["num_attention_heads"], num_kv_heads=cfg["num_key_value_heads"],
            ),
            "o_proj": x["o_proj"] @ L["self_attn.o_proj"].T,
            "post_attention_layernorm": rms_norm(x["post_attention_layernorm"], L["post_attention_layernorm"], eps),
            "gate_proj": x["gate_proj"] @ L["mlp.gate_proj"].T,
            "up_proj": x["up_proj"] @ L["mlp.up_proj"].T,
            "down_proj": x["down_proj"] @ L["mlp.down_proj"].T,
            "mlp": mlp(x["mlp"], gate_proj=L["mlp.gate_proj"], up_proj=L["mlp.up_proj"], down_proj=L["mlp.down_proj"]),
        }
    print(f"\nlayer {i}, each step fed HF's exact input:")
    print(f"{'step':>25}  {'shape':>14}  {'differ':>15}  {'max-abs':>9}")
    for name in names:
        n, mx = compare(mine[name], cap.outputs[name])
        print(f"{name:>25}  {str(tuple(mine[name].shape)):>14}  {n:>6}/{mine[name].numel():<8}  {mx:9.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--dtype", choices=DTYPES, default="bf16")
    parser.add_argument("--layer", type=int, help="run the fine pass on this layer instead of the first differing one")
    args = parser.parse_args()

    dtype, device = DTYPES[args.dtype], torch.device("mps")
    eng = load_engine(dtype, device)
    hf = Qwen3ForCausalLM.from_pretrained(
        MODEL_REPO, revision=MODEL_REVISION, dtype=dtype, attn_implementation="eager"
    ).to(device).eval()
    ids = torch.tensor(eng["tokenizer"](args.prompt)["input_ids"], device=device)
    print(f"{args.dtype}, seq {len(ids)}: {args.prompt!r}\n")

    first_bad = coarse(eng, hf, ids)
    layer = args.layer if args.layer is not None else first_bad
    if layer is None:
        print("\nall layers bit-identical")
        return
    fine(eng, hf, ids, layer)


if __name__ == "__main__":
    main()
