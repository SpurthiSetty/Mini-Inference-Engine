"""Stage 1 gate, part 2: greedy outputs of engine.generate vs. HF generate on bench/prompts.json.

For each prompt: 256 greedy tokens from both, no early stop. Records the first
divergence (if any) with both models' top-2 logits on the shared prefix there,
and the smallest top-1/top-2 margin HF saw over all steps (how close the prompt
came to flipping). Writes bench/results/stage1-greedy-<dtype>-<timestamp>.json.

    .venv/bin/python -m bench.greedy_agreement [--dtype fp32|bf16] [--new-tokens 256]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from datetime import datetime
from pathlib import Path

import torch
from transformers import Qwen3ForCausalLM

from engine.engine import MODEL_REPO, MODEL_REVISION, encode_chat, load_engine
from engine.generate import generate
from engine.model import model

DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}
ROOT = Path(__file__).parent
PAD_ID = 151643


def top2(logits_row: torch.Tensor) -> dict:
    vals, ids = logits_row.float().topk(2)
    return {"ids": ids.tolist(), "logits": vals.tolist(), "margin": (vals[0] - vals[1]).item()}


def hf_greedy(hf_model, prompt_ids: torch.Tensor, n: int) -> tuple[list[int], list[float]]:
    with torch.no_grad():
        out = hf_model.generate(
            prompt_ids[None], do_sample=False, max_new_tokens=n, pad_token_id=PAD_ID,
            output_scores=True, return_dict_in_generate=True,
        )
    ids = out.sequences[0, prompt_ids.shape[0]:].tolist()
    margins = [top2(s[0])["margin"] for s in out.scores]
    return ids, margins


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dtype", choices=DTYPES, default="fp32")
    parser.add_argument("--new-tokens", type=int, default=256)
    args = parser.parse_args()
    dtype, device = DTYPES[args.dtype], torch.device("mps")

    eng = load_engine(dtype, device)
    hf_model = Qwen3ForCausalLM.from_pretrained(
        MODEL_REPO, revision=MODEL_REVISION, dtype=dtype, attn_implementation="eager"
    ).to(device).eval()
    hf_model.generation_config.eos_token_id = None  # never stop early (see tests/test_generate.py)

    prompts = json.loads((ROOT / "prompts.json").read_text())["prompts"]
    results = []
    for p in prompts:
        prompt_ids = torch.tensor(encode_chat(eng["tokenizer"], p["text"]), device=device)

        t0 = time.perf_counter()
        ours = generate(prompt_ids, eng["weights"], eng["cos"], eng["sin"], eng["config"],
                        max_new_tokens=args.new_tokens, stop_ids=None)
        t_engine = time.perf_counter() - t0
        theirs, hf_margins = hf_greedy(hf_model, prompt_ids, args.new_tokens)

        first = next((i for i, (a, b) in enumerate(zip(ours, theirs)) if a != b), None)
        row = {
            "id": p["id"], "bucket": p["bucket"], "input_tokens": len(prompt_ids),
            "match": first is None, "first_divergence": first,
            "hf_min_margin": min(hf_margins), "hf_min_margin_step": hf_margins.index(min(hf_margins)),
            "engine_seconds": round(t_engine, 2),
        }
        if first is not None:
            prefix = torch.cat([prompt_ids, torch.tensor(ours[:first], device=device)])
            with torch.no_grad():
                hf_logits = hf_model(prefix[None]).logits[0, -1]
            engine_logits = model(prefix, eng["weights"], eng["cos"], eng["sin"], eng["config"])[-1]
            row["at_divergence"] = {
                "engine_token": ours[first], "hf_token": theirs[first],
                "engine_top2": top2(engine_logits), "hf_top2_no_cache": top2(hf_logits),
                "hf_margin_with_cache": hf_margins[first],
                "engine_text": eng["tokenizer"].decode(ours[first:first + 8]),
                "hf_text": eng["tokenizer"].decode(theirs[first:first + 8]),
            }
        results.append(row)
        status = "match" if first is None else f"diverge@{first}"
        print(f"{p['id']:>9}  {status:<12} min_margin={row['hf_min_margin']:.3e}  engine {t_engine:.1f}s", flush=True)

    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = ROOT / "results" / f"stage1-greedy-{args.dtype}-{stamp}.json"
    out.write_text(json.dumps({
        "kind": "greedy_agreement", "git_commit": commit, "model": {"repo": MODEL_REPO, "revision": MODEL_REVISION},
        "dtype": args.dtype, "device": str(device), "new_tokens": args.new_tokens,
        "torch": torch.__version__, "timestamp": stamp,
        "summary": {"prompts": len(results), "matching": sum(r["match"] for r in results)},
        "results": results,
    }, indent=2) + "\n")
    print(f"{sum(r['match'] for r in results)}/{len(results)} match -> {out}")


if __name__ == "__main__":
    main()
