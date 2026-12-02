"""Stage 1 quality baseline: perplexity on a fixed WikiText-2 test slice.

    .venv/bin/python -m bench.perplexity [--dtype bf16|fp32] [--no-hf]

Settings (learner, 2026-12-02; fixed so Stage 3 int8 compares against the same thing):
    text      WikiText-2 raw test split, rows joined with "\\n\\n" (HF convention),
              tokenized with the plain tokenizer (no chat template)
    slice     first 32,768 tokens
    window    2048 tokens (max context)
    stride    512: each window moves 512 tokens and scores only tokens not
              scored before, so every scored token after the first window
              sees >= 1536 tokens of context

perplexity = exp(total negative log-likelihood / number of scored tokens).
Log-softmax is taken in fp32 on the scored rows (bf16 logits are only stored
in bf16; the loss math is not). The same windows are run through HF eager in
the same dtype as a sanity check (--no-hf skips it).

Writes bench/results/stage1-perplexity-<dtype>-<timestamp>.json.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from datetime import datetime
from pathlib import Path

import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from transformers import Qwen3ForCausalLM

from engine.engine import MODEL_REPO, MODEL_REVISION, load_engine
from engine.model import model

ROOT = Path(__file__).parent
WIKITEXT_REPO = "Salesforce/wikitext"
WIKITEXT_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"  # same pin as bench/make_prompts.py
WIKITEXT_FILE = "wikitext-2-raw-v1/test-00000-of-00001.parquet"
NUM_TOKENS = 32_768
WINDOW = 2048
STRIDE = 512
DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}


def load_slice(tokenizer) -> torch.Tensor:
    path = hf_hub_download(WIKITEXT_REPO, WIKITEXT_FILE, repo_type="dataset", revision=WIKITEXT_REVISION)
    text = "\n\n".join(pq.read_table(path).column("text").to_pylist())
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if len(ids) < NUM_TOKENS:
        raise ValueError(f"test split has only {len(ids)} tokens")
    return torch.tensor(ids[:NUM_TOKENS])


def windows(n: int) -> list[tuple[int, int, int]]:
    """(begin, end, first_scored) per window; first_scored is an index into the slice.

    Position t's logits predict token t+1. A window [begin, end) scores the
    targets first_scored..end-1, each exactly once across all windows.
    """
    out, scored_until = [], 1  # token 0 has no prediction
    for begin in range(0, n, STRIDE):
        end = min(begin + WINDOW, n)
        if end <= scored_until:
            continue
        out.append((begin, end, max(scored_until, begin + 1)))
        scored_until = end
        if end == n:
            break
    return out


def nll(logits: torch.Tensor, ids: torch.Tensor, begin: int, first_scored: int) -> float:
    """Summed negative log-likelihood of targets first_scored..end-1 in this window."""
    rows = logits[first_scored - 1 - begin:-1].float()  # predictions for those targets
    targets = ids[first_scored:begin + logits.shape[0]].to(rows.device)
    return float(-torch.log_softmax(rows, dim=-1).gather(1, targets[:, None]).sum())


def run(forward, ids: torch.Tensor, device) -> tuple[float, int, float]:
    total, count = 0.0, 0
    start = time.perf_counter()
    for begin, end, first_scored in windows(len(ids)):
        with torch.no_grad():
            logits = forward(ids[begin:end].to(device))
        total += nll(logits, ids, begin, first_scored)
        count += end - first_scored
    return math.exp(total / count), count, time.perf_counter() - start


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dtype", choices=DTYPES, default="bf16")
    parser.add_argument("--no-hf", action="store_true", help="skip the HF reference run")
    args = parser.parse_args()
    dtype, device = DTYPES[args.dtype], torch.device("mps")

    eng = load_engine(dtype, device)
    ids = load_slice(eng["tokenizer"])
    n_windows = len(windows(len(ids)))
    print(f"{args.dtype}: {len(ids)} tokens, {n_windows} windows of {WINDOW}, stride {STRIDE}", flush=True)

    ppl, count, secs = run(lambda x: model(x, eng["weights"], eng["cos"], eng["sin"], eng["config"]), ids, device)
    print(f"engine  perplexity {ppl:.4f}  ({count} scored tokens, {secs:.1f}s)", flush=True)

    hf_result = None
    if not args.no_hf:
        hf = Qwen3ForCausalLM.from_pretrained(
            MODEL_REPO, revision=MODEL_REVISION, dtype=dtype, attn_implementation="eager"
        ).to(device).eval()
        hf_ppl, _, hf_secs = run(lambda x: hf(x[None]).logits[0], ids, device)
        hf_result = {"perplexity": hf_ppl, "seconds": hf_secs}
        print(f"HF      perplexity {hf_ppl:.4f}  ({hf_secs:.1f}s)  diff {ppl - hf_ppl:+.4f}")

    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = ROOT / "results" / f"stage1-perplexity-{args.dtype}-{stamp}.json"
    out.write_text(json.dumps({
        "kind": "perplexity", "git_commit": commit, "model": {"repo": MODEL_REPO, "revision": MODEL_REVISION},
        "dataset": {"repo": WIKITEXT_REPO, "revision": WIKITEXT_REVISION, "file": WIKITEXT_FILE},
        "dtype": args.dtype, "device": str(device), "torch": torch.__version__, "timestamp": stamp,
        "settings": {"num_tokens": NUM_TOKENS, "window": WINDOW, "stride": STRIDE, "windows": n_windows},
        "engine": {"perplexity": ppl, "scored_tokens": count, "seconds": secs},
        "hf": hf_result,
    }, indent=2) + "\n")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
