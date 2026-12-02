"""Stage benchmark: TTFT, prefill tok/s, decode tok/s, memory, per PROJECT.md protocol.

    .venv/bin/python -m bench.benchmark --stage stage1 [--dtype bf16] [--thermal-note "..."]
    .venv/bin/python -m bench.benchmark --smoke          one prompt, 1 run, 16 tokens; writes nothing

Protocol (PROJECT.md, fixed): 20 prompts from bench/prompts.json, greedy,
256 new tokens, no early stop, 3 warmup + 10 measured runs per prompt,
median and p95 over measured runs, device synchronized before every timer read.

Timing of one run (definitions decided 2026-12-02):
    t0          just before the first next() on stream_generate (the call itself
                only validates; prefill runs inside the first next())
    t_i         when new token i has arrived (int() on the argmax already waits
                for the GPU; torch.mps.synchronize() is called anyway, per protocol)
    TTFT        t_1 - t0                         includes prefill
    prefill     input tokens / TTFT
    decode      (256 - 1) / (t_256 - t_1)
    early/late  decode tok/s over the first 32 and the last 32 decode steps:
                with no KV cache, step k re-runs prompt + k tokens, so late
                steps are slower; the two numbers show by how much
Memory: torch.mps.empty_cache() before each prompt's runs, then
    torch.mps.driver_allocated_memory() once after them. The caching allocator
    keeps freed blocks, so this approximates peak memory reserved by Metal
    (MPS has no peak counter in torch 2.14). Not read between steps.

Writes bench/results/<stage>-benchmark-<dtype>-<timestamp>.json (never overwrites).
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import subprocess
import time
from datetime import datetime
from pathlib import Path

import torch
import transformers

from engine.engine import MODEL_REPO, MODEL_REVISION, encode_chat, load_engine
from engine.generate import stream_generate

ROOT = Path(__file__).parent
NEW_TOKENS = 256
WARMUP, RUNS = 3, 10
EDGE_STEPS = 32  # early / late decode window
DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}


def sync_time() -> float:
    torch.mps.synchronize()
    return time.perf_counter()


def one_run(eng: dict, prompt_ids: torch.Tensor, new_tokens: int) -> list[float]:
    """Timestamps: [t0, t_1, ..., t_new_tokens]."""
    stream = stream_generate(
        prompt_ids, eng["weights"], eng["cos"], eng["sin"], eng["config"],
        max_new_tokens=new_tokens, stop_ids=None,
    )
    times = [sync_time()]
    for _ in stream:
        times.append(sync_time())
    assert len(times) == new_tokens + 1, "stop_ids=None must produce every token"
    return times


def metrics(times: list[float], input_tokens: int) -> dict:
    ttft = times[1] - times[0]
    steps = [b - a for a, b in zip(times[1:], times[2:])]  # decode step durations
    edge = min(EDGE_STEPS, len(steps))
    return {
        "ttft_s": ttft,
        "prefill_tok_s": input_tokens / ttft,
        "decode_tok_s": len(steps) / (times[-1] - times[1]),
        "decode_early_tok_s": edge / sum(steps[:edge]),
        "decode_late_tok_s": edge / sum(steps[-edge:]),
        "total_s": times[-1] - times[0],
    }


def summarize(runs: list[dict]) -> dict:
    out = {}
    for key in runs[0]:
        values = sorted(r[key] for r in runs)
        p95 = values[min(len(values) - 1, round(0.95 * (len(values) - 1)))]
        out[key] = {"median": statistics.median(values), "p95": p95}
    return out


def environment(dtype_name: str, device: torch.device) -> dict:
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "engine"], capture_output=True, text=True).stdout.strip())
    chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    return {
        "engine": "mini-infer", "git_commit": commit, "engine_dirty": dirty,
        "model": {"repo": MODEL_REPO, "revision": MODEL_REVISION},
        "versions": {"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__},
        "hardware": {"chip": chip, "device": str(device), "macos": platform.mac_ver()[0]},
        "precision": dtype_name,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", default="stage1")
    parser.add_argument("--dtype", choices=DTYPES, default="bf16")
    parser.add_argument("--thermal-note", default="", help="free text, e.g. 'plugged in, lid open, nothing else running'")
    parser.add_argument("--prompts", nargs="*", help="prompt ids to run (default: all 20)")
    parser.add_argument("--smoke", action="store_true", help="first prompt, 1 warmup + 1 run, 16 tokens, no file written")
    args = parser.parse_args()

    dtype, device = DTYPES[args.dtype], torch.device("mps")
    eng = load_engine(dtype, device)
    prompts = json.loads((ROOT / "prompts.json").read_text())["prompts"]
    if args.prompts:
        prompts = [p for p in prompts if p["id"] in args.prompts]
    warmup, runs, new_tokens = (1, 1, 16) if args.smoke else (WARMUP, RUNS, NEW_TOKENS)
    if args.smoke:
        prompts = prompts[:1]

    started = datetime.now().strftime("%Y%m%d-%H%M%S")
    results = []
    for p in prompts:
        prompt_ids = torch.tensor(encode_chat(eng["tokenizer"], p["text"]), device=device)
        torch.mps.empty_cache()
        mem_before = torch.mps.driver_allocated_memory()
        for _ in range(warmup):
            one_run(eng, prompt_ids, new_tokens)
        measured = [metrics(one_run(eng, prompt_ids, new_tokens), len(prompt_ids)) for _ in range(runs)]
        mem_after = torch.mps.driver_allocated_memory()
        s = summarize(measured)
        results.append({
            "prompt_id": p["id"], "input_tokens": len(prompt_ids), "output_tokens": new_tokens,
            "summary": s, "runs": measured,
            "memory": {"api": "torch.mps.driver_allocated_memory (after empty_cache, read after all runs)",
                       "before_bytes": mem_before, "after_bytes": mem_after},
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        })
        print(f"{p['id']:>9} in={len(prompt_ids):5d}  TTFT {s['ttft_s']['median']*1e3:8.1f} ms  "
              f"prefill {s['prefill_tok_s']['median']:7.0f} tok/s  decode {s['decode_tok_s']['median']:6.1f} tok/s "
              f"(early {s['decode_early_tok_s']['median']:5.1f}, late {s['decode_late_tok_s']['median']:5.1f})  "
              f"mem {mem_after / 2**30:5.2f} GiB", flush=True)

    if args.smoke:
        print("smoke run: nothing written")
        return
    out = ROOT / "results" / f"{args.stage}-benchmark-{args.dtype}-{started}.json"
    if out.exists():
        raise FileExistsError(out)
    out.write_text(json.dumps({
        "kind": "benchmark", **environment(args.dtype, device),
        "protocol": {"new_tokens": new_tokens, "warmup": warmup, "runs": runs, "edge_steps": EDGE_STEPS,
                     "stop_early": False, "sync": "torch.mps.synchronize before every timer read"},
        "thermal_note": args.thermal_note, "started": started, "results": results,
    }, indent=2) + "\n")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
