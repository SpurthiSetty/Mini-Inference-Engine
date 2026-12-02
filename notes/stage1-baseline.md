# Stage 1: Baseline forward pass + generation loop

## Before I start
- What I think will happen (numbers, with reasoning):
- What I'm unsure about:

## Prediction: greedy agreement vs HF (written 2026-11-23, BEFORE running)
Setup: fp32, 20 prompts (bench/prompts.json) x 256 new tokens, no early stop. Engine re-runs the full sequence each step; HF uses its KV cache.

| Metric | Predicted | Why |
|--------|-----------|-----|
| Prompts matching all 256 tokens | 18-20 of 20 | |
| Bucket most likely to diverge | long | uncertainty compounds with every token generated |
| Top-1 vs top-2 logit gap at a divergence | ~6e-5 | same order as the measured logit max-abs-diff |

## Prediction: bf16 logits vs HF bf16 (written 2026-12-02, BEFORE running)
Setup: bf16 on MPS, both sides; 3 prompts from tests/test_model.py, one forward pass, logits [seq, 151936]. RMSNorm and attention already match HF's cast points (RMSNorm >= 99.98% bit-identical, attention 100% in unit tests).

| Metric | Predicted | Why |
|--------|-----------|-----|
| Logits bit-identical to HF | ~98% | errors accumulate across layers within one forward pass |
| Max-abs-diff | ~1e-3 | same accumulation; fp32 was already 6.4e-5 |
| Argmax matches at every position | yes | errors not large enough to flip the top token (hope) |

## Prediction: greedy agreement bf16 (written 2026-12-02, BEFORE running)
Setup: bf16, same 20 prompts (8 short, 6 medium, 6 long) x 256 new tokens, no early stop, vs HF bf16 eager.

| Metric | Predicted | Why |
|--------|-----------|-----|
| Prompts matching all 256 tokens | 14 of 20 (all short + medium) | long prompts diverge, short and medium match; rounding differences accumulate (matmuls, RMSNorm) |
| Bucket that diverges | long | as above |

## Prediction: benchmark (written 2026-12-02, BEFORE running the benchmark)
Setup: bf16, MPS, protocol in PROJECT.md (20 prompts, 256 tokens, 3 warmup + 10 runs, median). No KV cache.
Cost model: per token ~1,860 kernel launches (66 per layer x 28 + ~11) x ~6 us = ~11 ms fixed overhead, plus 1.2 GB weights / 275 GB/s = ~4.4 ms; ~15.4 ms per forward pass.

| Metric | Predicted | Why |
|--------|-----------|-----|
| Decode tok/s, early (short prompt) | ~65 | 1 / 15.4 ms; overhead (11 ms) dominates bytes (4.4 ms) |
| Decode late vs early (short prompt) | large slowdown | no KV cache: every step re-runs the whole sequence, arithmetic per step grows ~10x (30 -> 280 rows) and matmuls may become compute-bound |
| TTFT, short prompt (~27 tokens) | ~15 ms | one forward pass, same cost as a decode step |
| TTFT, long prompt (~1000 tokens) | ~150 ms (~10x short) | one pass with ~1000 rows per matmul; compute grows with rows |

## Result
Greedy agreement, fp32: bench/results/stage1-greedy-fp32-20261123-232720.json

| Metric | Predicted | Actual | Gap explained? |
|--------|-----------|--------|----------------|
| Prompts matching all 256 tokens | 18-20 of 20 | 20 of 20 | |
| Bucket most likely to diverge | long | none diverged; closest calls were short-4 and short-7 | |
| Top-1 vs top-2 logit gap at a divergence | ~6e-5 | no divergence; smallest margin seen was 1.3e-3 (short-4, step 107), ~20x the 6.4e-5 logit error | |

Logits bf16 vs HF bf16 (2026-12-02, scratch measurement, tests not yet enabled):

| Metric | Predicted | Actual | Gap explained? |
|--------|-----------|--------|----------------|
| Logits bit-identical to HF | ~98% | 100% on seq 5 and seq 4; 53.0% on seq 16 | |
| Max-abs-diff | ~1e-3 | 0 on seq 5/4; 0.281 on seq 16 (mean-abs 0.015; logits up to ~22.6, bf16 spacing there 0.125) | |
| Argmax matches at every position | yes | yes, 25/25 positions; seq 16 has an exact HF top-1/top-2 tie (margin 0.000) that still matched | |

Localized with bench/localize_bf16.py (RoPE device fix deliberately not applied, 2026-12-02: explained difference, not a logic error): (1) rms_norm x/sqrt vs HF x*rsqrt rounds differently on bf16 midpoints (layer 0 k_norm, 2 elements). After switching to rsqrt: 3 test prompts + 14 short/medium benchmark prompts 100% bit-identical. (2) Long prompts (~1000 tokens) still ~37% of logits differ, argmax flips at 4-9 positions each: RoPE cos/sin computed on CPU (mine) vs MPS (HF) differ in the last fp32 bit; 4 entries (positions 593, 1725) land on bf16 midpoints.

Greedy agreement, bf16: bench/results/stage1-greedy-bf16-20261202-025230.json

| Metric | Predicted | Actual | Gap explained? |
|--------|-----------|--------|----------------|
| Prompts matching all 256 tokens | 14 of 20 (all short + medium) | 1 of 20 (medium-3) | |
| Bucket that diverges | long | all buckets; first divergence at step 10-191 | |

At every divergence the top-2 margin was <= 0.5 (8 of 19 were exact ties, 0.000). At 14 of 19 divergences (all short/medium + long-2) the engine's logits are identical to HF run WITHOUT its KV cache at that step: the reference (HF generate) uses a KV cache, a different arithmetic path, and in bf16 that flips exact or near ties. The 5 other long prompts also carry the RoPE-table difference (margins 0-0.375). In fp32 the same cache-vs-no-cache difference (~1e-6) never beat the smallest margin (1.3e-3).

Perplexity, bf16 (WikiText-2 test, first 32,768 tokens, window 2048, stride 512): engine 17.2803, HF 17.2665 (+0.08%). bench/results/stage1-perplexity-bf16-20261202-024620.json

## What surprised me

## What I can now explain without notes
