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

## Prediction: benchmark (written BEFORE running the benchmark)
| Metric | Predicted | Why |
|--------|-----------|-----|
|        |           |     |

## Result
Greedy agreement, fp32: bench/results/stage1-greedy-fp32-20261123-232720.json

| Metric | Predicted | Actual | Gap explained? |
|--------|-----------|--------|----------------|
| Prompts matching all 256 tokens | 18-20 of 20 | 20 of 20 | |
| Bucket most likely to diverge | long | none diverged; closest calls were short-4 and short-7 | |
| Top-1 vs top-2 logit gap at a divergence | ~6e-5 | no divergence; smallest margin seen was 1.3e-3 (short-4, step 107), ~20x the 6.4e-5 logit error | |

## What surprised me

## What I can now explain without notes
