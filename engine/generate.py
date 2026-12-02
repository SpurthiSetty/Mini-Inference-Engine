"""Greedy generation: prompt token ids -> new token ids, streamed or collected.

Two public functions, split the same way as MLX-LM:
    stream_generate  yields each new id as soon as it is picked (CLI, TTFT benchmark)
    generate         returns all new ids as a list, built on stream_generate

The decoding loop exists once, in _greedy_steps. Neither public function
re-implements it.

Stage 1 has no KV cache. Every step re-runs engine.model on the whole sequence
so far, so a 1024-token prompt with 256 new tokens costs forward passes over
1024, 1025, ..., 1279 tokens.
"""

from __future__ import annotations

from collections.abc import Iterator

from torch import Tensor
import torch

from engine.model import model


def stream_generate(
    prompt_ids: Tensor,
    weights: dict,
    cos: Tensor,
    sin: Tensor,
    config: dict,
    *,
    max_new_tokens: int,
    stop_ids: set[int] | None,
) -> Iterator[int]:
    """Validate the request now, then return an iterator over the new token ids.

    This is a plain function, NOT a generator: it must not contain `yield`.
    That is what makes the context check eager. A request that does not fit
    raises ValueError at this call, before any forward pass and before a
    caller could start a timer. The returned iterator does no work until its
    first next(); the prefill forward pass happens then, so TTFT measured
    from "just before first next()" to "first id received" includes prefill.

    Context limit: the RoPE table has cos.shape[0] rows (2048).

    Args: same as generate.

    Returns:
        An iterator yielding each new id as a Python int, in order, including
        the stop token if one is hit (same stopping rules as generate).

    Raises:
        ValueError: if len(prompt_ids) + max_new_tokens exceeds the RoPE table.

    """
    if len(prompt_ids) + max_new_tokens > len(cos):
        raise ValueError
    return _greedy_steps(prompt_ids, weights, cos, sin, config, max_new_tokens=max_new_tokens, stop_ids=stop_ids)


def _greedy_steps(
    prompt_ids: Tensor,
    weights: dict,
    cos: Tensor,
    sin: Tensor,
    config: dict,
    *,
    max_new_tokens: int,
    stop_ids: set[int] | None,
) -> Iterator[int]:
    """The greedy decoding loop, as a generator. Private: call stream_generate.

    Assumes the request was already validated by stream_generate; does no
    checking of its own. Each step runs model() on the whole sequence so far,
    takes the argmax of the last logits row, and yields it as a Python int.

    Stopping:
        - Always stops after `max_new_tokens` new tokens.
        - If `stop_ids` is a set, also stops right after yielding any id in
          it. The stop token IS yielded, matching HF generate.
        - If `stop_ids` is None (benchmarks), never stops early.
    """
    token_ids = prompt_ids
    for tok in range(max_new_tokens):
        llm = model(token_ids, weights, cos, sin, config) # passes ongoing accumulation of all the tokens
        next_token = torch.argmax(llm[-1]).unsqueeze(0)
        next_token_id = int(next_token) # take the id maximum value of the last row
        yield next_token_id
        if stop_ids and next_token_id in stop_ids:
            break
        token_ids = torch.concat((token_ids, next_token))


def generate(
    prompt_ids: Tensor,
    weights: dict,
    cos: Tensor,
    sin: Tensor,
    config: dict,
    *,
    max_new_tokens: int,
    stop_ids: set[int] | None,
) -> list[int]:
    """Greedily generate up to `max_new_tokens` tokens after `prompt_ids`.

    Collects stream_generate into a list. No loop and no checks of its own:
    validation and stopping come from stream_generate, so both functions
    always behave the same.

    Stopping:
        - Always stops after `max_new_tokens` new tokens.
        - If `stop_ids` is a set (normal use: {151645 <|im_end|>, 151643 <|endoftext|>}),
          also stops right after generating any id in it. The stop token IS
          included in the output, matching HF generate.
        - If `stop_ids` is None (benchmarks), never stops early: always returns
          exactly `max_new_tokens` ids.

    Args:
        prompt_ids: [prompt_len] int64 token ids on the weights' device.
        weights: output of engine.loader.load_weights.
        cos, sin: [max_seq, head_dim] tables from build_rope_table, built once at load.
        config: parsed config.json.
        max_new_tokens: upper bound on generated tokens (256 in the benchmark protocol).
        stop_ids: token ids that end generation, or None to never stop early.

    Returns:
        The new token ids only (not the prompt), as Python ints.

    Raises:
        ValueError: if len(prompt_ids) + max_new_tokens exceeds the RoPE table.
    """
    return [tok for tok in stream_generate(prompt_ids, weights, cos, sin, config, max_new_tokens=max_new_tokens, stop_ids=stop_ids)]

    

