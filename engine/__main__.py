"""Command-line chat with the engine.

    .venv/bin/python -m engine "Why is the sky blue?"     one question, then exit
    .venv/bin/python -m engine                             interactive; weights load once
    .venv/bin/python -m engine --dtype bf16 --max-new-tokens 64 --no-stop "Hi"

Each question is a single turn (no history). Timing here is wall-clock for
convenience (the reply streams as it is generated); benchmark numbers come from the bench harness, not this.
"""

from __future__ import annotations

import argparse
import time

import torch

from engine.engine import STOP_IDS, encode_chat, load_engine
from engine.generate import stream_generate

DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}


def answer(eng: dict, text: str, max_new_tokens: int, stop: bool) -> None:
    """Print the reply as it is generated.

    Ids are decoded all together each step and only the new suffix is printed:
    decoding one id at a time can split a multi-byte character (emoji, CJK)
    across two tokens and print garbage.
    """
    tokenizer = eng["tokenizer"]
    device = eng["weights"]["embed_tokens"].device
    prompt_ids = torch.tensor(encode_chat(tokenizer, text), device=device)
    stream = stream_generate(
        prompt_ids,
        eng["weights"],
        eng["cos"],
        eng["sin"],
        eng["config"],
        max_new_tokens=max_new_tokens,
        stop_ids=STOP_IDS if stop else None,
    )
    new_ids: list[int] = []
    printed = ""
    first_token_s = None
    start = time.perf_counter()
    for token_id in stream:
        if first_token_s is None:
            first_token_s = time.perf_counter() - start
        new_ids.append(token_id)
        text_so_far = tokenizer.decode(new_ids, skip_special_tokens=stop)
        if text_so_far.endswith("\ufffd"):  # incomplete multi-byte char; wait for next id
            continue
        print(text_so_far[len(printed):], end="", flush=True)
        printed = text_so_far
    elapsed = time.perf_counter() - start
    print()
    print(f"[{len(prompt_ids)} prompt + {len(new_ids)} new tokens, {elapsed:.1f}s, "
          f"first token {first_token_s or 0:.2f}s, {len(new_ids) / elapsed:.1f} tok/s]")


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m engine", description=__doc__.splitlines()[0])
    parser.add_argument("prompt", nargs="?", help="question to ask; omit for interactive mode")
    parser.add_argument("--dtype", choices=DTYPES, default="fp32")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--no-stop", action="store_true",
                        help="ignore end-of-turn tokens and always generate --max-new-tokens")
    args = parser.parse_args()

    print(f"loading Qwen3-0.6B ({args.dtype}, mps)...", flush=True)
    eng = load_engine(DTYPES[args.dtype], torch.device("mps"))
    if args.prompt is not None:
        answer(eng, args.prompt, args.max_new_tokens, not args.no_stop)
        return

    print("type a question; empty line or Ctrl-D to quit")
    while True:
        try:
            text = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            break
        answer(eng, text, args.max_new_tokens, not args.no_stop)


if __name__ == "__main__":
    main()
