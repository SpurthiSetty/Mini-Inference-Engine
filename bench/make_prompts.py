"""Build bench/prompts.json: the fixed 20-prompt benchmark set (PROJECT.md).

    8 short   ~32 input tokens    hand-written questions
    6 medium  ~256 input tokens   instruction + WikiText-2 validation passage
    6 long    ~1024 input tokens  instruction + WikiText-2 validation passage

Token counts are measured after the chat template (thinking off), i.e. exactly
what engine.generate receives. Passages come from the validation split so the
test split stays unseen for the perplexity eval. Passages are cut at sentence
boundaries, so lengths land slightly under the target.

Run once; the output is committed and must not change between stages:

    .venv/bin/python -m bench.make_prompts
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

from engine.engine import MODEL_REPO, MODEL_REVISION, encode_chat

WIKITEXT_REPO = "Salesforce/wikitext"
WIKITEXT_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
WIKITEXT_FILE = "wikitext-2-raw-v1/validation-00000-of-00001.parquet"
OUT = Path(__file__).parent / "prompts.json"

SHORT = [
    "What is the difference between weather and climate? Answer in a short paragraph.",
    "Give me three tips for getting better sleep, with one sentence for each tip.",
    "Explain what a prime number is and list the first five prime numbers.",
    "Write a short, friendly email inviting a coworker to lunch on Friday.",
    "Why do leaves change color in the fall? Explain it simply.",
    "Write a Python function that returns the largest number in a list.",
    "What are the main causes of ocean tides? Keep the answer brief.",
    "Describe how to make a cup of tea, step by step, in plain language.",
]
INSTRUCTIONS = [
    "Summarize the following article in a few sentences.",
    "Read the passage below and list its main points.",
    "Explain the following text to someone who has never heard of the subject.",
    "Write three questions a student could answer using this passage.",
    "What is the most surprising fact in the following text? Explain why.",
    "Rewrite the main idea of this passage in simple language.",
]
TARGETS = {"medium": 256, "long": 1024}


def detokenize(text: str) -> str:
    """Undo WikiText's spacing around punctuation (' , ' -> ', ', ' @-@ ' -> '-')."""
    text = re.sub(r" @(.)@ ", r"\1", text)
    text = re.sub(r" ([,.;:!?)\]}%])", r"\1", text)
    text = re.sub(r"([(\[{$]) ", r"\1", text)
    text = re.sub(r" (n't|'s|'re|'ve|'m|'ll|'d)\b", r"\1", text)
    text = re.sub(r'" (.*?) "', r'"\1"', text)
    return text.strip()


def load_articles() -> list[tuple[str, list[str]]]:
    """[(title, sentences)] in file order. Section headings are dropped."""
    path = hf_hub_download(WIKITEXT_REPO, WIKITEXT_FILE, repo_type="dataset", revision=WIKITEXT_REVISION)
    articles: list[tuple[str, list[str]]] = []
    for line in pq.read_table(path).column("text").to_pylist():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("= ") and not stripped.startswith("= = "):
            articles.append((detokenize(stripped.strip("= ")), []))
        elif not stripped.startswith("= = ") and articles:
            sentences = re.split(r"(?<=[.!?]) ", detokenize(stripped))
            articles[-1][1].extend(sentences)
    return articles


def fit_passage(tokenizer, instruction: str, sentences: list[str], target: int) -> tuple[str, int] | None:
    """Longest sentence prefix whose full chat-templated prompt stays <= target tokens."""
    best = None
    for n in range(1, len(sentences) + 1):
        text = f"{instruction}\n\n{' '.join(sentences[:n])}"
        n_tokens = len(encode_chat(tokenizer, text))
        if n_tokens > target:
            break
        best = (text, n_tokens)
    if best is None or best[1] < 0.9 * target:
        return None  # article too short to reach ~target
    return best


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_REPO, revision=MODEL_REVISION)
    prompts = [
        {"id": f"short-{i}", "bucket": "short", "source": "hand-written", "text": text,
         "input_tokens": len(encode_chat(tokenizer, text))}
        for i, text in enumerate(SHORT)
    ]
    articles = iter(load_articles())
    for bucket, target in TARGETS.items():
        for i, instruction in enumerate(INSTRUCTIONS):
            for title, sentences in articles:
                fitted = fit_passage(tokenizer, instruction, sentences, target)
                if fitted is not None:
                    break
            else:
                raise RuntimeError(f"ran out of articles for {bucket}")
            text, n_tokens = fitted
            prompts.append({"id": f"{bucket}-{i}", "bucket": bucket, "source": f"wikitext-2 validation: {title}",
                            "text": text, "input_tokens": n_tokens})

    meta = {
        "description": "Stage-independent benchmark prompts (PROJECT.md). Generated by bench/make_prompts.py; do not edit.",
        "input_tokens": "after the chat template with enable_thinking=False",
        "model": {"repo": MODEL_REPO, "revision": MODEL_REVISION},
        "wikitext": {"repo": WIKITEXT_REPO, "revision": WIKITEXT_REVISION, "file": WIKITEXT_FILE},
    }
    OUT.write_text(json.dumps({"meta": meta, "prompts": prompts}, indent=2, ensure_ascii=False) + "\n")
    for p in prompts:
        print(f"{p['id']:>9}  {p['input_tokens']:>5}  {p['source']}")


if __name__ == "__main__":
    main()
