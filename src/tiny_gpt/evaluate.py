"""Three questions: does it predict unseen text, does it copy, and is it fast enough?"""

import json
import math
import sys
import time

import numpy as np
import torch

from .config import BUNDLE, REPORTS, load_config
from .data import load_tokens
from .generate import generate, load_bundle
from .model import GPT

PROMPTS = [
    "Once upon a time, there was a little girl named Lily.",
    "Tom had a red ball.",
    "The dragon was sad because",
    "One day, a small bird found a key.",
    'Sara said, "I am not afraid of the dark!"',
]
SAMPLES_PER_PROMPT = 10
COPY_LENGTH = 20  # tokens in a row that count as copied
REAL_STORIES = 1000  # unseen stories the copied share is compared with
CPU_THREADS = 2  # the same as the server


@torch.inference_mode()
def full_loss(model: GPT, tokens: np.ndarray, device: str, batch: int = 32) -> float:
    """Average loss over the whole test file, in windows that do not overlap."""
    context = model.cfg.context
    windows = (len(tokens) - 1) // context
    total = 0.0
    for first in range(0, windows, batch):
        starts = [w * context for w in range(first, min(first + batch, windows))]
        rows = np.stack([tokens[s : s + context + 1] for s in starts]).astype(np.int64)
        ids = torch.from_numpy(rows).to(device)
        total += model.loss(ids[:, :-1], ids[:, 1:]).item() * len(starts)
    return total / windows


def bigram_loss(train: np.ndarray, test: np.ndarray, vocab: int) -> float:
    """The score of a model that only looks at one previous token. The GPT must beat it."""
    pairs = train[:-1].astype(np.int64) * vocab + train[1:]
    counts = np.bincount(pairs, minlength=vocab * vocab).reshape(vocab, vocab) + 0.01
    chances = counts / counts.sum(axis=1, keepdims=True)
    return float(-np.log(chances[test[:-1], test[1:]]).mean())


def _rolling_hashes(tokens: np.ndarray, length: int) -> np.ndarray:
    """One 64-bit number for every run of `length` tokens."""
    total = np.zeros(max(0, len(tokens) - length + 1), dtype=np.uint64)
    for i in range(length):
        total = total * np.uint64(1_000_003) + tokens[i : i + len(total)].astype(np.uint64) + 1
    return total


def copied_share(samples: list[list[int]], train: np.ndarray, length: int) -> float:
    """Share of `length`-token runs in the samples that also appear in the training data."""
    runs = np.concatenate([_rolling_hashes(np.array(s, dtype=np.uint16), length) for s in samples])
    wanted = np.unique(runs)
    found = np.zeros(len(wanted), dtype=bool)
    step = 10_000_000
    for start in range(0, len(train), step):
        seen = _rolling_hashes(np.asarray(train[start : start + step + length - 1]), length)
        found |= np.isin(wanted, seen)
    return float(np.isin(runs, wanted[found]).mean())


def first_stories(tokens: np.ndarray, end_id: int, count: int) -> list[list[int]]:
    """The first `count` stories, without their end markers."""
    ends = np.flatnonzero(tokens == end_id)[:count]
    starts = [0, *(ends[:-1] + 1)]
    return [tokens[s:e].tolist() for s, e in zip(starts, ends, strict=True)]


def main() -> None:
    config = load_config()
    train, test = load_tokens("train"), load_tokens("test")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model, tokenizer, version = load_bundle(BUNDLE, device)
    test_loss = full_loss(model, test, device)

    model.to("cpu")  # the server runs on CPU, so measure speed there
    torch.set_num_threads(CPU_THREADS)
    samples, first_token, speeds = [], [], []
    for p, prompt in enumerate(PROMPTS):
        ids = tokenizer.encode(prompt)
        for s in range(SAMPLES_PER_PROMPT):
            start = time.perf_counter()
            out, stamps = [], []
            for token in generate(model, ids, tokenizer.end_id, 200, seed=100 * p + s):
                out.append(token)
                stamps.append(time.perf_counter())
            samples.append(out)
            first_token.append((stamps[0] - start) * 1000)
            speeds.append((len(out) - 1) / (stamps[-1] - stamps[0]))

    real = first_stories(test, tokenizer.end_id, REAL_STORIES)
    metrics = {
        "model_version": version,
        "parameters": model.parameter_count(),
        "test_loss": test_loss,
        "test_perplexity": math.exp(test_loss),
        "bigram_loss": bigram_loss(train, test, tokenizer.vocab_size),
        "copied_share": copied_share(
            [s for s in samples if len(s) >= COPY_LENGTH], train, COPY_LENGTH
        ),
        "copied_share_of_real_stories": copied_share(
            [s for s in real if len(s) >= COPY_LENGTH], train, COPY_LENGTH
        ),
        "cpu_tokens_per_second_p50": float(np.percentile(speeds, 50)),
        "cpu_first_token_ms_p50": float(np.percentile(first_token, 50)),
    }
    metrics = {k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()}
    (REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    texts = [
        f"## {p}\n\n{p}{tokenizer.decode(samples[i * SAMPLES_PER_PROMPT])}\n"
        for i, p in enumerate(PROMPTS)
    ]
    header = "# Samples\n\nThe first sample for each prompt, not hand-picked.\n\n"
    (REPORTS / "samples.md").write_text(header + "\n".join(texts))
    print(json.dumps(metrics, indent=2))

    gates = config["gates"]
    if test_loss > gates["max_test_loss"] or metrics["copied_share"] > gates["max_copied_share"]:
        sys.exit("quality gates failed")
    print("all quality gates passed")


if __name__ == "__main__":
    main()
