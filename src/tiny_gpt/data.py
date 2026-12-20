"""Download stories, train the tokenizer, and write all tokens to flat files on disk."""

from collections.abc import Iterable, Iterator
from functools import partial
from itertools import islice
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from .config import DATA, load_config
from .tokenizer import Tokenizer


def clean(text: str) -> str | None:
    """Tidy one story. Returns None for stories that are empty or wrongly encoded."""
    text = "\n".join(line.strip() for line in text.splitlines() if line.strip())
    text = text.translate(str.maketrans({"“": '"', "”": '"', "’": "'", "‘": "'"}))
    broken = any(mark in text for mark in ("â€", "\ufffd", "Ã"))
    return None if broken or len(text) < 50 else text


def read_stories(config: dict, file_key: str) -> Iterator[str]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    data = config["data"]
    path = hf_hub_download(
        data["repo"], data[file_key], repo_type="dataset", revision=data["revision"]
    )
    for batch in pq.ParquetFile(path).iter_batches(columns=["text"]):
        for text in batch.column(0).to_pylist():
            if story := clean(text):
                yield story


def unique(stories: Iterable[str], seen: set[int]) -> Iterator[str]:
    """Skip repeats, including held-out stories that would leak into training."""
    for story in stories:
        if (key := hash(story)) not in seen:
            seen.add(key)
            yield story


def _encode(tokenizer: Tokenizer, story: str) -> np.ndarray:
    return np.array([*tokenizer.encode(story), tokenizer.end_id], dtype=np.uint16)


def write_tokens(stories: Iterable[str], tokenizer: Tokenizer, path: Path) -> int:
    total = 0
    with Pool() as pool, path.open("wb") as out:
        for ids in pool.imap(partial(_encode, tokenizer), stories, chunksize=512):
            ids.tofile(out)
            total += len(ids)
    return total


def get_batch(tokens: np.ndarray, size: int, context: int, rng: np.random.Generator):
    """Random windows of text. The target is the same window moved one token ahead."""
    starts = rng.integers(0, len(tokens) - context, size=size)
    rows = np.stack([tokens[s : s + context + 1] for s in starts]).astype(np.int64)
    batch = torch.from_numpy(rows)
    return batch[:, :-1], batch[:, 1:]


def load_tokens(name: str) -> np.ndarray:
    return np.memmap(DATA / f"{name}.bin", dtype=np.uint16, mode="r")


def main() -> None:
    config = load_config()
    DATA.mkdir(exist_ok=True)

    sample = islice(read_stories(config, "train_file"), config["data"]["tokenizer_stories"])
    tokenizer = Tokenizer.train(sample, config["model"]["vocab_size"])
    tokenizer.save(DATA / "tokenizer.json")
    print(f"tokenizer: {tokenizer.vocab_size} tokens")

    # Held-out stories go first, so training skips any story that is also in them. Half pick
    # the best checkpoint (val); the other half give the reported score (test).
    seen: set[int] = set()
    held_out = list(unique(read_stories(config, "val_file"), seen))
    splits = {
        "val": held_out[::2],
        "test": held_out[1::2],
        "train": unique(read_stories(config, "train_file"), seen),
    }
    for name, stories in splits.items():
        count = write_tokens(stories, tokenizer, DATA / f"{name}.bin")
        print(f"{name}: {count:,} tokens")


if __name__ == "__main__":
    main()
