"""Byte-pair encoding from scratch.

Start with 256 tokens, one per byte, so any text can be encoded. Then repeatedly join the
most common neighbouring pair into a new token, until the vocabulary is full.
"""

import itertools
import json
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path

import regex

# Merges never cross these pieces: a word with its leading space, digits, or punctuation.
_PIECES = regex.compile(r" ?\p{L}+| ?\p{N}| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+|'\p{L}+")

Pair = tuple[int, int]


def merge(ids: list[int], pair: Pair, new_id: int) -> list[int]:
    """Replace every occurrence of `pair` with `new_id`, left to right."""
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class Tokenizer:
    def __init__(self, merges: list[Pair]):
        self.merges = merges
        self._rank = {tuple(pair): 256 + i for i, pair in enumerate(merges)}
        self._bytes = [bytes([i]) for i in range(256)]
        for a, b in merges:
            self._bytes.append(self._bytes[a] + self._bytes[b])
        self.end_id = len(self._bytes)  # marks the end of a story; never produced from text
        self.vocab_size = self.end_id + 1
        self._cache: dict[str, list[int]] = {}

    @classmethod
    def train(cls, texts: Iterable[str], vocab_size: int) -> "Tokenizer":
        words = Counter(piece for text in texts for piece in _PIECES.findall(text))
        ids = [list(word.encode()) for word in words]
        counts = list(words.values())

        # Remember where each pair occurs, so a merge only touches the words it changes.
        pairs: Counter[Pair] = Counter()
        where: defaultdict[Pair, set[int]] = defaultdict(set)
        for w, word in enumerate(ids):
            for pair in itertools.pairwise(word):
                pairs[pair] += counts[w]
                where[pair].add(w)

        merges: list[Pair] = []
        while len(merges) < vocab_size - 257 and pairs:
            best = max(pairs, key=lambda p: (pairs[p], p))  # ties broken the same way each run
            if pairs[best] < 2:
                break
            new_id = 256 + len(merges)
            merges.append(best)
            for w in where.pop(best):
                for pair in zip(ids[w], ids[w][1:], strict=False):
                    pairs[pair] -= counts[w]
                    if pairs[pair] <= 0:
                        del pairs[pair]
                ids[w] = merge(ids[w], best, new_id)
                for pair in zip(ids[w], ids[w][1:], strict=False):
                    pairs[pair] += counts[w]
                    where[pair].add(w)
        return cls(merges)

    def encode(self, text: str) -> list[int]:
        return [i for piece in _PIECES.findall(text) for i in self._encode_piece(piece)]

    def _encode_piece(self, piece: str) -> list[int]:
        if piece in self._cache:
            return self._cache[piece]
        ids = list(piece.encode())
        while len(ids) > 1:
            # Apply merges in the order they were learned.
            pair = min(itertools.pairwise(ids), key=lambda p: self._rank.get(p, float("inf")))
            if pair not in self._rank:
                break
            ids = merge(ids, pair, self._rank[pair])
        if len(self._cache) < 100_000:
            self._cache[piece] = ids
        return ids

    def token_bytes(self, token: int) -> bytes:
        return b"" if token == self.end_id else self._bytes[token]

    def decode(self, ids: Iterable[int]) -> str:
        return b"".join(map(self.token_bytes, ids)).decode("utf-8", errors="replace")

    def save(self, path: Path) -> None:
        path.write_text(json.dumps({"merges": self.merges}))

    @classmethod
    def load(cls, path: Path) -> "Tokenizer":
        return cls([tuple(pair) for pair in json.loads(path.read_text())["merges"]])
