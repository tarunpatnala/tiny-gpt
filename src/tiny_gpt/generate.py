"""Turn next-token scores into text, one token at a time."""

import codecs
import hashlib
import json
from collections.abc import Iterator
from pathlib import Path

import torch
from safetensors.torch import load_file

from .model import GPT, Cache, ModelConfig
from .tokenizer import Tokenizer


def pick_token(scores: torch.Tensor, temperature: float, top_p: float, rng: torch.Generator) -> int:
    """Temperature 0 takes the best token. Otherwise draw from the likeliest few.

    top_p keeps the smallest group of tokens whose chances add up to at least top_p.
    """
    if temperature == 0:
        return int(scores.argmax())
    chances, tokens = torch.softmax(scores / temperature, dim=-1).sort(descending=True)
    chances[chances.cumsum(0) - chances >= top_p] = 0  # the best token always survives
    return int(tokens[torch.multinomial(chances, 1, generator=rng)])


@torch.inference_mode()
def generate(
    model: GPT,
    prompt: list[int],
    end_id: int,
    max_tokens: int,
    temperature: float = 0.8,
    top_p: float = 0.95,
    seed: int | None = None,
) -> Iterator[int]:
    """Yield tokens until the story ends, the limit is reached, or the context is full."""
    # In training every story follows an end token, so this says "a new story starts here".
    prompt = [end_id, *prompt]
    device = model.embed.weight.device
    rng = torch.Generator()
    if seed is None:
        rng.seed()
    else:
        rng.manual_seed(seed)
    cache = Cache()
    ids = torch.tensor([prompt], device=device)
    for _ in range(min(max_tokens, model.cfg.context - len(prompt))):
        scores = model(ids, cache)[0, -1].float().cpu()
        token = pick_token(scores, temperature, top_p, rng)
        if token == end_id:
            return
        yield token
        ids = torch.tensor([[token]], device=device)


def stream_text(tokenizer: Tokenizer, tokens: Iterator[int]) -> Iterator[str]:
    """Decode as tokens arrive. A character split across tokens waits until it is whole."""
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    for token in tokens:
        if text := decoder.decode(tokenizer.token_bytes(token)):
            yield text
    if rest := decoder.decode(b"", final=True):
        yield rest


def load_bundle(path: Path, device: str = "cpu") -> tuple[GPT, Tokenizer, str]:
    """Load weights and tokenizer after checking that neither file has changed."""
    manifest = json.loads((path / "manifest.json").read_text())
    for name, expected in manifest["sha256"].items():
        with (path / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"{name} does not match its checksum in manifest.json")
    model = GPT(ModelConfig(**manifest["model"]))
    model.load_state_dict(load_file(path / "model.safetensors"))
    tokenizer = Tokenizer.load(path / "tokenizer.json")
    if tokenizer.vocab_size != model.cfg.vocab_size:
        raise ValueError("the tokenizer and the model have different vocabularies")
    version = manifest["sha256"]["model.safetensors"][:12]
    return model.to(device).eval(), tokenizer, version
