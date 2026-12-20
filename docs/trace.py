"""Record the trained model writing a story, for explainer.html."""

import json

import torch
import torch.nn.functional as F

from tiny_gpt.config import BUNDLE, REPORTS, ROOT
from tiny_gpt.generate import load_bundle, pick_token
from tiny_gpt.tokenizer import Tokenizer, merge

PROMPT = "Once upon a time, there was a little girl named Lily."
WORD = " little"
TOKENS = 60
TEMPERATURE, TOP_P, SEED = 0.8, 0.95, 4


def merge_steps(tokenizer: Tokenizer, word: str) -> list[list[str]]:
    """Every stage of joining the bytes of one word into its final tokens."""
    ids = list(word.encode())
    steps = [ids]
    for rank, pair in enumerate(tokenizer.merges):
        joined = merge(ids, pair, 256 + rank)
        if joined != ids:
            ids = joined
            steps.append(ids)
    return [[tokenizer.decode([i]) for i in step] for step in steps]


def attention_of_last_token(model, ids: torch.Tensor) -> tuple[torch.Tensor, list[float]]:
    """Scores for the next token, and how much the last layer looked at each earlier token."""
    weights = []
    original = F.scaled_dot_product_attention

    def recording(q, k, v, is_causal):
        scores = q[:, :, -1:] @ k.transpose(-2, -1) / q.size(-1) ** 0.5
        weights.append(scores.softmax(-1).mean(dim=1)[0, 0])
        return original(q, k, v, is_causal=is_causal)

    F.scaled_dot_product_attention = recording
    try:
        scores = model(ids)[0, -1]
    finally:
        F.scaled_dot_product_attention = original
    return scores, weights[-1].tolist()


@torch.inference_mode()
def main() -> None:
    model, tokenizer, _ = load_bundle(BUNDLE)
    ids = [tokenizer.end_id, *tokenizer.encode(PROMPT)]
    prompt_length = len(ids) - 1
    rng = torch.Generator().manual_seed(SEED)
    steps = []
    for _ in range(TOKENS):
        scores, attention = attention_of_last_token(model, torch.tensor([ids]))
        chances = torch.softmax(scores / TEMPERATURE, dim=-1)
        top = chances.topk(8)
        token = pick_token(scores, TEMPERATURE, TOP_P, rng)
        steps.append(
            {
                "attention": [round(a, 4) for a in attention],
                "top": [
                    [tokenizer.decode([i]) if i != tokenizer.end_id else "(end)", round(p, 4)]
                    for p, i in zip(top.values.tolist(), top.indices.tolist(), strict=True)
                ],
                "picked": tokenizer.decode([token]),
                "chance": round(chances[token].item(), 4),
            }
        )
        if token == tokenizer.end_id:
            break
        ids.append(token)

    trace = {
        "prompt": [tokenizer.decode([i]) for i in ids[1 : prompt_length + 1]],
        "merges": merge_steps(tokenizer, WORD),
        "steps": steps,
        "temperature": TEMPERATURE,
        "vocab": tokenizer.vocab_size,
        "history": json.loads((REPORTS / "training.json").read_text())["history"],
        "bigram": json.loads((REPORTS / "metrics.json").read_text())["bigram_loss"],
    }
    (ROOT / "docs" / "trace.js").write_text(f"const TRACE = {json.dumps(trace)};\n")


if __name__ == "__main__":
    main()
