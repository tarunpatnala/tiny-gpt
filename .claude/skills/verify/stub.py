"""The real API with a tiny untrained model, for a clone that has no weights."""

import torch

from tiny_gpt.model import GPT, ModelConfig
from tiny_gpt.serve import create_app
from tiny_gpt.tokenizer import Tokenizer


def app():
    torch.manual_seed(0)
    model = GPT(ModelConfig(vocab_size=257, context=64, dim=32, layers=2, heads=2)).eval()
    return create_app((model, Tokenizer([]), "stub"))
