import math

import numpy as np
import pytest
import torch

from tiny_gpt.data import clean, get_batch, unique
from tiny_gpt.generate import generate, pick_token, stream_text
from tiny_gpt.model import GPT, Cache, ModelConfig
from tiny_gpt.tokenizer import Tokenizer
from tiny_gpt.train import learning_rate

CFG = ModelConfig(vocab_size=50, context=32, dim=48, layers=2, heads=4)


@pytest.fixture
def model():
    torch.manual_seed(0)
    return GPT(CFG).eval()


def test_starts_out_guessing_evenly(model):
    ids = torch.randint(0, 50, (8, 32))
    assert model.loss(ids, torch.randint(0, 50, (8, 32))).item() == pytest.approx(
        math.log(50), abs=0.1
    )


def test_cannot_see_the_future(model):
    ids = torch.randint(0, 50, (1, 20))
    changed = ids.clone()
    changed[0, 10:] = (changed[0, 10:] + 1) % 50
    before, after = model(ids), model(changed)
    torch.testing.assert_close(before[:, :10], after[:, :10])
    assert not torch.allclose(before[:, 10:], after[:, 10:])


def test_cache_gives_the_same_answer_as_no_cache(model):
    ids = torch.randint(0, 50, (1, 20))
    cache = Cache()
    parts = [model(ids[:, :5], cache)] + [model(ids[:, i : i + 1], cache) for i in range(5, 20)]
    torch.testing.assert_close(torch.cat(parts, dim=1), model(ids), atol=1e-5, rtol=1e-4)


def test_rejects_text_longer_than_the_context(model):
    with pytest.raises(ValueError):
        model(torch.zeros(1, 33, dtype=torch.long))


def test_can_learn_one_batch():
    torch.manual_seed(0)
    model = GPT(CFG)
    ids = torch.randint(0, 50, (2, 17))
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(150):
        loss = model.loss(ids[:, :-1], ids[:, 1:])
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    assert loss.item() < 0.1


def test_generation_stops_at_limits_and_repeats_with_a_seed(model):
    def run(**kw):
        return list(generate(model, [1, 2, 3], end_id=49, seed=5, **kw))

    assert len(run(max_tokens=4)) <= 4
    assert len(run(max_tokens=1000)) <= CFG.context - 4
    assert run(max_tokens=20) == run(max_tokens=20)


def test_pick_token():
    scores, rng = torch.tensor([1.0, 3.0, 2.0]), torch.Generator().manual_seed(0)
    assert pick_token(scores, 0, 1.0, rng) == 1
    assert {pick_token(scores, 1.0, 0.01, rng) for _ in range(50)} == {1}
    assert {pick_token(scores, 1.0, 1.0, rng) for _ in range(200)} == {0, 1, 2}


def test_stream_waits_for_whole_characters():
    tokenizer = Tokenizer([])
    assert list(stream_text(tokenizer, iter("é!".encode()))) == ["é", "!"]
    assert list(stream_text(tokenizer, iter("é".encode()[:1]))) == ["\ufffd"]


def test_batches_are_shifted_by_one():
    ids, targets = get_batch(np.arange(100, dtype=np.uint16), 4, 8, np.random.default_rng(0))
    assert torch.equal(ids + 1, targets)


def test_cleaning_and_duplicates():
    story = "Once upon a time there was a small dog who loved to run far."
    assert clean(f"  {story}\n\n {story}") == f"{story}\n{story}"
    assert clean("short") is None and clean(story + "â€œ") is None
    assert list(unique([story, story], set())) == [story]


def test_learning_rate_shape():
    cfg = {"warmup_steps": 10, "steps": 100, "learning_rate": 1.0, "min_learning_rate": 0.1}
    rates = [learning_rate(s, cfg) for s in range(101)]
    assert max(rates) == rates[9] == 1.0 and rates[0] == 0.1
    assert rates[100] == pytest.approx(0.1)
