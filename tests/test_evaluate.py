import numpy as np
import pytest

from tiny_gpt.evaluate import bigram_loss, copied_share, first_stories


def test_copied_share():
    train = np.random.default_rng(0).integers(0, 4000, 5000).astype(np.uint16)
    assert copied_share([train[100:150].tolist()], train, 20) == 1.0
    assert copied_share([list(range(50))], train, 20) == 0.0


def test_first_stories_splits_at_the_end_marker():
    tokens = np.array([5, 6, 9, 7, 9, 8, 8, 9], dtype=np.uint16)
    assert first_stories(tokens, 9, 2) == [[5, 6], [7]]


def test_bigram_loss_is_near_zero_for_a_fixed_pattern():
    tokens = np.array([0, 1, 2] * 1000, dtype=np.uint16)
    assert bigram_loss(tokens, tokens, 3) == pytest.approx(0, abs=1e-3)
