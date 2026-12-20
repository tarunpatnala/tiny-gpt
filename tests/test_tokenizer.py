import pytest

from tiny_gpt.tokenizer import Tokenizer, merge


@pytest.fixture(scope="module")
def tokenizer():
    return Tokenizer.train(["the cat sat on the mat. the cat ran."] * 20, 280)


@pytest.mark.parametrize(
    "text", ["the cat sat", "", "  two\n\nlines \t", "don't!", "naïve 🙂 日本", "x" * 500, "\x00"]
)
def test_any_text_survives_a_round_trip(tokenizer, text):
    ids = tokenizer.encode(text)
    assert tokenizer.decode(ids) == text
    assert tokenizer.end_id not in ids


def test_merge_goes_left_to_right():
    assert merge([1, 1, 1, 2], (1, 1), 9) == [9, 1, 2]


def test_first_merge_is_the_most_common_pair():
    tokenizer = Tokenizer.train(["ab ab ab ac"], 258)
    assert tokenizer.token_bytes(256) == b"ab"


def test_common_words_become_shorter(tokenizer):
    assert len(tokenizer.encode(" the cat")) < len(" the cat")


def test_save_and_load(tokenizer, tmp_path):
    tokenizer.save(tmp_path / "t.json")
    again = Tokenizer.load(tmp_path / "t.json")
    assert again.encode("the cat sat") == tokenizer.encode("the cat sat")
    assert again.vocab_size == tokenizer.vocab_size
