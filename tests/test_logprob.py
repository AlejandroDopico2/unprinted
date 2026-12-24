"""Specification of gpt2/logprob.py (TDD: these tests come first).

They use a tiny model with random weights: there is no need for the trained one. CI does
not install torch, so there they are skipped.
"""

import math

import pytest

torch = pytest.importorskip("torch")

from unprinted.card import Card  # noqa: E402
from unprinted.data.format import SPECIAL_TOKENS  # noqa: E402
from unprinted.gpt2.logprob import (  # noqa: E402
    card_log_probs,
    card_sequence,
    masked_mean,
    rules_mask,
    token_log_probs,
)

SHORT = Card("Opt", "{U}", "Instant", text="Draw a card.", rarity="common")
LONG = Card(
    "Elf",
    "{G}",
    "Creature — Elf",
    pt="1/1",
    text="When this creature enters, draw a card. Then draw a card.",
    rarity="common",
)
NO_TEXT = Card("Bear", "{G}", "Creature — Bear", pt="2/2", rarity="common")


class Batch(dict):
    """Like the output of a Hugging Face tokenizer: a dict with .to(device)."""

    def to(self, device):
        return Batch({k: v.to(device) for k, v in self.items()})


class WordTokenizer:
    """One token per word. Padding on the right, as in our GPT-2 tokenizer."""

    def __init__(self, texts):
        words = sorted({w for t in texts for w in t.split()} | set(SPECIAL_TOKENS))
        self.ids = {w: i for i, w in enumerate(["<PAD>", *words])}

    def convert_tokens_to_ids(self, tokens):
        if isinstance(tokens, str):
            return self.ids[tokens]
        return [self.ids[t] for t in tokens]

    def __call__(self, texts, return_tensors=None, padding=False, **kwargs):
        assert return_tensors == "pt", "the model needs tensors"
        rows = [[self.ids[w] for w in t.split()] for t in texts]
        width = max(map(len, rows))
        assert padding or all(len(r) == width for r in rows), "different lengths"
        return Batch(
            input_ids=torch.tensor([r + [0] * (width - len(r)) for r in rows]),
            attention_mask=torch.tensor(
                [[1] * len(r) + [0] * (width - len(r)) for r in rows]
            ),
        )


@pytest.fixture(scope="module")
def tokenizer():
    return WordTokenizer([card_sequence(c) for c in (SHORT, LONG, NO_TEXT)])


@pytest.fixture(scope="module")
def model(tokenizer):
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(0)
    config = GPT2Config(
        vocab_size=len(tokenizer.ids), n_positions=64, n_embd=16, n_layer=1, n_head=2
    )
    return GPT2LMHeadModel(config).eval()


# --- token_log_probs ------------------------------------------------------------------


def test_token_log_probs_by_hand():
    # Vocabulary of 2. After the token 0, the model gives 3/4 to the 1; after the 1, 1/2.
    # The last prediction (all to the 0) has nothing to be compared with.
    logits = torch.tensor([[[1.0, 3.0], [1.0, 1.0], [9.0, 0.1]]]).log()
    ids = torch.tensor([[0, 1, 0]])
    result = token_log_probs(logits, ids)
    assert result.shape == (1, 2)
    assert result[0].tolist() == pytest.approx([math.log(3 / 4), math.log(1 / 2)])


def test_token_log_probs_does_not_depend_on_the_scale_of_the_logits():
    # Logits are not probabilities: adding a constant to all of them changes nothing.
    logits = torch.randn(2, 5, 7)
    ids = torch.randint(0, 7, (2, 5))
    a, b = token_log_probs(logits, ids), token_log_probs(logits + 10, ids)
    assert a.shape == (2, 4)
    assert torch.allclose(a, b, atol=1e-5)
    assert (a <= 0).all()


# --- masked_mean ----------------------------------------------------------------------


def test_masked_mean_ignores_what_is_outside_the_mask():
    values = torch.tensor([[-1.0, -3.0, -100.0], [-2.0, -100.0, -100.0]])
    mask = torch.tensor([[True, True, False], [True, False, False]])
    assert masked_mean(values, mask).tolist() == [-2.0, -2.0]


def test_masked_mean_of_nothing_is_nan():
    result = masked_mean(torch.tensor([[-1.0, -2.0]]), torch.tensor([[False, False]]))
    assert math.isnan(result.item())


# --- Helpers --------------------------------------------------------------------------


def test_card_sequence_keeps_the_stats():
    assert "<PT> 1/1 <TEXT> When this creature enters" in card_sequence(LONG)
    assert "<PT>" not in card_sequence(SHORT)


def test_rules_mask_covers_the_text_and_its_closing_marker(tokenizer):
    ids = tokenizer([card_sequence(SHORT)], return_tensors="pt")["input_ids"]
    words = card_sequence(SHORT).split()[1:]  # token_log_probs starts at the second one
    covered = [
        w for w, m in zip(words, rules_mask(ids, tokenizer)[0], strict=True) if m
    ]
    assert covered == ["Draw", "a", "card.", "<RARITY>"]


# --- card_log_probs -------------------------------------------------------------------


def test_card_log_probs_matches_the_loss_of_the_model(model, tokenizer):
    # Hugging Face computes the same thing: with the labels outside the rules text set to
    # -100 (ignored), its loss is our log-prob with the opposite sign.
    inputs = tokenizer([card_sequence(LONG)], return_tensors="pt")
    labels = inputs["input_ids"].clone()
    labels[:, 0] = -100
    labels[:, 1:][~rules_mask(inputs["input_ids"], tokenizer)] = -100
    loss = model(**inputs, labels=labels).loss.item()
    assert card_log_probs(model, tokenizer, [LONG]) == pytest.approx([-loss], abs=1e-4)


def test_card_log_probs_does_not_depend_on_the_batch(model, tokenizer):
    cards = [SHORT, LONG, SHORT]  # different lengths: there is padding
    alone = [card_log_probs(model, tokenizer, [c])[0] for c in cards]
    for batch_size in (1, 2, 32):
        together = card_log_probs(model, tokenizer, cards, batch_size=batch_size)
        assert together == pytest.approx(alone, abs=1e-4)


def test_card_log_probs_without_text_or_cards(model, tokenizer):
    assert math.isnan(card_log_probs(model, tokenizer, [NO_TEXT])[0])
    assert card_log_probs(model, tokenizer, []) == []


def test_card_log_probs_does_not_compute_gradients(tokenizer, model):
    seen = []
    handle = model.register_forward_hook(
        lambda *_: seen.append(torch.is_grad_enabled())
    )
    card_log_probs(model, tokenizer, [SHORT])
    handle.remove()
    assert seen == [False]
