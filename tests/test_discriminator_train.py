"""Specification of discriminator/train.py (TDD: these tests come first).

Uses a tiny Roberta classifier with random weights: no download or GPU needed.
Skipped in CI when torch is not installed.
"""

import pytest

torch = pytest.importorskip("torch")

from unprinted.card import Card  # noqa: E402
from unprinted.data.format import SPECIAL_TOKENS  # noqa: E402
from unprinted.discriminator.train import (  # noqa: E402
    DiscriminatorDataset,
    compute_metrics,
    roc_auc,
    score_cards,
)


class Batch(dict):
    def to(self, device):
        return Batch({k: v.to(device) for k, v in self.items()})


class WordTokenizer:
    """Minimal word-level tokenizer matching the HF tokenizer interface."""

    def __init__(self, vocab_words):
        words = sorted(set(vocab_words) | set(SPECIAL_TOKENS))
        self.ids = {w: i for i, w in enumerate(["<PAD>", "<UNK>", *words])}

    def __call__(
        self,
        texts,
        *,
        truncation=False,
        max_length=None,
        padding=False,
        return_tensors=None,
    ):
        single = isinstance(texts, str)
        items = [texts] if single else list(texts)
        rows = [[self.ids.get(w, 1) for w in t.split()] for t in items]
        if truncation and max_length is not None:
            rows = [r[:max_length] for r in rows]

        if padding:
            width = max((len(r) for r in rows), default=0)
            input_ids = [r + [0] * (width - len(r)) for r in rows]
            attention_mask = [[1] * len(r) + [0] * (width - len(r)) for r in rows]
        else:
            input_ids = rows
            attention_mask = [[1] * len(r) for r in rows]

        if return_tensors == "pt":
            return Batch(
                input_ids=torch.tensor(input_ids, dtype=torch.long),
                attention_mask=torch.tensor(attention_mask, dtype=torch.long),
            )
        if single:
            return {"input_ids": input_ids[0], "attention_mask": attention_mask[0]}
        return {"input_ids": input_ids, "attention_mask": attention_mask}


# --- roc_auc ---


def test_roc_auc_perfect_inverse_and_constant():
    assert roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    assert roc_auc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == pytest.approx(0.0)
    assert roc_auc([0, 0, 1, 1], [0.5, 0.5, 0.5, 0.5]) == pytest.approx(0.5)


def test_roc_auc_handles_partial_ties():
    # Pairs (neg, pos): (0.1, 0.5)=1, (0.1, 0.9)=1, (0.5, 0.5)=0.5, (0.5, 0.9)=1 -> 3.5/4
    assert roc_auc([0, 0, 1, 1], [0.1, 0.5, 0.5, 0.9]) == pytest.approx(0.875)


@pytest.mark.parametrize(
    "labels,scores",
    [
        ([1, 1], [0.2, 0.8]),
        ([0, 0], [0.2, 0.8]),
        ([0, 1], [0.5]),
        ([], []),
    ],
)
def test_roc_auc_raises_on_invalid_inputs(labels, scores):
    with pytest.raises(ValueError):
        roc_auc(labels, scores)


# --- compute_metrics ---


def test_compute_metrics_from_logits():
    logits = torch.tensor([[3.0, -3.0], [2.0, -2.0], [-2.0, 2.0], [-3.0, 3.0]]).numpy()
    labels = torch.tensor([0, 0, 1, 1]).numpy()
    metrics = compute_metrics((logits, labels))
    assert metrics["accuracy"] == pytest.approx(1.0)
    assert metrics["roc_auc"] == pytest.approx(1.0)

    inverted = compute_metrics((-logits, labels))
    assert inverted["accuracy"] == pytest.approx(0.0)
    assert inverted["roc_auc"] == pytest.approx(0.0)


# --- DiscriminatorDataset ---


def test_discriminator_dataset_items_and_truncation():
    rows = [
        {"text": "<COST> {R} <TYPE> Instant <TEXT> Draw a card.", "label": 1},
        {"text": "<COST> {U} <TYPE> Sorcery <TEXT> a b c d e f g h", "label": 0},
    ]
    tok = WordTokenizer(
        [
            "{R}",
            "{U}",
            "Instant",
            "Sorcery",
            "Draw",
            "a",
            "card.",
            "b",
            "c",
            "d",
            "e",
            "f",
            "g",
            "h",
        ]
    )
    ds = DiscriminatorDataset(rows, tok, max_len=6)

    assert len(ds) == 2
    item0 = ds[0]
    assert set(item0) == {"input_ids", "attention_mask", "labels"}
    assert item0["labels"] == 1
    assert len(item0["input_ids"]) <= 6
    assert len(item0["attention_mask"]) == len(item0["input_ids"])
    assert ds[1]["labels"] == 0
    assert len(ds[1]["input_ids"]) == 6


# --- score_cards ---


@pytest.fixture(scope="module")
def tiny_classifier():
    from transformers import RobertaConfig, RobertaForSequenceClassification

    cards = [
        Card("Bolt", "{R}", "Instant", text="~ deals 3 damage.", rarity="common"),
        Card("Bear", "{1}{G}", "Creature — Bear", pt="2/2", rarity="common"),
        Card("Opt", "{U}", "Instant", text="Scry 1. Draw a card.", rarity="common"),
    ]
    vocab = [
        "{R}",
        "{1}{G}",
        "{U}",
        "Instant",
        "Creature",
        "—",
        "Bear",
        "2/2",
        "common",
        "~",
        "deals",
        "3",
        "damage.",
        "Scry",
        "1.",
        "Draw",
        "a",
        "card.",
    ]
    tok = WordTokenizer(vocab)
    torch.manual_seed(0)
    config = RobertaConfig(
        vocab_size=len(tok.ids),
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=64,
        num_labels=2,
    )
    model = RobertaForSequenceClassification(config).eval()
    return cards, model, tok


def test_score_cards_empty(tiny_classifier):
    _, model, tok = tiny_classifier
    assert score_cards([], model, tok) == []


def test_score_cards_range_order_and_batch_invariance(tiny_classifier):
    cards, model, tok = tiny_classifier
    scores_b1 = score_cards(cards, model, tok, batch_size=1)
    scores_b4 = score_cards(cards, model, tok, batch_size=4)

    assert len(scores_b1) == len(cards)
    assert all(isinstance(s, float) and 0.0 <= s <= 1.0 for s in scores_b1)
    assert scores_b1 == pytest.approx(scores_b4, abs=1e-5)
