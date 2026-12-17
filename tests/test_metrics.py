"""Lanzador de métricas (eval/metrics.py) con un dataset de juguete."""

import pytest

from mtgforge.eval import metrics
from mtgforge.eval.novelty import NoveltyReport

RECORDS = [
    {
        "split": "train",
        "name": "Shock",
        "mana_cost": "{R}",
        "type_line": "Instant",
        "text": "Shock deals 2 damage to any target.",
        "rarity": "common",
    },
    {
        "split": "test",
        "name": "Zap",
        "mana_cost": "{R}",
        "type_line": "Instant",
        "text": "Zap deals 2 damage to any target.",
        "rarity": "common",
    },
]


@pytest.fixture
def fake_data(monkeypatch):
    def load_cards(lang="en", split=None):
        return [r for r in RECORDS if split is None or r["split"] == split]

    monkeypatch.setattr(metrics, "load_cards", load_cards)


def test_format_novelty():
    report = NoveltyReport(
        total=4,
        name_copies=1,
        exact_copies=2,
        near_copies=2,
        mean_similarity=0.5,
        examples=[("Zap", "Shock", 1.0)],
    )
    text = metrics.format_novelty(report, "en · test", 0.8)
    assert "4 cartas" in text
    assert "copia exacta:" in text and "(50.0 %)" in text
    assert "1.00  Zap  ≈  Shock" in text


def test_format_novelty_lists_copied_names_most_repeated_first():
    report = NoveltyReport(total=3, name_copies=3)
    text = metrics.format_novelty(report, "t", 0.8, ["Shock", "Mox", "Mox"])
    assert "nombres copiados: Mox ×2, Shock" in text


@pytest.mark.parametrize("split", ["train", "all"])
def test_rejects_splits_that_include_train(split):
    with pytest.raises(SystemExit):
        metrics.main(["--split", split])


def test_main_on_test_split(fake_data, capsys):
    metrics.main(["--split", "test"])
    out = capsys.readouterr().out
    assert "Novedad · en · test · 1 cartas" in out
    # Zap es Shock con otro nombre: el ~ lo pone card_to_text
    assert "copia exacta:                  1 (100.0 %)" in out
    assert "1.00  Zap  ≈  Shock" in out
