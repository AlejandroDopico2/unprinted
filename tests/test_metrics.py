"""Lanzador de métricas (eval/metrics.py) con un dataset de juguete."""

import pytest

from mtgforge.eval import metrics
from mtgforge.eval.colorpie import ColorPieReport
from mtgforge.eval.diversity import DiversityReport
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


def test_format_diversity():
    report = DiversityReport(
        total=4,
        distinct_1=0.5,
        distinct_2=0.75,
        distinct_3=1.0,
        duplicate_cards=1,
        duplicate_names=2,
        tv_type=0.1,
        tv_color=0.2,
        tv_mana_value=0.3,
    )
    text = metrics.format_diversity(report, "en · test")
    assert "Diversidad · en · test · 4 cartas" in text
    assert "0.500 / 0.750 / 1.000" in text
    assert "nombres repetidos:             2 (50.0 %)" in text
    assert "tipo 0.100 · color 0.200 · coste 0.300" in text


@pytest.mark.parametrize(
    "argv", [["--sample", "0"], ["--generate", "5", "--sample", "5"]]
)
def test_rejects_bad_sample(argv):
    with pytest.raises(SystemExit):
        metrics.parse_metrics_args(argv)


def test_sample_is_parsed_alongside_check_options():
    args = metrics.parse_metrics_args(["--split", "val", "--sample", "50"])
    assert (args.split, args.sample, args.generate) == ("val", 50, None)


def test_sample_larger_than_split(fake_data):
    with pytest.raises(SystemExit):
        metrics.main(["--sample", "5"])


def test_format_color_pie():
    report = ColorPieReport(
        total=10,
        evaluated=4,
        off_color=1,
        by_effect={"haste": 1, "counter_spell": 2},
        examples=[("Odd Bear", "G", ["counter_spell"])],
    )
    text = metrics.format_color_pie(report, "en · test")
    assert "4 (40.0 %)" in text
    assert "fuera de color: 1 (25.0 % de las evaluables)" in text
    assert "por efecto: counter_spell 2, haste 1" in text
    assert "Odd Bear (G): counter_spell" in text


def test_main_on_test_split(fake_data, capsys):
    metrics.main(["--split", "test"])
    out = capsys.readouterr().out
    assert "Novedad · en · test · 1 cartas" in out
    # Zap es Shock con otro nombre: el ~ lo pone card_to_text
    assert "copia exacta:                  1 (100.0 %)" in out
    assert "1.00  Zap  ≈  Shock" in out
    assert "Diversidad · en · test · 1 cartas" in out
    assert "Color pie · en · test · 1 cartas" in out
