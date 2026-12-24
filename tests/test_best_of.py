"""Best-of-N launcher (eval/best_of.py)."""

import pytest

from unprinted.card import Card
from unprinted.eval import best_of as launcher
from unprinted.eval.score import Candidate
from unprinted.eval.validate import Violation

BAD = [Violation("novelty.name_copy", "hard", "")]


def test_pick_takes_the_first_n_of_each_group():
    scores = [0.1, 0.5, 0.9, 0.3, 0.2, 0.8]  # two groups of three
    pool = [Candidate(Card(str(s)), s) for s in scores]
    assert [c.score for c in launcher.pick(pool, 3, 1)] == [0.1, 0.3]
    assert [c.score for c in launcher.pick(pool, 3, 2)] == [0.5, 0.3]
    assert [c.score for c in launcher.pick(pool, 3, 3)] == [0.9, 0.8]


def test_format_pool_counts_the_reasons():
    text = launcher.format_pool(
        [Candidate(Card("a"), 1.0), Candidate(Card("b"), 1, BAD)]
    )
    assert "accepted: 1 (50.0 %)" in text
    assert "1  novelty.name_copy" in text


def test_format_examples_shows_why_a_card_failed():
    text = launcher.format_examples([Candidate(Card("Zap", "{R}"), 0.25, BAD)], 5)
    assert "0.25  Zap {R}  [novelty.name_copy]" in text


@pytest.mark.parametrize("argv", [["--cards", "0"], ["--n", "0", "4"]])
def test_rejects_non_positive_sizes(argv):
    with pytest.raises(SystemExit):
        launcher.parse_args(argv)
