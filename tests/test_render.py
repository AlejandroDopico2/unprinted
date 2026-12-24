from unprinted.eval.score import Candidate
from unprinted.gpt2.constrained import GeneratedCard
from unprinted.gpt2.selection import Selection
from unprinted.render import candidates_html, card_html, mana_html

EVIL = '"><script>alert(1)</script>'


def test_mana_symbols_become_images():
    out = mana_html("{T}: Add {W/U}.")
    assert "card-symbols/T.svg" in out
    assert "card-symbols/WU.svg" in out


def test_every_field_is_escaped():
    fields = ["name", "mana_cost", "type_line", "text", "pt", "rarity"]
    out = card_html(dict.fromkeys(fields, EVIL), forced=False, lang="en")
    assert "<script>" not in out


def test_symbols_are_escaped():
    assert "<script>" not in mana_html("{" + EVIL + "}")


def test_candidates_are_escaped():
    from unprinted.card import Card

    evil = Candidate(Card(EVIL), 0.5, [])
    chosen = Selection(
        GeneratedCard({}, "", False), Candidate(Card("A"), 1, []), [evil]
    )
    out = candidates_html(chosen)
    assert "<script>" not in out
    assert "lower score" in out
