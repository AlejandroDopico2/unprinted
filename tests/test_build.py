from unprinted.data.build import counts_for_rarity, is_candidate, split_for

PRINTING = {
    "oracle_id": "x",
    "rarity": "common",
    "set_type": "core",
    "digital": False,
}


def test_split_is_deterministic():
    assert split_for("abc") == split_for("abc")
    assert {split_for(str(i)) for i in range(200)} == {"train", "val", "test"}


def test_rarity_ignores_promos_and_digital():
    assert counts_for_rarity(PRINTING)
    assert not counts_for_rarity({**PRINTING, "set_type": "promo"})
    assert not counts_for_rarity({**PRINTING, "digital": True})
    assert not counts_for_rarity({**PRINTING, "rarity": "special"})


CANDIDATE = {
    "lang": "en",
    "oracle_id": "x",
    "layout": "normal",
    "set_type": "expansion",
    "type_line": "Creature — Elf",
    "digital": False,
}


def test_candidates_exclude_playtest_and_non_game_cards():
    assert is_candidate(CANDIDATE, "en")
    assert not is_candidate(
        {**CANDIDATE, "set_type": "masters", "promo_types": ["playtest"]}, "en"
    )
    assert is_candidate({**CANDIDATE, "promo_types": ["boosterfun"]}, "en")
    assert not is_candidate({**CANDIDATE, "type_line": "Card"}, "en")
    assert not is_candidate({**CANDIDATE, "type_line": "Stickers"}, "en")
    assert not is_candidate({**CANDIDATE, "lang": "es"}, "en")
