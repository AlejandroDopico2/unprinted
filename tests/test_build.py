from mtgforge.data.build import counts_for_rarity, split_for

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
