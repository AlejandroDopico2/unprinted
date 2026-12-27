from unprinted.data.format import (
    card_to_text,
    format_colors,
    normalize,
    normalize_rules_text,
    replace_self_references,
    text_to_card,
)

BOLT = {
    "name": "Relámpago",
    "mana_cost": "{R}",
    "type_line": "Instantáneo",
    "text": "El Relámpago hace 3 puntos de daño a cualquier objetivo.",
    "rarity": "uncommon",
}

GERALF = {
    "name": "Geralf, suturador visionario",
    "mana_cost": "{2}{U}",
    "type_line": "Criatura legendaria — Hechicero humano",
    "power": "1",
    "toughness": "4",
    "text": "Siempre que Geralf ataque, roba una carta.\nGeraldine no cuenta.",
    "rarity": "rare",
}


def test_normalize_keeps_rules_punctuation():
    text = normalize("Criatura ― Elfo Vuela (Esta criatura «vuela»). −3: Roba.")
    assert text == 'Criatura — Elfo\nVuela (Esta criatura "vuela"). -3: Roba.'


def test_normalize_rules_text_glue_fix_is_optional():
    assert normalize_rules_text("Ph.D. from MIT", fix_glued=False) == "Ph.D. from MIT"


def test_english_card_roundtrip():
    card = {
        "name": "Ral, Crackling Wit",
        "mana_cost": "{2}{U}{R}",
        "type_line": "Legendary Planeswalker — Ral",
        "loyalty": "4",
        "text": "Whenever you cast a noncreature spell, put a loyalty counter on Ral.",
        "rarity": "mythic",
    }
    text = card_to_text(card)
    assert "<LOYALTY> 4 <TEXT>" in text
    assert "loyalty counter on ~." in text
    parsed = text_to_card(text)
    assert parsed["type_line"] == card["type_line"]
    assert parsed["loyalty"] == "4"
    assert parsed["text"] == card["text"]


def test_normalize_rules_text_splits_glued_abilities():
    assert (
        normalize_rules_text("Encantar criatura.La criatura")
        == "Encantar criatura.\nLa criatura"
    )
    assert normalize_rules_text("Vuela.{T}: Roba.") == "Vuela.\n{T}: Roba."
    assert normalize_rules_text("Obtiene +1/+1.") == "Obtiene +1/+1."


def test_self_references():
    assert replace_self_references(BOLT["text"], BOLT["name"]).startswith("El ~ hace")
    text = replace_self_references(GERALF["text"], GERALF["name"])
    assert text.startswith("Siempre que ~ ataque")
    assert "Geraldine" in text


def test_card_to_text_field_order():
    text = card_to_text(GERALF)
    assert text.startswith(
        "<START> <COLORS> U <NAME> Geralf, suturador visionario <COST> {2}{U} <TYPE>"
    )
    assert "<PT> 1/4 <TEXT>" in text
    assert text.endswith("<RARITY> rare <END>")
    assert "<LOYALTY>" not in text


def test_format_colors_order_dedup_and_colorless():
    assert format_colors(["U", "W"]) == "WU"
    assert format_colors(["R", "G", "W", "B", "U"]) == "WUBRG"
    assert format_colors(["R", "R"]) == "R"
    assert format_colors([]) == "C"
    assert format_colors(None) == "C"


def test_card_to_text_colors_for_lands_artifacts_and_hybrids():
    land = {
        "name": "Hallowed Fountain",
        "mana_cost": "",
        "type_line": "Land — Plains Island",
        "colors": [],
        "color_identity": ["U", "W"],
        "text": "({T}: Add {W} or {U}.)",
        "rarity": "rare",
    }
    assert card_to_text(land).startswith("<START> <COLORS> WU <NAME> Hallowed Fountain")

    artifact = {
        "name": "Sol Ring",
        "mana_cost": "{1}",
        "type_line": "Artifact",
        "colors": [],
        "color_identity": [],
        "text": "{T}: Add {C}{C}.",
        "rarity": "uncommon",
    }
    assert card_to_text(artifact).startswith("<START> <COLORS> C <NAME> Sol Ring")

    hybrid = {
        "name": "Kitchen Finks",
        "mana_cost": "{1}{G/W}{G/W}",
        "type_line": "Creature — Ouphe",
        "power": "3",
        "toughness": "2",
        "text": "Persist",
        "rarity": "uncommon",
    }
    assert card_to_text(hybrid).startswith("<START> <COLORS> WG <NAME> Kitchen Finks")


def test_roundtrip():
    card = text_to_card(card_to_text(BOLT))
    assert card["name"] == BOLT["name"]
    assert card["text"] == BOLT["text"]
    assert card["type_line"] == BOLT["type_line"]


def test_text_to_card_tolerates_truncated_generation():
    card = text_to_card("<START> <NAME> Dragón <COST> {4}{R} <TYPE> Criatura — Dra")
    assert card == {
        "name": "Dragón",
        "mana_cost": "{4}{R}",
        "type_line": "Criatura — Dra",
    }
