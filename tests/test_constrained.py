from mtgforge.gpt2.constrained import (
    CardConstraints,
    cost_colors,
    land_colors,
    mana_value,
)

DRAGON = {
    "name": "Dragón del abismo",
    "mana_cost": "{4}{B}{R}",
    "type_line": "Criatura — Dragón",
    "text": "Vuela.",
    "rarity": "rare",
}
LAND = {
    "name": "Desfiladero de madera",
    "type_line": "Tierra",
    "text": "~ entra girado.\n{T}: Agrega {R} o {G}.",
    "rarity": "common",
}


def test_cost_helpers():
    assert cost_colors("{2}{G/W}{U}") == {"G", "W", "U"}
    assert cost_colors("{3}") == set()
    assert mana_value("{X}{2/W}{R}{R}") == 4
    assert land_colors(LAND["text"]) == {"R", "G"}


def test_empty_constraints_match_everything():
    assert CardConstraints().is_empty()
    assert CardConstraints().matches(DRAGON)
    assert CardConstraints().matches(LAND)


def test_constraints_on_spells():
    assert CardConstraints(colors={"B", "R"}, mana_value=6).matches(DRAGON)
    assert not CardConstraints(colors={"R"}).matches(DRAGON)
    assert CardConstraints(subtype="dragón").matches(DRAGON)
    assert not CardConstraints(card_type="Instantáneo").matches(DRAGON)
    assert not CardConstraints(rarity="mythic").matches(DRAGON)
    assert not CardConstraints(colors=set()).matches(DRAGON)


def test_constraints_on_lands_use_produced_mana():
    assert CardConstraints(card_type="Tierra", colors={"R", "G"}).matches(LAND)
    assert not CardConstraints(card_type="Tierra", colors={"U"}).matches(LAND)
    assert not CardConstraints(mana_value=3).matches(LAND)


def test_subtype_implies_creature():
    assert CardConstraints(subtype="Elfo").card_type == "Criatura"


def test_fallback_cost_satisfies_constraints():
    c = CardConstraints(colors={"U", "B"}, mana_value=4)
    assert c.fallback_cost() == "{2}{U}{B}"
    assert c.cost_ok(c.fallback_cost())
    assert CardConstraints(colors=set(), mana_value=0).fallback_cost() == "{0}"
