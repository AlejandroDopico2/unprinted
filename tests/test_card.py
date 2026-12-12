from mtgforge.card import Card
from mtgforge.data.format import card_to_text, text_to_card

GLISSA = Card(
    name="Glissa, Herald of Predation",
    mana_cost="{3}{B}{G}",
    type_line="Legendary Artifact Creature — Phyrexian Elf",
    pt="4/4",
    text="Deathtouch\n\nAt the beginning of combat on your turn, choose one —",
    rarity="rare",
)


def test_type_line_is_split_into_supertypes_types_and_subtypes():
    assert GLISSA.supertypes == {"Legendary"}
    assert GLISSA.types == {"Artifact", "Creature"}
    assert GLISSA.subtypes == ("Phyrexian", "Elf")
    assert GLISSA.is_creature and GLISSA.is_legendary and GLISSA.is_permanent
    assert not GLISSA.is_land and not GLISSA.unknown_types


def test_vehicle_is_a_subtype_not_a_type():
    car = Card(type_line="Artifact — Vehicle", pt="3/3", mana_cost="{3}")
    assert car.types == {"Artifact"} and "Vehicle" in car.subtypes
    assert not car.is_creature and car.power == "3"


def test_spells_and_unknown_types():
    bolt = Card(type_line="Instant", mana_cost="{R}")
    assert bolt.is_instant_or_sorcery and not bolt.is_permanent
    assert bolt.subtypes == ()
    assert Card(type_line="Summon — Elf").unknown_types == {"Summon"}


def test_power_and_toughness():
    assert (GLISSA.power, GLISSA.toughness) == ("4", "4")
    assert (Card(pt="*/*").power, Card(pt="1+*/2").toughness) == ("*", "2")
    assert Card(pt="-1/3").power == "-1"
    for broken in ["", "3", "3/", "/3", "1/2/3"]:
        assert Card(pt=broken).power is None, broken


def test_cost_and_colors():
    assert GLISSA.cost_symbols == ("3", "B", "G")
    assert GLISSA.mana_value == 5
    assert GLISSA.colors == {"B", "G"}
    assert Card(mana_cost="{X}{2/W}{G/U}").colors == {"W", "G", "U"}
    assert Card(mana_cost="{4}").colors == set()


def test_land_colors_come_from_the_mana_it_produces():
    land = Card(type_line="Land", text="This land enters tapped.\n{T}: Add {R} or {G}.")
    assert land.is_land and land.colors == {"R", "G"}
    assert land.mana_value == 0 and land.cost_symbols == ()


def test_abilities_skip_blank_lines():
    assert GLISSA.abilities == [
        "Deathtouch",
        "At the beginning of combat on your turn, choose one —",
    ]


def test_truncated_generation_does_not_break():
    # Lo que devuelve text_to_card cuando el modelo se corta a medias.
    card = Card.from_dict(
        text_to_card("<START> <NAME> Dragon <COST> {4}{R} <TYPE> Crea")
    )
    assert card.name == "Dragon" and card.types == {"Crea"}
    assert card.unknown_types == {"Crea"}
    assert card.power is None and card.abilities == []
    assert Card().types == frozenset() and not Card().is_permanent


def test_from_dict_ignores_unknown_keys_and_none():
    card = Card.from_dict({"name": "X", "colors": ["R"], "text": None})
    assert card == Card(name="X")


def test_roundtrip_with_format():
    record = {
        "name": "Fear of Falling",
        "mana_cost": "{3}{U}{U}",
        "type_line": "Enchantment Creature — Nightmare",
        "power": "4",
        "toughness": "4",
        "text": "Flying",
        "rarity": "uncommon",
    }
    card = Card.from_dict(text_to_card(card_to_text(record)))
    assert card.pt == "4/4" and card.types == {"Enchantment", "Creature"}
    assert Card.from_dict(card.to_dict()) == card
    assert "loyalty" not in card.to_dict()
