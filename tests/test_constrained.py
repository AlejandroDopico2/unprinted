from unprinted.data.format import END, FIELDS, START
from unprinted.gpt2.constrained import (
    CardConstraints,
    ConstrainedGenerator,
    card_types,
    cost_colors,
    is_land,
    land_colors,
    mana_value,
)

DRAGON = {
    "name": "Abyssal Dragon",
    "mana_cost": "{4}{B}{R}",
    "type_line": "Creature — Dragon",
    "text": "Flying",
    "rarity": "rare",
}
LAND = {
    "name": "Timber Gorge",
    "type_line": "Land",
    "text": "This land enters tapped.\n{T}: Add {R} or {G}.",
    "rarity": "common",
}
DRAGON_ES = {
    "name": "Dragón del abismo",
    "mana_cost": "{4}{B}{R}",
    "type_line": "Criatura — Dragón",
    "text": "Vuela.",
    "rarity": "rare",
}
LAND_ES = {
    "name": "Desfiladero de madera",
    "type_line": "Tierra",
    "text": "~ entra girado.\n{T}: Agrega {R} o {G}.",
    "rarity": "common",
}


def test_cost_helpers():
    assert cost_colors("{2}{G/W}{U}") == {"G", "W", "U"}
    assert cost_colors("{3}") == set()
    assert mana_value("{X}{2/W}{R}{R}") == 4


def test_land_helpers_per_language():
    assert land_colors(LAND["text"]) == {"R", "G"}
    assert land_colors("{T}: Add one mana of any color.") == set()
    assert land_colors("Additional {R}.") == set()
    assert land_colors(LAND_ES["text"], lang="es") == {"R", "G"}
    assert is_land("Legendary Land")
    assert is_land("Tierra básica — Bosque", lang="es")
    assert not is_land("Creature — Elf Druid")
    assert "Instant" in card_types() and "Instantáneo" in card_types("es")


def test_empty_constraints_match_everything():
    assert CardConstraints().is_empty()
    assert CardConstraints(lang="es").is_empty()
    assert CardConstraints().matches(DRAGON)
    assert CardConstraints().matches(LAND)


def test_constraints_on_spells():
    assert CardConstraints(colors={"B", "R"}, mana_value=6).matches(DRAGON)
    assert not CardConstraints(colors={"R"}).matches(DRAGON)
    assert CardConstraints(subtype="dragon").matches(DRAGON)
    assert not CardConstraints(card_type="Instant").matches(DRAGON)
    assert not CardConstraints(rarity="mythic").matches(DRAGON)
    assert not CardConstraints(colors=set()).matches(DRAGON)


def test_constraints_on_lands_use_produced_mana():
    assert CardConstraints(card_type="Land", colors={"R", "G"}).matches(LAND)
    assert not CardConstraints(card_type="Land", colors={"U"}).matches(LAND)
    assert not CardConstraints(mana_value=3).matches(LAND)
    assert CardConstraints(card_type="Land").wants_land()
    assert not CardConstraints(card_type="Creature").wants_land()


def test_spanish_constraints():
    es = {"lang": "es"}
    assert CardConstraints(subtype="dragón", **es).matches(DRAGON_ES)
    assert not CardConstraints(card_type="Instantáneo", **es).matches(DRAGON_ES)
    assert CardConstraints(card_type="Tierra", colors={"R", "G"}, **es).matches(LAND_ES)
    assert CardConstraints(card_type="Tierra", **es).wants_land()


def test_subtype_implies_creature():
    assert CardConstraints(subtype="Elf").card_type == "Creature"
    assert CardConstraints(subtype="Elfo", lang="es").card_type == "Criatura"


def test_fallback_cost_satisfies_constraints():
    c = CardConstraints(colors={"U", "B"}, mana_value=4)
    assert c.fallback_cost() == "{2}{U}{B}"
    assert c.cost_ok(c.fallback_cost())
    assert CardConstraints(colors=set(), mana_value=0).fallback_cost() == "{0}"


# --- ConstrainedGenerator with and without <COLORS> ---------------------------------


class _FakeTokenizer:
    def __init__(self, *, with_colors: bool):
        tokens = [
            START,
            END,
            *[v for k, v in FIELDS.items() if with_colors or k != "colors"],
        ]
        self._vocab = {t: i for i, t in enumerate(tokens)}

    def get_vocab(self):
        return self._vocab

    def convert_tokens_to_ids(self, token):
        return self._vocab.get(token, -1)


def test_sample_free_uses_colors_prefix_when_supported():
    gen = ConstrainedGenerator(None, _FakeTokenizer(with_colors=True))
    seen_prompts = []

    def fake_sample(prompt, n, temperature, stops, max_new_tokens=256):
        seen_prompts.append(prompt)
        return [
            (
                "Sky Knight <COST> {1}{W}{U} <TYPE> Creature — Knight <PT> 2/2 <TEXT> Flying. <RARITY> common",
                END,
            )
        ]

    gen._sample = fake_sample
    cards = gen.sample_free(
        CardConstraints(colors={"U", "W"}, card_type="Creature"),
        temperature=1.0,
        n=1,
        max_rounds=1,
    )
    assert len(cards) == 1
    assert not cards[0].forced
    assert seen_prompts == ["<START> <COLORS> WU <NAME>"]


def test_sample_free_combines_colors_and_name_without_duplicating_name_marker():
    gen = ConstrainedGenerator(None, _FakeTokenizer(with_colors=True))
    seen_prompts = []

    def fake_sample(prompt, n, temperature, stops, max_new_tokens=256):
        seen_prompts.append(prompt)
        return [
            (
                "{1}{W}{U} <TYPE> Creature — Knight <PT> 2/2 <TEXT> Flying. <RARITY> common",
                END,
            )
        ]

    gen._sample = fake_sample
    cards = gen.sample_free(
        CardConstraints(colors={"W", "U"}, name="Sky Knight"),
        temperature=1.0,
        n=1,
        max_rounds=1,
    )
    assert len(cards) == 1
    assert seen_prompts == ["<START> <COLORS> WU <NAME> Sky Knight <COST>"]


def test_sample_free_legacy_model_without_colors_keeps_old_prefix():
    gen = ConstrainedGenerator(None, _FakeTokenizer(with_colors=False))
    assert not gen.has_colors
    assert FIELDS["colors"] not in gen.marker_ids
    seen_prompts = []

    def fake_sample(prompt, n, temperature, stops, max_new_tokens=256):
        seen_prompts.append(prompt)
        return [
            (
                "<NAME> Sky Knight <COST> {1}{W}{U} <TYPE> Creature — Knight <PT> 2/2 <TEXT> Flying. <RARITY> common",
                END,
            )
        ]

    gen._sample = fake_sample
    gen.sample_free(
        CardConstraints(colors={"W", "U"}), temperature=1.0, n=1, max_rounds=1
    )
    assert seen_prompts == ["<START>"]


def test_sample_forced_starts_with_colors_when_supported():
    gen = ConstrainedGenerator(None, _FakeTokenizer(with_colors=True))
    seen_prompts = []

    def fake_sample(prompt, n, temperature, stops, max_new_tokens=256):
        seen_prompts.append(prompt)
        if prompt.endswith("<NAME>"):
            return [("Sky Knight", "<COST>")]
        if prompt.endswith("<COST>"):
            return [("{1}{W}{U}", "<TYPE>")]
        return [("<PT> 2/2 <TEXT> Flying. <RARITY> common", END)]

    gen._sample = fake_sample
    result = gen.sample_forced(
        CardConstraints(colors={"U", "W"}, card_type="Creature"), temperature=1.0
    )
    assert result.forced
    assert seen_prompts[0] == "<START> <COLORS> WU <NAME>"
    assert result.card["colors"] == "WU"
