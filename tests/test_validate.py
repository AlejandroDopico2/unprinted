import pytest

from mtgforge.card import Card
from mtgforge.eval.validate import RULES, Violation, cost_problem, validate

# --- Cartas reales que no deben dar ninguna infracción hard -------------------------

BEARS = Card(
    name="Grizzly Bears", mana_cost="{1}{G}", type_line="Creature — Bear", pt="2/2"
)
SHOCK = Card(
    name="Shock",
    mana_cost="{R}",
    type_line="Instant",
    text="Shock deals 2 damage to any target.",
)
FOREST = Card(name="Forest", type_line="Basic Land — Forest", text="({T}: Add {G}.)")
ORNITHOPTER = Card(
    name="Ornithopter",
    mana_cost="{0}",
    type_line="Artifact Creature — Thopter",
    pt="0/2",
    text="Flying",
)
LILIANA = Card(
    name="Liliana of the Veil",
    mana_cost="{1}{B}{B}",
    type_line="Legendary Planeswalker — Liliana",
    loyalty="3",
)
SMUGGLERS_COPTER = Card(
    name="Smuggler's Copter",
    mana_cost="{2}",
    type_line="Artifact — Vehicle",
    pt="3/3",
    text="Flying\nCrew 1",
)
TARMOGOYF = Card(
    name="Tarmogoyf", mana_cost="{1}{G}", type_line="Creature — Lhurgoyf", pt="*/1+*"
)
DRYAD_ARBOR = Card(
    name="Dryad Arbor", type_line="Land Creature — Forest Dryad", pt="1/1"
)
# Sin coste de verdad: se juega con suspend. Es legal, por eso la regla es soft.
ANCESTRAL_VISION = Card(
    name="Ancestral Vision",
    type_line="Sorcery",
    text="Suspend 4—{U}\nTarget player draws three cards.",
)

VALID = [BEARS, SHOCK, FOREST, ORNITHOPTER, LILIANA, SMUGGLERS_COPTER, TARMOGOYF]


def rules_of(card: Card) -> list[str]:
    return [v.rule for v in validate(card)]


def hard_rules_of(card: Card) -> list[str]:
    return [v.rule for v in validate(card) if v.severity == "hard"]


@pytest.mark.parametrize("card", VALID, ids=lambda c: c.name)
def test_real_cards_are_valid(card):
    assert validate(card) == []


def test_land_creature_has_pt_and_no_cost():
    # Dryad Arbor es tierra y criatura: F/R sí, coste no. No debe saltar nada.
    assert validate(DRYAD_ARBOR) == []


def test_card_without_cost_is_only_soft():
    assert rules_of(ANCESTRAL_VISION) == ["structure.nonland_without_cost"]
    assert hard_rules_of(ANCESTRAL_VISION) == []


# --- Una carta rota por regla -------------------------------------------------------


@pytest.mark.parametrize(
    ("card", "expected"),
    [
        (
            Card(name="Bolt Elemental", type_line="Instant", pt="3/1", mana_cost="{R}"),
            "structure.pt_without_creature",
        ),
        (
            Card(name="Bears", mana_cost="{1}{G}", type_line="Creature — Bear"),
            "structure.creature_without_pt",
        ),
        (
            Card(name="Jace", mana_cost="{2}{U}", type_line="Planeswalker — Jace"),
            "structure.planeswalker_without_loyalty",
        ),
        (
            Card(
                name="Loyal Hound",
                mana_cost="{1}{W}",
                type_line="Enchantment",
                loyalty="3",
            ),
            "structure.loyalty_without_planeswalker",
        ),
        (
            Card(name="Island Shrine", mana_cost="{2}", type_line="Land"),
            "structure.land_with_cost",
        ),
        (
            # {0} también es un coste: una tierra no puede tenerlo.
            Card(name="Free Island", mana_cost="{0}", type_line="Land"),
            "structure.land_with_cost",
        ),
        (
            Card(name="Free Bear", type_line="Creature — Bear", pt="2/2"),
            "structure.nonland_without_cost",
        ),
        (
            Card(name="Bear", mana_cost="{1}{G}", type_line="— Bear"),
            "structure.missing_type",
        ),
        (
            Card(name="Bear", mana_cost="{1}{G}", type_line="Summon — Bear"),
            "structure.unknown_type",
        ),
        (
            Card(
                name="Bear", mana_cost="{1}{G}", type_line="Creature — Bear", pt="2/x"
            ),
            "structure.malformed_pt",
        ),
        (
            Card(
                name="Jace",
                mana_cost="{2}{U}",
                type_line="Planeswalker — Jace",
                loyalty="three",
            ),
            "structure.malformed_loyalty",
        ),
        (
            Card(
                name="Bear", mana_cost="{G}{1}", type_line="Creature — Bear", pt="2/2"
            ),
            "structure.malformed_cost",
        ),
    ],
    ids=lambda x: x if isinstance(x, str) else "",
)
def test_each_rule_fires_alone(card, expected):
    assert rules_of(card) == [expected]


def test_messages_include_the_offending_data():
    [v] = validate(Card(name="Bolt", type_line="Instant", pt="3/1", mana_cost="{R}"))
    assert "3/1" in v.message and "Instant" in v.message
    [v] = validate(Card(name="Shrine", mana_cost="{2}", type_line="Land"))
    assert "{2}" in v.message


# --- Contrato del registro de reglas ------------------------------------------------


def test_rules_are_registered_with_unique_ids_and_valid_severity():
    broken = [
        Card(type_line="Instant", pt="3/1", mana_cost="{R}"),
        Card(type_line="Creature — Bear", mana_cost="{G}"),
        Card(type_line="Planeswalker — Jace", mana_cost="{U}"),
        Card(type_line="Enchantment", loyalty="3", mana_cost="{W}"),
        Card(type_line="Land", mana_cost="{2}"),
        Card(type_line="Sorcery"),
        Card(type_line="— Elf", mana_cost="{G}"),
        Card(type_line="Summon — Elf", mana_cost="{G}"),
        Card(type_line="Creature — Elf", mana_cost="{G}", pt="1"),
        Card(type_line="Planeswalker — Jace", mana_cost="{U}", loyalty="?"),
        Card(type_line="Instant", mana_cost="{Q}"),
    ]
    seen = {v.rule: v for card in broken for v in validate(card)}
    assert len(seen) == len(RULES), "cada regla debería dispararse con alguna carta"
    assert all(v.rule.startswith("structure.") for v in seen.values())
    assert all(v.severity in {"hard", "soft"} for v in seen.values())


def test_violation_is_hashable():
    # Para poder contarlas con Counter y meterlas en sets en las métricas.
    v = Violation("structure.x", "hard", "msg")
    assert len({v, Violation("structure.x", "hard", "msg")}) == 1


def test_validate_does_not_crash_on_truncated_cards():
    for card in [Card(), Card(name="Dragon"), Card(type_line="Crea"), Card(pt="3")]:
        assert isinstance(validate(card), list)


@pytest.mark.parametrize(
    "cost",
    [
        "{R}",
        "{X}{2}{R}{R}",
        "{X}{X}{G}",
        "{0}",
        "{16}",
        "{2/W}{2/W}",
        "{G/U/P}",
        "{C/W}",
        "{B/P}{B/P}",
        "{S}{S}",
        "{R}{W}",
        "{W}{U}{B}{R}{G}",
    ],
)
def test_valid_costs(cost):
    assert cost_problem(cost) is None


@pytest.mark.parametrize(
    ("cost", "problem"),
    [
        ("{2}R", "text outside"),
        ("2", "text outside"),
        ("{Q}", "invalid symbol {Q}"),
        ("{}", "invalid symbol {}"),
        ("{U/W}", "invalid symbol {U/W}"),  # orden no canónico: es {W/U}
        ("{R/R}", "invalid symbol"),
        ("{R}{2}", "must come first"),
        ("{2}{X}{R}", "must come first"),
        ("{1}{1}{G}", "more than one generic"),
        ("{0}{R}", "{0} combined"),
    ],
)
def test_malformed_costs(cost, problem):
    assert problem in (cost_problem(cost) or "")


# --- Casos de generaciones truncadas o raras -----------------------------------------


def test_spacecraft_with_pt_is_valid():
    spacecraft = Card(
        name="Some Spacecraft",
        mana_cost="{3}",
        type_line="Artifact — Spacecraft",
        pt="5/5",
        text="Station",
    )
    assert hard_rules_of(spacecraft) == []


def test_card_without_type_is_hard():
    # Una generación cortada antes de <TYPE>.
    assert hard_rules_of(Card(name="Dragon", mana_cost="{4}{R}")) == [
        "structure.missing_type"
    ]


def test_malformed_pt_is_hard():
    # "3" no es una F/R válida: card.pt tiene algo pero card.power es None.
    bad = Card(name="X", mana_cost="{2}", type_line="Creature — Elf", pt="3")
    assert hard_rules_of(bad) == ["structure.malformed_pt"]


def test_check_report_counts_and_formats():
    from mtgforge.eval.check import check

    report = check(
        [BEARS, SHOCK, ANCESTRAL_VISION, Card(type_line="Land", mana_cost="{2}")], "t"
    )
    assert (report.total, report.with_hard, report.with_any) == (4, 1, 2)
    text = report.format()
    assert "t · 4 cartas" in text and "25.00 %" in text
    # Las hard van antes que las soft.
    assert text.index("structure.land_with_cost") < text.index(
        "structure.nonland_without_cost"
    )


def test_check_cli_sources():
    from mtgforge.eval.check import parse_args

    assert parse_args([]).split == "test" and parse_args([]).generate is None
    args = parse_args(["--generate", "500", "--model", "m", "--temperature", "1.0"])
    assert (args.generate, args.model, args.temperature, args.split) == (
        500,
        "m",
        1.0,
        None,
    )
    for bad in (
        ["--split", "test", "--generate", "10"],  # dos fuentes a la vez
        ["--temperature", "1.0"],  # opción de generación sin --generate
        ["--generate", "0"],
    ):
        with pytest.raises(SystemExit):
            parse_args(bad)


def test_card_from_generated_text():
    from mtgforge.eval.check import card_from_text

    text = "<START> <NAME> Shock <COST> {R} <TYPE> Instant <TEXT> ~ deals 2 damage to any target. <RARITY> common <END>"
    card = card_from_text(text)
    assert card.name == "Shock" and card.types == {"Instant"}
    assert card.text == "Shock deals 2 damage to any target."
    # Truncada: no peta, y el validador la marca.
    assert validate(card_from_text("<START> <NAME> Dragon <COST> {4}{R}")) != []


def test_one_line_messages():
    from mtgforge.eval.check import one_line

    assert one_line("a\n\nb") == "a ⏎ b"
    assert len(one_line("x" * 500)) == 110
