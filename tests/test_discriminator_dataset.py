"""Specification of discriminator/dataset.py (TDD: these tests come first)."""

import pytest

from unprinted.card import Card
from unprinted.data.format import END, START
from unprinted.discriminator.dataset import (
    FAKE_LABEL,
    REAL_LABEL,
    build_examples,
    format_for_discriminator,
    generate_negatives,
    load_dataset,
    save_dataset,
)
from unprinted.eval.colorpie import ColorPie, learn_pie
from unprinted.eval.novelty import NoveltyIndex

BOLT_CARD = Card(
    name="Lightning Bolt",
    mana_cost="{R}",
    type_line="Instant",
    text="Lightning Bolt deals 3 damage to any target.",
    rarity="common",
)
BOLT_DICT = {
    "name": "Lightning Bolt",
    "mana_cost": "{R}",
    "type_line": "Instant",
    "text": "Lightning Bolt deals 3 damage to any target.",
    "rarity": "common",
}
BEAR_CARD = Card(
    name="Forest Scout",
    mana_cost="{1}{G}",
    type_line="Creature — Elf",
    pt="2/2",
    text="When Forest Scout enters, gain 2 life.",
    rarity="common",
)
BEAR_DICT = {
    "name": "Forest Scout",
    "mana_cost": "{1}{G}",
    "type_line": "Creature — Elf",
    "power": "2",
    "toughness": "2",
    "text": "When Forest Scout enters, gain 2 life.",
    "rarity": "common",
}
LEGENDARY = Card(
    name="Geralf, Visionary Stitcher",
    mana_cost="{2}{U}",
    type_line="Legendary Creature — Human Wizard",
    pt="1/4",
    text="Sacrifice another creature: Geralf creates a Zombie token.",
    rarity="rare",
)


# --- format_for_discriminator ---


def test_format_drops_start_end_and_name_by_default():
    text = format_for_discriminator(BOLT_CARD)
    assert START not in text
    assert END not in text
    assert "<NAME>" not in text
    assert "Lightning Bolt" not in text
    assert "<COST> {R}" in text
    assert "<TYPE> Instant" in text
    assert "<TEXT> ~ deals 3 damage to any target." in text
    assert "<RARITY> common" in text


def test_format_can_include_name_for_ablations():
    text = format_for_discriminator(BOLT_CARD, include_name=True)
    assert "<NAME> Lightning Bolt" in text
    assert START not in text
    assert END not in text


def test_format_card_and_dict_match():
    assert format_for_discriminator(BOLT_CARD) == format_for_discriminator(BOLT_DICT)
    assert format_for_discriminator(BEAR_CARD) == format_for_discriminator(BEAR_DICT)
    assert "<PT> 2/2" in format_for_discriminator(BEAR_DICT)


def test_format_replaces_legendary_short_name_with_tilde():
    text = format_for_discriminator(LEGENDARY)
    assert "Geralf" not in text
    assert "~ creates a Zombie token." in text


def test_format_omits_empty_fields_and_handles_vanilla_cards():
    text = format_for_discriminator(BOLT_CARD)
    assert "<PT>" not in text
    assert "<LOYALTY>" not in text
    assert "<DEFENSE>" not in text
    assert text == text.strip()

    vanilla = Card(
        "Grizzly Bears", "{1}{G}", "Creature — Bear", pt="2/2", rarity="common"
    )
    v_text = format_for_discriminator(vanilla)
    assert "<TEXT>" not in v_text
    assert "<PT> 2/2" in v_text


def test_format_preserves_field_order():
    text = format_for_discriminator(BEAR_CARD)
    positions = [
        text.index(m) for m in ("<COST>", "<TYPE>", "<PT>", "<TEXT>", "<RARITY>")
    ]
    assert positions == sorted(positions)


# --- build_examples ---


def test_build_examples_balances_classes_and_sets_schema():
    reals = [BOLT_CARD, BEAR_CARD, LEGENDARY]
    fakes = [
        Card(
            "Ash Drake",
            "{2}{R}",
            "Creature — Drake",
            pt="2/2",
            text="Flying.",
            rarity="common",
        ),
        Card("Mist Ward", "{U}", "Instant", text="Draw a card.", rarity="common"),
    ]
    rows = build_examples(reals, fakes, split="train", seed=42)

    assert len(rows) == 4  # 2 real + 2 fake
    assert sum(r["label"] == REAL_LABEL for r in rows) == 2
    assert sum(r["label"] == FAKE_LABEL for r in rows) == 2
    for row in rows:
        assert set(row) >= {"text", "label", "split", "source", "name"}
        assert row["split"] == "train"
        assert row["source"] == ("real" if row["label"] == REAL_LABEL else "generated")
        assert "<NAME>" not in row["text"]


def test_build_examples_is_deterministic_by_seed():
    reals = [BOLT_CARD, BEAR_CARD, LEGENDARY]
    fakes = [
        Card("Fake A", "{R}", "Instant", text="Draw a card.", rarity="common"),
        Card("Fake B", "{U}", "Instant", text="Draw a card.", rarity="common"),
        Card("Fake C", "{G}", "Instant", text="Draw a card.", rarity="common"),
    ]
    first = build_examples(reals, fakes, split="val", seed=7)
    second = build_examples(reals, fakes, split="val", seed=7)
    other = build_examples(reals, fakes, split="val", seed=99)

    assert first == second
    assert [r["name"] for r in first] != [r["name"] for r in other]


@pytest.mark.parametrize("reals,fakes", [([], [BOLT_CARD]), ([BOLT_CARD], [])])
def test_build_examples_rejects_empty_side(reals, fakes):
    with pytest.raises(ValueError):
        build_examples(reals, fakes, split="train")


# --- save_dataset / load_dataset ---


def test_save_and_load_dataset_roundtrip_and_split_filter(tmp_path):
    path = tmp_path / "nested" / "discriminator.jsonl"
    rows = [
        {
            "text": "<COST> {R}",
            "label": 1,
            "split": "train",
            "source": "real",
            "name": "A",
        },
        {
            "text": "<COST> {U}",
            "label": 0,
            "split": "val",
            "source": "generated",
            "name": "B",
        },
        {
            "text": "<COST> {G}",
            "label": 1,
            "split": "test",
            "source": "real",
            "name": "C",
        },
    ]
    out = save_dataset(rows, path)
    assert out == path
    assert load_dataset(path=path) == rows
    assert load_dataset(split="val", path=path) == [rows[1]]
    assert load_dataset(split="missing", path=path) == []


# --- generate_negatives ---


def _tiny_index_and_pie() -> tuple[NoveltyIndex, ColorPie]:
    train = [
        BOLT_CARD,
        Card("Grizzly Bears", "{1}{G}", "Creature — Bear", pt="2/2", rarity="common"),
        Card(
            "Divination", "{2}{U}", "Sorcery", text="Draw two cards.", rarity="common"
        ),
    ]
    return NoveltyIndex(train), learn_pie(train, min_count=1)


def test_generate_negatives_zero_does_not_call_generator():
    index, pie = _tiny_index_and_pie()
    calls = 0

    def gen(count: int) -> list[Card]:
        nonlocal calls
        calls += 1
        return []

    assert generate_negatives(0, index=index, pie=pie, generator=gen) == []
    assert calls == 0


def test_generate_negatives_filters_invalid_and_copied_cards():
    index, pie = _tiny_index_and_pie()
    # Malformed (creature without P/T), name copy ("Lightning Bolt"), and a valid novel card.
    malformed = Card(
        "Broken Elf", "{G}", "Creature — Elf", text="Flying.", rarity="common"
    )
    copied_name = Card(
        "Lightning Bolt", "{1}{R}", "Sorcery", text="Scry 2.", rarity="common"
    )
    valid = Card(
        "Cinder Spark",
        "{1}{R}",
        "Sorcery",
        text="Scry 2, then exile the top card of your library.",
        rarity="common",
    )
    batches = iter([[malformed, copied_name, valid], [malformed, valid]])

    result = generate_negatives(
        2,
        index=index,
        pie=pie,
        generator=lambda count: next(batches),
        filter_cards=True,
        batch_size=3,
    )
    assert len(result) == 2
    assert all(c.name == "Cinder Spark" for c in result)


def test_generate_negatives_without_filter_accepts_raw_cards():
    index, pie = _tiny_index_and_pie()
    malformed = Card(
        "Broken Elf", "{G}", "Creature — Elf", text="Flying.", rarity="common"
    )

    result = generate_negatives(
        2,
        index=index,
        pie=pie,
        generator=lambda count: [malformed] * count,
        filter_cards=False,
        batch_size=2,
    )
    assert len(result) == 2


def test_generate_negatives_respects_max_batches_cap():
    index, pie = _tiny_index_and_pie()
    malformed = Card(
        "Broken Elf", "{G}", "Creature — Elf", text="Flying.", rarity="common"
    )
    calls = 0

    def gen(count: int) -> list[Card]:
        nonlocal calls
        calls += 1
        return [malformed] * count

    result = generate_negatives(
        5,
        index=index,
        pie=pie,
        generator=gen,
        filter_cards=True,
        batch_size=2,
        max_batches=3,
    )
    assert result == []
    assert calls == 3
