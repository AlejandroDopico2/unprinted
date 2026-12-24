import json

import pytest

from unprinted import space
from unprinted.data.format import card_to_text

CARD = {
    "split": "train",
    "name": "Grizzly Bears",
    "mana_cost": "{1}{G}",
    "type_line": "Creature — Bear",
    "text": "",
    "power": "2",
    "toughness": "2",
    "rarity": "common",
    "flavor_text": "Not needed",
    "artist": "Nor this",
}


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.setattr(space, "version", lambda package: "1.2.3+cu128")
    rows = [CARD, CARD | {"split": "test", "name": "Held Out"}]
    (tmp_path / "cards_en.jsonl").write_text("\n".join(map(json.dumps, rows)))
    (tmp_path / "rnn.pt").write_bytes(b"weights")
    out = tmp_path / "space"
    out.mkdir()
    (out / "old.txt").write_text("from a previous build")
    return space.build(out, tmp_path, tmp_path / "rnn.pt", gradio_version="6.0.0")


def test_has_what_the_app_reads(folder):
    for path in [
        "app.py",
        "app/gradio_app.py",
        "src/unprinted/gpt2/selection.py",
        "models/rnn_names_en.pt",
    ]:
        assert (folder / path).exists(), path
    assert not (folder / "old.txt").exists()
    assert "sdk_version: 6.0.0" in (folder / "README.md").read_text()


def test_only_train_cards_and_needed_fields(folder):
    lines = (folder / "data/processed/cards_en.jsonl").read_text().splitlines()
    cards = [json.loads(line) for line in lines]
    assert [c["name"] for c in cards] == ["Grizzly Bears"]
    assert "artist" not in cards[0]


def test_trimmed_card_is_serialized_the_same():
    assert card_to_text(space.trim(CARD)) == card_to_text(CARD)


def test_requirements_without_local_build(folder):
    assert "torch==1.2.3\n" in (folder / "requirements.txt").read_text()
