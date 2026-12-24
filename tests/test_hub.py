import pytest

from unprinted.hub import (
    ModelMeta,
    build_changelog,
    changelog_table,
    decide,
    default_repo,
    model_card,
    read_local_meta,
    write_local_meta,
)

BASE = ModelMeta(
    lang="en",
    base_model="openai-community/gpt2",
    val_loss=0.90,
    dataset_fingerprint="abc",
    train_cards=28382,
    version=1,
)


def meta(**changes) -> ModelMeta:
    return ModelMeta(**{**BASE.__dict__, **changes})


def test_publishes_when_nothing_is_published():
    assert decide(meta(), None).publish


def test_publishes_only_real_improvements():
    assert decide(meta(val_loss=0.85), BASE).publish
    assert not decide(meta(val_loss=0.899), BASE).publish  # noise
    assert not decide(meta(val_loss=0.95), BASE).publish
    assert decide(meta(val_loss=0.95), BASE, force=True).publish


@pytest.mark.parametrize(
    "changes",
    [{"dataset_fingerprint": "otro"}, {"base_model": "datificate/gpt2-small-spanish"}],
)
def test_incomparable_models_need_force(changes):
    candidate = meta(val_loss=0.5, **changes)
    decision = decide(candidate, BASE)
    assert not decision.publish and "not comparable" in decision.reason
    assert decide(candidate, BASE, force=True).publish


def test_local_meta_roundtrip(tmp_path):
    write_local_meta(tmp_path, "en", "openai-community/gpt2")
    assert read_local_meta(tmp_path) == {
        "lang": "en",
        "base_model": "openai-community/gpt2",
    }
    with pytest.raises(SystemExit):
        read_local_meta(tmp_path / "no-existe")


def test_model_card():
    card = model_card(meta(version=3, published_at="2026-12-12"), default_repo("en"))
    assert card.startswith("---\nlicense: mit\nlanguage: en\n")
    assert "base_model: openai-community/gpt2" in card
    assert 'repo = "AlexDopico/mtgforge-gpt2-cards-en"' in card
    assert "{R}" in card and "{{" not in card
    assert "v3 · 2026-12-12" in card


def test_meta_tolerates_old_and_future_json():
    old = {k: v for k, v in BASE.__dict__.items() if k not in ("notes", "changelog")}
    assert ModelMeta.from_json(old).changelog == []
    assert ModelMeta.from_json({**old, "unknown": 1}).val_loss == 0.90


def test_changelog_reconstructs_versions_published_without_it():
    v1 = meta(published_at="2026-12-01")
    v2 = meta(version=2, val_loss=0.88, dataset_fingerprint="def", notes="Clean data")
    history = build_changelog(v2, v1)
    assert [e["version"] for e in history] == [1, 2]
    assert history[0]["notes"] == "Initial release."
    v3 = meta(version=3, notes="More epochs")
    v2.changelog = history
    assert [e["version"] for e in build_changelog(v3, v2)] == [1, 2, 3]
    assert [e["version"] for e in build_changelog(v1, None)] == [1]


def test_changelog_table_newest_first_and_marks_new_split():
    v1 = meta(published_at="2026-12-01")
    v2 = meta(version=2, dataset_fingerprint="def", notes="a | b\nc")
    table = changelog_table(build_changelog(v2, v1))
    rows = table.splitlines()
    assert rows[2].startswith("| v2 ") and rows[3].startswith("| v1 ")
    assert "(new val split)" in rows[2] and "a \\| b c" in rows[2]
    assert changelog_table([]) == "No previous versions."
