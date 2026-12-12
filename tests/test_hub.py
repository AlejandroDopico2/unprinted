import pytest

from mtgforge.hub import (
    ModelMeta,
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
    assert not decide(meta(val_loss=0.899), BASE).publish  # ruido
    assert not decide(meta(val_loss=0.95), BASE).publish
    assert decide(meta(val_loss=0.95), BASE, force=True).publish


@pytest.mark.parametrize(
    "changes",
    [{"dataset_fingerprint": "otro"}, {"base_model": "datificate/gpt2-small-spanish"}],
)
def test_incomparable_models_need_force(changes):
    candidate = meta(val_loss=0.5, **changes)
    decision = decide(candidate, BASE)
    assert not decision.publish and "no comparable" in decision.reason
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
