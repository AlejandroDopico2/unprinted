"""Votes on the generated cards (feedback.py)."""

from unprinted.feedback import load_votes, save_vote

ZAP = {"name": "Zap", "text": "Zap — “deals” 2 damage."}


def test_load_votes_without_a_file(tmp_path):
    assert load_votes(tmp_path / "votes.jsonl") == []


def test_save_and_load(tmp_path):
    path = tmp_path / "new" / "votes.jsonl"
    save_vote("raw zap", ZAP, True, " fun ", path, score=0.5)
    (vote,) = load_votes(path)
    assert vote["card"] == ZAP
    assert vote["raw"] == "raw zap"
    assert vote["good"] is True
    assert vote["reason"] == "fun"
    assert vote["score"] == 0.5


def test_the_last_vote_of_each_card_counts(tmp_path):
    path = tmp_path / "votes.jsonl"
    save_vote("raw zap", ZAP, True, path=path)
    save_vote("raw bear", {"name": "Bear"}, True, path=path)
    save_vote("raw zap", ZAP, False, "too weak", path)
    assert [(v["card"]["name"], v["good"], v["reason"]) for v in load_votes(path)] == [
        ("Zap", False, "too weak"),
        ("Bear", True, ""),
    ]


def test_withdrawn_votes_do_not_count(tmp_path):
    path = tmp_path / "votes.jsonl"
    save_vote("raw zap", ZAP, True, path=path)
    save_vote("raw zap", ZAP, None, path=path)
    assert load_votes(path) == []
