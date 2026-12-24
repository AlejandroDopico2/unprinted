"""Votes of a person on the generated cards: what the demo saves with 👍 / 👎.

One JSON per line in data/feedback/votes.jsonl (local, not in git). They will be used to
check whether a score agrees with a person, and as good/bad examples for DPO.
"""

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from unprinted.paths import DATA_DIR

VOTES_PATH = DATA_DIR / "feedback" / "votes.jsonl"


def save_vote(
    raw: str,
    card: dict,
    good: bool | None,
    reason: str = "",
    path: Path = VOTES_PATH,
    **context,
) -> None:
    """Appends a vote. `good=None` withdraws it. `raw` is the generated sequence, and
    identifies the card; `context` is whatever is worth saving (score, temperature...).

    Nothing is ever rewritten: voting again on a card adds a line, and load_votes keeps
    the last one.
    """
    vote = {
        "id": hashlib.sha1(raw.encode()).hexdigest()[:12],
        "time": datetime.now(UTC).isoformat(timespec="seconds"),
        "good": good,
        "reason": reason.strip(),
        "card": card,
        "raw": raw,
        **context,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(vote, ensure_ascii=False) + "\n")


def load_votes(path: Path = VOTES_PATH) -> list[dict]:
    """The last vote of each card, without the withdrawn ones."""
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        last = {vote["id"]: vote for vote in map(json.loads, f)}
    return [vote for vote in last.values() if vote["good"] is not None]
