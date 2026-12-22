"""Publishes a card model to Hugging Face Hub if it beats the published one.

    uv run python -m mtgforge.hub --model models/gpt2_cards_en --dry-run
    uv run python -m mtgforge.hub --model models/gpt2_cards_en

1. Evaluates the local model on the val split (mean val loss per token).
2. Reads `mtgforge.json` from the Hub repo: metrics and dataset fingerprint of the
   published model.
3. Only compares them if they are comparable: same base model (tokenizer) and same val
   split (fingerprint). Otherwise, --force is needed.
4. If it is better, uploads the fp16 weights with a model card and creates the vN tag.

The token comes from the MTGFORGE_HF_TOKEN environment variable (permission to create
repos and write to the ones it created). Reading the public repo needs no token.
"""

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from dataclasses import asdict, dataclass, field, fields
from datetime import UTC, datetime
from pathlib import Path

from mtgforge.data.build import load_cards
from mtgforge.data.format import card_to_text

HF_USER = "AlexDopico"
TOKEN_ENV = "MTGFORGE_HF_TOKEN"
META_FILE = "mtgforge.json"
# Minimum val loss improvement to publish: below this, it is noise.
MIN_DELTA = 0.002


def write_local_meta(model_dir, lang: str, base_model: str):
    """mtgforge.json next to the local weights: language and base model."""
    meta = {"lang": lang, "base_model": base_model}
    (Path(model_dir) / META_FILE).write_text(json.dumps(meta, indent=2) + "\n")


def read_local_meta(model_dir) -> dict:
    path = Path(model_dir) / META_FILE
    if not path.exists():
        raise SystemExit(
            f"{path} is missing: is this a model trained with mtgforge.gpt2.train?"
        )
    return json.loads(path.read_text())


def default_repo(lang: str) -> str:
    return f"{HF_USER}/mtgforge-gpt2-cards-{lang}"


@dataclass
class ModelMeta:
    """What is stored in the Hub's mtgforge.json next to the weights."""

    lang: str
    base_model: str
    val_loss: float
    dataset_fingerprint: str
    train_cards: int
    version: int = 0
    git_commit: str = ""
    published_at: str = ""
    # What changes in this version, and the history of all of them (most recent last).
    notes: str = ""
    changelog: list[dict] = field(default_factory=list)

    @classmethod
    def from_json(cls, data: dict) -> "ModelMeta":
        """Tolerates missing fields (old versions) and extra ones (future versions)."""
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in names})


def changelog_entry(meta: ModelMeta) -> dict:
    return {
        "version": meta.version,
        "published_at": meta.published_at,
        "val_loss": round(meta.val_loss, 4),
        "dataset_fingerprint": meta.dataset_fingerprint,
        "git_commit": meta.git_commit,
        "notes": meta.notes,
    }


def build_changelog(local: ModelMeta, remote: ModelMeta | None) -> list[dict]:
    """History of the published model plus the entry of `local`.

    Versions published before the changelog existed do not have it: their entry is
    rebuilt from their own metadata.
    """
    history = list(remote.changelog) if remote else []
    if remote and not any(e["version"] == remote.version for e in history):
        history.append(
            changelog_entry(remote) | {"notes": remote.notes or "Initial release."}
        )
    return history + [changelog_entry(local)]


def dataset_fingerprint(lang: str) -> str:
    """Fingerprint of the val split: if it changes (e.g. new Scryfall data), the val
    losses of two models are no longer comparable."""
    texts = sorted(card_to_text(c) for c in load_cards(lang, "val"))
    return hashlib.sha256("\n".join(texts).encode()).hexdigest()[:16]


@dataclass
class Decision:
    publish: bool
    reason: str


def decide(
    local: ModelMeta, remote: ModelMeta | None, force=False, min_delta=MIN_DELTA
) -> Decision:
    if remote is None:
        return Decision(True, "there is no published model")
    delta = remote.val_loss - local.val_loss
    comparison = (
        f"val loss {local.val_loss:.4f} vs. {remote.val_loss:.4f} (v{remote.version})"
    )
    comparable = (
        local.base_model == remote.base_model
        and local.dataset_fingerprint == remote.dataset_fingerprint
    )
    if not comparable:
        why = (
            "different base model"
            if local.base_model != remote.base_model
            else "different val split (rebuilt data)"
        )
        if force:
            return Decision(True, f"not comparable ({why}), but using --force")
        return Decision(False, f"not comparable ({why}); use --force to publish")
    if delta >= min_delta:
        return Decision(True, f"improvement: {comparison}")
    if force:
        return Decision(True, f"no improvement ({comparison}), but using --force")
    return Decision(
        False, f"not enough improvement: {comparison}, minimum delta {min_delta}"
    )


def changelog_table(changelog: list[dict]) -> str:
    """Markdown table, most recent version first. The val loss is only comparable
    between versions evaluated on the same val split (same fingerprint)."""
    if not changelog:
        return "No previous versions."
    rows = ["| Version | Date | Val loss | Notes |", "|---|---|---|---|"]
    for i, e in enumerate(changelog):
        new_split = (
            i > 0
            and e["dataset_fingerprint"] != changelog[i - 1]["dataset_fingerprint"]
        )
        loss = f"{e['val_loss']:.4f}" + (" (new val split)" if new_split else "")
        notes = " ".join(e.get("notes", "").split()).replace("|", "\\|")
        rows.insert(2, f"| v{e['version']} | {e['published_at']} | {loss} | {notes} |")
    return "\n".join(rows)


def model_card(meta: ModelMeta, repo_id: str) -> str:
    language = {"en": "English", "es": "Spanish"}.get(meta.lang, meta.lang)
    return f"""---
license: mit
language: {meta.lang}
base_model: {meta.base_model}
pipeline_tag: text-generation
library_name: transformers
tags:
- magic-the-gathering
- mtg
- card-generation
- gpt2
---

# MTG Nameforge · GPT-2 card generator ({language})

GPT-2 small fine-tuned to generate complete *Magic: The Gathering* cards (name, mana
cost, type line, rules text, power/toughness, rarity) from Scryfall's Oracle text.

Code: https://github.com/AlejandroDopico2/magic-card-name-generator

## Usage

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "{repo_id}"
tokenizer = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo)

inputs = tokenizer("<START> <NAME>", return_tensors="pt")
out = model.generate(
    **inputs, do_sample=True, temperature=0.8, top_p=0.95, max_new_tokens=256,
    pad_token_id=tokenizer.pad_token_id,
    eos_token_id=tokenizer.convert_tokens_to_ids("<END>"),
)
print(tokenizer.decode(out[0]))
```

Cards are serialized with field markers; `~` stands for the card's own name:

```
<START> <NAME> Lightning Bolt <COST> {{R}} <TYPE> Instant <TEXT> ~ deals 3 damage to any target. <RARITY> common <END>
```

The prompt can fix the beginning of the card, e.g.
`<START> <NAME> Abyssal Dragon <COST> {{4}}{{B}}{{R}}`.

## Training

| | |
|---|---|
| Base model | `{meta.base_model}` |
| Training cards | {meta.train_cards:,} (single-faced cards, one per Oracle ID) |
| Validation loss | {meta.val_loss:.4f} (mean per token, validation split) |
| Version | v{meta.version} · {meta.published_at} · code `{meta.git_commit or "?"}` |

Weights are stored in float16.

## Changelog

{changelog_table(meta.changelog)}

## Disclaimer

Unofficial fan project, not affiliated with or endorsed by Wizards of the Coast. Magic:
The Gathering card names and rules text are property of Wizards of the Coast. Card data
comes from [Scryfall](https://scryfall.com). The MIT license covers this model's weights
and code, not Wizards of the Coast's content.
"""


# --- What needs torch and the network -------------------------------------------


def evaluate_val_loss(model_dir: str, lang: str, batch_size: int = 32) -> float:
    """Mean val loss per token (padding tokens do not count)."""
    import torch
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        DataCollatorForLanguageModeling,
    )

    from mtgforge.gpt2.train import CardDataset

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32)
    model.to(device).eval()
    dataset = CardDataset(load_cards(lang, "val"), tokenizer)
    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, collate_fn=collator
    )

    total_loss, total_tokens = 0.0, 0
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(input_ids=batch["input_ids"]).logits[:, :-1]
            labels = batch["labels"][:, 1:]
            loss = torch.nn.functional.cross_entropy(
                logits.flatten(0, 1),
                labels.flatten(),
                ignore_index=-100,
                reduction="sum",
            )
            total_loss += loss.item()
            total_tokens += (labels != -100).sum().item()
    return total_loss / total_tokens


def fetch_remote_meta(repo_id: str, token: str | None) -> ModelMeta | None:
    """Metadata of the published model, or None if there is none yet."""
    from huggingface_hub import HfApi, hf_hub_download

    if not HfApi(token=token).file_exists(repo_id, META_FILE):
        return None
    # Without a fixed revision, hf_hub_download always resolves the last commit of main.
    path = hf_hub_download(repo_id, META_FILE, token=token)
    return ModelMeta.from_json(json.loads(Path(path).read_text()))


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def upload(model_dir: str, meta: ModelMeta, repo_id: str, token: str) -> str:
    """Uploads the fp16 weights, the model card and mtgforge.json, and creates the vN tag."""
    import torch
    from huggingface_hub import HfApi
    from transformers import AutoModelForCausalLM, AutoTokenizer

    api = HfApi(token=token)
    api.create_repo(repo_id, repo_type="model", private=False, exist_ok=True)

    with tempfile.TemporaryDirectory() as staging:
        model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float16)
        model.save_pretrained(staging)
        AutoTokenizer.from_pretrained(model_dir).save_pretrained(staging)
        Path(staging, META_FILE).write_text(json.dumps(asdict(meta), indent=2) + "\n")
        Path(staging, "README.md").write_text(model_card(meta, repo_id))
        commit = api.upload_folder(
            repo_id=repo_id,
            folder_path=staging,
            commit_message=f"v{meta.version}: val loss {meta.val_loss:.4f}",
            commit_description=meta.notes or None,
        )
    api.create_tag(repo_id, tag=f"v{meta.version}", revision=commit.oid)
    return commit.commit_url


def publish(
    model_dir: str,
    repo_id: str | None = None,
    force: bool = False,
    dry_run: bool = False,
    min_delta: float = MIN_DELTA,
    notes: str = "",
) -> bool:
    """Publishes `model_dir` if it beats the one on the Hub. Returns whether it did.

    `notes` explains what changes in this version: it goes to the changelog of the model
    card and to the commit description on the Hub. Required with --force.
    """
    if force and not notes.strip():
        raise SystemExit("--force needs an explanation in --notes")
    local_meta = read_local_meta(model_dir)
    lang, base_model = local_meta["lang"], local_meta["base_model"]
    repo_id = repo_id or default_repo(lang)
    token = os.environ.get(TOKEN_ENV)
    if not token and not dry_run:
        raise SystemExit(f"Missing token: set {TOKEN_ENV} (or use --dry-run)")

    print(f"Evaluating {model_dir} on the val split ({lang})...")
    local = ModelMeta(
        lang=lang,
        base_model=base_model,
        val_loss=evaluate_val_loss(model_dir, lang),
        dataset_fingerprint=dataset_fingerprint(lang),
        train_cards=len(load_cards(lang, "train")),
    )
    remote = fetch_remote_meta(repo_id, token)
    decision = decide(local, remote, force=force, min_delta=min_delta)
    print(f"{repo_id}: {decision.reason}")
    if not decision.publish:
        return False

    local.version = (remote.version if remote else 0) + 1
    local.git_commit = git_commit()
    local.published_at = datetime.now(UTC).strftime("%Y-%m-%d")
    local.notes = notes.strip()
    local.changelog = build_changelog(local, remote)
    if dry_run:
        print(f"[dry-run] It would be published as v{local.version}:")
        print(json.dumps(asdict(local), indent=2))
        return False
    url = upload(model_dir, local, repo_id, token)
    print(f"Published v{local.version}: {url}")
    return True


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", default="models/gpt2_cards_en")
    parser.add_argument("--repo", help="Default: AlexDopico/mtgforge-gpt2-cards-<lang>")
    parser.add_argument(
        "--force", action="store_true", help="Publish even if it does not improve"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Evaluate and compare, without uploading"
    )
    parser.add_argument("--min-delta", type=float, default=MIN_DELTA)
    parser.add_argument(
        "--notes",
        default="",
        help="What changes in this version (required with --force)",
    )
    args = parser.parse_args()
    publish(args.model, args.repo, args.force, args.dry_run, args.min_delta, args.notes)


if __name__ == "__main__":
    main()
