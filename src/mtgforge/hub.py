"""Publica un modelo de cartas en Hugging Face Hub si mejora al publicado.

    uv run python -m mtgforge.hub --model models/gpt2_cards_en --dry-run
    uv run python -m mtgforge.hub --model models/gpt2_cards_en

1. Evalúa el modelo local en el split val (val loss media por token).
2. Lee `mtgforge.json` del repo del Hub: métricas y huella del dataset del modelo publicado.
3. Solo compara si son comparables: mismo modelo base (tokenizador) y mismo split val
   (huella). Si no, hace falta --force.
4. Si mejora, sube los pesos en fp16 con una model card y crea el tag vN.

El token sale de la variable de entorno MTGFORGE_HF_TOKEN (permiso para crear repos y
escribir en los creados por él). Leer el repo público no necesita token.
"""

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from mtgforge.data.build import load_cards
from mtgforge.data.format import card_to_text

HF_USER = "AlexDopico"
TOKEN_ENV = "MTGFORGE_HF_TOKEN"
META_FILE = "mtgforge.json"
# Mejora mínima de val loss para publicar: por debajo es ruido.
MIN_DELTA = 0.002


def write_local_meta(model_dir, lang: str, base_model: str):
    """mtgforge.json junto a los pesos locales: idioma y modelo base."""
    meta = {"lang": lang, "base_model": base_model}
    (Path(model_dir) / META_FILE).write_text(json.dumps(meta, indent=2) + "\n")


def read_local_meta(model_dir) -> dict:
    path = Path(model_dir) / META_FILE
    if not path.exists():
        raise SystemExit(
            f"Falta {path}: ¿es un modelo entrenado con mtgforge.gpt2.train?"
        )
    return json.loads(path.read_text())


def default_repo(lang: str) -> str:
    return f"{HF_USER}/mtgforge-gpt2-cards-{lang}"


@dataclass
class ModelMeta:
    """Lo que se guarda en mtgforge.json del Hub junto a los pesos."""

    lang: str
    base_model: str
    val_loss: float
    dataset_fingerprint: str
    train_cards: int
    version: int = 0
    git_commit: str = ""
    published_at: str = ""


def dataset_fingerprint(lang: str) -> str:
    """Huella del split val: si cambia (p. ej. datos nuevos de Scryfall), las val loss
    de dos modelos ya no son comparables."""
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
        return Decision(True, "no hay ningún modelo publicado")
    delta = remote.val_loss - local.val_loss
    comparison = f"val loss {local.val_loss:.4f} frente a {remote.val_loss:.4f} (v{remote.version})"
    comparable = (
        local.base_model == remote.base_model
        and local.dataset_fingerprint == remote.dataset_fingerprint
    )
    if not comparable:
        why = (
            "otro modelo base"
            if local.base_model != remote.base_model
            else "otro split val (datos reconstruidos)"
        )
        if force:
            return Decision(True, f"no comparable ({why}), pero con --force")
        return Decision(False, f"no comparable ({why}); usa --force para publicar")
    if delta >= min_delta:
        return Decision(True, f"mejora: {comparison}")
    if force:
        return Decision(True, f"no mejora ({comparison}), pero con --force")
    return Decision(
        False, f"no mejora lo suficiente: {comparison}, delta mínimo {min_delta}"
    )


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

## Disclaimer

Unofficial fan project, not affiliated with or endorsed by Wizards of the Coast. Magic:
The Gathering card names and rules text are property of Wizards of the Coast. Card data
comes from [Scryfall](https://scryfall.com). The MIT license covers this model's weights
and code, not Wizards of the Coast's content.
"""


# --- Lo que necesita torch y la red ---------------------------------------------


def evaluate_val_loss(model_dir: str, lang: str, batch_size: int = 32) -> float:
    """Val loss media por token (los tokens de padding no cuentan)."""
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
    """Metadatos del modelo publicado, o None si todavía no hay ninguno."""
    from huggingface_hub import HfApi, hf_hub_download

    if not HfApi(token=token).file_exists(repo_id, META_FILE):
        return None
    # Sin revisión fija, hf_hub_download resuelve siempre el último commit de main.
    path = hf_hub_download(repo_id, META_FILE, token=token)
    return ModelMeta(**json.loads(Path(path).read_text()))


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
    """Sube los pesos en fp16, la model card y mtgforge.json, y crea el tag vN."""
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
        )
    api.create_tag(repo_id, tag=f"v{meta.version}", revision=commit.oid)
    return commit.commit_url


def publish(
    model_dir: str,
    repo_id: str | None = None,
    force: bool = False,
    dry_run: bool = False,
    min_delta: float = MIN_DELTA,
) -> bool:
    """Publica `model_dir` si mejora al del Hub. Devuelve si lo ha publicado."""
    local_meta = read_local_meta(model_dir)
    lang, base_model = local_meta["lang"], local_meta["base_model"]
    repo_id = repo_id or default_repo(lang)
    token = os.environ.get(TOKEN_ENV)
    if not token and not dry_run:
        raise SystemExit(f"Falta el token: define {TOKEN_ENV} (o usa --dry-run)")

    print(f"Evaluando {model_dir} en el split val ({lang})...")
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
    if dry_run:
        print(f"[dry-run] Se publicaría como v{local.version}:")
        print(json.dumps(asdict(local), indent=2))
        return False
    url = upload(model_dir, local, repo_id, token)
    print(f"Publicado v{local.version}: {url}")
    return True


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", default="models/gpt2_cards_en")
    parser.add_argument(
        "--repo", help="Por defecto, AlexDopico/mtgforge-gpt2-cards-<lang>"
    )
    parser.add_argument("--force", action="store_true", help="Publica aunque no mejore")
    parser.add_argument(
        "--dry-run", action="store_true", help="Evalúa y compara, sin subir"
    )
    parser.add_argument("--min-delta", type=float, default=MIN_DELTA)
    args = parser.parse_args()
    publish(args.model, args.repo, args.force, args.dry_run, args.min_delta)


if __name__ == "__main__":
    main()
