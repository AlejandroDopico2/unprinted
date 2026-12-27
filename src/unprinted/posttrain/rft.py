"""Rejection-Sampling Fine-Tuning (RFT) for GPT-2 card generation.

Generates a pool of synthetic cards from the SFT checkpoint, scores them with the shared
reward (`posttrain/reward.py`), keeps only the highest-reward accepted cards, and runs a
short fine-tuning pass on them.

    uv run python -m unprinted.posttrain.rft --pool 12000 --min-reward 0.5
"""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from unprinted.paths import MODELS_DIR, PROCESSED_DIR
from unprinted.posttrain.reward import DEFAULT_DISCRIMINATOR, ScoredCard, load_reward_fn

DEFAULT_BASE_MODEL = MODELS_DIR / "gpt2_cards_en"
DEFAULT_OUT = MODELS_DIR / "gpt2_cards_en_rft"
DEFAULT_POOL_PATH = PROCESSED_DIR / "rft_pool_en.jsonl"
MAX_LEN = 256


def select_rft_examples(
    scored: Sequence[ScoredCard],
    *,
    min_reward: float = 0.5,
    top_fraction: float | None = None,
    deduplicate: bool = True,
) -> list[ScoredCard]:
    """Filter scored cards down to the synthetic SFT set for RFT.

    - Keeps only cards with `s.accepted` and `s.reward >= min_reward`.
    - When `deduplicate=True`, drops duplicate `s.raw` strings (keeping the first).
    - When `top_fraction` is set, validates `0 < top_fraction <= 1` (else ValueError),
      sorts surviving cards by `reward` descending, and keeps the top
      `max(1, int(len(kept) * top_fraction))` (or `[]` if `kept` is empty).
    """
    if not scored:
        return []

    scored = [sc for sc in scored if sc.accepted and sc.reward >= min_reward]

    if deduplicate:
        deduplicated = []
        seen = set()
        for sc in scored:
            if sc.raw in seen:
                continue
            else:
                seen.add(sc.raw)
                deduplicated.append(sc)

        scored = deduplicated

    if top_fraction is not None:
        if not (0 < top_fraction <= 1):
            raise ValueError
        kept = sorted(scored, key=lambda x: x.reward, reverse=True)
        num_kept = max(1, int(len(kept) * top_fraction))

        return kept[:num_kept]

    return scored


def _generate_pool(
    model_dir: str,
    n: int,
    *,
    temperature: float,
    batch_size: int,
    seed: int,
) -> list[str]:
    import torch
    from tqdm import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from unprinted.gpt2.generate import generate_cards

    torch.manual_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, device_map="auto").eval()

    texts: list[str] = []
    pbar = tqdm(total=n, desc="Generating RFT pool", unit="card")
    while len(texts) < n:
        count = min(batch_size, n - len(texts))
        batch = generate_cards(model, tokenizer, n=count, temperature=temperature)
        texts.extend(batch)
        pbar.update(len(batch))
    pbar.close()
    return texts


def _save_selected(selected: Sequence[ScoredCard], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for s in selected:
            f.write(
                json.dumps(
                    {
                        "raw": s.raw,
                        "quality": s.quality,
                        "p_real": s.p_real,
                        "reward": s.reward,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", default=str(DEFAULT_BASE_MODEL))
    parser.add_argument("--discriminator", default=str(DEFAULT_DISCRIMINATOR))
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--pool-out", type=Path, default=DEFAULT_POOL_PATH)
    parser.add_argument("--pool", type=int, default=12000, help="Cards to sample")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--gen-batch-size", type=int, default=128)
    parser.add_argument("--min-reward", type=float, default=0.5)
    parser.add_argument("--top-fraction", type=float, default=None)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--from-pool",
        type=Path,
        default=None,
        help="Reuse an existing JSONL of selected RFT rows instead of regenerating",
    )
    args = parser.parse_args(argv)

    if args.from_pool:
        with open(args.from_pool, encoding="utf-8") as f:
            raw_texts = [json.loads(line)["raw"] for line in f if line.strip()]
        print(f"Loaded {len(raw_texts)} RFT examples from {args.from_pool}")
    else:
        pool = _generate_pool(
            args.base_model,
            args.pool,
            temperature=args.temperature,
            batch_size=args.gen_batch_size,
            seed=args.seed,
        )
        score_fn = load_reward_fn(args.discriminator)
        scored = score_fn(pool)
        selected = select_rft_examples(
            scored,
            min_reward=args.min_reward,
            top_fraction=args.top_fraction,
        )
        _save_selected(selected, args.pool_out)
        accepted = sum(s.accepted for s in scored)
        mean_r = sum(s.reward for s in selected) / len(selected) if selected else 0.0
        print(
            f"Pool: {len(scored)} | Accepted: {accepted} ({100 * accepted / len(scored):.1f}%) | "
            f"Selected for RFT: {len(selected)} (mean reward {mean_r:.3f}) -> {args.pool_out}"
        )
        raw_texts = [s.raw for s in selected]

    if not raw_texts:
        raise RuntimeError("No examples passed the RFT filter; lower --min-reward")

    import torch
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        DataCollatorForLanguageModeling,
        Trainer,
        TrainingArguments,
    )

    from unprinted.data.build import load_cards
    from unprinted.data.format import card_to_text

    class _RawTextDataset(torch.utils.data.Dataset):
        def __init__(self, texts: list[str], tok):
            self.encodings = tok(texts, truncation=True, max_length=MAX_LEN)[
                "input_ids"
            ]

        def __len__(self) -> int:
            return len(self.encodings)

        def __getitem__(self, idx: int) -> dict:
            return {"input_ids": self.encodings[idx]}

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForCausalLM.from_pretrained(args.base_model)

    train_ds = _RawTextDataset(raw_texts, tokenizer)
    val_texts = [card_to_text(c) for c in load_cards("en", "val")]
    val_ds = _RawTextDataset(val_texts, tokenizer)

    training_args = TrainingArguments(
        output_dir=str(args.out),
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        report_to="none",
        learning_rate=args.lr,
        weight_decay=0.01,
        warmup_steps=0.05,
        lr_scheduler_type="cosine",
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        logging_steps=50,
        max_grad_norm=1.0,
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    )
    trainer.train()
    trainer.save_model(str(args.out))
    tokenizer.save_pretrained(str(args.out))
    print(f"Saved RFT model to {args.out}")


if __name__ == "__main__":
    main()
