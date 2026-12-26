"""Fine-tuning and inference for the real-vs-generated card discriminator.

Uses a bidirectional encoder (`AutoModelForSequenceClassification`) so the model sees
the whole card at once (mana cost, type, stats, and every clause of the rules text).
"""

import argparse
from collections.abc import Sequence
from pathlib import Path

import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from unprinted.card import Card
from unprinted.data.format import SPECIAL_TOKENS
from unprinted.discriminator.dataset import (
    DEFAULT_OUT as DEFAULT_DATA,
)
from unprinted.discriminator.dataset import (
    format_for_discriminator,
    load_dataset,
)
from unprinted.paths import MODELS_DIR

DEFAULT_BASE_MODEL = "distilroberta-base"
DEFAULT_OUT = MODELS_DIR / "discriminator_en"
MAX_LEN = 256


class DiscriminatorDataset(torch.utils.data.Dataset):
    """PyTorch Dataset wrapping discriminator JSONL rows.

    Tokenizes each row's `text` with `truncation=True, max_length=max_len` and returns
    `{"input_ids": ..., "attention_mask": ..., "labels": int(row["label"])}`.
    Padding is left to `DataCollatorWithPadding` at batch time.
    """

    def __init__(self, rows: Sequence[dict], tokenizer, max_len: int = MAX_LEN):
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:

        row = self.rows[idx]
        enc = self.tokenizer(row["text"], truncation=True, max_length=self.max_len)

        return {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "labels": int(row["label"]),
        }


def roc_auc(labels: Sequence[int], scores: Sequence[float]) -> float:
    """Compute exact ROC-AUC for binary labels (0/1) and continuous scores.

    Handles tied scores with average ranks (equivalent to Mann-Whitney U).
    Raises ValueError if `labels` and `scores` differ in length or if only one class
    is present.
    """
    if len(labels) != len(scores) or len(set(labels)) < 2:
        raise ValueError

    score_label = list(zip(labels, scores, strict=True))
    score_label.sort(key=lambda x: x[1])

    n = len(score_label)
    pos_rank_sum = 0.0
    i = 0

    while i < n:
        j = i
        while j < n and score_label[j][1] == score_label[i][1]:
            j += 1

        avg_rank = ((i + 1) + j) / 2.0

        for k in range(i, j):
            if score_label[k][0] == 1:
                pos_rank_sum += avg_rank

        i = j

    n_pos = sum(labels)
    n_neg = n - n_pos

    u_stat = pos_rank_sum - (n_pos * (n_pos + 1)) / 2.0
    return u_stat / (n_pos * n_neg)


def compute_metrics(eval_pred) -> dict[str, float]:
    """Metrics callback for Hugging Face `Trainer`.

    Accepts a `(logits, labels)` tuple or `EvalPrediction`, converts logits to
    `P(real)` (class 1) via softmax, and returns `{"accuracy": ..., "roc_auc": ...}`.
    """
    logits, labels = eval_pred
    probs = torch.softmax(torch.as_tensor(logits), dim=-1)[:, 1]
    preds = logits.argmax(axis=-1)
    accuracy = float((preds == labels).mean())
    auc = roc_auc(labels.tolist(), probs.tolist())

    return {"accuracy": accuracy, "roc_auc": auc}


def load_tokenizer(name: str):
    """Load an encoder tokenizer and register the card field markers."""
    tokenizer = AutoTokenizer.from_pretrained(name)
    tokenizer.add_special_tokens({"additional_special_tokens": SPECIAL_TOKENS})
    return tokenizer


def score_cards(
    cards: Sequence[Card | dict],
    model,
    tokenizer,
    *,
    batch_size: int = 32,
    include_name: bool = False,
) -> list[float]:
    """Return `P(real | card)` in `[0.0, 1.0]` for each card, preserving order.

    Runs in `eval()` / `torch.no_grad()` on `model.device`, formatting each card with
    `format_for_discriminator(..., include_name=include_name)`.
    Returns `[]` for an empty input.
    """
    if not cards:
        return []

    texts = [
        format_for_discriminator(card, include_name=include_name) for card in cards
    ]
    model.eval()
    scores: list[float] = []

    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            chunk = texts[i : i + batch_size]
            batch = tokenizer(
                chunk,
                padding=True,
                truncation=True,
                max_length=MAX_LEN,
                return_tensors="pt",
            ).to(model.device)
            logits = model(**batch).logits
            probs = torch.softmax(logits, dim=-1)[:, 1]
            scores.extend(probs.cpu().tolist())

    return scores


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-steps", type=int, default=-1, help="For quick tests")
    args = parser.parse_args(argv)

    train_rows = load_dataset("train", args.data)
    val_rows = load_dataset("val", args.data)
    test_rows = load_dataset("test", args.data)
    print(f"Train: {len(train_rows)} | Val: {len(val_rows)} | Test: {len(test_rows)}")

    tokenizer = load_tokenizer(args.base_model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model, num_labels=2
    )
    model.resize_token_embeddings(len(tokenizer))

    train_ds = DiscriminatorDataset(train_rows, tokenizer)
    val_ds = DiscriminatorDataset(val_rows, tokenizer)

    training_args = TrainingArguments(
        output_dir=str(args.out),
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_roc_auc",
        greater_is_better=True,
        report_to="none",
        learning_rate=args.lr,
        weight_decay=0.01,
        warmup_steps=0.05,
        lr_scheduler_type="cosine",
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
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
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )
    trainer.train()
    trainer.save_model(str(args.out))
    tokenizer.save_pretrained(str(args.out))

    if test_rows:
        test_ds = DiscriminatorDataset(test_rows, tokenizer)
        metrics = trainer.evaluate(test_ds, metric_key_prefix="test")
        print(
            f"Test · accuracy={metrics['test_accuracy']:.3f} · "
            f"roc_auc={metrics['test_roc_auc']:.3f}"
        )


if __name__ == "__main__":
    main()
