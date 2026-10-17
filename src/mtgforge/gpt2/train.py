"""Fine-tuning de GPT-2 en español para generar cartas completas."""

import argparse

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

from mtgforge.data.build import load_cards
from mtgforge.data.format import SPECIAL_TOKENS, card_to_text
from mtgforge.paths import MODELS_DIR

BASE_MODEL = "datificate/gpt2-small-spanish"
# p99 de las cartas tokenizadas es ~145 tokens y el máximo ~240: con 256 no se trunca ninguna.
MAX_LEN = 256


class CardDataset(torch.utils.data.Dataset):
    def __init__(self, cards, tokenizer):
        texts = [card_to_text(c) for c in cards]
        self.encodings = tokenizer(texts, truncation=True, max_length=MAX_LEN)[
            "input_ids"
        ]

    def __len__(self):
        return len(self.encodings)

    def __getitem__(self, idx):
        return {"input_ids": self.encodings[idx]}


def load_tokenizer(name=BASE_MODEL):
    tokenizer = AutoTokenizer.from_pretrained(name)
    tokenizer.add_special_tokens({"additional_special_tokens": SPECIAL_TOKENS})
    # GPT-2 no tiene token de padding. Reutilizamos <|endoftext|>: el collator lo
    # enmascara en las labels, y el final de carta lo marca <END>, que sí se aprende.
    tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lang", default="es")
    parser.add_argument("--base-model", default=BASE_MODEL)
    parser.add_argument("--out", default=str(MODELS_DIR / "gpt2_cards"))
    parser.add_argument("--epochs", type=float, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--max-steps", type=int, default=-1, help="Para pruebas rápidas"
    )
    args = parser.parse_args()

    tokenizer = load_tokenizer(args.base_model)
    model = AutoModelForCausalLM.from_pretrained(args.base_model)
    model.resize_token_embeddings(len(tokenizer))

    train_ds = CardDataset(load_cards(args.lang, "train"), tokenizer)
    val_ds = CardDataset(load_cards(args.lang, "val"), tokenizer)
    print(f"Train: {len(train_ds)} cartas | Val: {len(val_ds)} cartas")

    training_args = TrainingArguments(
        output_dir=args.out,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        report_to="none",
        learning_rate=args.lr,
        weight_decay=0.01,
        warmup_steps=0.05,  # en transformers 5 un float < 1 es la proporción de pasos
        lr_scheduler_type="cosine",
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        logging_steps=100,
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
    trainer.save_model(args.out)
    tokenizer.save_pretrained(args.out)


if __name__ == "__main__":
    main()
