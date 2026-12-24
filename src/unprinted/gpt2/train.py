"""Fine-tuning of GPT-2 to generate whole cards (English by default)."""

import argparse

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

from unprinted.data.build import load_cards
from unprinted.data.format import SPECIAL_TOKENS, card_to_text
from unprinted.hub import write_local_meta
from unprinted.paths import MODELS_DIR

# Base model per language: GPT-2 small (124M) in both cases.
BASE_MODELS = {"en": "openai-community/gpt2", "es": "datificate/gpt2-small-spanish"}
# Tokenized cards: p99 ~125 tokens and maximum ~185 in English (~145 and ~240 in
# Spanish). With 256, none is truncated.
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


def load_tokenizer(name):
    tokenizer = AutoTokenizer.from_pretrained(name)
    tokenizer.add_special_tokens({"additional_special_tokens": SPECIAL_TOKENS})
    # GPT-2 has no padding token. We reuse <|endoftext|>: the collator masks it in the
    # labels, and the end of the card is marked by <END>, which is learned.
    tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lang", default="en", choices=sorted(BASE_MODELS))
    parser.add_argument("--base-model", help="Default: the one in BASE_MODELS[lang]")
    parser.add_argument("--out", help="Default: models/gpt2_cards_<lang>")
    # The val loss plateaus around epoch 6 (load_best_model_at_end keeps the best one).
    parser.add_argument("--epochs", type=float, default=6)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-steps", type=int, default=-1, help="For quick tests")
    parser.add_argument(
        "--publish-if-better",
        action="store_true",
        help="When done, upload the model to the Hub if it beats the published one (see unprinted.hub)",
    )
    args = parser.parse_args()
    args.base_model = args.base_model or BASE_MODELS[args.lang]
    args.out = args.out or str(MODELS_DIR / f"gpt2_cards_{args.lang}")

    tokenizer = load_tokenizer(args.base_model)
    model = AutoModelForCausalLM.from_pretrained(args.base_model)
    model.resize_token_embeddings(len(tokenizer))

    train_ds = CardDataset(load_cards(args.lang, "train"), tokenizer)
    val_ds = CardDataset(load_cards(args.lang, "val"), tokenizer)
    print(f"Train: {len(train_ds)} cards | Val: {len(val_ds)} cards")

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
        warmup_steps=0.05,  # in transformers 5, a float < 1 is the fraction of steps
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
    write_local_meta(args.out, args.lang, args.base_model)

    if args.publish_if_better:
        from unprinted.hub import publish

        publish(args.out)


if __name__ == "__main__":
    main()
