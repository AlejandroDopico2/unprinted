from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

from config import MAX_LEN, MODEL_NAME


def main():
    def tokenization(examples):
        # Get the text from the '0' column (since that's what pandas uses when no header is specified)
        texts = examples["0"]
        # Tokenize the texts
        tokenized = tokenizer(
            texts, truncation=True, max_length=MAX_LEN, padding="max_length"
        )
        # Add labels (same as input_ids for causal language modeling)
        tokenized["labels"] = tokenized["input_ids"].copy()
        return tokenized

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

    special_tokens = {
        "additional_special_tokens": [
            "<START>",
            "<END>",
            "<NAME>",
            "<COST>",
            "<TYPE>",
            "<TEXT>",
            "<POWER>",
            "<TOUGHNESS>",
            "<RARITY>",
            "<BORDER>",
        ]
    }
    tokenizer.add_special_tokens(special_tokens)
    model.resize_token_embeddings(len(tokenizer))

    print(tokenizer.convert_tokens_to_ids("<START>"))

    dataset = load_dataset("csv", data_files="full_data/cards.csv")

    print(dataset)
    # Split dataset into train/test
    train_test = dataset["train"].train_test_split(test_size=0.1, seed=42)
    train_dataset = train_test["train"]
    test_dataset = train_test["test"]

    # Tokenize the datasets
    tokenized_train = train_dataset.map(
        tokenization, batched=True, remove_columns=["0"]
    )
    tokenized_test = test_dataset.map(tokenization, batched=True, remove_columns=["0"])

    # Set format for PyTorch
    tokenized_train = tokenized_train.with_format("torch")
    tokenized_test = tokenized_test.with_format("torch")

    # Create data collator
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    # Print dataset info
    print(f"Train dataset size: {len(tokenized_train)}")
    print(f"Test dataset size: {len(tokenized_test)}")

    training_args = TrainingArguments(
        output_dir="magic_generator",
        eval_strategy="epoch",
        push_to_hub=False,
        report_to=None,
        # Learning rate y optimización
        learning_rate=1e-4,  # Start with a lower learning rate
        weight_decay=0.01,  # L2 regularization
        adam_beta1=0.9,
        adam_beta2=0.98,
        adam_epsilon=1e-6,
        # Batch size
        per_device_train_batch_size=8,  # Start with a smaller batch size
        per_device_eval_batch_size=8,
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        # Gradient accumulation
        gradient_accumulation_steps=2,  # Helps with smaller batch sizes
        # Learning rate schedule
        lr_scheduler_type="cosine_with_restarts",
        warmup_ratio=0.05,
        # Number of epochs
        num_train_epochs=10,  # Start with fewer epochs and increase if needed
        # Logging
        logging_dir="logs",
        logging_steps=100,
        # Gradient clipping
        max_grad_norm=1.0,
        # Dropout
        fp16=True,  # If your GPU supports it
        gradient_checkpointing=True,  # Saves memory but slower training
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_test,
        data_collator=data_collator,
    )

    trainer.train()

    trainer.save_model("magic_generator")
    tokenizer.save_pretrained("magic_generator")


if __name__ == "__main__":
    main()
