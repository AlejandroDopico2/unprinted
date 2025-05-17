import json

import torch
import torch.nn as nn
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, random_split

from config import (
    BATCH_SIZE,
    DROPOUT,
    EMBED_DIM,
    ENCODED_PATH,
    HIDDEN_DIM,
    LR,
    MIN_LR,
    NUM_LAYERS,
    RNN_TYPE,
    VALID_SPLIT,
)
from model import NameGenerator
from utils import NameDataset, load_vocab, pad_collate, train

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def main():
    char_to_index = load_vocab()
    PAD = char_to_index["<PAD>"]
    vocab_size = len(char_to_index)

    print(f"Size of vocabulary is {vocab_size}")

    with open(ENCODED_PATH, "r") as f:
        encoded_names = json.load(f)

    dataset = NameDataset(encoded_names)

    val_len = int(len(dataset) * VALID_SPLIT)
    train_len = len(dataset) - val_len
    train_ds, val_ds = random_split(dataset, [train_len, val_len])

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=pad_collate
    )
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, collate_fn=pad_collate)

    model = NameGenerator(
        vocab_size, EMBED_DIM, HIDDEN_DIM, NUM_LAYERS, RNN_TYPE, dropout=DROPOUT
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss(ignore_index=PAD)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2, min_lr=MIN_LR
    )

    train(model, train_loader, val_loader, optimizer, criterion, scheduler, vocab_size)


if __name__ == "__main__":
    main()
