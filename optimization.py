import json
import optuna
import torch
import torch.optim as optim
import torch.nn as nn

from torch.utils.data import DataLoader, random_split

from config import BATCH_SIZE, DEVICE, ENCODED_PATH, VALID_SPLIT, MIN_LR
from model import NameGenerator
from utils import NameDataset, load_vocab, pad_collate, train

device = torch.device(DEVICE)

def objective(trial):
    embed_dim = trial.suggest_categorical("embed_dim", [64, 128, 256, 512])
    hidden_dim = trial.suggest_int("hidden_dim", 64, 512, step=64)
    num_layers = trial.suggest_int("num_layers", 1, 3)
    dropout = trial.suggest_float("dropout", 0.0, 0.5)
    rnn_type = trial.suggest_categorical("layer_type", ["lstm", "gru", "rnn"])
    lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)

    char_to_index = load_vocab()
    PAD = char_to_index["<PAD>"]
    vocab_size = len(char_to_index)

    with open(ENCODED_PATH, "r") as f:
        encoded_names = json.load(f)

    dataset = NameDataset(encoded_names)
    val_len = int(len(dataset) * VALID_SPLIT)
    train_len = len(dataset) - val_len
    train_ds, val_ds = random_split(dataset, [train_len, val_len])

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=pad_collate
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=pad_collate
    )

    model = NameGenerator(
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        rnn_type=rnn_type,
        dropout=dropout,
    ).to(device)

    criterion = nn.CrossEntropyLoss(ignore_index=PAD)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2, min_lr=MIN_LR
    )

    best_val_loss = train(
        model, train_loader, val_loader, optimizer, criterion, scheduler, vocab_size
    )

    return best_val_loss


def main():

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=30, n_jobs=-1)

    print("✅ Mejor conjunto de hiperparámetros:")
    print(study.best_params)


if __name__ == "__main__":
    main()
