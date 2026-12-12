"""Entrena la RNN de nombres por caracteres sobre data/processed/cards_<lang>.jsonl."""

import argparse
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from mtgforge.data.build import load_cards
from mtgforge.paths import MODELS_DIR
from mtgforge.rnn.model import CharVocab, NameGenerator, save_checkpoint


@dataclass
class HParams:
    embed_dim: int = 128
    hidden_dim: int = 512
    num_layers: int = 2
    rnn_type: str = "gru"
    dropout: float = 0.3


@dataclass
class TrainConfig:
    lang: str = "en"
    batch_size: int = 128
    epochs: int = 50
    lr: float = 1e-3
    min_lr: float = 1e-5
    patience: int = 6
    out: str = ""  # por defecto, models/rnn_names_<lang>.pt

    def __post_init__(self):
        self.out = self.out or str(MODELS_DIR / f"rnn_names_{self.lang}.pt")


class NameDataset(Dataset):
    def __init__(self, names, vocab):
        self.sequences = [vocab.encode(n) for n in names]

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        seq = self.sequences[idx]
        return torch.tensor(seq[:-1]), torch.tensor(seq[1:])


def pad_collate(batch):
    xs, ys = zip(*batch, strict=True)
    pad = nn.utils.rnn.pad_sequence
    return pad(xs, batch_first=True, padding_value=0), pad(
        ys, batch_first=True, padding_value=0
    )


def unique_names(cards):
    return sorted({c["name"] for c in cards})


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total = 0.0
    with torch.set_grad_enabled(training):
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            logits, _ = model(X)
            loss = criterion(logits.flatten(0, 1), y.flatten())
            if training:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            total += loss.item()
    return total / len(loader)


def train(
    hp: HParams, cfg: TrainConfig, device: str, save: bool = True, trial=None
) -> float:
    train_names = unique_names(load_cards(cfg.lang, "train"))
    val_names = unique_names(load_cards(cfg.lang, "val"))
    vocab = CharVocab.from_texts(train_names + val_names)

    train_loader = DataLoader(
        NameDataset(train_names, vocab),
        batch_size=cfg.batch_size,
        shuffle=True,
        collate_fn=pad_collate,
    )
    val_loader = DataLoader(
        NameDataset(val_names, vocab), batch_size=cfg.batch_size, collate_fn=pad_collate
    )

    model = NameGenerator(len(vocab), **asdict(hp)).to(device)
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    scheduler = ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2, min_lr=cfg.min_lr
    )

    best_val, epochs_no_improve = float("inf"), 0
    for epoch in tqdm(
        range(1, cfg.epochs + 1), desc="épocas", disable=trial is not None
    ):
        train_loss = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss = run_epoch(model, val_loader, criterion, device)
        scheduler.step(val_loss)
        if trial is None:
            tqdm.write(
                f"Época {epoch} | train {train_loss:.4f} | val {val_loss:.4f} | lr {optimizer.param_groups[0]['lr']:.1e}"
            )

        if val_loss < best_val:
            best_val, epochs_no_improve = val_loss, 0
            if save:
                save_checkpoint(cfg.out, model, vocab, asdict(hp))
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= cfg.patience:
                break

        if trial is not None:
            trial.report(val_loss, epoch)
            if trial.should_prune():
                import optuna

                raise optuna.TrialPruned()

    return best_val


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for dc in (HParams(), TrainConfig()):
        for k, v in asdict(dc).items():
            parser.add_argument(f"--{k.replace('_', '-')}", type=type(v), default=v)
    args = vars(parser.parse_args())
    hp = HParams(**{k: args[k] for k in asdict(HParams())})
    cfg = TrainConfig(**{k: args[k] for k in asdict(TrainConfig())})

    MODELS_DIR.mkdir(exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    best = train(hp, cfg, device)
    print(f"Mejor val loss: {best:.4f}. Modelo en {cfg.out}")


if __name__ == "__main__":
    main()
