import torch
import torch.nn as nn
from torch.utils.data import Dataset
import json
from tqdm import tqdm

from config import VOCAB_PATH, EPOCHS, DEVICE, MODEL_PATH, PATIENCE


# === Padding function ===
def pad_collate(batch):
    xs, ys = zip(*batch)
    xs_pad = nn.utils.rnn.pad_sequence(xs, batch_first=True, padding_value=0)
    ys_pad = nn.utils.rnn.pad_sequence(ys, batch_first=True, padding_value=0)
    return xs_pad, ys_pad


def load_vocab():
    with open(VOCAB_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def train(model, train_loader, val_loader, optimizer, criterion, scheduler, vocab_size):

    best_val_loss = float("inf")
    epochs_no_improve = 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss = 0.0
        for X, y in tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}"):
            X, y = X.to(DEVICE), y.to(DEVICE)

            optimizer.zero_grad()
            output = model(X)
            loss = criterion(output.view(-1, vocab_size), y.view(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss += loss.item()

        # Validación
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(DEVICE), y.to(DEVICE)
                out = model(X)
                loss = criterion(out.view(-1, vocab_size), y.view(-1))
                val_loss += loss.item()

        avg_train = train_loss / len(train_loader)
        avg_val = val_loss / len(val_loader)
        scheduler.step(avg_val)

        print(
            f"\nEpoch {epoch+1} | Train Loss: {avg_train:.4f} | Val Loss: {avg_val:.4f}"
        )

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            epochs_no_improve = 0
            torch.save(model.state_dict(), MODEL_PATH)
            print("✅ Modelo mejorado guardado.")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= PATIENCE:
                print("⏹️ Early stopping triggered.")
                break

    print("Entrenamiento finalizado.")

    return best_val_loss


class NameDataset(Dataset):
    def __init__(self, sequences):
        self.sequences = sequences

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        seq = self.sequences[idx]

        X = torch.tensor(seq[:-1], dtype=torch.long)
        y = torch.tensor(seq[1:], dtype=torch.long)

        return X, y
