"""Búsqueda de hiperparámetros de la RNN con Optuna (pruebas secuenciales en una GPU)."""

import argparse
import json

import optuna
import torch

from mtgforge.paths import MODELS_DIR
from mtgforge.rnn.train import HParams, TrainConfig, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--epochs", type=int, default=25)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    def objective(trial):
        hp = HParams(
            embed_dim=trial.suggest_categorical("embed_dim", [64, 128, 256]),
            hidden_dim=trial.suggest_int("hidden_dim", 128, 768, step=128),
            num_layers=trial.suggest_int("num_layers", 1, 3),
            rnn_type=trial.suggest_categorical("rnn_type", ["lstm", "gru"]),
            dropout=trial.suggest_float("dropout", 0.0, 0.5),
        )
        cfg = TrainConfig(
            epochs=args.epochs, lr=trial.suggest_float("lr", 3e-4, 3e-3, log=True)
        )
        return train(hp, cfg, device, save=False, trial=trial)

    study = optuna.create_study(
        direction="minimize", pruner=optuna.pruners.MedianPruner(n_warmup_steps=3)
    )
    study.optimize(objective, n_trials=args.trials)

    print("Mejores hiperparámetros:", study.best_params)
    MODELS_DIR.mkdir(exist_ok=True)
    (MODELS_DIR / "rnn_best_params.json").write_text(
        json.dumps(study.best_params, indent=2)
    )


if __name__ == "__main__":
    main()
