"""Genera nombres de cartas con la RNN entrenada."""

import argparse

import torch
import torch.nn.functional as F

from mtgforge.paths import MODELS_DIR
from mtgforge.rnn.model import CharVocab, load_checkpoint


@torch.no_grad()
def generate_name(model, vocab, temperature=0.8, max_len=60, prefix=""):
    device = next(model.parameters()).device
    ids = vocab.encode(prefix)[:-1]  # sin <END>
    x = torch.tensor([ids], device=device)
    logits, hidden = model(x)
    out = ids[1:]
    for _ in range(max_len):
        probs = F.softmax(logits[0, -1] / temperature, dim=0)
        next_id = torch.multinomial(probs, 1).item()
        if next_id == vocab.stoi[CharVocab.END]:
            break
        out.append(next_id)
        logits, hidden = model(torch.tensor([[next_id]], device=device), hidden)
    return vocab.decode(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=str(MODELS_DIR / "rnn_names_en.pt"))
    parser.add_argument("-n", type=int, default=10)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument(
        "--prefix", default="", help="Empieza los nombres con este texto"
    )
    args = parser.parse_args()

    model, vocab = load_checkpoint(args.model)
    for _ in range(args.n):
        print("-", generate_name(model, vocab, args.temperature, prefix=args.prefix))


if __name__ == "__main__":
    main()
