import torch
import torch.nn as nn

RNN_TYPES = {"lstm": nn.LSTM, "gru": nn.GRU, "rnn": nn.RNN}


class NameGenerator(nn.Module):
    def __init__(
        self,
        vocab_size,
        embed_dim,
        hidden_dim,
        num_layers=1,
        rnn_type="lstm",
        dropout=0.0,
    ):
        super().__init__()

        self.dropout = nn.Dropout(dropout)
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.rnn = RNN_TYPES[rnn_type](
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
        )
        self.output = nn.Linear(in_features=hidden_dim, out_features=vocab_size)

    def forward(self, X, hidden=None):
        emb = self.dropout(self.embedding(X))
        out, hidden = self.rnn(emb, hidden)
        return self.output(out), hidden


class CharVocab:
    PAD, START, END = "<PAD>", "<START>", "<END>"

    def __init__(self, chars):
        self.itos = [self.PAD, self.START, self.END, *chars]
        self.stoi = {c: i for i, c in enumerate(self.itos)}

    @classmethod
    def from_texts(cls, texts):
        return cls(sorted({c for t in texts for c in t}))

    def __len__(self):
        return len(self.itos)

    def encode(self, text):
        unk = [c for c in text if c not in self.stoi]
        if unk:
            raise KeyError(f"Characters outside the vocabulary: {unk}")
        return [
            self.stoi[self.START],
            *(self.stoi[c] for c in text),
            self.stoi[self.END],
        ]

    def decode(self, ids):
        return "".join(self.itos[i] for i in ids if i > 2)


def save_checkpoint(path, model, vocab, hparams):
    """Saves weights, vocabulary and hyperparameters together, so it reloads without a config."""
    torch.save(
        {"state_dict": model.state_dict(), "chars": vocab.itos[3:], "hparams": hparams},
        path,
    )


def load_checkpoint(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    vocab = CharVocab(ckpt["chars"])
    model = NameGenerator(len(vocab), **ckpt["hparams"])
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), vocab
