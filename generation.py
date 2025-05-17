import pandas as pd
import torch
import torch.nn.functional as F
import json
from config import EMBED_DIM, HIDDEN_DIM, NUM_LAYERS, RNN_TYPE, DROPOUT, MAX_LEN, VOCAB_PATH, MODEL_PATH

from model import NameGenerator

# === Configuración ===

# === Cargar vocabulario ===
with open(VOCAB_PATH, "r", encoding="utf-8") as f:
    char_to_index = json.load(f)

index_to_char = {v: k for k, v in char_to_index.items()}
vocab_size = len(char_to_index)

PAD_TOKEN = char_to_index.get("<PAD>", 0)
START_TOKEN = char_to_index["<START>"]
END_TOKEN = char_to_index["<END>"]

print("END_TOKEN ES ", END_TOKEN)

# === Cargar modelo ===
model = NameGenerator(
    vocab_size, EMBED_DIM, HIDDEN_DIM, NUM_LAYERS, RNN_TYPE, dropout=DROPOUT
)
model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
model.eval()


def generate_name(temperature=1.0):
    input_seq = torch.tensor([[START_TOKEN]], dtype=torch.long)  # [1, 1]
    generated_indices = []

    # for _ in range(MAX_LEN):
    while True:
        with torch.no_grad():
            output = model(input_seq)  # [1, T, vocab_size]
            last_logits = output[0, -1] / temperature
            probs = F.softmax(last_logits, dim=0)
            next_token = torch.multinomial(probs, 1).item()

            if next_token == END_TOKEN:
                break

            generated_indices.append(next_token)
            input_seq = torch.cat([input_seq, torch.tensor([[next_token]])], dim=1)

    return " ".join(index_to_char[idx] for idx in generated_indices)


# === Generar nombres ===
print("Generando nombres:")
names = []
for _ in range(10):
    name = generate_name(temperature=0.3)
    print("-", name)
    names.append(name)

pd.Series(names).to_csv("generated_names.csv", header=None, index=False)
