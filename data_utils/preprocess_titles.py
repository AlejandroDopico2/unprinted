from typing import Dict, List
import pandas as pd
import json

DATA_PATH = "data/names.csv"
ENCODED_OUTPUT_PATH = "data/names_encoded.json"
VOCAB_PATH = "data/vocab.json"

SPECIAL_TOKENS = ["<PAD>", "<START>", "<END>"]


char_to_index = {}


def get_data() -> List[str]:
    return pd.read_csv(DATA_PATH, header=None)[0].str.strip().tolist()


def build_vocab(names: List[str]) -> Dict[str, int]:
    characters = set()

    for name in names:
        characters.update(list(name))

    characters = sorted(characters)

    vocab = {char: idx for idx, char in enumerate(SPECIAL_TOKENS + characters)}

    with open(VOCAB_PATH, "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)

    print(f"Vocabulario guardado con {len(vocab)} símbolos.")
    return vocab


def encode_names(names: List[str], vocab: Dict[str, int]) -> List[List[int]]:
    encoded = []
    for name in names:
        tokens = (
            [vocab["<START>"]]
            + [vocab[char] for char in name if char in vocab]
            + [vocab["<END>"]]
        )
        encoded.append(tokens)
    return encoded


def save_encoded(encoded: List[List[int]], path: str):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(encoded, f, indent=2)
    print(f"Nombres codificados guardados en {path}")


def main():
    names = get_data()
    vocab = build_vocab(names)
    encoded = encode_names(names, vocab)
    save_encoded(encoded, ENCODED_OUTPUT_PATH)


if __name__ == "__main__":
    main()
