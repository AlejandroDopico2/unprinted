import csv
import json
import re
from typing import Dict, List

import pandas as pd

DATA_PATH = "full_data/data.csv"
ENCODED_OUTPUT_PATH = "full_data/names_encoded.json"
VOCAB_PATH = "full_data/vocab.json"

SPECIAL_TOKENS = ["<PAD>"]

char_to_index = {}


def smart_tokenize(text):
    pattern = r"""
        <[^<>]+>
        | \{[^{}]+\}
        | [\wáéíóúüñ]+
        | [.,:;+-\/]
        | \d+
    """
    return re.findall(pattern, text, flags=re.VERBOSE)


def normalize(string: str) -> str:
    string = (
        string.replace("―", "-")
        .replace("–", "-")
        .replace("−", "-")
        .replace("•", "*")
        .replace("\u2028", "\n")
        .replace('"', "")
    )

    return string


def get_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH, header=0)
    df = df.fillna("")
    return df


def format_card(row: pd.Series) -> str:
    text = row["printed_text"].replace("\\n", "<NEW_ABILITY>")
    if row["printed_name"]:
        text = text.replace(row["printed_name"], "<NAME>")
    parts = [
        "<START>",
        "<NAME>",
        row["printed_name"],
        "<COST>",
        row["mana_cost"],
        "<TYPE>",
        row["printed_type_line"],
        "<TEXT>",
        text,
        "<POWER>",
        row["power"],
        "<TOUGHNESS>",
        row["toughness"],
        "<RARITY>",
        row["rarity"],
        "<BORDER>",
        row["border_color"],
        "<END>",
    ]
    return " ".join(str(p) for p in parts if p != "")


def build_vocab(df: pd.DataFrame) -> Dict[str, int]:
    words = set()

    for _, row in df.iterrows():
        card_str = format_card(row)
        card_str = normalize(card_str)
        words.update(list(smart_tokenize(card_str)))

    words = sorted(words)

    vocab = {word: idx for idx, word in enumerate(SPECIAL_TOKENS + words)}

    with open(VOCAB_PATH, "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)

    print(f"Vocabulario guardado con {len(vocab)} símbolos.")
    return vocab


def encode_cards(df: pd.DataFrame, vocab: Dict[str, int]) -> List[List[int]]:
    encoded = []
    cards = []
    for _, row in df.iterrows():
        card_str = format_card(row)
        card_str = normalize(card_str)
        token_ids = [vocab[word] for word in smart_tokenize(card_str) if word in vocab]
        encoded.append(token_ids)
        cards.append(card_str)

    return encoded, cards


def save_encoded(encoded: List[List[int]], path: str):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(encoded, f, indent=2)
    print(f"Nombres codificados guardados en {path}")


def main():
    names = get_data()
    vocab = build_vocab(names)
    encoded, cards = encode_cards(names, vocab)
    pd.Series(cards).to_csv(
        "full_data/cards.csv", index=False, quoting=csv.QUOTE_MINIMAL
    )
    save_encoded(encoded, ENCODED_OUTPUT_PATH)


if __name__ == "__main__":
    main()
