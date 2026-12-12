"""Construye el dataset de cartas en un idioma a partir de los bulk data de Scryfall.

- Una fila por carta única (oracle_id), quedándose con la impresión más reciente que
  tenga nombre, tipo y texto traducidos (las más recientes usan la redacción moderna).
- Solo cartas de una cara por ahora: las de dos caras vienen con los textos de ambas
  caras mezclados en los datos en español.
- La rareza es la de la primera impresión (en cualquier idioma): las reimpresiones
  recientes (The List, Secret Lair...) suelen cambiarla. Lightning Bolt es común, no rara.
- Split train/val/test determinista por oracle_id, estable entre reconstrucciones.

Salida: data/processed/cards_<lang>.jsonl y names_<lang>.txt
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from tqdm import tqdm

from mtgforge.data.format import normalize, normalize_rules_text, normalize_type_line
from mtgforge.data.scryfall import bulk_path, iter_cards
from mtgforge.paths import PROCESSED_DIR

# Layouts que no son cartas de juego normales o que tienen varias caras.
EXCLUDED_LAYOUTS = {
    "planar",
    "scheme",
    "token",
    "double_faced_token",
    "emblem",
    "art_series",
    "vanguard",
    "meld",
}
EXCLUDED_SET_TYPES = {"token", "memorabilia", "funny", "minigame", "alchemy"}
# Cartas de playtest de broma: también salen en sets normales (Mystery Booster 2) y de
# promos, así que no basta con filtrar por tipo de set.
EXCLUDED_PROMO_TYPES = {"playtest"}
# Productos que no son cartas de juego (fichas de ayuda, hojas de pegatinas...).
EXCLUDED_TYPE_LINES = {"Card", "Stickers"}

SPLITS = (("train", 0.90), ("val", 0.95), ("test", 1.0))
RARITIES = {"common", "uncommon", "rare", "mythic"}


def split_for(oracle_id: str) -> str:
    h = int(hashlib.sha1(oracle_id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return next(name for name, upper in SPLITS if h <= upper)


def is_candidate(card: dict, lang: str) -> bool:
    return (
        card.get("lang") == lang
        and "card_faces" not in card
        and card.get("oracle_id")
        and card.get("layout") not in EXCLUDED_LAYOUTS
        and card.get("set_type") not in EXCLUDED_SET_TYPES
        and not EXCLUDED_PROMO_TYPES.intersection(card.get("promo_types") or [])
        and card.get("type_line") not in EXCLUDED_TYPE_LINES
        and not card.get("digital")
    )


def is_complete(card: dict, lang: str) -> bool:
    if lang == "en":
        return True
    has_text = bool(card.get("printed_text")) or not card.get("oracle_text")
    return bool(card.get("printed_name") and card.get("printed_type_line") and has_text)


def counts_for_rarity(card: dict) -> bool:
    """Impresiones que cuentan para la rareza original: en papel, sin promos."""
    return (
        bool(card.get("oracle_id"))
        and card.get("rarity") in RARITIES
        and card.get("set_type") not in EXCLUDED_SET_TYPES | {"promo"}
        and not card.get("digital")
    )


def to_record(
    card: dict, oracle: dict | None, lang: str, rarity: str | None = None
) -> dict:
    printed = lang != "en"
    oracle = oracle or card
    art = card.get("image_uris", {})
    return {
        "oracle_id": card["oracle_id"],
        "scryfall_id": card["id"],
        "split": split_for(card["oracle_id"]),
        "name": normalize(card.get("printed_name") if printed else card["name"]),
        "mana_cost": card.get("mana_cost", ""),
        "cmc": card.get("cmc", 0.0),
        "type_line": normalize_type_line(
            card.get("printed_type_line") if printed else card["type_line"]
        ),
        "text": normalize_rules_text(
            card.get("printed_text") if printed else card.get("oracle_text"),
            fix_glued=printed,
        ),
        "power": card.get("power", ""),
        "toughness": card.get("toughness", ""),
        "loyalty": card.get("loyalty", ""),
        "defense": card.get("defense", ""),
        "colors": card.get("colors", []),
        "color_identity": card.get("color_identity", []),
        "keywords": oracle.get("keywords", []),
        "rarity": rarity or card.get("rarity", ""),
        "printing_rarity": card.get("rarity", ""),
        "flavor_text": normalize(card.get("flavor_text")),
        "layout": card["layout"],
        "set": card["set"],
        "released_at": card["released_at"],
        # Versión en inglés (Oracle), útil para modelos bilingües y para los prompts de imagen.
        "name_en": oracle["name"],
        "type_line_en": oracle.get("type_line", ""),
        "oracle_text_en": normalize_rules_text(
            oracle.get("oracle_text"), fix_glued=False
        ),
        # Ilustración, para el dataset de imágenes.
        "illustration_id": card.get("illustration_id"),
        "artist": card.get("artist"),
        "art_crop": art.get("art_crop"),
    }


def build(lang: str, out_dir: Path = PROCESSED_DIR) -> list[dict]:
    oracle = {
        c["oracle_id"]: c
        for c in iter_cards(bulk_path("oracle_cards"))
        if c.get("oracle_id")
    }

    best: dict[str, dict] = {}
    seen_oracle: set[str] = set()
    # oracle_id -> (fecha, rareza) de la primera impresión.
    first: dict[str, tuple[str, str]] = {}
    for card in tqdm(
        iter_cards(bulk_path("all_cards")), desc=f"all_cards ({lang})", unit=" cartas"
    ):
        if counts_for_rarity(card):
            oid, date = card["oracle_id"], card["released_at"]
            if oid not in first or date < first[oid][0]:
                first[oid] = (date, card["rarity"])
        if not is_candidate(card, lang):
            continue
        seen_oracle.add(card["oracle_id"])
        if not is_complete(card, lang):
            continue
        prev = best.get(card["oracle_id"])
        if prev is None or card["released_at"] > prev["released_at"]:
            best[card["oracle_id"]] = card

    records = sorted(
        (
            to_record(c, oracle.get(oid), lang, first.get(oid, ("", None))[1])
            for oid, c in best.items()
        ),
        key=lambda r: r["oracle_id"],
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    cards_path = out_dir / f"cards_{lang}.jsonl"
    with open(cards_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    names_path = out_dir / f"names_{lang}.txt"
    names_path.write_text(
        "\n".join(r["name"] for r in records) + "\n", encoding="utf-8"
    )

    print(
        f"Cartas únicas en '{lang}': {len(seen_oracle)}; con datos completos: {len(records)}"
    )
    print("Splits:", dict(Counter(r["split"] for r in records)))
    print("Rarezas:", dict(Counter(r["rarity"] for r in records)))
    print(f"Guardado en {cards_path} y {names_path}")
    return records


def load_cards(
    lang: str = "en", split: str | None = None, data_dir: Path = PROCESSED_DIR
) -> list[dict]:
    with open(data_dir / f"cards_{lang}.jsonl", encoding="utf-8") as f:
        cards = [json.loads(line) for line in f]
    return [c for c in cards if split is None or c["split"] == split]


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--lang", default="en")
    args = parser.parse_args()
    build(args.lang)


if __name__ == "__main__":
    main()
