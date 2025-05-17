import csv
import glob
import json
import os
import time
from typing import Dict, List, Set, Tuple, Optional
import requests

API_BASE_URL = "https://api.scryfall.com/cards/"
INPUT_CSV = "data/data.csv"
BATCH_SIZE = 100
OUTPUT_DIR = "full_data"
REQUEST_DELAY_SECONDS = 0.08

def load_ids_from_input_csv(file_path: str) -> List[str]:
    ids = []
    with open(file_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if "id" in row and row["id"]:
                ids.append(row["id"])
    print(f"Loaded {len(ids)} IDs from '{file_path}'")
    return ids

def load_existing_ids(output_dir: str) -> Set[str]:
    seen_ids = set()
    existing_files = glob.glob(os.path.join(output_dir, "cards_*.csv"))
    for f_path in existing_files:
        try:
            with open(f_path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    if "id" in row and row["id"]:
                        seen_ids.add(row["id"])
        except Exception as e:
            print(f"Warning: Could not read {f_path}: {e}")
    print(f"Found {len(seen_ids)} already downloaded IDs.")
    return seen_ids

def load_existing_data(output_dir: str) -> Tuple[Set[str], int, int]:
    """Carga los IDs de los CSVs ya procesados y determina el siguiente número de batch."""
    os.makedirs(output_dir, exist_ok=True)
    seen_ids = set()
    highest_batch_number = 0
    total_cards_in_files = 0

    existing_files = glob.glob(os.path.join(output_dir, "cards_*.csv"))
    if not existing_files:
        return seen_ids, 1, 0

    for f_path in existing_files:
        try:
            base_name = os.path.basename(f_path)
            parts = base_name.split("_")
            if len(parts) > 1 and parts[0] == "cards":
                batch_num_str = parts[1].split(".")[0]
                if batch_num_str.isdigit():
                    highest_batch_number = max(highest_batch_number, int(batch_num_str))

            with open(f_path, "r", newline="", encoding="utf-8") as csvfile:
                reader = csv.DictReader(csvfile)
                for row in reader:
                    if "id" in row and row["id"]:
                        seen_ids.add(row["id"])
                        total_cards_in_files += 1
        except Exception as e:
            print(f"Warning: Could not process file {f_path}: {e}")

    next_batch_num = highest_batch_number + 1
    print(
        f"Loaded {len(seen_ids)} unique IDs from {len(existing_files)} existing files. Total cards in files: {total_cards_in_files}."
    )
    print(f"Next batch number will be: {next_batch_num}")
    return seen_ids, next_batch_num, total_cards_in_files


def load_ids_from_csv(input_csv: str) -> List[str]:
    """Lee los IDs de cartas desde el fichero input_csv."""
    ids = []
    with open(input_csv, "r", newline="", encoding="utf-8") as csvfile:
        reader = csv.DictReader(csvfile)
        for row in reader:
            if "id" in row and row["id"]:
                ids.append(row["id"])
    return ids


def get_card_data_by_id(card_id: str) -> Optional[Dict[str, str]]:
    """Consulta la carta por su ID desde la API de Scryfall."""
    url = f"{API_BASE_URL}{card_id}?q=lang:es"
    try:
        response = requests.get(url)
        response.raise_for_status()
        data = response.json()

        if data.get("printed_name") and data.get("lang") == "es":
            return {
                "id": data.get("id", ""),
                "printed_name": data.get("printed_name", ""),
                "mana_cost": data.get("mana_cost", ""),
                "cmc": data.get("cmc", ""),
                "printed_type_line": data.get("printed_type_line", ""),
                "printed_text": data.get("printed_text", ""),
                "rarity": data.get("rarity", ""),
                "colors": ",".join(data.get("colors", [])),
                "keywords": ",".join(data.get("keywords", [])),
                "power": data.get("power", ""),
                "toughness": data.get("toughness", ""),
                "border_color": data.get("border_color", ""),
            }
        else:
            print(f"Skipping ID {card_id} - missing printed_name or not in Spanish.")
    except Exception as e:
        print(f"Error fetching card ID {card_id}: {e}")
    return None


def save_batch_to_csv(cards: List[Dict[str, str]], batch_number: int, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    filename = os.path.join(output_dir, f"cards_{batch_number:03d}.csv")

    fieldnames = [
        "id", "printed_name", "mana_cost", "cmc", "printed_type_line",
        "printed_text", "rarity", "colors", "keywords", "power", "toughness", "border_color"
    ]

    with open(filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(cards)

    print(f">>> Saved batch {batch_number} with {len(cards)} cards to '{filename}'")


def main():
    all_ids = load_ids_from_input_csv(INPUT_CSV)
    seen_ids = load_existing_ids(OUTPUT_DIR)

    to_download = [id_ for id_ in all_ids if id_ not in seen_ids]
    print(f"{len(to_download)} new cards to download.")

    current_batch = []
    batch_number = 1 + len(glob.glob(os.path.join(OUTPUT_DIR, "cards_*.csv")))

    for idx, card_id in enumerate(to_download, 1):
        card_data = get_card_data_by_id(card_id)
        if card_data:
            current_batch.append(card_data)
            print(f"[{idx}/{len(to_download)}] Downloaded: {card_data['printed_name']} ({card_data['id']})")

        if len(current_batch) >= BATCH_SIZE:
            save_batch_to_csv(current_batch, batch_number, OUTPUT_DIR)
            batch_number += 1
            current_batch = []

        time.sleep(REQUEST_DELAY_SECONDS)

    if current_batch:
        save_batch_to_csv(current_batch, batch_number, OUTPUT_DIR)
        print(f"Saved final partial batch {batch_number} with {len(current_batch)} cards.")

    print(f"\nDone! Total new cards downloaded: {len(to_download)}")


if __name__ == "__main__":
    main()