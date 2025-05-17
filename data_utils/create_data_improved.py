import csv
import glob
import json
import os
import time
from typing import Dict, List, Set, Tuple, Optional
import requests

API_BASE_URL = "https://api.scryfall.com/cards/"
RANDOM_SPANISH_CARD_URL = f"{API_BASE_URL}random?q=lang:es"
TARGET_NUM_NEW_CARDS = 10000
BATCH_SIZE = 100
OUTPUT_DIR = "data"
REQUEST_DELAY_SECONDS = 0.10


def load_existing_data(output_dir: str) -> Tuple[Set[str], int, int]:
    """Loads IDs from existing CSVs and determines next batch number and total collected."""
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


def save_batch_to_csv(cards: List[Dict[str, str]], batch_number: int, output_dir: str):
    """Saves a batch of cards to a CSV file."""
    os.makedirs(output_dir, exist_ok=True)
    filename = os.path.join(output_dir, f"cards_{batch_number:03d}.csv")

    with open(filename, "w", newline="", encoding="utf-8") as csvfile:
        fieldnames = ["id", "printed_name", "collector_number", "set", "lang"]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(cards)  # Use writerows for list of dicts

    print(f">>> Saved batch {batch_number} with {len(cards)} cards to '{filename}'")


def get_random_spanish_card_data() -> Optional[Dict[str, str]]:
    """Fetches a random card that has a Spanish version directly."""
    try:
        response = requests.get(RANDOM_SPANISH_CARD_URL)
        response.raise_for_status()  # Raises HTTPError for bad responses (4XX or 5XX)

        data = response.json()

        # Ensure essential fields are present, especially printed_name for Spanish
        if data.get("printed_name") and data.get("lang") == "es":
            return {
                "id": data.get("id"),
                "printed_name": data.get(
                    "printed_name"
                ),  # This should be the Spanish name
                "collector_number": data.get("collector_number"),
                "set": data.get("set"),
                "lang": data.get("lang"),
            }
        else:
            # This case should be rare with ?q=lang:es, but good to check
            print(
                f"Warning: Card fetched from random Spanish endpoint missing 'printed_name' or not 'es'. ID: {data.get('id')}"
            )
            print(f"Full data: {data}")  # Log full data for inspection
            return None

    except requests.exceptions.HTTPError as http_err:
        if http_err.response.status_code == 404:
            # This is less likely with direct random Spanish query but possible if API has quirks
            print(
                "Info: Random Spanish card endpoint returned 404. This is unusual. Retrying."
            )
        else:
            print(
                f"HTTP error fetching random Spanish card: {http_err} (URL: {RANDOM_SPANISH_CARD_URL})"
            )
    except requests.exceptions.RequestException as req_err:
        print(
            f"Request error fetching random Spanish card: {req_err} (URL: {RANDOM_SPANISH_CARD_URL})"
        )
    except json.JSONDecodeError as json_err:
        print(
            f"Error decoding JSON response from {RANDOM_SPANISH_CARD_URL}: {json_err}"
        )
    except Exception as e:
        print(f"Unexpected error fetching random Spanish card: {e}")

    return None


# --- Main Logic ---


def main():
    seen_ids, next_batch_number, total_cards_already_collected = load_existing_data(
        OUTPUT_DIR
    )

    newly_collected_cards_total: List[Dict[str, str]] = []
    current_batch_cards: List[Dict[str, str]] = []

    print(f"Attempting to collect {TARGET_NUM_NEW_CARDS} new Spanish card names...")
    print(f"Starting with {total_cards_already_collected} cards already in files.")

    while len(newly_collected_cards_total) < TARGET_NUM_NEW_CARDS:
        card_data = get_random_spanish_card_data()

        if (
            card_data
            and card_data["id"]
            and card_data["id"] not in seen_ids
            and card_data["printed_name"]
        ):
            seen_ids.add(card_data["id"])
            current_batch_cards.append(card_data)
            newly_collected_cards_total.append(card_data)

            print(
                f"Collected {len(newly_collected_cards_total)}/{TARGET_NUM_NEW_CARDS} (Total unique: {len(seen_ids)}): {card_data['printed_name']} ({card_data['set'].upper()} #{card_data['collector_number']})"
            )

            if len(current_batch_cards) >= BATCH_SIZE:
                save_batch_to_csv(current_batch_cards, next_batch_number, OUTPUT_DIR)
                next_batch_number += 1
                current_batch_cards = []
        elif card_data and card_data["id"] in seen_ids:
            print(
                f"Skipping duplicate: {card_data.get('printed_name', 'N/A')} (ID: {card_data['id']})"
            )
        elif card_data and not card_data["printed_name"]:
            print("Card fetched but has no 'printed_name'. Skipping.")
        else:
            print("Failed to fetch a valid new card or card had no name. Retrying...")

        time.sleep(REQUEST_DELAY_SECONDS)

    if current_batch_cards:
        save_batch_to_csv(current_batch_cards, next_batch_number, OUTPUT_DIR)
        print(
            f"Saved final partial batch {next_batch_number} with {len(current_batch_cards)} cards."
        )

    print(
        f"\nDone! Collected {len(newly_collected_cards_total)} new cards in this run."
    )
    print(f"Total unique cards including previous runs: {len(seen_ids)}")


if __name__ == "__main__":
    main()
