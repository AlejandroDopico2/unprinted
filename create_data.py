import csv
import glob
import os
import time
import requests

API_URL = "https://api.scryfall.com/cards/"
NUM_CARDS = 10000
BATCH_SIZE = 100
OUTPUT_DIR = "data"


def get_spanish_name(set_name, collector_num):

    try:
        url = f"{API_URL}{set_name}/{collector_num}/es"
        response = requests.get(url)

        if response.status_code == 200:

            data = response.json()

            return {
                "id": data.get("id"),
                "printed_name": data.get("printed_name"),
                "collector_number": collector_num,
                "set": set_name,
            }
    except Exception as e:
        print(f"error fetching card: {e}")

    return None


def save_batch_to_csv(cards, batch_number):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    filename = os.path.join(OUTPUT_DIR, f"cards_{batch_number:03d}.csv")

    with open(filename, "w", newline="", encoding="utf-8") as csvfile:
        fieldnames = ["id", "printed_name", "collector_number", "set"]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for card in cards:
            writer.writerow(card)

    print(f">>> Saved batch {batch_number} with {len(cards)} cards to '{filename}'")


def get_random_card():
    """Retrieve random card and get its Spanish name"""
    try:
        response = requests.get(API_URL + "random")
        if response.status_code == 200:
            json_response = response.json()
            return get_spanish_name(
                json_response["set"], json_response["collector_number"]
            )
    except Exception as e:
        print(f"Error getting random card: {e}")
    return None


def get_next_batch_number():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    existing_files = glob.glob(os.path.join(OUTPUT_DIR, "cards_*.csv"))
    if not existing_files:
        return 1
    existing_numbers = [
        int(os.path.basename(f).split("_")[1].split(".")[0])
        for f in existing_files
        if os.path.basename(f).split("_")[1].split(".")[0].isdigit()
    ]
    return max(existing_numbers) + 1 if existing_numbers else 1


def main():

    seen_ids = set()
    collected_cards = []
    batch_number = get_next_batch_number()

    while len(collected_cards) < NUM_CARDS:

        card = get_random_card()
        if card and card["id"] not in seen_ids and card["printed_name"]:
            collected_cards.append(card)
            print(
                f"Collected {len(collected_cards)} / {NUM_CARDS}: {card['printed_name']}"
            )
        else:
            print("Duplicate or failed card, retrying...")

        time.sleep(0.12)

        if len(collected_cards) % BATCH_SIZE == 0:
            save_batch_to_csv(collected_cards[-BATCH_SIZE:], batch_number)
            batch_number += 1

    remaining = len(collected_cards) % BATCH_SIZE
    if remaining:
        save_batch_to_csv(collected_cards[-remaining:], batch_number + 1)

    print(f"\nDone! Total cards collected: {len(collected_cards)}")


if __name__ == "__main__":
    main()
