import requests

API_BASE_URL = "https://api.scryfall.com/cards/"

card_id = "d7a2ac27-f6ba-4070-bf93-8d153c11466f"

response = requests.get(f"{API_BASE_URL}{card_id}?q=lang:es")

data = response.json()
print(response.json())

print("\n".join([k for k in response.json().keys()]))

print(data["mana_cost"])
print(data["printed_type_line"])
print(data["printed_text"])
print(data["rarity"])