"""Genera cartas completas con el GPT-2 afinado.

Se puede fijar el principio de la carta, p. ej.:
    python -m mtgforge.gpt2.generate --prompt "<START> <NAME> Dragón del abismo <COST> {4}{B}{R}"
"""

import argparse

from transformers import AutoModelForCausalLM, AutoTokenizer

from mtgforge.data.format import END, START, text_to_card
from mtgforge.paths import MODELS_DIR


def generate_cards(
    model, tokenizer, prompt=START, n=5, temperature=0.8, max_new_tokens=256
):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    outputs = model.generate(
        **inputs,
        do_sample=True,
        temperature=temperature,
        top_p=0.95,
        max_new_tokens=max_new_tokens,
        num_return_sequences=n,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.convert_tokens_to_ids(END),
    )
    texts = tokenizer.batch_decode(outputs, skip_special_tokens=False)
    return [t.replace(tokenizer.pad_token, "") for t in texts]


def format_card(card: dict) -> str:
    stats = card.get("pt") or card.get("loyalty") or card.get("defense") or ""
    lines = [
        f"{card.get('name', '?')}  {card.get('mana_cost', '')}",
        f"{card.get('type_line', '')}  [{card.get('rarity', '')}]",
        card.get("text", ""),
    ]
    if stats:
        lines.append(stats)
    return "\n".join(line for line in lines if line.strip())


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", default=str(MODELS_DIR / "gpt2_cards_en"))
    parser.add_argument("--prompt", default=START)
    parser.add_argument("-n", type=int, default=5)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument(
        "--raw", action="store_true", help="Muestra la secuencia tal cual"
    )
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, device_map="auto")

    for text in generate_cards(model, tokenizer, args.prompt, args.n, args.temperature):
        print(text if args.raw else format_card(text_to_card(text)))
        print("-" * 60)


if __name__ == "__main__":
    main()
