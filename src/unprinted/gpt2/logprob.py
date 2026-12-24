"""How surprised is GPT-2 by the rules text of a card?

    uv run python -m unprinted.gpt2.logprob     # real, shuffled and generated cards

At each position the model gives a probability to every possible next token. The log-prob
of a text is the mean, over its tokens, of the logarithm of the probability it gave to
the token that actually came: 0 = it was certain; the more negative, the more surprised.
It is the training loss with the opposite sign.

Only the rules text counts (names are surprising by nature), but the model reads the
whole card, so the text is judged knowing the name, the cost and the type.

Higher is not better: the highest values are for reminder text and other boilerplate.
"""

import argparse
import dataclasses
import random
import statistics

import torch

from unprinted.card import Card
from unprinted.data.format import END, FIELDS, card_to_text


def token_log_probs(logits: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
    """Log-prob the model gave to each token that actually came.

    logits: [batch, length, vocab], the raw output of the model. input_ids: [batch,
    length]. Returns [batch, length - 1]: position i is that of the token i + 1, because
    logits[:, i] is the prediction for the NEXT token. The first token has none, and the
    last prediction has nothing to be compared with.
    """
    log_probs = torch.log_softmax(logits[:, :-1], dim=-1)
    targets = input_ids[:, 1:]

    return log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)


def masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean of each row, only over the positions where `mask` is True.

    values and mask: [batch, length]. Returns [batch]. Rows with nothing to average give
    nan (0 would be the best possible log-prob).
    """
    return (values * mask).sum(dim=1) / mask.sum(dim=1)


def card_log_probs(
    model, tokenizer, cards: list[Card], batch_size: int = 32
) -> list[float]:
    """Mean log-prob of the rules text of each card, in the same order.

    In batches of `batch_size`, without gradients. For each batch: `card_sequence` →
    tokenizer (as tensors and with padding, since each card has its own length) → model →
    `token_log_probs` → `masked_mean` with `rules_mask`. The result of a card cannot
    depend on the others in its batch.
    """
    results = []

    for i in range(0, len(cards), batch_size):
        batch = cards[i : i + batch_size]
        texts = [card_sequence(c) for c in batch]
        inputs = tokenizer(texts, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            logits = model(**inputs).logits

        input_ids = inputs["input_ids"]
        log_probs = token_log_probs(logits, input_ids)
        mask = rules_mask(input_ids, tokenizer)
        results += masked_mean(log_probs, mask).tolist()

    return results


# --- Helpers (done) -----------------------------------------------------------------


def card_sequence(card: Card) -> str:
    """The card as the model saw it in training: "<START> <NAME> ... <END>"."""
    # card_to_text expects the dataset dict, with power and toughness separated.
    return card_to_text(
        card.to_dict() | {"power": card.power or "", "toughness": card.toughness or ""}
    )


def rules_mask(input_ids: torch.Tensor, tokenizer) -> torch.Tensor:
    """Which of the values of `token_log_probs` belong to the rules text.

    [batch, length - 1], bool. From the first token after <TEXT> to the marker that
    closes the field, included (knowing when to stop is part of the text). As it stops
    there, the padding is always out.
    """
    text_id = tokenizer.convert_tokens_to_ids(FIELDS["text"])
    end_ids = tokenizer.convert_tokens_to_ids([FIELDS["rarity"], END])
    previous = input_ids[:, :-1]
    started = (previous == text_id).cumsum(dim=1) > 0
    ended = torch.isin(previous, torch.tensor(end_ids, device=previous.device))
    return started & (ended.cumsum(dim=1) == 0)


def shuffled(card: Card, rng: random.Random) -> Card:
    words = card.text.split()
    rng.shuffle(words)
    return dataclasses.replace(card, text=" ".join(words))


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--cards", type=int, default=300, help="Cards per group")
    parser.add_argument("--model", help="Model folder")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--examples", type=int, default=5)
    args = parser.parse_args(argv)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    from unprinted.data.build import load_cards
    from unprinted.eval.check import DEFAULT_MODEL, generated_cards, one_line, to_card
    from unprinted.eval.score import is_simple

    model_dir = args.model or str(DEFAULT_MODEL)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, device_map="auto").eval()

    rng = random.Random(args.seed)
    test = [c for r in load_cards("en", "test") if not is_simple(c := to_card(r))]
    real = rng.sample(test, min(args.cards, len(test)))
    generated = generated_cards(model_dir, args.cards, args.temperature, args.seed)
    generated = [c for c in generated if not is_simple(c)]
    groups = {
        "real (test)": real,
        "real, shuffled words": [shuffled(c, rng) for c in real],
        f"generated, T={args.temperature}": generated,
    }

    print(f"\n{'log-prob of the rules text':<28}  mean     p5    p50    p95")
    for name, cards in groups.items():
        values = card_log_probs(model, tokenizer, cards)
        q = statistics.quantiles(values, n=20)
        print(
            f"  {name:<26} {statistics.mean(values):>6.2f} {q[0]:>6.2f} {q[9]:>6.2f} "
            f"{q[18]:>6.2f}"
        )

    # `values` are those of the last group: the generated cards.
    ranked = sorted(zip(values, generated, strict=True), key=lambda vc: vc[0])
    for title, chosen in (
        ("Most surprising generated cards", ranked[: args.examples]),
        ("Least surprising", ranked[::-1][: args.examples]),
    ):
        print(f"\n{title}:")
        for value, card in chosen:
            print(f"  {value:.2f}  {card.name} {card.mana_cost} · {card.type_line}")
            print(f"         {one_line(card.text, 160)}")


if __name__ == "__main__":
    main()
