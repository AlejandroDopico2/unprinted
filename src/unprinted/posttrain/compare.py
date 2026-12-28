"""Compare GPT-2 checkpoints side by side at N=1 (no best-of-N).

uv run python -m unprinted.posttrain.compare models/gpt2_cards_en models/gpt2_cards_en_rft
"""

import argparse
from pathlib import Path

from unprinted.data.build import load_cards
from unprinted.eval.check import to_card
from unprinted.eval.diversity import diversity
from unprinted.posttrain.reward import DEFAULT_DISCRIMINATOR, load_reward_fn


def _generate_raw(
    model_dir: str, n: int, *, temperature: float, batch_size: int, seed: int
) -> list[str]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from unprinted.gpt2.generate import generate_cards

    torch.manual_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, device_map="auto").eval()

    texts: list[str] = []
    while len(texts) < n:
        count = min(batch_size, n - len(texts))
        texts.extend(generate_cards(model, tokenizer, n=count, temperature=temperature))
    return texts


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", help="Checkpoint folders to compare")
    parser.add_argument("--cards", type=int, default=500)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--discriminator", default=str(DEFAULT_DISCRIMINATOR))
    args = parser.parse_args(argv)

    train = [to_card(r) for r in load_cards("en", "train")]
    score_fn = load_reward_fn(args.discriminator)

    train_mythic = sum((c.rarity or "").lower() == "mythic" for c in train) / len(train)

    header = (
        "| Model | Accepted | Copied name | Off-color | Mythic | Distinct-3 | "
        "Mean P(real) | Mean reward |"
    )
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|"
    rows = [header, sep]

    for model_dir in args.models:
        raw_texts = _generate_raw(
            model_dir,
            args.cards,
            temperature=args.temperature,
            batch_size=args.batch_size,
            seed=args.seed,
        )
        scored = score_fn(raw_texts)
        n = len(scored)
        accepted = sum(s.accepted for s in scored) / n
        copied_name = (
            sum(any(r.rule == "novelty.name_copy" for r in s.reasons) for s in scored)
            / n
        )
        off_color = (
            sum(any(r.rule == "color_pie.off_color" for r in s.reasons) for s in scored)
            / n
        )
        mythic = sum((s.card.rarity or "").lower() == "mythic" for s in scored) / n
        div = diversity([s.card for s in scored], train)
        mean_p = sum(s.p_real for s in scored) / n
        mean_r = sum(s.reward for s in scored) / n

        name = Path(model_dir).name
        rows.append(
            f"| {name} | {100 * accepted:.1f}% | {100 * copied_name:.1f}% | "
            f"{100 * off_color:.1f}% | {100 * mythic:.1f}% | {div.distinct_3:.3f} | "
            f"{mean_p:.3f} | {mean_r:.3f} |"
        )

    print(
        f"\nN=1 comparison ({args.cards} cards, T={args.temperature}, seed={args.seed}; "
        f"train mythic={100 * train_mythic:.1f}%):\n"
    )
    print("\n".join(rows))


if __name__ == "__main__":
    main()
