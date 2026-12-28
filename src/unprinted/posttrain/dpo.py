"""Direct Preference Optimization (DPO, Rafailov et al. 2023) implemented from scratch.

For each prompt (`<START> <COLORS> X`), we sample a group of cards from the SFT model,
score them with the shared reward, and form `(chosen, rejected)` pairs with a clear
reward margin. DPO then trains the policy `pi_theta` to increase `log pi_theta(y_w | x)`
relative to `log pi_theta(y_l | x)` while staying anchored to the frozen reference
`pi_ref` (controlled by `beta`):

    delta = (log pi_theta(y_w | x) - log pi_ref(y_w | x))
          - (log pi_theta(y_l | x) - log pi_ref(y_l | x))
    L_DPO = -mean(log sigmoid(beta * delta))

    uv run python -m unprinted.posttrain.dpo --prompts 3000 --group-size 4
"""

import argparse
import json
import random
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import Tensor

from unprinted.data.format import FIELDS, START
from unprinted.paths import MODELS_DIR, PROCESSED_DIR
from unprinted.posttrain.reward import DEFAULT_DISCRIMINATOR, ScoredCard, load_reward_fn

DEFAULT_BASE_MODEL = MODELS_DIR / "gpt2_cards_en"
DEFAULT_OUT = MODELS_DIR / "gpt2_cards_en_dpo"
DEFAULT_PAIRS_PATH = PROCESSED_DIR / "dpo_pairs_en.jsonl"
MAX_LEN = 256


@dataclass(frozen=True)
class PreferencePair:
    """One DPO training pair sharing the same prompt prefix."""

    prompt: str
    chosen: str
    rejected: str
    chosen_reward: float
    rejected_reward: float


def build_preference_pairs(
    groups: Sequence[tuple[str, Sequence[ScoredCard]]],
    *,
    min_margin: float = 0.25,
    require_accepted_chosen: bool = True,
) -> list[PreferencePair]:
    """Turn scored candidate groups into `(chosen, rejected)` preference pairs.

    Each element of `groups` is `(prompt, scored_cards)` where all cards in the group
    were generated from `prompt`. For each group:
    - Pick `chosen` (highest `reward`) and `rejected` (lowest `reward`).
    - Skip the group if it has fewer than 2 cards, if `chosen.raw == rejected.raw`,
      if `require_accepted_chosen and not chosen.accepted`, or if
      `chosen.reward - rejected.reward < min_margin`.
    """
    pairs = []
    for prompt, scored_cards in groups:
        if len(scored_cards) < 2:
            continue

        chosen = max(scored_cards, key=lambda x: x.reward)
        rejected = min(scored_cards, key=lambda x: x.reward)

        if (
            (chosen.raw == rejected.raw)
            or (require_accepted_chosen and not chosen.accepted)
            or (chosen.reward - rejected.reward < min_margin)
        ):
            continue

        pairs.append(
            PreferencePair(
                prompt=prompt,
                chosen=chosen.raw,
                rejected=rejected.raw,
                chosen_reward=chosen.reward,
                rejected_reward=rejected.reward,
            )
        )

    return pairs


def sequence_log_probs(
    model,
    input_ids: Tensor,
    attention_mask: Tensor,
    prompt_lengths: Sequence[int],
) -> Tensor:
    """Compute `log pi(y | x) = sum_{t >= prompt_len} log P(token_t | token_{<t})`.

    - `input_ids` and `attention_mask` have shape `(B, L)`.
    - `prompt_lengths` has length `B`: for sequence `b`, tokens at indices
      `< prompt_lengths[b]` belong to the prompt `x` and are excluded from the sum;
      padding tokens (`attention_mask == 0`) are also excluded.
    - Returns a 1D float tensor of shape `(B,)` (preserving gradients through `model`).
    """
    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits[:, :-1, :]
    targets = input_ids[:, 1:]

    device = logits.device

    log_probs = torch.log_softmax(logits, dim=-1)
    tokens_logps = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)

    L = input_ids.shape[1]
    positions = torch.arange(start=1, end=L, step=1, device=device)
    plen = torch.tensor(prompt_lengths, device=device).unsqueeze(1)
    mask = (positions >= plen) & (attention_mask[:, 1:] == 1)
    return (tokens_logps * mask).sum(dim=-1)


def dpo_loss(
    policy_chosen_logps: Tensor,
    policy_rejected_logps: Tensor,
    ref_chosen_logps: Tensor,
    ref_rejected_logps: Tensor,
    *,
    beta: float = 0.1,
) -> tuple[Tensor, Tensor, Tensor]:
    """Exact DPO loss from Rafailov et al. (2023).

    All four inputs are 1D tensors of shape `(B,)` containing summed response log-probs.
    Returns `(loss, reward_margin, reward_accuracy)`:
    - `loss`: scalar `-mean(logsigmoid(beta * delta))` (differentiable).
    - `reward_margin`: scalar mean of `beta * delta` (detached or plain tensor).
    - `reward_accuracy`: scalar fraction of examples in the batch with `delta > 0`.
    """
    delta = (policy_chosen_logps - ref_chosen_logps) - (
        policy_rejected_logps - ref_rejected_logps
    )
    scaled = delta * beta
    loss = -torch.nn.functional.logsigmoid(scaled).mean(dim=-1)

    return (loss, scaled.detach().mean(dim=-1), (delta > 0).float().mean())


# --- Dataset generation and training loop (infrastructure) ------------------------------


def _sample_color_prompts(n: int, seed: int) -> list[str]:
    from unprinted.data.build import load_cards
    from unprinted.data.format import card_fields

    train = load_cards("en", "train")
    colors = [card_fields(c)["colors"] for c in train]
    rng = random.Random(seed)
    return [
        f"{START} {FIELDS['colors']} {c} {FIELDS['name']}"
        for c in rng.choices(colors, k=n)
    ]


def _generate_pairs(
    model_dir: str,
    discriminator_dir: str,
    n_prompts: int,
    *,
    group_size: int,
    min_margin: float,
    temperature: float,
    seed: int,
) -> list[PreferencePair]:
    from collections import Counter

    from tqdm import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from unprinted.gpt2.generate import generate_cards

    torch.manual_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, device_map="auto").eval()

    prompts = _sample_color_prompts(n_prompts, seed)
    counts = Counter(prompts)
    gen_batch_size = 64
    raw_groups: list[tuple[str, list[str]]] = []
    with tqdm(
        total=n_prompts * group_size, desc="Sampling DPO cards", unit="card"
    ) as bar:
        for prompt, count in counts.items():
            total = count * group_size
            texts: list[str] = []
            while len(texts) < total:
                chunk = min(gen_batch_size, total - len(texts))
                texts.extend(
                    generate_cards(
                        model,
                        tokenizer,
                        prompt=prompt,
                        n=chunk,
                        temperature=temperature,
                    )
                )
                bar.update(chunk)
            for i in range(0, total, group_size):
                raw_groups.append((prompt, texts[i : i + group_size]))

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    score_fn = load_reward_fn(discriminator_dir)
    all_raw = [t for _, texts in raw_groups for t in texts]
    all_scored = score_fn(all_raw)

    scored_groups: list[tuple[str, list[ScoredCard]]] = []
    offset = 0
    for prompt, texts in raw_groups:
        scored_groups.append((prompt, all_scored[offset : offset + len(texts)]))
        offset += len(texts)

    return build_preference_pairs(scored_groups, min_margin=min_margin)


def _save_pairs(pairs: Sequence[PreferencePair], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(asdict(p), ensure_ascii=False) + "\n")


def _load_pairs(path: Path) -> list[PreferencePair]:
    with open(path, encoding="utf-8") as f:
        return [PreferencePair(**json.loads(line)) for line in f if line.strip()]


def _tokenize_side(texts: Sequence[str], prompts: Sequence[str], tokenizer, device):
    enc = tokenizer(
        list(texts),
        padding=True,
        truncation=True,
        max_length=MAX_LEN,
        return_tensors="pt",
    ).to(device)
    prompt_lens = [
        len(tokenizer(p, add_special_tokens=False)["input_ids"]) for p in prompts
    ]
    return enc["input_ids"], enc["attention_mask"], prompt_lens


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", default=str(DEFAULT_BASE_MODEL))
    parser.add_argument("--discriminator", default=str(DEFAULT_DISCRIMINATOR))
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--pairs-out", type=Path, default=DEFAULT_PAIRS_PATH)
    parser.add_argument("--prompts", type=int, default=3000)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--min-margin", type=float, default=0.25)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--from-pairs",
        type=Path,
        default=None,
        help="Reuse an existing JSONL of preference pairs instead of regenerating",
    )
    args = parser.parse_args(argv)

    if args.from_pairs:
        pairs = _load_pairs(args.from_pairs)
        print(f"Loaded {len(pairs)} DPO pairs from {args.from_pairs}")
    else:
        pairs = _generate_pairs(
            args.base_model,
            args.discriminator,
            args.prompts,
            group_size=args.group_size,
            min_margin=args.min_margin,
            temperature=args.temperature,
            seed=args.seed,
        )
        _save_pairs(pairs, args.pairs_out)
        print(
            f"Built {len(pairs)} DPO pairs from {args.prompts} prompts -> {args.pairs_out}"
        )

    if not pairs:
        raise RuntimeError("No preference pairs built; lower --min-margin")

    from tqdm import tqdm
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        get_cosine_schedule_with_warmup,
    )

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForCausalLM.from_pretrained(args.base_model).to(device)

    # Precompute frozen reference log-probs once (saves 50% VRAM and 2x forward passes).
    model.eval()
    ref_chosen_all: list[float] = []
    ref_rejected_all: list[float] = []
    with (
        torch.no_grad(),
        torch.amp.autocast(device.type, dtype=dtype, enabled=use_bf16),
    ):
        for i in tqdm(
            range(0, len(pairs), args.batch_size), desc="Precomputing ref logps"
        ):
            chunk = pairs[i : i + args.batch_size]
            prompts = [p.prompt for p in chunk]
            c_ids, c_mask, c_plens = _tokenize_side(
                [p.chosen for p in chunk], prompts, tokenizer, device
            )
            r_ids, r_mask, r_plens = _tokenize_side(
                [p.rejected for p in chunk], prompts, tokenizer, device
            )
            ref_chosen_all.extend(
                sequence_log_probs(model, c_ids, c_mask, c_plens).float().cpu().tolist()
            )
            ref_rejected_all.extend(
                sequence_log_probs(model, r_ids, r_mask, r_plens).float().cpu().tolist()
            )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = args.epochs * ((len(pairs) + args.batch_size - 1) // args.batch_size)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(0.05 * total_steps)),
        num_training_steps=total_steps,
    )

    rng = random.Random(args.seed)
    indices = list(range(len(pairs)))

    model.train()
    for epoch in range(1, args.epochs + 1):
        rng.shuffle(indices)
        epoch_loss = epoch_margin = epoch_acc = 0.0
        steps = 0
        for i in range(0, len(indices), args.batch_size):
            batch_idx = indices[i : i + args.batch_size]
            chunk = [pairs[j] for j in batch_idx]
            prompts = [p.prompt for p in chunk]
            c_ids, c_mask, c_plens = _tokenize_side(
                [p.chosen for p in chunk], prompts, tokenizer, device
            )
            r_ids, r_mask, r_plens = _tokenize_side(
                [p.rejected for p in chunk], prompts, tokenizer, device
            )
            ref_c = torch.tensor([ref_chosen_all[j] for j in batch_idx], device=device)
            ref_r = torch.tensor(
                [ref_rejected_all[j] for j in batch_idx], device=device
            )

            optimizer.zero_grad()
            with torch.amp.autocast(device.type, dtype=dtype, enabled=use_bf16):
                pol_c = sequence_log_probs(model, c_ids, c_mask, c_plens)
                pol_r = sequence_log_probs(model, r_ids, r_mask, r_plens)
                loss, margin, acc = dpo_loss(pol_c, pol_r, ref_c, ref_r, beta=args.beta)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            epoch_loss += float(loss.detach())
            epoch_margin += float(margin.detach())
            epoch_acc += float(acc.detach())
            steps += 1

        print(
            f"Epoch {epoch}/{args.epochs} · loss={epoch_loss / steps:.4f} · "
            f"margin={epoch_margin / steps:+.3f} · reward_acc={100 * epoch_acc / steps:.1f}%"
        )

    args.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.out))
    tokenizer.save_pretrained(str(args.out))
    print(f"Saved DPO model to {args.out}")


if __name__ == "__main__":
    main()
