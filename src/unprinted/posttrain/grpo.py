"""Group Relative Policy Optimization (GRPO, Shao et al. 2024 / DeepSeek-R1) from scratch.

Unlike RFT and DPO (which train off-policy on a pre-generated dataset), GRPO is online RL:
at each step, the current policy `pi_theta` samples a group of `G` cards per color prompt,
scores them with the shared reward, normalizes advantages within each group (no critic
network needed), and updates `pi_theta` with a clipped PPO surrogate plus a per-token KL
penalty toward the frozen reference `pi_ref`:

    A_{p,i} = (r_{p,i} - mean(r_p)) / (std(r_p) + eps)
    ratio_t = exp(log pi_theta(y_t | x, y_<t) - log pi_old(y_t | x, y_<t))
    kl_t    = exp(log pi_ref - log pi_theta) - (log pi_ref - log pi_theta) - 1
    L_GRPO  = -mean_t( min(ratio_t * A, clip(ratio_t, 1-e, 1+e) * A) - beta * kl_t )

    uv run python -m unprinted.posttrain.grpo --steps 200 --prompts-per-step 8 --group-size 8
"""

import argparse
import random
from collections.abc import Sequence
from pathlib import Path

import torch
from torch import Tensor

from unprinted.data.format import END, FIELDS, START
from unprinted.paths import MODELS_DIR
from unprinted.posttrain.reward import DEFAULT_DISCRIMINATOR, load_reward_fn

DEFAULT_BASE_MODEL = MODELS_DIR / "gpt2_cards_en"
DEFAULT_OUT = MODELS_DIR / "gpt2_cards_en_grpo"
MAX_LEN = 256


# --- Core GRPO primitives (implemented by the user) -------------------------------------


def group_advantages(rewards: Tensor, eps: float = 1e-8) -> Tensor:
    """Normalize rewards within each prompt group along the last dimension.

    - `rewards` has shape `(..., G)` (typically `(P, G)` for `P` prompts of `G` cards).
    - Computes `(rewards - mean) / (std + eps)` along `dim=-1` using population std
      (`unbiased=False`).
    - When all rewards in a group are equal (`std == 0`), returns `0.0` for that group
      (no NaNs, zero gradient).
    """
    mean = rewards.mean(dim=-1, keepdim=True)
    std = rewards.std(dim=-1, unbiased=False, keepdim=True)

    return (rewards - mean) / (std + eps)


def kl_penalty(policy_logps: Tensor, ref_logps: Tensor) -> Tensor:
    """Schulman's unbiased non-negative per-token KL estimator `KL(pi_theta || pi_ref)`.

        kl = exp(ref_logps - policy_logps) - (ref_logps - policy_logps) - 1

    Always `>= 0` and equals `0` when `policy_logps == ref_logps`.
    """
    return torch.exp(ref_logps - policy_logps) - (ref_logps - policy_logps) - 1


def grpo_loss(
    policy_logps: Tensor,
    old_logps: Tensor,
    ref_logps: Tensor,
    advantages: Tensor,
    mask: Tensor,
    *,
    clip_eps: float = 0.2,
    beta: float = 0.04,
) -> tuple[Tensor, Tensor, Tensor]:
    """Per-token clipped GRPO loss with Schulman KL penalty.

    - `policy_logps`, `old_logps`, `ref_logps`: float tensors of shape `(B, T)`.
    - `advantages`: 1D float tensor of shape `(B,)` (broadcast across all `T` tokens).
    - `mask`: bool or float tensor of shape `(B, T)`, `1` on response tokens, `0` on
      prompt and padding tokens.

    Returns `(loss, mean_kl, clip_fraction)`:
    - `loss`: scalar masked mean of `-(min(ratio * A, clipped_ratio * A) - beta * kl)`
      over valid response tokens (differentiable through `policy_logps`).
    - `mean_kl`: scalar masked mean of `kl` (detached).
    - `clip_fraction`: scalar fraction of valid response tokens where `ratio` fell outside
      `[1 - clip_eps, 1 + clip_eps]`.
    """
    ratio = torch.exp(policy_logps - old_logps)
    adv = advantages.unsqueeze(1)
    policy_obj = torch.minimum(
        ratio * adv, torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
    )
    kl = kl_penalty(policy_logps, ref_logps)
    per_token_loss = -(policy_obj - beta * kl)
    m = mask.float()
    denom = m.sum().clamp_min(1.0)
    loss = (per_token_loss * m).sum() / denom
    mean_kl = (kl.detach() * m).sum() / denom
    clipped = (ratio < 1.0 - clip_eps) | (ratio > 1.0 + clip_eps)
    clip_fraction = (clipped.float().detach() * m).sum() / denom

    return (loss, mean_kl, clip_fraction)


# --- On-policy rollout and training loop (infrastructure) -------------------------------


def _token_log_probs(
    model,
    input_ids: Tensor,
    attention_mask: Tensor,
    prompt_lengths: Sequence[int],
) -> tuple[Tensor, Tensor]:
    """Per-token response log-probs and boolean response mask, both of shape `(B, L-1)`."""
    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits[:, :-1, :]
    targets = input_ids[:, 1:]
    log_probs = torch.log_softmax(logits, dim=-1)
    token_logps = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)

    seq_len = input_ids.shape[1]
    positions = torch.arange(1, seq_len, device=logits.device).unsqueeze(0)
    plen = torch.tensor(prompt_lengths, device=logits.device).unsqueeze(1)
    mask = (positions >= plen) & (attention_mask[:, 1:] == 1)
    return token_logps, mask


def _sample_color_pool() -> list[str]:
    from unprinted.data.build import load_cards
    from unprinted.data.format import card_fields

    train = load_cards("en", "train")
    return [card_fields(c)["colors"] for c in train]


def _generate_groups(
    model,
    tokenizer,
    prompts: Sequence[str],
    *,
    group_size: int,
    temperature: float,
    max_new_tokens: int = 200,
) -> list[str]:
    """Generate `group_size` cards for each prompt in a single left-padded GPU batch."""
    prev_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    try:
        inputs = tokenizer(list(prompts), padding=True, return_tensors="pt").to(
            model.device
        )
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                do_sample=True,
                temperature=temperature,
                top_p=0.95,
                max_new_tokens=max_new_tokens,
                num_return_sequences=group_size,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.convert_tokens_to_ids(END),
            )
    finally:
        tokenizer.padding_side = prev_side

    pad_id = tokenizer.pad_token_id
    texts: list[str] = []
    for row in outputs.cpu().tolist():
        clean_ids = [tok for tok in row if tok != pad_id]
        texts.append(tokenizer.decode(clean_ids, skip_special_tokens=False))
    return texts


def _tokenize_batch(texts: Sequence[str], prompts: Sequence[str], tokenizer, device):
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
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--prompts-per-step", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--ppo-epochs", type=int, default=2)
    parser.add_argument("--mini-batch-size", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--beta", type=float, default=0.2)
    parser.add_argument("--rejection-penalty", type=float, default=0.0)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    from tqdm import trange
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        get_cosine_schedule_with_warmup,
    )

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    policy = AutoModelForCausalLM.from_pretrained(args.base_model).to(device)
    # Disable dropout on the policy so `old_logps` (eval) and `policy_logps` (train) match
    # exactly before each update (no spurious ratio/KL noise).
    for module in policy.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
    ref_model = AutoModelForCausalLM.from_pretrained(args.base_model).to(device).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    score_fn = load_reward_fn(
        args.discriminator, rejection_penalty=args.rejection_penalty
    )
    color_pool = _sample_color_pool()

    batch_size = args.prompts_per_step * args.group_size
    updates_per_step = args.ppo_epochs * (
        (batch_size + args.mini_batch_size - 1) // args.mini_batch_size
    )
    total_updates = args.steps * updates_per_step

    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(0.05 * total_updates)),
        num_training_steps=total_updates,
    )

    win_reward = win_acc = win_kl = win_clip = 0.0
    win_count = 0

    for step in trange(1, args.steps + 1, desc="GRPO", unit="step"):
        prompts = [
            f"{START} {FIELDS['colors']} {c} {FIELDS['name']}"
            for c in rng.choices(color_pool, k=args.prompts_per_step)
        ]

        policy.eval()
        raw_cards = _generate_groups(
            policy,
            tokenizer,
            prompts,
            group_size=args.group_size,
            temperature=args.temperature,
        )
        scored = score_fn(raw_cards)

        rewards = torch.tensor(
            [s.reward for s in scored], dtype=torch.float32, device=device
        ).view(args.prompts_per_step, args.group_size)
        advantages = group_advantages(rewards).reshape(-1)

        expanded_prompts = [p for p in prompts for _ in range(args.group_size)]
        input_ids, attention_mask, prompt_lens = _tokenize_batch(
            raw_cards, expanded_prompts, tokenizer, device
        )

        with (
            torch.no_grad(),
            torch.amp.autocast(device.type, dtype=dtype, enabled=use_bf16),
        ):
            old_logps, mask = _token_log_probs(
                policy, input_ids, attention_mask, prompt_lens
            )
            ref_logps, _ = _token_log_probs(
                ref_model, input_ids, attention_mask, prompt_lens
            )
        old_logps = old_logps.float()
        ref_logps = ref_logps.float()

        policy.train()
        step_kl = step_clip = 0.0
        n_mb = 0
        for _ in range(args.ppo_epochs):
            perm = torch.randperm(batch_size, device=device)
            for i in range(0, batch_size, args.mini_batch_size):
                idx = perm[i : i + args.mini_batch_size]
                mb_plens = [prompt_lens[j] for j in idx.tolist()]
                optimizer.zero_grad()
                with torch.amp.autocast(device.type, dtype=dtype, enabled=use_bf16):
                    pol_logps, mb_mask = _token_log_probs(
                        policy, input_ids[idx], attention_mask[idx], mb_plens
                    )
                    loss, mean_kl, clip_frac = grpo_loss(
                        pol_logps.float(),
                        old_logps[idx],
                        ref_logps[idx],
                        advantages[idx],
                        mb_mask,
                        clip_eps=args.clip_eps,
                        beta=args.beta,
                    )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                step_kl += float(mean_kl.detach())
                step_clip += float(clip_frac.detach())
                n_mb += 1

        win_reward += float(rewards.mean())
        win_acc += sum(1 for s in scored if s.accepted) / len(scored)
        win_kl += step_kl / max(1, n_mb)
        win_clip += step_clip / max(1, n_mb)
        win_count += 1

        if step % args.log_every == 0 or step == args.steps:
            print(
                f"Step {step:3d}/{args.steps} · "
                f"reward={win_reward / win_count:.3f} · "
                f"accepted={100 * win_acc / win_count:.1f}% · "
                f"kl={win_kl / win_count:.4f} · "
                f"clip={100 * win_clip / win_count:.1f}%"
            )
            win_reward = win_acc = win_kl = win_clip = 0.0
            win_count = 0

    args.out.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(str(args.out))
    tokenizer.save_pretrained(str(args.out))
    print(f"Saved GRPO model to {args.out}")


if __name__ == "__main__":
    main()
