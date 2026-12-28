# How it works

Unprinted pairs a fine-tuned GPT-2 small model with a post-generation filter and ranking step. Rather than trusting a single sample, it generates four candidates per card, drops the ones that break rules or copy existing cards, and keeps the highest-scoring survivor.

```mermaid
flowchart LR
    A[Options] --> B[Fine-tuned GPT-2]
    B --> C[4 candidates]
    C --> D{Filter}
    D -- malformed, copied,<br>off-color --> X[Discarded,<br>with reason]
    D -- valid --> E[Score]
    E --> F[Selected card]
```

## Serializing cards as text

Because GPT-2 is a plain autoregressive language model, every card is flattened into a single sequence of tagged fields (`src/unprinted/data/format.py`):

```text
<START> <COLORS> R <NAME> Lightning Bolt <COST> {R} <TYPE> Instant <TEXT> ~ deals 3 damage to any target. <RARITY> common <END>
```

Field order matters. Generation runs left to right, so `<COLORS>` sits at the front (using `WUBRG` order, or `C` for colorless cards and `color_identity` for lands). By the time the model writes `<NAME>`, `<COST>`, and `<TEXT>`, it already knows the card's colors. Self-references to the card's name (or the short name of legendary cards) are replaced with `~` during dataset preparation so the model does not have to reproduce multi-word names verbatim.

## Constrained generation

`src/unprinted/gpt2/constrained.py` combines two strategies:

1. **Free sampling**: when colors (or a name) are requested, they go straight into the prompt (`<START> <COLORS> WU <NAME>`), and the model generates full cards in batches while filtering for any remaining constraints like card type or rarity.
2. **Forced decoding**: if free sampling still does not yield enough matches (for instance, a very rare type or mana value combination), the card is built field by field, injecting constraints at the right markers.

Adding `<COLORS>` at the front fixed the hardest failure case: requesting a white-blue creature (`--colors WU --type Creature`) used to produce 0/512 free matches and fall back to forced decoding with off-theme names; with color conditioning, generation runs more than twice as fast and keeps names and mechanics on-color. Older checkpoints without `<COLORS>` in their vocabulary (such as the legacy Spanish model) automatically fall back to the original prefix.

## Best-of-N selection

For each card shown to the user, the generator produces four candidates and passes them through `src/unprinted/eval/score.py`:

- **Filter**: rejects malformed cards (for example, a creature missing power/toughness or an invalid mana cost), exact name copies or near-copies of training cards, and effects that fall outside the card's colors according to a color-pie table learned from the training split. Every rejected candidate keeps the reason it was dropped.
- **Score**: ranks surviving candidates by `coherence × novelty`. *Coherence* is the fraction of 3-word sequences in the rules text that appear in at least one real card; *novelty* penalizes cards that are too close to any single real card.

Multiplying the two avoids the two obvious failure modes: copying a real card (high coherence, low novelty) and writing grammatical-looking gibberish (high novelty, low coherence). If all candidates fail the filter, the least bad one is returned with a warning.

## Post-training alignment (RFT, DPO, GRPO)

Supervised fine-tuning teaches GPT-2 how real cards look, but never tells it what *not* to generate. `src/unprinted/posttrain/` distills the shared judge (`quality × P(real)`, or `0` on filter rejection) directly into the model weights using three techniques implemented from scratch in PyTorch:

- **RFT (`rft.py`)**: samples a pool of cards from SFT, keeps the highest-reward accepted examples, and runs a short fine-tuning pass on them.
- **DPO (`dpo.py`)**: groups cards generated for the same `<COLORS>` prompt into `(chosen, rejected)` pairs with a clear reward margin, increasing `log pi_theta(y_w | x)` and decreasing `log pi_theta(y_l | x)` while staying anchored to the frozen SFT reference (`beta = 0.1`).
- **GRPO (`grpo.py`)**: online RL in groups of `G` cards per prompt with group-relative normalized advantages (no critic network), PPO clipping, and Schulman's per-token KL penalty toward the frozen SFT reference.

Among the three, **DPO** delivers the best balance of single-sample quality, diversity, and rarity fidelity without reward hacking (see [Evaluation](evaluation.md#post-training-sft-rft-dpo-grpo)).
