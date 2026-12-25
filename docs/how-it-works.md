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
<START> <NAME> Lightning Bolt <COST> {R} <TYPE> Instant <TEXT> ~ deals 3 damage to any target. <RARITY> common <END>
```

Field order matters. Generation runs left to right, so by the time the model writes `<TEXT>`, it already has the name, mana cost, and type line in context. Self-references to the card's name (or the short name of legendary cards) are replaced with `~` during dataset preparation so the model does not have to reproduce multi-word names verbatim.

## Constrained generation

Fixing fields like card type or colors is tricky when `<NAME>` and `<COST>` come first in the sequence. `src/unprinted/gpt2/constrained.py` combines two strategies:

1. **Free sampling**: generate full cards in batches and keep the ones that match the requested options. This produces the most coherent results because every field is generated together.
2. **Forced decoding**: if free sampling does not return enough matches, build the card field by field and inject the requested constraints at the right markers. This always satisfies the request, but earlier fields (like the name) are chosen before the model sees the forced type.

Rare combinations almost always fall back to forced decoding. In a test of 512 freely generated cards, none came out as a white-blue creature. Moving color identity to the start of the sequence in a future training run should fix this without needing forced decoding.

## Best-of-N selection

For each card shown to the user, the generator produces four candidates and passes them through `src/unprinted/eval/score.py`:

- **Filter**: rejects malformed cards (for example, a creature missing power/toughness or an invalid mana cost), exact name copies or near-copies of training cards, and effects that fall outside the card's colors according to a color-pie table learned from the training split. Every rejected candidate keeps the reason it was dropped.
- **Score**: ranks surviving candidates by `coherence × novelty`. *Coherence* is the fraction of 3-word sequences in the rules text that appear in at least one real card; *novelty* penalizes cards that are too close to any single real card.

Multiplying the two avoids the two obvious failure modes: copying a real card (high coherence, low novelty) and writing grammatical-looking gibberish (high novelty, low coherence). If all candidates fail the filter, the least bad one is returned with a warning.
