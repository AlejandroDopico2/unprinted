# How it works

```mermaid
flowchart LR
    A[Your options] --> B[Fine-tuned GPT-2]
    B --> C[4 candidates]
    C --> D{Filter}
    D -- malformed, copied,<br>off-color --> X[Discarded,<br>with the reason]
    D -- valid --> E[Score]
    E --> F[Best card]
```

## A card is a line of text

GPT-2 only knows how to continue text, so each card is written as a sequence with markers:

```
<START> <NAME> Lightning Bolt <COST> {R} <TYPE> Instant <TEXT> ~ deals 3 damage to any target. <RARITY> common <END>
```

The order matters: the model writes from left to right, so the rules text is written
"knowing" the name, the cost and the type. `~` stands for the card's own name, so that the
model does not have to copy it.

## Your options

Fixing the type of a card is not easy when the name and the cost come before it. Two
strategies are combined (`gpt2/constrained.py`):

1. **Free**: whole cards are generated in batches and those that satisfy the options are
   kept. They are the most coherent.
2. **Forced**: if there are not enough, the card is built field by field, inserting what
   was asked for. It always works, but the name was written before knowing the type.

Rare combinations are almost always forced: of 512 free cards, none was a white-blue
creature. Training the model with the colors at the beginning of the sequence should fix it.

## Best of several

For each card shown, four candidates are generated. `eval/score.py` judges them:

- **Filter**: malformed, copied and off-color cards are discarded, each with its reason.
- **Score**: coherence x novelty. *Coherence* is the fraction of the card's 3-word sequences
  that appear in some real card. *Novelty* goes down when a single real card looks too much
  like it.

Using both avoids the two easy tricks: copying a card (coherent, not new) and writing
nonsense (new, not coherent). If all the candidates are discarded, the least bad one is
shown with a warning.
