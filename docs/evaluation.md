# Evaluation

```bash
uv run python -m unprinted.eval.check --generate 500      # structural rules: is the card well formed?
uv run python -m unprinted.eval.metrics --generate 500    # novelty, diversity and color pie
uv run python -m unprinted.eval.metrics --sample 500      # the same on real cards (reference)
```

- **Structure**: P/T only on creatures, valid costs, existing types...
- **Novelty**: names and rules copied from the train split.
- **Diversity**: repetition within the sample, and type, color and cost distributions
  compared with train.
- **Color pie**: effects that do not belong to the card's colors, with an effect x color
  table learned from train.

### Best-of-N

Several candidates are generated for each card shown, and the best one is kept:

```bash
uv run python -m unprinted.gpt2.selection -n 3 --type Creature   # generate and choose
uv run python -m unprinted.eval.best_of --cards 200              # compare N = 1, 4, 8
uv run python -m unprinted.gpt2.logprob                          # log-probability of the rules text
```

`unprinted/eval/score.py` works in two steps:

1. **Filter**: malformed, copied or off-color cards are rejected, with the reason.
2. **Score**: coherence (do its 3-word sequences appear in real cards?) x novelty (how
   different is it from the most similar real card?).

The score does not understand the text: a card can score 1.00 and make
little sense. The log-probability is only a measurement and is not part of the score: it
favors the most repeated texts.

## Results

| 200 cards per column | 1 candidate | 4 candidates | 8 candidates |
|---|---|---|---|
| Without a valid candidate | 27.5 % | **0 %** | 0 % |
| Names copied from a real card | 14 % | **0 %** | 0 % |
| Mean score (0 to 1) | 0.76 | **0.97** | 1.00 |
| Diversity (distinct 3-word sequences) | 0.63 | **0.62** | 0.63 |

Temperature 1.0. Copies disappear by construction; diversity had to be checked, and it does
not go down. Four candidates are enough: with eight, the score has almost nothing left to
improve.

As a reference, 87 % of the real cards of the test split pass the filter, with a mean score
of 0.74. A generated card scoring more than a real one does not mean it is better: the
score rewards common wording.

## What the score misses

It does not see errors of meaning. In a first review by hand, five cards scored 1.00 and
two of them made no sense, such as a condition that is always true. That is why the next
step is a discriminator, before using any score to train the model: it would learn to
exploit its holes.
