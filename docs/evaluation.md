# Evaluation

Evaluating generated Magic cards is awkward: a card needs to follow strict structural rules and respect the color pie, while still inventing something new. Unprinted tracks offline corpus metrics alongside a best-of-N benchmark.

## Offline metrics

```bash
uv run python -m unprinted.eval.check --generate 500      # structural rules check
uv run python -m unprinted.eval.metrics --generate 500    # novelty, diversity, and color pie
uv run python -m unprinted.eval.metrics --sample 500      # same metrics on real cards (baseline)
```

The suite covers four areas:

- **Structure**: power/toughness only on creatures, valid mana costs, recognized card types, and well-formed fields.
- **Novelty**: exact name copies and near-duplicate rules text compared against the training split.
- **Diversity**: distinct n-gram ratios within the generated sample, plus type, color, and mana-value distributions compared against training data.
- **Color pie**: flags effects that rarely or never appear in the card's colors, using an effect-by-color table learned from the training split.

## Best-of-N scoring

```bash
uv run python -m unprinted.gpt2.selection -n 3 --type Creature   # generate and rank
uv run python -m unprinted.eval.best_of --cards 200              # compare N = 1, 4, 8
uv run python -m unprinted.gpt2.logprob                          # rules-text log-probability
```

`src/unprinted/eval/score.py` first applies the filter (structure, copies, color pie) and then ranks surviving candidates by `coherence × novelty` (see [How it works](how-it-works.md#best-of-n-selection)).

Rules-text log-probability (`unprinted.gpt2.logprob`) is measured separately and deliberately left out of the score: it rewards common boilerplate and pushes selection toward generic, repetitive cards.

## Results

200 generated cards per column, temperature 1.0:

| Metric | 1 candidate | 4 candidates | 8 candidates |
|---|---|---|---|
| No valid candidate | 27.5% | **0%** | 0% |
| Real card names copied | 14% | **0%** | 0% |
| Mean score (0 to 1) | 0.76 | **0.97** | 1.00 |
| Diversity (distinct 3-grams) | 0.63 | **0.62** | 0.63 |

Four candidates are the sweet spot: invalid outputs and copied names disappear without hurting 3-gram diversity, and doubling to eight leaves almost no headroom left in the score.

As a sanity check, 87% of real cards in the test split pass the same filter, with a mean score of 0.74. Generated cards outscoring real ones does not mean they are better cards—it just reflects that n-gram coherence rewards familiar wording over unusual real designs.

## Where the score falls short

The score has no understanding of game logic or card semantics. In a first manual check of five generated cards that all scored 1.00, two did not make sense mechanically:

- One fetched an artifact with mana value 2 or less, then checked whether its mana value was 3 or less (a condition that is always true).
- Another checked whether a 2/2 creature had power 2 or greater, which only fails if something shrinks it first.

GPT-2 small writes clause by clause: each piece looks like valid Magic templating, even when two clauses contradict or make each other redundant.

## Real-vs-generated discriminator

To catch flaws that n-grams miss, `unprinted.discriminator` trains a bidirectional encoder (`distilroberta-base`) to tell real cards from GPT-2 outputs:

```bash
uv run python -m unprinted.discriminator.dataset --train-n 28000 --val-n 1500 --test-n 1500
uv run python -m unprinted.discriminator.train --epochs 6 --batch-size 64
uv run python -m unprinted.gpt2.selection -n 3 --discriminator
```

Two details keep the classifier from taking shortcuts: negatives are filtered through `eval.score.reject_reasons` first (hard negatives, so it cannot just re-learn the structural validator), and `<NAME>` is stripped from the input (so it cannot memorize real card names).

On a balanced 3,000-card test split (1,500 real + 1,500 filtered generated):

- **Test accuracy**: `71.4%` · **ROC-AUC**: `0.795` (`0.820` within creatures alone, `0.795` within instants).
- **Length shortcut check**: `corr(P(real), length) = -0.005`.
- **Best-of-4 reranking (`quality × P(real)`, 200 cards, T=1.0)**: changes the winning candidate in `58.5%` of groups, raises mean `P(real)` from `0.232` to `0.428`, and increases `distinct-3` diversity from `0.626` to `0.667`.

Before using this judge as a reward for DPO or GRPO, the remaining check is measuring agreement against a larger batch of human votes collected in the local demo.

## Color conditioning (v2 vs. v3)

Adding `<COLORS>` at the start of each sequence (`v3`) keeps unconditioned quality on par with `v2` (500 cards, temperature 1.0, seed 0):

| Metric | v2 (no `<COLORS>`) | v3 (`<COLORS>` prefix) |
|---|---|---|
| Hard structural violations | 0.0% | **0.0%** |
| Color distribution distance to train (TV) | 0.119 | **0.099** |
| Repeated names in sample | 2.4% | **1.2%** |
| Diversity (distinct 3-grams) | 0.507 | 0.497 |

The main gain is on constrained requests. Generating 3 white-blue creatures (`--colors WU --type Creature`, best-of-4) dropped from **19.3 s** to **8.4 s** total (including model and index loading), raised filter acceptance from 8/12 to **11/12** candidates with 0 copied names, and eliminated off-theme names caused by forced decoding.
