# Unprinted

A fine-tuned GPT-2 small model that generates *Magic: The Gathering* cards (name, mana cost, type line, rules text, and power/toughness) trained on ~28,000 real English cards.

![Three generated cards: Spire Cavalry; Arachnus, the Living Cure; and Daring Operative](docs/assets/cards.png)

*Sample output from the model, cherry-picked from a batch of 40.*

[Live demo](https://huggingface.co/spaces/AlexDopico/unprinted) ·
[Docs](https://unprinted.dopico.dev) ·
[Model on Hugging Face](https://huggingface.co/AlexDopico/mtgforge-gpt2-cards-en)

## How it works

A fine-tuned language model gets the voice of Magic right, but left on its own it still copies real card names, breaks structural rules, or puts off-color effects on a card. Instead of taking the first output, Unprinted generates several candidates per card, filters out invalid ones, and picks the best:

```mermaid
flowchart LR
    A[Options] --> B[Fine-tuned GPT-2]
    B --> C[4 candidates]
    C --> D{Filter}
    D -- malformed, copied,<br>off-color --> X[Discarded,<br>with reason]
    D -- valid --> E[Score]
    E --> F[Selected card]
```

The filter checks card structure (such as power/toughness only on creatures), rejects existing names and near-copies from the training set, and flags off-color effects using a color-pie table learned from real cards. Surviving candidates are ranked by `coherence × novelty` to balance fluent Magic wording against copying. You can also constrain generation by name, colors, type, mana value, or rarity.

See [How it works](docs/how-it-works.md) for the serialization format, constrained generation, and scoring details.

## Results

Evaluated on 200 generated cards per column (temperature 1.0):

| Metric | 1 candidate | 4 candidates | 8 candidates |
|---|---|---|---|
| No valid candidate | 27.5% | **0%** | 0% |
| Real card names copied | 14% | **0%** | 0% |
| Mean score (0 to 1) | 0.76 | **0.97** | 1.00 |
| Diversity (distinct 3-grams) | 0.63 | **0.62** | 0.63 |

Copies and malformed cards drop to zero by construction once the filter is in place. The main thing to verify was whether picking the top-scoring candidate would make cards repetitive, and distinct 3-gram diversity stays flat.

**Post-training (`v4`, DPO):** distilling the filter + `distilroberta-base` discriminator (`0.795` ROC-AUC) into GPT-2 with DPO implemented from scratch more than doubles `N=1` reward (`0.175 → 0.390`), raises single-sample acceptance from `66.8%` to `84.4%`, cuts name copying from `20.0%` to `11.6%`, and improves `distinct-3` diversity (`0.497 → 0.527`). We also implemented RFT and GRPO on the same reward—including an ablation showing Goodhart's Law (`94.6%` mythic collapse at `β=0.04`) and its fix with tighter KL regularization (`β=0.20`). Full tables in [Evaluation](docs/evaluation.md).

## Quick start

Requires [uv](https://docs.astral.sh/uv/) plus the local dataset and trained weights (see [Training](docs/training.md)).

```bash
uv sync --all-groups
uv run streamlit run app/streamlit_app.py                      # local demo
uv run python -m unprinted.gpt2.selection -n 3 --type Creature # CLI generation
uv run pytest
```

The repo also includes a small character-level RNN for generating card names on their own (available as an option in the demos).

## Roadmap

- [x] Data pipeline from Scryfall bulk data
- [x] Evaluation suite: structural validator, novelty, diversity, and color pie
- [x] Best-of-N generation: filter, score, and select
- [x] Real/generated discriminator as a better judge
- [x] Color conditioning so rare combinations do not need forced decoding
- [x] Preference training (RFT, DPO, GRPO)
- [ ] Modern small LLM with LoRA, plus card illustrations

## License and disclaimer

The code is released under the [MIT License](LICENSE), which does not cover Wizards of the Coast intellectual property.

Unprinted is an unofficial, non-profit fan project not affiliated with Wizards of the Coast. *Magic: The Gathering* card text and artwork belong to Wizards of the Coast and its artists. Card data is sourced from Scryfall under its [API usage policy](https://scryfall.com/docs/api).
