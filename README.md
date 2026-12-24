# MTG Nameforge

Magic: The Gathering card generator: from names (character-level RNN) to whole cards with
cost, type, rules text and power/toughness (fine-tuned transformer).

Cards are generated **in English**, from the Oracle text: it is the canonical, up-to-date
wording, there are 35 % more cards than in Spanish and the base models are better. The
Spanish model is kept as *legacy* (see [Languages](#languages)).

## Installation

With [uv](https://docs.astral.sh/uv/) (it installs Python 3.12 and torch with CUDA 12.8 if
needed):

```bash
uv sync --all-groups          # dependencies + dev and tune groups
uv run pre-commit install --hook-type pre-commit --hook-type commit-msg
uv run pytest
```

All the commands below are run with `uv run`.

## Data

The data comes from [Scryfall's bulk data](https://scryfall.com/docs/api/bulk-data) (no
card-by-card scraping) and is not stored in git.

```bash
uv run python -m mtgforge.data.scryfall            # downloads oracle_cards + all_cards (~425 MB)
uv run python -m mtgforge.data.build               # -> data/processed/cards_en.jsonl (31.4k cards)
uv run python -m mtgforge.data.build --lang es     # -> data/processed/cards_es.jsonl (23.4k cards)
```

`build` keeps one row per unique card (`oracle_id`): the most recent printing in that
language (for Spanish, one with its name, type and text translated). For now it only
includes single-faced cards, and leaves out playtest cards and products that are not game
cards. Each row also stores the English (Oracle) version and the illustration data
(`illustration_id`, `art_crop`, `artist`) for the future image model. The rarity is that
of the first printing (reprints in The List or Secret Lair change it). The
train/val/test split (90/5/5) is deterministic by `oracle_id`.

Each card is serialized for the models like this (see `mtgforge/data/format.py`).
References to the card's own name (or to the short name of legendary cards) are replaced
with `~`:

```
<START> <NAME> Lightning Bolt <COST> {R} <TYPE> Instant <TEXT> ~ deals 3 damage to any target. <RARITY> common <END>
```

## Models

### Names: character-level RNN

```bash
uv run python -m mtgforge.rnn.train                      # -> models/rnn_names_en.pt
uv run python -m mtgforge.rnn.generate -n 10 --prefix "Dragon"
uv run python -m mtgforge.rnn.tune --trials 30           # hyperparameter search with Optuna
```

The checkpoint stores weights, vocabulary and hyperparameters together.

### Whole cards: fine-tuned GPT-2

```bash
uv run python -m mtgforge.gpt2.train                     # -> models/gpt2_cards_en (~10 min on an RTX 3080 Ti)
uv run python -m mtgforge.gpt2.generate -n 5
uv run python -m mtgforge.gpt2.generate --prompt "<START> <NAME> Abyssal Dragon <COST> {4}{B}{R}"
```

Base model: OpenAI's GPT-2 small (124M). `mtgforge.json`, with the language and the base
model, is saved next to the weights.

### Publishing to Hugging Face Hub

The English model is published at
[AlexDopico/mtgforge-gpt2-cards-en](https://huggingface.co/AlexDopico/mtgforge-gpt2-cards-en)
(fp16 weights, one version per tag: `v1`, `v2`...).

```bash
uv run python -m mtgforge.hub --dry-run                  # evaluates and compares, without uploading
uv run python -m mtgforge.hub                            # uploads if it beats the published one
uv run python -m mtgforge.gpt2.train --publish-if-better # the same, when training ends
```

`mtgforge.hub` evaluates the local model on the val split and compares it with the Hub's
`mtgforge.json`. It only publishes if the val loss improves by at least 0.002 and both
models are comparable: same base model (tokenizer) and same val split, identified by a
dataset fingerprint. Rebuilding the data can change it, and then `--force` is needed,
with `--notes` to explain the change (they go to the model card's changelog). It needs a
Hugging Face token in `MTGFORGE_HF_TOKEN`, with permission to create repos and write to
the ones it created.

## Evaluation

```bash
uv run python -m mtgforge.eval.check --generate 500      # structural rules: is the card well formed?
uv run python -m mtgforge.eval.metrics --generate 500    # novelty, diversity and color pie
uv run python -m mtgforge.eval.metrics --sample 500      # the same on real cards (reference)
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
uv run python -m mtgforge.gpt2.selection -n 3 --type Creature   # generate and choose
uv run python -m mtgforge.eval.best_of --cards 200              # compare N = 1, 4, 8
uv run python -m mtgforge.gpt2.logprob                          # log-probability of the rules text
```

`mtgforge/eval/score.py` works in two steps:

1. **Filter**: malformed, copied or off-color cards are rejected, with the reason.
2. **Score**: coherence (do its 3-word sequences appear in real cards?) x novelty (how
   different is it from the most similar real card?).

With 200 cards at temperature 1.0, N = 1 leaves 27.5 % of them without a valid candidate;
N = 4, none. The score does not understand the text: a card can score 1.00 and make
little sense. The log-probability is only a measurement and is not part of the score: it
favors the most repeated texts.

## Demo

```bash
uv run streamlit run app/streamlit_app.py
```

The interface is in English. It lets you choose the language of the cards and the model:
the RNN (names only) or GPT-2 (whole cards). With GPT-2 you can set, all optional: name
(or make one up with the RNN), colors, mana value, type, subtype and rarity. First, cards
are generated freely and those that satisfy the constraints are kept; if there are not
enough, they are built field by field inserting the constraints (marked as *forced*). See
`mtgforge/gpt2/constrained.py`.

English cards are chosen with best-of-N: the demo shows the score, the discarded
candidates and why. Cards can be voted 👍/👎 with a reason; the votes are appended to
`data/feedback/votes.jsonl` (local, not in git) as preference data for later training.

It looks for the models in `models/` (`rnn_names_<lang>.pt` and `gpt2_cards_<lang>`); the
folder can be changed with `MTGFORGE_MODELS_DIR`.

### Hugging Face Space

`app/gradio_app.py` is the public version: English cards only and no votes. It uses Gradio
because ZeroGPU, the free GPU of Hugging Face Spaces, only works with it.

```bash
uv run --group space python app/gradio_app.py                  # locally
uv run --group space python -m mtgforge.space --dry-run        # builds the Space in build/space
uv run --group space python -m mtgforge.space                  # builds and uploads it
```

Uploading makes public the code of the package, the name RNN and the train cards that the
score needs. GPT-2 is downloaded from its Hub repo, at a fixed version.

## Languages

English is the main language: everything new (validator, metrics, model improvements) is
English only. Spanish is *legacy*: its models are trained with `--lang es` and can be used
in the demo, but get no improvements. Everything language-dependent (card types, verb of
mana abilities) is in `mtgforge/lang.py`.

The idea for bringing Spanish back is that the Spanish dataset is also a parallel corpus:
~23k cards next to their English Oracle text, with the official terminology, to translate
the generated cards or train a bilingual model.

## Roadmap

- [x] Data pipeline from Scryfall's bulk data
- [x] English as the main language (Spanish as *legacy*)
- [x] Evaluation: structural validator, novelty, diversity and color pie
- [x] Best-of-N generation: filter, score and choose
- [ ] Real/generated discriminator as a better score
- [ ] LoRA fine-tuning of a small modern LLM and field-conditioned generation
- [ ] Illustration dataset (art crops + VLM captions) and diffusion LoRA
- [ ] Card rendering and demo on Hugging Face Spaces

## Disclaimer

Non-profit fan project, not affiliated with Wizards of the Coast. Magic's texts and
illustrations belong to Wizards of the Coast and its artists. The data is obtained from
Scryfall in accordance with its [API usage policy](https://scryfall.com/docs/api).
