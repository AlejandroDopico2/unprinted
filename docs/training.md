# Training

Data and model weights are kept out of git and regenerated locally with the scripts below.

## Dataset

Card data comes from [Scryfall bulk data](https://scryfall.com/docs/api/bulk-data) rather than card-by-card API scraping.

```bash
uv run python -m unprinted.data.scryfall            # downloads oracle_cards + all_cards (~425 MB)
uv run python -m unprinted.data.build               # -> data/processed/cards_en.jsonl (31.4k cards)
uv run python -m unprinted.data.build --lang es     # -> data/processed/cards_es.jsonl (23.4k cards)
```

`build` outputs one row per unique card (`oracle_id`), picking the most recent printing in that language (for Spanish, a printing with translated name, type, and rules text). It currently includes only single-faced game cards and excludes playtest and non-game products. Each row also stores the English Oracle text and artwork metadata (`illustration_id`, `art_crop`, `artist`) for future illustration work. Rarity is taken from the first printing so reprints in *The List* or *Secret Lair* do not skew it.

The 90/5/5 train/val/test split is deterministic by `oracle_id`. Cards are serialized into the tagged text format described in [How it works](how-it-works.md#serializing-cards-as-text) (`src/unprinted/data/format.py`).

## Fine-tuning GPT-2

```bash
uv run python -m unprinted.gpt2.train                     # -> models/gpt2_cards_en (~10 min on a local GPU)
uv run python -m unprinted.gpt2.generate -n 5
uv run python -m unprinted.gpt2.generate --prompt "<START> <NAME> Abyssal Dragon <COST> {4}{B}{R}"
```

Training starts from `openai-community/gpt2` (124M parameters). A `mtgforge.json` metadata file with the language and base model is written alongside the weights.

## Character-level name RNN

```bash
uv run python -m unprinted.rnn.train                      # -> models/rnn_names_en.pt
uv run python -m unprinted.rnn.generate -n 10 --prefix "Dragon"
uv run python -m unprinted.rnn.tune --trials 30           # Optuna hyperparameter search
```

Each checkpoint bundles the weights, character vocabulary, and hyperparameters in a single `.pt` file.

## Real-vs-generated discriminator

```bash
uv run python -m unprinted.discriminator.dataset          # -> data/processed/discriminator_en.jsonl
uv run python -m unprinted.discriminator.train            # -> models/discriminator_en
```

Fine-tunes `distilroberta-base` (configurable with `--base-model`) on balanced real cards vs. filtered GPT-2 outputs without `<NAME>`, selecting the best checkpoint by validation ROC-AUC.

## Publishing to Hugging Face Hub

The English GPT-2 model is published at [AlexDopico/mtgforge-gpt2-cards-en](https://huggingface.co/AlexDopico/mtgforge-gpt2-cards-en) in fp16, tagged sequentially (`v1`, `v2`, ...).

```bash
uv run python -m unprinted.hub --dry-run                  # evaluate and compare without uploading
uv run python -m unprinted.hub                            # upload if it beats the published version
uv run python -m unprinted.gpt2.train --publish-if-better # same check automatically after training
```

`unprinted.hub` evaluates the local checkpoint on the validation split and compares it against the Hub's `mtgforge.json`. It only uploads when validation loss improves by at least `0.002` and both runs are comparable (same base tokenizer and same validation split, verified via a dataset fingerprint). If rebuilding the dataset changes that fingerprint, pass `--force` along with `--notes` (which are appended to the model card's changelog).

Uploading requires a Hugging Face token in `MTGFORGE_HF_TOKEN` with permissions to create and write to repos.

## Languages

English is the primary target: all new work (validator, metrics, selection, and model improvements) is English-only. Spanish is kept in legacy mode—models can still be trained with `--lang es` and loaded in the local demo, but they do not receive new features. Language-specific terms (card types, mana ability phrasing) live in `src/unprinted/lang.py`.

Because the Spanish dataset stores each card alongside its English Oracle text (~23k aligned pairs with official terminology), it can later serve as a parallel corpus for translation or bilingual fine-tuning.
