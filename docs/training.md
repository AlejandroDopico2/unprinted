# Training

## Data

The data comes from [Scryfall's bulk data](https://scryfall.com/docs/api/bulk-data) (no
card-by-card scraping) and is not stored in git.

```bash
uv run python -m unprinted.data.scryfall            # downloads oracle_cards + all_cards (~425 MB)
uv run python -m unprinted.data.build               # -> data/processed/cards_en.jsonl (31.4k cards)
uv run python -m unprinted.data.build --lang es     # -> data/processed/cards_es.jsonl (23.4k cards)
```

`build` keeps one row per unique card (`oracle_id`): the most recent printing in that
language (for Spanish, one with its name, type and text translated). For now it only
includes single-faced cards, and leaves out playtest cards and products that are not game
cards. Each row also stores the English (Oracle) version and the illustration data
(`illustration_id`, `art_crop`, `artist`) for the future image model. The rarity is that
of the first printing (reprints in The List or Secret Lair change it). The
train/val/test split (90/5/5) is deterministic by `oracle_id`.

Each card is serialized for the models like this (see `unprinted/data/format.py`).
References to the card's own name (or to the short name of legendary cards) are replaced
with `~`:

```
<START> <NAME> Lightning Bolt <COST> {R} <TYPE> Instant <TEXT> ~ deals 3 damage to any target. <RARITY> common <END>
```


## Cards: fine-tuned GPT-2

```bash
uv run python -m unprinted.gpt2.train                     # -> models/gpt2_cards_en (~10 min on an RTX 3080 Ti)
uv run python -m unprinted.gpt2.generate -n 5
uv run python -m unprinted.gpt2.generate --prompt "<START> <NAME> Abyssal Dragon <COST> {4}{B}{R}"
```

Base model: OpenAI's GPT-2 small (124M). `mtgforge.json`, with the language and the base
model, is saved next to the weights.


## Names: character-level RNN

```bash
uv run python -m unprinted.rnn.train                      # -> models/rnn_names_en.pt
uv run python -m unprinted.rnn.generate -n 10 --prefix "Dragon"
uv run python -m unprinted.rnn.tune --trials 30           # hyperparameter search with Optuna
```

The checkpoint stores weights, vocabulary and hyperparameters together.


## Publishing to Hugging Face Hub

The English model is published at
[AlexDopico/mtgforge-gpt2-cards-en](https://huggingface.co/AlexDopico/mtgforge-gpt2-cards-en)
(fp16 weights, one version per tag: `v1`, `v2`...).

```bash
uv run python -m unprinted.hub --dry-run                  # evaluates and compares, without uploading
uv run python -m unprinted.hub                            # uploads if it beats the published one
uv run python -m unprinted.gpt2.train --publish-if-better # the same, when training ends
```

`unprinted.hub` evaluates the local model on the val split and compares it with the Hub's
`mtgforge.json`. It only publishes if the val loss improves by at least 0.002 and both
models are comparable: same base model (tokenizer) and same val split, identified by a
dataset fingerprint. Rebuilding the data can change it, and then `--force` is needed,
with `--notes` to explain the change (they go to the model card's changelog). It needs a
Hugging Face token in `MTGFORGE_HF_TOKEN`, with permission to create repos and write to
the ones it created.


## Languages

English is the main language: everything new (validator, metrics, model improvements) is
English only. Spanish is *legacy*: its models are trained with `--lang es` and can be used
in the demo, but get no improvements. Everything language-dependent (card types, verb of
mana abilities) is in `unprinted/lang.py`.

The idea for bringing Spanish back is that the Spanish dataset is also a parallel corpus:
~23k cards next to their English Oracle text, with the official terminology, to translate
the generated cards or train a bilingual model.
