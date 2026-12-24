# Demos

## Local demo

```bash
uv run streamlit run app/streamlit_app.py
```

The interface is in English. It lets you choose the language of the cards and the model:
the RNN (names only) or GPT-2 (whole cards). With GPT-2 you can set, all optional: name
(or make one up with the RNN), colors, mana value, type, subtype and rarity. First, cards
are generated freely and those that satisfy the constraints are kept; if there are not
enough, they are built field by field inserting the constraints (marked as *forced*). See
`unprinted/gpt2/constrained.py`.

English cards are chosen with best-of-N: the demo shows the score, the discarded
candidates and why. Cards can be voted 👍/👎 with a reason; the votes are appended to
`data/feedback/votes.jsonl` (local, not in git) as preference data for later training.

It looks for the models in `models/` (`rnn_names_<lang>.pt` and `gpt2_cards_<lang>`); the
folder can be changed with `UNPRINTED_MODELS_DIR`.

## Hugging Face Space

`app/gradio_app.py` is the public version: English cards only and no votes. It uses Gradio
because ZeroGPU, the free GPU of Hugging Face Spaces, only works with it.

```bash
uv run --group space python app/gradio_app.py                  # locally
uv run --group space python -m unprinted.space --dry-run        # builds the Space in build/space
uv run --group space python -m unprinted.space                  # builds and uploads it
```

Uploading makes public the code of the package, the name RNN and the train cards that the
score needs. GPT-2 is downloaded from its Hub repo, at a fixed version.
