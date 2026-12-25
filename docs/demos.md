# Demos

Unprinted ships with two interfaces: a local Streamlit app for experimenting and collecting human votes, and a public Gradio app built for Hugging Face Spaces.

## Local demo (Streamlit)

```bash
uv run streamlit run app/streamlit_app.py
```

The local app lets you pick the card language and model (either GPT-2 for full cards or the character-level RNN for names only). With GPT-2, you can optionally fix the name (or generate one with the RNN), colors, mana value, type, subtype, and rarity. Constraints use the free-then-forced decoding strategy described in [How it works](how-it-works.md#constrained-generation).

For English cards, the app runs best-of-N selection and shows the score along with the discarded candidates and why each was dropped. You can also vote 👍/👎 on any card with an optional note; votes are appended to `data/feedback/votes.jsonl` (local only, outside git) to evaluate future judges and build preference data.

Models are loaded from `models/` (`gpt2_cards_<lang>` and `rnn_names_<lang>.pt`), or from the path set in `UNPRINTED_MODELS_DIR`.

## Public demo (Hugging Face Space)

`app/gradio_app.py` is the public version: English-only and without voting. It uses Gradio because Hugging Face's free ZeroGPU tier only supports Gradio Spaces.

```bash
uv run --group space python app/gradio_app.py             # run locally
uv run --group space python -m unprinted.space --dry-run  # stage the Space in build/space
uv run --group space python -m unprinted.space            # build and upload
```

Uploading publishes the `unprinted` package, the name RNN, and the trimmed training cards needed by the scorer. The GPT-2 weights are downloaded at startup from their Hub repo at a pinned revision.
