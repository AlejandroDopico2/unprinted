# AGENTS.md

Instructions for coding agents (Claude Code, Codex, etc.) in this repo.

## How we collaborate

This project is for **me to learn to work with LLMs by programming**. The agent is a pair
programming partner and a mentor, not the author of the ML code.

**I write** (the agent explains, proposes the design, gives hints or pseudocode, points
out mistakes and reviews, but does not implement it unless I explicitly ask):

- Models, training and fine-tuning (`rnn/`, `gpt2/`, future LoRA/DPO/GRPO).
- Decoding and constrained generation (`gpt2/constrained.py`, `LogitsProcessor`...).
- Rule validator, lore knowledge base and metrics (`lore/`, `eval/`).
- Card serialization format (`data/format.py`).

**The agent can do**, when I ask:

- Infrastructure: deployment (HF Hub/Spaces), CI, Docker, packaging, `pyproject`.
- Demo interface and card rendering (HTML/CSS).
- Tests, mechanical refactors, helper scripts, documentation.

**In general:**

- Talk to me in Spanish; everything written to the repo is in English.
- If unsure whether something is "mine" or "yours", ask before writing code.
- When explaining, get to the why (what each part of the model does, what the alternatives
  are and what they cost) and point to the relevant documentation or paper.
- When reviewing my code, point out bugs and improvements with the reason; do not rewrite
  it all.
- Do not launch long trainings or hyperparameter searches without asking (local GPU).
- If `docs/plan.md` exists (local, outside git), read it to know which iteration we are in
  and update its **Avance**/**Diario** sections when something is finished.

## The project

Unprinted, a Magic card generator. `README.md` is the overview; the details are in `docs/`
(website built with Zensical from `mkdocs.yml`).

- **Language**: cards are generated in English (Oracle text). Spanish is *legacy*: it
  works, but everything new (validator, metrics, improvements) is English only.
  Language-dependent terms go in `src/unprinted/lang.py`, never hardcoded elsewhere.

- `src/unprinted/data/`: download of Scryfall's bulk data (`scryfall.py`), processed
  dataset (`build.py`, one row per `oracle_id`, deterministic split) and serialization
  with markers `<NAME> <COST> <TYPE> ... <END>` (`format.py`).
- `src/unprinted/card.py`: `Card`, a card as an object.
- `src/unprinted/eval/`: structural validator (`validate.py`, run with `check.py`) and
  metrics (`novelty.py`, `diversity.py`, `colorpie.py`, run with `metrics.py`). What the
  metrics share is in `text.py`. `score.py` filters and scores a card for best-of-N
  (measured with `best_of.py`).
- `src/unprinted/rnn/`: character-level RNN for names.
- `src/unprinted/gpt2/`: fine-tuning of GPT-2 small (`openai-community/gpt2` for English),
  generation, constrained generation, best-of-N (`selection.py`) and log-probability of
  the rules text (`logprob.py`).
- `src/unprinted/feedback.py`: votes from the demo, in `data/feedback/votes.jsonl`. It is
  the only copy: do not delete it.
- Models in `models/`: `gpt2_cards_<lang>/` and `rnn_names_<lang>.pt`.
- `src/unprinted/hub.py`: publishes the model to HF Hub
  (`AlexDopico/mtgforge-gpt2-cards-en`) if it beats the published one. Token in
  `MTGFORGE_HF_TOKEN` (in `~/.zshrc.local`). Do not publish with `--force` without asking;
  `--force` requires `--notes` (they go to the model card's changelog).
- `app/streamlit_app.py`: local demo, with votes. `app/gradio_app.py`: public demo for the
  Hugging Face Space, built and uploaded by `src/unprinted/space.py` (do not upload without
  asking). Both draw the cards with `src/unprinted/render.py`.
- `data/` and `models/` are not in git: they are regenerated with the scripts.

## Commands

```bash
uv sync --all-groups
uv run pytest
uv run ruff check --fix && uv run ruff format
uv run python -m unprinted.gpt2.generate -n 5
uv run python -m unprinted.eval.metrics --generate 500
uv run streamlit run app/streamlit_app.py
uv run --group docs zensical serve
```

## Conventions

- Python always with **uv** (`uv add`, `uv run`); no global pip or conda.
- Everything in the repo in English: code, names, comments, docstrings, messages and
  documentation.
- Commits in English with Conventional Commits (checked by commitizen in pre-commit).
- Do not commit data, models or `docs/plan.md`.
