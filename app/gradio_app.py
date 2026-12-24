"""Public demo for Hugging Face Spaces (ZeroGPU). English cards only, without votes.

    uv run --group space python app/gradio_app.py

GPT-2 is downloaded from the Hub, always the same version. The name RNN and the real
cards (needed to score) are read from models/ and data/, which in the Space are filled
by mtgforge.space. ZeroGPU lends a GPU only while a function decorated with @spaces.GPU
runs; outside a Space the decorator does nothing.
"""

import dataclasses
import html

import spaces  # before torch: on ZeroGPU it patches it

# isort: split
import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from mtgforge.card import Card
from mtgforge.gpt2.constrained import (
    COLOR_ORDER,
    RARITIES,
    CardConstraints,
    ConstrainedGenerator,
    card_types,
)
from mtgforge.gpt2.selection import BestOfGenerator, Selection
from mtgforge.paths import MODELS_DIR
from mtgforge.render import COLORS, CSS, RARITY_LABELS, candidates_html, card_html
from mtgforge.rnn.generate import generate_name
from mtgforge.rnn.model import load_checkpoint

MODEL_REPO = "AlexDopico/mtgforge-gpt2-cards-en"
MODEL_REVISION = "v2"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Each visitor has a few minutes of GPU per day: a request has to be cheap.
MAX_CARDS = 3
CANDIDATES = 4
MAX_TEXT = 60  # characters of the name and the subtype
ANY, COLORLESS = "Any", "Colorless"

# ZeroGPU asks for the models to be loaded at module level, not on the first request.
tokenizer = AutoTokenizer.from_pretrained(MODEL_REPO, revision=MODEL_REVISION)
model = AutoModelForCausalLM.from_pretrained(MODEL_REPO, revision=MODEL_REVISION)
best_of = BestOfGenerator.from_train(
    ConstrainedGenerator(model.to(DEVICE).eval(), tokenizer, max_rounds=4), CANDIDATES
)
# The RNN is small: on CPU it does not spend the visitor's GPU time.
rnn, vocab = load_checkpoint(MODELS_DIR / "rnn_names_en.pt")


def clean(text: str | None) -> str:
    """Free text from the user, without anything that looks like a marker (<END>)."""
    return " ".join((text or "").replace("<", "").replace(">", "").split())[:MAX_TEXT]


def build_constraints(
    name, colors, card_type, subtype, rarity, fix_mana_value, mana_value
) -> CardConstraints:
    """From the values of the form to constraints. Raises gr.Error if they clash."""
    colors = colors or []
    if COLORLESS in colors and len(colors) > 1:
        raise gr.Error("A card cannot be colorless and have colors.")
    letters = {letter for letter, color in COLORS.items() if color in colors}
    return CardConstraints(
        name=clean(name),
        colors=letters if colors else None,
        mana_value=int(mana_value) if fix_mana_value else None,
        card_type="" if card_type == ANY else card_type,
        subtype=clean(subtype),
        rarity="" if rarity == ANY else rarity.lower(),
    )


def invent_name(temperature: float) -> str:
    """A name from the RNN. If it already exists, it tries again a few times."""
    for _ in range(10):
        name = generate_name(rnn, vocab, temperature)
        if not best_of.index.name_in_train(Card(name)):
            break
    return name


def gpu_seconds(requests: list[CardConstraints], n: int, temperature: float) -> int:
    """GPU time reserved: a visitor with less quota left than this cannot generate."""
    return 15 if all(r.is_empty() for r in requests) else 45


@spaces.GPU(duration=gpu_seconds)
def generate_cards(
    requests: list[CardConstraints], n: int, temperature: float
) -> list[Selection]:
    """`n` cards for each request."""
    return [c for r in requests for c in best_of.generate(r, n, temperature)]


def selection_html(selection: Selection) -> str:
    generated, verdict = selection.generated, selection.verdict
    parts = [
        card_html(generated.card, generated.forced, "en"),
        f"<p>Score <b>{verdict.score:.2f}</b> · best of {len(selection.others) + 1}</p>",
    ]
    if verdict.reasons:
        why = html.escape(" ".join(v.message for v in verdict.reasons))
        parts.append(
            "<p>⚠️ No candidate passed the filter; this is the least bad. "
            f"<small>{why}</small></p>"
        )
    parts.append(
        f"<details><summary>Not chosen ({len(selection.others)})</summary>"
        f"{candidates_html(selection)}</details>"
    )
    return f'<div class="result">{"".join(parts)}</div>'


def on_generate(n, temperature, use_rnn, *form) -> str:
    # The limits of the sliders are not checked for the requests made through the API.
    n = min(max(int(n), 1), MAX_CARDS)
    temperature = min(max(float(temperature), 0.1), 1.5)
    constraints = build_constraints(*form)
    if use_rnn and not constraints.name:
        requests = [
            dataclasses.replace(constraints, name=clean(invent_name(0.8)))
            for _ in range(n)
        ]
        cards = generate_cards(requests, 1, temperature)
    else:
        cards = generate_cards([constraints], n, temperature)
    return f'<div class="results">{"".join(map(selection_html, cards))}</div>'


PAGE_CSS = """
.results { display: flex; flex-wrap: wrap; gap: 24px; }
.result { flex: 1 1 280px; max-width: 360px; }
.result details { margin-bottom: 1rem; }
.result summary { cursor: pointer; margin-bottom: .6em; }
/* Gradio's own text color would win over the card's in dark mode. */
.result .mtg-card .bar *, .result .mtg-card .textbox *, .result .mtg-card .pt { color: #111; }
.result .pip { display: inline-block; }
"""

INTRO = """# 🃏 MTG Nameforge
Invents *Magic: The Gathering* cards with a small GPT-2 fine-tuned on the real ones.
Several candidates are written for each card: malformed, copied and off-color ones are
discarded, and the best one is kept."""

NOTES = f"""**Forced** cards were built field by field to satisfy your options, so they can
be less coherent than **free** ones. The score measures how much the text sounds like
Magic and how new it is, not whether the card makes sense.

Model: [{MODEL_REPO}](https://huggingface.co/{MODEL_REPO}). Unofficial fan project, not
affiliated with or endorsed by Wizards of the Coast, which owns Magic's card names and
texts. Card data and mana symbols: [Scryfall](https://scryfall.com)."""


with gr.Blocks(title="MTG Nameforge") as demo:
    gr.Markdown(INTRO)
    with gr.Row():
        with gr.Column(scale=1, min_width=280):
            colors = gr.CheckboxGroup(
                [*(COLORS[c] for c in COLOR_ORDER), COLORLESS],
                label="Colors",
                info="Exactly these. None: any.",
            )
            card_type = gr.Dropdown([ANY, *card_types("en")], value=ANY, label="Type")
            subtype = gr.Textbox(
                label="Subtype",
                placeholder="Dragon, Elf, Aura, Equipment...",
                max_length=MAX_TEXT,
            )
            name = gr.Textbox(
                label="Name",
                placeholder="Leave empty to invent one",
                max_length=MAX_TEXT,
            )
            with gr.Accordion("More options", open=False):
                rarity = gr.Dropdown(
                    [ANY, *(RARITY_LABELS[r] for r in RARITIES)],
                    value=ANY,
                    label="Rarity",
                )
                fix_mana_value = gr.Checkbox(label="Fix mana value")
                mana_value = gr.Slider(0, 12, 3, step=1, label="Mana value")
                use_rnn = gr.Checkbox(
                    label="Invent the name with the RNN",
                    info="A smaller model that only writes names, letter by letter.",
                )
                temperature = gr.Slider(
                    0.1,
                    1.5,
                    1.0,
                    step=0.05,
                    label="Temperature",
                    info="Higher: more creative and more mistakes.",
                )
            n = gr.Slider(1, MAX_CARDS, MAX_CARDS, step=1, label="How many")
            button = gr.Button("Generate cards", variant="primary")
        with gr.Column(scale=3):
            output = gr.HTML(min_height=320)
    gr.Markdown(NOTES)
    form = [name, colors, card_type, subtype, rarity, fix_mana_value, mana_value]
    button.click(
        on_generate, [n, temperature, use_rnn, *form], output, api_name="generate"
    )


if __name__ == "__main__":
    demo.launch(css=CSS + PAGE_CSS)
