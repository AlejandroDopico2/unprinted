"""MTG Nameforge demo (English interface; cards in English or Spanish).

uv run streamlit run app/streamlit_app.py
"""

import dataclasses
import html
import os
from pathlib import Path

import streamlit as st
import torch

from mtgforge.card import Card
from mtgforge.feedback import load_votes, save_vote
from mtgforge.gpt2.constrained import (
    CardConstraints,
    ConstrainedGenerator,
    GeneratedCard,
    card_types,
)
from mtgforge.gpt2.selection import BestOfGenerator, Selection
from mtgforge.lang import LANGUAGES
from mtgforge.paths import MODELS_DIR
from mtgforge.render import (
    COLORS,
    CSS,
    RARITY_LABELS,
    candidates_html,
    card_html,
)
from mtgforge.rnn.generate import generate_name
from mtgforge.rnn.model import load_checkpoint

# Models per language: models/rnn_names_<lang>.pt and models/gpt2_cards_<lang>.
MODELS = Path(os.environ.get("MTGFORGE_MODELS_DIR", MODELS_DIR))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# English is the main language; Spanish is the old model, with no new improvements.
LANG_LABELS = {"en": "English", "es": "Español (legacy)"}


def rnn_path(lang: str) -> Path:
    return MODELS / f"rnn_names_{lang}.pt"


def gpt2_path(lang: str) -> Path:
    return MODELS / f"gpt2_cards_{lang}"


# --- Models --------------------------------------------------------------------


@st.cache_resource(show_spinner="Loading the RNN...")
def load_rnn(lang: str):
    return load_checkpoint(rnn_path(lang), DEVICE)


@st.cache_resource(show_spinner="Loading GPT-2...")
def load_gpt2(lang: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = gpt2_path(lang)
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path).to(DEVICE).eval()
    # On CPU, fewer free cards are generated before falling back to forced mode.
    if DEVICE == "cuda":
        return ConstrainedGenerator(model, tokenizer, batch_size=64, max_rounds=8)
    return ConstrainedGenerator(model, tokenizer, batch_size=16, max_rounds=3)


@st.cache_resource(show_spinner="Indexing the real cards...")
def load_best_of() -> BestOfGenerator:
    """The scoring compares with the real cards, and it is English only."""
    return BestOfGenerator.from_train(load_gpt2("en"))


# --- Interface ------------------------------------------------------------------


def missing_model(path: Path, command: str):
    st.error(
        f"No model found at `{path}`. Train it with:\n\n"
        f"```bash\nuv run python -m {command}\n```"
    )


def rnn_page(lang: str, n: int, temperature: float):
    st.subheader("Card names · character-level RNN")
    path = rnn_path(lang)
    if not path.exists():
        return missing_model(path, f"mtgforge.rnn.train --lang {lang}")

    prefix = st.text_input("Starts with (optional)", placeholder="Dragon")
    if st.button("Generate names", type="primary"):
        model, vocab = load_rnn(lang)
        try:
            names = [
                generate_name(model, vocab, temperature, prefix=prefix)
                for _ in range(n)
            ]
        except KeyError as e:
            st.error(str(e))
            return
        st.session_state.rnn_names = names

    for name in st.session_state.get("rnn_names", []):
        st.markdown(f"- **{html.escape(name)}**")


def constraints_form(lang: str) -> CardConstraints:
    creature = LANGUAGES[lang].card_type("Creature")
    with st.expander("Constraints (all optional)", expanded=True):
        col1, col2 = st.columns(2)
        with col1:
            name = st.text_input("Name", placeholder="Leave empty to invent one")
            use_rnn = st.checkbox(
                "Invent the name with the RNN",
                disabled=bool(name) or not rnn_path(lang).exists(),
                help="One card per generated name.",
            )
            card_type = st.selectbox(
                "Type", ["", *card_types(lang)], format_func=lambda t: t or "Any"
            )
            subtype = st.text_input(
                "Subtype",
                placeholder="Dragon, Elf, Aura, Equipment..."
                if lang == "en"
                else "Dragón, Elfo, Aura, Equipo...",
                help=f"If no type is chosen, {creature} is assumed.",
            )
        with col2:
            colors = st.multiselect(
                "Colors",
                list(COLORS),
                format_func=lambda c: f"{COLORS[c]} ({c})",
                placeholder="Any",
            )
            colorless = st.checkbox("Colorless", disabled=bool(colors))
            fix_mv = st.checkbox("Fix mana value")
            mv = st.slider("Mana value", 0, 12, 3, disabled=not fix_mv)
            rarity = st.selectbox(
                "Rarity", list(RARITY_LABELS), format_func=RARITY_LABELS.get
            )

    constraints = CardConstraints(
        name=name.strip(),
        colors=set(colors) if colors else (set() if colorless else None),
        mana_value=mv if fix_mv else None,
        card_type=card_type,
        subtype=subtype.strip(),
        rarity=rarity,
        lang=lang,
    )
    st.session_state.use_rnn_names = use_rnn and not name
    return constraints


def invent_name(lang: str, temperature: float, best_of: BestOfGenerator | None) -> str:
    """A name from the RNN. If it already exists, it tries again a few times."""
    model, vocab = load_rnn(lang)
    for _ in range(10):
        name = generate_name(model, vocab, temperature)
        if best_of is None or not best_of.index.name_in_train(Card(name)):
            break
    return name


def generate_cards(
    constraints: CardConstraints,
    n: int,
    temperature: float,
    best_of: BestOfGenerator | None,
) -> list[Selection | GeneratedCard]:
    """With best-of-N (Selection), or straight from the model if `best_of` is None."""
    lang = constraints.lang
    generator = best_of or load_gpt2(lang)
    if not st.session_state.use_rnn_names:
        return generator.generate(constraints, n=n, temperature=temperature)
    cards = []
    for _ in range(n):
        name = invent_name(lang, temperature, best_of)
        named = dataclasses.replace(constraints, name=name)
        cards += generator.generate(named, n=1, temperature=temperature)
    return cards


def record_vote(key: str, gen: GeneratedCard, context: dict):
    """Callback of the two widgets of vote_form: saves what they have now."""
    thumb = st.session_state.get(f"thumb-{key}")
    if thumb is None and f"voted-{key}" not in st.session_state:
        return  # a reason without a vote: it will be saved with the vote
    st.session_state[f"voted-{key}"] = True
    save_vote(
        gen.raw,
        gen.card,
        good=None if thumb is None else bool(thumb),
        reason=st.session_state.get(f"reason-{key}") or "",
        **context,
    )


def vote_form(key: str, gen: GeneratedCard, context: dict):
    args = (key, gen, context)
    st.feedback("thumbs", key=f"thumb-{key}", on_change=record_vote, args=args)
    st.text_input(
        "Why? (optional)",
        key=f"reason-{key}",
        placeholder="Why? (optional, Enter to save)",
        label_visibility="collapsed",
        on_change=record_vote,
        args=args,
    )


def show_card(result: Selection | GeneratedCard, lang: str, key: str, settings: dict):
    selection = result if isinstance(result, Selection) else None
    gen = selection.generated if selection else result
    st.markdown(card_html(gen.card, gen.forced, lang), unsafe_allow_html=True)
    if selection:
        verdict, others = selection.verdict, selection.others
        st.caption(f"Score **{verdict.score:.2f}** · best of {len(others) + 1}")
        if verdict.reasons:
            why = " ".join(v.message for v in verdict.reasons)
            st.warning(f"No candidate passed the filter; this is the least bad. {why}")
        if others:
            with st.expander(f"Not chosen ({len(others)})"):
                st.markdown(candidates_html(selection), unsafe_allow_html=True)
    context = {"lang": lang, "forced": gen.forced, **settings}
    if selection:
        context["score"] = selection.verdict.score
        context["rejected_by"] = [v.rule for v in selection.verdict.reasons]
    vote_form(key, gen, context)
    with st.expander("Generated sequence"):
        st.code(gen.raw, language=None, wrap_lines=True)


def gpt2_page(lang: str, n: int, temperature: float, candidates: int):
    st.subheader("Full cards · fine-tuned GPT-2")
    path = gpt2_path(lang)
    if not path.exists():
        return missing_model(path, f"mtgforge.gpt2.train --lang {lang}")

    constraints = constraints_form(lang)
    if st.button("Generate cards", type="primary"):
        best_of = None
        if lang == "en" and candidates > 1:
            loaded = load_best_of()
            best_of = BestOfGenerator(
                loaded.generator, loaded.index, loaded.pie, candidates
            )
        with st.spinner("Generating..."):
            cards = generate_cards(constraints, n, temperature, best_of)
        settings = {
            "temperature": temperature,
            "candidates": candidates,
        }
        st.session_state.gpt2_cards = (lang, cards, settings)
        # Part of the widget keys, so that the new cards do not inherit the old votes.
        st.session_state.batch = st.session_state.get("batch", 0) + 1

    card_lang, cards, settings = st.session_state.get("gpt2_cards", (lang, [], {}))
    if card_lang != lang:
        return
    generated = [c.generated if isinstance(c, Selection) else c for c in cards]
    if any(g.forced for g in generated):
        st.caption(
            "Cards marked **forced** did not come from filtering freely generated "
            "cards: they were built field by field inserting your constraints, so they "
            "can be less coherent (the name is generated before the type)."
        )
    cols = st.columns(3)
    for i, card in enumerate(cards):
        with cols[i % 3]:
            show_card(card, lang, f"{st.session_state.batch}-{i}", settings)


def main():
    st.set_page_config(page_title="MTG Nameforge", page_icon="🃏", layout="wide")
    st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)
    st.title("🃏 MTG Nameforge")
    st.caption("Magic: The Gathering card generator")

    with st.sidebar:
        lang = st.radio("Card language", list(LANG_LABELS), format_func=LANG_LABELS.get)
        mode = st.radio("Model", ["GPT-2 · full card", "RNN · names only"])
        n = st.slider("How many", 1, 9, 3 if mode.startswith("GPT") else 10)
        best_of_available = mode.startswith("GPT") and lang == "en"
        candidates = 1
        if best_of_available:
            candidates = st.slider(
                "Candidates per card",
                1,
                8,
                4 if DEVICE == "cuda" else 2,
                help="Several cards are generated for each one shown: malformed, "
                "copied and off-color ones are discarded, and the best one is kept. "
                "With 1, whatever the model writes is shown.",
            )
        temperature = st.slider(
            "Temperature",
            0.1,
            1.5,
            # The filter removes the mistakes of a higher temperature.
            1.0 if best_of_available else 0.8,
            0.05,
            help="Lower: more conservative and closer to real cards. "
            "Higher: more creative and more mistakes.",
        )
        st.divider()
        st.caption(f"Device: `{DEVICE}`")
        votes = load_votes()
        good = sum(v["good"] for v in votes)
        st.caption(f"Votes: {len(votes)} (👍 {good} · 👎 {len(votes) - good})")
        st.caption(
            "Fan project, not affiliated with Wizards of the Coast. "
            "Card data and mana symbols: Scryfall."
        )

    if mode.startswith("GPT"):
        gpt2_page(lang, n, temperature, candidates)
    else:
        rnn_page(lang, n, temperature)


main()
