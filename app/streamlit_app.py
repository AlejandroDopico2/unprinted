"""Demo de MTG Nameforge.

uv run streamlit run app/streamlit_app.py
"""

import html
import os
import re
from pathlib import Path

import streamlit as st
import torch

from mtgforge.gpt2.constrained import (
    CARD_TYPES,
    CardConstraints,
    ConstrainedGenerator,
    cost_colors,
    is_land,
    land_colors,
)
from mtgforge.paths import MODELS_DIR
from mtgforge.rnn.generate import generate_name
from mtgforge.rnn.model import load_checkpoint

RNN_PATH = Path(os.environ.get("MTGFORGE_RNN", MODELS_DIR / "rnn_names.pt"))
GPT2_PATH = Path(os.environ.get("MTGFORGE_GPT2", MODELS_DIR / "gpt2_cards"))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

COLORS = {"W": "Blanco", "U": "Azul", "B": "Negro", "R": "Rojo", "G": "Verde"}
RARITY_LABELS = {
    "": "Cualquiera",
    "common": "Común",
    "uncommon": "Infrecuente",
    "rare": "Rara",
    "mythic": "Mítica",
}
FRAMES = {
    "W": ("#f8f3e3", "#e9dfc0"),
    "U": ("#cfe3f3", "#8fb8dc"),
    "B": ("#cfc8c6", "#8d8380"),
    "R": ("#f5cdb8", "#e08a68"),
    "G": ("#cfe3cf", "#86b38a"),
    "multi": ("#f3e2a6", "#d8b45a"),
    "colorless": ("#e3e5e8", "#a9adb3"),
}
RARITY_COLORS = {
    "common": "#1a1a1a",
    "uncommon": "#8aa3b5",
    "rare": "#c9a54a",
    "mythic": "#e0602a",
    "special": "#8b5cc4",
}


# --- Modelos -------------------------------------------------------------------


@st.cache_resource(show_spinner="Cargando la RNN...")
def load_rnn():
    return load_checkpoint(RNN_PATH, DEVICE)


@st.cache_resource(show_spinner="Cargando GPT-2...")
def load_gpt2():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(GPT2_PATH)
    model = AutoModelForCausalLM.from_pretrained(GPT2_PATH).to(DEVICE).eval()
    # En CPU se generan menos cartas libres antes de pasar al modo forzado.
    if DEVICE == "cuda":
        return ConstrainedGenerator(model, tokenizer, batch_size=64, max_rounds=8)
    return ConstrainedGenerator(model, tokenizer, batch_size=16, max_rounds=3)


# --- Render de cartas ----------------------------------------------------------

_SYMBOL = re.compile(r"\{([^}]+)\}")


def mana_html(text: str) -> str:
    """Escapa el texto y cambia los símbolos {R}, {T}, {2/W}... por los SVG de Scryfall."""

    def symbol(m):
        sym = m.group(1).replace("/", "")
        return (
            f'<img class="pip" alt="{{{m.group(1)}}}" '
            f'src="https://svgs.scryfall.io/card-symbols/{sym}.svg">'
        )

    return _SYMBOL.sub(symbol, html.escape(text))


def frame_colors(card: dict) -> tuple[str, str]:
    if is_land(card.get("type_line", "")):
        colors = land_colors(card.get("text", ""))
    else:
        colors = cost_colors(card.get("mana_cost", ""))
    if len(colors) > 1:
        return FRAMES["multi"]
    if len(colors) == 1:
        return FRAMES[next(iter(colors))]
    return FRAMES["colorless"]


def card_html(card: dict, forced: bool) -> str:
    light, dark = frame_colors(card)
    text = "".join(
        f"<p>{mana_html(line)}</p>" for line in card.get("text", "").split("\n") if line
    )
    stats = card.get("pt") or card.get("loyalty") or card.get("defense")
    rarity = card.get("rarity", "")
    badge = "forzada" if forced else "libre"
    return f"""
<div class="mtg-card" style="--light:{light};--dark:{dark}">
  <div class="bar title">
    <span class="name">{html.escape(card.get("name", "?"))}</span>
    <span class="cost">{mana_html(card.get("mana_cost", ""))}</span>
  </div>
  <div class="art"><span>Ilustración<br>próximamente</span></div>
  <div class="bar type">
    <span>{html.escape(card.get("type_line", ""))}</span>
    <span class="rarity" title="{RARITY_LABELS.get(rarity, rarity)}"
          style="background:{RARITY_COLORS.get(rarity, "#1a1a1a")}"></span>
  </div>
  <div class="textbox">{text or "<p></p>"}</div>
  <div class="footer">
    <span class="badge" title="Cómo se ha generado">{badge}</span>
    {f'<span class="pt">{html.escape(stats)}</span>' if stats else ""}
  </div>
</div>"""


CSS = """
<style>
.mtg-card {
  background: #171717; border-radius: 14px; padding: 12px; margin-bottom: 1rem;
  font-family: Georgia, "Times New Roman", serif; color: #111;
  box-shadow: 0 4px 14px rgba(0,0,0,.25); max-width: 360px;
}
.mtg-card .bar {
  display: flex; justify-content: space-between; align-items: center; gap: 8px;
  background: linear-gradient(var(--light), var(--dark));
  border-radius: 8px; padding: 6px 10px; border: 2px solid rgba(0,0,0,.35);
}
.mtg-card .name { font-weight: bold; font-size: 1rem; }
.mtg-card .cost { white-space: nowrap; }
.mtg-card .pip { width: 17px; height: 17px; vertical-align: -3px; margin: 0 1px; }
.mtg-card .art {
  height: 170px; margin: 8px 4px; border-radius: 4px;
  background: linear-gradient(135deg, var(--dark), #2b2b2b);
  display: flex; align-items: center; justify-content: center;
  color: rgba(255,255,255,.55); text-align: center; font-style: italic; font-size: .85rem;
}
.mtg-card .type { font-size: .9rem; font-weight: bold; }
.mtg-card .rarity {
  width: 14px; height: 14px; border-radius: 50%; flex: none;
  border: 1px solid rgba(255,255,255,.6);
}
.mtg-card .textbox {
  background: var(--light); margin: 8px 4px 0; padding: 10px 12px; border-radius: 4px;
  min-height: 120px; font-size: .88rem; line-height: 1.35;
}
.mtg-card .textbox p { margin: 0 0 .45em; }
.mtg-card .footer {
  display: flex; justify-content: space-between; align-items: center; margin-top: 8px;
}
.mtg-card .badge {
  font-family: system-ui, sans-serif; font-size: .7rem; color: #bbb;
  border: 1px solid #555; border-radius: 10px; padding: 1px 8px;
}
.mtg-card .pt {
  background: linear-gradient(var(--light), var(--dark)); border: 2px solid rgba(0,0,0,.35);
  border-radius: 8px; padding: 2px 12px; font-weight: bold;
}
</style>
"""


# --- Interfaz ------------------------------------------------------------------


def missing_model(path: Path, command: str):
    st.error(
        f"No encuentro el modelo en `{path}`. Entrénalo con:\n\n"
        f"```bash\nuv run python -m {command}\n```"
    )


def rnn_page(n: int, temperature: float):
    st.subheader("Nombres de cartas · RNN por caracteres")
    if not RNN_PATH.exists():
        return missing_model(RNN_PATH, "mtgforge.rnn.train")

    prefix = st.text_input("Empieza por (opcional)", placeholder="Dragón")
    if st.button("Generar nombres", type="primary"):
        model, vocab = load_rnn()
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


def constraints_form() -> CardConstraints:
    with st.expander("Restricciones (todas opcionales)", expanded=True):
        col1, col2 = st.columns(2)
        with col1:
            name = st.text_input("Nombre", placeholder="Dejar vacío para inventarlo")
            use_rnn = st.checkbox(
                "Inventar el nombre con la RNN",
                disabled=bool(name) or not RNN_PATH.exists(),
                help="Una carta distinta por nombre generado.",
            )
            card_type = st.selectbox(
                "Tipo", ["", *CARD_TYPES], format_func=lambda t: t or "Cualquiera"
            )
            subtype = st.text_input(
                "Subtipo",
                placeholder="Dragón, Elfo, Aura, Equipo...",
                help="Si no eliges tipo, se asume Criatura.",
            )
        with col2:
            colors = st.multiselect(
                "Colores",
                list(COLORS),
                format_func=lambda c: f"{COLORS[c]} ({c})",
                placeholder="Cualquiera",
            )
            colorless = st.checkbox("Incolora", disabled=bool(colors))
            fix_mv = st.checkbox("Fijar valor de maná")
            mv = st.slider("Valor de maná", 0, 12, 3, disabled=not fix_mv)
            rarity = st.selectbox(
                "Rareza", list(RARITY_LABELS), format_func=RARITY_LABELS.get
            )

    constraints = CardConstraints(
        name=name.strip(),
        colors=set(colors) if colors else (set() if colorless else None),
        mana_value=mv if fix_mv else None,
        card_type=card_type,
        subtype=subtype.strip(),
        rarity=rarity,
    )
    st.session_state.use_rnn_names = use_rnn and not name
    return constraints


def gpt2_page(n: int, temperature: float):
    st.subheader("Cartas completas · GPT-2 en español")
    if not GPT2_PATH.exists():
        return missing_model(GPT2_PATH, "mtgforge.gpt2.train")

    constraints = constraints_form()
    if st.button("Generar cartas", type="primary"):
        generator = load_gpt2()
        with st.spinner("Generando..."):
            if st.session_state.use_rnn_names:
                model, vocab = load_rnn()
                cards = []
                for _ in range(n):
                    constraints.name = generate_name(model, vocab, temperature)
                    cards += generator.generate(
                        constraints, n=1, temperature=temperature
                    )
            else:
                cards = generator.generate(constraints, n=n, temperature=temperature)
        st.session_state.gpt2_cards = cards

    cards = st.session_state.get("gpt2_cards", [])
    if any(c.forced for c in cards):
        st.caption(
            "Las cartas marcadas como **forzada** no salieron filtrando cartas generadas "
            "libremente: se han construido campo a campo insertando tus restricciones, "
            "así que pueden ser menos coherentes (el nombre se genera antes que el tipo)."
        )
    cols = st.columns(3)
    for i, gen in enumerate(cards):
        with cols[i % 3]:
            st.markdown(card_html(gen.card, gen.forced), unsafe_allow_html=True)
            with st.expander("Secuencia generada"):
                st.code(gen.raw, language=None, wrap_lines=True)


def main():
    st.set_page_config(page_title="MTG Nameforge", page_icon="🃏", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    st.title("🃏 MTG Nameforge")
    st.caption("Generador de cartas de Magic: The Gathering en español")

    with st.sidebar:
        mode = st.radio("Modelo", ["GPT-2 · carta completa", "RNN · solo nombres"])
        n = st.slider("Cuántas", 1, 9, 3 if mode.startswith("GPT") else 10)
        temperature = st.slider(
            "Temperatura",
            0.1,
            1.5,
            0.8,
            0.05,
            help="Más baja: más conservador y parecido a cartas reales. Más alta: más creativo y más errores.",
        )
        st.divider()
        st.caption(f"Dispositivo: `{DEVICE}`")
        st.caption(
            "Proyecto de fans, no afiliado a Wizards of the Coast. "
            "Datos y símbolos de maná: Scryfall."
        )

    if mode.startswith("GPT"):
        gpt2_page(n, temperature)
    else:
        rnn_page(n, temperature)


main()
