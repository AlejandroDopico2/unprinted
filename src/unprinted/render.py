"""Cards as HTML, for the demos (Streamlit and the Hugging Face Space).

Everything that comes from the model or from the user is escaped here.
"""

import html
import re

from unprinted.gpt2.constrained import cost_colors, is_land, land_colors
from unprinted.gpt2.selection import Selection

COLORS = {"W": "White", "U": "Blue", "B": "Black", "R": "Red", "G": "Green"}
RARITY_LABELS = {
    "": "Any",
    "common": "Common",
    "uncommon": "Uncommon",
    "rare": "Rare",
    "mythic": "Mythic",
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

_SYMBOL = re.compile(r"\{([^}]+)\}")


def mana_html(text: str) -> str:
    """Escapes the text and replaces symbols {R}, {T}, {2/W}... with Scryfall's SVGs."""

    def symbol(m):
        sym = m.group(1).replace("/", "")
        return (
            f'<img class="pip" alt="{{{m.group(1)}}}" '
            f'src="https://svgs.scryfall.io/card-symbols/{sym}.svg">'
        )

    return _SYMBOL.sub(symbol, html.escape(text))


def frame_colors(card: dict, lang: str) -> tuple[str, str]:
    if is_land(card.get("type_line", ""), lang):
        colors = land_colors(card.get("text", ""), lang)
    else:
        colors = cost_colors(card.get("mana_cost", ""))
    if len(colors) > 1:
        return FRAMES["multi"]
    if len(colors) == 1:
        return FRAMES[next(iter(colors))]
    return FRAMES["colorless"]


def card_html(card: dict, forced: bool, lang: str) -> str:
    light, dark = frame_colors(card, lang)
    text = "".join(
        f"<p>{mana_html(line)}</p>" for line in card.get("text", "").split("\n") if line
    )
    stats = card.get("pt") or card.get("loyalty") or card.get("defense")
    rarity = card.get("rarity", "")
    badge = "forced" if forced else "free"
    return f"""
<div class="mtg-card" style="--light:{light};--dark:{dark}">
  <div class="bar title">
    <span class="name">{html.escape(card.get("name", "?"))}</span>
    <span class="cost">{mana_html(card.get("mana_cost", ""))}</span>
  </div>
  <div class="art"><span>Art<br>coming soon</span></div>
  <div class="bar type">
    <span>{html.escape(card.get("type_line", ""))}</span>
    <span class="rarity" title="{html.escape(RARITY_LABELS.get(rarity, rarity))}"
          style="background:{RARITY_COLORS.get(rarity, "#1a1a1a")}"></span>
  </div>
  <div class="textbox">{text or "<p></p>"}</div>
  <div class="footer">
    <span class="badge" title="How it was generated">{badge}</span>
    {f'<span class="pt">{html.escape(stats)}</span>' if stats else ""}
  </div>
</div>"""


def candidates_html(selection: Selection) -> str:
    """The cards that were not chosen, each one with the reason."""
    rows = []
    for other in selection.others:
        if other.reasons:
            why = " ".join(v.message for v in other.reasons)
        elif other.score < selection.verdict.score:
            why = "Valid, but with a lower score."
        else:
            why = "Valid, with the same score: the first one was kept."
        mark = "✓" if other.accepted else "✗"
        rows.append(
            f'<li><span class="mark">{mark}</span><div><b>{html.escape(other.card.name)}'
            f"</b> {mana_html(other.card.mana_cost)} · {other.score:.2f}"
            f"<br><small>{html.escape(why)}</small></div></li>"
        )
    return f'<ul class="candidates">{"".join(rows)}</ul>'


CSS = """
.candidates { list-style: none; padding: 0; margin: 0; }
.candidates li { display: flex; gap: 8px; margin: 0 0 .6em; padding: 0; }
.candidates .mark { flex: none; width: 1em; }
.candidates small { opacity: .75; overflow-wrap: anywhere; }
.candidates .pip { width: 14px; height: 14px; vertical-align: -2px; }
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
"""
