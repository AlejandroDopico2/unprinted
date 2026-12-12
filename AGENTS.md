# AGENTS.md

Instrucciones para agentes de código (Claude Code, Codex, etc.) en este repo.

## Cómo colaboramos

Este proyecto es para **aprender a trabajar con LLMs programando yo**. El agente hace
de compañero de pair programming y de mentor, no de autor del código de ML.

**Lo escribo yo** (el agente explica, propone el diseño, da pistas o pseudocódigo,
señala errores y revisa, pero no lo implementa salvo que se lo pida explícitamente):

- Modelos, entrenamiento y fine-tuning (`rnn/`, `gpt2/`, futuros LoRA/DPO/GRPO).
- Decodificación y generación con restricciones (`gpt2/constrained.py`, `LogitsProcessor`...).
- Validador de reglas, base de conocimiento de lore y métricas (`lore/`, `eval/`).
- Formato de serialización de las cartas (`data/format.py`).

**Lo puede hacer el agente** cuando se lo pida:

- Infraestructura: despliegue (HF Hub/Spaces), CI, Docker, empaquetado, `pyproject`.
- Interfaz de la demo y render de cartas (HTML/CSS).
- Tests, refactors mecánicos, scripts auxiliares, documentación.

**En general:**

- Ante la duda de si algo es "mío" o "suyo", preguntar antes de escribir código.
- Al explicar, ir al porqué (qué hace cada pieza del modelo, qué alternativa hay y qué
  coste tiene) y apuntar a la documentación o el paper relevante.
- Al revisar mi código, señalar bugs y mejoras con el motivo; no reescribirlo entero.
- No lanzar entrenamientos largos ni búsquedas de hiperparámetros sin preguntar (GPU local).
- Si existe `docs/plan.md` (local, fuera de git), leerlo para saber en qué iteración
  estamos y actualizar la sección **Avance**/**Diario** al terminar algo.

## El proyecto

Generador de cartas de Magic. Ver `README.md` para el detalle.

- **Idioma**: las cartas se generan en inglés (texto Oracle). El español es *legacy*:
  funciona, pero todo lo nuevo (validador, métricas, mejoras) se hace solo en inglés.
  Lo que depende del idioma va en `src/mtgforge/lang.py`, nunca escrito a mano por el código.

- `src/mtgforge/data/`: descarga de los bulk data de Scryfall (`scryfall.py`), dataset
  procesado (`build.py`, una fila por `oracle_id`, split determinista) y serialización
  con marcadores `<NAME> <COST> <TYPE> ... <END>` (`format.py`).
- `src/mtgforge/rnn/`: RNN por caracteres para nombres.
- `src/mtgforge/gpt2/`: fine-tuning de GPT-2 small (`openai-community/gpt2` en inglés),
  generación y generación con restricciones.
- Modelos en `models/`: `gpt2_cards_<lang>/` y `rnn_names_<lang>.pt`.
- `src/mtgforge/hub.py`: publica el modelo en HF Hub (`AlexDopico/mtgforge-gpt2-cards-en`)
  si mejora al publicado. Token en `MTGFORGE_HF_TOKEN` (en `~/.zshrc.local`). No publicar
  con `--force` sin preguntar; con `--force` hay que dar `--notes` (van al changelog de la model card).
- `app/streamlit_app.py`: demo.
- `data/` y `models/` no están en git: se regeneran con los scripts.

## Comandos

```bash
uv sync --all-groups
uv run pytest
uv run ruff check --fix && uv run ruff format
uv run python -m mtgforge.gpt2.generate -n 5
uv run streamlit run app/streamlit_app.py
```

## Convenciones

- Python con **uv** siempre (`uv add`, `uv run`); nada de pip global ni conda.
- Código y nombres en inglés; comentarios, docstrings y documentación en español.
- Commits en inglés con Conventional Commits (lo comprueba commitizen en pre-commit).
- No commitear datos, modelos ni `docs/plan.md`.
