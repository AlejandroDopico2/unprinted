# MTG Nameforge

Generador de cartas de Magic: The Gathering: desde nombres (RNN por caracteres) hasta
cartas completas con coste, tipo, texto de reglas y fuerza/resistencia (transformer
afinado).

Las cartas se generan **en inglés**, a partir del texto Oracle: es la redacción canónica
y actualizada, hay un 35 % más de cartas que en español y los modelos base son mejores.
El modelo en español se mantiene como *legacy* (ver [Idiomas](#idiomas)).

## Instalación

Con [uv](https://docs.astral.sh/uv/) (instala Python 3.12 y torch con CUDA 12.8 si hace falta):

```bash
uv sync --all-groups          # dependencias + grupos dev y tune
uv run pre-commit install --hook-type pre-commit --hook-type commit-msg
uv run pytest
```

Todos los comandos de abajo se lanzan con `uv run`.

## Datos

Los datos salen de los [bulk data de Scryfall](https://scryfall.com/docs/api/bulk-data)
(no se hace scraping carta a carta) y no se guardan en git.

```bash
uv run python -m mtgforge.data.scryfall            # descarga oracle_cards + all_cards (~425 MB)
uv run python -m mtgforge.data.build               # -> data/processed/cards_en.jsonl (31.5k cartas)
uv run python -m mtgforge.data.build --lang es     # -> data/processed/cards_es.jsonl (23.4k cartas)
```

`build` se queda con una fila por carta única (`oracle_id`): la impresión más reciente
en ese idioma (en español, que tenga nombre, tipo y texto traducidos). De momento solo
incluye cartas de una cara. Cada fila guarda también la versión en inglés (Oracle) y los
datos de la ilustración (`illustration_id`, `art_crop`, `artist`) para el futuro modelo
de imagen. La rareza es la de la primera impresión (las reimpresiones de The List o
Secret Lair la cambian). El split train/val/test (90/5/5) es determinista por `oracle_id`.

Cada carta se serializa para los modelos así (ver `mtgforge/data/format.py`). Las
autorreferencias al nombre de la carta (o al nombre corto de las legendarias) se
sustituyen por `~`:

```
<START> <NAME> Lightning Bolt <COST> {R} <TYPE> Instant <TEXT> ~ deals 3 damage to any target. <RARITY> common <END>
```

## Modelos

### Nombres: RNN por caracteres

```bash
uv run python -m mtgforge.rnn.train                      # -> models/rnn_names_en.pt
uv run python -m mtgforge.rnn.generate -n 10 --prefix "Dragon"
uv run python -m mtgforge.rnn.tune --trials 30           # búsqueda de hiperparámetros con Optuna
```

El checkpoint guarda pesos, vocabulario e hiperparámetros juntos.

### Cartas completas: GPT-2 afinado

```bash
uv run python -m mtgforge.gpt2.train                     # -> models/gpt2_cards_en (~10 min en una RTX 3080 Ti)
uv run python -m mtgforge.gpt2.generate -n 5
uv run python -m mtgforge.gpt2.generate --prompt "<START> <NAME> Abyssal Dragon <COST> {4}{B}{R}"
```

Modelo base: GPT-2 small (124M) de OpenAI. Junto a los pesos se guarda `mtgforge.json`
con el idioma y el modelo base.

### Publicación en Hugging Face Hub

El modelo en inglés está publicado en
[AlexDopico/mtgforge-gpt2-cards-en](https://huggingface.co/AlexDopico/mtgforge-gpt2-cards-en)
(pesos en fp16, una versión por tag: `v1`, `v2`...).

```bash
uv run python -m mtgforge.hub --dry-run                  # evalúa y compara, sin subir
uv run python -m mtgforge.hub                            # sube si mejora al publicado
uv run python -m mtgforge.gpt2.train --publish-if-better # lo mismo, al terminar de entrenar
```

`mtgforge.hub` evalúa el modelo local en el split val y lo compara con el `mtgforge.json`
del Hub. Solo publica si la val loss mejora al menos 0.002 y los dos modelos son
comparables: mismo modelo base (tokenizador) y mismo split val, que se identifica con
una huella del dataset (si se reconstruyen los datos cambia, y hace falta `--force`).
Necesita un token de Hugging Face en `MTGFORGE_HF_TOKEN`, con permiso para crear repos y
escribir en los creados por él.

## Demo

```bash
uv run streamlit run app/streamlit_app.py
```

La interfaz está en inglés. Permite elegir el idioma de las cartas y el modelo: la RNN
(solo nombres) o GPT-2 (cartas completas). Con GPT-2 se pueden fijar, todas opcionales:
nombre (o inventarlo con la RNN), colores, valor de maná, tipo, subtipo y rareza. Primero
se generan cartas libremente y se quedan las que cumplen las restricciones; si no salen
suficientes, se construyen campo a campo insertando las restricciones (marcadas como
*forced*). Ver `mtgforge/gpt2/constrained.py`.

Busca los modelos en `models/` (`rnn_names_<lang>.pt` y `gpt2_cards_<lang>`); la carpeta
se puede cambiar con `MTGFORGE_MODELS_DIR`.

## Idiomas

El inglés es el idioma principal: todo lo nuevo (validador, métricas, mejoras de los
modelos) se hace solo en inglés. El español queda como *legacy*: los modelos se entrenan
con `--lang es` y se pueden usar en la demo, pero no reciben mejoras. Lo que depende del
idioma (tipos de carta, verbo de las habilidades de maná) está en `mtgforge/lang.py`.

La idea para recuperar el español es aprovechar que el dataset en español es también un
corpus paralelo: ~23k cartas con su texto Oracle en inglés al lado, con la terminología
oficial, para traducir las cartas generadas o entrenar un modelo bilingüe.

## Hoja de ruta

- [x] Pipeline de datos desde los bulk data de Scryfall
- [x] Inglés como idioma principal (español como *legacy*)
- [ ] Fine-tuning con LoRA de un LLM pequeño moderno y generación condicionada por campos
- [ ] Evaluación: novedad frente al train, validadores de reglas, rejection sampling
- [ ] Dataset de ilustraciones (art crops + captions de un VLM) y LoRA de difusión
- [ ] Render de la carta y demo en Hugging Face Spaces

## Aviso

Proyecto de fans sin ánimo de lucro, no afiliado a Wizards of the Coast. Los textos y las
ilustraciones de Magic son propiedad de Wizards of the Coast y de sus artistas. Los datos
se obtienen de Scryfall respetando su
[política de uso de la API](https://scryfall.com/docs/api).
