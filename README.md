# MTG Nameforge

Generador de cartas de Magic: The Gathering en español: desde nombres (RNN por
caracteres) hasta cartas completas con coste, tipo, texto de reglas y fuerza/resistencia
(transformer afinado).

```
Glissa, artesana de la naturaleza  {1}{G}{W}
Criatura legendaria — Artífice humano  [rare]
Cuando Glissa, artesana de la naturaleza entre, pon un contador +1/+1 sobre cada criatura que controlas.
{T}: Agrega {G}{W}. Usa este maná solo para lanzar hechizos de artefacto o activar habilidades de artefactos.
1/1
```

## Instalación

```bash
pip install -e ".[gpt2,tune,dev]"
pre-commit install --hook-type pre-commit --hook-type commit-msg
```

## Datos

Los datos salen de los [bulk data de Scryfall](https://scryfall.com/docs/api/bulk-data)
(no se hace scraping carta a carta) y no se guardan en git.

```bash
python -m mtgforge.data.scryfall            # descarga oracle_cards + all_cards (~425 MB)
python -m mtgforge.data.build --lang es     # -> data/processed/cards_es.jsonl
```

`build` se queda con una fila por carta única (`oracle_id`): la impresión en español
más reciente que tenga nombre, tipo y texto traducidos. De momento solo incluye cartas
de una cara. Cada fila guarda también la versión en inglés (Oracle) y los datos de la
ilustración (`illustration_id`, `art_crop`, `artist`) para el futuro modelo de imagen.
El split train/val/test (90/5/5) es determinista por `oracle_id`.

Cada carta se serializa para los modelos así (ver `mtgforge/data/format.py`). Las
autorreferencias al nombre de la carta se sustituyen por `~`:

```
<START> <NAME> Relámpago <COST> {R} <TYPE> Instantáneo <TEXT> El ~ hace 3 puntos de daño a cualquier objetivo. <RARITY> uncommon <END>
```

## Modelos

### Nombres: RNN por caracteres

```bash
python -m mtgforge.rnn.train                      # -> models/rnn_names.pt
python -m mtgforge.rnn.generate -n 10 --prefix "Dragón"
python -m mtgforge.rnn.tune --trials 30           # búsqueda de hiperparámetros con Optuna
```

El checkpoint guarda pesos, vocabulario e hiperparámetros juntos.

### Cartas completas: GPT-2 en español

```bash
python -m mtgforge.gpt2.train                     # -> models/gpt2_cards (~15 min en una RTX 3080 Ti)
python -m mtgforge.gpt2.generate -n 5
python -m mtgforge.gpt2.generate --prompt "<START> <NAME> Dragón del abismo <COST> {4}{B}{R}"
```

## Hoja de ruta

- [x] Pipeline de datos desde los bulk data de Scryfall
- [ ] Fine-tuning con LoRA de un LLM pequeño moderno y generación condicionada por campos
- [ ] Evaluación: novedad frente al train, validadores de reglas, rejection sampling
- [ ] Dataset de ilustraciones (art crops + captions de un VLM) y LoRA de difusión
- [ ] Render de la carta y demo en Hugging Face Spaces

## Aviso

Proyecto de fans sin ánimo de lucro, no afiliado a Wizards of the Coast. Los textos y las
ilustraciones de Magic son propiedad de Wizards of the Coast y de sus artistas. Los datos
se obtienen de Scryfall respetando su
[política de uso de la API](https://scryfall.com/docs/api).
