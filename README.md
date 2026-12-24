# Unprinted

**Magic cards that were never printed.** A small GPT-2, fine-tuned on 28,000 real cards,
that invents new ones: name, cost, type, rules text and power/toughness.

![Three generated cards: Spire Cavalry; Arachnus, the Living Cure; and Daring Operative](docs/assets/cards.png)

*Three cards written by the model, picked by hand from a sample of 40.*

[Demo](https://huggingface.co/spaces/AlexDopico/unprinted) ·
[Documentation](https://unprinted.dopico.dev) ·
[Model](https://huggingface.co/AlexDopico/mtgforge-gpt2-cards-en)

## How it works

A language model writes cards that look right, but some are copies and others break the
rules of the game. So it writes several, and the code chooses:

```mermaid
flowchart LR
    A[Your options] --> B[Fine-tuned GPT-2]
    B --> C[4 candidates]
    C --> D{Filter}
    D -- malformed, copied,<br>off-color --> X[Discarded,<br>with the reason]
    D -- valid --> E[Score]
    E --> F[Best card]
```

- **Filter**: a creature needs power and toughness, a name cannot already exist, and an
  effect has to belong to the card's colors, according to a table learned from the real
  cards.
- **Score**: coherence (does it sound like Magic?) x novelty (how far is it from the most
  similar real card?).
- **Options**: you can fix the name, colors, type, mana value or rarity. More in
  [How it works](docs/how-it-works.md).

## Results

| 200 cards per column | 1 candidate | 4 candidates | 8 candidates |
|---|---|---|---|
| Without a valid candidate | 27.5 % | **0 %** | 0 % |
| Names copied from a real card | 14 % | **0 %** | 0 % |
| Mean score (0 to 1) | 0.76 | **0.97** | 1.00 |
| Diversity (distinct 3-word sequences) | 0.63 | **0.62** | 0.63 |

Copies disappear by construction, since the filter removes them. What had to be checked is
that always choosing "the best" does not make the cards more alike, and it does not.

**What it does not do yet:** the score does not understand the text. In a first review by
hand, five cards scored 1.00 and two of them made no sense. The next step is a
discriminator trained to tell real cards from generated ones.

## Run it

With [uv](https://docs.astral.sh/uv/). It needs the data and the models first: see
[Training](docs/training.md).

```bash
uv sync --all-groups
uv run streamlit run app/streamlit_app.py                      # local demo
uv run python -m unprinted.gpt2.selection -n 3 --type Creature # command line
uv run pytest
```

There is also a character-level RNN that only invents names (*Invent the name with the RNN*).

## Roadmap

- [x] Data pipeline from Scryfall's bulk data
- [x] Evaluation: structural validator, novelty, diversity and color pie
- [x] Best-of-N generation: filter, score and choose
- [ ] Real/generated discriminator as a better score
- [ ] Color conditioning, so that rare combinations do not have to be forced
- [ ] Preference training (RFT, DPO, GRPO)
- [ ] A small modern LLM with LoRA, and illustrations

## License

The code is under the [MIT license](LICENSE), which does not cover the content of Wizards
of the Coast.

## Disclaimer

Non-profit fan project, not affiliated with Wizards of the Coast. Magic's texts and
illustrations belong to Wizards of the Coast and its artists. The data is obtained from
Scryfall in accordance with its [API usage policy](https://scryfall.com/docs/api).
