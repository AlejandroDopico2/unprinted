# MTG Nameforge (RNN-based Magic card name generator)

This project is an experimental RNN-based name generator for Magic: The Gathering cards, currently trained on Spanish card names.

## 🚧 Status
- Currently generates only **card names** in **Spanish**.
- Work in progress — the code and model will be extended in the future to:
  - Support multiple languages.
  - Generate additional card components (e.g., mana cost, type, text).
  - Potentially improve the model by using **Transformers** if the RNN proves insufficient for future needs.


## 🤖 Model
The model is a character-level Recurrent Neural Network (RNN) that learns to predict the next character in a name, trained on a custom dataset of over 20,000 Magic: The Gathering cards, collected using the Scryfall API.

## 📌 Goals
- Explore creative name generation for MTG cards.
- Build toward a multilingual, multi-attribute Magic card generator.
- Improve model performance and versatility by experimenting with **Transformers**.

Stay tuned for updates!
