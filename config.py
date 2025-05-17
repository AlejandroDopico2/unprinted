# === Configuration ===
VOCAB_PATH = "full_data/vocab.json"
ENCODED_PATH = "full_data/names_encoded.json"
DEVICE = "cuda"
EMBED_DIM = 512
HIDDEN_DIM = 512
NUM_LAYERS = 3
RNN_TYPE = "gru"
BATCH_SIZE = 64
EPOCHS = 100
LR = 0.001
VALID_SPLIT = 0.3
MAX_LEN = 128
MODEL_PATH = "card_generator.pt"
DROPOUT = 0.3
PATIENCE = 10
MIN_LR = 15e-4

# === GPT2 Configuration ===
MODEL_NAME = "datificate/gpt2-small-spanish"
TEMPERATURE = 0.5
GPT2_PATH = "magic_generator"
