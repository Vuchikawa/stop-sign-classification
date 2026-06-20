import os
from pathlib import Path

DATA_URL = os.environ.get("DATA_URL")

RAW_DIR = Path("data") / "raw"
ANNOTATIONS_FILE = "_annotations.json"
FOLD_MANIFEST_FILE = "_fold_manifest.csv"
MODEL_PATH = Path("models") / "model.pt"

N_SPLITS = 2
RANDOM_STATE = 0
IMAGE_SIZE = 224
N_EPOCHS = 100
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
EARLY_STOPPING_PATIENCE = 5
EARLY_STOPPING_MIN_DELTA = 1e-3
