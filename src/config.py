from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
INCOMING_DIR = BASE_DIR / "data" / "incoming"
RAW_DATA_PATH = BASE_DIR / "data" / "raw"
EVENTS_PATH = RAW_DATA_PATH / "events.csv"
TEST_PATH = RAW_DATA_PATH / "test.csv"
TRAIN_PATH = RAW_DATA_PATH / "train.csv"

NUM_BATCHES = 4

