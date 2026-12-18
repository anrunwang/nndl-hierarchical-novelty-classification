"""Project paths. Override the data location with the NNDL_DATA environment variable."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("NNDL_DATA", ROOT / "data"))
TRAIN_DIR = DATA / "train_images"
TEST_DIR = DATA / "test_images"
TRAIN_CSV = DATA / "train_data.csv"
SUPER_MAP_CSV = DATA / "superclass_mapping.csv"
SUB_MAP_CSV = DATA / "subclass_mapping.csv"
EXAMPLE_PRED_CSV = DATA / "example_test_predictions.csv"
