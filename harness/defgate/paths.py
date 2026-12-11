"""Default locations of the released files and of the public benchmark data the harness reads.

The benchmark data is not part of this repository. Download it (see README.md) into `data/` at the repository root,
or point DEFGATE_DATA_DIR at the directory that holds `livesqlbench-base-lite-sqlite/` and `bird-interact-lite/`.
"""
import os
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA_DIR = pathlib.Path(os.environ.get("DEFGATE_DATA_DIR") or ROOT / "data")
LIVESQLBENCH_DIR = DATA_DIR / "livesqlbench-base-lite-sqlite"
BIRD_INTERACT_FILE = DATA_DIR / "bird-interact-lite" / "bird_interact_data.jsonl"
LAYER_DIR = ROOT / "layer"
ITEMS_FILE = ROOT / "items" / "public-items.jsonl"
DELETION_DIR = ROOT / "deletion"
OUTCOMES_DIR = ROOT / "outcomes"
