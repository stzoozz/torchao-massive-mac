"""Default data and output locations for an editable checkout."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets"
RESULTS = ROOT / "results"
CHECKPOINT = ASSETS / "Qwen3-1.7B"
DATA = ASSETS / "massive" / "work"
