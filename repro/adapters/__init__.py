"""Adapter between our LCB replication (repro/) and Tara's recovery pipeline (src/).

src/ uses flat imports (`from benchmark import ...`), so it is put on sys.path here.
Nothing in src/ is modified.
"""
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
