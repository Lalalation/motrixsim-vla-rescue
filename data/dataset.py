"""Dataset helpers (reconstructed - see data/__init__.py for provenance)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

# The original file exposed VOCAB as a *character table* (models/minivla.py does
# ``nn.Embedding(len(VOCAB), ...)``) plus MAX_TOKENS as the sequence length.
# The exact table string was not recovered, so this is a superset of the
# characters used by the four task instructions; the SmolVLA path never touches
# it, and MiniVLA checkpoints would need the original table to load.
VOCAB = " abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,_'-"
MAX_TOKENS = 48


def load_norm(path: str | Path) -> dict:
    """Load the per-dimension normalisation statistics."""
    return json.loads(Path(path).read_text())


def tokenize(text: str, max_len: int = MAX_TOKENS) -> np.ndarray:
    """Char -> index in VOCAB, 0 padding. Only the MiniVLA path consumes this."""
    ids = [VOCAB.index(c) if c in VOCAB else 1 for c in text[:max_len]]
    ids += [0] * (max_len - len(ids))
    return np.asarray(ids, dtype=np.int64)
