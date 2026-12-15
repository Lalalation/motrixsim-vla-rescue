"""Reconstructed data package.

`data/*.py` was missing from both 01_code_env.tgz and 11_code_docs_assets.tgz
(the backup captured analysis/, eval/, sim/, models/, scripts/ but not data/), so
this package was rebuilt from the artefacts that survived:

  * INSTRUCTIONS - the four task strings, recovered verbatim from
    outputs/eval/smolvla/episodes.json (seed % 4 order).
  * load_norm     - plain JSON loader, same contract as the original.
  * tokenize      - char-level fallback. The SmolVLA path never calls it; it only
    exists so `from data.dataset import ...` resolves. The MiniVLA checkpoints
    were trained with the original tokenizer, so MiniVLA runs are NOT bit-exact
    with this file - only SmolVLA evaluation is.
"""

from __future__ import annotations

__all__ = ["dataset", "collect"]
