"""Client side of the split evaluation: simulator on CPU, π0 inference on the GPU.

``RemotePi0Runner`` exposes the same ``act(obs, instruction) -> (H, 7) chunk``
signature used by ``eval/run_eval.py`` and forwards the observation to
``scripts/pi0_remote_server.py`` over HTTP (reachable through an SSH tunnel,
e.g. ``ssh -L 8765:127.0.0.1:8765 ...``).
"""

from __future__ import annotations

import base64
import json
import urllib.request

import numpy as np


class RemotePi0Runner:
    def __init__(self, url: str = "http://127.0.0.1:8765", horizon: int = 50, timeout: float = 180.0,
                 sampler: str = "randn"):
        self.url = url.rstrip("/")
        self.horizon = horizon
        self.timeout = timeout
        self.sampler = sampler
        self.seed = None
        self.calls = 0

    def set_seed(self, seed: int) -> None:
        """Pin the flow-matching prior noise per episode (and per replan call)."""
        self.seed = int(seed)
        self.calls = 0

    def act(self, obs, instruction: str) -> np.ndarray:
        payload = {
            "instruction": instruction,
            "sampler": self.sampler,
            "proprio": np.asarray(obs["proprio"], np.float32).round(5).tolist(),
            "front": base64.b64encode(np.ascontiguousarray(obs["images"]["front_cam"]).tobytes()).decode(),
            "wrist": base64.b64encode(np.ascontiguousarray(obs["images"]["wrist_cam"]).tobytes()).decode(),
        }
        if self.seed is not None:
            payload["seed"] = self.seed * 1000 + self.calls
        self.calls += 1
        req = urllib.request.Request(
            self.url + "/act",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            body = json.loads(resp.read())
        return np.asarray(body["chunk"], np.float32)
