"""π0 (LeRobot) policy runner for the same simulator / rubric as the MiniVLA runs.

Loads ``lerobot/pi0_base`` (PaliGemma-3B + 300M action expert) plus a PEFT/LoRA
adapter trained with ``lerobot_train.py`` and exposes the same ``act(obs,
instruction) -> (H, 7) chunk`` interface as :class:`eval.run_eval.PolicyRunner`.

Only the adapter directory (a few MB) is needed per checkpoint; the base weights
come from ``--pi0-base`` (a local copy of ``lerobot/pi0_base`` whose
``policy_preprocessor.json`` points at the local PaliGemma/Gemma tokenizer).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch


def load_pi0_config(adapter_dir: str | Path):
    """Read a LeRobot-saved PI0 config (draccus JSON with a ``type`` tag) without
    going through ``PI0Config.from_pretrained`` (which trips over draccus versions)."""
    import json, tempfile
    import draccus
    from lerobot.policies.pi0 import PI0Config

    with open(Path(adapter_dir) / "config.json") as f:
        d = json.load(f)
    d.pop("type", None)
    with tempfile.NamedTemporaryFile("w+", suffix=".json", delete=False) as tf:
        json.dump(d, tf)
        path = tf.name
    try:
        with draccus.config_type("json"):
            return draccus.parse(PI0Config, path, args=[])
    finally:
        Path(path).unlink(missing_ok=True)


class Pi0Runner:
    def __init__(self, adapter_dir: str | Path, base_dir: str | Path,
                 tokenizer_dir: str | Path, stats_path: str | Path,
                 device: str = "cuda", dtype: str = "bfloat16", sampler: str = "randn"):
        from peft import PeftConfig, PeftModel
        from lerobot.policies.pi0 import PI0Config, PI0Policy
        from transformers import AutoTokenizer

        adapter_dir = Path(adapter_dir)
        self.device = device
        self.sampler = sampler
        self.torch_dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype
        cfg = load_pi0_config(adapter_dir)
        cfg.dtype = dtype
        cfg.device = device
        cfg.use_peft = False  # load plain base, wrap with PEFT ourselves
        base = PI0Policy.from_pretrained(str(base_dir), config=cfg)
        base = base.to(dtype=self.torch_dtype)
        peft_cfg = PeftConfig.from_pretrained(str(adapter_dir))
        self.policy = PeftModel.from_pretrained(base, str(adapter_dir), config=peft_cfg)
        self.policy.eval().to(device)

        self.tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir))
        self.tokenizer.padding_side = "right"
        stats = json.loads(Path(stats_path).read_text())
        self.state_mean = np.asarray(stats["observation.state"]["mean"], np.float32)
        self.state_std = np.asarray(stats["observation.state"]["std"], np.float32)
        self.action_mean = np.asarray(stats["action"]["mean"], np.float32)
        self.action_std = np.asarray(stats["action"]["std"], np.float32)
        self.horizon = int(cfg.chunk_size)
        self.max_action_dim = int(cfg.max_action_dim)
        self.max_len = int(getattr(cfg, "tokenizer_max_length", 48))
        self.step = -1

    def _batch(self, obs, instruction: str):
        def img_tensor(a):
            return torch.from_numpy(a).permute(2, 0, 1)[None].float().div_(255.0).to(self.device, dtype=self.torch_dtype)

        state = (np.asarray(obs["proprio"], np.float32) - self.state_mean) / (self.state_std + 1e-8)
        tok = self.tokenizer(instruction + "\n", padding="max_length", truncation=True,
                             max_length=self.max_len, return_tensors="pt")
        b = {
            "observation.images.base_0_rgb": img_tensor(obs["images"]["front_cam"]),
            "observation.images.left_wrist_0_rgb": img_tensor(obs["images"]["wrist_cam"]),
            "observation.state": torch.from_numpy(state)[None].to(self.device, dtype=self.torch_dtype),
            "observation.language.tokens": tok["input_ids"].to(self.device),
            "observation.language.attention_mask": tok["attention_mask"].to(self.device).bool(),
        }
        return b

    @torch.no_grad()
    def act(self, obs, instruction: str, sampler: str | None = None) -> np.ndarray:
        dev_type = "cuda" if str(self.device).startswith("cuda") else "cpu"
        kw = {}
        if (sampler or self.sampler) == "zeros":
            kw["noise"] = torch.zeros(1, self.horizon, self.max_action_dim,
                                      device=self.device, dtype=self.torch_dtype)
        with torch.autocast(device_type=dev_type, dtype=self.torch_dtype,
                            enabled=self.torch_dtype != torch.float32):
            chunk = self.policy.predict_action_chunk(self._batch(obs, instruction), **kw)
        chunk = chunk[0].float().cpu().numpy()
        return chunk * self.action_std + self.action_mean
