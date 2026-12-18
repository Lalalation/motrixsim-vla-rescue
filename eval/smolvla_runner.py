"""SmolVLA (LeRobot) policy runner for the same simulator / rubric as the MiniVLA runs.

Exposes ``act(obs, instruction) -> (H, 7)`` in physical units, matching
:class:`eval.run_eval.PolicyRunner`, so the rubric, seeds and replan schedule are
identical across policies.

Two modes:
  * ``ckpt`` = a fine-tuned output dir from ``lerobot-train`` (config.json +
    model.safetensors + pre/post processor json)
  * ``ckpt`` = the untouched ``lerobot/smolvla_base`` checkout (zero-shot baseline)

Only dataset *metadata* is needed on the CPU box: the images fed to the policy
come from the simulator, and normalisation comes from the checkpoint's own
preprocessor (falling back to ``meta/stats.json`` for the base model).

Camera keys: our dataset uses ``front`` / ``wrist``; ``smolvla_base`` expects
``camera1/2/3``. The runner reads the image keys from the policy config and maps
ours onto them in order, so fine-tuned (camera1/2) and base (camera1/2/3) both work.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch


def load_meta(dataset_root: str | Path):
    """Dataset metadata, without any Hub round-trip (the box is often offline)."""
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

    root = Path(dataset_root)
    try:
        return LeRobotDatasetMetadata("local/stack_color_blocks_v2", root=str(root))
    except Exception:  # noqa: BLE001 - offline / partial checkout
        info = json.loads((root / "meta" / "info.json").read_text())
        return SimpleNamespace(
            features=info["features"],
            stats=json.loads((root / "meta" / "stats.json").read_text()),
            fps=info["fps"],
            total_episodes=info["total_episodes"],
            total_frames=info["total_frames"],
        )


class SmolVLARunner:
    def __init__(self, ckpt: str | Path, dataset_root: str | Path = "data/lerobot/stack_color_blocks_v2",
                 device: str = "cpu", n_threads: int = 4, dtype: str = "float32"):
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors

        torch.set_num_threads(n_threads)
        self.device = device
        self.meta = load_meta(dataset_root)

        # 直接加载 checkpoint 的 config + 权重，避免 make_policy 的特征名校验
        self.policy = SmolVLAPolicy.from_pretrained(str(ckpt))
        self.policy.config.device = device
        self.policy.to(device).eval()

        cfg = self.policy.config
        # 优先用 checkpoint 自带归一化器；缺失时回退数据集统计量
        try:
            self.pre, self.post = make_smolvla_pre_post_processors(cfg, dataset_stats=None)
        except Exception:  # noqa: BLE001
            self.pre, self.post = make_smolvla_pre_post_processors(cfg, dataset_stats=self.meta.stats)

        self.horizon = int(cfg.chunk_size)
        self.step = -1

        # 观测相机 key 由 policy 决定（camera1/2/3），我们的 front/wrist 按顺序映射
        feats = getattr(cfg, "input_features", {}) or {}
        self.img_keys = [k for k in feats if k.startswith("observation.images.")]
        self.img_keys.sort()
        self.our_keys = ["front_cam", "wrist_cam"]

    def _batch(self, obs, instruction: str):
        def img(a: np.ndarray) -> torch.Tensor:
            t = torch.from_numpy(np.ascontiguousarray(a)).float().div_(255.0)
            return t.permute(2, 0, 1).unsqueeze(0)

        batch = {
            "observation.state": torch.from_numpy(
                np.asarray(obs["proprio"], np.float32)).unsqueeze(0),
            "action": torch.zeros(1, 7),
            "task": [instruction],
        }
        for policy_key, our_key in zip(self.img_keys, self.our_keys):
            batch[policy_key] = img(obs["images"][our_key])
        return self.pre(batch)

    @torch.no_grad()
    def act(self, obs, instruction: str) -> np.ndarray:
        chunk = self.policy.predict_action_chunk(self._batch(obs, instruction))
        return np.asarray(self.post(chunk)[0].float().cpu())
