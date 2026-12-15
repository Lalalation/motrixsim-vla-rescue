"""Roll out a trained policy in the simulator and score it with the official rubric."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from data.dataset import load_norm, tokenize
from eval.video import compose, write_video
from models.minivla import build_model
from sim.env import EnvCfg, StackBlocksEnv
from sim.scene import SceneCfg


class PolicyRunner:
    """Wraps a checkpoint into ``act(obs) -> (H, 7) normalised action chunk``."""

    def __init__(self, ckpt: str | Path, norm: dict, device: str = "cpu", sampler: str = "zeros"):
        ckpt = torch.load(str(ckpt), map_location=device, weights_only=False)
        cfg = ckpt["cfg"]
        self.model = build_model(
            cfg["model"], d=cfg["d"], horizon=cfg["horizon"], layers=cfg["layers"],
            text_pos=cfg.get("text_pos", False),
        )
        self.model.load_state_dict(ckpt["model"])
        self.model.eval().to(device)
        self.device = device
        self.norm = norm
        self.horizon = cfg["horizon"]
        self.use_images = cfg["model"] != "bc_proprio"
        self.use_language = cfg["model"] not in ("bc_proprio", "bc_nolang")
        self.step = ckpt.get("step", -1)
        self.sampler = sampler

    def _batch(self, obs, instruction: str):
        b = {}
        if self.use_images:
            img = np.stack([obs["images"]["front_cam"], obs["images"]["wrist_cam"]])
            b["images"] = torch.from_numpy(img.astype(np.float32) / 255.0).permute(0, 3, 1, 2)[None]
        if self.use_language:
            b["tokens"] = torch.from_numpy(tokenize(instruction))[None]
        p = (obs["proprio"] - np.asarray(self.norm["proprio_mean"], np.float32)) / \
            np.asarray(self.norm["proprio_std"], np.float32)
        b["proprio"] = torch.from_numpy(p.astype(np.float32))[None]
        return {k: v.to(self.device) for k, v in b.items()}

    @torch.no_grad()
    def act(self, obs, instruction: str) -> np.ndarray:
        batch = self._batch(obs, instruction)
        if hasattr(self.model, "flow_steps"):        # flow-matching policy
            chunk = self.model.act(batch, init=self.sampler)[0].cpu().numpy()
        else:
            chunk = self.model.act(batch)[0].cpu().numpy()
        mean = np.asarray(self.norm["action_mean"], np.float32)
        std = np.asarray(self.norm["action_std"], np.float32)
        return chunk * std + mean


def run_episode(env: StackBlocksEnv, runner: PolicyRunner, seed: int, instruction: str,
                replan: int = 8, max_steps: int | None = None, video: Path | None = None,
                seed_noise: bool = True):
    # flow-matching inference starts from Gaussian noise; pinning the RNG to the
    # episode seed makes the whole rollout reproducible run-to-run
    if seed_noise:
        torch.manual_seed(seed)
    if hasattr(runner, "set_seed"):
        runner.set_seed(seed)
    obs, _ = env.reset(seed=seed)
    frames = []
    t = 0
    max_steps = max_steps or env.cfg.max_steps
    while t < max_steps:
        chunk = runner.act(obs, instruction)
        for k in range(min(replan, chunk.shape[0])):
            if video is not None:
                frames.append(compose(obs["images"]["front_cam"],
                                      obs["images"]["wrist_cam"],
                                      "front cam", "wrist cam"))
            obs, info = env.step(chunk[k])
            t += 1
            if env.done():
                break
        if env.done():
            break
    if video is not None:
        frames.append(compose(obs["images"]["front_cam"], obs["images"]["wrist_cam"],
                              "front cam", "wrist cam"))
        write_video(frames, video, fps=env.cfg.control_hz)
    score = env.score()
    score["seed"] = seed
    score["instruction"] = instruction
    score["final_blocks"] = {b: env._block_pose(b)[0].tolist()
                             for b in ("block_yellow", "block_orange", "block_blue")}
    score["ee_path"] = [np.asarray(t["ee"]).round(4).tolist() for t in env.trajectory]
    return score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None, help="MiniVLA checkpoint (.pt)")
    ap.add_argument("--pi0", default=None, help="PEFT adapter dir of a π0 checkpoint")
    ap.add_argument("--pi0-remote", default=None,
                    help="URL of scripts/pi0_remote_server.py on the GPU machine (e.g. http://127.0.0.1:8765)")
    ap.add_argument("--pi0-base", default="ckpt/pi0_base_local")
    ap.add_argument("--pi0-tokenizer", default="ckpt/paligemma_tokenizer")
    ap.add_argument("--pi0-stats", default="data/lerobot/stack_color_blocks_v2/meta/stats.json")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seed0", type=int, default=5000)
    ap.add_argument("--out", default="outputs/eval/minivla")
    ap.add_argument("--replan", type=int, default=8)
    ap.add_argument("--img-size", type=int, default=128)
    ap.add_argument("--max-steps", type=int, default=150)
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--no-random", action="store_true")
    ap.add_argument("--domain-rand", action="store_true",
                    help="randomise table colour / lighting / camera (visual robustness)")
    ap.add_argument("--video", action="store_true", help="save success/failure videos")
    ap.add_argument("--instruction", default=None, help="override the language instruction")
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--no-seed-noise", dest="seed_noise", action="store_false",
                    help="do not pin the flow-matching sampling noise to the episode seed")
    ap.add_argument("--sampler", default=None, choices=["zeros", "randn"],
                    help="flow-matching prior: zeros = deterministic, randn = stochastic")
    ap.add_argument("--smolvla", default=None,
                    help="SmolVLA checkpoint dir (pass the smolvla_base dir for a zero-shot run)")
    ap.add_argument("--smolvla-data", default="data/lerobot/stack_color_blocks_v2",
                    help="dataset root whose meta/ provides SmolVLA normalisation stats")
    args = ap.parse_args()
    if args.sampler is None:
        # π0 is trained with a Gaussian flow-matching prior -> `randn`; the
        # small from-scratch MiniVLA head is evaluated deterministically (`zeros`).
        args.sampler = "randn" if (args.pi0 or args.pi0_remote) else "zeros"

    torch.set_num_threads(args.threads)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    data_root = Path("data/datasets/v1")
    norm = None  # loaded lazily: the SmolVLA / pi0 branches never use it
    if not (args.smolvla or args.pi0):
        norm = load_norm(data_root / "norm_stats.json")
    if args.smolvla:
        from eval.smolvla_runner import SmolVLARunner
        runner = SmolVLARunner(args.smolvla, args.smolvla_data,
                               device=args.device, n_threads=args.threads)
    elif args.pi0:
        from eval.pi0_runner import Pi0Runner
        runner = Pi0Runner(args.pi0, args.pi0_base, args.pi0_tokenizer, args.pi0_stats,
                           device=args.device, sampler=args.sampler)
    elif args.pi0_remote:
        from eval.pi0_remote_runner import RemotePi0Runner
        runner = RemotePi0Runner(args.pi0_remote, sampler=args.sampler)
    else:
        runner = PolicyRunner(args.ckpt, norm, device=args.device, sampler=args.sampler)

    cfg = EnvCfg(render=not args.no_render, seed=args.seed0, max_steps=args.max_steps)
    cfg.scene = SceneCfg(
        rand_block_pos=not args.no_random, img_size=args.img_size,
        rand_table_color=args.domain_rand, rand_light=args.domain_rand,
        rand_cam=args.domain_rand,
    )
    env = StackBlocksEnv(cfg, scene_path="/tmp/stack_blocks_eval/scene.xml")

    results = []
    t0 = time.time()
    for i in range(args.episodes):
        seed = args.seed0 + i
        instruction = args.instruction or env_instruction(seed)
        vpath = None
        if args.video:
            tmp = out / "videos" / f"ep_{seed:05d}.mp4"
            tmp.parent.mkdir(parents=True, exist_ok=True)
            vpath = tmp
        r = run_episode(env, runner, seed, instruction, args.replan, args.max_steps, vpath,
                        seed_noise=args.seed_noise)
        results.append(r)
        print(f"ep {i+1}/{args.episodes} seed={seed} success={r['success']} score={r['score']:.1f} "
              f"steps={r['steps']}", flush=True)
    env.close()

    succ = np.array([r["success"] for r in results], float)
    scores = np.array([r["score"] for r in results], float)
    durations = np.array([r["duration_s"] for r in results], float)
    grasp = np.array([r["grasp_success"] for r in results], float)
    place = np.array([r["place_success"] for r in results], float)
    summary = {
        "ckpt": str(args.ckpt or args.pi0 or args.pi0_remote or args.smolvla),
        "episodes": len(results),
        "seed0": args.seed0,
        "replan": args.replan,
        "seed_noise": bool(args.seed_noise),
        "sampler": args.sampler,
        "domain_rand_eval": bool(args.domain_rand),
        "success_rate": float(succ.mean()),
        "mean_score": float(scores.mean()),
        "std_score": float(scores.std()),
        "mean_duration_s": float(durations.mean()),
        "grasp_stage_success": float(grasp.mean()),
        "place_stage_success": float(place.mean()),
        "stage_rates": {
            k: float(np.mean([r["stages"][k] for r in results]))
            for k in ("grasp", "grasp_color", "place", "place_color")
        },
        "mean_retries": float(np.mean([r["retries"] for r in results])),
        "wall_time_s": round(time.time() - t0, 1),
        "per_episode": results,
    }
    (out / "episodes.json").write_text(json.dumps(summary, indent=2))
    (out / "summary.json").write_text(json.dumps({k: v for k, v in summary.items() if k != "per_episode"},
                                                 indent=2))
    # rename videos by outcome
    if args.video:
        for r in results:
            p = out / "videos" / f"ep_{r['seed']:05d}.mp4"
            if p.exists():
                tag = "success" if r["success"] else "failure"
                p.rename(p.with_name(f"{tag}_ep_{r['seed']:05d}.mp4"))
    print(json.dumps({k: v for k, v in summary.items() if k != "per_episode"}, indent=2))


def env_instruction(seed: int) -> str:
    from data.collect import INSTRUCTIONS
    return INSTRUCTIONS[seed % len(INSTRUCTIONS)]


if __name__ == "__main__":
    main()
