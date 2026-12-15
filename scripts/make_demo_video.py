"""Produce the demo recording: scripted expert vs trained policy, with title cards."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from eval.video import compose, write_video
from sim.env import EnvCfg, StackBlocksEnv
from sim.scene import SceneCfg


def title_card(text: str, size, n: int = 12):
    """Dark title card whose text is auto-shrunk to fit the frame width."""
    from PIL import Image, ImageDraw, ImageFont
    import glob
    h, w = (size, size) if isinstance(size, int) else size
    cand = (sorted(glob.glob("/usr/share/fonts/**/DejaVuSans-Bold.ttf", recursive=True))
            + sorted(glob.glob("/usr/share/fonts/**/DejaVuSans.ttf", recursive=True)))
    img = Image.new("RGB", (w, h), (18, 20, 24))
    d = ImageDraw.Draw(img)
    lines = [ln for ln in text.split("\n") if ln.strip()]
    rows = []
    for i, ln in enumerate(lines):
        fs = 18 if i == 0 else 12
        f = ImageFont.truetype(cand[0], fs) if cand else ImageFont.load_default()
        while cand and d.textlength(ln, font=f) > w - 12 and fs > 6:
            fs -= 1
            f = ImageFont.truetype(cand[0], fs)
        rows.append((ln, f, fs))
    total = sum(r[2] + 4 for r in rows)
    y = max(4, (h - total) // 2)
    for ln, f, fs in rows:
        tw = d.textlength(ln, font=f)
        d.text(((w - tw) / 2, y), ln, fill=(235, 238, 242) if fs >= 12 else (200, 205, 212), font=f)
        y += fs + 4
    return [np.asarray(img, np.uint8).copy() for _ in range(n)]


def _view(obs):
    return compose(obs["images"]["front_cam"], obs["images"]["wrist_cam"],
                   "front camera", "wrist camera")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="outputs/runs/minivla/ckpt_best.pt")
    ap.add_argument("--out", default="outputs/demo/demo.mp4")
    ap.add_argument("--seed", type=int, default=5003,
                    help="scene seed shared by the expert and the policy")
    ap.add_argument("--size", type=int, default=192)
    ap.add_argument("--smolvla", default=None,
                    help="SmolVLA checkpoint dir; when given the policy segment is SmolVLA")
    ap.add_argument("--smolvla-data", default="data/lerobot/stack_color_blocks_v2")
    ap.add_argument("--pi0-remote", default=None,
                    help="URL of the pi0 inference server (e.g. http://127.0.0.1:8765)")
    ap.add_argument("--replan", type=int, default=8)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--skip-expert", action="store_true",
                    help="only roll out the policy (used when searching for a good demo seed)")
    ap.add_argument("--allow-fail", action="store_true",
                    help="still write the video when the policy does not succeed")
    args = ap.parse_args()

    cfg = EnvCfg(render=True, seed=args.seed, max_steps=150)
    cfg.scene = SceneCfg(rand_block_pos=True, img_size=args.size)
    env = StackBlocksEnv(cfg, scene_path="/tmp/stack_blocks_demo/scene.xml")

    from sim.expert import ExpertCfg, ScriptedExpert
    frames_exp = []
    expert_score = {"score": 0.0, "success": False}
    if not args.skip_expert:
        obs, _ = env.reset(seed=args.seed)
        frames_exp = [_view(obs)]
        out = ScriptedExpert(env, ExpertCfg(seed=args.seed)).run(record_obs=True)
        frames_exp += [_view(f) for f in out["frames"]]
        expert_score = env.score()

    frames_pol = []
    pol_score = None
    pol_label = None
    if args.pi0_remote:
        from eval.pi0_remote_runner import RemotePi0Runner
        runner = RemotePi0Runner(args.pi0_remote, sampler="randn")
        runner.set_seed(args.seed)
        pol_label = "pi0_base + LoRA r=32\n(same scene, same seed)"
    elif args.smolvla:
        from eval.smolvla_runner import SmolVLARunner
        runner = SmolVLARunner(args.smolvla, args.smolvla_data, n_threads=args.threads)
        pol_label = "learned SmolVLA policy\n(same scene, same seed)"
    elif Path(args.ckpt).exists():
        from data.dataset import load_norm
        from eval.run_eval import PolicyRunner
        runner = PolicyRunner(args.ckpt, load_norm(Path("data/datasets/v1/norm_stats.json")))
        pol_label = "learned MiniVLA policy\n(same scene, same seed)"
    else:
        runner = None

    if runner is not None:
        from eval.run_eval import env_instruction
        obs, _ = env.reset(seed=args.seed)
        frames_pol = [_view(obs)]
        t = 0
        while t < env.cfg.max_steps:
            chunk = runner.act(obs, env_instruction(args.seed))
            for k in range(args.replan):
                obs, _ = env.step(chunk[k])
                frames_pol.append(_view(obs))
                t += 1
                if env.done():
                    break
            if env.done():
                break
        pol_score = env.score()
    env.close()

    s = args.size
    card_size = (s + 16, 2 * s + 4)   # (h, w) of a composed frame
    frames = []
    frames += title_card("MotrixSim VLA Demo\nstack_color_blocks | scripted IK expert", card_size, 14)
    frames += frames_exp
    frames += title_card(f"expert result: score {expert_score['score']:.1f}/10  "
                         f"success={expert_score['success']}", card_size, 12)
    if frames_pol:
        frames += title_card(pol_label, card_size, 14)
        frames += frames_pol
        frames += title_card(f"policy result: score {pol_score['score']:.1f}/10  "
                             f"success={pol_score['success']}", card_size, 18)
    ok = bool(pol_score and pol_score.get("success"))
    print(f"DEMO_RESULT seed={args.seed} expert={expert_score['score']:.1f} "
          f"policy={(pol_score['score'] if pol_score else -1):.1f} success={ok}")
    if args.out and (ok or args.allow_fail):
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        write_video(frames, args.out, fps=10, scale=max(1, 384 // s))
        print(f"wrote {args.out}  ({len(frames)} frames)")


if __name__ == "__main__":
    main()
