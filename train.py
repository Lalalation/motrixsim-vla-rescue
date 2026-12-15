"""Train MiniVLA / baselines on the collected demonstrations (CPU friendly)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data.dataset import DemoDataset, compute_stats, load_norm
from models.minivla import build_model, count_params


def make_loader(ds, batch_size, shuffle, workers=0):
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
                      drop_last=shuffle, persistent_workers=False)


def plot_curves(log: dict, out_png: Path):
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    ax[0].plot(log["step"], log["train_loss"], label="train")
    if log["val_step"]:
        ax[0].plot(log["val_step"], log["val_loss"], label="val", marker="o", ms=3)
    ax[0].set_xlabel("step"); ax[0].set_ylabel("loss"); ax[0].legend(); ax[0].set_yscale("log")
    ax[0].set_title("flow-matching / BC loss")
    ax[1].plot(log["step"], log["lr"])
    ax[1].set_xlabel("step"); ax[1].set_ylabel("lr"); ax[1].set_title("learning rate")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/datasets/v1")
    ap.add_argument("--model", default="minivla",
                    choices=["minivla", "bc_l1", "bc_proprio", "bc_nolang"])
    ap.add_argument("--out", default="outputs/runs/minivla")
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--horizon", type=int, default=16)
    ap.add_argument("--d", type=int, default=160)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--val-every", type=int, default=250)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--max-episodes", type=int, default=None)
    ap.add_argument("--text-pos", action="store_true",
                    help="position-aware transformer text encoder instead of bag-of-words")
    ap.add_argument("--shuffle-language", action="store_true",
                    help="language ablation: break instruction/behaviour pairing")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--resume", default=None)
    args = ap.parse_args()

    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(args.device)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    data_root = Path(args.data)
    norm_path = data_root / "norm_stats.json"
    if not norm_path.exists():
        files = sorted((data_root / "episodes").glob("*.hdf5"))
        stats = compute_stats(files)
        norm_path.write_text(json.dumps(stats, indent=2))
        print(f"wrote {norm_path} ({stats['num_frames']} frames)")

    train_ds = DemoDataset(args.data, args.horizon, "train", max_episodes=args.max_episodes,
                           shuffle_language=args.shuffle_language)
    val_ds = DemoDataset(args.data, args.horizon, "val", max_episodes=args.max_episodes)
    train_ld = make_loader(train_ds, args.batch, True)
    val_ld = make_loader(val_ds, args.batch, False)
    print(f"train frames {len(train_ds)} | val frames {len(val_ds)} | episodes {len(train_ds.files)}")

    kwargs = dict(d=args.d, horizon=args.horizon, layers=args.layers,
                  text_pos=args.text_pos)
    model = build_model(args.model, **kwargs).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps,
                                                pct_start=0.1, div_factor=10, final_div_factor=20)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = vars(args) | {"num_params": count_params(model), "norm": load_norm(norm_path),
                        "data_split": f"{len(train_ds)} / {len(val_ds)} frames "
                                      f"({len(train_ds.files)} / {len(val_ds.files)} episodes)"}
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    print(f"model {args.model} with {count_params(model)/1e6:.2f} M parameters")

    log = {"step": [], "train_loss": [], "val_step": [], "val_loss": [], "lr": [], "wall": []}
    it = iter(train_ld)
    t0 = time.time()
    best_val = float("inf")
    for step in range(1, args.steps + 1):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(train_ld)
            batch = next(it)
        batch = {k: v.to(dev, non_blocking=True) for k, v in batch.items()}
        model.train()
        loss = model.loss(batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % args.log_every == 0 or step == 1:
            log["step"].append(step)
            log["train_loss"].append(float(loss))
            log["lr"].append(float(sched.get_last_lr()[0]))
            log["wall"].append(round(time.time() - t0, 1))
            print(f"step {step:5d} loss {float(loss):.4f} lr {sched.get_last_lr()[0]:.2e} "
                  f"({time.time()-t0:.0f}s)", flush=True)

        if step % args.val_every == 0 or step == args.steps:
            model.eval()
            vals = []
            with torch.no_grad():
                for vb in val_ld:
                    vb = {k: v.to(dev) for k, v in vb.items()}
                    vals.append(float(model.loss(vb)))
            v = float(np.mean(vals))
            log["val_step"].append(step)
            log["val_loss"].append(v)
            print(f"  val loss {v:.4f}", flush=True)
            if v < best_val:
                best_val = v
                torch.save({"model": model.state_dict(), "cfg": cfg, "step": step, "val_loss": v},
                           out / "ckpt_best.pt")
            torch.save({"model": model.state_dict(), "cfg": cfg, "step": step, "val_loss": v},
                       out / "ckpt_last.pt")

    (out / "loss.json").write_text(json.dumps(log, indent=2))
    plot_curves(log, out / "loss_curve.png")
    print(f"done in {time.time()-t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
