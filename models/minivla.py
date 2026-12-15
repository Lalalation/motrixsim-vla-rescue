"""A compact vision-language-action policy (MiniVLA) and two ablation baselines.

The architecture follows the SmolVLA / pi0 recipe - a vision-language backbone
that produces one conditioning token, and an action expert that predicts a
*chunk* of future end-effector deltas with flow matching - but is scaled down to
a few million parameters so that it trains on CPU in minutes.

    images (2 x 3 x 128 x 128) --> CNN --> 2 view tokens
    instruction (token ids)   --> embedding + mean-pool --> lang token
    proprio (21)              --> MLP --> state token
    [view1, view2, lang, state] --> conditioning token (d)
    noise x_t (H x 7) + t     --> action expert (transformer) --> velocity field
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from data.dataset import MAX_TOKENS, VOCAB

ACTION_DIM = 7
PROPRIO_DIM = 21


class ImageEncoder(nn.Module):
    """Small convolutional trunk shared by both camera views."""

    def __init__(self, out_dim: int = 256):
        super().__init__()
        ch = (32, 64, 96, 128)
        layers = []
        in_c = 3
        for c in ch:
            layers += [nn.Conv2d(in_c, c, 4, stride=2, padding=1), nn.GroupNorm(8, c), nn.SiLU()]
            in_c = c
        self.trunk = nn.Sequential(*layers)          # 128 -> 8
        self.head = nn.Linear(ch[-1] * 8 * 8, out_dim)

    def forward(self, x):
        # x: (B, V, 3, H, W)
        b, v = x.shape[:2]
        z = self.trunk(x.reshape(b * v, *x.shape[2:]))
        z = z.reshape(b * v, -1)
        return self.head(z).reshape(b, v, -1)


class TextEncoder(nn.Module):
    """Instruction encoder.

    ``positional=False`` is the original bag-of-words variant: token
    embeddings are averaged, so word order (and therefore which colour is the
    target and which is the base) is thrown away.

    ``positional=True`` adds learned position embeddings and a small
    transformer, which is what lets "Stack the yellow block on top of the
    orange block" differ from its verbatim swap.
    """

    def __init__(self, out_dim: int = 64, emb: int = 32, positional: bool = False,
                 layers: int = 2, heads: int = 2):
        super().__init__()
        self.emb = nn.Embedding(len(VOCAB), emb, padding_idx=0)
        self.positional = positional
        if positional:
            # fixed sinusoidal positions: zero-initialised *learned* positions would
            # keep the encoder permutation-invariant at init (attn + pooling ignores
            # order), so the symmetry has to be broken from step 0.
            pos = torch.zeros(MAX_TOKENS, emb)
            idx = torch.arange(MAX_TOKENS).float()[:, None]
            div = torch.exp(torch.arange(0, emb, 2).float() * (-math.log(10000.0) / emb))
            pos[:, 0::2] = torch.sin(idx * div)
            pos[:, 1::2] = torch.cos(idx * div[: pos[:, 1::2].shape[1]])
            self.register_buffer("pos", pos.unsqueeze(0), persistent=False)
            enc = nn.TransformerEncoderLayer(emb, heads, 2 * emb, dropout=0.0,
                                             batch_first=True, norm_first=True,
                                             activation="gelu")
            self.body = nn.TransformerEncoder(enc, layers)
        self.proj = nn.Sequential(nn.Linear(emb, out_dim), nn.SiLU(), nn.Linear(out_dim, out_dim))

    def forward(self, tokens):                        # (B, L)
        mask = (tokens != 0).float().unsqueeze(-1)
        e = self.emb(tokens) * mask
        if self.positional:
            e = self.body(e + self.pos, src_key_padding_mask=tokens == 0)
            e = e * mask
        pooled = e.sum(1) / mask.sum(1).clamp(min=1.0)
        return self.proj(pooled)


class ActionExpert(nn.Module):
    """Transformer over action-chunk tokens, conditioned on the observation token."""

    def __init__(self, d: int = 160, horizon: int = 16, layers: int = 3, heads: int = 4):
        super().__init__()
        self.horizon = horizon
        self.inp = nn.Linear(ACTION_DIM + 1, d)       # action + flow time
        self.pos = nn.Parameter(torch.zeros(1, horizon, d))
        self.cond = nn.Linear(d, d)
        enc = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True,
                                         norm_first=True, activation="gelu")
        self.body = nn.TransformerEncoder(enc, layers)
        self.out = nn.Linear(d, ACTION_DIM)

    def forward(self, x_t, t, cond):                  # (B,H,7), (B,1), (B,d)
        tt = t.reshape(-1, 1, 1).expand(-1, self.horizon, 1)
        h = self.inp(torch.cat([x_t, tt], dim=-1))
        h = h + self.pos
        c = self.cond(cond)[:, None, :]
        h = torch.cat([c, h], dim=1)                  # conditioning token first
        h = self.body(h)
        return self.out(h[:, 1:])


class MiniVLA(nn.Module):
    """Vision-language-action policy with flow-matching action chunks."""

    name = "minivla"

    def __init__(self, d: int = 160, horizon: int = 16, layers: int = 3,
                 use_language: bool = True, use_images: bool = True, flow_steps: int = 8,
                 text_pos: bool = False, text_layers: int = 2):
        super().__init__()
        self.d = d
        self.horizon = horizon
        self.use_language = use_language
        self.use_images = use_images
        self.flow_steps = flow_steps

        self.vision = ImageEncoder(d // 2) if use_images else None
        self.text = TextEncoder(d // 3, positional=text_pos, layers=text_layers) \
            if use_language else None
        self.state = nn.Sequential(nn.Linear(PROPRIO_DIM, d // 2), nn.SiLU(),
                                   nn.Linear(d // 2, d // 2))
        n_in = (d if use_images else 0) + (d // 3 if use_language else 0) + d // 2
        self.fuse = nn.Sequential(nn.Linear(n_in, d), nn.SiLU(), nn.Linear(d, d))
        self.expert = ActionExpert(d, horizon, layers)

    # ------------------------------------------------------------------ encode
    def encode(self, batch):
        feats = []
        if self.use_images:
            vis = self.vision(batch["images"])                 # (B,V,d/2)
            feats.append(vis.reshape(vis.shape[0], -1))
        if self.use_language:
            feats.append(self.text(batch["tokens"]))
        feats.append(self.state(batch["proprio"]))
        return self.fuse(torch.cat(feats, dim=-1))

    # ------------------------------------------------------------------- train
    def loss(self, batch):
        cond = self.encode(batch)
        a1 = batch["actions"]
        noise = torch.randn_like(a1)
        t = torch.rand(a1.shape[0], device=a1.device)
        x_t = (1 - t[:, None, None]) * noise + t[:, None, None] * a1
        v_target = a1 - noise
        v_pred = self.expert(x_t, t, cond)
        return F.mse_loss(v_pred, v_target)

    # ------------------------------------------------------------------ sample
    @torch.no_grad()
    def act(self, batch, steps: int | None = None, init: str = "randn"):
        """Integrate the learned velocity field from t=0 to t=1.

        ``init="randn"`` draws the standard Gaussian prior (stochastic policy);
        ``init="zeros"`` starts at the prior mean, which removes sampling
        variance and is what the deployed/evaluated policy uses by default.
        """
        cond = self.encode(batch)
        steps = steps or self.flow_steps
        if init == "zeros":
            x = torch.zeros(cond.shape[0], self.horizon, ACTION_DIM, device=cond.device)
        else:
            x = torch.randn(cond.shape[0], self.horizon, ACTION_DIM, device=cond.device)
        dt = 1.0 / steps
        for i in range(steps):
            t = torch.full((cond.shape[0],), i * dt, device=cond.device)
            x = x + dt * self.expert(x, t, cond)
        return x

    @torch.no_grad()
    def act_deterministic(self, batch):
        """Single-step mean prediction (used by the ablation baselines)."""
        cond = self.encode(batch)
        t = torch.zeros(cond.shape[0], device=cond.device)
        return self.expert(torch.zeros(cond.shape[0], self.horizon, ACTION_DIM,
                                       device=cond.device), t, cond)


class BCBaseline(nn.Module):
    """Deterministic behaviour cloning: same trunk, L1 action head, no flow matching."""

    name = "bc_l1"

    def __init__(self, d: int = 160, horizon: int = 16, layers: int = 3,
                 use_language: bool = True, use_images: bool = True,
                 text_pos: bool = False, text_layers: int = 2):
        super().__init__()
        self.inner = MiniVLA(d=d, horizon=horizon, layers=layers,
                             use_language=use_language, use_images=use_images,
                             text_pos=text_pos, text_layers=text_layers)
        self.horizon = horizon

    def encode(self, batch):
        return self.inner.encode(batch)

    def loss(self, batch):
        cond = self.encode(batch)
        t0 = torch.zeros(cond.shape[0], device=cond.device)
        pred = self.inner.expert(torch.zeros(cond.shape[0], self.horizon, ACTION_DIM,
                                             device=cond.device), t0, cond)
        return F.l1_loss(pred, batch["actions"])

    @torch.no_grad()
    def act(self, batch, steps=None):
        return self.inner.act_deterministic(batch)


def build_model(kind: str, **kw):
    if kind == "minivla":
        return MiniVLA(**kw)
    if kind == "bc_l1":
        return BCBaseline(**kw)
    if kind == "bc_proprio":                      # no vision / no language: sanity lower bound
        return BCBaseline(use_images=False, use_language=False, **kw)
    if kind == "bc_nolang":                       # vision but no instruction
        return BCBaseline(use_language=False, **kw)
    raise ValueError(f"unknown model kind: {kind}")


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
