"""Scripted (IK) expert for ``stack_color_blocks``.

The expert is a waypoint state machine driven by the same 7-D action interface
the learned policies use, so the demonstrations are directly reusable as
behaviour-cloning targets:

    action = [dx, dy, dz, dRx, dRy, dRz, gripper]

Waypoints are defined in the robot base frame and converted to end-effector
deltas every tick.  A small amount of path jitter and per-step noise is added
for the "expert quality" ablation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np

from .env import StackBlocksEnv


class Phase(IntEnum):
    PREGRASP = 0
    DESCEND = 1
    CLOSE = 2
    LIFT = 3
    TRANSFER = 4
    PLACE = 5
    OPEN = 6
    RETREAT = 7
    DONE = 8


PHASE_NAMES = {p.value: p.name.lower() for p in Phase}


@dataclass
class ExpertCfg:
    grasp_height_offset: float = 0.001     # TCP z relative to block centre when grasping
    approach_clearance: float = 0.10       # pre-grasp height above the block
    lift_height: float = 0.13              # lift height above the table
    place_clearance: float = 0.09          # hover height above the target stack
    close_ticks: int = 5
    open_ticks: int = 6
    pos_speed: float = 0.65                # normalised delta per tick (max 1)
    noise_std: float = 0.0                 # action noise (expert-quality ablation)
    xy_jitter: float = 0.0                 # waypoint jitter (metres)
    seed: int = 0


class ScriptedExpert:
    """Deterministic pick-and-place expert with phase bookkeeping."""

    def __init__(self, env: StackBlocksEnv, cfg: ExpertCfg | None = None):
        self.env = env
        self.cfg = cfg or ExpertCfg()
        self.rng = np.random.default_rng(self.cfg.seed)

    # ---------------------------------------------------------------- helpers
    def _block_center(self, name: str) -> np.ndarray:
        return self.env._block_pose(name)[0]

    def _delta_action(self, target_pos: np.ndarray, grip: float) -> np.ndarray:
        env = self.env
        err = target_pos - env.ee_target[:3]
        step = err / env.cfg.action_pos_scale
        n = np.linalg.norm(step)
        if n > self.cfg.pos_speed:
            step = step / n * self.cfg.pos_speed
        # keep orientation at the top-down grasp quaternion
        from .env import quat_mul, quat_to_rotvec
        q_err = quat_mul(env.grasp_quat, np.array([
            -env.ee_target[3], -env.ee_target[4], -env.ee_target[5], env.ee_target[6]]))
        rot = quat_to_rotvec(q_err) / env.cfg.action_rot_scale
        rot = np.clip(rot, -0.6, 0.6)
        action = np.concatenate([step, rot, [grip]]).astype(np.float32)
        if self.cfg.noise_std > 0:
            action[:6] += self.rng.normal(0, self.cfg.noise_std, 6).astype(np.float32)
        return action

    # ------------------------------------------------------------------- main
    def run(self, target: str = "block_yellow", base: str = "block_orange",
            record_obs: bool = False, max_steps: int | None = None):
        env = self.env
        cfg = self.cfg
        th = env.cfg.scene.table_height
        size = env.cfg.scene.block_size
        max_steps = max_steps or env.cfg.max_steps

        tgt = self._block_center(target) + np.array([
            self.rng.uniform(-cfg.xy_jitter, cfg.xy_jitter),
            self.rng.uniform(-cfg.xy_jitter, cfg.xy_jitter), 0.0])
        base_p = self._block_center(base) + np.array([
            self.rng.uniform(-cfg.xy_jitter, cfg.xy_jitter),
            self.rng.uniform(-cfg.xy_jitter, cfg.xy_jitter), 0.0])

        pregrasp = np.array([tgt[0], tgt[1], th + size + cfg.approach_clearance])
        grasp = np.array([tgt[0], tgt[1], th + size + cfg.grasp_height_offset])
        lift = np.array([tgt[0], tgt[1], th + cfg.lift_height])
        hover = np.array([base_p[0], base_p[1], th + 3 * size + cfg.place_clearance])
        place = np.array([base_p[0], base_p[1], th + 3 * size + 0.002])

        phase = Phase.PREGRASP
        phase_tick = 0
        phase_log = []
        step = 0
        frames = []
        while phase != Phase.DONE and step < max_steps:
            e = env.ee_target[:3]
            grip = 0.0
            at = lambda p, tol=0.008: np.linalg.norm(e - p) < tol
            if phase == Phase.PREGRASP:
                a = self._delta_action(pregrasp, 1.0)
                if at(pregrasp, 0.012):
                    phase, phase_tick = Phase.DESCEND, 0
            elif phase == Phase.DESCEND:
                a = self._delta_action(grasp, 1.0)
                if at(grasp, 0.006):
                    phase, phase_tick = Phase.CLOSE, 0
            elif phase == Phase.CLOSE:
                a = np.zeros(7, np.float32)
                a[6] = -1.0
                if phase_tick >= cfg.close_ticks:
                    phase, phase_tick = Phase.LIFT, 0
            elif phase == Phase.LIFT:
                a = self._delta_action(lift, -1.0)
                if at(lift, 0.015):
                    phase, phase_tick = Phase.TRANSFER, 0
            elif phase == Phase.TRANSFER:
                a = self._delta_action(hover, -1.0)
                if at(hover, 0.015):
                    # re-localise the base block: it may have been nudged
                    base_now = self._block_center(base)
                    hover = np.array([base_now[0], base_now[1], th + 3 * size + cfg.place_clearance])
                    place = np.array([base_now[0], base_now[1], th + 3 * size + 0.002])
                    phase, phase_tick = Phase.PLACE, 0
            elif phase == Phase.PLACE:
                a = self._delta_action(place, -1.0)
                if at(place, 0.006):
                    phase, phase_tick = Phase.OPEN, 0
            elif phase == Phase.OPEN:
                a = self._delta_action(place, 1.0)
                if phase_tick >= cfg.open_ticks:
                    phase, phase_tick = Phase.RETREAT, 0
            elif phase == Phase.RETREAT:
                a = self._delta_action(place + np.array([0, 0, 0.10]), 1.0)
                if at(place + np.array([0, 0, 0.10]), 0.02) or phase_tick > 12:
                    phase = Phase.DONE
                a = a if phase != Phase.DONE else np.zeros(7, np.float32)
            obs, info = env.step(a, record=True)
            if record_obs:
                frames.append({k: v.copy() if hasattr(v, "copy") else v for k, v in obs.items()})
            phase_log.append(phase.value)
            phase_tick += 1
            step += 1

        # let the scene settle so the rubric can register the placement
        for _ in range(6):
            obs, info = env.step(np.zeros(7, np.float32), record=True)
            if record_obs:
                frames.append({k: v.copy() if hasattr(v, "copy") else v for k, v in obs.items()})
            phase_log.append(Phase.DONE.value)
            step += 1
        return {"frames": frames, "phases": phase_log, "steps": step}
