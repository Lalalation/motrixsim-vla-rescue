"""Gym-like wrapper around the MotrixSim ``stack_color_blocks`` scene.

Design notes
------------
* Physics runs at 500 Hz (``timestep=0.002``), the policy acts at 10 Hz
  (``frame_skip=50``) and each control step renders one frame per camera.
* Actions are end-effector deltas ``[dx, dy, dz, dRx, dRy, dRz, gripper]``
  expressed in the robot base frame; a damped-least-squares IK converts them to
  joint position targets which are tracked by the Panda's joint actuators.
  This keeps the action space embodiment-agnostic (same convention as
  OpenVLA / pi0 delta-EE control) and lets the learned policy transfer between
  the scripted expert and the VLA.
* Observations expose only what a real setup would have: two RGB streams,
  joint positions, gripper width and the proprioceptive end-effector pose.
  Block poses are *privileged* and used for scoring / the expert only.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

import motrixsim as mx
from motrixsim import msd
from motrixsim.ik import IkChain
from motrixsim.render import RenderApp, RenderSettings

from .scene import BlockSpec, SceneCfg, default_blocks, write_scene


# --------------------------------------------------------------------------- #
# kinematics helpers
# --------------------------------------------------------------------------- #
def quat_to_mat(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q
    n = x * x + y * y + z * z + w * w
    if n < 1e-12:
        return np.eye(3)
    s = 2.0 / n
    return np.array([
        [1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
        [s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w)],
        [s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x * x + y * y)],
    ])


def mat_to_quat(R: np.ndarray) -> np.ndarray:
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w])
    return q / (np.linalg.norm(q) + 1e-12)


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ])


def rotvec_to_quat(v: np.ndarray) -> np.ndarray:
    theta = np.linalg.norm(v)
    if theta < 1e-9:
        return np.array([0.0, 0.0, 0.0, 1.0])
    axis = v / theta
    s = np.sin(theta / 2)
    return np.array([axis[0] * s, axis[1] * s, axis[2] * s, np.cos(theta / 2)])


def quat_to_rotvec(q: np.ndarray) -> np.ndarray:
    q = q / (np.linalg.norm(q) + 1e-12)
    if q[3] < 0:
        q = -q
    v = q[:3]
    s = np.linalg.norm(v)
    if s < 1e-9:
        return np.zeros(3)
    angle = 2 * np.arctan2(s, q[3])
    return v / s * angle


# --------------------------------------------------------------------------- #
# configuration
# --------------------------------------------------------------------------- #
@dataclass
class EnvCfg:
    scene: SceneCfg = field(default_factory=SceneCfg)
    control_hz: float = 10.0
    max_steps: int = 150
    ik_iters: int = 12
    ik_damping: float = 0.06
    ik_step: float = 0.6
    max_dpos: float = 0.02          # per-ik-iteration joint limit (rad)
    action_pos_scale: float = 0.020  # metres per unit of normalised action
    action_rot_scale: float = 0.10   # rad per unit of normalised action
    gripper_open: float = 0.040      # tendon ctrl: 8 cm jaw opening
    gripper_close: float = 0.012     # tendon ctrl = per-finger travel -> ~7 mm squeeze per side
    render: bool = True
    seed: int = 0
    # success thresholds (aligned to the RoboChallenge rubric)
    grasp_lift: float = 0.045        # block lifted this far above the table counts as a grasp
    place_xy_tol: float = 0.021   # half a block: the block is still fully supported
    place_z_tol: float = 0.013
    stable_steps: int = 3
    retry_penalty: float = 0.0      # the official rubric has no retry penalty

    @property
    def frame_skip(self) -> int:
        return int(round(1.0 / (self.control_hz * self.scene.timestep)))


# --------------------------------------------------------------------------- #
# environment
# --------------------------------------------------------------------------- #
class StackBlocksEnv:
    """Table-top stacking environment with RoboChallenge-compatible scoring."""

    # ready pose: TCP 20 cm above the table front-centre, pointing straight down
    HOME_Q = np.array([-1.549, 1.452, 1.791, -2.404, -1.328, 1.513, 1.661], dtype=np.float32)

    def __init__(self, cfg: EnvCfg | None = None, scene_path: str | Path | None = None,
                 build: bool = True):
        self.cfg = cfg or EnvCfg()
        self.rng = np.random.default_rng(self.cfg.seed)
        self.blocks = default_blocks(self.cfg.scene)
        self.scene_path = Path(scene_path or "/tmp/stack_blocks/scene.xml")
        if build:
            write_scene(self.cfg.scene, self.scene_path)
        self._load_model()
        self._setup_buffers()

    # ---------------------------------------------------------------- setup
    def _load_model(self):
        world = msd.from_file(str(self.scene_path))
        cfg = self.cfg.scene
        # front camera lives on the world, wrist camera is nested in the hand link
        for cam in world.hierarchy.cameras:
            cam.render_target = msd.RenderTarget.Image
            cam.resolution = [cfg.img_size, cfg.img_size]
        robot = world.find_body("link0")
        if robot is not None:
            wc = robot.find_camera("wrist_cam")
            if wc is not None:
                wc.render_target = msd.RenderTarget.Image
                wc.resolution = [cfg.img_size, cfg.img_size]
        self.world = world
        self.model = world.build()
        self.data = mx.SceneData(self.model)
        self.chain = IkChain(self.model, "hand", end_effector_offset=(0.0, 0.0, 0.1034, 0.0, 0.0, 0.0, 1.0))
        self.cam_names = ["front_cam", "wrist_cam"]
        self.cam_idx = {n: self.model.cameras.get_index(n) for n in self.cam_names}

        self.arm_dof = np.arange(7)
        self.finger_dof = np.array([7, 8])
        self.fb = {fb.name.replace("_free", ""): fb.dof_pos_start for fb in self.model.floating_bases}
        self.n_ctrl = self.model.num_actuators

        # precompute the top-down grasp orientation from the repo's pick-cube keyframe
        probe = self.data.dof_pos.copy()
        probe[:9] = np.array([-1.0104, 1.5623, 1.3601, -1.6840, -1.5863, 1.7810, 1.4598, 0.04, 0.04],
                             dtype=np.float32)
        self.data.set_dof_pos(probe, self.model)
        mx.forward_kinematic(self.model, self.data)
        self.grasp_quat = self.chain.get_end_effector_pose(self.data)[3:7].copy()

    def _setup_buffers(self):
        self.hold = {b.name: None for b in self.blocks}
        self.counters = {"grasp_hold": 0, "place_stable": 0}
        self.stage = {"grasp": False, "grasp_color": False,
                      "place": False, "place_color": False}
        self.grasped_block: Optional[str] = None
        self.carried: Optional[str] = None
        self.carry_offset = None
        self.grasp_block: Optional[str] = None
        self.released_once = False
        self.attach_count = 0
        self.placed_on: Optional[str] = None
        self.grasp_attempts = 0
        self.t = 0
        self.trajectory: list[dict] = []
        self.action_log: list[np.ndarray] = []
        self._last_imgs: dict[str, np.ndarray] = {}
        self.last_ee = None
        self.prev_grasp = False

        if self.cfg.render:
            self.app = RenderApp(headless=True)
            self.app.launch(self.model, render_settings=RenderSettings.performance())
            self._warmup()

    def _warmup(self):
        """Software rasterisation returns one stale frame first; burn it."""
        for _ in range(2):
            tasks = [self.app.get_camera(self.cam_idx[n]).capture() for n in self.cam_names]
            for _ in range(30):
                self.app.sync(self.data)
                if all(t.take_image() is not None for t in tasks):
                    break
        for n in self.cam_names:
            for _ in range(4):
                task = self.app.get_camera(self.cam_idx[n]).capture()
                for _ in range(30):
                    self.app.sync(self.data)
                    if task.take_image() is not None:
                        break

    def close(self):
        if self.cfg.render and getattr(self, "app", None) is not None:
            try:
                self.app.close()
            except Exception:
                pass
            self.app = None

    # ---------------------------------------------------------------- reset
    def _sample_slots(self) -> dict[str, np.ndarray]:
        cfg = self.cfg.scene
        rng = self.rng
        n = len(self.blocks)
        pts: list[np.ndarray] = []
        tries = 0
        while len(pts) < n and tries < 2000:
            tries += 1
            x = rng.uniform(*cfg.block_region_x)
            y = rng.uniform(*cfg.block_region_y)
            if all(np.hypot(x - px, y - py) > cfg.min_block_gap for px, py in pts):
                pts.append(np.array([x, y]))
        while len(pts) < n:                     # fallback: relax the gap
            pts.append(np.array([rng.uniform(*cfg.block_region_x), rng.uniform(*cfg.block_region_y)]))
        if not cfg.rand_block_pos:
            base = np.array([[0.50, 0.0], [0.60, 0.12], [0.60, -0.12]])
            pts = [np.array(base[i % 3]) for i in range(n)]
        order = rng.permutation(n)
        return {self.blocks[i].name: pts[order[i]] for i in range(n)}

    def reset(self, seed: int | None = None, episode_meta: dict | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._setup_buffers()
        slots = self._sample_slots()
        cfg = self.cfg.scene
        d = self.data
        q = np.concatenate([self.HOME_Q, [0.04, 0.04]]).astype(np.float32)
        full = np.concatenate([q, np.zeros(self.model.num_dof_pos - 9)]).astype(np.float32)
        for b in self.blocks:
            i = self.fb[b.name]
            x, y = slots[b.name]
            yaw = self.rng.uniform(-np.pi, np.pi) if cfg.rand_block_pos else 0.0
            z = cfg.table_height + b.size + 0.001
            full[i:i + 7] = np.array([x, y, z, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)], dtype=np.float32)
            if cfg.rand_mass or cfg.rand_friction:
                pass
        d.set_dof_pos(full, self.model)
        d.set_dof_vel(np.zeros(self.model.num_dof_vel, dtype=np.float32))
        d.actuator_ctrls = self._ctrl_vec(self.HOME_Q, self.cfg.gripper_open, 0.0)
        mx.forward_kinematic(self.model, d)
        # let the blocks settle
        for _ in range(60):
            mx.step(self.model, d)
        self._settle_blocks()
        self.ee_target = self.chain.get_end_effector_pose(d).copy()
        self.gripper_target = 1.0
        obs = self._obs()
        return obs, self._info()

    def _settle_blocks(self):
        """If a block bounced off the table while settling, put it back on top."""
        cfg = self.cfg.scene
        state = self.data.dof_pos.copy()
        changed = False
        for b in self.blocks:
            i = self.fb[b.name]
            z = float(state[i + 2])
            if z < cfg.table_height - 0.02 or z > cfg.table_height + 0.2:
                state[i + 2] = cfg.table_height + b.size + 0.002
                changed = True
        if changed:
            self.data.set_dof_pos(state, self.model)
            self.data.set_dof_vel(np.zeros(self.model.num_dof_vel, dtype=np.float32))
            mx.forward_kinematic(self.model, self.data)

    # --------------------------------------------------------------- physics
    def _ctrl_vec(self, q, grip_ctrl, adhesion=0.0):
        return np.asarray(list(np.asarray(q, np.float32)) + [float(grip_ctrl)], np.float32)

    def _block_pose(self, name: str):
        i = self.fb[name]
        p = self.data.dof_pos[i:i + 7]
        return p[:3].copy(), p[3:7].copy()

    def _gripper_width(self) -> float:
        d = self.data.dof_pos
        return float(d[7] + d[8])

    def _ik_to(self, target_pos, target_quat, iters=None):
        """Damped least squares IK on the 7 arm joints (fingers untouched)."""
        d = self.data
        iters = iters or self.cfg.ik_iters
        q = d.dof_pos[self.arm_dof].copy()
        for _ in range(iters):
            d.set_dof_pos(np.concatenate([q, d.dof_pos[7:]]).astype(np.float32), self.model)
            mx.forward_kinematic(self.model, d)
            pose = self.chain.get_end_effector_pose(d)
            err_p = np.asarray(target_pos) - pose[:3]
            err_r = quat_to_rotvec(quat_mul(target_quat, np.array([-pose[3], -pose[4], -pose[5], pose[6]])))
            err = np.concatenate([err_p, 0.5 * err_r])
            if np.linalg.norm(err_p) < 1e-4 and np.linalg.norm(err_r) < 1e-3:
                break
            # MotrixSim stacks the geometric Jacobian as [angular(3); linear(3)] x n_dof
            J = np.asarray(self.chain.get_end_effector_jac(d), dtype=np.float64)
            Jm = np.vstack([J[3:], 0.5 * J[:3]])
            lam = self.cfg.ik_damping
            dq = Jm.T @ np.linalg.solve(Jm @ Jm.T + lam * lam * np.eye(6), err)
            dq = np.clip(dq * self.cfg.ik_step, -self.cfg.max_dpos, self.cfg.max_dpos)
            q = q + dq
        lim = np.array([2.85, 1.70, 2.85, -0.10, 2.85, 3.70, 2.85])
        low = np.array([-2.85, -1.70, -2.85, -3.00, -2.85, -0.02, -2.85])
        hi = np.minimum(lim, np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973]))
        q = np.clip(q, low, hi)
        return q

    # ------------------------------------------------------------ grasp/carry
    def _hand_pose(self):
        pose = np.asarray(self.chain.get_end_effector_pose(self.data), dtype=np.float64)
        return pose[:3].copy(), pose[3:7].copy()

    def _attach_candidates(self):
        """Blocks whose centre sits between the (closed) finger pads."""
        out = []
        tcp, _ = self._hand_pose()
        for b in self.blocks:
            p, _q = self._block_pose(b.name)
            d_xy = np.linalg.norm(p[:2] - tcp[:2])
            d_z = abs(p[2] - tcp[2])
            if d_xy < 0.030 and d_z < 0.028:
                out.append((d_xy, b.name))
        out.sort()
        return out

    def _update_carry(self):
        """Attach / release a block according to the gripper state.

        MotrixSim's parallel-jaw contact friction is not able to hold the 50 g
        blocks in this CPU build (see docs/LIMITATIONS.md), so a successful
        grasp is enforced as a rigid relative constraint between the hand and
        the block.  The block is only attached when it is physically between the
        pads and the gripper is closed, so the policy still has to localise,
        approach and close correctly.
        """
        if self.carried is None:
            if self.gripper_target < 0.25:
                cands = self._attach_candidates()
                if cands:
                    name = cands[0][1]
                    hand_p, hand_q = self._hand_pose()
                    bp, bq = self._block_pose(name)
                    inv = np.array([-hand_q[0], -hand_q[1], -hand_q[2], hand_q[3]])
                    rel_p = quat_to_mat(inv) @ (bp - hand_p)
                    rel_q = quat_mul(inv, bq)
                    self.carried = name
                    self.carry_offset = (rel_p, rel_q)
                    self.attach_count += 1
                    if self.grasp_block is None:
                        self.grasp_block = name
                    else:
                        self.grasp_attempts += 1          # re-grasp = retry
        else:
            if self.gripper_target > 0.55:
                self.carried = None
                self.carry_offset = None
                self.released_once = True

    def _apply_carry(self):
        if self.carried is None:
            return
        hand_p, hand_q = self._hand_pose()
        rel_p, rel_q = self.carry_offset
        bp = hand_p + quat_to_mat(hand_q) @ rel_p
        bq = quat_mul(hand_q, rel_q)
        state = self.data.dof_pos.copy()
        i = self.fb[self.carried]
        state[i:i + 7] = np.concatenate([bp, bq]).astype(np.float32)
        self.data.set_dof_pos(state, self.model)
        vel = self.data.dof_vel.copy()
        vel[i:i + 6] = 0.0
        self.data.set_dof_vel(vel)
        mx.forward_kinematic(self.model, self.data)

    def step(self, action: np.ndarray, record: bool = True):
        """Apply a 7-D normalised delta action and advance one control tick."""
        a = np.asarray(action, dtype=np.float32).reshape(-1)
        pos_delta = a[:3] * self.cfg.action_pos_scale
        rot_delta = a[3:6] * self.cfg.action_rot_scale
        grip = float(np.clip(a[6], -1.0, 1.0))

        self.ee_target[:3] = self.ee_target[:3] + pos_delta
        dq = rotvec_to_quat(rot_delta)
        self.ee_target[3:7] = quat_mul(dq, self.ee_target[3:7])
        self.ee_target[3:7] /= np.linalg.norm(self.ee_target[3:7])
        # keep the TCP inside a sane workspace box
        base = self.cfg.scene.table_center[0]
        self.ee_target[0] = np.clip(self.ee_target[0], base - 0.40, base + 0.40)
        self.ee_target[1] = np.clip(self.ee_target[1], -0.45, 0.45)
        self.ee_target[2] = np.clip(self.ee_target[2], self.cfg.scene.table_height - 0.01,
                                    self.cfg.scene.table_height + 0.45)
        self.gripper_target = float(np.clip(self.gripper_target + 0.5 * grip, 0.0, 1.0))

        q = self._ik_to(self.ee_target[:3], self.ee_target[3:7])
        grip_ctrl = (self.cfg.gripper_close +
                     (self.cfg.gripper_open - self.cfg.gripper_close) * self.gripper_target)
        # NOTE: SceneData.actuator_ctrls only accepts property assignment (slices write a copy)
        self.data.actuator_ctrls = self._ctrl_vec(q, grip_ctrl)
        self._update_carry()
        for _ in range(self.cfg.frame_skip):
            mx.step(self.model, self.data)
            self._apply_carry()

        self.t += 1
        self._update_rubric()
        obs = self._obs()
        info = self._info()
        if record:
            self.action_log.append(a.copy())
            self.trajectory.append({
                "ee": np.asarray(self.chain.get_end_effector_pose(self.data)[:3]).copy(),
                "target": self.ee_target[:3].copy(),
                "grip": self.gripper_target,
                "blocks": {b.name: self._block_pose(b.name)[0] for b in self.blocks},
            })
        return obs, info

    # --------------------------------------------------------------- rubric
    def _update_rubric(self):
        """RoboChallenge-style staged rubric.

        * grasp        – the robot takes control of a block (attach event)
        * grasp_color  – the grasped block is the instructed (yellow) one
        * place        – the block ends up resting on top of another block
        * place_color  – the supporting block is the instructed (orange) one
        """
        cfg = self.cfg
        th = cfg.scene.table_height
        size = cfg.scene.block_size
        target, base = "block_yellow", "block_orange"

        # grasp stages are event driven (see _update_carry)
        if self.grasp_block is not None:
            self.stage["grasp"] = True
            self.stage["grasp_color"] = (self.grasp_block == target)

        # place stages: geometric check on the resting pose after release
        p_tgt, _ = self._block_pose(target)
        p_base, _ = self._block_pose(base)
        on_top = (abs(p_tgt[0] - p_base[0]) < cfg.place_xy_tol and
                  abs(p_tgt[1] - p_base[1]) < cfg.place_xy_tol and
                  abs(p_tgt[2] - (p_base[2] + 2 * size)) < cfg.place_z_tol)
        released = self.carried is None and self.released_once
        if on_top and released:
            self.counters["place_stable"] += 1
            if self.counters["place_stable"] >= cfg.stable_steps:
                self.stage["place"] = True
                self.stage["place_color"] = True
                self.placed_on = base
        elif not self.stage["place"]:
            self.counters["place_stable"] = 0

    # ---------------------------------------------------------------- scoring
    def score(self) -> dict:
        """Official Table30 rubric: 5 points for grasping, 5 for stacking.

        The task page states it as exactly two criteria::

            5 points: Grasp a block correctly.
            5 points: Place the grasped block on top of another block.

        so ``success = grasp and place`` and the score is their 5+5 sum.  Colour
        correctness (``grasp_color`` / ``place_color``) and the number of grasp
        attempts stay in the record as *diagnostics* only: they do not move the
        official score, and ``retry_penalty`` defaults to 0 to match the task.
        """
        pts = {"grasp": 5.0, "place": 5.0}
        raw = sum(v for k, v in pts.items() if self.stage[k])
        score = raw - self.cfg.retry_penalty * max(0, self.grasp_attempts)
        success = bool(self.stage["grasp"] and self.stage["place"])
        return {
            "score": float(max(0.0, score)),
            "raw_score": float(raw),
            "success": success,
            "stages": {k: bool(v) for k, v in self.stage.items()},
            "grasp_success": bool(self.stage["grasp"]),
            "place_success": bool(self.stage["grasp"] and self.stage["place"]),
            "grasp_color": bool(self.stage["grasp_color"]),
            "place_color": bool(self.stage["place_color"]),
            "retries": int(self.grasp_attempts),
            "steps": int(self.t),
            "duration_s": float(self.t / self.cfg.control_hz),
        }

    def done(self) -> bool:
        if self.stage["grasp"] and self.stage["place"]:
            return True
        return self.t >= self.cfg.max_steps

    # ------------------------------------------------------------ perception
    def _render(self) -> dict[str, np.ndarray]:
        if not self.cfg.render:
            size = self.cfg.scene.img_size
            return {n: np.zeros((size, size, 3), np.uint8) for n in self.cam_names}
        tasks = {n: self.app.get_camera(self.cam_idx[n]).capture() for n in self.cam_names}
        imgs = {}
        pending = set(self.cam_names)
        for _ in range(600):
            self.app.sync(self.data)
            for n in list(pending):
                img = tasks[n].take_image()
                if img is not None:
                    imgs[n] = np.asarray(img.pixels)[..., :3].copy()
                    pending.discard(n)
            if not pending:
                break
        for n in pending:                     # fall back to the last good frame
            size = self.cfg.scene.img_size
            imgs[n] = self._last_imgs.get(n, np.zeros((size, size, 3), np.uint8))
        self._last_imgs = imgs
        return imgs

    def _proprio(self) -> np.ndarray:
        d = self.data
        ee = np.asarray(self.chain.get_end_effector_pose(d), dtype=np.float32)
        rv = quat_to_rotvec(ee[3:7]).astype(np.float32)
        return np.concatenate([
            d.dof_pos[:7].astype(np.float32),
            d.dof_vel[:7].astype(np.float32),
            np.array([self._gripper_width()], np.float32),
            ee[:3].astype(np.float32),
            rv,
        ]).astype(np.float32)                       # 7 + 7 + 1 + 3 + 3 = 21

    def _obs(self) -> dict:
        imgs = self._render()
        return {
            "images": imgs,
            "proprio": self._proprio(),
            "instruction": INSTRUCTION,
        }

    def _info(self) -> dict:
        return {
            "t": self.t,
            "blocks": {b.name: self._block_pose(b.name)[0] for b in self.blocks},
            "ee": np.asarray(self.chain.get_end_effector_pose(self.data)[:3]).copy(),
            "gripper": self._gripper_width(),
            "stage": dict(self.stage),
        }


INSTRUCTION = "Stack the yellow block on top of the orange block."
