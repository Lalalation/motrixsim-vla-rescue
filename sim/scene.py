"""MotrixSim scene builder for the ``stack_color_blocks`` task.

The scene is aligned with RoboChallenge Table30 "Stack color blocks":
a table-top manipulation scene where the robot must stack the *yellow*
block on top of the *orange* block, with one distractor block on the table.

The robot is the Franka Emika Panda shipped with the MotrixSim repository
(``examples/assets/franka_emika_panda``).  The MJCF is patched at build time so
that the arm sits on a pedestal at table height and a wrist camera is attached
to the hand.  Colours / block count / table geometry are configurable so that
the generalisation experiments reuse the same code path.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ASSET_DIR = Path(__file__).resolve().parent.parent / "assets" / "franka_emika_panda"

# RoboChallenge colour palette (linear sRGB 0-1), named as in the official instruction.
COLORS = {
    "yellow": (0.95, 0.78, 0.10),
    "orange": (0.93, 0.45, 0.10),
    "blue": (0.15, 0.35, 0.85),
    "green": (0.15, 0.65, 0.30),
    "red": (0.85, 0.13, 0.13),
    "purple": (0.55, 0.25, 0.80),
}


@dataclass
class SceneCfg:
    """Geometry / physics of the table-top scene (metres, radians)."""

    table_height: float = 0.40
    table_center: tuple = (0.55, 0.0)
    table_size: tuple = (0.42, 0.50)          # half extents x, y
    table_thickness: float = 0.04
    block_size: float = 0.021                 # half extent -> 4.2 cm cube
    block_mass: float = 0.05
    block_friction: float = 2.0
    timestep: float = 0.002
    # region of the table top where blocks may be dropped (robot frame)
    block_region_x: tuple = (0.34, 0.70)
    block_region_y: tuple = (-0.22, 0.22)
    min_block_gap: float = 0.10
    # cameras
    img_size: int = 128
    front_cam_pos: tuple = (1.30, 0.10, 0.86)
    front_cam_lookat: tuple = (0.46, 0.0, 0.50)
    wrist_cam_pos: tuple = (0.085, 0.0, 0.045)    # in hand frame
    wrist_cam_lookat: tuple = (0.0, 0.0, 0.115)   # hand frame, i.e. the fingertip TCP
    wrist_cam_fovy: float = 78.0
    front_cam_fovy: float = 50.0
    block_solref: str = "0.004 1"
    gripper_gain: float = 100.0
    pad_scale: tuple = (1.0, 1.0)   # (thickness, height) multiplier of the Panda fingertip pads
    n_distractors: int = 1
    extra_colors: tuple = ("blue",)
    # domain randomisation switches
    rand_block_pos: bool = True
    rand_table_color: bool = False
    rand_light: bool = False
    rand_cam: bool = False
    rand_mass: bool = False
    rand_friction: bool = False


@dataclass
class BlockSpec:
    name: str
    color: str
    size: float
    mass: float
    friction: float


def rgba(color: str, alpha: float = 1.0) -> tuple:
    r, g, b = COLORS[color]
    return (r, g, b, alpha)


def _rgba_str(color: str, alpha: float = 1.0) -> str:
    r, g, b = COLORS[color]
    return f"{r:.3f} {g:.3f} {b:.3f} {alpha:.3f}"


def _patched_panda_xml(cfg: SceneCfg) -> str:
    """Return the repository Panda model, mounted at table height, with a wrist camera."""
    src = (ASSET_DIR / "panda.xml").read_text()

    # parent scene owns <option>/<visual>; drop the robot's own copies to avoid conflicts
    src = re.sub(r"<option[^>]*/>", "", src)
    src = re.sub(r"<visual>.*?</visual>", "", src, flags=re.S)

    mount = f'<body name="link0" childclass="panda" pos="0 0 {cfg.table_height}">'
    assert '<body name="link0" childclass="panda">' in src
    src = src.replace('<body name="link0" childclass="panda">', mount)

    wrist_cam = (
        f'\n                      <camera name="wrist_cam" '
        f'pos="{cfg.wrist_cam_pos[0]} {cfg.wrist_cam_pos[1]} {cfg.wrist_cam_pos[2]}" '
        f'xyaxes="{_cam_xyaxes(cfg.wrist_cam_pos, cfg.wrist_cam_lookat)}" '
        f'fovy="{cfg.wrist_cam_fovy}"/>'
    )
    marker = '<geom mesh="hand_c" class="collision"/>'
    assert marker in src
    src = src.replace(marker, marker + wrist_cam, 1)

    # Stiffen the gripper tendon servo: the stock gain gives only ~1 N of squeeze,
    # which cannot hold a 50 g block against contact slip.
    g = cfg.gripper_gain
    src = re.sub(
        r'<general class="panda" name="actuator8"[^/]*/>',
        (f'<general class="panda" name="actuator8" tendon="split" forcerange="-300 300" '
         f'ctrlrange="0 0.04" gainprm="{g:.0f} 0 0" biasprm="0 -{g:.0f} -20"/>'),
        src, flags=re.S)
    # Replace the stock fingertip pads with a single, explicitly sized finger pad.
    # (The stock nested-class pads do not report reliable contact against the blocks
    #  in this MotrixSim build, which makes grasping impossible.)
    pad_ty, pad_tz = cfg.pad_scale
    pad = ('<geom name="finger_pad_{i}" type="box" size="0.009 {sy:.5f} {sz:.5f}"'
           ' pos="0 0.016 0.0445" friction="2.0 0.05 0.001" solref="0.005 1" solimp="0.9 0.97 0.001"/>')
    src = re.sub(r'\s*<geom class="fingertip_pad_collision_\d"/>', '', src)
    parts = src.split('<geom mesh="finger_0" class="collision"/>')
    assert len(parts) == 3, f"expected 2 finger collision geoms, got {len(parts) - 1}"
    src = (parts[0] + pad.format(i=0, sy=0.006 * pad_ty, sz=0.009 * pad_tz) + parts[1]
           + pad.format(i=1, sy=0.006 * pad_ty, sz=0.009 * pad_tz) + parts[2])
    return src


def _cam_xyaxes(pos, lookat) -> str:
    """MJCF ``xyaxes`` for a camera at ``pos`` looking at ``lookat`` (world frame)."""
    pos = np.asarray(pos, dtype=float)
    lookat = np.asarray(lookat, dtype=float)
    z = pos - lookat
    z /= np.linalg.norm(z) + 1e-9
    up = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(up, z)) > 0.98:
        up = np.array([0.0, 1.0, 0.0])
    x = np.cross(up, z)
    x /= np.linalg.norm(x) + 1e-9
    y = np.cross(z, x)
    return " ".join(f"{v:.6f}" for v in np.concatenate([x, y]))


def build_scene_xml(cfg: SceneCfg, blocks: list[BlockSpec], rng: np.random.Generator | None = None) -> str:
    """Compose the scene MJCF (includes the patched Panda model)."""
    rng = rng or np.random.default_rng(0)

    table_rgba = "0.44 0.46 0.50 1"
    if cfg.rand_table_color:
        c = rng.uniform(0.42, 0.75, 3)
        table_rgba = f"{c[0]:.3f} {c[1]:.3f} {c[2]:.3f} 1"

    lx, ly = (0.4, -0.2) if not cfg.rand_light else tuple(rng.uniform(-1.0, 1.0, 2))
    li = 1.0 if not cfg.rand_light else float(rng.uniform(0.55, 1.4))

    block_xml = []
    for i, b in enumerate(blocks):
        x = cfg.table_center[0] + 0.05 * i
        block_xml.append(
            f"""
    <body name="{b.name}" pos="{x:.3f} 0 {cfg.table_height + b.size + 0.001:.4f}">
      <freejoint name="{b.name}_free"/>
      <geom name="{b.name}_geom" type="box" size="{b.size:.4f} {b.size:.4f} {b.size:.4f}"
            mass="{b.mass:.4f}" rgba="{_rgba_str(b.color)}"
            friction="{b.friction:.2f} 0.05 0.001" solref="{cfg.block_solref}" solimp="0.95 0.99 0.001"
            condim="4" contype="1" conaffinity="1"/>
    </body>"""
        )

    cam_pos, cam_look = cfg.front_cam_pos, cfg.front_cam_lookat
    if cfg.rand_cam:
        cam_pos = tuple(np.asarray(cam_pos) + rng.uniform(-0.12, 0.12, 3) * np.array([1, 1, 0.5]))
        cam_look = tuple(np.asarray(cam_look) + rng.uniform(-0.04, 0.04, 3))

    return f"""<mujoco model="stack_color_blocks">
  <include file="panda_mounted.xml"/>
  <option timestep="{cfg.timestep}" integrator="implicitfast" gravity="0 0 -9.81"
          cone="elliptic" impratio="10" iterations="60" ls_iterations="20"/>
  <visual>
    <global offwidth="{cfg.img_size}" offheight="{cfg.img_size}" elevation="-18" azimuth="140"/>
    <quality shadowsize="1024" offsamples="2"/>
    <headlight diffuse="0.45 0.45 0.45" ambient="0.30 0.30 0.30" specular="0.1 0.1 0.1"/>
    <map znear="0.01" zfar="10" fogstart="1.5" fogend="6"/>
  </visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.62 0.64 0.68" rgb2="0.50 0.52 0.56"
             width="256" height="256" mark="edge" markrgb="0.55 0.55 0.58"/>
    <material name="table_mat" texture="grid" texrepeat="5 5" texuniform="true" rgba="{table_rgba}"/>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.30 0.38 0.50" rgb2="0.74 0.78 0.84"
             width="256" height="256"/>
  </asset>
  <worldbody>
    <light name="key" directional="true" pos="{lx:.2f} {ly:.2f} 2.2" dir="0 0 -1"
           diffuse="{li:.2f} {li:.2f} {li:.2f}" castshadow="true"/>
    <light name="fill" directional="true" pos="-1.5 1.2 1.5" dir="0.4 -0.35 -0.85"
           diffuse="0.40 0.40 0.44" castshadow="false"/>
    <geom name="floor" type="plane" size="3 3 0.1" rgba="0.30 0.32 0.35 1" friction="1.0 0.05 0.001"/>
    <body name="table" pos="{cfg.table_center[0]} {cfg.table_center[1]} {cfg.table_height - cfg.table_thickness/2}">
      <geom name="table_top" type="box" size="{cfg.table_size[0]} {cfg.table_size[1]} {cfg.table_thickness/2}"
            material="table_mat" friction="1.0 0.05 0.001" contype="1" conaffinity="1"/>
    </body>
    <body name="pedestal" pos="0 0 {(cfg.table_height - 0.32)/2}">
      <geom name="pedestal_geom" type="box" size="0.13 0.16 {(cfg.table_height-0.32)/2}"
            rgba="0.30 0.32 0.35 1" friction="1.0 0.05 0.001"/>
    </body>
    <camera name="front_cam" pos="{cam_pos[0]} {cam_pos[1]} {cam_pos[2]}"
            xyaxes="{_cam_xyaxes(cam_pos, cam_look)}" fovy="{cfg.front_cam_fovy}"/>
{''.join(block_xml)}
  </worldbody>
</mujoco>"""


def default_blocks(cfg: SceneCfg) -> list[BlockSpec]:
    """Yellow (target), orange (base) and distractors."""
    specs = [
        BlockSpec("block_yellow", "yellow", cfg.block_size, cfg.block_mass, cfg.block_friction),
        BlockSpec("block_orange", "orange", cfg.block_size, cfg.block_mass, cfg.block_friction),
    ]
    for i in range(cfg.n_distractors):
        c = cfg.extra_colors[i % len(cfg.extra_colors)]
        specs.append(BlockSpec(f"block_{c}", c, cfg.block_size, cfg.block_mass, cfg.block_friction))
    return specs


def write_scene(cfg: SceneCfg, out_path: str | Path, blocks: list[BlockSpec] | None = None,
                rng: np.random.Generator | None = None) -> Path:
    """Write ``scene.xml`` + ``panda_mounted.xml`` into one directory."""
    blocks = blocks or default_blocks(cfg)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    (out_path.parent / "panda_mounted.xml").write_text(_patched_panda_xml(cfg))
    out_path.write_text(build_scene_xml(cfg, blocks, rng))
    # mesh assets must resolve relative to the scene file
    link = out_path.parent / "assets"
    if not link.exists():
        os.symlink(ASSET_DIR / "assets", link, target_is_directory=True)
    return out_path
