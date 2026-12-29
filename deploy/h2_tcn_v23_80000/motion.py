"""Prepare one H2 GMT NPZ clip for Python or C++ sim2sim."""

from __future__ import annotations

import argparse
import struct
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np


MAGIC = b"RGMTREF1"


def quat_matrix(q: np.ndarray) -> np.ndarray:
  q = np.asarray(q, dtype=np.float64)
  q = q / np.linalg.norm(q, axis=-1, keepdims=True)
  w, x, y, z = np.moveaxis(q, -1, 0)
  return np.stack(
    (
      1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
      2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
      2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
    ),
    axis=-1,
  ).reshape(q.shape[:-1] + (3, 3))


def quat_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
  aw, ax, ay, az = np.moveaxis(a, -1, 0)
  bw, bx, by, bz = np.moveaxis(b, -1, 0)
  return np.stack(
    (
      aw * bw - ax * bx - ay * by - az * bz,
      aw * bx + ax * bw + ay * bz - az * by,
      aw * by - ax * bz + ay * bw + az * bx,
      aw * bz + ax * by - ay * bx + az * bw,
    ),
    axis=-1,
  )


def axis_angle(q: np.ndarray) -> np.ndarray:
  q = np.where(q[..., :1] < 0.0, -q, q)
  magnitude = np.linalg.norm(q[..., 1:], axis=-1)
  half_angle = np.arctan2(magnitude, q[..., 0])
  angle = 2.0 * half_angle
  denominator = np.where(
    np.abs(angle) > 1.0e-6,
    np.sin(half_angle) / np.where(angle == 0.0, 1.0, angle),
    0.5 - angle * angle / 48.0,
  )
  return q[..., 1:] / denominator[..., None]


@dataclass(frozen=True)
class Motion:
  name: str
  fps: float
  joint_names: tuple[str, ...]
  frames: np.ndarray

  @property
  def length(self) -> int:
    return self.frames.shape[0]

  def field(self, index: int, begin: int, size: int) -> np.ndarray:
    return self.frames[index, begin : begin + size]


def _foot_positions(
  motion_path: Path,
  clip: int,
  start: int,
  length: int,
  model_path: Path,
  q: np.ndarray,
  root_pos: np.ndarray,
  root_quat: np.ndarray,
  joint_names: tuple[str, ...],
) -> np.ndarray:
  cache = motion_path.with_name(motion_path.stem + ".foot_pos_b.npz")
  if cache.is_file():
    values = np.load(cache)["foot_pos_b"]
    return np.asarray(values[clip, start : start + length], dtype=np.float32)

  model = mujoco.MjModel.from_xml_path(str(model_path))
  data = mujoco.MjData(model)
  root_joint = model.joint("floating_base_joint").id
  root_qpos = int(model.jnt_qposadr[root_joint])
  qpos_ids = np.asarray(
    [model.jnt_qposadr[model.joint(name).id] for name in joint_names]
  )
  foot_site_ids = [
    mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{side}_foot")
    for side in ("left", "right")
  ]
  foot_body_ids = [
    model.body(f"{side}_ankle_pitch_link").id for side in ("left", "right")
  ]
  foot_offsets = np.asarray(((0.04, 0.0365, -0.05), (0.04, -0.0365, -0.05)))
  result = np.empty((length, 2, 3), dtype=np.float32)
  for frame in range(length):
    data.qpos[root_qpos : root_qpos + 3] = root_pos[frame]
    data.qpos[root_qpos + 3 : root_qpos + 7] = root_quat[frame]
    data.qpos[qpos_ids] = q[frame]
    mujoco.mj_kinematics(model, data)
    rotation = quat_matrix(root_quat[frame])
    for side, site_id in enumerate(foot_site_ids):
      if site_id >= 0:
        foot_world = data.site_xpos[site_id]
      else:
        foot_world = data.xpos[foot_body_ids[side]] + \
          data.xmat[foot_body_ids[side]].reshape(3, 3) @ foot_offsets[side]

      result[frame, side] = rotation.T @ (
        foot_world - root_pos[frame]
      )

  return result


def load_motion(
  motion_path: str | Path,
  model_path: str | Path,
  policy_joint_names: tuple[str, ...],
  clip: int = 0,
  start_time_s: float = 0.0,
  duration_s: float | None = None,
  ground_align: bool = True,
) -> Motion:
  path = Path(motion_path).expanduser().resolve()
  blob = np.load(path, allow_pickle=True)
  lengths = np.asarray(blob["lengths"], dtype=np.int64)
  if clip < 0 or clip >= len(lengths):
    raise ValueError(f"clip must be in [0, {len(lengths) - 1}], got {clip}")

  fps = float(blob["fps"]) if "fps" in blob else 50.0
  if not np.isclose(fps, 50.0):
    raise ValueError(f"TCN motion must be 50 Hz, got {fps}")

  source_length = int(lengths[clip])
  start = int(round(start_time_s * fps))
  if start_time_s < 0.0 or start >= source_length:
    raise ValueError(
      f"start_time_s must select a frame in [0, {source_length / fps:.3f})"
    )

  stop = source_length
  if duration_s is not None:
    if duration_s <= 0.0:
      raise ValueError("duration_s must be positive")

    stop = min(source_length, start + int(round(duration_s * fps)) + 1)

  length = stop - start
  if length < 2:
    raise ValueError("TCN motion segment must contain at least two frames")

  source_names = tuple(str(name) for name in blob["joint_names"].tolist())
  if set(source_names) != set(policy_joint_names):
    raise ValueError("Motion and policy joint names differ")

  reorder = [source_names.index(name) for name in policy_joint_names]
  q = np.asarray(blob["q"][clip, start:stop][:, reorder], dtype=np.float32)
  root_pos_raw = np.asarray(
    blob["root_pos"][clip, start:stop], dtype=np.float32
  )
  root_quat = np.asarray(
    blob["root_quat"][clip, start:stop], dtype=np.float32
  )
  lin_xy = np.asarray(blob["lin_xy_b"][clip, start:stop], dtype=np.float32)
  yaw_rate = np.asarray(blob["yaw_rate"][clip, start:stop], dtype=np.float32)
  dt = 1.0 / fps

  foot_b = _foot_positions(
    path, clip, start, length, Path(model_path), q, root_pos_raw, root_quat,
    policy_joint_names,
  )
  rotation = quat_matrix(root_quat)
  foot_world = root_pos_raw[:, None, :] + np.einsum(
    "tij,tsj->tsi", rotation, foot_b
  )
  ground = float(np.mean(np.quantile(foot_world[:, :, 2], 0.05, axis=0)))
  root_pos = root_pos_raw.copy()
  if ground_align:
    root_pos[:, 2] -= ground

  root_height = root_pos[:, 2]

  contacts = np.empty((length, 2), dtype=np.float32)
  thresholds = np.quantile(foot_world[:, :, 2], 0.05, axis=0) + 0.02
  raw_contacts = foot_world[:, :, 2] < thresholds
  for side in range(2):
    votes = np.convolve(
      raw_contacts[:, side].astype(np.float32), np.ones(5), mode="same"
    )
    contacts[:, side] = votes >= 3

  qdot = np.zeros_like(q)
  qdot[:-1] = (q[1:] - q[:-1]) / dt
  qdot[-1] = qdot[-2]
  velocity_world = np.zeros_like(root_pos)
  velocity_world[0] = (root_pos[1] - root_pos[0]) / dt
  velocity_world[1:-1] = (root_pos[2:] - root_pos[:-2]) / (2.0 * dt)
  velocity_world[-1] = (root_pos[-1] - root_pos[-2]) / dt
  root_lin_body = np.einsum("tji,tj->ti", rotation, velocity_world)
  delta = quat_multiply(
    root_quat[:-1] * np.array([1.0, -1.0, -1.0, -1.0]), root_quat[1:]
  )
  root_ang_body = np.zeros_like(root_pos)
  root_ang_body[:-1] = axis_angle(delta) / dt
  root_ang_body[-1] = root_ang_body[-2]
  gravity_body = np.einsum(
    "tji,j->ti", rotation, np.array([0.0, 0.0, -1.0])
  )
  yaw = np.arctan2(rotation[:, 1, 0], rotation[:, 0, 0])
  root_vz = np.gradient(root_height, dt, edge_order=1)
  height_delta = root_height - root_height[0]
  frames = np.concatenate(
    (
      q, root_pos, root_quat, root_lin_body, root_ang_body, gravity_body,
      qdot, lin_xy, yaw_rate[:, None], root_pos_raw[:, 2:3], yaw[:, None],
      root_height[:, None], height_delta[:, None], root_vz[:, None], contacts,
    ),
    axis=1,
  ).astype(np.float32)
  frame_dim = 2 * len(policy_joint_names) + 26
  if frames.shape != (length, frame_dim) or not np.isfinite(frames).all():
    raise ValueError(f"Prepared motion has invalid shape/data: {frames.shape}")

  names = blob["clip_names"].tolist() if "clip_names" in blob else []
  source_name = str(names[clip]) if names else f"clip_{clip}"
  name = f"{source_name}[{start / fps:.2f}s:{(stop - 1) / fps:.2f}s]"
  return Motion(name, fps, policy_joint_names, frames)


def save_binary(motion: Motion, output: str | Path) -> None:
  path = Path(output).expanduser().resolve()
  path.parent.mkdir(parents=True, exist_ok=True)
  name = motion.name.encode("utf-8")
  with path.open("wb") as stream:
    stream.write(struct.pack("<8sIIfI", MAGIC, 1, motion.length, motion.fps, len(name)))
    stream.write(name)
    stream.write(np.asarray(motion.frames, dtype="<f4").tobytes())


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("motion", type=Path)
  parser.add_argument("output", type=Path)
  parser.add_argument("--model", type=Path, required=True)
  parser.add_argument(
    "--onnx",
    type=Path,
    default=Path(__file__).with_name("policy.onnx"),
  )
  parser.add_argument("--clip", type=int, default=0)
  args = parser.parse_args()
  if __package__:
    from .runtime import H2Tcn80000OnnxPolicy
  else:
    from runtime import H2Tcn80000OnnxPolicy

  policy = H2Tcn80000OnnxPolicy(args.onnx)
  motion = load_motion(args.motion, args.model, policy.joint_names, args.clip)
  save_binary(motion, args.output)
  print(f"[motion] {motion.name}: {motion.length} frames -> {args.output.resolve()}")


if __name__ == "__main__":
  main()
