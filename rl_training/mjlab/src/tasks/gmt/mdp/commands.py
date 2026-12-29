"""Stream GMR clips as an external command (not baked into the policy)."""

from __future__ import annotations

import copy
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import mujoco
import numpy as np
import torch

from mjlab.entity import Entity
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.utils.lab_api.math import (
  axis_angle_from_quat,
  quat_apply,
  quat_apply_inverse,
  quat_conjugate,
  quat_from_euler_xyz,
  quat_mul,
  wrap_to_pi,
)

_FOOT_SITES = ("left_foot", "right_foot")
_HAND_SITES = ("left_palm", "right_palm")
_ADAPTIVE_ERROR_TERMS = (
  "joint",
  "lin_xy",
  "yaw_rate",
  "heading",
  "height",
  "contact",
)

# Default min budgets for rare / high-dynamic families. Remaining mass is shared
# by the other families proportional to sqrt(N_f).
_DEFAULT_FAMILY_FLOORS = {
  "jump": 0.08,
  "squat": 0.08,
  "back": 0.06,
  "jog": 0.08,
  "dance": 0.05,
}


def _sha256(path: Path) -> str:
  digest = hashlib.sha256()
  with path.open("rb") as stream:
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
      digest.update(chunk)

  return digest.hexdigest()


def weighted_normalized_error(
  errors: tuple[torch.Tensor, ...],
  scales: tuple[float, ...],
  weights: tuple[float, ...],
  max_normalized_error: float = 3.0,
) -> torch.Tensor:
  """Combine heterogeneous tracking errors into one bounded difficulty."""
  if not errors or len(errors) != len(scales) or len(errors) != len(weights):
    raise ValueError(
      "errors, scales, and weights must be non-empty and have equal lengths"
    )

  if any(error.shape != errors[0].shape for error in errors):
    raise ValueError("All adaptive error tensors must have the same shape")

  if any(scale <= 0.0 for scale in scales):
    raise ValueError("Adaptive error scales must be positive")

  if any(weight < 0.0 for weight in weights) or sum(weights) <= 0.0:
    raise ValueError("Adaptive error weights must be non-negative with positive sum")

  if max_normalized_error <= 0.0:
    raise ValueError("max_normalized_error must be positive")

  combined = torch.zeros_like(errors[0])
  for error, scale, weight in zip(errors, scales, weights, strict=True):
    normalized = torch.clamp(
      torch.abs(error) / float(scale), max=max_normalized_error
    )
    combined = combined + float(weight) * normalized

  return combined / float(sum(weights))


def rotate_planar(vector: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
  """Rotate batched XY vectors by batched yaw angles."""
  cosine = torch.cos(yaw)
  sine = torch.sin(yaw)
  return torch.stack(
    (
      cosine * vector[..., 0] - sine * vector[..., 1],
      sine * vector[..., 0] + cosine * vector[..., 1],
    ),
    dim=-1,
  )


def advance_planar_loop_transform(
  translation: torch.Tensor,
  yaw_offset: torch.Tensor,
  start_xy: torch.Tensor,
  end_xy: torch.Tensor,
  start_yaw: torch.Tensor,
  end_yaw: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Advance an SE(2) loop transform without moving the reference at the seam."""
  end_world = rotate_planar(end_xy, yaw_offset) + translation
  yaw_delta = torch.atan2(
    torch.sin(end_yaw - start_yaw), torch.cos(end_yaw - start_yaw)
  )
  next_yaw = yaw_offset + yaw_delta
  next_yaw = torch.atan2(torch.sin(next_yaw), torch.cos(next_yaw))
  next_translation = end_world - rotate_planar(start_xy, next_yaw)
  return next_translation, next_yaw

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.viewer.debug_visualizer import DebugVisualizer


@dataclass(kw_only=True)
class GmtMotionCommandCfg(CommandTermCfg):
  entity_name: str = "robot"
  motion_npz: str = ""
  # Optional ordered subset used by the policy/reference. This keeps passive
  # plant joints out of the motion pack.
  # Empty preserves the historical all-joints behavior.
  joint_names: tuple[str, ...] = ()
  # Optional audited qdot/foot-velocity cache. Empty preserves the historical
  # derivative path, so existing tasks retain their original meaning.
  reference_dynamics_cache: str = ""
  max_dq: float = 0.12
  # Absolute future frames (50 Hz): 0.1s / 0.2s / 0.4s ahead.
  future_frames: tuple[int, ...] = (5, 10, 20)
  # Softmax(-difficulty / tau): smaller tau -> easier clips more often.
  sample_temperature: float = 0.08
  # Mix uniform samples so hard clips never vanish.
  hard_mix: float = 0.25
  resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)
  # Play helpers: pin start, loop with continuous planar root/joints, draw ghost.
  start_from_zero: bool = False
  random_start_fraction: float = 0.4
  loop_clip: bool = False
  ghost_y_offset: float = 1.2
  ghost_color: tuple[float, float, float, float] = (0.65, 0.25, 1.0, 0.35)
  # Failure rewind (v0.12): on non-timeout termination, keep clip and step back.
  rewind_prob: float = 0.0
  rewind_frames: int = 50
  # Stop-reference augmentation. A selected frame becomes the final reference
  # and is held with zero reference velocity before the episode times out.
  freeze_frame_prob: float = 0.0
  freeze_hold_time_range_s: tuple[float, float] = (1.0, 3.0)
  tail_hold_time_range_s: tuple[float, float] = (0.0, 0.0)
  tail_hold_requires_still_frame: bool = False
  freeze_max_joint_speed_rad_s: float = 1.0
  freeze_max_root_speed_m_s: float = 0.20
  freeze_max_yaw_rate_rad_s: float = 0.30
  # SONIC-style failure-rate sampling over fixed temporal bins.
  failure_adaptive_sampling: bool = False
  failure_bin_size: int = 50
  failure_uniform_mix: float = 0.1
  failure_pre_window_frames: int = 100
  # Optional recovery plateau for the failure/push curricula.  The effective
  # curriculum iteration is held at ``hold_start`` until ``hold_end``, then
  # advances linearly to the original 100k endpoint at ``full_iteration``.
  contact_adapt_recovery_hold_start_iteration: int = 0
  contact_adapt_recovery_hold_end_iteration: int = 0
  contact_adapt_recovery_full_iteration: int = 0
  # Mid-episode reference handoff. Robot state and observation/action histories
  # stay continuous while the streamed reference changes.
  handoff_prob: float = 0.0
  handoff_start_prob: float | None = None
  handoff_curriculum_full_scale_step: int = 0
  handoff_time_range_s: tuple[float, float] = (0.5, 3.0)
  handoff_candidate_count: int = 12
  handoff_difficulty_probs: tuple[float, float, float] = (0.4, 0.4, 0.2)
  handoff_start_difficulty_probs: tuple[float, float, float] | None = None
  reset_joint_velocity_from_reference: bool = True
  reset_joint_position_noise_rad: float = 0.0
  reset_joint_velocity_noise_rad_s: float = 0.0
  reset_root_position_noise_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
  reset_root_rpy_noise_rad: tuple[float, float, float] = (0.0, 0.0, 0.0)
  # Optional measured orientation offsets relative to the reference pose.
  # One row is sampled per reset before the small continuous jitter above.
  reset_root_rpy_empirical_offsets_rad: tuple[
    tuple[float, float, float], ...
  ] = ()
  reset_root_rpy_empirical_probability: float = 1.0
  reset_root_linear_velocity_noise_m_s: tuple[float, float, float] = (
    0.0, 0.0, 0.0
  )
  reset_root_angular_velocity_noise_rad_s: tuple[float, float, float] = (
    0.0, 0.0, 0.0
  )
  disturbance_curriculum_start_scale: float = 1.0
  disturbance_curriculum_start_step: int = 0
  disturbance_curriculum_full_scale_step: int = 0
  # Reference foot contact from FK world-z.
  # - fixed:     contact := z < foot_contact_z
  # - adaptive:  contact := z < (clip_floor_pXX + foot_contact_margin)
  foot_contact_mode: str = "adaptive"
  foot_contact_z: float = 0.04
  foot_contact_floor_percentile: float = 0.05
  foot_contact_margin: float = 0.02
  foot_contact_smooth_width: int = 5
  # v2.1: align the reference support plane to the simulated flat ground and
  # expose offset-invariant vertical/root targets.
  ground_aligned_reference: bool = False
  # RGMT command context: t-half_window ... t+half_window. Zero disables it.
  rgmt_command_half_window: int = 0
  # Use the same rate-limited joint reference as the residual action offset and
  # joint-tracking reward. False preserves the original RGMT checkpoint input.
  rgmt_q_cmd_context: bool = False

  def contact_adapt_recovery_iteration(self, iteration: float) -> float:
    """Map wall-clock iteration onto the paused failure/push curriculum."""
    start = int(self.contact_adapt_recovery_hold_start_iteration)
    end = int(self.contact_adapt_recovery_hold_end_iteration)
    full = int(self.contact_adapt_recovery_full_iteration)
    if start == end == full == 0:
      return iteration

    if not 0 < start < end < full:
      raise ValueError(
        "ContactAdapt recovery iterations must satisfy 0 < start < end < full"
      )

    if start >= 100_000:
      raise ValueError("ContactAdapt recovery hold must start before 100k")

    if iteration < start:
      return iteration

    if iteration < end:
      return float(start)

    if iteration < full:
      progress = (iteration - end) / (full - end)
      return start + progress * (100_000 - start)

    return 100_000.0 + (iteration - full)

  # Adaptive sampling: up-weight clips with high recent tracking error.
  # Disabled by default; enable for experiments.
  adaptive_sampling: bool = False
  # Fraction of sampling probability driven by online error (vs static base).
  adaptive_alpha: float = 0.5
  # Error exponent: p_hard_i ∝ err_ema_i^beta.
  adaptive_beta: float = 1.0
  # EMA decay for per-clip error estimate (per resample event).
  adaptive_ema_decay: float = 0.95
  # Minimum probability floor per clip as fraction of uniform (prevents starvation).
  adaptive_min_prob_scale: float = 0.2
  # Recompute sampling weights every N environment steps.
  adaptive_update_interval: int = 64
  # Difficulty signal. ``joint`` preserves the controlled MLP/GRU ablation;
  # ``composite`` additionally exposes root dynamics and contact failures.
  adaptive_error_mode: str = "joint"
  # Term order: joint, lin_xy, yaw_rate, heading, height, contact.
  adaptive_composite_scales: tuple[float, ...] = (0.20, 0.40, 0.75, 0.75, 0.20, 1.0)
  adaptive_composite_weights: tuple[float, ...] = (1.0, 0.5, 0.5, 0.5, 0.5, 1.0)

  # Category floor + within-category adaptive (large heterogeneous libraries).
  # Disabled by default; enable via CLI for cg_hq_fam experiments.
  family_balanced_sampling: bool = False
  # ContactAdapt V1 fixed reset mixture: 50% family, 25% uniform, 25% failure.
  contact_adapt_sampling: bool = False
  contact_adapt_preserve_base_sampling_before_failure: bool = False
  contact_adapt_failure_start_iteration: int = 0
  contact_adapt_failure_mid_iteration: int = 0
  contact_adapt_failure_full_iteration: int = 0
  contact_adapt_failure_mid_mix: float = 0.10
  contact_adapt_failure_target_mix: float = 0.25
  # Optional path to `{clip_family:[...], counts:{...}}` JSON. Empty = auto
  # `<motion_npz stem>.families.json` next to the motion npz.
  family_map_json: str = ""
  # Optional fixed mass for the kinematics-derived high_dynamic family.
  # Zero preserves the historical sqrt(N) allocation.
  high_dynamic_family_budget: float = 0.0
  # Cap one clip's share inside its family (fraction of that family's mass).
  family_clip_cap: float = 0.20

  # Evaluation only: deterministically map environment i to clip i modulo N.
  evaluation_sequential_clips: bool = False

  def build(self, env: ManagerBasedRlEnv) -> GmtMotionCommand:
    return GmtMotionCommand(self, env)


class GmtMotionCommand(CommandTerm):
  cfg: GmtMotionCommandCfg

  def __init__(self, cfg: GmtMotionCommandCfg, env: ManagerBasedRlEnv):
    if not 0.0 <= cfg.random_start_fraction <= 1.0:
      raise ValueError("random_start_fraction must be between 0 and 1")

    if cfg.rgmt_command_half_window < 0:
      raise ValueError(
        "rgmt_command_half_window must be non-negative, got "
        f"{cfg.rgmt_command_half_window}"
      )

    if not 0.0 <= cfg.freeze_frame_prob <= 1.0:
      raise ValueError("freeze_frame_prob must be between 0 and 1")

    if any(len(sample) != 3 for sample in cfg.reset_root_rpy_empirical_offsets_rad):
      raise ValueError("empirical root RPY offsets must contain 3 values per sample")

    if not 0.0 <= cfg.reset_root_rpy_empirical_probability <= 1.0:
      raise ValueError("empirical root RPY probability must be between 0 and 1")

    if (
      cfg.freeze_max_joint_speed_rad_s <= 0.0
      or cfg.freeze_max_root_speed_m_s <= 0.0
      or cfg.freeze_max_yaw_rate_rad_s <= 0.0
    ):
      raise ValueError("freeze-frame speed thresholds must be positive")

    for name, time_range in (
      ("freeze_hold_time_range_s", cfg.freeze_hold_time_range_s),
      ("tail_hold_time_range_s", cfg.tail_hold_time_range_s),
    ):
      if time_range[0] < 0.0 or time_range[1] < time_range[0]:
        raise ValueError(f"Invalid {name}: {time_range}")

    if cfg.failure_bin_size <= 0:
      raise ValueError("failure_bin_size must be positive")

    if not 0.0 <= cfg.failure_uniform_mix <= 1.0:
      raise ValueError("failure_uniform_mix must be between 0 and 1")

    if cfg.failure_pre_window_frames < 0:
      raise ValueError("failure_pre_window_frames must be non-negative")

    if cfg.adaptive_error_mode not in ("joint", "composite"):
      raise ValueError(
        f"adaptive_error_mode must be 'joint' or 'composite', got {cfg.adaptive_error_mode}"
      )

    if len(cfg.adaptive_composite_scales) != len(_ADAPTIVE_ERROR_TERMS):
      raise ValueError(
        "adaptive_composite_scales must have one value per term "
        f"{_ADAPTIVE_ERROR_TERMS}"
      )

    if len(cfg.adaptive_composite_weights) != len(_ADAPTIVE_ERROR_TERMS):
      raise ValueError(
        "adaptive_composite_weights must have one value per term "
        f"{_ADAPTIVE_ERROR_TERMS}"
      )

    if any(scale <= 0.0 for scale in cfg.adaptive_composite_scales):
      raise ValueError("adaptive_composite_scales must all be positive")

    if any(weight < 0.0 for weight in cfg.adaptive_composite_weights):
      raise ValueError("adaptive_composite_weights must all be non-negative")

    if sum(cfg.adaptive_composite_weights) <= 0.0:
      raise ValueError("adaptive_composite_weights must contain a positive weight")

    super().__init__(cfg, env)
    self.robot: Entity = env.scene[cfg.entity_name]
    path = Path(cfg.motion_npz).expanduser()
    if not path.is_file():
      raise FileNotFoundError(f"GMT npz missing: {path}")

    blob = np.load(path, allow_pickle=True)
    fps = float(blob["fps"]) if "fps" in blob.files else 50.0
    expected_fps = 1.0 / env.step_dt
    if abs(fps - expected_fps) > 0.51:
      raise ValueError(
        f"GMT npz fps={fps} does not match env step_dt={env.step_dt} ({expected_fps:.1f} Hz)"
      )

    lib_names = [str(x) for x in blob["joint_names"].tolist()]
    robot_names = list(self.robot.joint_names)
    command_names = list(cfg.joint_names) if cfg.joint_names else robot_names
    if len(command_names) != len(set(command_names)):
      raise ValueError("GMT command joint_names must be unique")

    missing_robot = [name for name in command_names if name not in robot_names]
    if missing_robot:
      raise ValueError(f"GMT command joints are absent from the robot: {missing_robot}")

    missing = [n for n in command_names if n not in lib_names]
    if missing:
      raise ValueError(f"GMT npz missing robot joints: {missing}")

    self.joint_names = tuple(command_names)
    self._joint_ids = torch.as_tensor(
      [robot_names.index(name) for name in command_names],
      device=self.device,
      dtype=torch.long,
    )
    self._joint_id_to_column = torch.full(
      (len(robot_names),), -1, device=self.device, dtype=torch.long
    )
    self._joint_id_to_column[self._joint_ids] = torch.arange(
      len(command_names), device=self.device
    )
    src_idx = [lib_names.index(n) for n in command_names]
    self._q_lib = torch.as_tensor(blob["q"][:, :, src_idx], device=self.device)
    self._root_pos = torch.as_tensor(blob["root_pos"], device=self.device)
    self._root_quat = torch.as_tensor(blob["root_quat"], device=self.device)
    self._lin_xy = torch.as_tensor(blob["lin_xy_b"], device=self.device)
    self._yaw_rate = torch.as_tensor(blob["yaw_rate"], device=self.device)
    self._lengths = torch.as_tensor(blob["lengths"], device=self.device, dtype=torch.long)
    self._n_clips = int(self._q_lib.shape[0])
    if self._n_clips == 0:
      raise ValueError(f"{path} has zero clips")

    if any(h <= 0 for h in cfg.future_frames):
      raise ValueError(f"future_frames must be positive: {cfg.future_frames}")

    self._future_h = tuple(int(h) for h in cfg.future_frames)
    self._clip_names = [str(x) for x in blob["clip_names"].tolist()] if "clip_names" in blob.files else []
    if "clip_sampling_weight" in blob.files:
      weights = torch.as_tensor(
        blob["clip_sampling_weight"], device=self.device, dtype=torch.float32
      )
      if weights.shape != (self._n_clips,) or torch.any(weights <= 0.0):
        raise ValueError("clip_sampling_weight must contain one positive value per clip")

      self._clip_sampling_weight = weights
    else:
      self._clip_sampling_weight = torch.ones(self._n_clips, device=self.device)

    self._family_names: list[str] = []
    self._family_indices: dict[str, torch.Tensor] = {}
    self._family_budget: dict[str, float] = {}
    if self.cfg.family_balanced_sampling:
      self._init_family_sampling(path)

    self._sample_probs_base = self._build_sample_probs()
    self._sample_probs = self._sample_probs_base.clone()

    # Adaptive sampling state (only allocated when enabled).
    if self.cfg.adaptive_sampling:
      self._clip_err_ema = torch.zeros(self._n_clips, device=self.device)
      self._clip_err_count = torch.zeros(self._n_clips, device=self.device, dtype=torch.long)
      self._adaptive_step = 0

    nq = len(command_names)
    self._nq = nq
    cmd_dim = nq * (1 + len(self._future_h)) + 4
    self.clip_id = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
    self.frame = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
    self._stop_frame = torch.zeros_like(self.frame)
    self._hold_steps = torch.zeros_like(self.frame)
    self._hold_steps_target = torch.zeros_like(self.frame)
    self._freeze_episode = torch.zeros(
      self.num_envs, device=self.device, dtype=torch.bool
    )
    self._handoff_countdown = torch.full(
      (self.num_envs,), -1, device=self.device, dtype=torch.long
    )
    self.handoff_age_steps = torch.full_like(self._handoff_countdown, -1)
    self.q_cmd = torch.zeros(self.num_envs, nq, device=self.device)
    self.q_raw = torch.zeros(self.num_envs, nq, device=self.device)
    self.qdot_ref = torch.zeros(self.num_envs, nq, device=self.device)
    self.reference_transitioning = torch.zeros(
      self.num_envs, device=self.device, dtype=torch.bool
    )
    dt = float(env.step_dt)
    self._step_dt = dt
    self._loop_qdot_cmd = torch.zeros(self.num_envs, nq, device=self.device)
    self._qdot_lib = torch.zeros_like(self._q_lib)
    self._cached_foot_velocity_world: torch.Tensor | None = None
    t_max = int(self._q_lib.shape[1])
    if self.cfg.failure_adaptive_sampling:
      self._failure_max_bins = (
        t_max + int(self.cfg.failure_bin_size) - 1
      ) // int(self.cfg.failure_bin_size)
      bin_index = torch.arange(self._failure_max_bins, device=self.device)
      bin_start = bin_index[None, :] * int(self.cfg.failure_bin_size)
      self._failure_valid_bins = bin_start < self._lengths[:, None]
      self._failure_episodes = torch.zeros_like(self._failure_valid_bins).float()
      self._failure_count = torch.zeros_like(self._failure_valid_bins).float()
      self._failure_sampling_probs = torch.zeros(
        self._n_clips, self._failure_max_bins, device=self.device
      )
      self._failure_last_clip = torch.full(
        (self.num_envs,), -1, device=self.device, dtype=torch.long
      )
      self._failure_last_bin = torch.full_like(self._failure_last_clip, -1)
      self._recompute_failure_sampling_probs()
    if cfg.reference_dynamics_cache:
      cache_path = Path(cfg.reference_dynamics_cache).expanduser()
      if not cache_path.is_file():
        raise FileNotFoundError(
          f"GMT reference dynamics cache is missing: {cache_path}"
        )

      dynamics = np.load(cache_path, allow_pickle=False)
      if str(dynamics["schema_version"]) != "h2_reference_dynamics_centered_v1":
        raise ValueError(f"Unsupported reference dynamics cache: {cache_path}")

      if str(dynamics["motion_sha256"]) != _sha256(path):
        raise ValueError(
          f"Reference dynamics cache does not match motion pack: {cache_path}"
        )

      cache_names = [str(value) for value in dynamics["joint_names"].tolist()]
      if set(cache_names) != set(command_names):
        raise ValueError("Reference dynamics joint names do not match the robot")

      cache_indices = [cache_names.index(name) for name in command_names]
      cached_qdot = dynamics["qdot_ref"][:, :, cache_indices]
      cached_foot_velocity = dynamics["foot_velocity_world"]
      if cached_qdot.shape != tuple(self._q_lib.shape):
        raise ValueError(
          f"Reference qdot cache shape mismatch: {cached_qdot.shape}"
        )

      expected_foot_shape = (self._n_clips, t_max, 2, 3)
      if cached_foot_velocity.shape != expected_foot_shape:
        raise ValueError(
          "Reference foot velocity cache shape mismatch: "
          f"{cached_foot_velocity.shape}"
        )

      if not np.array_equal(dynamics["lengths"], blob["lengths"]):
        raise ValueError("Reference dynamics clip lengths do not match motion pack")

      self._qdot_lib = torch.as_tensor(cached_qdot, device=self.device)
      self._cached_foot_velocity_world = torch.as_tensor(
        cached_foot_velocity, device=self.device
      )
    elif t_max >= 2:
      self._qdot_lib[:, :-1] = (
        self._q_lib[:, 1:] - self._q_lib[:, :-1]
      ) / dt
      self._qdot_lib[:, -1] = self._qdot_lib[:, -2]
      clip_ids = torch.arange(self._n_clips, device=self.device)
      last_frames = torch.clamp(self._lengths - 1, min=0)
      previous_frames = torch.clamp(last_frames - 1, min=0)
      self._qdot_lib[clip_ids, last_frames] = self._qdot_lib[
        clip_ids, previous_frames
      ]
      single_frame_clips = self._lengths <= 1
      self._qdot_lib[single_frame_clips, 0] = 0.0

    self.lin_xy_cmd = torch.zeros(self.num_envs, 2, device=self.device)
    self.yaw_rate_cmd = torch.zeros(self.num_envs, device=self.device)
    self.yaw_cmd = torch.zeros(self.num_envs, device=self.device)
    self.z_cmd = torch.zeros(self.num_envs, device=self.device)
    self.grav_xy_cmd = torch.zeros(self.num_envs, 2, device=self.device)
    self.root_xy_cmd = torch.zeros(self.num_envs, 2, device=self.device)
    self.root_height_cmd = torch.zeros(self.num_envs, device=self.device)
    self.root_height_delta_cmd = torch.zeros(self.num_envs, device=self.device)
    self.root_vz_cmd = torch.zeros(self.num_envs, device=self.device)
    self.root_ang_vel_cmd = torch.zeros(self.num_envs, 3, device=self.device)
    self.vertical_valid_cmd = torch.ones(self.num_envs, device=self.device)
    self.root_height_anchor = torch.zeros(self.num_envs, device=self.device)
    self.root_height_state_anchor = torch.zeros(self.num_envs, device=self.device)
    self._root_xy_offset = torch.zeros(self.num_envs, 2, device=self.device)
    self._loop_yaw_offset = torch.zeros(self.num_envs, device=self.device)
    self.foot_pos_b_cmd = torch.zeros(self.num_envs, 2, 3, device=self.device)
    self.foot_vel_w_cmd = torch.zeros(self.num_envs, 2, 3, device=self.device)
    self.foot_landing_window_cmd = torch.zeros(self.num_envs, 2, device=self.device)
    self.hand_pos_b_cmd = torch.zeros(self.num_envs, 2, 3, device=self.device)
    self.foot_contact_cmd = torch.zeros(self.num_envs, 2, device=self.device)
    self.command_buf = torch.zeros(self.num_envs, cmd_dim, device=self.device)
    self._default_q = self.robot.data.default_joint_pos[:, self._joint_ids].clone()
    self._mocap_root_baked = torch.zeros(3, device=self.device)
    if self.robot.is_fixed_base and self.robot.is_mocap:
      self._mocap_root_baked.copy_(self.robot.data.default_root_state[0, 0:3])
    self._foot_pos_b = self._load_or_compute_site_pos_b(path, _FOOT_SITES, "foot_pos_b")
    self._hand_pos_b = self._load_or_compute_site_pos_b(path, _HAND_SITES, "hand_pos_b")
    self._foot_contact = self._compute_foot_contact()
    computed_foot_velocity, self._foot_landing_window = (
      self._compute_foot_reference_dynamics(float(env.step_dt))
    )
    self._foot_vel_w_ref = (
      self._cached_foot_velocity_world
      if self._cached_foot_velocity_world is not None
      else computed_foot_velocity
    )
    (
      self._root_height_ref,
      self._root_vz_ref,
      self._root_ang_vel_ref,
      self._vertical_valid,
    ) = self._compute_root_reference_dynamics(float(env.step_dt))
    self._freeze_valid = (
      torch.all(self._foot_contact > 0.5, dim=-1)
      & (
        torch.amax(torch.abs(self._qdot_lib), dim=-1)
        <= float(cfg.freeze_max_joint_speed_rad_s)
      )
      & (
        torch.linalg.norm(self._lin_xy, dim=-1)
        <= float(cfg.freeze_max_root_speed_m_s)
      )
      & (torch.abs(self._yaw_rate) <= float(cfg.freeze_max_yaw_rate_rad_s))
      & (torch.abs(self._root_vz_ref) <= float(cfg.freeze_max_root_speed_m_s))
    )
    self._rgmt_command_half_window = int(cfg.rgmt_command_half_window)
    self._rgmt_command_context_buf: torch.Tensor | None = None
    self._rgmt_q_cmd_history: torch.Tensor | None = None
    self._root_lin_vel_b_ref: torch.Tensor | None = None
    if self._rgmt_command_half_window > 0:
      context_length = 2 * self._rgmt_command_half_window + 1
      self._rgmt_context_offsets = torch.arange(
        -self._rgmt_command_half_window,
        self._rgmt_command_half_window + 1,
        device=self.device,
        dtype=torch.long,
      )
      self._rgmt_command_context_buf = torch.zeros(
        self.num_envs,
        context_length,
        nq + 9,
        device=self.device,
      )
      self._root_lin_vel_b_ref = self._compute_root_linear_velocity_body(
        float(env.step_dt)
      )
      if cfg.rgmt_q_cmd_context:
        self._rgmt_q_cmd_history = torch.zeros(
          self.num_envs,
          self._rgmt_command_half_window + 1,
          nq,
          device=self.device,
        )

    self.metrics["joint_err"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["adaptive_err"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["clip_difficulty"] = torch.zeros(self.num_envs, device=self.device)
    self._ghost_model = None

  def joint_columns(
    self, joint_ids: torch.Tensor | list[int] | tuple[int, ...] | slice
  ) -> torch.Tensor:
    """Map physical robot joint ids to ordered command/reference columns."""
    if isinstance(joint_ids, slice):
      physical_ids = torch.arange(
        len(self.robot.joint_names), device=self.device, dtype=torch.long
      )[joint_ids]
    else:
      physical_ids = torch.as_tensor(
        joint_ids, device=self.device, dtype=torch.long
      )

    columns = self._joint_id_to_column[physical_ids]
    if torch.any(columns < 0):
      missing_ids = physical_ids[columns < 0].detach().cpu().tolist()
      missing_names = [self.robot.joint_names[index] for index in missing_ids]
      raise ValueError(
        f"Robot joints are not part of the GMT command contract: {missing_names}"
      )

    return columns

  def select_joint_values(
    self,
    values: torch.Tensor,
    joint_ids: torch.Tensor | list[int] | tuple[int, ...] | slice,
  ) -> torch.Tensor:
    """Select command values using physical robot joint ids."""
    return values[:, self.joint_columns(joint_ids)]

  def adaptive_state_dict(self) -> dict[str, object] | None:
    """Return the online sampling curriculum needed for a faithful resume."""
    if not self.cfg.adaptive_sampling and not self.cfg.failure_adaptive_sampling:
      return None

    state: dict[str, object] = {
      "version": 4,
      "error_mode": self.cfg.adaptive_error_mode,
      "num_clips": self._n_clips,
    }
    if self.cfg.adaptive_sampling:
      state.update({
        "adaptive_step": self._adaptive_step,
        "clip_err_ema": self._clip_err_ema.detach().cpu(),
        "clip_err_count": self._clip_err_count.detach().cpu(),
        "sample_probs": self._sample_probs.detach().cpu(),
      })

    if self.cfg.failure_adaptive_sampling:
      state.update({
        "failure_bin_size": int(self.cfg.failure_bin_size),
        "failure_episodes": self._failure_episodes.detach().cpu(),
        "failure_count": self._failure_count.detach().cpu(),
      })

    return state

  def load_adaptive_state_dict(self, state: dict[str, object]) -> None:
    """Restore and validate the online sampling curriculum."""
    if not self.cfg.adaptive_sampling and not self.cfg.failure_adaptive_sampling:
      raise ValueError("Cannot load adaptive state when adaptive sampling is disabled")

    version = int(state.get("version", -1))
    if version not in (1, 2, 3, 4):
      raise ValueError(f"Unsupported adaptive sampling state version: {version}")

    state_mode = "joint" if version == 1 else state.get("error_mode")
    if state_mode != self.cfg.adaptive_error_mode:
      raise ValueError(
        "Adaptive sampling error mode mismatch: "
        f"checkpoint={state_mode}, configured={self.cfg.adaptive_error_mode}"
      )

    num_clips = int(state.get("num_clips", -1))
    if num_clips != self._n_clips:
      raise ValueError(
        f"Adaptive sampling state has {num_clips} clips, expected {self._n_clips}"
      )

    tensor_fields = {}
    if self.cfg.adaptive_sampling:
      tensor_fields.update({
        "clip_err_ema": self._clip_err_ema,
        "clip_err_count": self._clip_err_count,
        "sample_probs": self._sample_probs,
      })

    if self.cfg.failure_adaptive_sampling:
      failure_fields = (
        "failure_bin_size",
        "failure_episodes",
        "failure_count",
      )
      present_failure_fields = tuple(
        name for name in failure_fields if name in state
      )
      if present_failure_fields and len(present_failure_fields) != len(failure_fields):
        raise ValueError(
          "Checkpoint has an incomplete failure adaptive sampling state"
        )

      if present_failure_fields:
        if version < 4:
          raise ValueError(
            "Failure adaptive sampling state predates visit-based failure rates"
          )

        if int(state["failure_bin_size"]) != int(self.cfg.failure_bin_size):
          raise ValueError("Failure adaptive sampling bin size mismatch")

        tensor_fields.update({
          "failure_episodes": self._failure_episodes,
          "failure_count": self._failure_count,
        })
      else:
        print(
          "[WARNING] Checkpoint predates failure-bin sampling; "
          "failure statistics start empty while the existing adaptive state "
          "is restored."
        )
    for name, destination in tensor_fields.items():
      value = state.get(name)
      if not isinstance(value, torch.Tensor) or value.shape != destination.shape:
        raise ValueError(
          f"Invalid adaptive sampling field {name}: expected tensor shape "
          f"{tuple(destination.shape)}"
        )

      destination.copy_(value.to(device=self.device, dtype=destination.dtype))

    if self.cfg.adaptive_sampling:
      self._adaptive_step = int(state.get("adaptive_step", 0))

    if self.cfg.failure_adaptive_sampling:
      self._recompute_failure_sampling_probs()

  def _init_family_sampling(self, motion_npz: Path) -> None:
    """Load per-clip family labels and fixed category budgets."""
    map_path = Path(self.cfg.family_map_json).expanduser() if self.cfg.family_map_json else None
    if map_path is None or str(map_path) == "." or str(map_path) == "":
      map_path = motion_npz.with_name(f"{motion_npz.stem}.families.json")

    if not map_path.is_file():
      raise FileNotFoundError(
        f"family_balanced_sampling=True but missing family map: {map_path}"
      )

    payload = json.loads(map_path.read_text(encoding="utf-8"))
    families = payload.get("clip_family")
    if not isinstance(families, list) or len(families) != self._n_clips:
      raise ValueError(
        f"family map length mismatch: got {0 if not isinstance(families, list) else len(families)}, "
        f"expected {self._n_clips} ({map_path})"
      )

    self._family_names = [str(x) for x in families]
    by_fam: dict[str, list[int]] = {}
    for i, fam in enumerate(self._family_names):
      by_fam.setdefault(fam, []).append(i)

    self._family_indices = {
      fam: torch.as_tensor(idxs, device=self.device, dtype=torch.long)
      for fam, idxs in by_fam.items()
      if idxs
    }
    self._family_budget = self._compute_family_budgets(
      {fam: int(len(idxs)) for fam, idxs in self._family_indices.items()}
    )
    parts = " ".join(
      f"{k}={self._family_budget[k]:.3f}/{len(self._family_indices[k])}"
      for k in sorted(self._family_budget)
    )
    print(f"[family-sampling] map={map_path.name} budget[{parts}]", flush=True)

  def _compute_family_budgets(self, counts: dict[str, int]) -> dict[str, float]:
    """Assign min floors to rare families; share remainder by sqrt(N)."""
    floors = {k: float(v) for k, v in _DEFAULT_FAMILY_FLOORS.items() if k in counts}
    high_dynamic_budget = float(self.cfg.high_dynamic_family_budget)
    if not (0.0 <= high_dynamic_budget < 0.95):
      raise ValueError(
        "high_dynamic_family_budget must be in [0, 0.95), "
        f"got {high_dynamic_budget}"
      )

    if high_dynamic_budget > 0.0:
      if "high_dynamic" not in counts:
        raise ValueError(
          "high_dynamic_family_budget is positive but the family map has no "
          "high_dynamic clips"
        )

      floors["high_dynamic"] = high_dynamic_budget

    floor_sum = float(sum(floors.values()))
    if floor_sum >= 0.95:
      raise ValueError(f"family floors too large: sum={floor_sum}")

    remainder = 1.0 - floor_sum
    free = [fam for fam in counts if fam not in floors]
    if not free:
      # All families have floors: renormalize.
      total = float(sum(floors.values()))
      return {fam: floors[fam] / total for fam in floors}

    weights = {fam: float(np.sqrt(max(counts[fam], 1))) for fam in free}
    w_sum = float(sum(weights.values()))
    budgets = dict(floors)
    for fam in free:
      budgets[fam] = remainder * (weights[fam] / w_sum)

    # Numerical normalize.
    total = float(sum(budgets.values()))
    return {fam: budgets[fam] / total for fam in budgets}

  def _probs_from_family_weights(self, clip_weights: torch.Tensor) -> torch.Tensor:
    """Combine fixed family budgets with within-family clip weights."""
    probs = torch.zeros(self._n_clips, device=self.device)
    cap = float(self.cfg.family_clip_cap)
    eps = 1e-8
    for fam, idxs in self._family_indices.items():
      w = clip_weights[idxs].clamp(min=eps)
      w = w / w.sum()
      if 0.0 < cap < 1.0 and int(w.numel()) > 1:
        for _ in range(8):
          over = w > cap
          if not bool(torch.any(over)):
            break

          excess = (w[over] - cap).sum()
          w = torch.minimum(w, torch.full_like(w, cap))
          under = w < (cap - 1e-8)
          if bool(torch.any(under)) and float(excess) > 0.0:
            u = w[under]
            w = w.clone()
            w[under] = u + excess * (u / u.sum().clamp(min=eps))

          w = w / w.sum()

      probs[idxs] = float(self._family_budget[fam]) * w

    probs = probs / probs.sum().clamp(min=eps)
    return probs

  def _build_sample_probs(self) -> torch.Tensor:
    """Prefer lower mean |Δq| + |v_xy|; keep a uniform mix for hard clips."""
    q = self._q_lib
    lengths = self._lengths
    n = self._n_clips
    t_max = q.shape[1]
    if t_max < 2:
      score = torch.zeros(n, device=self.device)
    else:
      step = torch.arange(t_max - 1, device=self.device)
      valid = step[None, :] < (lengths[:, None] - 1)
      dq = torch.mean(torch.abs(q[:, 1:] - q[:, :-1]), dim=-1)
      dq_mean = (dq * valid).sum(dim=1) / torch.clamp(valid.sum(dim=1), min=1)
      speed = torch.linalg.norm(self._lin_xy, dim=-1)
      frame = torch.arange(t_max, device=self.device)
      valid_f = frame[None, :] < lengths[:, None]
      vxy_mean = (speed * valid_f).sum(dim=1) / torch.clamp(valid_f.sum(dim=1), min=1)
      score = dq_mean + 0.5 * vxy_mean

    self._clip_difficulty = score
    tau = float(self.cfg.sample_temperature)
    if tau <= 0.0:
      raise ValueError(f"sample_temperature must be > 0, got {tau}")

    easy = torch.softmax(-score / tau, dim=0)
    hard_mix = float(self.cfg.hard_mix)
    if not (0.0 <= hard_mix <= 1.0):
      raise ValueError(f"hard_mix must be in [0, 1], got {hard_mix}")

    uniform = torch.full((n,), 1.0 / n, device=self.device)
    base = (1.0 - hard_mix) * easy + hard_mix * uniform
    base *= self._clip_sampling_weight
    base /= base.sum()
    if self.cfg.family_balanced_sampling and self._family_indices:
      # Within-family: keep the same easy/hard mix shape, then apply floors.
      return self._probs_from_family_weights(base)

    return base

  def _sim_root_pos(self, world_pos: torch.Tensor) -> torch.Tensor:
    """Npz root_pos is pelvis in world frame; mocap weld bakes init height in spec."""
    if self.robot.is_fixed_base and self.robot.is_mocap:
      return world_pos - self._mocap_root_baked

    return world_pos

  def _load_or_compute_site_pos_b(
    self,
    motion_npz: Path,
    sites: tuple[str, ...],
    tag: str,
  ) -> torch.Tensor:
    """Sites in the reference pelvis frame. Cached next to the npz as `{stem}.{tag}.npz`."""
    cache = motion_npz.with_name(f"{motion_npz.stem}.{tag}.npz")
    n_clips, t_max = int(self._q_lib.shape[0]), int(self._q_lib.shape[1])
    n_sites = len(sites)
    local_ids, names = self.robot.find_sites(sites, preserve_order=True)
    if list(names) != list(sites):
      raise ValueError(f"GMT sites missing: want {sites}, got {names}")

    site_ids = self.robot.indexing.site_ids[local_ids].cpu().numpy()
    model = self._env.sim.mj_model
    signature = hashlib.sha256()
    for value in (
      model.body_pos,
      model.body_quat,
      model.jnt_pos,
      model.jnt_axis,
      model.jnt_type,
      model.site_pos,
      model.site_quat,
      model.site_bodyid,
      self.robot.indexing.joint_q_adr[self._joint_ids].cpu().numpy(),
      site_ids,
    ):
      signature.update(np.ascontiguousarray(value).tobytes())

    stat = motion_npz.stat()
    cache_identity = json.dumps(
      {
        "motion_size": stat.st_size,
        "motion_mtime_ns": stat.st_mtime_ns,
        "model_kinematics_sha256": signature.hexdigest(),
        "sites": list(sites),
      },
      sort_keys=True,
    )
    if cache.is_file():
      with np.load(cache, allow_pickle=False) as blob:
        arr = blob[tag]
        identity = str(blob["cache_identity"]) if "cache_identity" in blob else ""
        if (
          arr.shape == (n_clips, t_max, n_sites, 3)
          and identity == cache_identity
        ):
          return torch.as_tensor(arr, device=self.device)

    free_q = self.robot.indexing.free_joint_q_adr.cpu().numpy()
    mocap_id = self.robot.indexing.mocap_id
    baked = self._mocap_root_baked.detach().cpu().numpy()
    joint_q = self.robot.indexing.joint_q_adr[self._joint_ids].cpu().numpy()
    data = mujoco.MjData(model)
    q_np = self._q_lib.detach().cpu().numpy()
    root_pos = self._root_pos.detach().cpu().numpy()
    root_quat = self._root_quat.detach().cpu().numpy()
    lengths = self._lengths.detach().cpu().numpy()
    print(f"[gmt] computing {tag} FK for {n_clips} clips (once, then cache)")
    site_w = np.zeros((n_clips, t_max, n_sites, 3), dtype=np.float32)
    for i in range(n_clips):
      t_end = int(lengths[i])
      for t in range(t_end):
        if len(free_q) >= 7:
          data.qpos[free_q[0:3]] = root_pos[i, t]
          data.qpos[free_q[3:7]] = root_quat[i, t]
        elif mocap_id is not None:
          data.mocap_pos[mocap_id] = root_pos[i, t] - baked
          data.mocap_quat[mocap_id] = root_quat[i, t]

        data.qpos[joint_q] = q_np[i, t]
        mujoco.mj_kinematics(model, data)
        for k, sid in enumerate(site_ids):
          site_w[i, t, k] = data.site_xpos[int(sid)]

    rel = torch.as_tensor(site_w, device=self.device) - self._root_pos[:, :, None, :]
    quat = self._root_quat[:, :, None, :].expand(-1, -1, n_sites, -1)
    site_b = quat_apply_inverse(quat, rel).reshape(n_clips, t_max, n_sites, 3)
    np.savez_compressed(
      cache,
      **{
        tag: site_b.detach().cpu().numpy(),
        "cache_identity": np.asarray(cache_identity),
      },
    )
    print(f"[gmt] cached {tag} FK {n_clips} clips -> {cache}")
    return site_b

  def _compute_foot_contact(self) -> torch.Tensor:
    """Stance from reference foot world z. foot_pos_b is pelvis-frame."""
    fb = self._foot_pos_b
    n_clips, t_max, n_feet, _ = fb.shape
    quat = self._root_quat[:, :, None, :].expand(-1, -1, n_feet, -1).reshape(-1, 4)
    vec = fb.reshape(-1, 3)
    foot_w = self._root_pos[:, :, None, :] + quat_apply(quat, vec).reshape(
      n_clips, t_max, n_feet, 3
    )
    foot_z = foot_w[..., 2]
    mode = str(self.cfg.foot_contact_mode).lower()
    if mode == "fixed":
      thr = float(self.cfg.foot_contact_z)
      if thr <= 0.0:
        raise ValueError(f"foot_contact_z must be > 0, got {thr}")

      contact = foot_z < thr
    elif mode == "adaptive":
      p = float(self.cfg.foot_contact_floor_percentile)
      if not (0.0 <= p <= 0.5):
        raise ValueError(f"foot_contact_floor_percentile must be in [0, 0.5], got {p}")

      margin = float(self.cfg.foot_contact_margin)
      if margin <= 0.0:
        raise ValueError(f"foot_contact_margin must be > 0, got {margin}")

      floors = torch.zeros(n_clips, device=self.device, dtype=foot_z.dtype)
      for i in range(n_clips):
        t_end = int(self._lengths[i].item())
        if t_end <= 0:
          continue

        floors[i] = torch.quantile(foot_z[i, :t_end].flatten(), p)

      thr = floors[:, None, None] + margin
      contact = foot_z < thr
    else:
      raise ValueError(
        f"Unsupported foot_contact_mode='{self.cfg.foot_contact_mode}'. "
        "Use 'fixed' or 'adaptive'."
      )

    width = int(self.cfg.foot_contact_smooth_width)
    if width > 1:
      if width % 2 == 0:
        raise ValueError(f"foot_contact_smooth_width must be odd, got {width}")

      kernel = torch.ones((1, 1, width), device=self.device, dtype=foot_z.dtype)
      votes_needed = width // 2 + 1
      for i in range(n_clips):
        t_end = int(self._lengths[i].item())
        if t_end < width:
          continue

        for side in range(n_feet):
          x = contact[i, :t_end, side].to(dtype=foot_z.dtype)[None, None, :]
          votes = torch.nn.functional.conv1d(x, kernel, padding=width // 2)[0, 0]
          contact[i, :t_end, side] = votes >= votes_needed

    return contact.to(dtype=torch.float32)

  def _compute_root_reference_dynamics(
    self, dt: float
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build ground-offset-invariant height, vertical speed, and body angular speed."""
    if dt <= 0.0:
      raise ValueError(f"environment step must be positive, got {dt}")

    n_clips, t_max = self._root_pos.shape[:2]
    n_feet = self._foot_pos_b.shape[2]
    quat = self._root_quat[:, :, None, :].expand(-1, -1, n_feet, -1)
    foot_world = self._root_pos[:, :, None, :] + quat_apply(
      quat.reshape(-1, 4), self._foot_pos_b.reshape(-1, 3)
    ).reshape(n_clips, t_max, n_feet, 3)
    ground = torch.zeros(n_clips, device=self.device, dtype=self._root_pos.dtype)
    valid = torch.zeros_like(self._root_pos[..., 2])
    for clip_index in range(n_clips):
      length = int(self._lengths[clip_index].item())
      if length <= 0:
        continue

      foot_z = foot_world[clip_index, :length, :, 2]
      ground[clip_index] = torch.quantile(foot_z.flatten(), 0.05)
      valid[clip_index, :length] = 1.0

    height = self._root_pos[..., 2] - ground[:, None]
    vz = torch.zeros_like(height)
    ang_vel = torch.zeros_like(self._root_pos)
    for clip_index in range(n_clips):
      length = int(self._lengths[clip_index].item())
      if length < 2:
        continue

      clip_height = height[clip_index, :length]
      vz[clip_index, 0] = (clip_height[1] - clip_height[0]) / dt
      vz[clip_index, length - 1] = (
        clip_height[-1] - clip_height[-2]
      ) / dt
      if length >= 3:
        vz[clip_index, 1 : length - 1] = (
          clip_height[2:] - clip_height[:-2]
        ) / (2.0 * dt)

      q_prev = self._root_quat[clip_index, : length - 1]
      q_next = self._root_quat[clip_index, 1:length]
      q_delta_body = quat_mul(quat_conjugate(q_prev), q_next)
      ang_vel[clip_index, : length - 1] = axis_angle_from_quat(q_delta_body) / dt
      ang_vel[clip_index, length - 1] = ang_vel[clip_index, length - 2]

    return height, vz, ang_vel, valid

  def _compute_foot_reference_dynamics(
    self, dt: float
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiate reference feet and mark the four frames around touchdown."""
    if dt <= 0.0:
      raise ValueError(f"environment step must be positive, got {dt}")

    n_clips, t_max, n_feet, _ = self._foot_pos_b.shape
    quat = self._root_quat[:, :, None, :].expand(-1, -1, n_feet, -1)
    foot_world = self._root_pos[:, :, None, :] + quat_apply(
      quat.reshape(-1, 4), self._foot_pos_b.reshape(-1, 3)
    ).reshape(n_clips, t_max, n_feet, 3)
    velocity = torch.zeros_like(foot_world)
    landing_window = torch.zeros_like(self._foot_contact)
    for clip_index in range(n_clips):
      length = int(self._lengths[clip_index].item())
      if length < 2:
        continue

      clip_pos = foot_world[clip_index, :length]
      velocity[clip_index, 0] = (clip_pos[1] - clip_pos[0]) / dt
      velocity[clip_index, length - 1] = (clip_pos[-1] - clip_pos[-2]) / dt
      if length >= 3:
        velocity[clip_index, 1 : length - 1] = (
          clip_pos[2:] - clip_pos[:-2]
        ) / (2.0 * dt)

      contact = self._foot_contact[clip_index, :length] > 0.5
      touchdown = contact.clone()
      touchdown[1:] = contact[1:] & ~contact[:-1]
      touchdown[0] = False
      touchdown_frames = torch.nonzero(touchdown, as_tuple=False)
      for frame_index, foot_index in touchdown_frames:
        start = max(int(frame_index.item()) - 3, 0)
        end = min(int(frame_index.item()) + 2, length)
        landing_window[clip_index, start:end, int(foot_index.item())] = 1.0

    return velocity, landing_window

  def _compute_root_linear_velocity_body(self, dt: float) -> torch.Tensor:
    """Differentiate reference root position and express velocity in root frame."""
    if dt <= 0.0:
      raise ValueError(f"environment step must be positive, got {dt}")

    velocity_w = torch.zeros_like(self._root_pos)
    velocity_w[:, 0] = (self._root_pos[:, 1] - self._root_pos[:, 0]) / dt
    velocity_w[:, 1:-1] = (
      self._root_pos[:, 2:] - self._root_pos[:, :-2]
    ) / (2.0 * dt)
    for clip_index in range(self._n_clips):
      length = int(self._lengths[clip_index].item())
      if length < 2:
        continue

      velocity_w[clip_index, length - 1] = (
        self._root_pos[clip_index, length - 1]
        - self._root_pos[clip_index, length - 2]
      ) / dt

    return quat_apply_inverse(
      self._root_quat.reshape(-1, 4), velocity_w.reshape(-1, 3)
    ).reshape_as(velocity_w)

  @property
  def command(self) -> torch.Tensor:
    return self.command_buf

  @property
  def reference_holding(self) -> torch.Tensor:
    return self.frame >= self._stop_frame

  @property
  def rgmt_command_context(self) -> torch.Tensor:
    if self._rgmt_command_context_buf is None:
      raise RuntimeError(
        "RGMT command context was requested with rgmt_command_half_window disabled"
      )

    return self._rgmt_command_context_buf.flatten(start_dim=1)

  def clip_done(self) -> torch.Tensor:
    if self.cfg.loop_clip:
      return torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)

    return (self.frame >= self._stop_frame) & (
      self._hold_steps >= self._hold_steps_target
    )

  def _sample_hold_steps(
    self, count: int, time_range: tuple[float, float]
  ) -> torch.Tensor:
    low, high = time_range
    seconds = low + (high - low) * torch.rand(count, device=self.device)
    return torch.round(seconds / self._step_dt).long()

  def _configure_stop_reference(self, env_ids: torch.Tensor) -> None:
    ids = env_ids.long()
    count = len(ids)
    last = self._lengths[self.clip_id[ids]] - 1
    requested_freeze = torch.rand(count, device=self.device) < float(
      self.cfg.freeze_frame_prob
    )
    available = last > self.frame[ids]
    requested_freeze &= available
    freeze = torch.zeros_like(requested_freeze)
    freeze_frame = self.frame[ids].clone()
    for _ in range(16):
      unresolved = requested_freeze & ~freeze
      if not torch.any(unresolved):
        break

      width = last - self.frame[ids]
      candidate = self.frame[ids] + (
        torch.rand(count, device=self.device) * width.clamp(min=1).float()
      ).long() + 1
      candidate = torch.minimum(candidate, last)
      valid = unresolved & self._freeze_valid[self.clip_id[ids], candidate]
      freeze_frame = torch.where(valid, candidate, freeze_frame)
      freeze |= valid

    self._freeze_episode[ids] = freeze
    self._stop_frame[ids] = last
    tail_hold_steps = self._sample_hold_steps(
      count, self.cfg.tail_hold_time_range_s
    )
    if self.cfg.tail_hold_requires_still_frame:
      tail_is_still = self._freeze_valid[self.clip_id[ids], last]
      tail_hold_steps = torch.where(
        tail_is_still, tail_hold_steps, torch.zeros_like(tail_hold_steps)
      )

    self._hold_steps_target[ids] = tail_hold_steps
    if torch.any(freeze):
      freeze_ids = ids[freeze]
      self._stop_frame[freeze_ids] = freeze_frame[freeze]
      self._hold_steps_target[freeze_ids] = self._sample_hold_steps(
        len(freeze_ids), self.cfg.freeze_hold_time_range_s
      )

    self._hold_steps[ids] = 0

  def _record_failure_bin_visits(self, env_ids: torch.Tensor) -> None:
    if not self.cfg.failure_adaptive_sampling:
      return

    ids = env_ids.long()
    if len(ids) == 0:
      return

    bin_index = torch.div(
      self.frame[ids], int(self.cfg.failure_bin_size), rounding_mode="floor"
    ).clamp(max=self._failure_max_bins - 1)
    clip = self.clip_id[ids]
    entered = (clip != self._failure_last_clip[ids]) | (
      bin_index != self._failure_last_bin[ids]
    )
    if not torch.any(entered):
      return

    entered_ids = ids[entered]
    entered_clip = clip[entered]
    entered_bin = bin_index[entered]
    flat = entered_clip * self._failure_max_bins + entered_bin
    visit_add = torch.bincount(
      flat, minlength=self._n_clips * self._failure_max_bins
    ).reshape_as(self._failure_episodes)
    self._failure_episodes += visit_add
    self._failure_last_clip[entered_ids] = entered_clip
    self._failure_last_bin[entered_ids] = entered_bin

  def _update_failure_sampling(self, env_ids: torch.Tensor) -> None:
    if not self.cfg.failure_adaptive_sampling:
      return

    ids = env_ids.long()
    if len(ids) == 0 or int(self._env.common_step_counter) == 0:
      return

    self._record_failure_bin_visits(ids)
    failed = self._env.termination_manager.terminated[ids]
    if torch.any(failed):
      failed_ids = ids[failed]
      failed_bin = torch.div(
        self.frame[failed_ids],
        int(self.cfg.failure_bin_size),
        rounding_mode="floor",
      ).clamp(max=self._failure_max_bins - 1)
      flat = self.clip_id[failed_ids] * self._failure_max_bins + failed_bin
      failed_add = torch.bincount(
        flat, minlength=self._n_clips * self._failure_max_bins
      ).reshape_as(self._failure_count)
      self._failure_count += failed_add

    self._recompute_failure_sampling_probs()

  def _recompute_failure_sampling_probs(self) -> None:
    failure_rate = self._failure_count / self._failure_episodes.clamp(min=1.0)
    bins_per_clip = self._failure_valid_bins.sum(dim=1, keepdim=True).clamp(min=1)
    sequence_uniform = self._failure_valid_bins.float() / bins_per_clip
    sequence_uniform *= self._clip_sampling_weight[:, None]
    sequence_uniform /= sequence_uniform.sum()
    failure_weight = failure_rate * sequence_uniform
    failure_weight /= failure_weight.sum().clamp(min=1.0e-12)
    mix = float(self.cfg.failure_uniform_mix)
    probs = (1.0 - mix) * failure_weight + mix * sequence_uniform
    self._failure_sampling_probs.copy_(probs / probs.sum())

  def _sample_failure_frames(self, env_ids: torch.Tensor) -> None:
    ids = env_ids.long()
    sampled = torch.multinomial(
      self._failure_sampling_probs.flatten(), len(ids), replacement=True
    )
    clip = torch.div(sampled, self._failure_max_bins, rounding_mode="floor")
    bin_index = sampled.remainder(self._failure_max_bins)
    bin_start = bin_index * int(self.cfg.failure_bin_size)
    bin_end = torch.minimum(
      bin_start + int(self.cfg.failure_bin_size), self._lengths[clip]
    )
    frame = bin_start + (
      torch.rand(len(ids), device=self.device) * (bin_end - bin_start).float()
    ).long()
    window = int(self.cfg.failure_pre_window_frames)
    if window > 0:
      frame -= torch.randint(window + 1, (len(ids),), device=self.device)

    self.clip_id[ids] = clip
    self.frame[ids] = torch.clamp(frame, min=0)

  def apply_reset_state(self, env_ids: torch.Tensor) -> None:
    ids = env_ids.long()
    clip = self.clip_id[ids]
    frame = self.frame[ids]
    origins = self._env.scene.env_origins[ids]
    pos = self._root_pos[clip, frame] + origins
    if self.cfg.ground_aligned_reference:
      pos = pos.clone()
      pos[:, 2] = self._root_height_ref[clip, frame] + origins[:, 2]

    pos = self._sim_root_pos(pos)
    quat = self._root_quat[clip, frame]
    q = self._q_lib[clip, frame]
    if self.cfg.reset_joint_velocity_from_reference:
      qdot = self._qdot_lib[clip, frame]
    else:
      qdot = torch.zeros_like(q)

    start_scale = float(self.cfg.disturbance_curriculum_start_scale)
    if not 0.0 <= start_scale <= 1.0:
      raise ValueError("disturbance_curriculum_start_scale must be in [0, 1]")

    start_step = int(self.cfg.disturbance_curriculum_start_step)
    full_scale_step = int(self.cfg.disturbance_curriculum_full_scale_step)
    if full_scale_step > 0:
      progress = min(
        max(
          (int(self._env.common_step_counter) - start_step)
          / max(full_scale_step - start_step, 1),
          0.0,
        ),
        1.0,
      )
      disturbance_scale = start_scale + (1.0 - start_scale) * progress
    else:
      disturbance_scale = 1.0

    if self.cfg.reset_joint_position_noise_rad > 0.0:
      amplitude = float(self.cfg.reset_joint_position_noise_rad) * disturbance_scale
      q = q + (2.0 * torch.rand_like(q) - 1.0) * amplitude
      limits = self.robot.data.joint_pos_limits[ids][:, self._joint_ids]
      q = torch.clamp(q, limits[..., 0], limits[..., 1])

    if self.cfg.reset_joint_velocity_noise_rad_s > 0.0:
      amplitude = float(self.cfg.reset_joint_velocity_noise_rad_s) * disturbance_scale
      qdot = qdot + (2.0 * torch.rand_like(qdot) - 1.0) * amplitude

    position_noise = torch.as_tensor(
      self.cfg.reset_root_position_noise_m, device=self.device, dtype=pos.dtype
    )
    pos = pos + (
      (2.0 * torch.rand_like(pos) - 1.0)
      * position_noise
      * disturbance_scale
    )
    rpy_noise = torch.as_tensor(
      self.cfg.reset_root_rpy_noise_rad, device=self.device, dtype=quat.dtype
    )
    rpy = (
      (2.0 * torch.rand((len(ids), 3), device=self.device) - 1.0)
      * rpy_noise
      * disturbance_scale
    )
    empirical_offsets = self.cfg.reset_root_rpy_empirical_offsets_rad
    if empirical_offsets:
      samples = torch.as_tensor(
        empirical_offsets, device=self.device, dtype=quat.dtype
      )
      sample_ids = torch.randint(
        len(empirical_offsets), (len(ids),), device=self.device
      )
      empirical_mask = self._empirical_root_offset_mask(ids)
      rpy = rpy + empirical_mask[:, None] * samples[sample_ids]

    quat = quat_mul(quat_from_euler_xyz(rpy[:, 0], rpy[:, 1], rpy[:, 2]), quat)
    reference_forward = quat_apply(quat, self.robot.data.forward_vec_b[ids])
    reference_yaw = torch.atan2(reference_forward[:, 1], reference_forward[:, 0])
    lin_w = torch.zeros(len(ids), 3, device=self.device)
    lin_w[:, :2] = rotate_planar(self._lin_xy[clip, frame], reference_yaw)
    lin_w[:, 2] = self._root_vz_ref[clip, frame]
    ang_w = quat_apply(quat, self._root_ang_vel_ref[clip, frame])
    linear_velocity_noise = torch.as_tensor(
      self.cfg.reset_root_linear_velocity_noise_m_s,
      device=self.device,
      dtype=lin_w.dtype,
    )
    angular_velocity_noise = torch.as_tensor(
      self.cfg.reset_root_angular_velocity_noise_rad_s,
      device=self.device,
      dtype=ang_w.dtype,
    )
    lin_w = lin_w + (
      (2.0 * torch.rand_like(lin_w) - 1.0)
      * linear_velocity_noise
      * disturbance_scale
    )
    ang_w = ang_w + (
      (2.0 * torch.rand_like(ang_w) - 1.0)
      * angular_velocity_noise
      * disturbance_scale
    )
    pose = torch.cat([pos, quat], dim=-1)
    if self.robot.is_fixed_base:
      if not self.robot.is_mocap:
        raise RuntimeError("welded GMT robot must be mocap-wrapped")

      self.robot.write_mocap_pose_to_sim(pose, env_ids=ids)
    else:
      self.robot.write_root_link_pose_to_sim(pose, env_ids=ids)
      self.robot.write_root_link_velocity_to_sim(
        torch.cat([lin_w, ang_w], dim=-1), env_ids=ids
      )

    self.robot.write_joint_state_to_sim(
      q, qdot, joint_ids=self._joint_ids, env_ids=ids
    )
    self.q_cmd[ids] = q
    self.q_raw[ids] = q
    if self._rgmt_q_cmd_history is not None:
      self._rgmt_q_cmd_history[ids] = self.q_cmd[ids, None, :]

    self.metrics["clip_difficulty"][ids] = self._clip_difficulty[clip]
    self._root_xy_offset[ids] = origins[:, :2]
    self._loop_yaw_offset[ids] = 0.0
    self._loop_qdot_cmd[ids] = self._qdot_lib[clip, frame]
    self.root_height_anchor[ids] = self._root_height_ref[clip, frame]
    self.root_height_state_anchor[ids] = pos[:, 2] - origins[:, 2]
    self.reference_transitioning[ids] = False
    self._fill_command(ids)
    self._seed_last_action(ids, q)

  def _empirical_root_offset_mask(self, env_ids: torch.Tensor) -> torch.Tensor:
    probability = float(self.cfg.reset_root_rpy_empirical_probability)
    return (
      torch.rand(len(env_ids), device=self.device) < probability
    ).to(self._root_quat.dtype)

  def _configure_handoff(self, env_ids: torch.Tensor) -> None:
    ids = env_ids.long()
    self._handoff_countdown[ids] = -1
    self.handoff_age_steps[ids] = -1
    self._schedule_handoff(ids)

  def _schedule_handoff(self, env_ids: torch.Tensor) -> None:
    ids = env_ids.long()
    probability, _ = self._handoff_curriculum()
    if probability <= 0.0 or len(ids) == 0:
      return

    enabled = torch.rand(len(ids), device=self.device) < probability
    enabled_ids = ids[enabled]
    if len(enabled_ids) == 0:
      return

    low, high = self.cfg.handoff_time_range_s
    if low < 0.0 or high < low:
      raise ValueError("handoff_time_range_s must satisfy 0 <= low <= high")

    seconds = low + (high - low) * torch.rand(
      len(enabled_ids), device=self.device
    )
    self._handoff_countdown[enabled_ids] = torch.clamp(
      torch.round(seconds / self._step_dt).long(), min=1
    )

  def _handoff_curriculum(self) -> tuple[float, torch.Tensor]:
    target_probability = float(self.cfg.handoff_prob)
    start_probability = self.cfg.handoff_start_prob
    start_probability = (
      target_probability if start_probability is None else float(start_probability)
    )
    full_scale_step = int(self.cfg.handoff_curriculum_full_scale_step)
    if full_scale_step > 0:
      progress = min(
        max(int(self._env.common_step_counter) / full_scale_step, 0.0), 1.0
      )
    else:
      progress = 1.0

    probability = start_probability + progress * (
      target_probability - start_probability
    )
    target_difficulty = torch.as_tensor(
      self.cfg.handoff_difficulty_probs,
      device=self.device,
      dtype=torch.float32,
    )
    start_values = self.cfg.handoff_start_difficulty_probs
    start_difficulty = (
      target_difficulty
      if start_values is None
      else torch.as_tensor(start_values, device=self.device, dtype=torch.float32)
    )
    difficulty = start_difficulty + progress * (
      target_difficulty - start_difficulty
    )
    return probability, difficulty

  def _apply_handoff(self, env_ids: torch.Tensor) -> None:
    ids = env_ids.long()
    count = len(ids)
    if count == 0:
      return

    candidate_count = int(self.cfg.handoff_candidate_count)
    if candidate_count < 3:
      raise ValueError("handoff_candidate_count must be at least 3")

    _, difficulty_probs = self._handoff_curriculum()
    if difficulty_probs.shape != (3,) or torch.any(difficulty_probs < 0.0):
      raise ValueError("handoff_difficulty_probs must contain 3 non-negative values")

    if not torch.isclose(difficulty_probs.sum(), torch.tensor(1.0, device=self.device)):
      raise ValueError("handoff_difficulty_probs must sum to 1")

    candidates = torch.multinomial(
      self._sample_probs,
      count * candidate_count,
      replacement=True,
    ).reshape(count, candidate_count)
    last = torch.clamp(self._lengths[candidates] - 2, min=0)
    candidate_frames = (
      torch.rand(last.shape, device=self.device) * (last.float() + 1.0)
    ).long()
    candidate_q = self._q_lib[candidates, candidate_frames]
    current_q = self.robot.data.joint_pos[ids][:, self._joint_ids, None].transpose(1, 2)
    error = torch.mean(torch.abs(candidate_q - current_q), dim=-1)
    ranked = torch.argsort(error, dim=1)
    difficulty = torch.multinomial(difficulty_probs, count, replacement=True)
    rank_by_difficulty = torch.tensor(
      (0, candidate_count // 2, max(1, round(0.8 * (candidate_count - 1)))),
      device=self.device,
    )
    selected = ranked[
      torch.arange(count, device=self.device), rank_by_difficulty[difficulty]
    ]
    row = torch.arange(count, device=self.device)
    target_clip = candidates[row, selected]
    target_frame = candidate_frames[row, selected]

    self.clip_id[ids] = target_clip
    self.frame[ids] = target_frame
    self.q_raw[ids] = self._q_lib[target_clip, target_frame]
    self._loop_qdot_cmd[ids] = 0.0

    reference_quat = self._root_quat[target_clip, target_frame]
    reference_forward = quat_apply(
      reference_quat, self.robot.data.forward_vec_b[ids]
    )
    reference_yaw = torch.atan2(
      reference_forward[:, 1], reference_forward[:, 0]
    )
    yaw_offset = wrap_to_pi(self.robot.data.heading_w[ids] - reference_yaw)
    self._loop_yaw_offset[ids] = yaw_offset
    reference_xy = rotate_planar(
      self._root_pos[target_clip, target_frame, :2], yaw_offset
    )
    self._root_xy_offset[ids] = (
      self.robot.data.root_link_pos_w[ids, :2] - reference_xy
    )
    self.root_height_anchor[ids] = self._root_height_ref[
      target_clip, target_frame
    ]
    self.root_height_state_anchor[ids] = (
      self.robot.data.root_link_pos_w[ids, 2]
      - self._env.scene.env_origins[ids, 2]
    )
    self.reference_transitioning[ids] = torch.any(
      torch.abs(self.q_cmd[ids] - self.q_raw[ids]) > 1.0e-5, dim=1
    )
    self._record_failure_bin_visits(ids)
    self._configure_stop_reference(ids)
    self._fill_command(ids)

    self._handoff_countdown[ids] = -1
    self.handoff_age_steps[ids] = 0
    self._schedule_handoff(ids)

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    ids = env_ids.long()
    n = len(ids)
    self._update_failure_sampling(ids)
    if self.cfg.failure_adaptive_sampling:
      self._failure_last_clip[ids] = -1
      self._failure_last_bin[ids] = -1
    rewind_mask = torch.zeros(n, device=self.device, dtype=torch.bool)
    rewind_prob = float(self.cfg.rewind_prob)
    rewind_frames = int(self.cfg.rewind_frames)
    if rewind_prob > 0.0 and rewind_frames > 0:
      term = self._env.termination_manager
      failed = term.terminated[ids]
      rewind_mask = failed & (torch.rand(n, device=self.device) < rewind_prob)

    fresh = ~rewind_mask
    if torch.any(fresh):
      fresh_ids = ids[fresh]
      nf = len(fresh_ids)
      frame_already_sampled = torch.zeros(
        nf, dtype=torch.bool, device=self.device
      )
      if self.cfg.contact_adapt_sampling and not self.cfg.evaluation_sequential_clips:
        failure_mix = self._contact_adapt_failure_mix()
        if self.cfg.contact_adapt_preserve_base_sampling_before_failure:
          failure = torch.rand(nf, device=self.device) < failure_mix
          base = ~failure
          if base.any():
            self.clip_id[fresh_ids[base]] = torch.multinomial(
              self._sample_probs, int(base.sum()), replacement=True
            )

          if failure.any():
            self._sample_failure_frames(fresh_ids[failure])
            frame_already_sampled[failure] = True

        else:
          family_mix = (1.0 - failure_mix) * (2.0 / 3.0)
          uniform_mix = 1.0 - failure_mix - family_mix
          mixture = torch.rand(nf, device=self.device)
          family = mixture < family_mix
          uniform = (mixture >= family_mix) & (
            mixture < family_mix + uniform_mix
          )
          failure = mixture >= family_mix + uniform_mix
          if family.any():
            self.clip_id[fresh_ids[family]] = torch.multinomial(
              self._sample_probs, int(family.sum()), replacement=True
            )

          if uniform.any():
            self.clip_id[fresh_ids[uniform]] = torch.randint(
              self._n_clips, (int(uniform.sum()),), device=self.device
            )

          if failure.any():
            self._sample_failure_frames(fresh_ids[failure])
            frame_already_sampled[failure] = True
      elif self.cfg.failure_adaptive_sampling and not self.cfg.evaluation_sequential_clips:
        self._sample_failure_frames(fresh_ids)
        frame_already_sampled[:] = True
      elif self.cfg.evaluation_sequential_clips:
        self.clip_id[fresh_ids] = fresh_ids.remainder(self._n_clips)
      else:
        self.clip_id[fresh_ids] = torch.multinomial(
          self._sample_probs, nf, replacement=True
        )

      needs_frame = ~frame_already_sampled
      if needs_frame.any():
        frame_ids = fresh_ids[needs_frame]
        last = torch.clamp(self._lengths[self.clip_id[frame_ids]] - 2, min=0)
        if self.cfg.start_from_zero:
          self.frame[frame_ids] = 0
        else:
          hi = torch.clamp((last * self.cfg.random_start_fraction).long(), min=0)
          self.frame[frame_ids] = (
            torch.rand(len(frame_ids), device=self.device) * (hi.float() + 1.0)
          ).long()
          self.frame[frame_ids] = torch.minimum(self.frame[frame_ids], last)

    if torch.any(rewind_mask):
      rew_ids = ids[rewind_mask]
      self.frame[rew_ids] = torch.clamp(
        self.frame[rew_ids] - rewind_frames, min=0
      )
      last = torch.clamp(self._lengths[self.clip_id[rew_ids]] - 2, min=0)
      self.frame[rew_ids] = torch.minimum(self.frame[rew_ids], last)

    self._configure_stop_reference(fresh_ids if torch.any(fresh) else ids[:0])
    if torch.any(rewind_mask):
      self._hold_steps[ids[rewind_mask]] = 0

    self.apply_reset_state(ids)
    self._record_failure_bin_visits(ids)
    self._configure_handoff(ids)

  def _contact_adapt_failure_mix(self) -> float:
    start = int(self.cfg.contact_adapt_failure_start_iteration)
    middle = int(self.cfg.contact_adapt_failure_mid_iteration)
    full = int(self.cfg.contact_adapt_failure_full_iteration)
    mid_mix = float(self.cfg.contact_adapt_failure_mid_mix)
    target_mix = float(self.cfg.contact_adapt_failure_target_mix)
    if start == middle == full == 0:
      return target_mix

    if not 0 <= start < middle < full:
      raise ValueError(
        "ContactAdapt failure sampling iterations must satisfy "
        "0 <= start < middle < full"
      )

    if not 0.0 <= mid_mix <= target_mix < 1.0:
      raise ValueError(
        "ContactAdapt failure mixes must satisfy "
        "0 <= mid_mix <= target_mix < 1"
      )

    resume_iteration = float(
      os.environ.get("GMT_CONTACT_ADAPT_RESUME_ITERATION", "0")
    )
    restored_iteration = float(self._env.common_step_counter) / 24.0
    iteration = self.cfg.contact_adapt_recovery_iteration(
      max(resume_iteration, restored_iteration)
    )
    if iteration < start:
      mix = 0.0
    elif iteration < middle:
      mix = mid_mix * (iteration - start) / (middle - start)
    elif iteration < full:
      mix = mid_mix + (target_mix - mid_mix) * (
        (iteration - middle) / (full - middle)
      )
    else:
      mix = target_mix

    self._env.extras["log"]["Metrics/contact_adapt_failure_mix"] = mix
    return mix

  def _update_command(self) -> None:
    active_handoffs = self.handoff_age_steps >= 0
    self.handoff_age_steps[active_handoffs] += 1
    last = self._lengths[self.clip_id] - 1
    if self.cfg.loop_clip:
      wrapped = self.frame >= last
      if torch.any(wrapped):
        ids = torch.nonzero(wrapped, as_tuple=False).squeeze(-1)
        clip = self.clip_id[ids]
        start = torch.zeros_like(clip)
        end = self._lengths[clip] - 1
        forward = self.robot.data.forward_vec_b[ids]
        start_fwd = quat_apply(self._root_quat[clip, start], forward)
        end_fwd = quat_apply(self._root_quat[clip, end], forward)
        start_yaw = torch.atan2(start_fwd[:, 1], start_fwd[:, 0])
        end_yaw = torch.atan2(end_fwd[:, 1], end_fwd[:, 0])
        translation, yaw_offset = advance_planar_loop_transform(
          self._root_xy_offset[ids],
          self._loop_yaw_offset[ids],
          self._root_pos[clip, start, :2],
          self._root_pos[clip, end, :2],
          start_yaw,
          end_yaw,
        )
        self._root_xy_offset[ids] = translation
        self._loop_yaw_offset[ids] = yaw_offset

      self.frame = torch.where(wrapped, torch.zeros_like(self.frame), self.frame + 1)
      q = self._q_lib[self.clip_id, self.frame]
      self.q_raw = q
      previous_q = self.q_cmd.clone()
      delta = torch.clamp(q - self.q_cmd, -self.cfg.max_dq, self.cfg.max_dq)
      self.q_cmd = self.q_cmd + delta
      self._loop_qdot_cmd = (self.q_cmd - previous_q) / self._step_dt
    else:
      holding = self.frame >= self._stop_frame
      self._hold_steps += holding.long()
      self.frame = torch.minimum(self.frame + (~holding).long(), self._stop_frame)
      q = self._q_lib[self.clip_id, self.frame]
      self.q_raw = q
      previous_q = self.q_cmd.clone()
      delta = torch.clamp(q - self.q_cmd, -self.cfg.max_dq, self.cfg.max_dq)
      self.q_cmd = self.q_cmd + delta
      self._loop_qdot_cmd = (self.q_cmd - previous_q) / self._step_dt

    self._append_rgmt_q_cmd_history()

    self.reference_transitioning = (self.handoff_age_steps >= 0) & torch.any(
      torch.abs(self.q_cmd - self.q_raw) > 1.0e-5, dim=1
    )
    self._record_failure_bin_visits(
      torch.arange(self.num_envs, device=self.device)
    )

    self._fill_command(None)

    scheduled = self._handoff_countdown > 0
    self._handoff_countdown[scheduled] -= 1
    handoff_ids = torch.nonzero(
      self._handoff_countdown == 0, as_tuple=False
    ).squeeze(-1)
    self._apply_handoff(handoff_ids)

  def _append_rgmt_q_cmd_history(self) -> None:
    if self._rgmt_q_cmd_history is None:
      return

    history = self._rgmt_q_cmd_history
    history[:, :-1].copy_(history[:, 1:].clone())
    history[:, -1].copy_(self.q_cmd)

  def _fill_command(self, env_ids: torch.Tensor | None) -> None:
    if env_ids is None:
      sl = slice(None)
      clip = self.clip_id
      frame = self.frame
      default_q = self._default_q
    else:
      sl = env_ids.long()
      clip = self.clip_id[sl]
      frame = self.frame[sl]
      default_q = self._default_q[sl]

    last = self._lengths[clip] - 1
    stop = self._stop_frame[sl]
    holding = frame >= stop
    q_parts = [self.q_cmd[sl] - default_q]
    if self.cfg.loop_clip:
      length = last + 1
      for horizon in self._future_h:
        future_q = self.q_cmd[sl]
        future_frame = frame
        for _ in range(horizon):
          future_frame = torch.remainder(future_frame + 1, length)
          raw_q = self._q_lib[clip, future_frame]
          delta = torch.clamp(
            raw_q - future_q, -self.cfg.max_dq, self.cfg.max_dq
          )
          future_q = future_q + delta

        q_parts.append(future_q - default_q)
    else:
      for horizon in self._future_h:
        future_frame = torch.minimum(frame + horizon, stop)
        q_parts.append(self._q_lib[clip, future_frame] - default_q)

    self.qdot_ref[sl] = self._loop_qdot_cmd[sl]

    self.qdot_ref[sl] = torch.where(
      holding[:, None], torch.zeros_like(self.qdot_ref[sl]), self.qdot_ref[sl]
    )

    self.lin_xy_cmd[sl] = self._lin_xy[clip, frame]
    self.yaw_rate_cmd[sl] = self._yaw_rate[clip, frame]
    self.lin_xy_cmd[sl] = torch.where(
      holding[:, None], torch.zeros_like(self.lin_xy_cmd[sl]), self.lin_xy_cmd[sl]
    )
    self.yaw_rate_cmd[sl] = torch.where(
      holding, torch.zeros_like(self.yaw_rate_cmd[sl]), self.yaw_rate_cmd[sl]
    )
    quat = self._root_quat[clip, frame]
    fwd = quat_apply(quat, self.robot.data.forward_vec_b[sl])
    reference_yaw = torch.atan2(fwd[:, 1], fwd[:, 0])
    yaw = reference_yaw + self._loop_yaw_offset[sl]
    self.yaw_cmd[sl] = torch.atan2(torch.sin(yaw), torch.cos(yaw))
    self.z_cmd[sl] = self._root_pos[clip, frame, 2]
    self.grav_xy_cmd[sl] = quat_apply_inverse(
      quat, self.robot.data.gravity_vec_w[sl]
    )[:, :2]
    self.foot_pos_b_cmd[sl] = self._foot_pos_b[clip, frame]
    self.foot_vel_w_cmd[sl] = self._foot_vel_w_ref[clip, frame]
    self.foot_vel_w_cmd[sl, :, :2] = rotate_planar(
      self.foot_vel_w_cmd[sl, :, :2], self._loop_yaw_offset[sl, None]
    )
    self.foot_vel_w_cmd[sl] = torch.where(
      holding[:, None, None],
      torch.zeros_like(self.foot_vel_w_cmd[sl]),
      self.foot_vel_w_cmd[sl],
    )
    self.foot_landing_window_cmd[sl] = self._foot_landing_window[clip, frame]
    self.hand_pos_b_cmd[sl] = self._hand_pos_b[clip, frame]
    self.foot_contact_cmd[sl] = self._foot_contact[clip, frame]
    root_xy = rotate_planar(
      self._root_pos[clip, frame, :2], self._loop_yaw_offset[sl]
    )
    self.root_xy_cmd[sl] = root_xy + self._root_xy_offset[sl]
    self.root_height_cmd[sl] = self._root_height_ref[clip, frame]
    self.root_height_delta_cmd[sl] = (
      self.root_height_cmd[sl] - self.root_height_anchor[sl]
    )
    self.root_vz_cmd[sl] = self._root_vz_ref[clip, frame]
    self.root_ang_vel_cmd[sl] = self._root_ang_vel_ref[clip, frame]
    self.root_vz_cmd[sl] = torch.where(
      holding, torch.zeros_like(self.root_vz_cmd[sl]), self.root_vz_cmd[sl]
    )
    self.root_ang_vel_cmd[sl] = torch.where(
      holding[:, None],
      torch.zeros_like(self.root_ang_vel_cmd[sl]),
      self.root_ang_vel_cmd[sl],
    )
    self.vertical_valid_cmd[sl] = self._vertical_valid[clip, frame]
    if self._rgmt_command_context_buf is not None:
      self._fill_rgmt_command_context(sl, clip, frame, last, default_q)

    self.command_buf[sl] = torch.cat(
      [
        *q_parts,
        self.lin_xy_cmd[sl],
        self.yaw_rate_cmd[sl, None],
        self.z_cmd[sl, None],
      ],
      dim=-1,
    )

  def _fill_rgmt_command_context(
    self,
    destination: slice | torch.Tensor,
    clip: torch.Tensor,
    frame: torch.Tensor,
    last: torch.Tensor,
    default_q: torch.Tensor,
  ) -> None:
    """Fill the paper's 21-frame [v, omega, gravity, q_ref] command tokens."""
    if self._rgmt_command_context_buf is None or self._root_lin_vel_b_ref is None:
      raise RuntimeError("RGMT command buffers are not initialized")

    context_frames = frame[:, None] + self._rgmt_context_offsets[None, :]
    if self.cfg.loop_clip:
      context_frames = torch.remainder(context_frames, (last + 1)[:, None])
    else:
      context_frames = torch.maximum(
        context_frames, torch.zeros_like(context_frames)
      )
      context_frames = torch.minimum(context_frames, last[:, None])

    context_clip = clip[:, None].expand_as(context_frames)
    linear_velocity = self._root_lin_vel_b_ref[context_clip, context_frames]
    angular_velocity = self._root_ang_vel_ref[context_clip, context_frames]
    reference_quat = self._root_quat[context_clip, context_frames]
    gravity_w = self.robot.data.gravity_vec_w[destination]
    gravity_w = gravity_w[:, None, :].expand(-1, context_frames.shape[1], -1)
    gravity_b = quat_apply_inverse(
      reference_quat.reshape(-1, 4), gravity_w.reshape(-1, 3)
    ).reshape_as(gravity_w)
    joint_position = self._q_lib[context_clip, context_frames]
    if self._rgmt_q_cmd_history is not None:
      joint_position = joint_position.clone()
      joint_position[:, : self._rgmt_command_half_window + 1] = (
        self._rgmt_q_cmd_history[destination]
      )
      future_q = self.q_cmd[destination].clone()
      future_frame = frame.clone()
      stop = self._stop_frame[destination]
      for offset in range(1, self._rgmt_command_half_window + 1):
        if self.cfg.loop_clip:
          future_frame = torch.remainder(future_frame + 1, last + 1)
        else:
          future_frame = torch.minimum(future_frame + 1, stop)

        raw_q = self._q_lib[clip, future_frame]
        delta = torch.clamp(
          raw_q - future_q, -self.cfg.max_dq, self.cfg.max_dq
        )
        future_q = future_q + delta
        joint_position[:, self._rgmt_command_half_window + offset] = future_q

    joint_position = joint_position - default_q[:, None, :]
    self._rgmt_command_context_buf[destination] = torch.cat(
      (linear_velocity, angular_velocity, gravity_b, joint_position), dim=-1
    )

  def _seed_last_action(self, env_ids: torch.Tensor, q: torch.Tensor) -> None:
    # Reference-residual action: offset is q_ref, so raw≈0 at perfect track.
    del q
    act = self._env.action_manager.get_term("joint_pos")
    act._raw_actions[env_ids] = 0.0
    cmd = self
    act._offset = cmd.select_joint_values(cmd.q_cmd, act._target_ids)
    n = act._num_targets
    act._processed_actions[env_ids, :n] = act._offset[env_ids]
    if hasattr(act, "_tau_ff"):
      act._processed_actions[env_ids, n:] = 0.0
      act._tau_ff[env_ids] = 0.0
      act._tau_ff_norm[env_ids] = 0.0
    if getattr(act.cfg, "v_des_from_ref", False):
      act._v_des[env_ids] = cmd.select_joint_values(
        self.qdot_ref, act._target_ids
      )[env_ids]

    act.apply_actions()

  def _update_metrics(self) -> None:
    q = self.robot.data.joint_pos[:, self._joint_ids]
    self.metrics["joint_err"] = torch.mean(torch.abs(q - self.q_cmd), dim=-1)
    self.metrics["adaptive_err"] = self._adaptive_error()
    if self.cfg.adaptive_sampling:
      self._adaptive_accumulate()

  def _adaptive_error(self) -> torch.Tensor:
    joint_error = self.metrics["joint_err"]
    if self.cfg.adaptive_error_mode == "joint":
      return joint_error

    lin_xy_error = torch.linalg.norm(
      self.robot.data.root_link_lin_vel_b[:, :2] - self.lin_xy_cmd, dim=-1
    )
    yaw_rate_error = torch.abs(
      self.robot.data.root_link_ang_vel_b[:, 2] - self.yaw_rate_cmd
    )
    heading_delta = self.robot.data.heading_w - self.yaw_cmd
    heading_error = torch.abs(torch.atan2(torch.sin(heading_delta), torch.cos(heading_delta)))
    root_height = (
      self.robot.data.root_link_pos_w[:, 2] - self._env.scene.env_origins[:, 2]
    )
    height_error = torch.abs(root_height - self.root_height_cmd)
    feet = self._env.scene["feet_ground_contact"].data.found
    if feet is None:
      raise RuntimeError("feet_ground_contact.found is required for composite adaptive error")

    actual_contact = feet.reshape(self.num_envs, -1)
    if actual_contact.shape[1] < 2:
      raise RuntimeError(
        f"feet_ground_contact has {actual_contact.shape[1]} entries, expected 2"
      )

    contact_error = torch.mean(
      torch.abs(actual_contact[:, :2].float() - self.foot_contact_cmd), dim=-1
    )
    return weighted_normalized_error(
      (
        joint_error,
        lin_xy_error,
        yaw_rate_error,
        heading_error,
        height_error,
        contact_error,
      ),
      self.cfg.adaptive_composite_scales,
      self.cfg.adaptive_composite_weights,
    )

  def _adaptive_accumulate(self) -> None:
    """Accumulate per-clip joint error and periodically recompute sampling probs."""
    err = self.metrics["adaptive_err"].detach()
    clip = self.clip_id.detach()
    # Scatter-add error and count into per-clip buckets.
    err_sum = torch.zeros(self._n_clips, device=self.device).scatter_add_(0, clip, err)
    cnt = torch.zeros(self._n_clips, device=self.device).scatter_add_(
      0, clip, torch.ones_like(err)
    )
    # EMA update only for clips that appeared this step.
    active = cnt > 0
    step_err = torch.where(active, err_sum / cnt.clamp(min=1), self._clip_err_ema)
    decay = float(self.cfg.adaptive_ema_decay)
    self._clip_err_ema = torch.where(
      active,
      decay * self._clip_err_ema + (1.0 - decay) * step_err,
      self._clip_err_ema,
    )
    self._clip_err_count += cnt.long()
    self._adaptive_step += 1

    interval = int(self.cfg.adaptive_update_interval)
    if self._adaptive_step % interval == 0:
      self._recompute_adaptive_probs()

  def _recompute_adaptive_probs(self) -> None:
    """Blend static base probs with online-error-weighted hard probs."""
    eps = 1e-6
    beta = float(self.cfg.adaptive_beta)
    alpha = float(self.cfg.adaptive_alpha)
    n = self._n_clips
    uniform_floor = float(self.cfg.adaptive_min_prob_scale) / n

    hard_score = (self._clip_err_ema + eps) ** beta
    if self.cfg.family_balanced_sampling and self._family_indices:
      # Within-family adaptive; category budgets stay fixed.
      p_hard = self._probs_from_family_weights(hard_score)
    else:
      p_hard = hard_score / hard_score.sum()
      p_hard = torch.clamp(p_hard, min=uniform_floor)
      p_hard = p_hard / p_hard.sum()

    self._sample_probs = (1.0 - alpha) * self._sample_probs_base + alpha * p_hard

    # Keep training logs focused on iteration/metrics.

  def _debug_vis_impl(self, visualizer: "DebugVisualizer") -> None:
    env_indices = visualizer.get_env_indices(self.num_envs)
    if not env_indices:
      return

    if self._ghost_model is None:
      self._ghost_model = copy.deepcopy(self._env.sim.mj_model)
      self._ghost_model.geom_rgba[:] = np.array(self.cfg.ghost_color, dtype=np.float32)

    indexing = self.robot.indexing
    free_q = indexing.free_joint_q_adr.cpu().numpy()
    joint_q = indexing.joint_q_adr[self._joint_ids].cpu().numpy()
    mocap_id = indexing.mocap_id
    origins = self._env.scene.env_origins
    for batch in env_indices:
      clip = int(self.clip_id[batch].item())
      frame = int(self.frame[batch].item())
      qpos = np.zeros(self._env.sim.mj_model.nq, dtype=np.float64)
      root = self._root_pos[clip, frame].clone()
      baked = self._mocap_root_baked.detach().cpu().numpy()
      loop_yaw = self._loop_yaw_offset[batch]
      root[:2] = rotate_planar(root[:2], loop_yaw)
      root[:2] = root[:2] + self._root_xy_offset[batch]
      root[2] = root[2] + origins[batch, 2]
      pos = root.detach().cpu().numpy() - baked
      if len(free_q) >= 7:
        pos = root.detach().cpu().numpy()
      pos[1] += float(self.cfg.ghost_y_offset)
      half_yaw = 0.5 * loop_yaw
      yaw_quat = torch.stack(
        (
          torch.cos(half_yaw),
          torch.zeros_like(half_yaw),
          torch.zeros_like(half_yaw),
          torch.sin(half_yaw),
        )
      )
      quat = quat_mul(yaw_quat, self._root_quat[clip, frame])
      quat = quat.detach().cpu().numpy()
      qpos[joint_q] = self.q_cmd[batch].detach().cpu().numpy()
      label = f"gmt_ref_{batch}"
      if len(free_q) >= 7:
        qpos[free_q[0:3]] = pos
        qpos[free_q[3:7]] = quat
        visualizer.add_ghost_mesh(qpos, model=self._ghost_model, label=label)
      elif mocap_id is not None:
        visualizer.add_ghost_mesh(
          qpos,
          model=self._ghost_model,
          mocap_pos=pos,
          mocap_quat=quat,
          label=label,
        )
      else:
        visualizer.add_ghost_mesh(qpos, model=self._ghost_model, label=label)
