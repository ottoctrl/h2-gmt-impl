"""Coherent estimator-level actor observations for GMT sim-to-real training."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.utils.lab_api.math import (
  quat_apply_inverse,
  quat_from_euler_xyz,
  wrap_to_pi,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers.observation_manager import ObservationTermCfg


@dataclass(frozen=True)
class GmtEstimatorRandomizationCfg:
  """Training schedule for the shared virtual robot/reference estimator."""

  training: bool = True
  curriculum_total_steps: int = 2_400_000
  curriculum_start_step: int = 0


@dataclass(frozen=True)
class GmtEstimatorStateDrV2Cfg(GmtEstimatorRandomizationCfg):
  """State-only DR with parameters stored in the serialized environment config."""

  profile_probabilities: tuple[float, float, float, float] = (
    0.50,
    0.45,
    0.05,
    0.00,
  )
  state_lag_one_probabilities: tuple[float, float, float, float] = (
    0.00,
    0.30,
    1.00,
    0.00,
  )
  joint_position_max: tuple[float, float, float, float] = (
    0.0,
    0.0050,
    0.00625,
    0.0,
  )
  joint_velocity_max: tuple[float, float, float, float] = (
    0.0,
    0.050,
    0.0625,
    0.0,
  )
  gyro_max: tuple[float, float, float, float] = (0.0, 0.015, 0.01875, 0.0)
  orientation_max_deg: tuple[float, float, float, float] = (
    0.0,
    0.75,
    0.875,
    0.0,
  )
  base_velocity_max: tuple[float, float, float, float] = (
    0.0,
    0.050,
    0.0625,
    0.0,
  )
  gyro_bias_max: tuple[float, float, float, float] = (
    0.0,
    0.010,
    0.0125,
    0.0,
  )
  base_velocity_bias_max: tuple[float, float, float, float] = (
    0.0,
    0.030,
    0.0375,
    0.0,
  )
  xy_offset_max: tuple[float, float, float, float] = (0.0, 0.020, 0.025, 0.0)
  yaw_offset_max_deg: tuple[float, float, float, float] = (0.0, 1.0, 1.5, 0.0)
  height_offset_max: tuple[float, float, float, float] = (
    0.0,
    0.010,
    0.010,
    0.0,
  )
  xy_noise_max: tuple[float, float, float, float] = (0.0, 0.0050, 0.0075, 0.0)
  yaw_noise_max_deg: tuple[float, float, float, float] = (
    0.0,
    0.50,
    0.625,
    0.0,
  )
  height_noise_max: tuple[float, float, float, float] = (
    0.0,
    0.0050,
    0.00625,
    0.0,
  )
  cutoff_low_hz: tuple[float, float, float, float] = (
    1.0e6,
    15.0,
    12.5,
    1.0e6,
  )
  cutoff_high_hz: tuple[float, float, float, float] = (
    1.0e6,
    30.0,
    27.5,
    1.0e6,
  )
  drift_scale: tuple[float, float, float, float] = (0.0, 0.50, 0.625, 0.0)
  state_hold_probabilities: tuple[float, float, float, float] = (
    0.0,
    0.005,
    0.020,
    0.0,
  )
  measurement_noise_correlation_time_s: tuple[float, float, float, float] = (
    0.0,
    0.0,
    0.0,
    0.0,
  )


@dataclass(frozen=True)
class GmtEstimatorStateDrV5Cfg(GmtEstimatorStateDrV2Cfg):
  """No-lag, filtered estimator noise for the bounded v5 continuation."""

  profile_probabilities: tuple[float, float, float, float] = (
    0.70,
    0.25,
    0.05,
    0.00,
  )
  state_lag_one_probabilities: tuple[float, float, float, float] = (
    0.0,
    0.0,
    0.0,
    0.0,
  )
  joint_position_max: tuple[float, float, float, float] = (
    0.0,
    0.0015,
    0.0025,
    0.0,
  )
  joint_velocity_max: tuple[float, float, float, float] = (
    0.0,
    0.030,
    0.050,
    0.0,
  )
  gyro_max: tuple[float, float, float, float] = (0.0, 0.0075, 0.0125, 0.0)
  orientation_max_deg: tuple[float, float, float, float] = (
    0.0,
    0.25,
    0.40,
    0.0,
  )
  base_velocity_max: tuple[float, float, float, float] = (
    0.0,
    0.040,
    0.060,
    0.0,
  )
  gyro_bias_max: tuple[float, float, float, float] = (
    0.0,
    0.005,
    0.010,
    0.0,
  )
  base_velocity_bias_max: tuple[float, float, float, float] = (
    0.0,
    0.020,
    0.035,
    0.0,
  )
  xy_offset_max: tuple[float, float, float, float] = (0.0, 0.020, 0.030, 0.0)
  yaw_offset_max_deg: tuple[float, float, float, float] = (0.0, 0.75, 1.25, 0.0)
  height_offset_max: tuple[float, float, float, float] = (
    0.0,
    0.010,
    0.015,
    0.0,
  )
  xy_noise_max: tuple[float, float, float, float] = (0.0, 0.002, 0.004, 0.0)
  yaw_noise_max_deg: tuple[float, float, float, float] = (
    0.0,
    0.20,
    0.35,
    0.0,
  )
  height_noise_max: tuple[float, float, float, float] = (
    0.0,
    0.003,
    0.005,
    0.0,
  )
  cutoff_low_hz: tuple[float, float, float, float] = (
    1.0e6,
    15.0,
    12.5,
    1.0e6,
  )
  cutoff_high_hz: tuple[float, float, float, float] = (
    1.0e6,
    30.0,
    25.0,
    1.0e6,
  )
  drift_scale: tuple[float, float, float, float] = (0.0, 0.50, 0.75, 0.0)
  state_hold_probabilities: tuple[float, float, float, float] = (
    0.0,
    0.005,
    0.020,
    0.0,
  )
  measurement_noise_correlation_time_s: tuple[float, float, float, float] = (
    0.0,
    0.12,
    0.12,
    0.0,
  )


_STATE_DIM = 71
_REFERENCE_BASE_DIM = 163


class _GmtEstimatorState:
  """Generate one coherent estimated state and reference snapshot per env step."""

  def __init__(
    self,
    env: ManagerBasedRlEnv,
    config: GmtEstimatorRandomizationCfg,
    command_name: str,
  ) -> None:
    self.env = env
    self.config = config
    self.command_name = command_name
    self.robot: Entity = env.scene["robot"]
    self.command = env.command_manager.get_term(command_name)
    self.num_envs = env.num_envs
    self.device = env.device
    self.dt = float(env.step_dt)

    context = getattr(self.command, "_rgmt_command_context_buf", None)
    self.rgmt_dim = 0 if context is None else int(context.shape[1] * context.shape[2])
    self.reference_dim = _REFERENCE_BASE_DIM + self.rgmt_dim
    self.state_history = torch.zeros(
      self.num_envs, 3, _STATE_DIM, device=self.device
    )
    self.reference_history = torch.zeros(
      self.num_envs, 3, self.reference_dim, device=self.device
    )
    self.estimated_state = torch.zeros(
      self.num_envs, _STATE_DIM, device=self.device
    )
    self.estimated_reference = torch.zeros(
      self.num_envs, self.reference_dim, device=self.device
    )
    self.filtered_joint_velocity = torch.zeros(
      self.num_envs, 29, device=self.device
    )
    self.filtered_base_velocity = torch.zeros(
      self.num_envs, 3, device=self.device
    )
    self.profile = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
    self.state_lag = torch.zeros_like(self.profile)
    self.reference_lag = torch.zeros_like(self.profile)
    self.packet_hold_remaining = torch.zeros_like(self.profile)
    self.reference_hold_remaining = torch.zeros_like(self.profile)
    self.initialized = torch.zeros(
      self.num_envs, dtype=torch.bool, device=self.device
    )
    self.pending_reset = torch.ones_like(self.initialized)
    self.last_reset_step = torch.full_like(self.profile, -1)
    self.last_update_step = -1

    self.joint_position_std = torch.zeros(self.num_envs, device=self.device)
    self.joint_velocity_std = torch.zeros_like(self.joint_position_std)
    self.gyro_std = torch.zeros_like(self.joint_position_std)
    self.gyro_bias = torch.zeros(self.num_envs, 3, device=self.device)
    self.orientation_std = torch.zeros_like(self.joint_position_std)
    self.base_velocity_std = torch.zeros_like(self.joint_position_std)
    self.base_velocity_bias = torch.zeros(self.num_envs, 3, device=self.device)
    self.xy_offset = torch.zeros(self.num_envs, 2, device=self.device)
    self.yaw_offset = torch.zeros_like(self.joint_position_std)
    self.height_offset = torch.zeros_like(self.joint_position_std)
    self.xy_noise_std = torch.zeros_like(self.joint_position_std)
    self.yaw_noise_std = torch.zeros_like(self.joint_position_std)
    self.height_noise_std = torch.zeros_like(self.joint_position_std)
    self.xy_drift = torch.zeros_like(self.xy_offset)
    self.yaw_drift = torch.zeros_like(self.yaw_offset)
    self.base_velocity_drift = torch.zeros_like(self.base_velocity_bias)
    self.joint_velocity_cutoff = torch.full_like(self.joint_position_std, 30.0)
    self.base_velocity_cutoff = torch.full_like(self.joint_position_std, 30.0)
    self.pose_jump_step = torch.full_like(self.profile, -1)
    self.pose_jump_xy = torch.zeros_like(self.xy_offset)
    self.pose_jump_yaw = torch.zeros_like(self.yaw_offset)
    self.pose_jump_height = torch.zeros_like(self.height_offset)
    self.measurement_noise_rho = torch.zeros_like(self.joint_position_std)
    self.joint_position_noise = torch.zeros(
      self.num_envs, 29, device=self.device
    )
    self.joint_velocity_noise = torch.zeros_like(self.joint_position_noise)
    self.gyro_noise = torch.zeros(self.num_envs, 3, device=self.device)
    self.orientation_noise = torch.zeros(self.num_envs, 2, device=self.device)
    self.base_velocity_noise = torch.zeros_like(self.gyro_noise)
    self.xy_noise = torch.zeros_like(self.xy_offset)
    self.yaw_noise = torch.zeros_like(self.yaw_offset)
    self.height_noise = torch.zeros_like(self.height_offset)

    self._state_slices = {
      "base_ang_vel": slice(0, 3),
      "projected_gravity": slice(3, 6),
      "joint_pos": slice(6, 35),
      "joint_vel": slice(35, 64),
      "base_lin_vel": slice(64, 67),
      "root_xy": slice(67, 69),
      "heading": slice(69, 70),
      "root_height": slice(70, 71),
    }
    self._reference_slices = {
      "command": slice(0, 120),
      "root_xy": slice(120, 122),
      "yaw": slice(122, 123),
      "root_height": slice(123, 124),
      "root_height_anchor": slice(124, 125),
      "root_height_delta": slice(125, 126),
      "root_vz": slice(126, 127),
      "root_ang_vel": slice(127, 130),
      "gravity": slice(130, 132),
      "foot_contact": slice(132, 134),
      "qdot_ref": slice(134, 163),
      "rgmt_context": slice(163, 163 + self.rgmt_dim),
    }

    print(
      "[gmt-estimator-dr] shared coherent actor estimator enabled "
      f"training={config.training} total_steps={config.curriculum_total_steps}"
      f" start_step={config.curriculum_start_step}"
    )

  def _ids(self, env_ids: torch.Tensor | slice | None) -> torch.Tensor:
    all_ids = torch.arange(self.num_envs, device=self.device)
    if env_ids is None:
      return all_ids

    if isinstance(env_ids, slice):
      return all_ids[env_ids]

    return env_ids.to(device=self.device, dtype=torch.long)

  def _profile_values(self, values: tuple[float, float, float, float]) -> torch.Tensor:
    table = torch.tensor(values, device=self.device)
    return table[self.profile]

  def _uniform_max(self, maximum: torch.Tensor, width: int = 1) -> torch.Tensor:
    shape = (self.num_envs,) if width == 1 else (self.num_envs, width)
    samples = torch.rand(shape, device=self.device)
    if width == 1:
      return samples * maximum

    return samples * maximum[:, None]

  def _uniform_symmetric(self, maximum: torch.Tensor, width: int = 1) -> torch.Tensor:
    return 2.0 * self._uniform_max(maximum, width) - (
      maximum if width == 1 else maximum[:, None]
    )

  def _sample_profiles(self, ids: torch.Tensor) -> None:
    if not self.config.training:
      self.profile[ids] = 0
      return

    if isinstance(self.config, GmtEstimatorStateDrV2Cfg):
      probabilities = self.config.profile_probabilities
      draws = torch.rand(len(ids), device=self.device)
      cdf = torch.tensor(probabilities, device=self.device).cumsum(0)
      self.profile[ids] = torch.bucketize(draws, cdf)
      return

    progress = min(
      1.0,
      float(self.config.curriculum_start_step + self.env.common_step_counter)
      / float(max(1, self.config.curriculum_total_steps)),
    )
    if progress < 0.10:
      probabilities = (0.70, 0.30, 0.00, 0.00)
    elif progress < 0.40:
      probabilities = (0.30, 0.00, 0.60, 0.10)
    elif progress < 0.80:
      probabilities = (0.20, 0.00, 0.65, 0.15)
    else:
      probabilities = (0.35, 0.00, 0.55, 0.10)

    draws = torch.rand(len(ids), device=self.device)
    cdf = torch.tensor(probabilities, device=self.device).cumsum(0)
    self.profile[ids] = torch.bucketize(draws, cdf)

  def reset(self, env_ids: torch.Tensor | slice | None) -> None:
    ids = self._ids(env_ids)
    step = int(self.env.common_step_counter)
    fresh = self.last_reset_step[ids] != step
    ids = ids[fresh]
    if len(ids) == 0:
      return

    self.last_reset_step[ids] = step
    self._sample_profiles(ids)
    if isinstance(self.config, GmtEstimatorStateDrV2Cfg):
      one_step_probability = self._profile_values(
        self.config.state_lag_one_probabilities
      )
      self.state_lag[ids] = (
        torch.rand(len(ids), device=self.device) < one_step_probability[ids]
      ).long()
      self.reference_lag[ids] = 0
      joint_position_max = self._profile_values(self.config.joint_position_max)
      joint_velocity_max = self._profile_values(self.config.joint_velocity_max)
      gyro_max = self._profile_values(self.config.gyro_max)
      orientation_max = torch.deg2rad(
        self._profile_values(self.config.orientation_max_deg)
      )
      base_velocity_max = self._profile_values(self.config.base_velocity_max)
      gyro_bias_max = self._profile_values(self.config.gyro_bias_max)
      base_velocity_bias_max = self._profile_values(
        self.config.base_velocity_bias_max
      )
      xy_max = self._profile_values(self.config.xy_offset_max)
      yaw_max = torch.deg2rad(
        self._profile_values(self.config.yaw_offset_max_deg)
      )
      height_max = self._profile_values(self.config.height_offset_max)
      xy_noise_max = self._profile_values(self.config.xy_noise_max)
      yaw_noise_max = torch.deg2rad(
        self._profile_values(self.config.yaw_noise_max_deg)
      )
      height_noise_max = self._profile_values(self.config.height_noise_max)
      cutoff_low = self._profile_values(self.config.cutoff_low_hz)
      cutoff_high = self._profile_values(self.config.cutoff_high_hz)
      correlation_time = self._profile_values(
        self.config.measurement_noise_correlation_time_s
      )
    else:
      state_lag_max = self._profile_values((0.0, 1.0, 1.0, 1.0))
      reference_lag_max = self._profile_values((0.0, 1.0, 2.0, 2.0))
      self.state_lag[ids] = torch.floor(
        torch.rand(len(ids), device=self.device) * (state_lag_max[ids] + 1.0)
      ).long()
      self.reference_lag[ids] = torch.floor(
        torch.rand(len(ids), device=self.device) * (reference_lag_max[ids] + 1.0)
      ).long()
      joint_position_max = self._profile_values((0.0, 0.0025, 0.0050, 0.0075))
      joint_velocity_max = self._profile_values((0.0, 0.025, 0.050, 0.075))
      gyro_max = self._profile_values((0.0, 0.0075, 0.015, 0.0225))
      orientation_max = torch.deg2rad(
        self._profile_values((0.0, 0.35, 0.75, 1.00))
      )
      base_velocity_max = self._profile_values((0.0, 0.025, 0.050, 0.075))
      gyro_bias_max = self._profile_values((0.0, 0.005, 0.010, 0.015))
      base_velocity_bias_max = self._profile_values((0.0, 0.015, 0.030, 0.045))
      xy_max = self._profile_values((0.0, 0.010, 0.020, 0.030))
      yaw_max = torch.deg2rad(self._profile_values((0.0, 0.5, 1.0, 2.0)))
      height_max = self._profile_values((0.0, 0.005, 0.010, 0.010))
      xy_noise_max = self._profile_values((0.0, 0.0025, 0.0050, 0.0100))
      yaw_noise_max = torch.deg2rad(
        self._profile_values((0.0, 0.25, 0.50, 0.75))
      )
      height_noise_max = self._profile_values((0.0, 0.0025, 0.0050, 0.0075))
      cutoff_low = self._profile_values((1.0e6, 22.0, 15.0, 10.0))
      cutoff_high = self._profile_values((1.0e6, 30.0, 30.0, 25.0))
      correlation_time = torch.zeros(self.num_envs, device=self.device)

    self.joint_position_std[ids] = self._uniform_max(joint_position_max)[ids]
    self.joint_velocity_std[ids] = self._uniform_max(joint_velocity_max)[ids]
    self.gyro_std[ids] = self._uniform_max(gyro_max)[ids]
    self.orientation_std[ids] = self._uniform_max(orientation_max)[ids]
    self.base_velocity_std[ids] = self._uniform_max(base_velocity_max)[ids]
    self.gyro_bias[ids] = self._uniform_symmetric(gyro_bias_max, 3)[ids]
    self.base_velocity_bias[ids] = self._uniform_symmetric(
      base_velocity_bias_max, 3
    )[ids]
    self.xy_offset[ids] = self._uniform_symmetric(xy_max, 2)[ids]
    self.yaw_offset[ids] = self._uniform_symmetric(yaw_max)[ids]
    self.height_offset[ids] = self._uniform_symmetric(height_max)[ids]
    self.xy_noise_std[ids] = self._uniform_max(xy_noise_max)[ids]
    self.yaw_noise_std[ids] = self._uniform_max(yaw_noise_max)[ids]
    self.height_noise_std[ids] = self._uniform_max(height_noise_max)[ids]

    cutoff_draw = torch.rand(self.num_envs, device=self.device)
    cutoff = cutoff_low + cutoff_draw * (cutoff_high - cutoff_low)
    self.joint_velocity_cutoff[ids] = cutoff[ids]
    self.base_velocity_cutoff[ids] = cutoff[ids]
    rho = torch.where(
      correlation_time > 0.0,
      torch.exp(-self.dt / torch.clamp_min(correlation_time, 1.0e-6)),
      torch.zeros_like(correlation_time),
    )
    self.measurement_noise_rho[ids] = rho[ids]

    self.xy_drift[ids] = 0.0
    self.yaw_drift[ids] = 0.0
    self.base_velocity_drift[ids] = 0.0
    self.pose_jump_xy[ids] = 0.0
    self.pose_jump_yaw[ids] = 0.0
    self.pose_jump_height[ids] = 0.0
    self.joint_position_noise[ids] = 0.0
    self.joint_velocity_noise[ids] = 0.0
    self.gyro_noise[ids] = 0.0
    self.orientation_noise[ids] = 0.0
    self.base_velocity_noise[ids] = 0.0
    self.xy_noise[ids] = 0.0
    self.yaw_noise[ids] = 0.0
    self.height_noise[ids] = 0.0
    self.packet_hold_remaining[ids] = 0
    self.reference_hold_remaining[ids] = 0
    self.initialized[ids] = False
    self.pending_reset[ids] = True

    challenge = self.profile[ids] == 3
    schedule = challenge & (torch.rand(len(ids), device=self.device) < 0.15)
    self.pose_jump_step[ids] = -1
    if torch.any(schedule):
      scheduled_ids = ids[schedule]
      high = max(51, self.env.max_episode_length - 25)
      self.pose_jump_step[scheduled_ids] = torch.randint(
        25, high, (len(scheduled_ids),), device=self.device
      )

  def _raw_state(self) -> torch.Tensor:
    data = self.robot.data
    default_joint_pos = data.default_joint_pos
    default_joint_vel = data.default_joint_vel
    assert default_joint_pos is not None
    assert default_joint_vel is not None
    root_height = data.root_link_pos_w[:, 2] - self.env.scene.env_origins[:, 2]
    return torch.cat(
      (
        data.root_link_ang_vel_b,
        data.projected_gravity_b,
        data.joint_pos - default_joint_pos,
        data.joint_vel - default_joint_vel,
        data.root_link_lin_vel_b,
        data.root_link_pos_w[:, :2],
        data.heading_w[:, None],
        root_height[:, None],
      ),
      dim=-1,
    )

  def _raw_reference(self) -> torch.Tensor:
    cmd = self.command
    parts = [
      cmd.command,
      cmd.root_xy_cmd,
      cmd.yaw_cmd[:, None],
      cmd.root_height_cmd[:, None],
      cmd.root_height_anchor[:, None],
      cmd.root_height_delta_cmd[:, None],
      cmd.root_vz_cmd[:, None],
      cmd.root_ang_vel_cmd,
      cmd.grav_xy_cmd,
      cmd.foot_contact_cmd,
      cmd.qdot_ref,
    ]
    if self.rgmt_dim > 0:
      parts.append(cmd.rgmt_command_context)

    return torch.cat(parts, dim=-1)

  def _select_lag(self, history: torch.Tensor, lag: torch.Tensor) -> torch.Tensor:
    index = lag[:, None, None].expand(-1, 1, history.shape[-1])
    return history.gather(1, index).squeeze(1)

  def _advance_histories(self, raw_state: torch.Tensor, raw_reference: torch.Tensor) -> None:
    new_step = int(self.env.common_step_counter) != self.last_update_step
    pending = self.pending_reset.clone()
    if new_step:
      self.state_history[:, 2] = self.state_history[:, 1].clone()
      self.state_history[:, 1] = self.state_history[:, 0].clone()
      self.state_history[:, 0] = raw_state
      self.reference_history[:, 2] = self.reference_history[:, 1].clone()
      self.reference_history[:, 1] = self.reference_history[:, 0].clone()
      self.reference_history[:, 0] = raw_reference
      self.last_update_step = int(self.env.common_step_counter)

    if torch.any(pending):
      self.state_history[pending] = raw_state[pending, None, :]
      self.reference_history[pending] = raw_reference[pending, None, :]

  def _low_pass(
    self,
    value: torch.Tensor,
    previous: torch.Tensor,
    cutoff: torch.Tensor,
  ) -> torch.Tensor:
    alpha = 1.0 - torch.exp(-2.0 * torch.pi * cutoff * self.dt)
    return previous + alpha[:, None] * (value - previous)

  def _update_drift_and_jumps(self, active: torch.Tensor) -> None:
    if isinstance(self.config, GmtEstimatorStateDrV2Cfg):
      drift_scale = self._profile_values(self.config.drift_scale)
    else:
      drift_scale = self._profile_values((0.0, 0.25, 0.50, 0.75))
    self.xy_drift[active] += (
      torch.randn(self.num_envs, 2, device=self.device)
      * (0.0002 * drift_scale)[:, None]
    )[active]
    self.yaw_drift[active] += (
      torch.randn(self.num_envs, device=self.device)
      * torch.deg2rad(0.003 * drift_scale)
    )[active]
    self.base_velocity_drift[active] += (
      torch.randn(self.num_envs, 3, device=self.device)
      * (0.0005 * drift_scale)[:, None]
    )[active]
    self.xy_drift.clamp_(-0.03, 0.03)
    self.yaw_drift.clamp_(-0.017453292519943295, 0.017453292519943295)
    self.base_velocity_drift.clamp_(-0.03, 0.03)

    jump = active & (self.env.episode_length_buf == self.pose_jump_step)
    if torch.any(jump):
      count = int(jump.sum().item())
      self.pose_jump_xy[jump] = (2.0 * torch.rand(count, 2, device=self.device) - 1.0) * 0.03
      self.pose_jump_yaw[jump] = (
        2.0 * torch.rand(count, device=self.device) - 1.0
      ) * torch.deg2rad(torch.tensor(2.0, device=self.device))
      self.pose_jump_height[jump] = (
        2.0 * torch.rand(count, device=self.device) - 1.0
      ) * 0.01

  def _hold_mask(
    self,
    active: torch.Tensor,
    remaining: torch.Tensor,
    probabilities: tuple[float, float, float, float],
  ) -> torch.Tensor:
    hold = active & (remaining > 0)
    remaining[hold] -= 1
    probability = self._profile_values(probabilities)
    new_hold = active & ~hold & initialized_mask(self.initialized) & (
      torch.rand(self.num_envs, device=self.device) < probability
    )
    if torch.any(new_hold):
      double = torch.rand(self.num_envs, device=self.device) < 0.10
      remaining[new_hold] = double[new_hold].long()

    return hold | new_hold

  def _corrupt_state(self, delayed: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
    result = delayed.clone()
    base_ang_vel = delayed[:, self._state_slices["base_ang_vel"]]
    gravity = delayed[:, self._state_slices["projected_gravity"]]
    joint_pos = delayed[:, self._state_slices["joint_pos"]]
    joint_vel = delayed[:, self._state_slices["joint_vel"]]
    base_lin_vel = delayed[:, self._state_slices["base_lin_vel"]]

    pending = self.pending_reset
    self.filtered_joint_velocity[pending] = joint_vel[pending]
    self.filtered_base_velocity[pending] = base_lin_vel[pending]
    filtered_joint_velocity = self._low_pass(
      joint_vel, self.filtered_joint_velocity, self.joint_velocity_cutoff
    )
    filtered_base_velocity = self._low_pass(
      base_lin_vel, self.filtered_base_velocity, self.base_velocity_cutoff
    )
    self.filtered_joint_velocity[active] = filtered_joint_velocity[active]
    self.filtered_base_velocity[active] = filtered_base_velocity[active]

    def correlated_noise(
      previous: torch.Tensor,
      standard_deviation: torch.Tensor,
    ) -> torch.Tensor:
      innovation = torch.randn_like(previous) * standard_deviation[:, None]
      rho = self.measurement_noise_rho[:, None]
      candidate = rho * previous + torch.sqrt(1.0 - rho.square()) * innovation
      candidate[self.pending_reset] = innovation[self.pending_reset]
      previous[active] = candidate[active]
      return previous

    joint_position_noise = correlated_noise(
      self.joint_position_noise,
      self.joint_position_std,
    )
    joint_velocity_noise = correlated_noise(
      self.joint_velocity_noise,
      self.joint_velocity_std,
    )
    gyro_noise = correlated_noise(self.gyro_noise, self.gyro_std)
    roll_pitch = correlated_noise(
      self.orientation_noise,
      self.orientation_std,
    )
    base_velocity_noise = correlated_noise(
      self.base_velocity_noise,
      self.base_velocity_std,
    )
    xy_noise = correlated_noise(self.xy_noise, self.xy_noise_std)
    yaw_noise = correlated_noise(
      self.yaw_noise[:, None],
      self.yaw_noise_std,
    ).squeeze(-1)
    height_noise = correlated_noise(
      self.height_noise[:, None],
      self.height_noise_std,
    ).squeeze(-1)
    zero_yaw = torch.zeros(self.num_envs, device=self.device)
    orientation_error = quat_from_euler_xyz(
      roll_pitch[:, 0], roll_pitch[:, 1], zero_yaw
    )
    gravity = quat_apply_inverse(orientation_error, gravity)

    result[:, self._state_slices["base_ang_vel"]] = (
      base_ang_vel
      + self.gyro_bias
      + gyro_noise
    )
    result[:, self._state_slices["projected_gravity"]] = gravity
    result[:, self._state_slices["joint_pos"]] = (
      joint_pos + joint_position_noise
    )
    result[:, self._state_slices["joint_vel"]] = (
      filtered_joint_velocity
      + joint_velocity_noise
    )
    result[:, self._state_slices["base_lin_vel"]] = (
      filtered_base_velocity
      + self.base_velocity_bias
      + self.base_velocity_drift
      + base_velocity_noise
    )
    result[:, self._state_slices["root_xy"]] += (
      self.xy_offset + self.xy_drift + self.pose_jump_xy
      + xy_noise
    )
    result[:, self._state_slices["heading"]] = wrap_to_pi(
      result[:, self._state_slices["heading"]]
      + self.yaw_offset[:, None]
      + self.yaw_drift[:, None]
      + self.pose_jump_yaw[:, None]
      + yaw_noise[:, None]
    )
    result[:, self._state_slices["root_height"]] += (
      self.height_offset[:, None] + self.pose_jump_height[:, None]
      + height_noise[:, None]
    )
    return result

  def _corrupt_reference(self, delayed: torch.Tensor) -> torch.Tensor:
    result = delayed.clone()
    if isinstance(self.config, GmtEstimatorStateDrV2Cfg):
      return result

    command = result[:, self._reference_slices["command"]]
    probability = self._profile_values((0.0, 0.005, 0.010, 0.020))
    dropout = torch.rand(self.num_envs, device=self.device) < probability
    if torch.any(dropout):
      current_q = command[dropout, :29]
      command[dropout, 29:58] = current_q
      command[dropout, 58:87] = current_q
      command[dropout, 87:116] = current_q

    return result

  def _update(self) -> None:
    step = int(self.env.common_step_counter)
    if step == self.last_update_step and not torch.any(self.pending_reset):
      return

    new_step = step != self.last_update_step
    pending = self.pending_reset.clone()
    raw_state = self._raw_state()
    raw_reference = self._raw_reference()
    self._advance_histories(raw_state, raw_reference)
    if new_step:
      active = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
    else:
      active = pending

    self._update_drift_and_jumps(active)
    delayed_state = self._select_lag(self.state_history, self.state_lag)
    delayed_reference = self._select_lag(
      self.reference_history, self.reference_lag
    )
    state_candidate = self._corrupt_state(delayed_state, active)
    reference_candidate = self._corrupt_reference(delayed_reference)
    state_hold_probabilities = (0.0, 0.002, 0.010, 0.020)
    reference_hold_probabilities = (0.0, 0.002, 0.010, 0.020)
    if isinstance(self.config, GmtEstimatorStateDrV2Cfg):
      state_hold_probabilities = self.config.state_hold_probabilities
      reference_hold_probabilities = (0.0, 0.0, 0.0, 0.0)

    state_hold = self._hold_mask(
      active,
      self.packet_hold_remaining,
      state_hold_probabilities,
    )
    reference_hold = self._hold_mask(
      active,
      self.reference_hold_remaining,
      reference_hold_probabilities,
    )
    update_state = active & ~state_hold
    update_reference = active & ~reference_hold
    self.estimated_state[update_state] = state_candidate[update_state]
    self.estimated_reference[update_reference] = reference_candidate[update_reference]
    self.initialized[active] = True
    self.pending_reset[active] = False

  def get(self, channel: str) -> torch.Tensor:
    self._update()
    if channel in self._state_slices:
      return self.estimated_state[:, self._state_slices[channel]]
    if channel == "command":
      return self.estimated_reference[:, self._reference_slices["command"]]
    if channel == "root_targets":
      ref = self.estimated_reference
      return torch.cat(
        (
          ref[:, self._reference_slices["root_ang_vel"]],
          ref[:, self._reference_slices["root_height"]],
          ref[:, self._reference_slices["root_height_delta"]],
          ref[:, self._reference_slices["root_vz"]],
          ref[:, self._reference_slices["gravity"]],
          ref[:, self._reference_slices["foot_contact"]],
        ),
        dim=-1,
      )
    if channel == "tracking_errors":
      state = self.estimated_state
      ref = self.estimated_reference
      delta_w = (
        state[:, self._state_slices["root_xy"]]
        - ref[:, self._reference_slices["root_xy"]]
      )
      yaw = ref[:, self._reference_slices["yaw"]].squeeze(-1)
      cosine = torch.cos(yaw)
      sine = torch.sin(yaw)
      delta_ref = torch.stack(
        (
          cosine * delta_w[:, 0] + sine * delta_w[:, 1],
          -sine * delta_w[:, 0] + cosine * delta_w[:, 1],
        ),
        dim=-1,
      )
      heading = state[:, self._state_slices["heading"]].squeeze(-1)
      heading_error = wrap_to_pi(heading - yaw)
      height = state[:, self._state_slices["root_height"]]
      height_error = height - ref[:, self._reference_slices["root_height"]]
      height_delta = height - ref[:, self._reference_slices["root_height_anchor"]]
      height_delta_error = (
        height_delta - ref[:, self._reference_slices["root_height_delta"]]
      )
      gravity_error = (
        state[:, self._state_slices["projected_gravity"]][:, :2]
        - ref[:, self._reference_slices["gravity"]]
      )
      return torch.cat(
        (
          delta_ref,
          torch.sin(heading_error)[:, None],
          torch.cos(heading_error)[:, None],
          height_error,
          height_delta_error,
          gravity_error,
        ),
        dim=-1,
      )
    if channel == "rgmt_command_context":
      if self.rgmt_dim == 0:
        raise RuntimeError("RGMT context requested but command context is disabled")

      return self.estimated_reference[:, self._reference_slices["rgmt_context"]]

    raise KeyError(f"Unknown GMT estimated observation channel: {channel}")

  def action_reference(self) -> tuple[torch.Tensor, torch.Tensor]:
    """Return q/qdot from the exact reference snapshot observed by the actor."""
    self._update()
    command = self.estimated_reference[:, self._reference_slices["command"]]
    default_joint_pos = self.robot.data.default_joint_pos
    assert default_joint_pos is not None
    q_ref = command[:, :29] + default_joint_pos
    qdot_ref = self.estimated_reference[:, self._reference_slices["qdot_ref"]]
    return q_ref, qdot_ref


def initialized_mask(initialized: torch.Tensor) -> torch.Tensor:
  """Keep the hold condition explicit and easy to audit."""
  return initialized


class gmt_estimated_observation:
  """Observation facade sharing one estimator cache across all actor terms."""

  def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRlEnv) -> None:
    config = cfg.params.get("randomization_cfg")
    if not isinstance(config, GmtEstimatorRandomizationCfg):
      raise TypeError("randomization_cfg must be GmtEstimatorRandomizationCfg")

    command_name = str(cfg.params.get("command_name", "motion"))
    state = getattr(env, "_gmt_estimator_observation_state", None)
    if state is None:
      state = _GmtEstimatorState(env, config, command_name)
      setattr(env, "_gmt_estimator_observation_state", state)
    elif state.config != config or state.command_name != command_name:
      raise RuntimeError("All GMT estimated observation terms must share one config")

    self.state: _GmtEstimatorState = state

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    channel: str,
    randomization_cfg: GmtEstimatorRandomizationCfg,
    command_name: str = "motion",
  ) -> torch.Tensor:
    del env, randomization_cfg, command_name
    return self.state.get(channel)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    self.state.reset(env_ids)
