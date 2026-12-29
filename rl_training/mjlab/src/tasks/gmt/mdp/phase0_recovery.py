"""Real-data-guided Phase 0 entry recovery for H2 GMT."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from .actions import (
  ContactAdaptFullTargetAction,
  ContactAdaptFullTargetActionCfg,
  JointPositionRefResidualAction,
  JointPositionRefResidualActionCfg,
)
from .commands import GmtMotionCommand, GmtMotionCommandCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


@dataclass(kw_only=True)
class Phase0GmtMotionCommandCfg(GmtMotionCommandCfg):
  """Hold the sampled first frame before normal motion playback."""

  phase0_hold_time_range_s: tuple[float, float] = (2.0, 3.0)
  phase0_episode_probability: float = 1.0
  phase0_reset_root_rpy_noise_rad: tuple[float, float, float] = (
    0.006,
    0.006,
    0.010,
  )

  def build(self, env: ManagerBasedRlEnv) -> Phase0GmtMotionCommand:
    return Phase0GmtMotionCommand(self, env)


class Phase0GmtMotionCommand(GmtMotionCommand):
  """Expose a deployment-like static first-frame phase, then release it."""

  cfg: Phase0GmtMotionCommandCfg

  def __init__(self, cfg: Phase0GmtMotionCommandCfg, env: ManagerBasedRlEnv):
    low, high = cfg.phase0_hold_time_range_s
    if low < 0.0 or high < low:
      raise ValueError("phase0 hold time must satisfy 0 <= low <= high")

    if not 0.0 <= cfg.phase0_episode_probability <= 1.0:
      raise ValueError("phase0 episode probability must be between 0 and 1")

    self._phase0_selected = torch.zeros(
      env.num_envs, dtype=torch.bool, device=env.device
    )
    self._phase0_steps_remaining = torch.zeros(
      env.num_envs, dtype=torch.long, device=env.device
    )
    self._phase0_active = torch.zeros(
      env.num_envs, dtype=torch.bool, device=env.device
    )

    super().__init__(cfg, env)

  @property
  def phase0_active(self) -> torch.Tensor:
    return self._phase0_active

  @property
  def reference_holding(self) -> torch.Tensor:
    return super().reference_holding | self._phase0_active

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    ids = env_ids.long()
    self._phase0_active[ids] = False
    self._phase0_selected[ids] = (
      torch.rand(len(ids), device=self.device)
      < float(self.cfg.phase0_episode_probability)
    )
    super()._resample_command(ids)

    selected_ids = ids[self._phase0_selected[ids]]
    self._phase0_steps_remaining[ids] = 0
    self._phase0_steps_remaining[selected_ids] = self._sample_hold_steps(
      len(selected_ids), self.cfg.phase0_hold_time_range_s
    )
    self._phase0_active[ids] = self._phase0_steps_remaining[ids] > 0
    if len(selected_ids) > 0:
      self.frame[selected_ids] = 0
      self._configure_stop_reference(selected_ids)
      robust_rpy_noise = self.cfg.reset_root_rpy_noise_rad
      self.cfg.reset_root_rpy_noise_rad = (
        self.cfg.phase0_reset_root_rpy_noise_rad
      )
      try:
        self.apply_reset_state(selected_ids)
      finally:
        self.cfg.reset_root_rpy_noise_rad = robust_rpy_noise

      self._configure_handoff(selected_ids)

    self._fill_command(ids)

  def _empirical_root_offset_mask(
    self, env_ids: torch.Tensor
  ) -> torch.Tensor:
    return self._phase0_selected[env_ids].to(self._root_quat.dtype)

  def _update_command(self) -> None:
    self._phase0_active.copy_(self._phase0_steps_remaining > 0)
    active = self._phase0_active.clone()
    saved_frame = self.frame[active].clone()
    saved_q_raw = self.q_raw[active].clone()
    saved_q_cmd = self.q_cmd[active].clone()

    super()._update_command()
    if torch.any(active):
      self.frame[active] = saved_frame
      self.q_raw[active] = saved_q_raw
      self.q_cmd[active] = saved_q_cmd
      self._loop_qdot_cmd[active] = 0.0
      if self._rgmt_q_cmd_history is not None:
        self._rgmt_q_cmd_history[active] = saved_q_cmd[:, None, :]

      self._fill_command(None)
      self._phase0_steps_remaining[active] -= 1

    log = self._env.extras.setdefault("log", {})
    log["Metrics/phase0_active_fraction"] = self._phase0_active.float().mean()

  def _fill_command(self, env_ids: torch.Tensor | None) -> None:
    super()._fill_command(env_ids)
    if not hasattr(self, "_phase0_active"):
      return

    if env_ids is None:
      ids = torch.arange(self.num_envs, device=self.device)
    else:
      ids = env_ids.long()

    active_ids = ids[self._phase0_active[ids]]
    if len(active_ids) == 0:
      return

    q_relative = self.q_cmd[active_ids] - self._default_q[active_ids]
    repeated_q = q_relative.repeat(1, 1 + len(self._future_h))
    command_tail = self.command_buf[active_ids, -4:].clone()
    command_tail[:, :3] = 0.0
    self.command_buf[active_ids] = torch.cat((repeated_q, command_tail), dim=-1)
    self.qdot_ref[active_ids] = 0.0
    self.lin_xy_cmd[active_ids] = 0.0
    self.yaw_rate_cmd[active_ids] = 0.0
    self.foot_vel_w_cmd[active_ids] = 0.0
    self.root_vz_cmd[active_ids] = 0.0
    self.root_ang_vel_cmd[active_ids] = 0.0
    if self._rgmt_command_context_buf is not None:
      context = self._rgmt_command_context_buf[active_ids]
      context[..., :6] = 0.0
      context[..., 9:] = q_relative[:, None, :]


@dataclass(kw_only=True)
class Phase0ContactAdaptFullTargetActionCfg(ContactAdaptFullTargetActionCfg):
  """Apply measured left/right ankle response only during Phase 0."""

  phase0_ankle_joint_names: tuple[str, ...] = (
    "left_ankle_roll_joint",
    "left_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "right_ankle_pitch_joint",
  )
  phase0_ankle_response_gain: tuple[float, ...] = (
    0.7304,
    0.8876,
    0.9380,
    0.9696,
  )
  phase0_ankle_time_constant_s: tuple[float, ...] = (
    0.0875,
    0.0641,
    0.0743,
    0.0512,
  )
  phase0_ankle_delay_s: tuple[float, ...] = (
    0.0420,
    0.0396,
    0.0,
    0.0185,
  )
  phase0_control_authority_range: tuple[float, float] = (0.95, 1.05)

  def build(self, env: ManagerBasedRlEnv) -> Phase0ContactAdaptFullTargetAction:
    return Phase0ContactAdaptFullTargetAction(self, env)


class Phase0ContactAdaptFullTargetAction(ContactAdaptFullTargetAction):
  """First-order ankle target proxy fitted from raw sweep observations."""

  cfg: Phase0ContactAdaptFullTargetActionCfg

  def __init__(
    self,
    cfg: Phase0ContactAdaptFullTargetActionCfg,
    env: ManagerBasedRlEnv,
  ):
    super().__init__(cfg, env)
    widths = {
      len(cfg.phase0_ankle_joint_names),
      len(cfg.phase0_ankle_response_gain),
      len(cfg.phase0_ankle_time_constant_s),
      len(cfg.phase0_ankle_delay_s),
    }
    if widths != {4}:
      raise ValueError("Phase 0 ankle response requires four aligned values")

    low, high = cfg.phase0_control_authority_range
    if not 0.0 < low <= high:
      raise ValueError("Phase 0 control authority range must be positive")

    missing = [
      name for name in cfg.phase0_ankle_joint_names
      if name not in self._target_index
    ]
    if missing:
      raise ValueError(f"Phase 0 ankle joints are missing from the action: {missing}")

    self._phase0_ankle_ids = torch.tensor(
      [self._target_index[name] for name in cfg.phase0_ankle_joint_names],
      dtype=torch.long,
      device=self.device,
    )
    self._phase0_gain = torch.tensor(
      cfg.phase0_ankle_response_gain, device=self.device
    )
    self._phase0_tau = torch.tensor(
      cfg.phase0_ankle_time_constant_s, device=self.device
    )
    delay = torch.tensor(cfg.phase0_ankle_delay_s, device=self.device)
    self._phase0_delay_frames = torch.round(delay / self._env.step_dt).long()
    depth = int(self._phase0_delay_frames.max().item()) + 1
    self._phase0_target_buffer = torch.zeros(
      depth, self.num_envs, 4, device=self.device
    )
    self._phase0_buffer_pointer = -1
    self._phase0_filtered_target = torch.zeros(
      self.num_envs, 4, device=self.device
    )
    self._phase0_anchor = torch.zeros_like(self._phase0_filtered_target)
    self._phase0_was_active = torch.zeros(
      self.num_envs, dtype=torch.bool, device=self.device
    )
    self._phase0_control_authority = torch.ones(
      self.num_envs, 1, device=self.device
    )
    self._sample_phase0_control_authority(torch.arange(
      self.num_envs, device=self.device
    ))

  def _sample_phase0_control_authority(self, env_ids: torch.Tensor) -> None:
    low, high = self.cfg.phase0_control_authority_range
    self._phase0_control_authority[env_ids] = low + (
      high - low
    ) * torch.rand(len(env_ids), 1, device=self.device)

  def process_actions(self, actions: torch.Tensor) -> None:
    super().process_actions(actions)
    command = self._env.command_manager.get_term(self.cfg.command_name)
    active = getattr(command, "phase0_active", None)
    if active is None:
      return

    active = active.to(device=self.device, dtype=torch.bool)
    entering = active & ~self._phase0_was_active
    current = self._entity.data.joint_pos[:, self._target_ids][
      :, self._phase0_ankle_ids
    ]
    baseline = self.applied_q_des[:, self._phase0_ankle_ids].clone()
    self._phase0_buffer_pointer = (
      self._phase0_buffer_pointer + 1
    ) % self._phase0_target_buffer.shape[0]
    if torch.any(entering):
      self._phase0_target_buffer[:, entering] = current[entering]
      self._phase0_filtered_target[entering] = current[entering]
      self._phase0_anchor[entering] = current[entering]

    self._phase0_target_buffer[self._phase0_buffer_pointer] = baseline
    delayed = torch.empty_like(baseline)
    for joint_index, delay_frames in enumerate(self._phase0_delay_frames):
      buffer_index = (
        self._phase0_buffer_pointer - int(delay_frames.item())
      ) % self._phase0_target_buffer.shape[0]
      delayed[:, joint_index] = self._phase0_target_buffer[
        buffer_index, :, joint_index
      ]

    alpha = 1.0 - torch.exp(-self._env.step_dt / self._phase0_tau)
    self._phase0_filtered_target.add_(
      alpha * (delayed - self._phase0_filtered_target)
    )
    effective = self._phase0_anchor + (
      self._phase0_gain[None, :]
      * self._phase0_control_authority
      * (self._phase0_filtered_target - self._phase0_anchor)
    )
    ankle_target = self.applied_q_des[:, self._phase0_ankle_ids]
    ankle_target.copy_(torch.where(active[:, None], effective, ankle_target))
    self._phase0_was_active.copy_(active)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    super().reset(env_ids)
    if env_ids is None:
      ids = torch.arange(self.num_envs, device=self.device)
    elif isinstance(env_ids, slice):
      ids = torch.arange(self.num_envs, device=self.device)[env_ids]
    else:
      ids = env_ids.long()

    self._phase0_target_buffer[:, ids] = 0.0
    self._phase0_filtered_target[ids] = 0.0
    self._phase0_anchor[ids] = 0.0
    self._phase0_was_active[ids] = False
    self._sample_phase0_control_authority(ids)


@dataclass(kw_only=True)
class Phase0ResidualActionCfg(JointPositionRefResidualActionCfg):
  """Residual GMT action with short target delay and Phase 0 ankle response."""

  phase0_ankle_joint_names: tuple[str, ...] = (
    "left_ankle_roll_joint",
    "left_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "right_ankle_pitch_joint",
  )
  phase0_ankle_response_gain: tuple[float, ...] = (
    0.7304,
    0.8876,
    0.9380,
    0.9696,
  )
  phase0_ankle_time_constant_s: tuple[float, ...] = (
    0.0875,
    0.0641,
    0.0743,
    0.0512,
  )
  phase0_ankle_delay_s: tuple[float, ...] = (
    0.0420,
    0.0396,
    0.0,
    0.0185,
  )
  phase0_control_authority_range: tuple[float, float] = (0.95, 1.05)
  target_delay_probabilities: tuple[float, ...] = (0.70, 0.28, 0.02)

  def build(self, env: ManagerBasedRlEnv) -> Phase0ResidualAction:
    return Phase0ResidualAction(self, env)


class Phase0ResidualAction(JointPositionRefResidualAction):
  """Preserve residual policy I/O while modeling the measured entry response."""

  cfg: Phase0ResidualActionCfg

  def __init__(self, cfg: Phase0ResidualActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    widths = {
      len(cfg.phase0_ankle_joint_names),
      len(cfg.phase0_ankle_response_gain),
      len(cfg.phase0_ankle_time_constant_s),
      len(cfg.phase0_ankle_delay_s),
    }
    if widths != {4}:
      raise ValueError("Phase 0 residual ankle response requires four values")

    low, high = cfg.phase0_control_authority_range
    if not 0.0 < low <= high:
      raise ValueError("Phase 0 control authority range must be positive")

    probabilities = torch.tensor(
      cfg.target_delay_probabilities, dtype=torch.float, device=self.device
    )
    if len(probabilities) == 0 or torch.any(probabilities < 0.0):
      raise ValueError("Target delay probabilities must be non-negative")

    if not torch.isclose(probabilities.sum(), torch.tensor(1.0, device=self.device)):
      raise ValueError("Target delay probabilities must sum to one")

    missing = [
      name for name in cfg.phase0_ankle_joint_names
      if name not in self._target_names
    ]
    if missing:
      raise ValueError(f"Phase 0 ankle joints are missing: {missing}")

    self._delay_probabilities = probabilities
    self._target_delay_frames = torch.zeros(
      self.num_envs, dtype=torch.long, device=self.device
    )
    self._target_delay_buffer = torch.zeros(
      len(probabilities), self.num_envs, self.action_dim, device=self.device
    )
    self._target_delay_pointer = -1
    self._target_delay_initialized = torch.zeros(
      self.num_envs, dtype=torch.bool, device=self.device
    )
    self._phase0_ankle_ids = torch.tensor(
      [self._target_names.index(name) for name in cfg.phase0_ankle_joint_names],
      dtype=torch.long,
      device=self.device,
    )
    self._phase0_gain = torch.tensor(
      cfg.phase0_ankle_response_gain, device=self.device
    )
    self._phase0_tau = torch.tensor(
      cfg.phase0_ankle_time_constant_s, device=self.device
    )
    ankle_delay = torch.tensor(cfg.phase0_ankle_delay_s, device=self.device)
    self._phase0_delay_frames = torch.round(
      ankle_delay / self._env.step_dt
    ).long()
    ankle_depth = int(self._phase0_delay_frames.max().item()) + 1
    self._phase0_target_buffer = torch.zeros(
      ankle_depth, self.num_envs, 4, device=self.device
    )
    self._phase0_buffer_pointer = -1
    self._phase0_filtered_target = torch.zeros(
      self.num_envs, 4, device=self.device
    )
    self._phase0_anchor = torch.zeros_like(self._phase0_filtered_target)
    self._phase0_was_active = torch.zeros(
      self.num_envs, dtype=torch.bool, device=self.device
    )
    self._phase0_control_authority = torch.ones(
      self.num_envs, 1, device=self.device
    )
    all_ids = torch.arange(self.num_envs, device=self.device)
    self._sample_randomization(all_ids)

  def _sample_randomization(self, env_ids: torch.Tensor) -> None:
    low, high = self.cfg.phase0_control_authority_range
    self._phase0_control_authority[env_ids] = low + (
      high - low
    ) * torch.rand(len(env_ids), 1, device=self.device)
    self._target_delay_frames[env_ids] = torch.multinomial(
      self._delay_probabilities, len(env_ids), replacement=True
    )

  def process_actions(self, actions: torch.Tensor) -> None:
    super().process_actions(actions)
    target = self._processed_actions.clone()
    command = self._env.command_manager.get_term(self.cfg.command_name)
    active = getattr(command, "phase0_active", None)
    if active is None:
      return

    active = active.to(device=self.device, dtype=torch.bool)
    uninitialized = ~self._target_delay_initialized
    if torch.any(uninitialized):
      self._target_delay_buffer[:, uninitialized] = target[uninitialized]
      self._target_delay_initialized[uninitialized] = True

    self._target_delay_pointer = (
      self._target_delay_pointer + 1
    ) % self._target_delay_buffer.shape[0]
    self._target_delay_buffer[self._target_delay_pointer] = target
    read_index = (
      self._target_delay_pointer - self._target_delay_frames
    ) % self._target_delay_buffer.shape[0]
    env_index = torch.arange(self.num_envs, device=self.device)
    delayed_target = self._target_delay_buffer[read_index, env_index]
    self._processed_actions.copy_(
      torch.where(active[:, None], delayed_target, target)
    )
    entering = active & ~self._phase0_was_active
    current = self._entity.data.joint_pos[:, self._target_ids][
      :, self._phase0_ankle_ids
    ]
    ankle_target = delayed_target[:, self._phase0_ankle_ids]
    self._phase0_buffer_pointer = (
      self._phase0_buffer_pointer + 1
    ) % self._phase0_target_buffer.shape[0]
    if torch.any(entering):
      self._phase0_target_buffer[:, entering] = current[entering]
      self._phase0_filtered_target[entering] = current[entering]
      self._phase0_anchor[entering] = current[entering]

    self._phase0_target_buffer[self._phase0_buffer_pointer] = ankle_target
    delayed_ankle = torch.empty_like(ankle_target)
    for joint_index, delay_frames in enumerate(self._phase0_delay_frames):
      buffer_index = (
        self._phase0_buffer_pointer - int(delay_frames.item())
      ) % self._phase0_target_buffer.shape[0]
      delayed_ankle[:, joint_index] = self._phase0_target_buffer[
        buffer_index, :, joint_index
      ]

    alpha = 1.0 - torch.exp(-self._env.step_dt / self._phase0_tau)
    self._phase0_filtered_target.add_(
      alpha * (delayed_ankle - self._phase0_filtered_target)
    )
    effective = self._phase0_anchor + (
      self._phase0_gain[None, :]
      * self._phase0_control_authority
      * (self._phase0_filtered_target - self._phase0_anchor)
    )
    output = self._processed_actions[:, self._phase0_ankle_ids]
    output.copy_(torch.where(active[:, None], effective, output))
    self._phase0_was_active.copy_(active)

    log = self._env.extras.setdefault("log", {})
    log["Metrics/target_delay_mean_frames"] = (
      self._target_delay_frames.float().mean()
    )

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    super().reset(env_ids)
    if env_ids is None:
      ids = torch.arange(self.num_envs, device=self.device)
    elif isinstance(env_ids, slice):
      ids = torch.arange(self.num_envs, device=self.device)[env_ids]
    else:
      ids = env_ids.long()

    self._target_delay_buffer[:, ids] = 0.0
    self._target_delay_initialized[ids] = False
    self._phase0_target_buffer[:, ids] = 0.0
    self._phase0_filtered_target[ids] = 0.0
    self._phase0_anchor[ids] = 0.0
    self._phase0_was_active[ids] = False
    self._sample_randomization(ids)
