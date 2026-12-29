from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.math import quat_apply_inverse, wrap_to_pi

from .actions import JointPositionRefResidualAction

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")
_FOOT_SITE_CFG = SceneEntityCfg("robot", site_names=("left_foot", "right_foot"))
_HAND_SITE_CFG = SceneEntityCfg("robot", site_names=("left_palm", "right_palm"))


def residual_target_limit_overflow(
  env: ManagerBasedRlEnv,
  action_name: str = "joint_pos",
) -> torch.Tensor:
  """Penalize the physical-angle overflow before per-joint target clipping."""
  action = env.action_manager.get_term(action_name)
  if not isinstance(action, JointPositionRefResidualAction):
    raise TypeError(
      "Residual target-limit overflow requires reference-residual action"
    )

  if not action.cfg.clip_to_joint_limits:
    raise ValueError(
      "Residual target-limit overflow requires clip_to_joint_limits=True"
    )

  overflow = action.target_limit_overflow
  clipped = action.target_limit_clipped.float()
  env.extras["log"]["Metrics/action_target_clip_fraction"] = clipped.mean()
  env.extras["log"]["Metrics/action_target_overflow_rad_p99"] = (
    torch.quantile(overflow, 0.99)
  )
  per_joint_fraction = clipped.mean(dim=0)
  for index, name in enumerate(action._target_names):
    env.extras["log"][f"Metrics/action_target_clip/{name}"] = (
      per_joint_fraction[index]
    )

  return torch.sum(overflow.square(), dim=-1)


def bounded_action_rate_l2(
  env: ManagerBasedRlEnv,
  action_clip: float = 5.0,
) -> torch.Tensor:
  """Penalize executed action changes under the shared clipping contract."""
  if action_clip <= 0.0:
    raise ValueError("action_clip must be positive")

  delta = env.action_manager.action - env.action_manager.prev_action
  delta = torch.clamp(delta, -2.0 * action_clip, 2.0 * action_clip)
  return torch.sum(torch.square(delta), dim=1)


def handoff_action_rate_l2(
  env: ManagerBasedRlEnv,
  command_name: str = "motion",
  duration_s: float = 1.0,
  action_clip: float = 5.0,
) -> torch.Tensor:
  """Apply extra action-rate pressure during the first second after handoff."""
  if duration_s <= 0.0:
    raise ValueError("duration_s must be positive")

  cmd = env.command_manager.get_term(command_name)
  duration_steps = max(1, round(duration_s / float(env.step_dt)))
  active = (cmd.handoff_age_steps >= 0) & (
    cmd.handoff_age_steps < duration_steps
  )
  cost = bounded_action_rate_l2(env, action_clip=action_clip)
  env.extras["log"]["Metrics/handoff_active_fraction"] = torch.mean(
    active.float()
  )
  return cost * active.float()


class handoff_joint_target_rate_l2:
  """Penalize final joint-target steps above the deployment reference limit."""

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    del cfg
    self._previous_target = torch.zeros(
      env.num_envs,
      env.action_manager.get_term("joint_pos").action_dim,
      device=env.device,
    )
    self._initialized = torch.zeros(
      env.num_envs, dtype=torch.bool, device=env.device
    )

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)

    self._previous_target[env_ids] = 0.0
    self._initialized[env_ids] = False

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    command_name: str = "motion",
    action_name: str = "joint_pos",
    duration_s: float = 1.0,
    max_step_rad: float = 0.12,
  ) -> torch.Tensor:
    if duration_s <= 0.0 or max_step_rad <= 0.0:
      raise ValueError("duration_s and max_step_rad must be positive")

    cmd = env.command_manager.get_term(command_name)
    action = env.action_manager.get_term(action_name)
    target = action._processed_actions[:, : self._previous_target.shape[1]]
    new = ~self._initialized
    self._previous_target[new] = target[new]
    delta = torch.abs(target - self._previous_target)
    excess = torch.relu(delta - max_step_rad) / max_step_rad
    cost = torch.mean(torch.square(excess), dim=1)
    duration_steps = max(1, round(duration_s / float(env.step_dt)))
    active = (cmd.handoff_age_steps >= 0) & (
      cmd.handoff_age_steps < duration_steps
    )
    self._previous_target.copy_(target)
    self._initialized.fill_(True)
    env.extras["log"]["Metrics/handoff_q_des_step_mean"] = torch.mean(delta)
    env.extras["log"]["Metrics/handoff_q_des_step_max"] = torch.max(delta)
    return cost * active.float()


def root_relative_site_positions(
  site_pos_w: torch.Tensor,
  root_pos_w: torch.Tensor,
  root_quat_w: torch.Tensor,
) -> torch.Tensor:
  """Express world-space sites in the floating pelvis frame."""
  rel = site_pos_w - root_pos_w[:, None, :]
  quat = root_quat_w[:, None, :].expand(-1, rel.shape[1], -1)
  return quat_apply_inverse(quat, rel).reshape(rel.shape)


def joint_tracking_errors(
  joint_pos: torch.Tensor, joint_pos_ref: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
  """Return per-environment joint MSE and MAE under one checked contract."""
  if joint_pos.shape != joint_pos_ref.shape or joint_pos.ndim != 2:
    raise ValueError(
      "joint_pos and joint_pos_ref must have equal [env, joint] shapes, got "
      f"{tuple(joint_pos.shape)} and {tuple(joint_pos_ref.shape)}"
    )

  if joint_pos.shape[1] < 1:
    raise ValueError("joint tracking group must contain at least one joint")

  delta = joint_pos - joint_pos_ref
  return torch.mean(torch.square(delta), dim=-1), torch.mean(torch.abs(delta), dim=-1)


def track_gmt_joint_pos(
  env: ManagerBasedRlEnv,
  command_name: str = "motion",
  std: float = 0.35,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  metric_name: str | None = None,
) -> torch.Tensor:
  cmd = env.command_manager.get_term(command_name)
  asset: Entity = env.scene[asset_cfg.name]
  q = asset.data.joint_pos[:, asset_cfg.joint_ids]
  q_ref = cmd.select_joint_values(cmd.q_cmd, asset_cfg.joint_ids)
  squared_error, absolute_error = joint_tracking_errors(q, q_ref)
  if metric_name is not None:
    env.extras["log"][f"Metrics/{metric_name}_joint_err_mean"] = torch.mean(
      absolute_error
    )

  return torch.exp(-squared_error / std**2)


def track_gmt_joint_vel(
  env: ManagerBasedRlEnv,
  command_name: str = "motion",
  std: float = 1.0,
  std_speed_scale: float = 0.0,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  metric_name: str | None = None,
) -> torch.Tensor:
  """Track reference joint velocity for a selected joint group."""
  cmd = env.command_manager.get_term(command_name)
  asset: Entity = env.scene[asset_cfg.name]
  joint_vel = asset.data.joint_vel[:, asset_cfg.joint_ids]
  joint_vel_ref = cmd.select_joint_values(cmd.qdot_ref, asset_cfg.joint_ids)
  squared_error, absolute_error = joint_tracking_errors(joint_vel, joint_vel_ref)
  if metric_name is not None:
    env.extras["log"][f"Metrics/{metric_name}_joint_vel_err_mean"] = torch.mean(
      absolute_error
    )

  if std <= 0.0 or std_speed_scale < 0.0:
    raise ValueError("joint velocity std must be positive and speed scale non-negative")

  if std_speed_scale == 0.0:
    return torch.exp(-squared_error / std**2)

  sigma = std + std_speed_scale * torch.abs(joint_vel_ref)
  normalized_error = (joint_vel - joint_vel_ref) / sigma.clamp(min=1.0e-3)
  return torch.exp(-torch.mean(torch.square(normalized_error), dim=-1))


def track_gmt_lin_xy(
  env: ManagerBasedRlEnv,
  command_name: str = "motion",
  std: float = 0.2,
  std_speed_scale: float = 0.0,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Match body-frame XY root speed. std_speed_scale=0 keeps a fixed σ (4-clip knife)."""
  cmd = env.command_manager.get_term(command_name)
  asset: Entity = env.scene[asset_cfg.name]
  diff = asset.data.root_link_lin_vel_b[:, :2] - cmd.lin_xy_cmd
  dist = torch.linalg.norm(diff, dim=-1)
  ref_spd = torch.linalg.norm(cmd.lin_xy_cmd, dim=-1)
  sigma = std + float(std_speed_scale) * ref_spd
  env.extras["log"]["Metrics/lin_xy_err_mean"] = torch.mean(dist)
  return torch.exp(-torch.square(dist) / torch.square(sigma.clamp(min=1e-3)))


def track_gmt_yaw_rate(
  env: ManagerBasedRlEnv,
  command_name: str = "motion",
  std: float = 0.5,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  cmd = env.command_manager.get_term(command_name)
  asset: Entity = env.scene[asset_cfg.name]
  err = torch.square(asset.data.root_link_ang_vel_b[:, 2] - cmd.yaw_rate_cmd)
  return torch.exp(-err / std**2)


def track_gmt_heading(
  env: ManagerBasedRlEnv,
  command_name: str = "motion",
  std: float = 0.5,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Match world yaw to the reference, not only yaw rate."""
  cmd = env.command_manager.get_term(command_name)
  asset: Entity = env.scene[asset_cfg.name]
  err = wrap_to_pi(asset.data.heading_w - cmd.yaw_cmd)
  env.extras["log"]["Metrics/heading_err_mean"] = torch.mean(torch.abs(err))
  return torch.exp(-torch.square(err) / std**2)


def track_gmt_height(
  env: ManagerBasedRlEnv,
  command_name: str = "motion",
  std: float = 0.12,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  cmd = env.command_manager.get_term(command_name)
  asset: Entity = env.scene[asset_cfg.name]
  err = torch.square(asset.data.root_link_pos_w[:, 2] - cmd.z_cmd)
  return torch.exp(-err / std**2)


def track_gmt_tilt(
  env: ManagerBasedRlEnv,
  command_name: str = "motion",
  std: float = 0.15,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Match pelvis roll/pitch to the reference, not world-up."""
  cmd = env.command_manager.get_term(command_name)
  asset: Entity = env.scene[asset_cfg.name]
  err = torch.sum(
    torch.square(asset.data.projected_gravity_b[:, :2] - cmd.grav_xy_cmd), dim=-1
  )
  return torch.exp(-err / std**2)


def track_root_xy_trajectory(
  env: ManagerBasedRlEnv,
  command_name: str = "motion",
  forward_std: float = 0.30,
  lateral_std: float = 0.20,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Track reset-aligned root XY in the instantaneous reference-yaw frame."""
  cmd = env.command_manager.get_term(command_name)
  asset: Entity = env.scene[asset_cfg.name]
  delta_w = asset.data.root_link_pos_w[:, :2] - cmd.root_xy_cmd
  cosine = torch.cos(cmd.yaw_cmd)
  sine = torch.sin(cmd.yaw_cmd)
  forward = cosine * delta_w[:, 0] + sine * delta_w[:, 1]
  lateral = -sine * delta_w[:, 0] + cosine * delta_w[:, 1]
  env.extras["log"]["Metrics/root_xy_forward_err_mean"] = torch.mean(
    torch.abs(forward)
  )
  env.extras["log"]["Metrics/root_xy_lateral_err_mean"] = torch.mean(
    torch.abs(lateral)
  )
  return torch.exp(
    -torch.square(forward / forward_std) - torch.square(lateral / lateral_std)
  )


def _vertical_neutral_reward(value: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
  return valid * value + (1.0 - valid)


def track_root_height_relative(
  env: ManagerBasedRlEnv,
  command_name: str = "motion",
  std: float = 0.10,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Track pelvis height above the local plane, not raw reference world Z."""
  cmd = env.command_manager.get_term(command_name)
  asset: Entity = env.scene[asset_cfg.name]
  height = asset.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  error = height - cmd.root_height_cmd
  env.extras["log"]["Metrics/root_height_relative_err_mean"] = torch.mean(
    torch.abs(error)
  )
  reward = torch.exp(-torch.square(error / std))
  return _vertical_neutral_reward(reward, cmd.vertical_valid_cmd)


def track_root_height_delta(
  env: ManagerBasedRlEnv,
  command_name: str = "motion",
  std: float = 0.08,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Track height change since the episode anchor, preserving jumps and squats."""
  cmd = env.command_manager.get_term(command_name)
  asset: Entity = env.scene[asset_cfg.name]
  height = asset.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  delta = height - cmd.root_height_state_anchor
  error = delta - cmd.root_height_delta_cmd
  env.extras["log"]["Metrics/root_height_delta_err_mean"] = torch.mean(
    torch.abs(error)
  )
  reward = torch.exp(-torch.square(error / std))
  return _vertical_neutral_reward(reward, cmd.vertical_valid_cmd)


def track_root_vz(
  env: ManagerBasedRlEnv,
  command_name: str = "motion",
  std: float = 0.25,
  std_speed_scale: float = 0.15,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Track gravity-axis pelvis speed for crouch, takeoff, flight, and landing."""
  cmd = env.command_manager.get_term(command_name)
  asset: Entity = env.scene[asset_cfg.name]
  error = asset.data.root_link_lin_vel_w[:, 2] - cmd.root_vz_cmd
  sigma = std + std_speed_scale * torch.abs(cmd.root_vz_cmd)
  env.extras["log"]["Metrics/root_vz_err_mean"] = torch.mean(torch.abs(error))
  reward = torch.exp(-torch.square(error / sigma.clamp(min=1.0e-3)))
  return _vertical_neutral_reward(reward, cmd.vertical_valid_cmd)


def reference_vertical_phase_weight(
  root_vz_cmd: torch.Tensor,
  root_height_delta_cmd: torch.Tensor,
  vertical_valid: torch.Tensor,
  minimum_upward_speed: float = 0.30,
  minimum_positive_height: float = 0.06,
  upward_speed_scale: float = 0.25,
  positive_height_scale: float = 0.06,
) -> torch.Tensor:
  """Continuous reference-only weight for takeoff and elevated phases."""
  if (
    minimum_upward_speed < 0.0
    or minimum_positive_height < 0.0
    or upward_speed_scale <= 0.0
    or positive_height_scale <= 0.0
  ):
    raise ValueError("reference vertical phase thresholds/scales are invalid")

  takeoff = 1.0 - torch.exp(
    -torch.square(
      torch.relu(root_vz_cmd - minimum_upward_speed) / upward_speed_scale
    )
  )
  elevated = 1.0 - torch.exp(
    -torch.square(
      torch.relu(root_height_delta_cmd - minimum_positive_height)
      / positive_height_scale
    )
  )
  phase_weight = 1.0 - (1.0 - takeoff) * (1.0 - elevated)
  return vertical_valid * phase_weight


def track_reference_vertical_dynamics(
  env: ManagerBasedRlEnv,
  command_name: str = "motion",
  height_std: float = 0.08,
  vz_std: float = 0.25,
  vz_std_speed_scale: float = 0.15,
  minimum_upward_speed: float = 0.30,
  minimum_positive_height: float = 0.06,
  upward_speed_scale: float = 0.25,
  positive_height_scale: float = 0.06,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Bonus vertical tracking only when the reference takes off or is elevated.

  The gate reads reference root height/velocity only. It deliberately has no
  dependency on measured contact, contact force, or a contact estimator.
  """
  cmd = env.command_manager.get_term(command_name)
  asset: Entity = env.scene[asset_cfg.name]
  height = asset.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  height_delta = height - cmd.root_height_anchor
  height_error = height_delta - cmd.root_height_delta_cmd
  vz_error = asset.data.root_link_lin_vel_w[:, 2] - cmd.root_vz_cmd
  vz_sigma = vz_std + vz_std_speed_scale * torch.abs(cmd.root_vz_cmd)
  tracking_quality = 0.5 * (
    torch.exp(-torch.square(height_error / height_std))
    + torch.exp(-torch.square(vz_error / vz_sigma.clamp(min=1.0e-3)))
  )
  phase_weight = reference_vertical_phase_weight(
    cmd.root_vz_cmd,
    cmd.root_height_delta_cmd,
    cmd.vertical_valid_cmd,
    minimum_upward_speed=minimum_upward_speed,
    minimum_positive_height=minimum_positive_height,
    upward_speed_scale=upward_speed_scale,
    positive_height_scale=positive_height_scale,
  )
  env.extras["log"]["Metrics/reference_vertical_phase_weight_mean"] = (
    torch.mean(phase_weight)
  )
  env.extras["log"]["Metrics/reference_vertical_phase_active_fraction"] = (
    torch.mean((phase_weight > 0.1).float())
  )
  return phase_weight * tracking_quality


def track_root_ang_vel(
  env: ManagerBasedRlEnv,
  command_name: str = "motion",
  std: float = 0.35,
  std_speed_scale: float = 0.20,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Track reference-relative body angular velocity instead of penalizing motion."""
  cmd = env.command_manager.get_term(command_name)
  asset: Entity = env.scene[asset_cfg.name]
  delta = asset.data.root_link_ang_vel_b - cmd.root_ang_vel_cmd
  error = torch.linalg.norm(delta, dim=-1)
  reference_speed = torch.linalg.norm(cmd.root_ang_vel_cmd, dim=-1)
  sigma = std + std_speed_scale * reference_speed
  env.extras["log"]["Metrics/root_ang_vel_err_mean"] = torch.mean(error)
  return torch.exp(-torch.square(error / sigma.clamp(min=1.0e-3)))


def track_gmt_foot_pos(
  env: ManagerBasedRlEnv,
  command_name: str = "motion",
  std: float = 0.15,
  asset_cfg: SceneEntityCfg = _FOOT_SITE_CFG,
  stance_xy_only: bool = False,
  ref_swing_xy_only: bool = False,
  sensor_name: str = "feet_ground_contact",
  std_z: float | None = None,
) -> torch.Tensor:
  """Match feet in the pelvis frame. Local placement only; progress is track_lin_xy.

  If stance_xy_only, XY error is counted only while that foot is in contact.
  If ref_swing_xy_only (v28), XY error is counted only while the REFERENCE foot is
  swinging (mask = 1 - ref contact). This drives step length directly during the
  swing phase without penalizing planted stance feet. Both modes still track Z.
  Optional std_z changes only the pelvis-frame Z scale, retaining the mean over
  both feet and all three coordinates. None preserves the original calculation.
  """
  cmd = env.command_manager.get_term(command_name)
  asset: Entity = env.scene[asset_cfg.name]
  foot_w = asset.data.site_pos_w[:, asset_cfg.site_ids]
  foot_b = root_relative_site_positions(
    foot_w,
    asset.data.root_link_pos_w,
    asset.data.root_link_quat_w,
  )
  delta = foot_b - cmd.foot_pos_b_cmd
  delta_xy = delta[..., :2]
  if ref_swing_xy_only:
    ref_swing = 1.0 - cmd.foot_contact_cmd
    delta_xy = delta_xy * ref_swing.unsqueeze(-1)
    delta = torch.cat([delta_xy, delta[..., 2:]], dim=-1)
  elif stance_xy_only:
    contact_sensor: ContactSensor = env.scene[sensor_name]
    assert contact_sensor.data.found is not None
    in_contact = (contact_sensor.data.found > 0).float()
    delta_xy = delta_xy * in_contact.unsqueeze(-1)
    delta = torch.cat([delta_xy, delta[..., 2:]], dim=-1)

  err = torch.mean(torch.square(delta), dim=(1, 2))
  env.extras["log"]["Metrics/foot_err_mean"] = torch.mean(
    torch.linalg.norm(delta, dim=-1)
  )
  env.extras["log"]["Metrics/foot_xy_err_mean"] = torch.mean(
    torch.linalg.norm(delta_xy, dim=-1)
  )
  transition_scale = (~cmd.reference_transitioning).float()
  if std_z is not None:
    normalized = torch.cat((delta[..., :2] / std, delta[..., 2:] / std_z), dim=-1)
    return torch.exp(-torch.mean(torch.square(normalized), dim=(1, 2))) * transition_scale

  return torch.exp(-err / std**2) * transition_scale


def track_gmt_swing_foot_height(
  env: ManagerBasedRlEnv,
  command_name: str = "motion",
  std: float = 0.04,
  asset_cfg: SceneEntityCfg = _FOOT_SITE_CFG,
) -> torch.Tensor:
  """Track foot height tightly only while that reference foot is swinging."""
  if std <= 0.0:
    raise ValueError("std must be positive")

  cmd = env.command_manager.get_term(command_name)
  asset: Entity = env.scene[asset_cfg.name]
  foot_w = asset.data.site_pos_w[:, asset_cfg.site_ids]
  foot_b = root_relative_site_positions(
    foot_w,
    asset.data.root_link_pos_w,
    asset.data.root_link_quat_w,
  )
  moving_reference = (~cmd.reference_holding).float()
  swing = (1.0 - cmd.foot_contact_cmd) * moving_reference[:, None]
  height_error = torch.abs(foot_b[..., 2] - cmd.foot_pos_b_cmd[..., 2])
  score = torch.exp(-torch.square(height_error / std))
  active = torch.sum(swing, dim=1)
  reward = torch.sum(score * swing, dim=1) / torch.clamp(active, min=1.0)
  reward = reward * (active > 0.0).float()
  env.extras["log"]["Metrics/swing_foot_height_err_mean"] = (
    torch.sum(height_error * swing) / torch.clamp(torch.sum(swing), min=1.0)
  )
  env.extras["log"]["Metrics/reference_swing_fraction"] = torch.mean(swing)
  return reward


class reference_gated_feet_air_time:
  """MimicLite-style short-swing penalty, active only for reference swing feet."""

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    asset_cfg = cfg.params["asset_cfg"]
    num_feet = len(asset_cfg.site_ids)
    if num_feet != 2:
      raise ValueError(f"feet air time requires two feet, got {num_feet}")

    self._air_time = torch.zeros(env.num_envs, num_feet, device=env.device)
    self._previous_contact = torch.zeros(
      env.num_envs, num_feet, device=env.device, dtype=torch.bool
    )
    self._saw_reference_swing = torch.zeros_like(self._previous_contact)
    self._initialized = torch.zeros(
      env.num_envs, device=env.device, dtype=torch.bool
    )

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)

    self._air_time[env_ids] = 0.0
    self._previous_contact[env_ids] = False
    self._saw_reference_swing[env_ids] = False
    self._initialized[env_ids] = False

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    command_name: str = "motion",
    sensor_name: str = "feet_ground_contact",
    asset_cfg: SceneEntityCfg = _FOOT_SITE_CFG,
    threshold_s: float = 0.8,
    height_range_m: tuple[float, float] = (0.05, 0.15),
    time_factor_range: tuple[float, float] = (0.2, 1.0),
  ) -> torch.Tensor:
    if threshold_s <= 0.0:
      raise ValueError("threshold_s must be positive")

    height_low, height_high = height_range_m
    factor_low, factor_high = time_factor_range
    if height_high <= height_low or factor_high < factor_low or factor_low < 0.0:
      raise ValueError("invalid feet air-time height or time-factor range")

    cmd = env.command_manager.get_term(command_name)
    asset: Entity = env.scene[asset_cfg.name]
    contact_sensor: ContactSensor = env.scene[sensor_name]
    assert contact_sensor.data.found is not None
    in_contact = contact_sensor.data.found > 0
    first_contact = in_contact & ~self._previous_contact & self._initialized[:, None]

    foot_height = (
      asset.data.site_pos_w[:, asset_cfg.site_ids, 2]
      - env.scene.env_origins[:, None, 2]
    )
    height_ratio = torch.clamp(
      (foot_height - height_low) / (height_high - height_low), 0.0, 1.0
    )
    time_factor = factor_low + height_ratio * (factor_high - factor_low)
    self._air_time += float(env.step_dt) * time_factor

    reference_swing = (cmd.foot_contact_cmd < 0.5) & (
      ~cmd.reference_holding[:, None]
    )
    self._saw_reference_swing |= reference_swing
    landing_penalty = torch.clamp(self._air_time - threshold_s, max=0.0)
    landing_mask = first_contact & self._saw_reference_swing
    reward = torch.sum(landing_penalty * landing_mask, dim=1)

    landed = in_contact
    self._air_time.masked_fill_(landed, 0.0)
    self._saw_reference_swing.masked_fill_(landed, False)
    self._previous_contact.copy_(in_contact)
    self._initialized.fill_(True)

    env.extras["log"]["Metrics/short_swing_landing_fraction"] = torch.mean(
      landing_mask.float()
    )
    return reward


def track_gmt_stance_pelvis_x(
  env: ManagerBasedRlEnv,
  command_name: str = "motion",
  delta: float = 0.10,
  asset_cfg: SceneEntityCfg = _FOOT_SITE_CFG,
) -> torch.Tensor:
  """Huber cost on fore-aft pelvis position during reference single support.

  Double support and flight have no unique stance foot and therefore contribute
  zero. The reference mask keeps the objective present when the policy lifts a
  stance foot too early.
  """
  cmd = env.command_manager.get_term(command_name)
  asset: Entity = env.scene[asset_cfg.name]
  foot_w = asset.data.site_pos_w[:, asset_cfg.site_ids]
  foot_b = root_relative_site_positions(
    foot_w,
    asset.data.root_link_pos_w,
    asset.data.root_link_quat_w,
  )
  ref_contact = cmd.foot_contact_cmd > 0.5
  single_support = ref_contact & (torch.sum(ref_contact, dim=1, keepdim=True) == 1)
  error = (foot_b[..., 0] - cmd.foot_pos_b_cmd[..., 0]) * single_support
  abs_error = torch.abs(error)
  cost = torch.where(
    abs_error < delta,
    0.5 * torch.square(abs_error),
    delta * (abs_error - 0.5 * delta),
  )
  active = torch.sum(single_support)
  env.extras["log"]["Metrics/stance_pelvis_x_err_mean"] = (
    torch.sum(abs_error) / torch.clamp(active, min=1)
  )
  return torch.sum(cost, dim=1)


def track_gmt_hand_pos(
  env: ManagerBasedRlEnv,
  command_name: str = "motion",
  std: float = 0.15,
  asset_cfg: SceneEntityCfg = _HAND_SITE_CFG,
) -> torch.Tensor:
  """Match palms in the pelvis frame. Joint track_upper stays; this is body space."""
  cmd = env.command_manager.get_term(command_name)
  asset: Entity = env.scene[asset_cfg.name]
  hand_w = asset.data.site_pos_w[:, asset_cfg.site_ids]
  hand_b = root_relative_site_positions(
    hand_w,
    asset.data.root_link_pos_w,
    asset.data.root_link_quat_w,
  )
  delta = hand_b - cmd.hand_pos_b_cmd
  err = torch.mean(torch.square(delta), dim=(1, 2))
  env.extras["log"]["Metrics/hand_err_mean"] = torch.mean(
    torch.linalg.norm(delta, dim=-1)
  )
  return torch.exp(-err / std**2) * (~cmd.reference_transitioning).float()


def track_gmt_foot_contact(
  env: ManagerBasedRlEnv,
  command_name: str = "motion",
  sensor_name: str = "feet_ground_contact",
) -> torch.Tensor:
  """Match which foot is down to the reference. Not slip; gait timing."""
  cmd = env.command_manager.get_term(command_name)
  contact_sensor: ContactSensor = env.scene[sensor_name]
  assert contact_sensor.data.found is not None
  robot = (contact_sensor.data.found > 0).float()
  ref = cmd.foot_contact_cmd
  match = 1.0 - torch.mean(torch.abs(robot - ref), dim=-1)
  env.extras["log"]["Metrics/foot_contact_match"] = torch.mean(match)
  return match


def track_gmt_touchdown_vertical_velocity(
  env: ManagerBasedRlEnv,
  command_name: str = "motion",
  std: float = 0.35,
  std_speed_scale: float = 0.25,
  asset_cfg: SceneEntityCfg = _FOOT_SITE_CFG,
) -> torch.Tensor:
  """Track the reference foot vertical speed only around reference touchdown.

  This is deliberately reference-relative: a fast landing in a jump is not
  rewarded for becoming artificially soft, while an over-fast policy landing
  is corrected toward the motion clip.
  """
  cmd = env.command_manager.get_term(command_name)
  asset: Entity = env.scene[asset_cfg.name]
  actual_vz = asset.data.site_lin_vel_w[:, asset_cfg.site_ids, 2]
  reference_vz = cmd.foot_vel_w_cmd[..., 2]
  landing = cmd.foot_landing_window_cmd
  error = actual_vz - reference_vz
  sigma = std + std_speed_scale * torch.abs(reference_vz)
  score = torch.exp(-torch.square(error / sigma.clamp(min=1.0e-3))) * landing
  active = torch.sum(landing)
  env.extras["log"]["Metrics/touchdown_vz_err_mean"] = (
    torch.sum(torch.abs(error) * landing) / torch.clamp(active, min=1.0)
  )
  env.extras["log"]["Metrics/touchdown_window_fraction"] = torch.mean(landing)
  return torch.mean(score, dim=-1) * (~cmd.reference_transitioning).float()


def track_gmt_foot_velocity(
  env: ManagerBasedRlEnv,
  command_name: str = "motion",
  std_xy: float = 0.75,
  std_z: float = 0.35,
  std_speed_scale: float = 0.20,
  asset_cfg: SceneEntityCfg = _FOOT_SITE_CFG,
) -> torch.Tensor:
  """Continuously track both feet's world velocity against the reference."""
  if std_xy <= 0.0 or std_z <= 0.0 or std_speed_scale < 0.0:
    raise ValueError("foot velocity scales must be positive and non-negative")

  cmd = env.command_manager.get_term(command_name)
  asset: Entity = env.scene[asset_cfg.name]
  actual = asset.data.site_lin_vel_w[:, asset_cfg.site_ids]
  reference = cmd.foot_vel_w_cmd
  error = actual - reference
  base_scale = torch.tensor(
    (std_xy, std_xy, std_z), device=actual.device, dtype=actual.dtype
  )
  sigma = base_scale + std_speed_scale * torch.abs(reference)
  normalized_error = error / sigma.clamp(min=1.0e-3)
  env.extras["log"]["Metrics/foot_velocity_xy_err_mean"] = torch.mean(
    torch.linalg.vector_norm(error[..., :2], dim=-1)
  )
  env.extras["log"]["Metrics/foot_velocity_z_err_mean"] = torch.mean(
    torch.abs(error[..., 2])
  )
  env.extras["log"]["Metrics/foot_velocity_err_mean"] = torch.mean(
    torch.linalg.vector_norm(error, dim=-1)
  )
  return torch.exp(-torch.mean(torch.square(normalized_error), dim=(1, 2))) * (
    ~cmd.reference_transitioning
  ).float()


def tau_ff_l2(
  env: ManagerBasedRlEnv,
  action_name: str = "joint_pos",
) -> torch.Tensor:
  """Light L2 cost on the normalized torque-FF action; logs usage metrics."""
  act = env.action_manager.get_term(action_name)
  norm = getattr(act, "_tau_ff_norm", None)
  if norm is None:
    return torch.zeros(env.num_envs, device=env.device)

  cost = torch.mean(torch.square(norm), dim=-1)
  env.extras["log"]["Metrics/tau_ff_norm_rms"] = torch.sqrt(torch.mean(cost))
  tau = getattr(act, "_tau_ff", None)
  if tau is not None:
    env.extras["log"]["Metrics/tau_ff_rms_nm"] = torch.sqrt(
      torch.mean(torch.square(tau))
    )
  return cost


def feet_slip_gmt(
  env: ManagerBasedRlEnv,
  sensor_name: str = "feet_ground_contact",
  asset_cfg: SceneEntityCfg = _FOOT_SITE_CFG,
  speed_scale: float = 1.0,
  deadzone: float = 0.0,
  normalize_by_contact_count: bool = False,
  curriculum_start_scale: float = 1.0,
  curriculum_full_step: int = 0,
) -> torch.Tensor:
  """Penalize normalized XY foot velocity while the foot is in contact."""
  if speed_scale <= 0.0:
    raise ValueError(f"speed_scale must be positive, got {speed_scale}")

  if deadzone < 0.0:
    raise ValueError(f"deadzone must be non-negative, got {deadzone}")

  asset: Entity = env.scene[asset_cfg.name]
  contact_sensor: ContactSensor = env.scene[sensor_name]
  assert contact_sensor.data.found is not None
  in_contact = (contact_sensor.data.found > 0).float()
  foot_vel_xy = asset.data.site_lin_vel_w[:, asset_cfg.site_ids, :2]
  vel_xy_norm = torch.norm(foot_vel_xy, dim=-1)
  normalized_slip = torch.relu(vel_xy_norm - deadzone) / speed_scale
  cost = torch.sum(torch.square(normalized_slip) * in_contact, dim=1)
  if normalize_by_contact_count:
    cost = cost / torch.clamp(torch.sum(in_contact, dim=1), min=1.0)

  num_in_contact = torch.sum(in_contact)
  mean_slip = torch.sum(vel_xy_norm * in_contact) / torch.clamp(num_in_contact, min=1.0)
  env.extras["log"]["Metrics/slip_velocity_mean"] = mean_slip
  for index, side in enumerate(("left", "right")):
    side_count = torch.sum(in_contact[:, index])
    env.extras["log"][f"Metrics/{side}_slip_velocity_mean"] = (
      torch.sum(vel_xy_norm[:, index] * in_contact[:, index])
      / torch.clamp(side_count, min=1.0)
    )

  env.extras["log"]["Metrics/slip_contact_samples"] = num_in_contact
  curriculum_scale = _reward_curriculum_scale(
    env, curriculum_start_scale, curriculum_full_step
  )
  env.extras["log"]["Curriculum/contact_reward_scale"] = torch.tensor(
    curriculum_scale, device=env.device
  )
  return cost * curriculum_scale


def _reward_curriculum_scale(
  env: ManagerBasedRlEnv, start_scale: float, full_step: int
) -> float:
  if not 0.0 <= start_scale <= 1.0:
    raise ValueError("reward curriculum start scale must be in [0, 1]")

  if full_step <= 0:
    return 1.0

  progress = min(max(int(env.common_step_counter) / full_step, 0.0), 1.0)
  return start_scale + (1.0 - start_scale) * progress


def stance_anchor_drift_cost(
  site_xy: torch.Tensor,
  in_contact: torch.Tensor,
  anchor_xy: torch.Tensor,
  was_in_contact: torch.Tensor,
  deadzone: float,
  distance_scale: float,
  max_normalized_drift: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """Update touchdown anchors and return per-env normalized stance drift."""
  if site_xy.ndim != 3 or site_xy.shape[-1] != 2:
    raise ValueError(f"site_xy must have shape [env, foot, 2], got {site_xy.shape}")

  expected_contact_shape = site_xy.shape[:2]
  if in_contact.shape != expected_contact_shape:
    raise ValueError(
      f"in_contact must have shape {expected_contact_shape}, got {in_contact.shape}"
    )

  if anchor_xy.shape != site_xy.shape or was_in_contact.shape != in_contact.shape:
    raise ValueError("anchor and previous-contact state must match the foot tensors")

  if deadzone < 0.0 or distance_scale <= 0.0 or max_normalized_drift <= 0.0:
    raise ValueError("stance-anchor scales must satisfy deadzone >= 0 and scales > 0")

  first_contact = in_contact & ~was_in_contact
  updated_anchor = torch.where(first_contact.unsqueeze(-1), site_xy, anchor_xy)
  drift = torch.linalg.norm(site_xy - updated_anchor, dim=-1)
  normalized = torch.clamp(
    torch.relu(drift - deadzone) / distance_scale,
    max=max_normalized_drift,
  )
  active = in_contact.float()
  cost = torch.sum(torch.square(normalized) * active, dim=1)
  cost = cost / torch.clamp(torch.sum(active, dim=1), min=1.0)
  return cost, drift, updated_anchor


class stance_foot_anchor_drift:
  """Penalize horizontal drift from each foot's latest touchdown position."""

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    asset_cfg = cfg.params["asset_cfg"]
    num_feet = len(asset_cfg.site_ids)
    if num_feet != 2:
      raise ValueError(f"stance_foot_anchor_drift requires two feet, got {num_feet}")

    self._anchor_xy = torch.zeros(
      env.num_envs, num_feet, 2, device=env.device, dtype=torch.float32
    )
    self._was_in_contact = torch.zeros(
      env.num_envs, num_feet, device=env.device, dtype=torch.bool
    )

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)

    self._anchor_xy[env_ids] = 0.0
    self._was_in_contact[env_ids] = False

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    sensor_name: str,
    asset_cfg: SceneEntityCfg,
    deadzone: float = 0.02,
    distance_scale: float = 0.05,
    max_normalized_drift: float = 3.0,
    curriculum_start_scale: float = 1.0,
    curriculum_full_step: int = 0,
  ) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    contact_sensor: ContactSensor = env.scene[sensor_name]
    assert contact_sensor.data.found is not None
    in_contact = contact_sensor.data.found > 0
    site_xy = asset.data.site_pos_w[:, asset_cfg.site_ids, :2]
    cost, drift, updated_anchor = stance_anchor_drift_cost(
      site_xy,
      in_contact,
      self._anchor_xy,
      self._was_in_contact,
      deadzone,
      distance_scale,
      max_normalized_drift,
    )
    self._anchor_xy.copy_(updated_anchor)
    self._was_in_contact.copy_(in_contact)

    active = in_contact.float()
    active_count = torch.sum(active)
    env.extras["log"]["Metrics/stance_anchor_drift_mean"] = (
      torch.sum(drift * active) / torch.clamp(active_count, min=1.0)
    )
    for index, side in enumerate(("left", "right")):
      side_count = torch.sum(active[:, index])
      env.extras["log"][f"Metrics/{side}_stance_anchor_drift_mean"] = (
        torch.sum(drift[:, index] * active[:, index])
        / torch.clamp(side_count, min=1.0)
      )

    curriculum_scale = _reward_curriculum_scale(
      env, curriculum_start_scale, curriculum_full_step
    )
    return cost * curriculum_scale


def soft_landing_gmt(
  env: ManagerBasedRlEnv,
  sensor_name: str = "feet_ground_contact",
) -> torch.Tensor:
  """Penalize hard foot impacts on first contact."""
  contact_sensor: ContactSensor = env.scene[sensor_name]
  assert contact_sensor.data.force is not None
  force_mag = torch.norm(contact_sensor.data.force, dim=-1)
  first_contact = contact_sensor.compute_first_contact(dt=env.step_dt).float()
  landing = force_mag * first_contact
  env.extras["log"]["Metrics/landing_force_mean"] = torch.sum(landing) / torch.clamp(
    torch.sum(first_contact), min=1.0
  )
  return torch.sum(landing, dim=1)
