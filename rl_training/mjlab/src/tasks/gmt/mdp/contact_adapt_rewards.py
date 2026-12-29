"""ContactAdapt V1 response and support rewards."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse
from src.assets.robots.unitree_h2.contact_adapt_actuator import ContactAdaptActuator

from .actions import ContactAdaptFullTargetAction

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def contact_adapt_delta_action_rate_l2(env: ManagerBasedRlEnv) -> torch.Tensor:
  action = env.action_manager.get_term("joint_pos")
  if not isinstance(action, ContactAdaptFullTargetAction):
    raise TypeError("ContactAdapt action-rate requires full-target action")

  if action.cfg.direct_full_target_policy_io:
    delta = action._scale * (
      action.actor_output - action.previous_actor_output_value
    )
    return torch.sum(delta.square(), dim=-1)

  return torch.sum((action.delta_q - action.previous_delta_q).square(), dim=-1)


def contact_adapt_target_limit_overflow(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Penalize raw FullTarget commands beyond each H2 joint's physical range."""
  action = env.action_manager.get_term("joint_pos")
  if not isinstance(action, ContactAdaptFullTargetAction):
    raise TypeError("Target-limit overflow requires ContactAdapt FullTarget action")

  overflow = action.target_limit_overflow
  clipped = action.target_limit_clipped.float()
  env.extras["log"]["Metrics/action_target_clip_fraction"] = clipped.mean()
  env.extras["log"]["Metrics/action_target_overflow_rad_p99"] = torch.quantile(
    overflow, 0.99
  )
  per_joint_fraction = clipped.mean(dim=0)
  for index, name in enumerate(action._target_names):
    env.extras["log"][f"Metrics/action_target_clip/{name}"] = (
      per_joint_fraction[index]
    )

  return torch.sum(overflow.square(), dim=-1)


def contact_adapt_torque_saturation(env: ManagerBasedRlEnv) -> torch.Tensor:
  robot = env.scene["robot"]
  applied = torch.zeros(env.num_envs, len(robot.joint_names), device=env.device)
  limit = torch.ones_like(applied)
  for actuator in robot.actuators:
    if isinstance(actuator, ContactAdaptActuator):
      applied[:, actuator.target_ids] = actuator.tau_applied
      limit[:, actuator.target_ids] = actuator.effective_tau_limit

  utilization = applied.abs() / limit.clamp_min(1.0e-4)
  penalty = (torch.relu(utilization - 0.90) / 0.10).clamp(0.0, 1.0).square()
  env.extras["log"]["Metrics/contact_adapt_torque_saturation"] = penalty.mean()
  return penalty.mean(dim=-1)


def contact_adapt_touchdown_velocity(
  env: ManagerBasedRlEnv,
  command_name: str = "motion",
) -> torch.Tensor:
  cmd = env.command_manager.get_term(command_name)
  robot = env.scene["robot"]
  site_ids, _ = robot.find_sites(("left_foot", "right_foot"))
  actual = robot.data.site_lin_vel_w[:, site_ids, 2]
  reference = cmd.foot_vel_w_cmd[:, :, 2]
  active = cmd.foot_landing_window_cmd.float()
  penalty = (torch.abs(actual - reference) / 0.60).clamp(0.0, 1.0).square()
  denom = active.sum(dim=-1).clamp_min(1.0)
  cost = (penalty * active).sum(dim=-1) / denom
  env.extras["log"]["Metrics/contact_adapt_touchdown_velocity"] = (
    (penalty * active).sum() / active.sum().clamp_min(1.0)
  )
  return cost


class contact_adapt_cop_margin:
  """COP-to-support-boundary cost, gated to stable reference stance."""

  _HULL_INDICES = {
    "left": (96, 60, 61, 98, 94, 95, 80, 64, 65, 66, 99, 35, 36, 97, 7, 8, 24, 25),
    "right": (52, 97, 23, 24, 8, 9, 96, 44, 45, 98, 78, 79, 64, 80, 81, 82, 99, 51),
  }

  def __init__(self, cfg, env: ManagerBasedRlEnv) -> None:
    self.env = env
    self.sensor_name = str(cfg.params.get("sensor_name", "foot_geom_contact"))
    self.command_name = str(cfg.params.get("command_name", "motion"))
    self.margin = float(cfg.params.get("margin_m", 0.012))
    self.robot = env.scene["robot"]
    self.site_ids, _ = self.robot.find_sites(("left_foot", "right_foot"))
    self.geom_ids = []
    for side in ("left", "right"):
      ids, names = self.robot.find_geoms((rf"^{side}_foot[1-7]_collision$",))
      if len(ids) != 7:
        raise RuntimeError(f"Expected seven {side} foot geoms, got {names}")

      self.geom_ids.append(ids)

    self.stable_time = torch.zeros(env.num_envs, 2, device=env.device)
    angles = torch.arange(16, device=env.device) * (2.0 * math.pi / 16.0)
    self.circle_offsets = torch.stack(
      (0.008 * torch.cos(angles), 0.008 * torch.sin(angles), torch.zeros_like(angles)),
      dim=-1,
    )
    self.box_offsets = torch.tensor(
      [
        [-0.115, -0.040, 0.0],
        [-0.115, 0.040, 0.0],
        [0.115, -0.040, 0.0],
        [0.115, 0.040, 0.0],
      ],
      device=env.device,
    )

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)

    self.stable_time[env_ids] = 0.0

  def _support_polygon(self, side_index: int) -> torch.Tensor:
    side = ("left", "right")[side_index]
    ids = self.geom_ids[side_index]
    geom_pos = self.robot.data.geom_pos_w[:, ids]
    geom_quat = self.robot.data.geom_quat_w[:, ids]
    candidates = []
    for geom_index in range(6):
      quat = geom_quat[:, geom_index].unsqueeze(1).expand(-1, 16, -1)
      points = quat_apply(
        quat.reshape(-1, 4),
        self.circle_offsets.unsqueeze(0).expand(self.env.num_envs, -1, -1).reshape(-1, 3),
      ).reshape(self.env.num_envs, 16, 3)
      candidates.append(points + geom_pos[:, geom_index].unsqueeze(1))

    box_quat = geom_quat[:, 6].unsqueeze(1).expand(-1, 4, -1)
    box = quat_apply(
      box_quat.reshape(-1, 4),
      self.box_offsets.unsqueeze(0).expand(self.env.num_envs, -1, -1).reshape(-1, 3),
    ).reshape(self.env.num_envs, 4, 3)
    candidates.append(box + geom_pos[:, 6].unsqueeze(1))
    all_points = torch.cat(candidates, dim=1)
    hull = all_points[:, self._HULL_INDICES[side]]

    site_pos = self.robot.data.site_pos_w[:, self.site_ids[side_index]]
    site_quat = self.robot.data.site_quat_w[:, self.site_ids[side_index]]
    relative = hull - site_pos.unsqueeze(1)
    local = quat_apply_inverse(
      site_quat.unsqueeze(1).expand(-1, hull.shape[1], -1).reshape(-1, 4),
      relative.reshape(-1, 3),
    ).reshape(self.env.num_envs, hull.shape[1], 3)
    return local[:, :, :2]

  @staticmethod
  def _signed_margin(point: torch.Tensor, polygon: torch.Tensor) -> torch.Tensor:
    start = polygon
    end = polygon.roll(-1, dims=1)
    edge = end - start
    rel = point.unsqueeze(1) - start
    cross = edge[:, :, 0] * rel[:, :, 1] - edge[:, :, 1] * rel[:, :, 0]
    return (cross / torch.linalg.norm(edge, dim=-1).clamp_min(1.0e-6)).amin(dim=-1)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    sensor_name: str = "foot_geom_contact",
    command_name: str = "motion",
    margin_m: float = 0.012,
  ) -> torch.Tensor:
    del sensor_name, command_name, margin_m
    sensor: ContactSensor = env.scene[self.sensor_name]
    data = sensor.data
    assert data.found is not None
    assert data.force is not None
    assert data.pos is not None
    assert data.normal is not None
    force = data.force.reshape(env.num_envs, 14, 2, 3)
    pos = data.pos.reshape(env.num_envs, 14, 2, 3)
    normal = data.normal.reshape(env.num_envs, 14, 2, 3)
    found = data.found.reshape(env.num_envs, 14, 2) > 0
    normal_force = torch.abs(torch.sum(force * normal, dim=-1)) * found.float()
    cmd = env.command_manager.get_term(self.command_name)
    foot_vz = self.robot.data.site_lin_vel_w[:, self.site_ids, 2].abs()

    side_penalties = []
    side_loads = []
    for side_index in range(2):
      start = 7 * side_index
      stop = start + 7
      weights = normal_force[:, start:stop].reshape(env.num_envs, -1)
      points = pos[:, start:stop].reshape(env.num_envs, -1, 3)
      fz = weights.sum(dim=-1)
      cop_world = (weights[:, :, None] * points).sum(dim=1) / fz[:, None].clamp_min(1.0)
      site_pos = self.robot.data.site_pos_w[:, self.site_ids[side_index]]
      site_quat = self.robot.data.site_quat_w[:, self.site_ids[side_index]]
      cop_local = quat_apply_inverse(site_quat, cop_world - site_pos)[:, :2]
      polygon = self._support_polygon(side_index)
      signed = self._signed_margin(cop_local, polygon)

      actual_contact = fz > 50.0
      self.stable_time[:, side_index] = torch.where(
        actual_contact,
        self.stable_time[:, side_index] + env.step_dt,
        torch.zeros_like(self.stable_time[:, side_index]),
      )
      active = (
        actual_contact
        & (cmd.foot_contact_cmd[:, side_index] > 0.5)
        & (self.stable_time[:, side_index] >= 0.08)
        & (foot_vz[:, side_index] < 0.15)
      )
      penalty = (torch.relu(self.margin - signed) / self.margin).clamp(0.0, 1.0).square()
      side_penalties.append(penalty * active.float())
      side_loads.append(fz * active.float())
      env.extras["log"][f"Metrics/{('left', 'right')[side_index]}_cop_margin_m"] = (
        (signed * active.float()).sum() / active.float().sum().clamp_min(1.0)
      )

    penalties = torch.stack(side_penalties, dim=-1)
    loads = torch.stack(side_loads, dim=-1)
    cost = (penalties * loads).sum(dim=-1) / loads.sum(dim=-1).clamp_min(1.0)
    env.extras["log"]["Metrics/contact_adapt_cop_violation"] = cost.mean()
    return cost
