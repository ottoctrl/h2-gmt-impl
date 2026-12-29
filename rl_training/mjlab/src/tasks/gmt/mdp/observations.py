from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import wrap_to_pi

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def gmt_dynamic_teacher_weight(
  env: ManagerBasedRlEnv,
  command_name: str = "motion",
  base_weight: float = 1.0,
  high_dynamic_weight: float = 3.0,
  joint_speed_rms_threshold: float = 2.0,
  root_vertical_speed_threshold: float = 0.4,
  root_planar_speed_threshold: float = 1.0,
  root_angular_speed_threshold: float = 1.5,
) -> torch.Tensor:
  """Raise clean-teacher protection during dynamically demanding phases."""
  cmd = env.command_manager.get_term(command_name)
  joint_speed_rms = torch.sqrt(torch.mean(torch.square(cmd.qdot_ref), dim=-1))
  root_planar_speed = torch.linalg.vector_norm(cmd.lin_xy_cmd, dim=-1)
  root_angular_speed = torch.linalg.vector_norm(cmd.root_ang_vel_cmd, dim=-1)
  airborne = torch.all(cmd.foot_contact_cmd < 0.5, dim=-1)
  high_dynamic = (
    (joint_speed_rms >= joint_speed_rms_threshold)
    | (torch.abs(cmd.root_vz_cmd) >= root_vertical_speed_threshold)
    | (root_planar_speed >= root_planar_speed_threshold)
    | (root_angular_speed >= root_angular_speed_threshold)
    | airborne
  )
  low = torch.full_like(joint_speed_rms, float(base_weight))
  high = torch.full_like(joint_speed_rms, float(high_dynamic_weight))
  return torch.where(high_dynamic, high, low)[:, None]


def gmt_rgmt_command_context(
  env: ManagerBasedRlEnv,
  command_name: str = "motion",
) -> torch.Tensor:
  """Continuous RGMT command window flattened in chronological order."""
  cmd = env.command_manager.get_term(command_name)
  return cmd.rgmt_command_context


def gmt_v21_tracking_errors(
  env: ManagerBasedRlEnv,
  command_name: str = "motion",
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Deployable closed-loop errors for the v2.1 root objectives."""
  cmd = env.command_manager.get_term(command_name)
  asset: Entity = env.scene[asset_cfg.name]
  delta_w = asset.data.root_link_pos_w[:, :2] - cmd.root_xy_cmd
  cosine = torch.cos(cmd.yaw_cmd)
  sine = torch.sin(cmd.yaw_cmd)
  delta_ref = torch.stack(
    (
      cosine * delta_w[:, 0] + sine * delta_w[:, 1],
      -sine * delta_w[:, 0] + cosine * delta_w[:, 1],
    ),
    dim=-1,
  )
  heading_error = wrap_to_pi(asset.data.heading_w - cmd.yaw_cmd)
  root_height = (
    asset.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  )
  height_error = root_height - cmd.root_height_cmd
  height_delta = root_height - cmd.root_height_anchor
  height_delta_error = height_delta - cmd.root_height_delta_cmd
  gravity_error = asset.data.projected_gravity_b[:, :2] - cmd.grav_xy_cmd
  return torch.cat(
    (
      delta_ref,
      torch.sin(heading_error)[:, None],
      torch.cos(heading_error)[:, None],
      height_error[:, None],
      height_delta_error[:, None],
      gravity_error,
    ),
    dim=-1,
  )


def gmt_v21_root_targets(
  env: ManagerBasedRlEnv,
  command_name: str = "motion",
) -> torch.Tensor:
  """Reference dynamics not present in the legacy GMT command vector."""
  cmd = env.command_manager.get_term(command_name)
  return torch.cat(
    (
      cmd.root_ang_vel_cmd,
      cmd.root_height_cmd[:, None],
      cmd.root_height_delta_cmd[:, None],
      cmd.root_vz_cmd[:, None],
      cmd.grav_xy_cmd,
      cmd.foot_contact_cmd,
    ),
    dim=-1,
  )
