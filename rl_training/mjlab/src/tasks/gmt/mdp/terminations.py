from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.math import wrap_to_pi

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def gmt_clip_done(env: ManagerBasedRlEnv, command_name: str = "motion"):
  cmd = env.command_manager.get_term(command_name)
  return cmd.clip_done()


def gmt_excessive_joint_acc(
  env: ManagerBasedRlEnv,
  limit_rad_s2: float = 10_000.0,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Terminate a numerically unstable simulation before it poisons PPO."""
  asset: Entity = env.scene[asset_cfg.name]
  joint_acc = asset.data.joint_acc[:, asset_cfg.joint_ids]
  finite = torch.isfinite(joint_acc).all(dim=-1)
  excessive = joint_acc.abs().amax(dim=-1) > float(limit_rad_s2)
  return ~finite | excessive


def gmt_illegal_contact_after_grace(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  force_threshold: float = 40.0,
  min_steps: int = 25,
) -> torch.Tensor:
  """Terminate on strong contact only after the reference reset has settled."""
  sensor: ContactSensor = env.scene[sensor_name]
  data = sensor.data
  if data.force_history is not None:
    force_mag = torch.norm(data.force_history, dim=-1)
    contact = (force_mag > force_threshold).any(dim=-1).any(dim=-1)
  else:
    assert data.found is not None
    contact = torch.any(data.found, dim=-1)

  return (env.episode_length_buf >= int(min_steps)) & contact


def gmt_track_lost(
  env: ManagerBasedRlEnv,
  command_name: str = "motion",
  heading_threshold: float = 4.0,
  turn_heading_threshold: float = 1.0,
  turn_yaw_rate_eps: float = 0.10,
  height_threshold: float = 0.18,
  relative_height: bool = False,
  min_steps: int = 25,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """End episode when pelvis height has clearly lost the reference.

  Heading termination (v0.25): while the reference is actually turning
  (|yaw_rate_ref| > turn_yaw_rate_eps) the episode ends when heading error
  exceeds turn_heading_threshold (v14-style turn pressure). On non-turning
  clips heading never cuts the episode, preserving v0.17's upper-body gains.
  Height still cuts the episode so rewind is not only spinning near falls.
  Ignored for the first min_steps so resets are not instant.

  v0.26: turn_yaw_rate_eps 0.30 -> 0.10 so gentle curve-walks (avg yaw rate
  ~0.15 rad/s) are also covered; standing clips stay far below (<=0.04).
  """
  cmd = env.command_manager.get_term(command_name)
  asset: Entity = env.scene[asset_cfg.name]
  heading_err = torch.abs(wrap_to_pi(asset.data.heading_w - cmd.yaw_cmd))
  if relative_height:
    root_height = asset.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    height_err = torch.abs(root_height - cmd.root_height_cmd)
  else:
    height_err = torch.abs(asset.data.root_link_pos_w[:, 2] - cmd.z_cmd)

  ready = env.episode_length_buf >= int(min_steps)
  ref_turning = cmd.yaw_rate_cmd.abs() > float(turn_yaw_rate_eps)
  heading_cut = ref_turning & (heading_err > float(turn_heading_threshold))
  return ready & (
    heading_cut | (height_err > float(height_threshold))
  )
