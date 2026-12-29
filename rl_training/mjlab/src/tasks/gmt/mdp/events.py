from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.envs import mdp as base_mdp
from mjlab.envs.mdp import dr
from mjlab.actuator import DelayedActuator, IdealPdActuator
from mjlab.managers.event_manager import requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def _curriculum_scale(
  step: int, start_scale: float, start_step: int, full_scale_step: int
) -> float:
  if not 0.0 <= start_scale <= 1.0:
    raise ValueError("start_scale must be in [0, 1]")

  if full_scale_step <= start_step:
    return 1.0

  progress = min(
    max((step - start_step) / (full_scale_step - start_step), 0.0), 1.0
  )
  return start_scale + (1.0 - start_scale) * progress


def curriculum_push_by_setting_velocity(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  velocity_range: dict[str, tuple[float, float]],
  start_scale: float,
  start_step: int,
  full_scale_step: int,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
  scale = _curriculum_scale(
    int(env.common_step_counter), start_scale, start_step, full_scale_step
  )
  scaled_range = {
    key: (low * scale, high * scale)
    for key, (low, high) in velocity_range.items()
  }
  base_mdp.push_by_setting_velocity(
    env, env_ids, scaled_range, asset_cfg=asset_cfg
  )


class curriculum_body_impulse:
  """Scale transient torso impulses continuously with training progress."""

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    self._impulse = base_mdp.apply_body_impulse(cfg, env)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    self._impulse.reset(env_ids)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    force_range: tuple[float, float],
    torque_range: tuple[float, float],
    duration_s: tuple[float, float],
    cooldown_s: tuple[float, float],
    asset_cfg: SceneEntityCfg,
    start_scale: float,
    start_step: int,
    full_scale_step: int,
    body_point_offset: tuple[float, float, float] | None = None,
  ) -> None:
    scale = _curriculum_scale(
      int(env.common_step_counter), start_scale, start_step, full_scale_step
    )
    self._impulse(
      env,
      env_ids,
      tuple(value * scale for value in force_range),
      tuple(value * scale for value in torque_range),
      duration_s,
      cooldown_s,
      asset_cfg,
      body_point_offset,
    )


def _scale_multiplicative_range(
  ranges: tuple[float, float], scale: float
) -> tuple[float, float]:
  return (
    1.0 + (ranges[0] - 1.0) * scale,
    1.0 + (ranges[1] - 1.0) * scale,
  )


@requires_model_fields("actuator_gainprm", "actuator_biasprm")
def curriculum_pd_gains(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  kp_range: tuple[float, float],
  kd_range: tuple[float, float],
  start_step: int,
  full_scale_step: int,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
  scale = _curriculum_scale(
    int(env.common_step_counter), 0.0, start_step, full_scale_step
  )
  dr.pd_gains(
    env,
    env_ids,
    _scale_multiplicative_range(kp_range, scale),
    _scale_multiplicative_range(kd_range, scale),
    asset_cfg=asset_cfg,
    operation="scale",
  )


@requires_model_fields("actuator_forcerange")
def curriculum_effort_limits(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  effort_limit_range: tuple[float, float],
  start_step: int,
  full_scale_step: int,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
  scale = _curriculum_scale(
    int(env.common_step_counter), 0.0, start_step, full_scale_step
  )
  scaled_range = _scale_multiplicative_range(effort_limit_range, scale)
  asset = env.scene[asset_cfg.name]
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
  else:
    env_ids = env_ids.to(env.device, dtype=torch.int)

  actuators = asset.actuators[asset_cfg.actuator_ids]
  if not isinstance(actuators, list):
    actuators = [actuators]

  for actuator in actuators:
    base_actuator = (
      actuator.base_actuator
      if isinstance(actuator, DelayedActuator)
      else actuator
    )
    if not isinstance(base_actuator, IdealPdActuator):
      raise TypeError(
        "curriculum_effort_limits requires IdealPdActuator, optionally "
        "wrapped with DelayedActuator"
      )

    assert base_actuator.default_force_limit is not None
    samples = torch.empty(
      (len(env_ids), len(base_actuator.global_ctrl_ids)), device=env.device
    ).uniform_(*scaled_range)
    base_actuator.set_effort_limit(
      env_ids,
      effort_limit=base_actuator.default_force_limit[env_ids] * samples,
    )


@requires_model_fields("dof_frictionloss")
def curriculum_joint_friction(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  ranges: tuple[float, float],
  start_step: int,
  full_scale_step: int,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
  scale = _curriculum_scale(
    int(env.common_step_counter), 0.0, start_step, full_scale_step
  )
  dr.joint_friction(
    env,
    env_ids,
    _scale_multiplicative_range(ranges, scale),
    asset_cfg=asset_cfg,
    operation="scale",
  )


@requires_model_fields("geom_friction")
def curriculum_foot_friction(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  ranges: tuple[float, float],
  start_step: int,
  full_scale_step: int,
  asset_cfg: SceneEntityCfg,
) -> None:
  scale = _curriculum_scale(
    int(env.common_step_counter), 0.0, start_step, full_scale_step
  )
  dr.geom_friction(
    env,
    env_ids,
    _scale_multiplicative_range(ranges, scale),
    asset_cfg=asset_cfg,
    operation="scale",
    shared_random=False,
  )


def curriculum_action_delay(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  max_lag: int,
  start_step: int,
  full_scale_step: int,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
  scale = _curriculum_scale(
    int(env.common_step_counter), 0.0, start_step, full_scale_step
  )
  active_max_lag = min(max_lag, int(round(max_lag * scale)))
  lags = torch.randint(
    active_max_lag + 1, (len(env_ids),), device=env.device
  )
  asset = env.scene[asset_cfg.name]
  actuators = asset.actuators[asset_cfg.actuator_ids]
  if not isinstance(actuators, list):
    actuators = [actuators]

  for actuator in actuators:
    if not isinstance(actuator, DelayedActuator):
      raise TypeError("curriculum_action_delay requires DelayedActuator")

    actuator.set_lags(lags, env_ids)


def reset_state_from_gmt(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  command_name: str = "motion",
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
  del asset_cfg
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)

  cmd = env.command_manager.get_term(command_name)
  cmd.apply_reset_state(env_ids)
