"""Structured domain randomization for H2 ContactAdapt V1."""

from __future__ import annotations

import math
import os
from typing import TYPE_CHECKING

import mujoco
import torch

from mjlab.actuator import IdealPdActuator
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields
from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul
from src.assets.robots.unitree_h2.contact_adapt_actuator import ContactAdaptActuator

from .actions import ContactAdaptFullTargetAction

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def _iteration(env: ManagerBasedRlEnv) -> float:
  resume_iteration = float(
    os.environ.get("GMT_CONTACT_ADAPT_RESUME_ITERATION", "0")
  )
  restored_iteration = float(env.common_step_counter) / 24.0
  return max(resume_iteration, restored_iteration)


def _joint_sides(names: list[str], device: torch.device | str) -> torch.Tensor:
  """Return left=0, right=1, and center=-1 without folding center into right."""
  return torch.tensor(
    [
      0 if name.startswith("left_")
      else 1 if name.startswith("right_")
      else -1
      for name in names
    ],
    device=device,
  )


def _curriculum(
  iteration: float,
  *,
  matched29_schedule: bool = False,
) -> tuple[float, float]:
  if matched29_schedule:
    if iteration < 2_000.0:
      return 0.0, 0.0
    if iteration < 20_000.0:
      scale = 0.35 * (iteration - 2_000.0) / 18_000.0
    elif iteration < 50_000.0:
      scale = 0.35 + 0.35 * (iteration - 20_000.0) / 30_000.0
    elif iteration < 100_000.0:
      scale = 0.70 + 0.30 * (iteration - 50_000.0) / 50_000.0
    else:
      scale = 1.0

    gain = min(max((iteration - 20_000.0) / 80_000.0, 0.0), 1.0)
    return scale, gain

  if iteration < 5_000.0:
    s = 0.15
  elif iteration < 20_000.0:
    s = 0.15 + 0.55 * (iteration - 5_000.0) / 15_000.0
  elif iteration < 50_000.0:
    s = 0.70 + 0.30 * (iteration - 20_000.0) / 30_000.0
  else:
    s = 1.0

  gain = min(max((iteration - 20_000.0) / 30_000.0, 0.0), 1.0)
  return s, gain


def _profile_probabilities(
  iteration: float,
  *,
  matched29_schedule: bool = False,
) -> tuple[float, float]:
  if matched29_schedule and iteration < 2_000.0:
    return 1.0, 0.0
  if matched29_schedule and iteration < 20_000.0:
    progress = (iteration - 2_000.0) / 18_000.0
    return 1.0 - 0.50 * progress, 0.0
  if matched29_schedule and iteration < 50_000.0:
    progress = (iteration - 20_000.0) / 30_000.0
    return 0.50 - 0.40 * progress, 0.0
  if matched29_schedule and iteration < 100_000.0:
    progress = (iteration - 50_000.0) / 50_000.0
    return 0.10, 0.20 * progress
  if matched29_schedule:
    return 0.10, 0.20
  if iteration < 5_000.0:
    return 0.50, 0.0
  if iteration < 20_000.0:
    progress = (iteration - 5_000.0) / 15_000.0
    return 0.50 - 0.40 * progress, 0.0
  if iteration < 50_000.0:
    progress = (iteration - 20_000.0) / 30_000.0
    return 0.10, 0.20 * progress

  return 0.10, 0.20


def _profiles(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  *,
  matched29_schedule: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
  iteration = _iteration(env)
  nominal_prob, tail_prob = _profile_probabilities(
    iteration,
    matched29_schedule=matched29_schedule,
  )

  draw = torch.rand(len(env_ids), device=env.device)
  profile = torch.ones(len(env_ids), dtype=torch.long, device=env.device)
  profile[draw < nominal_prob] = 0
  tail = draw >= 1.0 - tail_prob
  if tail.any():
    profile[tail] = torch.randint(2, 6, (int(tail.sum()),), device=env.device)

  mirror = torch.where(
    torch.rand(len(env_ids), device=env.device) < 0.5,
    -torch.ones(len(env_ids), device=env.device),
    torch.ones(len(env_ids), device=env.device),
  )
  return profile, mirror


def _stochastic_scale_integer(
  values: torch.Tensor,
  scale: float,
) -> torch.Tensor:
  """Scale integer delays without deterministic half-frame thresholds."""
  if not 0.0 <= scale <= 1.0:
    raise ValueError("Integer curriculum scale must be in [0, 1]")

  scaled = scale * values.float()
  lower = torch.floor(scaled)
  fraction = scaled - lower
  return lower.long() + (torch.rand_like(fraction) < fraction).long()


def _stochastic_interpolate_integer(
  start: torch.Tensor,
  target: torch.Tensor,
  progress: float,
) -> torch.Tensor:
  """Interpolate integer delays while preserving exact endpoint distributions."""
  if not 0.0 <= progress <= 1.0:
    raise ValueError("Integer curriculum progress must be in [0, 1]")

  scaled = start.float() + progress * (target.float() - start.float())
  lower = torch.floor(scaled)
  fraction = scaled - lower
  return lower.long() + (torch.rand_like(fraction) < fraction).long()


def _push_probability(iteration: float) -> float:
  progress = min(max((iteration - 50_000.0) / 50_000.0, 0.0), 1.0)
  return 0.30 * progress


def _effective_push_iteration(env: ManagerBasedRlEnv) -> float:
  motion = env.command_manager.get_term("motion")
  recovery_iteration = getattr(
    motion.cfg,
    "contact_adapt_recovery_iteration",
    None,
  )
  iteration = _iteration(env)
  if recovery_iteration is None:
    return iteration

  return float(recovery_iteration(iteration))


def _structured_z(
  env: ManagerBasedRlEnv,
  count: int,
  names: list[str],
  profile: torch.Tensor,
) -> torch.Tensor:
  width = len(names)
  global_z = torch.randn(count, 1, device=env.device) * 0.35
  side_z = torch.randn(count, 2, device=env.device) * 0.35
  joint_z = torch.randn(count, width, device=env.device) * 0.35
  side_index = _joint_sides(names, env.device)
  side_component = torch.zeros(count, width, device=env.device)
  sided = side_index >= 0
  side_component[:, sided] = side_z[:, side_index[sided]]
  z = 0.55 * global_z + 0.30 * side_component + 0.15 * joint_z
  z.clamp_(-1.0, 1.0)
  tail = profile >= 2
  if tail.any():
    magnitude = 0.70 + 0.30 * torch.rand(
      int(tail.sum()), width, device=env.device
    )
    sign = torch.where(
      torch.rand(int(tail.sum()), width, device=env.device) < 0.5,
      -torch.ones(1, device=env.device),
      torch.ones(1, device=env.device),
    )
    z[tail] = sign * magnitude

  z[profile == 0] = 0.0
  return z


def _multiplicative(
  z: torch.Tensor, lower: float, upper: float, scale: float
) -> torch.Tensor:
  delta = torch.where(z >= 0.0, z * (upper - 1.0), z * (1.0 - lower))
  return 1.0 + scale * delta


def _additive(z: torch.Tensor, maximum: torch.Tensor, scale: float) -> torch.Tensor:
  return scale * z * maximum


def _interpolate_contact_solref(
  sampled_time_constant: torch.Tensor,
  sampled_damping_ratio: torch.Tensor,
  scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
  return (
    0.020 + scale * (sampled_time_constant - 0.020),
    1.0 + scale * (sampled_damping_ratio - 1.0),
  )


def _joint_group_limits(names: list[str], values: tuple[float, float, float]) -> torch.Tensor:
  ankle, core, upper = values
  return torch.tensor(
    [
      ankle if "ankle" in name
      else core if any(key in name for key in ("hip", "knee", "waist"))
      else upper
      for name in names
    ],
    dtype=torch.float,
  )


def _randomize_fast_ideal_actuator(
  env: ManagerBasedRlEnv,
  actuator: IdealPdActuator,
  action: ContactAdaptFullTargetAction,
  env_ids: torch.Tensor,
  profile: torch.Tensor,
  mirror: torch.Tensor,
  randomization_scale: float,
  gain_scale: float,
) -> None:
  """Randomize the deployable plant contract without substep actuator state."""
  assert actuator.stiffness is not None
  assert actuator.damping is not None
  assert actuator.force_limit is not None
  assert actuator.default_stiffness is not None
  assert actuator.default_damping is not None
  assert actuator.default_force_limit is not None

  names = actuator.target_names
  z = _structured_z(env, len(env_ids), names, profile)
  side = _joint_sides(names, env.device)
  selected_side = torch.where(mirror < 0.0, 0, 1)
  on_selected = (side.unsqueeze(0) >= 0) & (
    side.unsqueeze(0) == selected_side.unsqueeze(1)
  )

  kp_scale = _multiplicative(z, 0.50, 1.50, gain_scale)
  kd_scale = _multiplicative(z.roll(1, 1), 0.50, 2.00, gain_scale)
  strength = _multiplicative(z.roll(2, 1), 0.55, 1.15, randomization_scale)
  weak = (profile == 2).unsqueeze(1) & on_selected
  ankle_geometry = (profile == 3).unsqueeze(1) & on_selected
  slow = (profile == 4).unsqueeze(1) & on_selected
  payload = (profile == 5).unsqueeze(1) & on_selected
  kp_scale = torch.where(weak, torch.full_like(kp_scale, 0.50), kp_scale)
  kd_scale = torch.where(slow, torch.full_like(kd_scale, 2.00), kd_scale)
  strength = torch.where(
    weak | payload, torch.full_like(strength, 0.55), strength
  )

  actuator.stiffness[env_ids] = (
    actuator.default_stiffness[env_ids] * kp_scale
  )
  actuator.damping[env_ids] = actuator.default_damping[env_ids] * kd_scale
  actuator.force_limit[env_ids] = (
    actuator.default_force_limit[env_ids] * strength
  )

  group_static = _joint_group_limits(names, (0.035, 0.025, 0.015)).to(env.device)
  group_load = _joint_group_limits(names, (0.070, 0.040, 0.025)).to(env.device)
  static_zero = _additive(
    z.roll(5, 1), group_static, randomization_scale
  )
  load_max = randomization_scale * z.roll(6, 1).abs() * group_load
  static_zero = torch.where(
    ankle_geometry, mirror[:, None] * group_static, static_zero
  )
  load_max = torch.where(weak, group_load, load_max)
  compliance_tau = 0.08 + 0.42 * torch.rand_like(z)
  action.set_plant_response(
    env_ids,
    names,
    static_zero,
    load_max,
    compliance_tau,
  )


@requires_model_fields(
  "body_mass",
  "body_ipos",
  "body_inertia",
  "body_iquat",
  "body_pos",
  "body_quat",
  "geom_pos",
  "geom_quat",
  "geom_friction",
  "geom_solref",
  recompute=RecomputeLevel.set_const,
)
def randomize_contact_adapt_domain(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
) -> None:
  """Sample one coherent nominal/structured/mirrored-tail episode domain."""
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
  else:
    env_ids = env_ids.to(env.device, dtype=torch.long)

  profile, mirror = _profiles(env, env_ids)
  if not hasattr(env, "_contact_adapt_profile"):
    env._contact_adapt_profile = torch.zeros(
      env.num_envs, dtype=torch.long, device=env.device
    )
    env._contact_adapt_mirror = torch.ones(env.num_envs, device=env.device)

  env._contact_adapt_profile[env_ids] = profile
  env._contact_adapt_mirror[env_ids] = mirror
  s, gain_s = _curriculum(_iteration(env))
  robot = env.scene["robot"]
  action = env.action_manager.get_term("joint_pos")
  if not isinstance(action, ContactAdaptFullTargetAction):
    raise TypeError("ContactAdapt randomization requires full-target action")

  action.plant_static_zero[env_ids] = 0.0
  action.plant_load_deflection_max[env_ids] = 0.0
  action.plant_compliance_tau[env_ids] = 0.20

  for actuator in robot.actuators:
    if isinstance(actuator, IdealPdActuator):
      _randomize_fast_ideal_actuator(
        env,
        actuator,
        action,
        env_ids,
        profile,
        mirror,
        s,
        gain_s,
      )
      continue

    if not isinstance(actuator, ContactAdaptActuator):
      continue

    names = actuator.target_names
    z = _structured_z(env, len(env_ids), names, profile)
    target = _joint_sides(names, env.device)
    selected_side = torch.where(mirror < 0.0, 0, 1)
    on_selected = (target.unsqueeze(0) >= 0) & (
      target.unsqueeze(0) == selected_side.unsqueeze(1)
    )
    tail = profile.unsqueeze(1) >= 2

    kp_scale = _multiplicative(z, 0.50, 1.50, gain_s)
    kd_scale = _multiplicative(z.roll(1, 1), 0.50, 2.00, gain_s)
    strength = _multiplicative(z.roll(2, 1), 0.55, 1.15, s)
    corner = _multiplicative(z.roll(3, 1), 0.70, 1.20, s)
    friction = _multiplicative(z.roll(4, 1), 0.50, 1.50, s)

    weak = (profile == 2).unsqueeze(1) & on_selected
    ankle_geometry = (profile == 3).unsqueeze(1) & on_selected
    slow = (profile == 4).unsqueeze(1) & on_selected
    payload = (profile == 5).unsqueeze(1) & on_selected
    kp_scale = torch.where(weak, torch.full_like(kp_scale, 0.50), kp_scale)
    strength = torch.where(
      weak | payload, torch.full_like(strength, 0.55), strength
    )
    kd_scale = torch.where(slow, torch.full_like(kd_scale, 2.00), kd_scale)
    friction = torch.where(slow, torch.full_like(friction, 1.50), friction)
    corner = torch.where(slow, torch.full_like(corner, 0.70), corner)

    group_static = _joint_group_limits(names, (0.035, 0.025, 0.015)).to(env.device)
    group_load = _joint_group_limits(names, (0.070, 0.040, 0.025)).to(env.device)
    group_direction = _joint_group_limits(names, (0.015, 0.008, 0.008)).to(env.device)
    group_transmission = _joint_group_limits(names, (0.08, 0.05, 0.05)).to(env.device)
    static_zero = _additive(z.roll(5, 1), group_static, s)
    load_max = s * z.roll(6, 1).abs() * group_load
    direction = s * z.roll(7, 1).abs() * group_direction
    transmission = s * z.roll(8, 1).abs() * group_transmission
    static_zero = torch.where(
      ankle_geometry, mirror[:, None] * group_static, static_zero
    )
    direction = torch.where(ankle_geometry, group_direction, direction)
    transmission = torch.where(
      ankle_geometry, group_transmission, transmission
    )

    actuator.kp[env_ids] = actuator.nominal_kp[env_ids] * kp_scale
    actuator.kd[env_ids] = actuator.nominal_kd[env_ids] * kd_scale
    actuator.strength[env_ids] = strength
    actuator.corner_scale[env_ids] = corner
    actuator.deadzone[env_ids] = (
      s * z.roll(9, 1).abs() * 0.03 * actuator.nominal_limit[env_ids]
    )
    actuator.friction_scale[env_ids] = friction
    actuator.lag_s[env_ids] = s * z.roll(10, 1).abs() * 0.030
    actuator.lag_s[env_ids] = torch.where(
      weak | slow,
      torch.full_like(actuator.lag_s[env_ids], 0.030),
      actuator.lag_s[env_ids],
    )
    actuator.static_zero[env_ids] = static_zero
    actuator.load_deflection_max[env_ids] = torch.where(
      weak, group_load, load_max
    )
    actuator.direction_bias[env_ids] = direction
    actuator.transmission_amplitude[env_ids] = transmission
    actuator.transmission_phase[env_ids] = (
      2.0 * math.pi * torch.rand_like(z)
    )
    actuator.compliance_tau[env_ids] = 0.08 + 0.42 * torch.rand_like(z)
    actuator.encoder_cutoff_hz[env_ids] = 20.0 + 20.0 * torch.rand_like(z)
    actuator.tau_est_scale[env_ids] = _multiplicative(
      z.roll(11, 1), 0.60, 1.30, s
    )
    actuator.tau_est_bias[env_ids] = (
      s * z.roll(12, 1) * 0.05 * actuator.nominal_limit[env_ids]
    )
    actuator.tau_est_cutoff_hz[env_ids] = 10.0 + 25.0 * torch.rand_like(z)
    actuator.tau_est_noise_std[env_ids] = (
      s * torch.rand_like(z) * 0.02 * actuator.nominal_limit[env_ids]
    )
    actuator.slow_tau[env_ids] = 2.0 + 3.0 * torch.rand_like(z)
    actuator.slow_drift_scale[env_ids] = (
      ((profile != 0).float() * s).unsqueeze(1)
    )

    nominal = profile == 0
    if nominal.any():
      ids = env_ids[nominal]
      actuator.kp[ids] = actuator.nominal_kp[ids]
      actuator.kd[ids] = actuator.nominal_kd[ids]
      actuator.strength[ids] = 1.0
      actuator.corner_scale[ids] = 1.0
      actuator.deadzone[ids] = 0.0
      actuator.friction_scale[ids] = 1.0
      actuator.lag_s[ids] = 0.0
      actuator.static_zero[ids] = 0.0
      actuator.load_deflection_max[ids] = 0.0
      actuator.direction_bias[ids] = 0.0
      actuator.transmission_amplitude[ids] = 0.0
      actuator.tau_est_scale[ids] = 1.0
      actuator.tau_est_bias[ids] = 0.0
      actuator.tau_est_noise_std[ids] = 0.0
      actuator.slow_drift_scale[ids] = 0.0

  sampled_delay = torch.randint(0, 3, (len(env_ids),), device=env.device)
  sampled_delay = torch.floor(s * sampled_delay.float() + 0.5).long()
  sampled_delay[profile == 0] = 0
  sampled_delay[profile == 4] = 2
  action.set_action_delay(env_ids, sampled_delay)

  _randomize_foot_contact(env, env_ids, profile, mirror, s)
  _randomize_body(env, env_ids, profile, mirror, s)
  _randomize_floor(env, env_ids, profile, s)


@requires_model_fields(
  "body_mass",
  "body_ipos",
  "body_inertia",
  "body_iquat",
  "body_pos",
  "body_quat",
  "geom_pos",
  "geom_quat",
  "geom_friction",
  "geom_solref",
  "body_subtreemass",
  "dof_invweight0",
  "body_invweight0",
  "tendon_length0",
  "tendon_invweight0",
  recompute=RecomputeLevel.none,
)
def randomize_contact_adapt_fast_domain(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | slice | None,
  matched29_schedule: bool = False,
) -> None:
  """Keep slow model properties stable and refresh them every 5k iterations."""
  if env_ids is None:
    requested_ids = torch.arange(
      env.num_envs, device=env.device, dtype=torch.long
    )
  elif isinstance(env_ids, slice):
    requested_ids = torch.arange(
      env.num_envs, device=env.device, dtype=torch.long
    )[env_ids]
  else:
    requested_ids = env_ids.to(env.device, dtype=torch.long)

  iteration = _iteration(env)
  if matched29_schedule and iteration < 2_000.0:
    return

  model_bucket = int(iteration // 5_000.0)
  if not hasattr(env, "_contact_adapt_model_bucket"):
    env._contact_adapt_model_bucket = torch.full(
      (env.num_envs,), -1, dtype=torch.long, device=env.device
    )
    env._contact_adapt_profile = torch.zeros(
      env.num_envs, dtype=torch.long, device=env.device
    )
    env._contact_adapt_mirror = torch.ones(
      env.num_envs, device=env.device
    )

  refresh_mask = env._contact_adapt_model_bucket[requested_ids] != model_bucket
  refresh_ids = requested_ids[refresh_mask]
  if len(refresh_ids) > 0:
    refresh_profile, refresh_mirror = _profiles(
      env,
      refresh_ids,
      matched29_schedule=matched29_schedule,
    )
    env._contact_adapt_profile[refresh_ids] = refresh_profile
    env._contact_adapt_mirror[refresh_ids] = refresh_mirror
    env._contact_adapt_model_bucket[refresh_ids] = model_bucket

  randomization_scale, gain_scale = _curriculum(
    iteration,
    matched29_schedule=matched29_schedule,
  )
  profile = env._contact_adapt_profile[requested_ids]
  mirror = env._contact_adapt_mirror[requested_ids]
  robot = env.scene["robot"]
  action = env.action_manager.get_term("joint_pos")
  if not isinstance(action, ContactAdaptFullTargetAction):
    raise TypeError("ContactAdapt randomization requires full-target action")

  action.plant_static_zero[requested_ids] = 0.0
  action.plant_load_deflection_max[requested_ids] = 0.0
  action.plant_compliance_tau[requested_ids] = 0.20
  for actuator in robot.actuators:
    if not isinstance(actuator, IdealPdActuator):
      raise TypeError(
        "Fast ContactAdapt requires the official IdealPdActuator plant"
      )

    _randomize_fast_ideal_actuator(
      env,
      actuator,
      action,
      requested_ids,
      profile,
      mirror,
      randomization_scale,
      gain_scale,
    )

  sampled_delay = torch.randint(
    0, 3, (len(requested_ids),), device=env.device
  )
  if iteration < 20_000.0:
    sampled_delay = torch.floor(
      randomization_scale * sampled_delay.float() + 0.5
    ).long()
  else:
    delay_progress = min((iteration - 20_000.0) / 30_000.0, 1.0)
    delay_start = torch.floor(0.70 * sampled_delay.float() + 0.5).long()
    sampled_delay = _stochastic_interpolate_integer(
      delay_start,
      sampled_delay,
      delay_progress,
    )

  sampled_delay[profile == 0] = 0
  sampled_delay[profile == 4] = 2
  action.set_action_delay(requested_ids, sampled_delay)

  if len(refresh_ids) > 0:
    refresh_profile = env._contact_adapt_profile[refresh_ids]
    refresh_mirror = env._contact_adapt_mirror[refresh_ids]
    _randomize_foot_contact(
      env,
      refresh_ids,
      refresh_profile,
      refresh_mirror,
      randomization_scale,
    )
    _randomize_body(
      env, refresh_ids, refresh_profile, refresh_mirror, randomization_scale
    )
    _randomize_floor(env, refresh_ids, refresh_profile, randomization_scale)
    env.sim.recompute_constants(RecomputeLevel.set_const)

  nominal_target, tail_target = _profile_probabilities(
    iteration,
    matched29_schedule=matched29_schedule,
  )
  log = env.extras.setdefault("log", {})
  log["Metrics/contact_adapt_randomization_scale"] = (
    randomization_scale
  )
  log["Metrics/contact_adapt_gain_scale"] = gain_scale
  log["Metrics/contact_adapt_nominal_profile_target"] = (
    nominal_target
  )
  log["Metrics/contact_adapt_tail_profile_target"] = tail_target
  log["Metrics/contact_adapt_profile_refresh_fraction"] = (
    (env._contact_adapt_model_bucket == model_bucket).float().mean()
  )


def _randomize_foot_contact(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  profile: torch.Tensor,
  mirror: torch.Tensor,
  scale: float,
) -> None:
  robot = env.scene["robot"]
  global_mu = 0.60 + scale * torch.randn(len(env_ids), device=env.device).clamp(-1, 1) * 0.65
  global_mu.clamp_(0.35, 1.25)
  global_mu[profile == 0] = 0.60

  for side_index, side in enumerate(("left", "right")):
    local_ids, names = robot.find_geoms((rf"^{side}_foot[1-7]_collision$",))
    if len(local_ids) != 7:
      raise RuntimeError(f"ContactAdapt expected 7 {side} foot geoms, got {names}")

    local_ids_tensor = torch.tensor(local_ids, device=env.device, dtype=torch.long)
    global_ids = robot.indexing.geom_ids[local_ids_tensor].long()
    default_pos = env.sim.get_default_field("geom_pos")[global_ids]
    default_quat = env.sim.get_default_field("geom_quat")[global_ids]
    shape = (len(env_ids), 1)
    exact = profile == 0
    offset_limit = torch.tensor([0.005, 0.004, 0.004], device=env.device)
    offset = (2.0 * torch.rand(len(env_ids), 3, device=env.device) - 1.0)
    offset *= offset_limit * scale
    rpy_limit = torch.tensor(
      [math.radians(2.0), math.radians(2.0), math.radians(1.0)],
      device=env.device,
    )
    rpy = (2.0 * torch.rand(len(env_ids), 3, device=env.device) - 1.0)
    rpy *= rpy_limit * scale
    offset[exact] = 0.0
    rpy[exact] = 0.0

    x = default_pos[:, 0]
    y = default_pos[:, 1]
    x_norm = (x - x.mean()) / x.abs().amax().clamp_min(1.0e-4)
    y_norm = (y - y.mean()) / y.abs().amax().clamp_min(1.0e-4)
    wedge_x = (2.0 * torch.rand(shape, device=env.device) - 1.0) * 0.004 * scale
    wedge_y = (2.0 * torch.rand(shape, device=env.device) - 1.0) * 0.003 * scale
    crown = (2.0 * torch.rand(shape, device=env.device) - 1.0) * 0.002 * scale
    z_shape = (
      wedge_x * x_norm[None, :]
      + wedge_y * y_norm[None, :]
      + crown * (x_norm.square() + y_norm.square())[None, :]
    )
    z_shape[exact] = 0.0
    position = default_pos.unsqueeze(0) + offset[:, None, :]
    position[:, :, 2] += z_shape
    env_grid, geom_grid = torch.meshgrid(env_ids, global_ids, indexing="ij")
    env.sim.model.geom_pos[env_grid, geom_grid] = position

    rotation = quat_from_euler_xyz(rpy[:, 0], rpy[:, 1], rpy[:, 2])
    rotation = rotation[:, None, :].expand(-1, 7, -1)
    env.sim.model.geom_quat[env_grid, geom_grid] = quat_mul(
      rotation, default_quat.unsqueeze(0).expand(len(env_ids), -1, -1)
    )

    side_factor = _multiplicative(
      torch.randn(len(env_ids), device=env.device).clamp(-1, 1),
      0.75,
      1.25,
      scale,
    )
    rx = (2.0 * torch.rand(shape, device=env.device) - 1.0) * 0.05 * scale
    ry = (2.0 * torch.rand(shape, device=env.device) - 1.0) * 0.05 * scale
    spatial = (1.0 + rx * x_norm[None, :] + ry * y_norm[None, :]).clamp(0.90, 1.10)
    selected = torch.where(mirror < 0.0, 0, 1) == side_index
    low_traction = (profile == 5) & selected
    side_factor[low_traction] = 0.75
    mu = (global_mu[:, None] * side_factor[:, None] * spatial).clamp(0.20, 1.50)
    mu[low_traction] = 0.20
    env.sim.model.geom_friction[env_grid, geom_grid, 0] = mu
    sampled_time_constant = 0.012 + 0.028 * torch.rand(
      shape, device=env.device
    )
    sampled_damping_ratio = 0.70 + 0.80 * torch.rand(
      shape, device=env.device
    )
    time_constant, damping_ratio = _interpolate_contact_solref(
      sampled_time_constant, sampled_damping_ratio, scale
    )
    time_constant[exact] = 0.02
    damping_ratio[exact] = 1.0
    env.sim.model.geom_solref[env_grid, geom_grid, 0] = time_constant.expand(-1, 7)
    env.sim.model.geom_solref[env_grid, geom_grid, 1] = damping_ratio.expand(-1, 7)


def _randomize_body(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  profile: torch.Tensor,
  mirror: torch.Tensor,
  scale: float,
) -> None:
  robot = env.scene["robot"]
  local_ids = torch.arange(len(robot.body_names), device=env.device)
  global_ids = robot.indexing.body_ids[local_ids].long()
  default_mass = env.sim.get_default_field("body_mass")[global_ids]
  default_inertia = env.sim.get_default_field("body_inertia")[global_ids]
  default_ipos = env.sim.get_default_field("body_ipos")[global_ids]
  mass_scale = 1.0 + scale * (
    2.0 * torch.rand(len(env_ids), len(global_ids), device=env.device) - 1.0
  ) * 0.10
  inertia_scale = 1.0 + scale * (
    2.0 * torch.rand(len(env_ids), len(global_ids), device=env.device) - 1.0
  ) * 0.10
  exact = profile == 0
  mass_scale[exact] = 1.0
  inertia_scale[exact] = 1.0
  env_grid, body_grid = torch.meshgrid(env_ids, global_ids, indexing="ij")
  env.sim.model.body_mass[env_grid, body_grid] = default_mass * mass_scale
  env.sim.model.body_inertia[env_grid, body_grid] = default_inertia * inertia_scale[:, :, None]
  env.sim.model.body_ipos[env_grid, body_grid] = default_ipos

  torso_local, _ = robot.find_bodies(("torso_link",))
  if len(torso_local) != 1:
    raise RuntimeError("ContactAdapt requires one torso_link")

  torso_global = robot.indexing.body_ids[torso_local[0]].long()
  com_limit = torch.tensor([0.03, 0.04, 0.03], device=env.device)
  com = (2.0 * torch.rand(len(env_ids), 3, device=env.device) - 1.0)
  com *= com_limit * scale
  selected_sign = mirror[:, None]
  tail = profile >= 2
  com[tail, 1] = selected_sign[tail, 0] * com_limit[1]
  com[exact] = 0.0
  env.sim.model.body_ipos[env_ids, torso_global] = default_ipos[
    local_ids == torso_local[0]
  ] + com

  payload_side = torch.where(
    torch.rand(len(env_ids), device=env.device) < 0.5,
    torch.zeros(len(env_ids), dtype=torch.long, device=env.device),
    torch.ones(len(env_ids), dtype=torch.long, device=env.device),
  )
  payload_side[profile == 5] = torch.where(mirror[profile == 5] < 0.0, 0, 1)
  payload = 1.5 * scale * torch.rand(len(env_ids), device=env.device)
  payload[profile == 5] = 1.5
  payload[exact] = 0.0
  for side_index, side in enumerate(("left", "right")):
    shoulder_local, _ = robot.find_bodies((f"{side}_shoulder_pitch_link",))
    if len(shoulder_local) != 1:
      raise RuntimeError(f"ContactAdapt requires {side}_shoulder_pitch_link")

    shoulder_global = robot.indexing.body_ids[shoulder_local[0]].long()
    selected = payload_side == side_index
    env.sim.model.body_mass[env_ids[selected], shoulder_global] += payload[selected]


def _randomize_floor(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  profile: torch.Tensor,
  scale: float,
) -> None:
  terrain_body = mujoco.mj_name2id(
    env.sim.mj_model, mujoco.mjtObj.mjOBJ_BODY, "terrain"
  )
  if terrain_body < 0:
    raise RuntimeError("ContactAdapt requires a named terrain body")

  default_pos = env.sim.get_default_field("body_pos")[terrain_body]
  default_quat = env.sim.get_default_field("body_quat")[terrain_body]
  exact = profile == 0
  roll_pitch = (
    2.0 * torch.rand(len(env_ids), 2, device=env.device) - 1.0
  ) * math.radians(3.0) * scale
  height = (
    2.0 * torch.rand(len(env_ids), device=env.device) - 1.0
  ) * 0.005 * scale
  roll_pitch[exact] = 0.0
  height[exact] = 0.0
  rotation = quat_from_euler_xyz(
    roll_pitch[:, 0], roll_pitch[:, 1], torch.zeros_like(height)
  )
  env.sim.model.body_pos[env_ids, terrain_body] = default_pos
  env.sim.model.body_pos[env_ids, terrain_body, 2] += height
  env.sim.model.body_quat[env_ids, terrain_body] = quat_mul(
    rotation, default_quat.unsqueeze(0).expand(len(env_ids), -1)
  )


class contact_adapt_push:
  """Contract push process: 30% non-nominal envs, horizontal torso force."""

  def __init__(self, cfg, env: ManagerBasedRlEnv) -> None:
    self.env = env
    self.robot = env.scene["robot"]
    body_ids, names = self.robot.find_bodies(("torso_link",))
    if len(body_ids) != 1:
      raise RuntimeError(f"ContactAdapt push requires torso_link, got {names}")

    self.body_ids = body_ids
    self.enabled = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    self.active = torch.zeros_like(self.enabled)
    self.timer = torch.zeros(env.num_envs, device=env.device)
    self.force = torch.zeros(env.num_envs, 1, 3, device=env.device)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      ids = torch.arange(self.env.num_envs, device=self.env.device)
    elif isinstance(env_ids, slice):
      ids = torch.arange(self.env.num_envs, device=self.env.device)[env_ids]
    else:
      ids = env_ids

    zeros = torch.zeros(len(ids), 1, 3, device=self.env.device)
    self.robot.write_external_wrench_to_sim(
      zeros, zeros, env_ids=ids, body_ids=self.body_ids
    )
    profile = getattr(
      self.env,
      "_contact_adapt_profile",
      torch.zeros(self.env.num_envs, dtype=torch.long, device=self.env.device),
    )
    probability = _push_probability(_effective_push_iteration(self.env))
    enabled = (
      (profile[ids] != 0)
      & (torch.rand(len(ids), device=self.env.device) < probability)
    )
    self.enabled[ids] = enabled
    self.active[ids] = False
    self.timer[ids] = 2.0 + 4.0 * torch.rand(len(ids), device=self.env.device)
    self.force[ids] = 0.0

  def __call__(self, env, env_ids, **kwargs) -> None:
    del env, env_ids, kwargs
    probability = _push_probability(_effective_push_iteration(self.env))
    log = self.env.extras.setdefault("log", {})
    log["Metrics/contact_adapt_push_probability"] = (
      probability
    )

    self.timer[self.enabled] -= self.env.step_dt
    expire = self.active & (self.timer <= 0.0)
    if expire.any():
      ids = expire.nonzero(as_tuple=False).squeeze(-1)
      zeros = torch.zeros(len(ids), 1, 3, device=self.env.device)
      self.robot.write_external_wrench_to_sim(
        zeros, zeros, env_ids=ids, body_ids=self.body_ids
      )
      self.force[ids] = 0.0
      self.active[ids] = False
      self.timer[ids] = 4.0 + 6.0 * torch.rand(len(ids), device=self.env.device)

    trigger = self.enabled & ~self.active & (self.timer <= 0.0)
    if trigger.any():
      ids = trigger.nonzero(as_tuple=False).squeeze(-1)
      magnitude = 40.0 + 60.0 * torch.rand(len(ids), device=self.env.device)
      azimuth = (2.0 * torch.rand(len(ids), device=self.env.device) - 1.0) * math.pi
      forces = torch.zeros(len(ids), 1, 3, device=self.env.device)
      forces[:, 0, 0] = magnitude * torch.cos(azimuth)
      forces[:, 0, 1] = magnitude * torch.sin(azimuth)
      torques = torch.zeros_like(forces)
      self.robot.write_external_wrench_to_sim(
        forces, torques, env_ids=ids, body_ids=self.body_ids
      )
      self.force[ids] = forces
      self.active[ids] = True
      self.timer[ids] = 0.10 + 0.15 * torch.rand(len(ids), device=self.env.device)

    log["Metrics/contact_adapt_push_active"] = (
      self.active.float().mean()
    )
