"""Stateful H2 actuator used by the ContactAdapt V1 training contract."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

import mujoco
import torch

from mjlab.actuator import Actuator, ActuatorCfg, ActuatorCmd
from mjlab.utils.spec import create_motor_actuator

if TYPE_CHECKING:
  from mjlab.entity import Entity


class ContactAdaptActuator(Actuator["ContactAdaptActuatorCfg"]):
  """Motor-torque actuator with encoder/load and output-side uncertainty.

  The class deliberately keeps the simulated encoder in the control loop.  This is
  the important distinction from observation-only noise: both the low-level PD and
  the policy observe the same load-dependent encoder state.
  """

  cfg: ContactAdaptActuatorCfg

  def _resolve_parameter(
    self,
    value: float | dict[str, float],
    target_names: list[str],
    label: str,
  ) -> list[float]:
    if isinstance(value, (int, float)):
      return [float(value)] * len(target_names)

    resolved = []
    for target_name in target_names:
      matches = [
        parameter for pattern, parameter in value.items()
        if re.fullmatch(pattern, target_name)
      ]
      if len(matches) != 1:
        raise ValueError(
          f"ContactAdapt {label} for {target_name!r} matched {len(matches)} entries"
        )

      resolved.append(float(matches[0]))

    return resolved

  def edit_spec(self, spec: mujoco.MjSpec, target_names: list[str]) -> None:
    effort_limits = self._resolve_parameter(
      self.cfg.effort_limit, target_names, "effort_limit"
    )
    for target_name, effort_limit in zip(target_names, effort_limits, strict=True):
      actuator = create_motor_actuator(
        spec,
        target_name,
        effort_limit=effort_limit,
        armature=self.cfg.armature,
        frictionloss=self.cfg.frictionloss,
        transmission_type=self.cfg.transmission_type,
      )
      self._mjs_actuators.append(actuator)

  def initialize(self, mj_model, model, data, device: str) -> None:
    super().initialize(mj_model, model, data, device)
    shape = (data.nworld, len(self.target_names))

    def full(value: float) -> torch.Tensor:
      return torch.full(shape, value, dtype=torch.float, device=device)

    def parameter(value: float | dict[str, float], label: str) -> torch.Tensor:
      row = torch.tensor(
        self._resolve_parameter(value, self.target_names, label),
        dtype=torch.float,
        device=device,
      )
      return row.unsqueeze(0).expand(data.nworld, -1).clone()

    self.nominal_kp = parameter(self.cfg.stiffness, "stiffness")
    self.nominal_kd = parameter(self.cfg.damping, "damping")
    self.nominal_limit = parameter(self.cfg.effort_limit, "effort_limit")
    self.full_torque_speed = parameter(
      self.cfg.full_torque_speed, "full_torque_speed"
    )
    self.no_load_speed = parameter(self.cfg.no_load_speed, "no_load_speed")
    self.kp = self.nominal_kp.clone()
    self.kd = self.nominal_kd.clone()
    self.strength = full(1.0)
    self.corner_scale = full(1.0)
    self.deadzone = full(0.0)
    self.friction_scale = full(1.0)
    self.lag_s = full(0.0)
    self.static_zero = full(0.0)
    self.load_deflection_max = full(0.0)
    self.direction_bias = full(0.0)
    self.transmission_amplitude = full(0.0)
    self.transmission_phase = full(0.0)
    self.compliance_tau = full(0.20)
    self.encoder_cutoff_hz = full(30.0)
    self.tau_est_scale = full(1.0)
    self.tau_est_bias = full(0.0)
    self.tau_est_cutoff_hz = full(25.0)
    self.tau_est_noise_std = full(0.0)
    self.slow_strength = full(0.0)
    self.slow_zero = full(0.0)
    self.slow_tau = full(3.5)
    self.slow_drift_scale = full(0.0)

    self.load_deflection = full(0.0)
    self.q_encoder = full(0.0)
    self.dq_encoder = full(0.0)
    self._q_encoder_prev = full(0.0)
    self.tau_request = full(0.0)
    self.tau_motor = full(0.0)
    self.tau_applied = full(0.0)
    self.effective_tau_limit = self.nominal_limit.clone()
    self.tau_est = full(0.0)
    self._initialized = torch.zeros(data.nworld, dtype=torch.bool, device=device)
    self._physics_step = 0

  def _encoder_state(self, cmd: ActuatorCmd) -> None:
    dt = self.cfg.physics_dt
    rho = torch.exp(-dt / self.compliance_tau.clamp_min(1.0e-3))
    tau_scale = 0.5 * self.nominal_limit
    target = self.load_deflection_max * torch.tanh(
      self.tau_applied / tau_scale.clamp_min(1.0e-6)
    )
    self.load_deflection.mul_(rho).add_((1.0 - rho) * target)

    q_encoder = (
      cmd.pos
      + self.static_zero
      + self.slow_zero
      + self.load_deflection
      + self.direction_bias * torch.tanh(cmd.vel / 0.1)
    )
    pending = ~self._initialized
    pending = pending[:, None]
    self._q_encoder_prev.copy_(
      torch.where(pending, q_encoder, self._q_encoder_prev)
    )
    self.dq_encoder.copy_(torch.where(pending, cmd.vel, self.dq_encoder))
    self._initialized.fill_(True)

    dq_raw = (q_encoder - self._q_encoder_prev) / dt
    alpha = torch.exp(
      -2.0 * math.pi * self.encoder_cutoff_hz.clamp_min(1.0) * dt
    )
    self.dq_encoder.mul_(alpha).add_((1.0 - alpha) * dq_raw)
    self.q_encoder.copy_(q_encoder)
    self._q_encoder_prev.copy_(q_encoder)

  def _update_slow_drift(self) -> None:
    if self._physics_step % self.cfg.policy_decimation != 0:
      return

    dt = self.cfg.physics_dt * self.cfg.policy_decimation
    rho = torch.exp(-dt / self.slow_tau.clamp_min(1.0e-3))
    noise_scale = torch.sqrt((1.0 - rho.square()).clamp_min(0.0))
    self.slow_strength.mul_(rho).add_(
      noise_scale * torch.randn_like(self.slow_strength)
      * self.slow_drift_scale * (0.05 / 3.0)
    )
    strength_bound = 0.05 * self.slow_drift_scale
    self.slow_strength.copy_(torch.maximum(
      torch.minimum(self.slow_strength, strength_bound), -strength_bound
    ))
    self.slow_zero.mul_(rho).add_(
      noise_scale * torch.randn_like(self.slow_zero)
      * self.slow_drift_scale * (0.005 / 3.0)
    )
    zero_bound = 0.005 * self.slow_drift_scale
    self.slow_zero.copy_(torch.maximum(
      torch.minimum(self.slow_zero, zero_bound), -zero_bound
    ))

  def compute(self, cmd: ActuatorCmd) -> torch.Tensor:
    if self.cfg.fast_mode:
      return self._compute_fast(cmd)

    self._update_slow_drift()
    self._encoder_state(cmd)

    request = self.kp * (cmd.position_target - self.q_encoder)
    request += self.kd * (cmd.velocity_target - self.dq_encoder)
    request += cmd.effort_target
    self.tau_request.copy_(request)

    request = torch.sign(request) * torch.relu(request.abs() - self.deadzone)
    lag_alpha = 1.0 - torch.exp(
      -self.cfg.physics_dt / self.lag_s.clamp_min(self.cfg.physics_dt * 0.25)
    )
    lag_alpha = torch.where(self.lag_s > 0.0, lag_alpha, torch.ones_like(lag_alpha))
    self.tau_motor.add_(lag_alpha * (request - self.tau_motor))

    x1 = self.full_torque_speed * self.corner_scale
    x2 = self.no_load_speed * self.corner_scale
    positive_work = self.tau_motor * self.dq_encoder > 0.0
    speed_scale = ((x2 - self.dq_encoder.abs()) / (x2 - x1).clamp_min(1.0e-6)).clamp(0.0, 1.0)
    speed_scale = torch.where(self.dq_encoder.abs() <= x1, 1.0, speed_scale)
    motor_limit = torch.where(
      positive_work, self.nominal_limit * speed_scale, self.nominal_limit
    )
    motor = torch.clamp(self.tau_motor, -motor_limit, motor_limit)

    ratio = 1.0 + self.transmission_amplitude * torch.sin(
      cmd.pos + self.transmission_phase
    )
    strength = (self.strength + self.slow_strength).clamp(0.10, 1.30)
    output_limit = (strength * ratio * motor_limit).clamp_min(1.0e-4)
    tau = strength * ratio * motor
    tau -= (
      0.02 * self.nominal_limit * self.friction_scale
      * torch.tanh(self.dq_encoder / 0.01)
    )
    tau -= (
      0.002 * self.nominal_limit * self.friction_scale * self.dq_encoder
    )
    tau = torch.clamp(tau, -self.nominal_limit, self.nominal_limit)
    self.tau_applied.copy_(tau)
    self.effective_tau_limit.copy_(
      torch.minimum(output_limit, self.nominal_limit)
    )

    tau_est_target = self.tau_est_scale * motor + self.tau_est_bias
    tau_est_alpha = 1.0 - torch.exp(
      -2.0 * math.pi * self.tau_est_cutoff_hz.clamp_min(1.0)
      * self.cfg.physics_dt
    )
    self.tau_est.add_(tau_est_alpha * (tau_est_target - self.tau_est))
    self._physics_step += 1
    return tau

  def _compute_fast(self, cmd: ActuatorCmd) -> torch.Tensor:
    """Low-order deployable plant used by the throughput-bounded contract."""
    dt = self.cfg.physics_dt
    rho = torch.exp(-dt / self.compliance_tau.clamp_min(1.0e-3))
    target = self.load_deflection_max * torch.tanh(
      self.tau_applied / (0.5 * self.nominal_limit).clamp_min(1.0e-6)
    )
    self.load_deflection.mul_(rho).add_((1.0 - rho) * target)
    self.q_encoder.copy_(cmd.pos + self.static_zero + self.load_deflection)
    self.dq_encoder.copy_(cmd.vel)
    self._q_encoder_prev.copy_(self.q_encoder)
    self._initialized.fill_(True)

    request = self.kp * (cmd.position_target - self.q_encoder)
    request += self.kd * (cmd.velocity_target - self.dq_encoder)
    request += cmd.effort_target
    self.tau_request.copy_(request)

    lag_alpha = 1.0 - torch.exp(
      -dt / self.lag_s.clamp_min(dt * 0.25)
    )
    lag_alpha = torch.where(
      self.lag_s > 0.0, lag_alpha, torch.ones_like(lag_alpha)
    )
    self.tau_motor.add_(lag_alpha * (request - self.tau_motor))

    strength = self.strength.clamp(0.10, 1.30)
    effective_limit = torch.minimum(
      strength * self.nominal_limit, self.nominal_limit
    ).clamp_min(1.0e-4)
    tau = torch.clamp(strength * self.tau_motor, -effective_limit, effective_limit)
    self.tau_applied.copy_(tau)
    self.effective_tau_limit.copy_(effective_limit)
    self.tau_est.copy_(tau)
    self._physics_step += 1
    return tau

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)

    for tensor in (
      self.load_deflection,
      self.q_encoder,
      self.dq_encoder,
      self._q_encoder_prev,
      self.tau_request,
      self.tau_motor,
      self.tau_applied,
      self.tau_est,
      self.slow_strength,
      self.slow_zero,
    ):
      tensor[env_ids] = 0.0

    self._initialized[env_ids] = False


@dataclass(kw_only=True)
class ContactAdaptActuatorCfg(ActuatorCfg):
  stiffness: float | dict[str, float]
  damping: float | dict[str, float]
  effort_limit: float | dict[str, float]
  full_torque_speed: float | dict[str, float]
  no_load_speed: float | dict[str, float]
  physics_dt: float = 0.005
  policy_decimation: int = 4
  fast_mode: bool = False

  def build(
    self, entity: Entity, target_ids: list[int], target_names: list[str]
  ) -> ContactAdaptActuator:
    return ContactAdaptActuator(self, entity, target_ids, target_names)
