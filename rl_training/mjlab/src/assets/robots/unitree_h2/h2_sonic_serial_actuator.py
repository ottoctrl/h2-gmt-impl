"""Fast serial actuator with H2_loop-equivalent motor-side saturation."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np
import torch

from mjlab.actuator import Actuator, ActuatorCfg, ActuatorCmd
from mjlab.utils.spec import create_motor_actuator


@dataclass(kw_only=True)
class H2LoopTransmissionActuatorCfg(ActuatorCfg):
  joint_order: tuple[str, ...]
  stiffnesses: tuple[float, ...]
  dampings: tuple[float, ...]
  motor_effort_limits: tuple[float, ...]
  domain_low: tuple[float, ...]
  domain_high: tuple[float, ...]
  coefficients: tuple
  dynamics_domain_low: tuple[float, ...]
  dynamics_domain_high: tuple[float, ...]
  velocity_map_coefficients: tuple
  physical_damping: tuple[float, ...]
  physical_frictionloss: tuple[float, ...]
  output_armatures: tuple[float, ...]
  serial_baseline_damping: tuple[float, ...]
  serial_baseline_frictionloss: tuple[float, ...]
  enable_armature: bool = False
  enable_passive_damping: bool = False
  enable_passive_friction: bool = False
  friction_velocity_scale: float = 0.05
  minimum_singular_value: float = 0.1

  def __post_init__(self) -> None:
    super().__post_init__()
    size = len(self.joint_order)
    if self.target_names_expr != self.joint_order:
      raise ValueError("Transmission targets must use the declared joint order")

    for values in (
      self.stiffnesses,
      self.dampings,
      self.motor_effort_limits,
      self.domain_low,
      self.domain_high,
      self.dynamics_domain_low,
      self.dynamics_domain_high,
      self.output_armatures,
      self.serial_baseline_damping,
      self.serial_baseline_frictionloss,
    ):
      if len(values) != size:
        raise ValueError("Transmission configuration dimensions do not match")

    if size not in (1, 2):
      raise ValueError("Only one- and two-axis H2 transmissions are supported")

    if self.minimum_singular_value <= 0.0:
      raise ValueError("minimum_singular_value must be positive")

    if self.friction_velocity_scale <= 0.0:
      raise ValueError("friction_velocity_scale must be positive")

  def build(self, entity, target_ids, target_names):
    return H2LoopTransmissionActuator(
      self, entity, target_ids, target_names
    )


class H2LoopTransmissionActuator(
  Actuator[H2LoopTransmissionActuatorCfg]
):
  """Apply output PD, clip in motor coordinates, then map back to outputs."""

  def edit_spec(self, spec: mujoco.MjSpec, target_names: list[str]) -> None:
    if tuple(target_names) != self.cfg.joint_order:
      raise ValueError(
        f"Expected joints {self.cfg.joint_order}, got {tuple(target_names)}"
      )

    armatures = (
      self.cfg.output_armatures
      if self.cfg.enable_armature
      else (self.cfg.armature,) * len(target_names)
    )
    for target_name, armature in zip(
      target_names, armatures, strict=True
    ):
      actuator = create_motor_actuator(
        spec,
        target_name,
        effort_limit=max(self.cfg.motor_effort_limits),
        armature=armature,
        frictionloss=self.cfg.frictionloss,
      )
      # The effective output limit depends on pose. Clipping is performed in
      # compute() after mapping the output PD torque into motor coordinates.
      actuator.forcelimited = False
      actuator.ctrllimited = False
      self._mjs_actuators.append(actuator)

  def initialize(self, mj_model, model, data, device: str) -> None:
    super().initialize(mj_model, model, data, device)
    self._stiffness = torch.tensor(
      self.cfg.stiffnesses, dtype=torch.float, device=device
    )
    self._damping = torch.tensor(
      self.cfg.dampings, dtype=torch.float, device=device
    )
    self._motor_effort_limits = torch.tensor(
      self.cfg.motor_effort_limits, dtype=torch.float, device=device
    )
    self._domain_low = torch.tensor(
      self.cfg.domain_low, dtype=torch.float, device=device
    )
    self._domain_high = torch.tensor(
      self.cfg.domain_high, dtype=torch.float, device=device
    )
    self._coefficients = torch.tensor(
      self.cfg.coefficients, dtype=torch.float, device=device
    )
    self._dynamics_domain_low = torch.tensor(
      self.cfg.dynamics_domain_low, dtype=torch.float, device=device
    )
    self._dynamics_domain_high = torch.tensor(
      self.cfg.dynamics_domain_high, dtype=torch.float, device=device
    )
    self._velocity_map_coefficients = torch.tensor(
      self.cfg.velocity_map_coefficients,
      dtype=torch.float,
      device=device,
    )
    self._physical_damping = torch.tensor(
      self.cfg.physical_damping, dtype=torch.float, device=device
    )
    self._physical_frictionloss = torch.tensor(
      self.cfg.physical_frictionloss, dtype=torch.float, device=device
    )
    self._serial_baseline_damping = torch.tensor(
      self.cfg.serial_baseline_damping,
      dtype=torch.float,
      device=device,
    )
    self._serial_baseline_frictionloss = torch.tensor(
      self.cfg.serial_baseline_frictionloss,
      dtype=torch.float,
      device=device,
    )
    self._fallback_transmission = self._evaluate_transmission(
      0.5 * (self._domain_low + self._domain_high)[None]
    )[0]
    self.last_motor_torque_unclipped = None
    self.last_motor_torque = None
    self.last_motor_saturation = None
    self.last_domain_clamped = None
    self.last_transmission_fallback = None

  @staticmethod
  def _chebyshev_basis(values: torch.Tensor, degree: int) -> torch.Tensor:
    terms = [torch.ones_like(values)]
    if degree > 0:
      terms.append(values)

    for _ in range(2, degree + 1):
      terms.append(2.0 * values * terms[-1] - terms[-2])

    return torch.stack(terms, dim=-1)

  def _evaluate(
    self,
    position: torch.Tensor,
    low: torch.Tensor,
    high: torch.Tensor,
    coefficients: torch.Tensor,
  ) -> torch.Tensor:
    normalized = 2.0 * (position - low) / (high - low) - 1.0
    normalized = torch.clamp(normalized, -1.0, 1.0)
    degree = coefficients.shape[-1] - 1
    first = self._chebyshev_basis(normalized[:, 0], degree)
    if position.shape[1] == 1:
      return torch.einsum("bi,omi->bom", first, coefficients)

    second = self._chebyshev_basis(normalized[:, 1], degree)
    return torch.einsum(
      "bi,bj,omij->bom", first, second, coefficients
    )

  def _evaluate_transmission(self, position: torch.Tensor) -> torch.Tensor:
    return self._evaluate(
      position,
      self._domain_low,
      self._domain_high,
      self._coefficients,
    )

  def _passive_correction(self, cmd: ActuatorCmd) -> torch.Tensor:
    correction = torch.zeros_like(cmd.vel)
    if not (
      self.cfg.enable_passive_damping
      or self.cfg.enable_passive_friction
    ):
      return correction

    velocity_map = self._evaluate(
      cmd.pos,
      self._dynamics_domain_low,
      self._dynamics_domain_high,
      self._velocity_map_coefficients,
    )
    physical_velocity = torch.bmm(
      velocity_map, cmd.vel.unsqueeze(-1)
    ).squeeze(-1)
    if self.cfg.enable_passive_damping:
      target = -torch.bmm(
        velocity_map.transpose(1, 2),
        (self._physical_damping * physical_velocity).unsqueeze(-1),
      ).squeeze(-1)
      baseline = -self._serial_baseline_damping * cmd.vel
      correction += target - baseline

    if self.cfg.enable_passive_friction:
      scale = self.cfg.friction_velocity_scale
      target = -torch.bmm(
        velocity_map.transpose(1, 2),
        (
          self._physical_frictionloss
          * torch.tanh(physical_velocity / scale)
        ).unsqueeze(-1),
      ).squeeze(-1)
      baseline = -self._serial_baseline_frictionloss * torch.tanh(
        cmd.vel / scale
      )
      correction += target - baseline

    return correction

  def _motor_command(
    self, cmd: ActuatorCmd
  ) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
  ]:
    output_torque = self._stiffness * (cmd.position_target - cmd.pos)
    output_torque += self._damping * (cmd.velocity_target - cmd.vel)
    output_torque += cmd.effort_target

    transmission = self._evaluate_transmission(cmd.pos)
    singular_values = torch.linalg.svdvals(transmission)
    fallback = singular_values[:, -1] < self.cfg.minimum_singular_value
    transmission = torch.where(
      fallback[:, None, None],
      self._fallback_transmission[None],
      transmission,
    )
    motor_torque_unclipped = torch.bmm(
      transmission.transpose(1, 2), output_torque.unsqueeze(-1)
    ).squeeze(-1)
    motor_torque = torch.clamp(
      motor_torque_unclipped,
      min=-self._motor_effort_limits,
      max=self._motor_effort_limits,
    )
    return output_torque, motor_torque_unclipped, motor_torque, fallback

  def compute(self, cmd: ActuatorCmd) -> torch.Tensor:
    (
      _,
      motor_torque_unclipped,
      motor_torque,
      fallback,
    ) = self._motor_command(cmd)
    transmission = self._evaluate_transmission(cmd.pos)
    transmission = torch.where(
      fallback[:, None, None],
      self._fallback_transmission[None],
      transmission,
    )
    effective_output_torque = torch.linalg.solve(
      transmission.transpose(1, 2), motor_torque.unsqueeze(-1)
    ).squeeze(-1)
    effective_output_torque += self._passive_correction(cmd)

    self.last_motor_torque_unclipped = motor_torque_unclipped
    self.last_motor_torque = motor_torque
    self.last_motor_saturation = (
      motor_torque_unclipped.abs() > self._motor_effort_limits
    )
    self.last_domain_clamped = (
      (cmd.pos < self._domain_low) | (cmd.pos > self._domain_high)
    ).any(dim=-1)
    self.last_transmission_fallback = fallback
    return effective_output_torque


@lru_cache(maxsize=8)
def _load_checkpoint(path: str) -> dict:
  return torch.load(Path(path), map_location="cpu", weights_only=False)


class _ArtifactDecoder(torch.nn.Module):
  def __init__(self, artifact: dict, device: str) -> None:
    super().__init__()
    input_size = len(artifact["input_mean"])
    output_size = len(artifact["target_mean"])
    width = artifact["width"]
    self.network = torch.nn.Sequential(
      torch.nn.Linear(input_size, width),
      torch.nn.Tanh(),
      torch.nn.Linear(width, width),
      torch.nn.Tanh(),
      torch.nn.Linear(width, output_size),
    ).to(device)
    self.load_state_dict(artifact["state_dict"])
    self.network.eval()
    self.network.requires_grad_(False)
    self.register_buffer(
      "input_mean",
      torch.as_tensor(
        artifact["input_mean"], dtype=torch.float, device=device
      ),
    )
    self.register_buffer(
      "input_scale",
      torch.as_tensor(
        artifact["input_scale"], dtype=torch.float, device=device
      ),
    )
    self.register_buffer(
      "target_mean",
      torch.as_tensor(
        artifact["target_mean"], dtype=torch.float, device=device
      ),
    )
    self.register_buffer(
      "target_scale",
      torch.as_tensor(
        artifact["target_scale"], dtype=torch.float, device=device
      ),
    )

  def forward(self, value: torch.Tensor) -> torch.Tensor:
    normalized = (value - self.input_mean) / self.input_scale
    return self.network(normalized) * self.target_scale + self.target_mean


def _take(
  value: torch.Tensor, artifact: dict, name: str
) -> torch.Tensor:
  start, stop = artifact["shapes"]["slices"][name]
  shape = artifact["shapes"].get(name)
  result = value[:, start:stop]
  return result.reshape((len(result), *shape)) if shape else result


def _inverse_mass(
  value: torch.Tensor, artifact: dict
) -> torch.Tensor:
  start, stop = artifact["shapes"]["slices"][
    "inverse_effective_mass_cholesky"
  ]
  parameters = value[:, start:stop]
  size = artifact["shapes"]["inverse_effective_mass"][0]
  rows_np, columns_np = np.tril_indices(size)
  rows = torch.as_tensor(rows_np, dtype=torch.long, device=value.device)
  columns = torch.as_tensor(
    columns_np, dtype=torch.long, device=value.device
  )
  diagonal = torch.as_tensor(
    rows_np == columns_np, dtype=torch.bool, device=value.device
  )
  parameters = torch.where(diagonal[None], torch.exp(parameters), parameters)
  lower = torch.zeros(
    (len(value), size, size), dtype=value.dtype, device=value.device
  )
  lower[:, rows, columns] = parameters
  return lower @ lower.transpose(1, 2)


def _quaternion_rotation_vector(quaternion: torch.Tensor) -> torch.Tensor:
  quaternion = torch.nn.functional.normalize(quaternion, dim=-1)
  quaternion = torch.where(
    quaternion[..., :1] < 0.0, -quaternion, quaternion
  )
  vector = quaternion[..., 1:]
  vector_norm = torch.linalg.vector_norm(vector, dim=-1, keepdim=True)
  angle = 2.0 * torch.atan2(vector_norm, quaternion[..., :1])
  scale = torch.where(
    vector_norm > 1.0e-9,
    angle / torch.clamp_min(vector_norm, 1.0e-9),
    torch.full_like(angle, 2.0),
  )
  return scale * vector


def _pose_features(
  output_position: torch.Tensor, internal_qpos: torch.Tensor
) -> torch.Tensor:
  motor_count = 1 if internal_qpos.shape[1] == 5 else 2
  motor = internal_qpos[:, :motor_count]
  quaternion = internal_qpos[:, motor_count:].reshape(
    len(internal_qpos), motor_count, 4
  )
  quaternion = torch.nn.functional.normalize(quaternion, dim=-1)
  quaternion = torch.where(
    quaternion[..., :1] < 0.0, -quaternion, quaternion
  )
  hinge = torch.cat((output_position, motor), dim=1)
  return torch.cat(
    (
      hinge,
      torch.sin(hinge),
      torch.cos(hinge),
      quaternion.flatten(1),
      _quaternion_rotation_vector(quaternion).flatten(1),
    ),
    dim=1,
  )


def _reset_features(output_position: torch.Tensor) -> torch.Tensor:
  return torch.cat(
    (
      output_position,
      torch.sin(output_position),
      torch.cos(output_position),
    ),
    dim=1,
  )


def _quaternion_from_rotation_vector(value: torch.Tensor) -> torch.Tensor:
  angle = torch.linalg.vector_norm(value, dim=-1, keepdim=True)
  half_angle = 0.5 * angle
  scale = torch.where(
    angle > 1.0e-9,
    torch.sin(half_angle) / torch.clamp_min(angle, 1.0e-9),
    torch.full_like(angle, 0.5),
  )
  return torch.cat((torch.cos(half_angle), scale * value), dim=-1)


def _integrate_quaternion(
  quaternion: torch.Tensor, angular_velocity: torch.Tensor, dt: float
) -> torch.Tensor:
  delta = _quaternion_from_rotation_vector(angular_velocity * dt)
  scalar = (
    quaternion[..., :1] * delta[..., :1]
    - torch.sum(quaternion[..., 1:] * delta[..., 1:], dim=-1, keepdim=True)
  )
  vector = (
    quaternion[..., :1] * delta[..., 1:]
    + delta[..., :1] * quaternion[..., 1:]
    + torch.linalg.cross(quaternion[..., 1:], delta[..., 1:], dim=-1)
  )
  return torch.nn.functional.normalize(
    torch.cat((scalar, vector), dim=-1), dim=-1
  )


@dataclass(kw_only=True)
class H2LoopHiddenStateActuatorCfg(H2LoopTransmissionActuatorCfg):
  group_name: str
  physical_decoder_path: str
  resolved_decoder_path: str
  constraint_position_decoder_path: str
  reset_decoder_path: str
  equality_position_gain: tuple[float, ...]
  equality_velocity_gain: tuple[float, ...]
  internal_damping: tuple[float, ...]
  internal_frictionloss: tuple[float, ...]
  internal_motor_position_limits: tuple[tuple[float, float], ...]
  direct_output_motor_input: tuple

  def build(self, entity, target_ids, target_names):
    return H2LoopHiddenStateActuator(
      self, entity, target_ids, target_names
    )


class H2LoopHiddenStateActuator(H2LoopTransmissionActuator):
  """Explicit 24-DoF closed-chain memory with a serial output port."""

  cfg: H2LoopHiddenStateActuatorCfg

  def initialize(self, mj_model, model, data, device: str) -> None:
    super().initialize(mj_model, model, data, device)
    group = self.cfg.group_name

    def group_artifact(path: str, schema: str) -> dict:
      checkpoint = _load_checkpoint(path)
      if checkpoint.get("schema") != schema:
        raise RuntimeError(
          f"{path} has schema {checkpoint.get('schema')}, expected {schema}"
        )

      return checkpoint["groups"][group]

    self._physical_artifact = group_artifact(
      self.cfg.physical_decoder_path,
      "h2.sonic_24d_physical_decoder.v1",
    )
    self._resolved_artifact = group_artifact(
      self.cfg.resolved_decoder_path,
      "h2.sonic_24d_resolved_decoder.v1",
    )
    position_artifact = group_artifact(
      self.cfg.constraint_position_decoder_path,
      "h2.sonic_24d_constraint_position_decoder.v1",
    )
    reset_artifact = group_artifact(
      self.cfg.reset_decoder_path,
      "h2.sonic_24d_reset_decoder.v1",
    )
    self._physical_decoder = _ArtifactDecoder(
      self._physical_artifact, device
    )
    self._resolved_decoder = _ArtifactDecoder(
      self._resolved_artifact, device
    )
    self._constraint_position_decoder = _ArtifactDecoder(
      position_artifact, device
    )
    self._reset_decoder = _ArtifactDecoder(reset_artifact, device)
    self._hidden_unit_count = len(reset_artifact["target_mean"]) // 4
    self._equality_position_gain = torch.tensor(
      self.cfg.equality_position_gain, dtype=torch.float, device=device
    )
    self._equality_velocity_gain = torch.tensor(
      self.cfg.equality_velocity_gain, dtype=torch.float, device=device
    )
    self._internal_damping = torch.tensor(
      self.cfg.internal_damping, dtype=torch.float, device=device
    )
    self._internal_frictionloss = torch.tensor(
      self.cfg.internal_frictionloss, dtype=torch.float, device=device
    )
    self._motor_limits = torch.tensor(
      self.cfg.internal_motor_position_limits,
      dtype=torch.float,
      device=device,
    )
    self._direct_output_motor_input = torch.tensor(
      self.cfg.direct_output_motor_input,
      dtype=torch.float,
      device=device,
    )
    self._internal_motor_input = torch.as_tensor(
      self._physical_artifact["motor_input"],
      dtype=torch.float,
      device=device,
    )
    internal_size = self._resolved_artifact["shapes"][
      "inverse_effective_mass"
    ][0]
    qpos_size = self._hidden_unit_count + 4 * self._hidden_unit_count
    self._internal_qpos = torch.zeros(
      (data.nworld, qpos_size), dtype=torch.float, device=device
    )
    self._internal_velocity = torch.zeros(
      (data.nworld, internal_size), dtype=torch.float, device=device
    )
    self._pending_base_acceleration = torch.zeros_like(
      self._internal_velocity
    )
    self._pending_output_acceleration_gain = torch.zeros(
      (data.nworld, internal_size, len(self.cfg.joint_order)),
      dtype=torch.float,
      device=device,
    )
    self._needs_reset = torch.ones(
      data.nworld, dtype=torch.bool, device=device
    )
    self.last_constraint_position = None
    self.last_constraint_velocity = None
    self.last_output_constraint_force = None
    self.last_internal_acceleration = None

  def _reset_from_output(
    self, output_position: torch.Tensor, mask: torch.Tensor
  ) -> None:
    if not torch.any(mask):
      return

    coordinates = self._reset_decoder(_reset_features(output_position[mask]))
    rotation = coordinates[:, self._hidden_unit_count :].reshape(
      len(coordinates), self._hidden_unit_count, 3
    )
    quaternion = _quaternion_from_rotation_vector(rotation)
    self._internal_qpos[mask] = torch.cat(
      (
        coordinates[:, : self._hidden_unit_count],
        quaternion.flatten(1),
      ),
      dim=1,
    )
    self._internal_velocity[mask] = 0.0
    self._pending_base_acceleration[mask] = 0.0
    self._pending_output_acceleration_gain[mask] = 0.0
    self._needs_reset[mask] = False

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      self._needs_reset[:] = True
    else:
      self._needs_reset[env_ids] = True

  def _passive_force(self) -> torch.Tensor:
    velocity = self._internal_velocity
    force = (
      -self._internal_damping * velocity
      - self._internal_frictionloss * torch.tanh(velocity / 0.05)
    )
    motor_position = self._internal_qpos[:, : self._hidden_unit_count]
    motor_velocity = velocity[:, : self._hidden_unit_count]
    lower = self._motor_limits[:, 0]
    upper = self._motor_limits[:, 1]
    lower_force = torch.clamp(
      1000.0 * (lower - motor_position) - 20.0 * motor_velocity,
      max=50.0,
    )
    upper_force = torch.clamp(
      -1000.0 * (motor_position - upper) - 20.0 * motor_velocity,
      min=-50.0,
    )
    force[:, : self._hidden_unit_count] += torch.where(
      motor_position < lower,
      lower_force,
      torch.where(motor_position > upper, upper_force, 0.0),
    )
    return force

  def compute(self, cmd: ActuatorCmd) -> torch.Tensor:
    self._reset_from_output(cmd.pos, self._needs_reset)
    (
      _,
      motor_torque_unclipped,
      motor_torque,
      fallback,
    ) = self._motor_command(cmd)
    pose = _pose_features(cmd.pos, self._internal_qpos)
    physical_value = self._physical_decoder(pose)
    jacobian_internal = _take(
      physical_value,
      self._physical_artifact,
      "local_constraint_jacobian_internal",
    )
    jacobian_output = _take(
      physical_value,
      self._physical_artifact,
      "local_constraint_jacobian_output",
    )
    constraint_position = self._constraint_position_decoder(pose)
    constraint_velocity = (
      torch.bmm(
        jacobian_internal, self._internal_velocity.unsqueeze(-1)
      ).squeeze(-1)
      + torch.bmm(jacobian_output, cmd.vel.unsqueeze(-1)).squeeze(-1)
    )
    reference_acceleration = (
      -self._equality_velocity_gain * constraint_velocity
      - self._equality_position_gain * constraint_position
    )
    drive = (
      torch.bmm(
        self._internal_motor_input[None].expand(len(cmd.pos), -1, -1),
        motor_torque.unsqueeze(-1),
      ).squeeze(-1)
      + self._passive_force()
    )
    resolved_value = self._resolved_decoder(pose)
    inverse_mass = _inverse_mass(
      resolved_value, self._resolved_artifact
    )
    constraint_gain = _take(
      resolved_value, self._resolved_artifact, "constraint_gain"
    )
    output_acceleration_gain = _take(
      resolved_value,
      self._resolved_artifact,
      "output_acceleration_gain",
    )
    output_acceleration = self.entity.data.joint_acc[:, self.target_ids]
    self._pending_base_acceleration = (
      torch.bmm(inverse_mass, drive.unsqueeze(-1)).squeeze(-1)
      + torch.bmm(
        constraint_gain, reference_acceleration.unsqueeze(-1)
      ).squeeze(-1)
    )
    self._pending_output_acceleration_gain = output_acceleration_gain
    internal_acceleration = (
      self._pending_base_acceleration
      + torch.bmm(
        output_acceleration_gain, output_acceleration.unsqueeze(-1)
      ).squeeze(-1)
    )
    force_internal_gain = _take(
      resolved_value,
      self._resolved_artifact,
      "output_force_internal_gain",
    )
    force_reference_gain = _take(
      resolved_value,
      self._resolved_artifact,
      "output_force_reference_gain",
    )
    force_acceleration_gain = _take(
      resolved_value,
      self._resolved_artifact,
      "output_force_acceleration_gain",
    )
    constraint_force = (
      torch.bmm(force_internal_gain, drive.unsqueeze(-1)).squeeze(-1)
      + torch.bmm(
        force_reference_gain, reference_acceleration.unsqueeze(-1)
      ).squeeze(-1)
      + torch.bmm(
        force_acceleration_gain, output_acceleration.unsqueeze(-1)
      ).squeeze(-1)
    )
    direct_motor_force = torch.matmul(
      motor_torque, self._direct_output_motor_input.T
    )
    output_torque = direct_motor_force + constraint_force

    self.last_motor_torque_unclipped = motor_torque_unclipped
    self.last_motor_torque = motor_torque
    self.last_motor_saturation = (
      motor_torque_unclipped.abs() > self._motor_effort_limits
    )
    self.last_domain_clamped = (
      (cmd.pos < self._domain_low) | (cmd.pos > self._domain_high)
    ).any(dim=-1)
    self.last_transmission_fallback = fallback
    self.last_constraint_position = constraint_position
    self.last_constraint_velocity = constraint_velocity
    self.last_output_constraint_force = constraint_force
    self.last_internal_acceleration = internal_acceleration
    return output_torque

  def update(self, dt: float) -> None:
    output_acceleration = self.entity.data.joint_acc[:, self.target_ids]
    internal_acceleration = (
      self._pending_base_acceleration
      + torch.bmm(
        self._pending_output_acceleration_gain,
        output_acceleration.unsqueeze(-1),
      ).squeeze(-1)
    )
    self._internal_velocity += dt * internal_acceleration
    self._internal_qpos[:, : self._hidden_unit_count] += (
      dt * self._internal_velocity[:, : self._hidden_unit_count]
    )
    quaternion = self._internal_qpos[:, self._hidden_unit_count :].reshape(
      len(self._internal_qpos), self._hidden_unit_count, 4
    )
    angular_velocity = self._internal_velocity[
      :, self._hidden_unit_count :
    ].reshape(
      len(self._internal_velocity), self._hidden_unit_count, 3
    )
    quaternion = _integrate_quaternion(quaternion, angular_velocity, dt)
    self._internal_qpos[:, self._hidden_unit_count :] = quaternion.flatten(1)
    self.last_internal_acceleration = internal_acceleration
