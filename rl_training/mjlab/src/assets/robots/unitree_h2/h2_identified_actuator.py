"""Joint-space actuator identified from the H2 hardware waist response."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import mujoco
import torch

from mjlab.actuator import Actuator, ActuatorCfg, ActuatorCmd
from mjlab.utils.spec import create_motor_actuator

if TYPE_CHECKING:
  from mjlab.entity import Entity


@dataclass(kw_only=True)
class H2IdentifiedWaistActuatorCfg(ActuatorCfg):
  joint_order: tuple[str, str, str]
  armatures: tuple[float, float, float]
  stiffnesses: tuple[float, float, float]
  dampings: tuple[float, float, float]
  effort_limits: tuple[float, float, float]
  coupled_damping: tuple[
    tuple[float, float, float],
    tuple[float, float, float],
    tuple[float, float, float],
  ]
  coulomb_positive: tuple[float, float, float]
  coulomb_negative: tuple[float, float, float]
  stribeck_extra: tuple[float, float, float]
  stribeck_velocity: float
  smoothing_velocity: float

  def __post_init__(self) -> None:
    super().__post_init__()
    if self.target_names_expr != self.joint_order:
      raise ValueError("Waist target expressions must equal yaw/roll/pitch order")

    if self.stribeck_velocity <= 0.0 or self.smoothing_velocity <= 0.0:
      raise ValueError("Waist friction velocities must be positive")

  def build(
    self, entity: Entity, target_ids: list[int], target_names: list[str]
  ) -> H2IdentifiedWaistActuator:
    return H2IdentifiedWaistActuator(self, entity, target_ids, target_names)


class H2IdentifiedWaistActuator(Actuator[H2IdentifiedWaistActuatorCfg]):
  """PD-limited motor torque plus identified coupled passive torque."""

  def edit_spec(self, spec: mujoco.MjSpec, target_names: list[str]) -> None:
    if tuple(target_names) != self.cfg.joint_order:
      raise ValueError(
        f"Waist joints must be {self.cfg.joint_order}, got {tuple(target_names)}"
      )

    for index, target_name in enumerate(target_names):
      actuator = create_motor_actuator(
        spec,
        target_name,
        effort_limit=self.cfg.effort_limits[index],
        armature=self.cfg.armatures[index],
        frictionloss=0.0,
      )
      actuator.forcelimited = False
      actuator.ctrllimited = False
      joint = spec.joint(target_name)
      joint.damping[0] = 0.0
      joint.frictionloss = 0.0
      self._mjs_actuators.append(actuator)

  def initialize(self, mj_model, model, data, device: str) -> None:
    super().initialize(mj_model, model, data, device)
    self._stiffness = torch.tensor(
      self.cfg.stiffnesses, dtype=torch.float, device=device
    )
    self._damping = torch.tensor(
      self.cfg.dampings, dtype=torch.float, device=device
    )
    self._effort_limit = torch.tensor(
      self.cfg.effort_limits, dtype=torch.float, device=device
    )
    self._coupled_damping = torch.tensor(
      self.cfg.coupled_damping, dtype=torch.float, device=device
    )
    self._coulomb_positive = torch.tensor(
      self.cfg.coulomb_positive, dtype=torch.float, device=device
    )
    self._coulomb_negative = torch.tensor(
      self.cfg.coulomb_negative, dtype=torch.float, device=device
    )
    self._stribeck_extra = torch.tensor(
      self.cfg.stribeck_extra, dtype=torch.float, device=device
    )

  def passive_effort(self, velocity: torch.Tensor) -> torch.Tensor:
    coupled = velocity @ self._coupled_damping.T
    coulomb = torch.where(
      velocity >= 0.0, self._coulomb_positive, self._coulomb_negative
    )
    ratio = velocity / self.cfg.stribeck_velocity
    magnitude = coulomb + self._stribeck_extra * torch.exp(-ratio.square())
    friction = magnitude * torch.tanh(
      velocity / self.cfg.smoothing_velocity
    )
    return -coupled - friction

  def compute(self, cmd: ActuatorCmd) -> torch.Tensor:
    pd = self._stiffness * (cmd.position_target - cmd.pos)
    pd += self._damping * (cmd.velocity_target - cmd.vel)
    pd += cmd.effort_target
    pd = torch.clamp(pd, -self._effort_limit, self._effort_limit)
    return pd + self.passive_effort(cmd.vel)
