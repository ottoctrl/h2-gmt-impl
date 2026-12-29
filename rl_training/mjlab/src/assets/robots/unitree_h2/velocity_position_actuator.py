"""Position servo with a velocity reference, preserving implicit damping."""

from dataclasses import dataclass

from mjlab.actuator.actuator import Actuator
from mjlab.actuator.builtin_actuator import (
  BuiltinPositionActuator,
  BuiltinPositionActuatorCfg,
)


@dataclass(kw_only=True)
class VelocityPositionActuatorCfg(BuiltinPositionActuatorCfg):
  def __post_init__(self):
    super().__post_init__()
    if self.stiffness <= 0:
      raise ValueError("Velocity position servo requires positive stiffness")

  def build(self, entity, target_ids, target_names):
    return VelocityPositionActuator(self, entity, target_ids, target_names)


class VelocityPositionActuator(Actuator):
  # Custom Actuator is intentional: MJLab's built-in fast path bypasses compute.
  def edit_spec(self, spec, target_names):
    BuiltinPositionActuator.edit_spec(self, spec, target_names)

  def initialize(self, mj_model, model, data, device):
    super().initialize(mj_model, model, data, device)
    self._velocity_model = model

  def compute(self, cmd):
    # Read current gains, including any per-environment gain randomization.
    kp = self._velocity_model.actuator_gainprm[..., self.global_ctrl_ids, 0]
    kd = -self._velocity_model.actuator_biasprm[..., self.global_ctrl_ids, 2]
    # MuJoCo evaluates Kp*(ctrl-q)-Kd*dq and applies the original torque limit.
    # q_des and last_action remain unchanged; only the servo's ctrl is shifted.
    return cmd.position_target + (kd / kp) * cmd.velocity_target
