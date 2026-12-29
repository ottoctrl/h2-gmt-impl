"""Joint targets as residual around the streamed GMT reference."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.envs.mdp.actions.actions import JointPositionAction, JointPositionActionCfg
from src.assets.robots.unitree_g1.g1_constants import G1_ARTICULATION

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


@dataclass(kw_only=True)
class JointPositionRefResidualActionCfg(JointPositionActionCfg):
  """q_des = q_ref + scale * a (not q_default + scale * a)."""

  command_name: str = "motion"
  use_default_offset: bool = False
  # v19: v_des = Δq_des / step_dt. Mutually exclusive with v_des_from_ref.
  velocity_ff: bool = False
  # v20: v_des = qdot_ref from the motion clip. Not Δq_des/dt.
  v_des_from_ref: bool = False
  # Sim-to-real DR: use the same delayed reference snapshot as actor observations.
  use_estimated_reference: bool = False
  # Target-safe mode: preserve unsquashed residual policy I/O, but never send a
  # position target beyond the physical range of the corresponding joint.
  clip_to_joint_limits: bool = False

  def build(self, env: ManagerBasedRlEnv) -> JointPositionRefResidualAction:
    return JointPositionRefResidualAction(self, env)


class JointPositionRefResidualAction(JointPositionAction):
  """Residual position target; optional velocity target for Unitree PD.

  Unitree PD is ``Kp(q_des-q) + Kd(v_des-qdot)``.
  ``velocity_ff`` (v19): finite difference of ``q_des`` over ``env.step_dt``.
  ``v_des_from_ref`` (v20): clip joint velocity ``qdot_ref``.
  Default both off: v18 and earlier used ``v_des=0``.
  """

  cfg: JointPositionRefResidualActionCfg

  def __init__(self, cfg: JointPositionRefResidualActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    if cfg.velocity_ff and cfg.v_des_from_ref:
      raise ValueError("velocity_ff and v_des_from_ref cannot both be True")

    self._q_des_prev = torch.zeros(self.num_envs, self.action_dim, device=self.device)
    self._v_des = torch.zeros_like(self._q_des_prev)
    self._have_prev = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
    self.target_limit_overflow = torch.zeros_like(self._raw_actions)
    self.target_limit_clipped = torch.zeros_like(
      self._raw_actions, dtype=torch.bool
    )
    if self.cfg.clip_to_joint_limits:
      limits = self._entity.data.default_joint_pos_limits[
        :, self._target_ids, :
      ]
      if (
        not torch.all(torch.isfinite(limits))
        or torch.any(limits[..., 0] >= limits[..., 1])
      ):
        raise ValueError(
          "Residual target clipping requires finite ordered joint limits"
        )

      self._target_lower_bound = limits[..., 0]
      self._target_upper_bound = limits[..., 1]
    else:
      self._target_lower_bound = None
      self._target_upper_bound = None

  def process_actions(self, actions):
    cmd = self._env.command_manager.get_term(self.cfg.command_name)
    if self.cfg.use_estimated_reference:
      estimator = getattr(self._env, "_gmt_estimator_observation_state", None)
      if estimator is None:
        raise RuntimeError("Estimated-reference action requires GMT estimator observations")

      q_ref, qdot_ref = estimator.action_reference()
      self._offset = q_ref[:, self._target_ids]
    else:
      self._offset = cmd.select_joint_values(cmd.q_cmd, self._target_ids)
      qdot_ref = cmd.qdot_ref

    super().process_actions(actions)
    if self.cfg.clip_to_joint_limits:
      assert self._target_lower_bound is not None
      assert self._target_upper_bound is not None
      raw_target = self._processed_actions
      overflow = torch.maximum(
        raw_target - self._target_upper_bound,
        self._target_lower_bound - raw_target,
      ).clamp_min(0.0)
      self.target_limit_overflow.copy_(overflow)
      self.target_limit_clipped.copy_(overflow > 0.0)
      self._processed_actions = torch.maximum(
        torch.minimum(raw_target, self._target_upper_bound),
        self._target_lower_bound,
      )
    else:
      self.target_limit_overflow.zero_()
      self.target_limit_clipped.zero_()

    if self.cfg.v_des_from_ref:
      self._v_des.copy_(cmd.select_joint_values(qdot_ref, self._target_ids))
      return

    if not self.cfg.velocity_ff:
      self._v_des.zero_()
      return

    q_des = self._processed_actions
    prev = self._have_prev
    self._v_des.zero_()
    if prev.any():
      self._v_des[prev] = (q_des - self._q_des_prev)[prev] / self._env.step_dt

    self._q_des_prev.copy_(q_des)
    self._have_prev.fill_(True)

  def apply_actions(self) -> None:
    if self.cfg.velocity_ff:
      missing = ~self._have_prev
      if missing.any():
        self._q_des_prev[missing] = self._processed_actions[missing]
        self._have_prev[missing] = True

    super().apply_actions()
    self._entity.set_joint_velocity_target(self._v_des, joint_ids=self._target_ids)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    super().reset(env_ids)
    if env_ids is None:
      env_ids = slice(None)

    self._have_prev[env_ids] = False
    self._v_des[env_ids] = 0.0
    self.target_limit_overflow[env_ids] = 0.0
    self.target_limit_clipped[env_ids] = False


@dataclass(kw_only=True)
class JointPositionRefResidualTorqueFfActionCfg(JointPositionRefResidualActionCfg):
  """v24: action = [Δq | τ_ff], torque = PD + τ_ff.

  Keeps the v20 plant (v_des = qdot_ref). The policy gets a direct, small
  torque channel (tau_ff_alpha x effort_limit per joint) so it can request
  dynamic compensation without manufacturing position error through Kp.
  """

  torque_ff: bool = True
  tau_ff_alpha: float = 0.10

  def build(self, env: ManagerBasedRlEnv) -> JointPositionRefResidualTorqueFfAction:
    return JointPositionRefResidualTorqueFfAction(self, env)


class JointPositionRefResidualTorqueFfAction(JointPositionRefResidualAction):
  """Reference-residual position target + normalized torque feedforward."""

  cfg: JointPositionRefResidualTorqueFfActionCfg

  def __init__(self, cfg: JointPositionRefResidualTorqueFfActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    n = self._num_targets
    self._action_dim = 2 * n
    self._raw_actions = torch.zeros(self.num_envs, self._action_dim, device=self.device)
    self._processed_actions = torch.zeros_like(self._raw_actions)
    self._tau_ff = torch.zeros(self.num_envs, n, device=self.device)
    self._tau_ff_norm = torch.zeros_like(self._tau_ff)
    self._tau_scale = self._build_tau_scale()

  def _build_tau_scale(self) -> torch.Tensor:
    """Per-joint effort limit from the G1 actuator groups, scaled by alpha."""
    limits = torch.zeros(len(self._target_names), dtype=torch.float)
    for act in G1_ARTICULATION.actuators:
      for expr in act.target_names_expr:
        for i, name in enumerate(self._target_names):
          if re.fullmatch(expr, name):
            limits[i] = float(act.effort_limit)

    missing = [
      name for name, limit in zip(self._target_names, limits.tolist()) if limit <= 0.0
    ]
    if missing:
      raise ValueError(f"missing effort limits for joints: {missing}")

    scale = self.cfg.tau_ff_alpha * limits
    return scale.to(self.device).unsqueeze(0)

  def process_actions(self, actions):
    cmd = self._env.command_manager.get_term(self.cfg.command_name)
    n = self._num_targets
    self._offset = cmd.select_joint_values(cmd.q_cmd, self._target_ids)
    self._raw_actions[:] = actions

    a_q = actions[:, :n]
    self._processed_actions[:, :n] = a_q * self._scale + self._offset
    self._tau_ff_norm[:] = actions[:, n:]
    self._tau_ff[:] = self._tau_ff_norm * self._tau_scale

    if self.cfg.v_des_from_ref:
      self._v_des.copy_(cmd.select_joint_values(cmd.qdot_ref, self._target_ids))
      return

    if not self.cfg.velocity_ff:
      self._v_des.zero_()
      return

    q_des = self._processed_actions[:, :n]
    prev = self._have_prev
    self._v_des.zero_()
    if prev.any():
      self._v_des[prev] = (q_des - self._q_des_prev)[prev] / self._env.step_dt

    self._q_des_prev.copy_(q_des)
    self._have_prev.fill_(True)

  def apply_actions(self) -> None:
    n = self._num_targets
    if self.cfg.velocity_ff:
      missing = ~self._have_prev
      if missing.any():
        self._q_des_prev[missing] = self._processed_actions[missing, :n]
        self._have_prev[missing] = True

    encoder_bias = self._entity.data.encoder_bias[:, self._target_ids]
    target = self._processed_actions[:, :n] - encoder_bias
    self._entity.set_joint_position_target(target, joint_ids=self._target_ids)
    if self.cfg.velocity_ff or self.cfg.v_des_from_ref:
      self._entity.set_joint_velocity_target(self._v_des, joint_ids=self._target_ids)
    self._entity.set_joint_effort_target(self._tau_ff, joint_ids=self._target_ids)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    super().reset(env_ids)
    if env_ids is None:
      env_ids = slice(None)

    self._tau_ff[env_ids] = 0.0
    self._tau_ff_norm[env_ids] = 0.0


@dataclass(kw_only=True)
class ContactAdaptFullTargetActionCfg(JointPositionActionCfg):
  """Bounded feedback with a final full-target deployment output."""

  command_name: str = "motion"
  correction_scale: dict[str, float]
  max_action_delay_frames: int = 2
  bounded_policy_output: bool = False
  unbounded_policy_output: bool = False
  linear_action_clip: float | None = None
  clip_to_joint_limits: bool = False
  residual_policy_io: bool = False
  direct_full_target_policy_io: bool = False
  use_default_offset: bool = False

  def build(self, env: ManagerBasedRlEnv) -> ContactAdaptFullTargetAction:
    return ContactAdaptFullTargetAction(self, env)


class ContactAdaptFullTargetAction(JointPositionAction):
  """Execute a bounded correction around the streamed reference.

  PPO samples the raw feedback ``u``.  The action term keeps raw feedback,
  bounded policy action, joint correction, sent target, and delayed applied
  target as distinct tensors.  ``residual_policy_io`` exposes the same bounded
  residual to observations and deployment; the legacy mode exposes a full-target
  encoding while executing the same physical target.
  """

  cfg: ContactAdaptFullTargetActionCfg

  def __init__(self, cfg: ContactAdaptFullTargetActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    if cfg.max_action_delay_frames < 0:
      raise ValueError("max_action_delay_frames must be non-negative")

    if cfg.residual_policy_io and cfg.direct_full_target_policy_io:
      raise ValueError(
        "Residual and direct full-target policy I/O are mutually exclusive"
      )

    if cfg.bounded_policy_output and cfg.unbounded_policy_output:
      raise ValueError(
        "Bounded and unbounded policy-output modes are mutually exclusive"
      )

    if cfg.linear_action_clip is not None and cfg.linear_action_clip <= 0.0:
      raise ValueError("linear_action_clip must be positive when configured")

    if cfg.clip_to_joint_limits and (
      not cfg.unbounded_policy_output
      or not cfg.direct_full_target_policy_io
      or cfg.linear_action_clip is not None
    ):
      raise ValueError(
        "Joint-limit clipping requires unbounded direct FullTarget I/O "
        "without a scalar linear_action_clip"
      )

    if not isinstance(self._scale, torch.Tensor):
      self._scale = torch.full_like(self._raw_actions, float(self._scale))

    correction = torch.zeros(self.action_dim, device=self.device)
    for index, name in enumerate(self._target_names):
      matches = [
        value for pattern, value in cfg.correction_scale.items()
        if re.fullmatch(pattern, name)
      ]
      if len(matches) != 1:
        raise ValueError(
          f"ContactAdapt correction scale for {name!r} matched {len(matches)} entries"
        )

      correction[index] = float(matches[0])

    if not torch.all(torch.isfinite(self._scale)) or torch.any(self._scale < 0.10):
      raise ValueError("ContactAdapt action_scale must be finite and >= 0.10 rad")

    self.correction_scale = correction.unsqueeze(0)
    joint_limits = self._entity.data.default_joint_pos_limits[
      :, self._target_ids, :
    ]
    default_joint_pos = self._entity.data.default_joint_pos[
      :, self._target_ids
    ]
    self.raw_action_lower_bound = (
      joint_limits[..., 0] - default_joint_pos
    ) / self._scale
    self.raw_action_upper_bound = (
      joint_limits[..., 1] - default_joint_pos
    ) / self._scale
    if (
      not torch.all(torch.isfinite(self.raw_action_lower_bound))
      or not torch.all(torch.isfinite(self.raw_action_upper_bound))
      or torch.any(self.raw_action_lower_bound >= self.raw_action_upper_bound)
    ):
      raise ValueError("ContactAdapt normalized joint limits are invalid")

    self.policy_action = torch.zeros_like(self._raw_actions)
    self.target_limit_overflow = torch.zeros_like(self._raw_actions)
    self.target_limit_clipped = torch.zeros_like(
      self._raw_actions, dtype=torch.bool
    )
    self.delta_q = torch.zeros_like(self._raw_actions)
    self.previous_delta_q = torch.zeros_like(self._raw_actions)
    self.actor_output = torch.zeros_like(self._raw_actions)
    self.previous_actor_output_value = torch.zeros_like(self._raw_actions)
    self.sent_q_des = torch.zeros_like(self._raw_actions)
    self.applied_q_des = torch.zeros_like(self._raw_actions)
    self.action_delay_frames = torch.zeros(
      self.num_envs, dtype=torch.long, device=self.device
    )
    self._delay_buffer = torch.zeros(
      cfg.max_action_delay_frames + 1,
      self.num_envs,
      self.action_dim,
      device=self.device,
    )
    self._delay_pointer = -1
    self._initialized = torch.zeros(
      self.num_envs, dtype=torch.bool, device=self.device
    )
    self._target_index = {
      name: index for index, name in enumerate(self._target_names)
    }
    self.plant_static_zero = torch.zeros_like(self._raw_actions)
    self.plant_load_deflection_max = torch.zeros_like(self._raw_actions)
    self.plant_load_deflection = torch.zeros_like(self._raw_actions)
    self.plant_compliance_tau = torch.full_like(self._raw_actions, 0.20)

  def reference_actor_output(self) -> torch.Tensor:
    if self.cfg.residual_policy_io:
      return torch.zeros_like(self.actor_output)

    cmd = self._env.command_manager.get_term(self.cfg.command_name)
    q_default = self._entity.data.default_joint_pos[:, self._target_ids]
    return (
      cmd.select_joint_values(cmd.q_cmd, self._target_ids) - q_default
    ) / self._scale

  def previous_actor_output(self) -> torch.Tensor:
    actor_output, _q_des = self.previous_feedback()
    return actor_output

  def previous_q_des(self) -> torch.Tensor:
    _actor_output, q_des = self.previous_feedback()
    return q_des

  def previous_feedback(self) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the previous actor output and target from one reference lookup."""
    cmd = self._env.command_manager.get_term(self.cfg.command_name)
    q_reference = cmd.select_joint_values(cmd.q_cmd, self._target_ids)
    actor_reference = self.reference_actor_output()
    initialized = self._initialized[:, None]
    return (
      torch.where(initialized, self.actor_output, actor_reference),
      torch.where(initialized, self.sent_q_des, q_reference),
    )

  def set_action_delay(self, env_ids: torch.Tensor, frames: torch.Tensor) -> None:
    self.action_delay_frames[env_ids] = frames.clamp(
      0, self.cfg.max_action_delay_frames
    )

  def set_plant_response(
    self,
    env_ids: torch.Tensor,
    joint_names: list[str],
    static_zero: torch.Tensor,
    load_deflection_max: torch.Tensor,
    compliance_tau: torch.Tensor,
  ) -> None:
    target_ids = torch.tensor(
      [self._target_index[name] for name in joint_names],
      dtype=torch.long,
      device=self.device,
    )
    env_grid, joint_grid = torch.meshgrid(env_ids, target_ids, indexing="ij")
    self.plant_static_zero[env_grid, joint_grid] = static_zero
    self.plant_load_deflection_max[env_grid, joint_grid] = load_deflection_max
    self.plant_compliance_tau[env_grid, joint_grid] = compliance_tau

  def process_actions(self, actions: torch.Tensor) -> None:
    cmd = self._env.command_manager.get_term(self.cfg.command_name)
    q_default = self._entity.data.default_joint_pos[:, self._target_ids]
    q_ref = cmd.select_joint_values(cmd.q_cmd, self._target_ids)
    self._raw_actions.copy_(actions)
    self.previous_delta_q.copy_(self.delta_q)
    self.previous_actor_output_value.copy_(torch.where(
      self._initialized[:, None],
      self.actor_output,
      self.reference_actor_output(),
    ))
    if self.cfg.unbounded_policy_output:
      if self.cfg.clip_to_joint_limits:
        bounded_actions = torch.maximum(
          torch.minimum(actions, self.raw_action_upper_bound),
          self.raw_action_lower_bound,
        )
        raw_overflow = torch.maximum(
          actions - self.raw_action_upper_bound,
          self.raw_action_lower_bound - actions,
        ).clamp_min(0.0)
        self.target_limit_overflow.copy_(raw_overflow * self._scale)
        self.target_limit_clipped.copy_(raw_overflow > 0.0)
      elif self.cfg.linear_action_clip is None:
        bounded_actions = actions
      else:
        limit = float(self.cfg.linear_action_clip)
        bounded_actions = actions.clamp(-limit, limit)
    elif self.cfg.bounded_policy_output:
      bounded_actions = actions.clamp(-1.0, 1.0)
    else:
      bounded_actions = torch.tanh(actions)

    if not self.cfg.clip_to_joint_limits:
      self.target_limit_overflow.zero_()
      self.target_limit_clipped.zero_()

    self.policy_action.copy_(bounded_actions)
    if self.cfg.direct_full_target_policy_io:
      self.actor_output.copy_(self.policy_action)
      self.sent_q_des.copy_(q_default + self._scale * self.actor_output)
      self.delta_q.copy_(self.sent_q_des - q_ref)
    else:
      self.delta_q.copy_(self.correction_scale * self.policy_action)
      self.sent_q_des.copy_(q_ref + self.delta_q)

    if self.cfg.residual_policy_io:
      self.actor_output.copy_(self.policy_action)
    elif not self.cfg.direct_full_target_policy_io:
      self.actor_output.copy_(
        (self.sent_q_des - q_default) / self._scale
      )

    pending = ~self._initialized
    self._delay_pointer = (
      self._delay_pointer + 1
    ) % self._delay_buffer.shape[0]
    self._delay_buffer[self._delay_pointer] = self.sent_q_des
    self._delay_buffer.copy_(torch.where(
      pending[None, :, None],
      self.sent_q_des[None, :, :],
      self._delay_buffer,
    ))
    self._initialized.fill_(True)
    env_ids = torch.arange(self.num_envs, device=self.device)
    delayed_index = (
      self._delay_pointer - self.action_delay_frames
    ).remainder(self._delay_buffer.shape[0])
    self.applied_q_des.copy_(
      self._delay_buffer[delayed_index, env_ids]
    )
    position_error = self.applied_q_des - self._entity.data.joint_pos[
      :, self._target_ids
    ]
    load_target = self.plant_load_deflection_max * torch.tanh(
      position_error / 0.10
    )
    load_rho = torch.exp(
      -self._env.step_dt / self.plant_compliance_tau.clamp_min(1.0e-3)
    )
    self.plant_load_deflection.mul_(load_rho).add_(
      (1.0 - load_rho) * load_target
    )
    self.applied_q_des.sub_(
      self.plant_static_zero + self.plant_load_deflection
    )
    self._processed_actions.copy_(self.sent_q_des)

  def apply_actions(self) -> None:
    self._entity.set_joint_position_target(
      self.applied_q_des, joint_ids=self._target_ids
    )
    self._entity.set_joint_velocity_target(
      torch.zeros_like(self.applied_q_des), joint_ids=self._target_ids
    )

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    super().reset(env_ids)
    if env_ids is None:
      env_ids = slice(None)

    self.policy_action[env_ids] = 0.0
    self.target_limit_overflow[env_ids] = 0.0
    self.target_limit_clipped[env_ids] = False
    self.delta_q[env_ids] = 0.0
    self.previous_delta_q[env_ids] = 0.0
    self.actor_output[env_ids] = 0.0
    self.previous_actor_output_value[env_ids] = 0.0
    self.sent_q_des[env_ids] = 0.0
    self.applied_q_des[env_ids] = 0.0
    self._delay_buffer[:, env_ids] = 0.0
    self._initialized[env_ids] = False
    self.plant_load_deflection[env_ids] = 0.0
