import copy
import math
import os
import shutil
from collections.abc import Mapping
from pathlib import Path

import torch
import wandb
from torch import nn

from mjlab.rl import RslRlVecEnvWrapper
from mjlab.rl.exporter_utils import (
  attach_metadata_to_onnx,
  get_base_metadata,
)
from mjlab.rl.runner import MjlabOnPolicyRunner
from rsl_rl.utils.history_observation import HISTORY_LAYOUT


GMT_REALTIME_MAX_REFERENCE_LOOKAHEAD_S = 0.08
GMT_RGMT_CLEAN_MAX_REFERENCE_LOOKAHEAD_S = 0.20
_FORBIDDEN_GMT_CHECKPOINTS = {
  (
    "2026-09-07_22-14-58_direct2498_v24_physical_reference_landing_"
    "53500_to100k_seed42_attempt1",
    "model_55000.pt",
  ),
}


def _validate_checkpoint_finite(path: str) -> None:
  checkpoint = Path(path).expanduser().resolve()
  if (checkpoint.parent.name, checkpoint.name) in _FORBIDDEN_GMT_CHECKPOINTS:
    raise ValueError(f"Known contaminated GMT checkpoint is forbidden: {checkpoint}")

  payload = torch.load(checkpoint, map_location="cpu", weights_only=False)

  def visit(name: str, value) -> None:
    if isinstance(value, float):
      if not math.isfinite(value):
        raise ValueError(f"Checkpoint contains NaN/Inf: {name}")

      return

    if torch.is_tensor(value) and value.is_floating_point():
      if not torch.isfinite(value).all():
        raise ValueError(f"Checkpoint contains NaN/Inf: {name}")

      return

    if isinstance(value, Mapping):
      for child_name, child in value.items():
        visit(f"{name}.{child_name}", child)

    elif isinstance(value, (list, tuple)):
      for index, child in enumerate(value):
        visit(f"{name}[{index}]", child)

  visit("checkpoint", payload)


class _OnnxPolicyModel(nn.Module):
  """Export inference with the training observation normalizer included."""

  input_names = ["obs"]
  output_names = ["actions"]

  def __init__(self, policy: nn.Module, obs_normalizer: nn.Module, input_size: int):
    super().__init__()
    self.policy = policy
    self.obs_normalizer = obs_normalizer
    self.input_size = input_size

  def forward(self, obs: torch.Tensor) -> torch.Tensor:
    return self.policy.act_inference(self.obs_normalizer(obs))

  def get_dummy_inputs(self) -> tuple[torch.Tensor]:
    return (torch.zeros(1, self.input_size),)


class _ContactAdaptOnnxPolicyModel(_OnnxPolicyModel):
  """Export ContactAdapt under its selected full-target or residual contract."""

  def __init__(
    self,
    policy: nn.Module,
    obs_normalizer: nn.Module,
    input_size: int,
    action_scale: torch.Tensor,
    correction_scale: torch.Tensor,
    bounded_policy_output: bool,
    unbounded_policy_output: bool,
    linear_action_clip: float | None,
    residual_policy_io: bool,
    direct_full_target_policy_io: bool,
    action_lower_bound: torch.Tensor | None = None,
    action_upper_bound: torch.Tensor | None = None,
  ):
    super().__init__(policy, obs_normalizer, input_size)
    joint_count = int(action_scale.numel())
    required_attributes = (
      "base_current_obs_dim",
      "command_frame_dim",
      "command_frame_count",
    )
    missing = [name for name in required_attributes if not hasattr(policy, name)]
    if missing:
      raise RuntimeError(
        "ContactAdapt ONNX export requires RGMT command context attributes: "
        f"{missing}"
      )

    command_frame_dim = int(policy.command_frame_dim)
    command_frame_count = int(policy.command_frame_count)
    if command_frame_dim < joint_count:
      raise RuntimeError(
        "ContactAdapt RGMT command frame is smaller than the joint target: "
        f"frame={command_frame_dim}, joints={joint_count}"
      )

    half_window = (command_frame_count - 1) // 2
    if command_frame_count != 2 * half_window + 1:
      raise RuntimeError("ContactAdapt RGMT command window must be symmetric")

    reference_start = (
      int(policy.base_current_obs_dim)
      + half_window * command_frame_dim
      + command_frame_dim
      - joint_count
    )
    if reference_start + joint_count > input_size:
      raise RuntimeError("ContactAdapt reference slice exceeds actor observation")

    action_scale = action_scale.detach().reshape(-1).to(
      device="cpu", dtype=torch.float32
    )
    correction_scale = correction_scale.detach().reshape(-1).to(
      device="cpu", dtype=torch.float32
    )
    if correction_scale.numel() != joint_count:
      raise RuntimeError("ContactAdapt action and correction scale sizes differ")

    if not torch.isfinite(action_scale).all() or torch.any(action_scale <= 0.0):
      raise RuntimeError("ContactAdapt action scale must be finite and positive")

    self.register_buffer("action_scale", action_scale)
    self.register_buffer("correction_scale", correction_scale)
    self.reference_start = reference_start
    self.joint_count = joint_count
    self.bounded_policy_output = bounded_policy_output
    self.unbounded_policy_output = unbounded_policy_output
    self.linear_action_clip = linear_action_clip
    self.residual_policy_io = residual_policy_io
    self.direct_full_target_policy_io = direct_full_target_policy_io
    if (action_lower_bound is None) != (action_upper_bound is None):
      raise RuntimeError("Both ContactAdapt action bounds must be provided together")

    if action_lower_bound is None:
      action_lower_bound = torch.empty(0, dtype=torch.float32)
      action_upper_bound = torch.empty(0, dtype=torch.float32)
    else:
      action_lower_bound = action_lower_bound.detach().reshape(-1).to(
        device="cpu", dtype=torch.float32
      )
      action_upper_bound = action_upper_bound.detach().reshape(-1).to(
        device="cpu", dtype=torch.float32
      )
      if (
        action_lower_bound.numel() != joint_count
        or action_upper_bound.numel() != joint_count
        or torch.any(action_lower_bound >= action_upper_bound)
      ):
        raise RuntimeError("ContactAdapt per-joint action bounds are invalid")

    self.register_buffer("action_lower_bound", action_lower_bound)
    self.register_buffer("action_upper_bound", action_upper_bound)

  def forward(self, obs: torch.Tensor) -> torch.Tensor:
    correction = super().forward(obs)
    if self.unbounded_policy_output and self.action_lower_bound.numel() > 0:
      correction = torch.maximum(
        torch.minimum(correction, self.action_upper_bound),
        self.action_lower_bound,
      )
    elif self.unbounded_policy_output and self.linear_action_clip is not None:
      correction = correction.clamp(
        -self.linear_action_clip, self.linear_action_clip
      )
    elif not self.unbounded_policy_output:
      if self.bounded_policy_output:
        correction = correction.clamp(-1.0, 1.0)
      else:
        correction = torch.tanh(correction)

    if self.direct_full_target_policy_io:
      return correction

    if self.residual_policy_io:
      return correction

    reference_end = self.reference_start + self.joint_count
    reference_offset = obs[:, self.reference_start : reference_end]
    return (
      reference_offset + self.correction_scale * correction
    ) / self.action_scale


def _onnx_policy_model(
  policy: nn.Module,
  obs_normalizer: nn.Module,
  input_size: int,
  env,
) -> _OnnxPolicyModel:
  action = env.action_manager.get_term("joint_pos")
  if not hasattr(action, "correction_scale"):
    return _OnnxPolicyModel(policy, obs_normalizer, input_size)

  lower_bound = None
  upper_bound = None
  if bool(getattr(action.cfg, "clip_to_joint_limits", False)):
    lower_bound = action.raw_action_lower_bound[0]
    upper_bound = action.raw_action_upper_bound[0]

  return _ContactAdaptOnnxPolicyModel(
    policy,
    obs_normalizer,
    input_size,
    action._scale[0],
    action.correction_scale[0],
    bool(action.cfg.bounded_policy_output),
    bool(action.cfg.unbounded_policy_output),
    action.cfg.linear_action_clip,
    bool(action.cfg.residual_policy_io),
    bool(action.cfg.direct_full_target_policy_io),
    action_lower_bound=lower_bound,
    action_upper_bound=upper_bound,
  )


def _copy_policy_for_export(policy: nn.Module) -> nn.Module:
  """Copy model parameters without PPO's transient sampled distribution."""
  distribution = getattr(policy, "distribution", None)
  policy.distribution = None
  try:
    return copy.deepcopy(policy)
  finally:
    policy.distribution = distribution


def _software_pd_gains(
  robot, policy_joint_ids: torch.Tensor
) -> tuple[list[float], list[float]]:
  """Return software PD gains in the policy joint order."""
  physical_joint_count = len(robot.joint_names)
  stiffness = torch.full((physical_joint_count,), torch.nan)
  damping = torch.full((physical_joint_count,), torch.nan)

  for actuator in robot.actuators:
    actuator_stiffness = getattr(actuator, "stiffness", None)
    actuator_damping = getattr(actuator, "damping", None)
    if actuator_stiffness is None or actuator_damping is None:
      actuator_stiffness = getattr(actuator.cfg, "stiffnesses", None)
      actuator_damping = getattr(actuator.cfg, "dampings", None)
      if actuator_stiffness is None or actuator_damping is None:
        actuator_stiffness = getattr(actuator.cfg, "stiffness", None)
        actuator_damping = getattr(actuator.cfg, "damping", None)

      if actuator_stiffness is None or actuator_damping is None:
        raise RuntimeError(
          "Real-Obs export requires software PD gains for every actuator"
        )

      actuator_stiffness = torch.as_tensor(actuator_stiffness)
      actuator_damping = torch.as_tensor(actuator_damping)
    else:
      actuator_stiffness = actuator_stiffness[0].detach().cpu()
      actuator_damping = actuator_damping[0].detach().cpu()

    target_ids = actuator.target_ids.detach().cpu().long()
    if (
      target_ids.numel() != actuator_stiffness.numel()
      or target_ids.numel() != actuator_damping.numel()
    ):
      raise RuntimeError("Software PD gain dimensions do not match actuator targets")

    if torch.isfinite(stiffness[target_ids]).any():
      raise RuntimeError("Multiple software actuators control the same policy joint")

    stiffness[target_ids] = actuator_stiffness
    damping[target_ids] = actuator_damping

  policy_ids = policy_joint_ids.detach().cpu().long()
  stiffness = stiffness[policy_ids]
  damping = damping[policy_ids]
  if not torch.isfinite(stiffness).all() or not torch.isfinite(damping).all():
    raise RuntimeError("Software PD gains do not cover every policy joint")

  return stiffness.tolist(), damping.tolist()


def gmt_deployment_metadata(policy: nn.Module, env) -> dict[str, list | str | float]:
  """Describe the raw observation contract needed by an online policy client."""
  robot = env.scene["robot"]
  action_term = env.action_manager.get_term("joint_pos")
  policy_joint_ids = action_term._target_ids
  policy_joint_names = list(action_term._target_names)
  joint_limits = robot.data.default_joint_pos_limits[
    0, policy_joint_ids
  ].detach().cpu()
  observation_manager = env.observation_manager
  active_terms = list(observation_manager.active_terms["actor"])
  term_shapes = observation_manager.group_obs_term_dim["actor"]
  term_sizes = [math.prod(shape) for shape in term_shapes]
  actor_cfg = observation_manager.cfg["actor"]
  group_history_length = int(actor_cfg.history_length or 1)
  current_terms = [
    (name, size)
    for name, size in zip(active_terms, term_sizes, strict=True)
    if not name.startswith("history_")
  ]
  if group_history_length > 1:
    for name, size in current_terms:
      if size % group_history_length != 0:
        raise RuntimeError(
          f"Actor term {name} size {size} is not divisible by group history "
          f"length {group_history_length}"
        )

    current_terms = [
      (name, size // group_history_length) for name, size in current_terms
    ]

  is_rgmt = hasattr(policy, "command_context_flat_dim")
  rgmt_context_terms = [
    (name, size) for name, size in current_terms if name == "rgmt_command_context"
  ]
  if is_rgmt:
    if len(rgmt_context_terms) != 1:
      raise RuntimeError(
        "RGMT deployment requires exactly one rgmt_command_context term"
      )

    current_terms = [
      (name, size) for name, size in current_terms if name != "rgmt_command_context"
    ]

  current_term_names = [name for name, _size in current_terms]
  current_term_dims = [size for _name, size in current_terms]
  real_obs_schema_version = None
  if "reference" in current_term_names:
    reference_cfg = observation_manager.get_term_cfg("actor", "reference")
    real_obs_schema_version = reference_cfg.params.get(
      "observation_schema_version"
    )
  explicit_history_terms = [
    (name, size)
    for name, size in zip(active_terms, term_sizes, strict=True)
    if name.startswith("history_")
  ]
  if is_rgmt:
    input_layout = "current_plus_rgmt_context_plus_term_major_history"
  elif hasattr(policy, "history_length"):
    input_layout = "current_plus_term_major_history"
  elif explicit_history_terms:
    input_layout = "current_plus_term_major_history"
  elif group_history_length > 1:
    input_layout = "term_major_history"
  else:
    input_layout = "current"

  metadata: dict[str, list | str | float] = {
    "policy_class": type(policy).__name__,
    "actor_observation_size": int(policy.num_actor_obs),
    "observation_normalizer_in_graph": "true",
    "actor_input_layout": input_layout,
    "actor_current_term_names": current_term_names,
    "actor_current_term_dims": current_term_dims,
    "actor_group_history_length": group_history_length,
    "joint_position_encoding": "offset_from_default_joint_pos",
    "joint_velocity_encoding": "raw_joint_velocity",
    "last_action_encoding": "executed_policy_action_after_clip_before_scale",
    "base_angular_velocity_frame": "body",
    "projected_gravity_frame": "body",
    "joint_names": policy_joint_names,
    "default_joint_pos": robot.data.default_joint_pos[
      0, policy_joint_ids
    ].detach().cpu().tolist(),
    "joint_position_lower": joint_limits[:, 0].tolist(),
    "joint_position_upper": joint_limits[:, 1].tolist(),
  }
  if is_rgmt:
    term_names = [
      name.removeprefix("history_")
      for name in active_terms
      if name.startswith("history_")
    ]
    term_dims = [int(dim) for dim in policy.history_term_dims]
    if len(term_names) != len(term_dims):
      raise RuntimeError(
        f"RGMT history metadata term mismatch: names={term_names}, dims={term_dims}"
      )

    context_dim = int(policy.command_context_flat_dim)
    declared_context_dim = rgmt_context_terms[0][1]
    if declared_context_dim != context_dim:
      raise RuntimeError(
        "RGMT command context metadata mismatch: "
        f"actor_term={declared_context_dim}, policy={context_dim}"
      )

    base_current_dim = sum(current_term_dims)
    if base_current_dim != int(policy.base_current_obs_dim):
      raise RuntimeError(
        "RGMT base current observation mismatch: "
        f"actor_terms={base_current_dim}, policy={policy.base_current_obs_dim}"
      )

    expected_size = (
      base_current_dim
      + context_dim
      + int(policy.history_length) * sum(term_dims)
    )
    if expected_size != int(policy.num_actor_obs):
      raise RuntimeError(
        f"RGMT metadata size mismatch: expected={expected_size}, "
        f"policy={policy.num_actor_obs}"
      )

    half_window = (int(policy.command_frame_count) - 1) // 2
    if int(policy.command_frame_count) != 2 * half_window + 1:
      raise RuntimeError("RGMT command frame count must define a symmetric window")

    metadata.update(
      {
        "history_layout": HISTORY_LAYOUT,
        "history_length": int(policy.history_length),
        "history_current_obs_dim": base_current_dim + context_dim,
        "history_term_names": term_names,
        "history_term_dims": term_dims,
        "rgmt_command_context_layout": (
          "root_linear_velocity_body,root_angular_velocity_body,"
          "projected_gravity_body,joint_position_offsets"
        ),
        "rgmt_command_frame_dim": int(policy.command_frame_dim),
        "rgmt_command_frame_count": int(policy.command_frame_count),
        "rgmt_command_half_window": half_window,
        "rgmt_command_frame_offsets": list(range(-half_window, half_window + 1)),
      }
    )
  elif hasattr(policy, "history_length"):
    term_names = [
      name.removeprefix("history_")
      for name in active_terms
      if name.startswith("history_")
    ]
    term_dims = [int(dim) for dim in policy.history_term_dims]
    if len(term_names) != len(term_dims):
      raise RuntimeError(
        f"History metadata term mismatch: names={term_names}, dims={term_dims}"
      )

    expected_size = int(policy.current_obs_dim) + int(policy.history_length) * sum(term_dims)
    if expected_size != int(policy.num_actor_obs):
      raise RuntimeError(
        f"History metadata size mismatch: expected={expected_size}, policy={policy.num_actor_obs}"
      )

    metadata.update(
      {
        "history_layout": HISTORY_LAYOUT,
        "history_length": int(policy.history_length),
        "history_current_obs_dim": int(policy.current_obs_dim),
        "history_term_names": term_names,
        "history_term_dims": term_dims,
      }
    )
  elif explicit_history_terms:
    history_lengths = {
      int(observation_manager.cfg["actor"].terms[name].history_length or 1)
      for name, _size in explicit_history_terms
    }
    if len(history_lengths) != 1:
      raise RuntimeError(
        "Explicit actor history terms must use one common history length: "
        f"{sorted(history_lengths)}"
      )

    history_length = history_lengths.pop()
    history_term_names = [
      name.removeprefix("history_") for name, _size in explicit_history_terms
    ]
    history_term_dims = []
    for name, size in explicit_history_terms:
      if size % history_length != 0:
        raise RuntimeError(
          f"Actor history term {name} size {size} is not divisible by "
          f"history length {history_length}"
        )

      history_term_dims.append(size // history_length)

    current_obs_dim = sum(current_term_dims)
    expected_size = current_obs_dim + history_length * sum(history_term_dims)
    if expected_size != int(policy.num_actor_obs):
      raise RuntimeError(
        f"Explicit history metadata size mismatch: expected={expected_size}, "
        f"policy={policy.num_actor_obs}"
      )

    metadata.update(
      {
        "history_layout": HISTORY_LAYOUT,
        "history_length": history_length,
        "history_current_obs_dim": current_obs_dim,
        "history_term_names": history_term_names,
        "history_term_dims": history_term_dims,
      }
    )
  else:
    expected_size = group_history_length * sum(current_term_dims)
    if expected_size != int(policy.num_actor_obs):
      raise RuntimeError(
        f"Actor metadata size mismatch: expected={expected_size}, "
        f"policy={policy.num_actor_obs}"
      )

  if "motion" in env.command_manager.active_terms:
    motion_term = env.command_manager.get_term("motion")
    motion_cfg = motion_term.cfg
    is_contact_adapt = hasattr(action_term, "correction_scale")
    residual_policy_io = bool(
      is_contact_adapt and action_term.cfg.residual_policy_io
    )
    direct_full_target_policy_io = bool(
      is_contact_adapt and action_term.cfg.direct_full_target_policy_io
    )
    future_frames = [int(frame) for frame in getattr(motion_cfg, "future_frames", ())]
    has_legacy_command = "command" in current_term_names
    if is_rgmt and not has_legacy_command:
      if int(getattr(policy, "legacy_command_dim", -1)) != 0:
        raise RuntimeError(
          "RGMT without an actor command term requires legacy_command_dim=0"
        )

      future_frames = []

    control_dt = float(env.step_dt)
    reference_lookahead = [frame * control_dt for frame in future_frames]
    max_reference_lookahead = max(reference_lookahead, default=0.0)
    realtime_lookahead_limit = GMT_REALTIME_MAX_REFERENCE_LOOKAHEAD_S
    if is_rgmt:
      rgmt_lookahead = int(policy.command_frame_count) // 2 * control_dt
      max_reference_lookahead = max(max_reference_lookahead, rgmt_lookahead)
      if not has_legacy_command:
        realtime_lookahead_limit = GMT_RGMT_CLEAN_MAX_REFERENCE_LOOKAHEAD_S

    joint_count = int(motion_term.q_cmd.shape[-1])
    if policy_joint_names != list(motion_term.joint_names):
      raise RuntimeError(
        "Policy action joints do not match the GMT command joint order"
      )

    if real_obs_schema_version is not None:
      from src.tasks.gmt.mdp.real_obs_schema import (
        h2_real_obs_31_v1_metadata,
        h2_real_obs_v1_metadata,
      )

      if real_obs_schema_version == "h2_real_obs_v1":
        schema_metadata = h2_real_obs_v1_metadata()
      elif real_obs_schema_version == "h2_real_obs_31_v1":
        schema_metadata = h2_real_obs_31_v1_metadata()
      else:
        raise RuntimeError(
          f"Unsupported GMT observation schema: {real_obs_schema_version}"
        )

      if future_frames != list(schema_metadata["reference_future_frames"]):
        raise RuntimeError(
          "Real-Obs task future frames contradict the canonical schema"
        )

      if "reference" not in current_term_names:
        raise RuntimeError("Real-Obs actor metadata has no reference term")

      declared_reference_dim = current_term_dims[
        current_term_names.index("reference")
      ]
      if declared_reference_dim != int(schema_metadata["command_dim"]):
        raise RuntimeError(
          "Real-Obs reference metadata mismatch: "
          f"schema={schema_metadata['command_dim']}, "
          f"actor_term={declared_reference_dim}"
        )

      realtime_limit = max_reference_lookahead
      joint_stiffness, joint_damping = _software_pd_gains(
        robot, policy_joint_ids
      )
      metadata.update(schema_metadata)
      metadata.update(
        {
          "control_dt": control_dt,
          "command_joint_count": joint_count,
          "realtime_max_reference_lookahead_s": realtime_limit,
          "realtime_reference_lookahead_compliant": "true",
          "joint_velocity_encoding": "first_order_low_pass",
          "joint_stiffness": joint_stiffness,
          "joint_damping": joint_damping,
          "action_position_target": (
            "q_ref_current + correction_scale * policy_output"
            if residual_policy_io
            else "q_default + action_scale * policy_output"
            if is_contact_adapt
            else "q_ref_current + action_scale * policy_action"
          ),
          "action_velocity_target": "zero",
        }
      )
    else:
      command_dim = joint_count * (1 + len(future_frames)) + 4
      if not has_legacy_command and not is_rgmt:
        raise RuntimeError("GMT actor metadata has no command term")

      if has_legacy_command:
        declared_command_dim = current_term_dims[
          current_term_names.index("command")
        ]
        if declared_command_dim != command_dim:
          raise RuntimeError(
            f"GMT command metadata mismatch: expected={command_dim}, "
            f"actor_term={declared_command_dim}"
          )

      metadata.update(
        {
          "control_dt": control_dt,
          "reference_future_frames": future_frames,
          "reference_lookahead_s": reference_lookahead,
          "reference_max_lookahead_s": max_reference_lookahead,
          "realtime_max_reference_lookahead_s": realtime_lookahead_limit,
          "realtime_reference_lookahead_compliant": str(
            max_reference_lookahead <= realtime_lookahead_limit
          ).lower(),
          "command_layout": "joint_position_offsets_current_then_future,root_linear_velocity_xy,root_yaw_rate,root_height",
          "command_joint_count": joint_count,
          "command_dim": command_dim,
          "action_position_target": (
            "q_ref_current + correction_scale * policy_output"
            if residual_policy_io
            else "q_default + action_scale * policy_output"
            if is_contact_adapt
            else "q_ref_current + action_scale * policy_action"
          ),
          "action_velocity_target": (
            "qdot_ref_current"
            if getattr(
              env.action_manager.get_term("joint_pos").cfg,
              "v_des_from_ref",
              False,
            )
            else "zero"
          ),
        }
      )

    if is_contact_adapt:
      clips_to_joint_limits = bool(
        getattr(action_term.cfg, "clip_to_joint_limits", False)
      )
      metadata.update(
        {
          "last_action_encoding": (
            "reference_residual" if residual_policy_io else "full_actor_output"
          ),
          "network_output_semantics": (
            "joint_limit_clipped_linear_full_target_action"
            if direct_full_target_policy_io and clips_to_joint_limits
            else "clipped_linear_full_target_action"
            if direct_full_target_policy_io
            and bool(action_term.cfg.unbounded_policy_output)
            and action_term.cfg.linear_action_clip is not None
            else "unbounded_full_target_action"
            if direct_full_target_policy_io
            and bool(action_term.cfg.unbounded_policy_output)
            else "bounded_full_target_action"
            if direct_full_target_policy_io
            else "bounded_reference_correction"
          ),
          "policy_output_semantics": (
            "reference_residual" if residual_policy_io else "full_actor_output"
          ),
          "policy_output_formula": (
            "clamp_per_joint(action,action_lower_bound,action_upper_bound)"
            if direct_full_target_policy_io and clips_to_joint_limits
            else f"clamp(action,-{action_term.cfg.linear_action_clip},"
            f"{action_term.cfg.linear_action_clip})"
            if direct_full_target_policy_io
            and action_term.cfg.linear_action_clip is not None
            else "action"
            if direct_full_target_policy_io
            else "correction"
            if residual_policy_io
            else (
              "(q_ref_current-q_default+correction_scale*correction)"
              "/action_scale"
            )
          ),
          "reference_offset_source": "center_rgmt_command_context_frame",
          "response_error_encoding": (
            "previous_q_des_minus_delayed_joint_position"
          ),
          "slow_integral_time_constant_s": 0.8,
          "slow_integral_clip": [
            0.20 if any(key in name for key in ("hip", "knee", "waist"))
            else 0.30 if "ankle" in name
            else 0.15
            for name in robot.joint_names
          ],
          "action_scale": (
            action_term.correction_scale[0].detach().cpu().tolist()
            if residual_policy_io
            else action_term._scale[0].detach().cpu().tolist()
          ),
          "full_target_action_scale": (
            action_term._scale[0].detach().cpu().tolist()
          ),
          "correction_scale": (
            action_term.correction_scale[0].detach().cpu().tolist()
          ),
          "action_lower_bound": (
            action_term.raw_action_lower_bound[0].detach().cpu().tolist()
            if clips_to_joint_limits
            else []
          ),
          "action_upper_bound": (
            action_term.raw_action_upper_bound[0].detach().cpu().tolist()
            if clips_to_joint_limits
            else []
          ),
        }
      )

  return metadata


class VelocityOnPolicyRunner(MjlabOnPolicyRunner):
  env: RslRlVecEnvWrapper

  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self.alg.action_clip = self.env.clip_actions

  def _logger_type(self):
    logger_type = getattr(self, "logger_type", None)
    if logger_type is not None:
      return logger_type

    return getattr(getattr(self, "logger", None), "logger_type", None)

  def _gmt_motion_term(self):
    command_manager = self.env.unwrapped.command_manager
    if "motion" not in command_manager.active_terms:
      return None

    term = command_manager.get_term("motion")
    if not hasattr(term, "adaptive_state_dict"):
      return None

    return term

  def export_policy_to_onnx(
    self, path: str, filename: str = "policy.onnx", verbose: bool = False
  ) -> None:
    """Export the complete raw-observation inference graph.

    A deep copy avoids moving the live PPO policy and optimizer parameters away
    from the training device during periodic checkpoint saves.
    """
    policy = _copy_policy_for_export(self.alg.get_policy()).to("cpu").eval()
    normalizer = copy.deepcopy(self.obs_normalizer).to("cpu").eval()
    input_size = int(policy.num_actor_obs)
    model = _onnx_policy_model(
      policy, normalizer, input_size, self.env.unwrapped
    ).eval()
    os.makedirs(path, exist_ok=True)
    torch.onnx.export(
      model,
      model.get_dummy_inputs(),
      os.path.join(path, filename),
      export_params=True,
      opset_version=18,
      verbose=verbose,
      input_names=model.input_names,
      output_names=model.output_names,
      dynamic_axes={},
      dynamo=False,
    )
    logger_type = self._logger_type()
    run_name = wandb.run.name if logger_type == "wandb" and wandb.run else "local"
    metadata = get_base_metadata(self.env.unwrapped, run_name)
    metadata.update(gmt_deployment_metadata(policy, self.env.unwrapped))
    metadata["action_clip"] = (
      "none" if self.env.clip_actions is None else float(self.env.clip_actions)
    )
    attach_metadata_to_onnx(os.path.join(path, filename), metadata)
    schema_filename = metadata.get("observation_schema_filename")
    if schema_filename:
      from src.tasks.gmt.mdp.real_obs_schema import h2_real_obs_schema_path

      schema_version = str(metadata["observation_schema_version"])
      shutil.copy2(
        h2_real_obs_schema_path(schema_version), Path(path) / schema_filename
      )

  def save(self, path: str, infos=None):
    infos = dict(infos or {})
    motion_term = self._gmt_motion_term()
    if motion_term is not None:
      adaptive_state = motion_term.adaptive_state_dict()
      if adaptive_state is not None:
        infos["gmt_adaptive_sampling_state"] = adaptive_state

    super().save(path, infos)
    if os.environ.get("GMT_SKIP_ONNX_EXPORT", "0") == "1":
      return

    # Optional ONNX export: newer mjlab expects policy.as_onnx(); AMP_mjlab's
    # vendored ActorCritic may not provide it. Keep .pt training robust.
    try:
      policy_path = path.split("model")[0]
      filename = "policy.onnx"
      self.export_policy_to_onnx(policy_path, filename)
    except Exception as exc:
      print(f"[WARNING] Skipping ONNX export ({type(exc).__name__}: {exc})")
      return

    logger_type = self._logger_type()
    if logger_type == "wandb":
      wandb.save(policy_path + filename, base_path=os.path.dirname(policy_path))

  def load(self, path: str, **kwargs):
    _validate_checkpoint_finite(path)
    kwargs.setdefault("map_location", self.device)
    infos = super().load(path, **kwargs)
    validate_normalizer = getattr(
      self.alg, "validate_consolidation_observation_normalizer", None
    )
    if validate_normalizer is not None:
      validate_normalizer(self.obs_normalizer.state_dict())

    capture_actor_anchor = getattr(self.alg, "capture_frozen_actor_anchor", None)
    if capture_actor_anchor is not None:
      capture_actor_anchor()

    motion_term = self._gmt_motion_term()
    if motion_term is None or not (
      motion_term.cfg.adaptive_sampling
      or motion_term.cfg.failure_adaptive_sampling
    ):
      return infos

    adaptive_state = (infos or {}).get("gmt_adaptive_sampling_state")
    if adaptive_state is None:
      print(
        "[WARNING] Checkpoint has no GMT adaptive sampling state; "
        "the online sampling curriculum restarts from its static prior."
      )
      return infos

    motion_term.load_adaptive_state_dict(adaptive_state)
    print("[INFO] Restored GMT adaptive sampling curriculum from checkpoint.")
    return infos
