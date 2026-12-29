"""Frozen H2 learned-estimator tensor and label contract."""

from __future__ import annotations

import hashlib
import json
from functools import cache
from pathlib import Path

import torch

from mjlab.utils.lab_api.math import quat_apply_inverse


H2_ESTIMATOR_V1_SCHEMA_PATH = Path(__file__).with_name(
  "h2_estimator_v1_schema.json"
)
H2_ESTIMATOR_V2_SCHEMA_PATH = Path(__file__).with_name(
  "h2_estimator_v2_schema.json"
)


@cache
def h2_estimator_v1_schema() -> dict:
  """Load and validate the estimator schema at its file boundary."""
  payload = json.loads(H2_ESTIMATOR_V1_SCHEMA_PATH.read_text())
  if payload.get("schema_version") != "h2_estimator_v1":
    raise ValueError("Unexpected H2 estimator schema version")

  sample_rate_hz = float(payload["sample_rate_hz"])
  sample_dt_s = float(payload["sample_dt_s"])
  history_duration_s = float(payload["history_duration_s"])
  history_length = int(payload["history_length"])
  joint_count = int(payload["joint_count"])
  joint_names = tuple(payload["joint_names"])
  if sample_rate_hz != 200.0 or sample_dt_s != 0.005:
    raise ValueError("H2 estimator v1 must run at 200 Hz")

  if history_length != 100 or history_duration_s != 0.5:
    raise ValueError("H2 estimator v1 must use a 100-sample, 0.5-second history")

  if joint_count != 29 or len(joint_names) != joint_count:
    raise ValueError("H2 estimator v1 must contain exactly 29 ordered joints")

  if len(set(joint_names)) != joint_count:
    raise ValueError("H2 estimator joint names must be unique")

  input_cfg = payload["input"]
  input_terms = input_cfg["terms"]
  full_frame_dim = sum(int(term["dim"]) for term in input_terms)
  torque_terms = [
    term for term in input_terms if term["name"] == "joint_torque_estimate"
  ]
  if len(torque_terms) != 1:
    raise ValueError("H2 estimator input must contain one torque term")

  no_torque_frame_dim = full_frame_dim - int(torque_terms[0]["dim"])
  if full_frame_dim != int(input_cfg["full_frame_dim"]):
    raise ValueError("H2 estimator full input dimension is inconsistent")

  if no_torque_frame_dim != int(input_cfg["no_torque_frame_dim"]):
    raise ValueError("H2 estimator no-torque input dimension is inconsistent")

  target_dim = sum(int(term["dim"]) for term in payload["target"]["terms"])
  output_dim = sum(int(term["dim"]) for term in payload["output"]["terms"])
  if target_dim != int(payload["target"]["size"]):
    raise ValueError("H2 estimator target dimension is inconsistent")

  if output_dim != int(payload["output"]["size"]):
    raise ValueError("H2 estimator output dimension is inconsistent")

  if input_cfg["layout"] != "time_major_oldest_to_newest":
    raise ValueError("H2 estimator history must be time-major and causal")

  return payload


def h2_estimator_v1_schema_sha256() -> str:
  """Hash the exact schema bytes bound to datasets and ONNX metadata."""
  return hashlib.sha256(H2_ESTIMATOR_V1_SCHEMA_PATH.read_bytes()).hexdigest()


@cache
def h2_estimator_v2_schema() -> dict:
  """Validate the reference-augmented input contract."""
  from .real_obs_schema import h2_real_obs_v1_schema

  payload = json.loads(H2_ESTIMATOR_V2_SCHEMA_PATH.read_text())
  base = h2_estimator_v1_schema()
  real_obs = h2_real_obs_v1_schema()
  reference_dim = sum(int(term["dim"]) for term in real_obs["reference"]["terms"])
  input_cfg = payload["input"]
  if payload["schema_version"] != "h2_estimator_v2":
    raise ValueError("Unexpected H2 estimator v2 schema version")

  if payload["base_schema_version"] != base["schema_version"]:
    raise ValueError("Estimator v2 base schema differs from v1")

  if payload["reference_schema_version"] != real_obs["schema_version"]:
    raise ValueError("Estimator v2 reference schema differs from Real-Obs v1")

  if float(payload["sample_rate_hz"]) != float(base["sample_rate_hz"]):
    raise ValueError("Estimator v2 sample rate differs from v1")

  if int(payload["history_length"]) != int(base["history_length"]):
    raise ValueError("Estimator v2 history length differs from v1")

  if int(input_cfg["base_frame_dim"]) != int(base["input"]["full_frame_dim"]):
    raise ValueError("Estimator v2 base frame dimension differs from v1")

  if int(input_cfg["base_no_torque_frame_dim"]) != int(base["input"]["no_torque_frame_dim"]):
    raise ValueError("Estimator v2 no-torque base dimension differs from v1")

  if int(input_cfg["reference_dim"]) != reference_dim:
    raise ValueError("Estimator v2 reference dimension differs from Real-Obs v1")

  if int(input_cfg["full_frame_dim"]) != 126 + reference_dim:
    raise ValueError("Estimator v2 full input dimension is inconsistent")

  if int(input_cfg["no_torque_frame_dim"]) != 97 + reference_dim:
    raise ValueError("Estimator v2 no-torque input dimension is inconsistent")

  if int(payload["target_size"]) != int(base["target"]["size"]):
    raise ValueError("Estimator v2 target dimension differs from v1")

  if int(payload["output_size"]) != int(base["output"]["size"]):
    raise ValueError("Estimator v2 output dimension differs from v1")

  return payload


def h2_estimator_v2_schema_sha256() -> str:
  return hashlib.sha256(H2_ESTIMATOR_V2_SCHEMA_PATH.read_bytes()).hexdigest()


def h2_estimator_v2_metadata(*, include_torque: bool) -> dict[str, object]:
  """Describe the exact sensor-plus-reference input used by v2 checkpoints."""
  from .real_obs_schema import H2_REAL_OBS_V1_SCHEMA_PATH

  schema = h2_estimator_v2_schema()
  base_metadata = h2_estimator_v1_metadata(include_torque=include_torque)
  input_cfg = schema["input"]
  frame_dim_key = "full_frame_dim" if include_torque else "no_torque_frame_dim"
  return {
    **base_metadata,
    "schema_version": schema["schema_version"],
    "schema_sha256": h2_estimator_v2_schema_sha256(),
    "base_schema_sha256": h2_estimator_v1_schema_sha256(),
    "reference_schema_sha256": hashlib.sha256(
      H2_REAL_OBS_V1_SCHEMA_PATH.read_bytes()
    ).hexdigest(),
    "input_frame_dim": int(input_cfg[frame_dim_key]),
    "input_layout": input_cfg["layout"],
    "input_terms": [*base_metadata["input_terms"], "real_obs_reference"],
    "reference_dim": int(input_cfg["reference_dim"]),
    "reference_timing": input_cfg["reference_timing"],
  }


def h2_estimator_v1_metadata(*, include_torque: bool) -> dict[str, object]:
  """Return the deployment metadata required to interpret an estimator model."""
  schema = h2_estimator_v1_schema()
  input_cfg = schema["input"]
  frame_dim_key = "full_frame_dim" if include_torque else "no_torque_frame_dim"
  terms = [
    term["name"]
    for term in input_cfg["terms"]
    if include_torque or term["name"] != "joint_torque_estimate"
  ]
  return {
    "schema_version": schema["schema_version"],
    "schema_sha256": h2_estimator_v1_schema_sha256(),
    "sample_rate_hz": float(schema["sample_rate_hz"]),
    "sample_dt_s": float(schema["sample_dt_s"]),
    "history_length": int(schema["history_length"]),
    "history_layout": input_cfg["layout"],
    "input_frame_dim": int(input_cfg[frame_dim_key]),
    "input_terms": terms,
    "joint_names": list(schema["joint_names"]),
    "include_torque": include_torque,
    "output_size": int(schema["output"]["size"]),
    "root_velocity_point": schema["root_velocity_contract"][
      "world_velocity_point"
    ],
    "history_initialization": schema["reset_contract"][
      "history_initialization"
    ],
    "warmup_valid_after_samples": int(
      schema["reset_contract"]["warmup_valid_after_samples"]
    ),
  }


def _matrix(name: str, value: torch.Tensor, width: int) -> torch.Tensor:
  if value.ndim != 2 or value.shape[1] != width:
    raise ValueError(f"{name} must have shape [batch,{width}], got {value.shape}")

  if not torch.isfinite(value).all():
    raise ValueError(f"{name} contains non-finite values")

  return value


def named_column_indices(
  source_names: tuple[str, ...] | list[str],
  target_names: tuple[str, ...] | list[str],
) -> tuple[int, ...]:
  """Resolve an exact named permutation without accepting schema drift."""
  source = tuple(source_names)
  target = tuple(target_names)
  if len(set(source)) != len(source):
    raise ValueError("Source signal names must be unique")

  if len(set(target)) != len(target):
    raise ValueError("Target signal names must be unique")

  if set(source) != set(target):
    missing = sorted(set(target) - set(source))
    extra = sorted(set(source) - set(target))
    raise ValueError(
      f"Named signal sets differ; missing={missing}, extra={extra}"
    )

  source_index = {name: index for index, name in enumerate(source)}
  return tuple(source_index[name] for name in target)


def reorder_named_columns(
  values: torch.Tensor,
  source_names: tuple[str, ...] | list[str],
  target_names: tuple[str, ...] | list[str],
) -> torch.Tensor:
  """Reorder a named matrix without accepting missing or extra signals."""
  source = tuple(source_names)
  matrix = _matrix("values", values, len(source))
  permutation = named_column_indices(source, target_names)
  indices = torch.tensor(
    permutation,
    device=matrix.device,
    dtype=torch.long,
  )
  return torch.index_select(matrix, dim=1, index=indices)


def root_linear_velocity_body(
  root_quaternion_wxyz: torch.Tensor,
  root_linear_velocity_world: torch.Tensor,
) -> torch.Tensor:
  """Rotate pelvis-link-origin velocity from world to pelvis body frame."""
  quaternion = _matrix("root_quaternion_wxyz", root_quaternion_wxyz, 4)
  velocity_world = _matrix(
    "root_linear_velocity_world", root_linear_velocity_world, 3
  )
  if quaternion.shape[0] != velocity_world.shape[0]:
    raise ValueError("Root quaternion and velocity batch sizes must match")

  norm = torch.linalg.vector_norm(quaternion, dim=1)
  if torch.any(torch.abs(norm - 1.0) > 1.0e-4):
    raise ValueError("Root quaternion must be unit length")

  return quat_apply_inverse(quaternion, velocity_world)


def shift_point_linear_velocity(
  source_linear_velocity: torch.Tensor,
  angular_velocity: torch.Tensor,
  source_to_target_offset: torch.Tensor,
) -> torch.Tensor:
  """Move a rigid-body linear velocity to another point in the same frame."""
  source_velocity = _matrix("source_linear_velocity", source_linear_velocity, 3)
  omega = _matrix("angular_velocity", angular_velocity, 3)
  offset = _matrix("source_to_target_offset", source_to_target_offset, 3)
  if source_velocity.shape != omega.shape or source_velocity.shape != offset.shape:
    raise ValueError("Rigid-body point-shift tensors must have matching shapes")

  return source_velocity + torch.cross(omega, offset, dim=1)


def contact_and_slip_labels(
  foot_ground_pair_found: torch.Tensor,
  normal_force_n: torch.Tensor,
  tangential_speed_mps: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Build left/right physical-contact and slipping labels."""
  found = _matrix("foot_ground_pair_found", foot_ground_pair_found, 2)
  force = _matrix("normal_force_n", normal_force_n, 2)
  speed = _matrix("tangential_speed_mps", tangential_speed_mps, 2)
  if found.shape != force.shape or found.shape != speed.shape:
    raise ValueError("Contact label tensors must have matching shapes")

  schema = h2_estimator_v1_schema()
  contact_threshold = float(
    schema["target"]["contact_label"]["normal_force_threshold_n"]
  )
  slip_threshold = float(
    schema["target"]["slip_label"]["tangential_speed_threshold_mps"]
  )
  if torch.any(force < 0.0) or torch.any(speed < 0.0):
    raise ValueError("Contact force and tangential speed must be non-negative")

  contact = (found > 0.0) & (force >= contact_threshold)
  slip = contact & (speed >= slip_threshold)
  return contact.to(force.dtype), slip.to(force.dtype)


def pack_h2_estimator_frame(
  *,
  imu_accelerometer: torch.Tensor,
  imu_gyroscope: torch.Tensor,
  projected_gravity: torch.Tensor,
  joint_position_offset: torch.Tensor,
  filtered_joint_velocity: torch.Tensor,
  previous_action: torch.Tensor,
  sample_dt: torch.Tensor,
  joint_torque_estimate: torch.Tensor | None,
) -> torch.Tensor:
  """Pack one deployable estimator frame in canonical schema order."""
  terms = [
    _matrix("imu_accelerometer", imu_accelerometer, 3),
    _matrix("imu_gyroscope", imu_gyroscope, 3),
    _matrix("projected_gravity", projected_gravity, 3),
    _matrix("joint_position_offset", joint_position_offset, 29),
    _matrix("filtered_joint_velocity", filtered_joint_velocity, 29),
  ]
  if joint_torque_estimate is not None:
    terms.append(_matrix("joint_torque_estimate", joint_torque_estimate, 29))

  terms.extend(
    (
      _matrix("previous_action", previous_action, 29),
      _matrix("sample_dt", sample_dt, 1),
    )
  )
  batch_size = terms[0].shape[0]
  if any(term.shape[0] != batch_size for term in terms):
    raise ValueError("Estimator input terms must have matching batch sizes")

  result = torch.cat(terms, dim=1)
  schema = h2_estimator_v1_schema()
  key = "full_frame_dim" if joint_torque_estimate is not None else "no_torque_frame_dim"
  expected = int(schema["input"][key])
  if result.shape[1] != expected:
    raise RuntimeError(
      f"Packed estimator frame must contain {expected} values, got {result.shape[1]}"
    )

  return result


def pack_h2_estimator_target(
  *,
  root_velocity_body: torch.Tensor,
  foot_contact: torch.Tensor,
  foot_slip: torch.Tensor,
) -> torch.Tensor:
  """Pack one privileged simulator target in canonical schema order."""
  velocity = _matrix("root_velocity_body", root_velocity_body, 3)
  contact = _matrix("foot_contact", foot_contact, 2)
  slip = _matrix("foot_slip", foot_slip, 2)
  if velocity.shape[0] != contact.shape[0] or velocity.shape[0] != slip.shape[0]:
    raise ValueError("Estimator target terms must have matching batch sizes")

  if torch.any((contact != 0.0) & (contact != 1.0)):
    raise ValueError("Foot contact targets must be binary")

  if torch.any((slip != 0.0) & (slip != 1.0)):
    raise ValueError("Foot slip targets must be binary")

  if torch.any(slip > contact):
    raise ValueError("A foot cannot have a slip label without a contact label")

  return torch.cat((velocity, contact, slip), dim=1)
