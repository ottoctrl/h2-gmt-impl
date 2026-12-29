"""Frozen schema helpers for deployable GMT actor observations."""

from __future__ import annotations

import hashlib
import json
from functools import cache
from pathlib import Path


H2_REAL_OBS_V1_SCHEMA_PATH = Path(__file__).with_name(
  "h2_real_obs_v1_schema.json"
)
H2_REAL_OBS_31_V1_SCHEMA_PATH = Path(__file__).with_name(
  "h2_real_obs_31_v1_schema.json"
)


@cache
def h2_real_obs_v1_schema() -> dict:
  """Load and validate the canonical H2 Real-Obs v1 schema."""
  payload = json.loads(H2_REAL_OBS_V1_SCHEMA_PATH.read_text())
  if payload.get("schema_version") != "h2_real_obs_v1":
    raise ValueError("Unexpected H2 Real-Obs observation schema version")

  current_terms = payload["current_terms"]
  history = payload["history"]
  reference = payload["reference"]
  auxiliary = payload["auxiliary"]
  current_dim = sum(int(term["dim"]) for term in current_terms)
  history_frame_dim = sum(int(term["dim"]) for term in history["terms"])
  reference_dim = sum(int(term["dim"]) for term in reference["terms"])
  auxiliary_dim = sum(int(term["dim"]) for term in auxiliary["terms"])
  expected_size = current_dim + int(history["length"]) * history_frame_dim
  if current_dim != 224 or history_frame_dim != 93 or expected_size != 1154:
    raise ValueError(
      "H2 Real-Obs v1 dimensions must be current=224, history-frame=93, "
      f"actor=1154; got {current_dim}, {history_frame_dim}, {expected_size}"
    )

  if reference_dim != 125 or auxiliary_dim != 6:
    raise ValueError(
      f"H2 Real-Obs v1 reference/aux dimensions must be 125/6, got "
      f"{reference_dim}/{auxiliary_dim}"
    )

  if int(payload["actor_observation_size"]) != expected_size:
    raise ValueError("H2 Real-Obs schema actor_observation_size is inconsistent")

  return payload


def h2_real_obs_v1_schema_sha256() -> str:
  """Hash the exact schema bytes embedded into deployment metadata."""
  return hashlib.sha256(H2_REAL_OBS_V1_SCHEMA_PATH.read_bytes()).hexdigest()


def h2_real_obs_v1_metadata() -> dict[str, str | int | float | list]:
  """Return schema-specific ONNX metadata from the canonical JSON."""
  schema = h2_real_obs_v1_schema()
  history = schema["history"]
  reference = schema["reference"]
  velocity_filter = schema["joint_velocity_filter"]
  auxiliary = schema["auxiliary"]
  return {
    "observation_schema_version": schema["schema_version"],
    "observation_schema_filename": H2_REAL_OBS_V1_SCHEMA_PATH.name,
    "observation_schema_sha256": h2_real_obs_v1_schema_sha256(),
    "actor_observation_size": int(schema["actor_observation_size"]),
    "history_layout": history["layout"],
    "history_length": int(history["length"]),
    "history_current_obs_dim": sum(
      int(term["dim"]) for term in schema["current_terms"]
    ),
    "history_term_names": [term["name"] for term in history["terms"]],
    "history_term_dims": [int(term["dim"]) for term in history["terms"]],
    "reference_future_frames": reference["future_frames"],
    "reference_lookahead_s": reference["future_horizons_s"],
    "reference_max_lookahead_s": max(reference["future_horizons_s"]),
    "command_layout": ",".join(term["name"] for term in reference["terms"]),
    "command_dim": sum(int(term["dim"]) for term in reference["terms"]),
    "joint_velocity_filter_type": velocity_filter["type"],
    "joint_velocity_filter_cutoff_hz": float(velocity_filter["cutoff_hz"]),
    "joint_velocity_filter_sample_rate_hz": float(
      velocity_filter["sample_rate_hz"]
    ),
    "history_initialization": history["initialization"],
    "estimator_aux_layout": ",".join(
      term["name"] for term in auxiliary["terms"]
    ),
    "estimator_aux_invalid_value": auxiliary["invalid_value"],
    "estimator_aux_in_history": str(auxiliary["included_in_history"]).lower(),
    "forbidden_actor_sources": schema["forbidden_actor_sources"],
  }


@cache
def h2_real_obs_31_v1_schema() -> dict:
  """Load and validate the canonical H2 31-DoF Real-Obs schema."""
  payload = json.loads(H2_REAL_OBS_31_V1_SCHEMA_PATH.read_text())
  if payload.get("schema_version") != "h2_real_obs_31_v1":
    raise ValueError("Unexpected H2 31-DoF Real-Obs observation schema version")

  current_dim = sum(int(term["dim"]) for term in payload["current_terms"])
  history_frame_dim = sum(
    int(term["dim"]) for term in payload["history"]["terms"]
  )
  expected_size = (
    current_dim + int(payload["history"]["length"]) * history_frame_dim
  )
  reference_dim = sum(
    int(term["dim"]) for term in payload["reference"]["terms"]
  )
  auxiliary_dim = sum(
    int(term["dim"]) for term in payload["auxiliary"]["terms"]
  )
  if (
    current_dim != 238
    or history_frame_dim != 99
    or expected_size != 1228
    or reference_dim != 133
    or auxiliary_dim != 6
    or int(payload["actor_observation_size"]) != expected_size
    or int(payload["joint_count"]) != 31
  ):
    raise ValueError("H2 31-DoF Real-Obs schema dimensions are inconsistent")

  return payload


def h2_real_obs_31_v1_metadata() -> dict[str, str | int | float | list]:
  """Return ONNX metadata for the H2 31-DoF Real-Obs schema."""
  schema = h2_real_obs_31_v1_schema()
  history = schema["history"]
  reference = schema["reference"]
  velocity_filter = schema["joint_velocity_filter"]
  auxiliary = schema["auxiliary"]
  return {
    "observation_schema_version": schema["schema_version"],
    "observation_schema_filename": H2_REAL_OBS_31_V1_SCHEMA_PATH.name,
    "observation_schema_sha256": hashlib.sha256(
      H2_REAL_OBS_31_V1_SCHEMA_PATH.read_bytes()
    ).hexdigest(),
    "actor_observation_size": int(schema["actor_observation_size"]),
    "history_layout": history["layout"],
    "history_length": int(history["length"]),
    "history_current_obs_dim": sum(
      int(term["dim"]) for term in schema["current_terms"]
    ),
    "history_term_names": [term["name"] for term in history["terms"]],
    "history_term_dims": [int(term["dim"]) for term in history["terms"]],
    "reference_future_frames": reference["future_frames"],
    "reference_lookahead_s": reference["future_horizons_s"],
    "reference_max_lookahead_s": max(reference["future_horizons_s"]),
    "command_layout": ",".join(term["name"] for term in reference["terms"]),
    "command_dim": sum(int(term["dim"]) for term in reference["terms"]),
    "joint_velocity_filter_type": velocity_filter["type"],
    "joint_velocity_filter_cutoff_hz": float(velocity_filter["cutoff_hz"]),
    "joint_velocity_filter_sample_rate_hz": float(
      velocity_filter["sample_rate_hz"]
    ),
    "history_initialization": history["initialization"],
    "estimator_aux_layout": ",".join(
      term["name"] for term in auxiliary["terms"]
    ),
    "estimator_aux_invalid_value": auxiliary["invalid_value"],
    "estimator_aux_in_history": str(auxiliary["included_in_history"]).lower(),
    "forbidden_actor_sources": schema["forbidden_actor_sources"],
  }


def h2_real_obs_schema_path(schema_version: str) -> Path:
  """Resolve the canonical schema file for one deployment contract."""
  if schema_version == "h2_real_obs_v1":
    return H2_REAL_OBS_V1_SCHEMA_PATH
  if schema_version == "h2_real_obs_31_v1":
    return H2_REAL_OBS_31_V1_SCHEMA_PATH

  raise ValueError(f"Unsupported Real-Obs schema: {schema_version}")
