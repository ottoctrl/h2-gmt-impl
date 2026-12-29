"""Causal provisional sensor augmentation for H2 estimator pretraining."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.nn import functional as F


_FULL_SLICES = {
  "imu_accelerometer": slice(0, 3),
  "imu_gyroscope": slice(3, 6),
  "projected_gravity": slice(6, 9),
  "joint_position_offset": slice(9, 38),
  "filtered_joint_velocity": slice(38, 67),
  "joint_torque_estimate": slice(67, 96),
  "previous_action": slice(96, 125),
  "sample_dt": slice(125, 126),
}
_NO_TORQUE_SLICES = {
  **{name: value for name, value in _FULL_SLICES.items() if name not in (
    "joint_torque_estimate", "previous_action", "sample_dt"
  )},
  "previous_action": slice(67, 96),
  "sample_dt": slice(96, 97),
}


def load_h2_sensor_randomization(path: Path) -> dict:
  payload = json.loads(path.expanduser().read_text())
  if payload.get("schema_version") != "h2_estimator_sensor_randomization_v1":
    raise ValueError("Unexpected H2 estimator sensor-randomization schema")

  if float(payload.get("sample_rate_hz", 0.0)) != 200.0:
    raise ValueError("H2 estimator sensor randomization must target 200 Hz")

  probability = float(payload["repeated_frame_probability"])
  if not 0.0 <= probability < 1.0:
    raise ValueError("Repeated-frame probability must be in [0,1)")

  return payload


def _causal_delay(
  term: torch.Tensor, maximum: int, generator: torch.Generator | None = None
) -> torch.Tensor:
  if maximum <= 0:
    return term

  batch, time, width = term.shape
  delay = torch.randint(
    maximum + 1, (batch, 1, 1), device=term.device, generator=generator
  )
  time_index = torch.arange(time, device=term.device).view(1, time, 1)
  source = torch.clamp(time_index - delay, min=0).expand(batch, time, width)
  return torch.gather(term, dim=1, index=source)


def augment_h2_estimator_history(
  history: torch.Tensor,
  *,
  include_torque: bool,
  profile: dict,
  generator: torch.Generator | None = None,
) -> torch.Tensor:
  """Apply only current-or-past sensor corruption to a training window."""
  base_dim = 126 if include_torque else 97
  if history.ndim != 3 or history.shape[2] not in (base_dim, base_dim + 125):
    raise ValueError(
      f"Estimator history width must be {base_dim} or {base_dim + 125}"
    )

  if not torch.isfinite(history).all():
    raise ValueError("Estimator history contains non-finite values")

  slices = _FULL_SLICES if include_torque else _NO_TORQUE_SLICES
  result = history.clone()
  sensor_terms = tuple(profile["white_noise_std"])
  for name in sensor_terms:
    if name == "joint_torque_estimate" and not include_torque:
      continue

    channel = slices[name]
    value = result[:, :, channel]
    white_std = float(profile["white_noise_std"].get(name, 0.0))
    bias_std = float(profile["sequence_bias_std"].get(name, 0.0))
    scale_std = float(profile["sequence_scale_std"].get(name, 0.0))
    if min(white_std, bias_std, scale_std) < 0.0:
      raise ValueError(f"Sensor randomization magnitudes must be non-negative: {name}")

    if scale_std > 0.0:
      scale = 1.0 + scale_std * torch.randn(
        value.shape[0], 1, value.shape[2], device=value.device,
        generator=generator,
      )
      value = value * scale

    if bias_std > 0.0:
      value = value + bias_std * torch.randn(
        value.shape[0], 1, value.shape[2], device=value.device,
        generator=generator,
      )

    if white_std > 0.0:
      white_noise = (
        torch.randn_like(value) if generator is None else
        torch.randn(
          value.shape, device=value.device, dtype=value.dtype,
          generator=generator,
        )
      )
      value = value + white_std * white_noise

    maximum_delay = int(profile["max_causal_delay_samples"].get(name, 0))
    if maximum_delay < 0:
      raise ValueError(f"Sensor delay must be non-negative: {name}")

    result[:, :, channel] = _causal_delay(value, maximum_delay, generator)

  gravity_slice = slices["projected_gravity"]
  result[:, :, gravity_slice] = F.normalize(
    result[:, :, gravity_slice], dim=2, eps=1.0e-6
  )
  dt_slice = slices["sample_dt"]
  dt = result[:, :, dt_slice]
  dt_jitter = float(profile["sample_dt_jitter_std_s"])
  if dt_jitter < 0.0:
    raise ValueError("Sample-dt jitter must be non-negative")

  dt_noise = (
    torch.randn_like(dt) if generator is None else
    torch.randn(
      dt.shape, device=dt.device, dtype=dt.dtype, generator=generator
    )
  )
  dt = dt + dt_jitter * dt_noise
  result[:, :, dt_slice] = torch.clamp(
    dt,
    min=float(profile["sample_dt_min_s"]),
    max=float(profile["sample_dt_max_s"]),
  )
  repeat_probability = float(profile["repeated_frame_probability"])
  if repeat_probability > 0.0:
    repeat = torch.rand(
      result.shape[0], result.shape[1], 1, device=result.device,
      generator=generator,
    ) < repeat_probability
    repeat[:, 0] = False
    for time_index in range(1, result.shape[1]):
      result[:, time_index, :base_dim] = torch.where(
        repeat[:, time_index],
        result[:, time_index - 1, :base_dim],
        result[:, time_index, :base_dim],
      )

  return result
