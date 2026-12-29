"""Small causal TCN for H2 body-velocity and foot-state estimation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import nn
from torch.nn import functional as F

from .temporal_conv_actor_critic import CausalTemporalHistoryEncoder


@dataclass(frozen=True)
class H2StateEstimatorCfg:
  input_dim: int
  history_length: int = 100
  channels: int = 64
  kernel_size: int = 3
  dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 32)
  output_dim: int = 10
  min_log_sigma: float = -5.0
  max_log_sigma: float = 2.0


@dataclass(frozen=True)
class H2MlpStateEstimatorCfg:
  input_dim: int
  history_length: int = 100
  hidden_dims: tuple[int, ...] = (128, 64, 16)
  output_dim: int = 10
  min_log_sigma: float = -5.0
  max_log_sigma: float = 2.0


@dataclass(frozen=True)
class H2MlpResponseEstimatorCfg:
  input_dim: int = 222
  history_length: int = 100
  frame_width: int = 64
  latent_dim: int = 16
  output_dim: int = 10
  min_log_sigma: float = -5.0
  max_log_sigma: float = 2.0


@dataclass(frozen=True)
class H2EstimatorLossWeights:
  velocity_huber: float = 1.0
  contact_bce: float = 0.25
  slip_bce: float = 0.25
  uncertainty_nll: float = 0.1


class _H2EstimatorInput(nn.Module):
  """Shared normalization and output contract for estimator architectures."""

  def __init__(
    self,
    cfg: H2StateEstimatorCfg | H2MlpStateEstimatorCfg | H2MlpResponseEstimatorCfg,
  ) -> None:
    super().__init__()
    if cfg.input_dim <= 0 or cfg.history_length <= 0:
      raise ValueError("Estimator input and history sizes must be positive")

    if cfg.output_dim != 10:
      raise ValueError("H2 estimator v1 output dimension must be 10")

    if cfg.min_log_sigma >= cfg.max_log_sigma:
      raise ValueError("Estimator log-sigma limits are invalid")

    self.cfg = cfg
    self.register_buffer("input_mean", torch.zeros(cfg.input_dim))
    self.register_buffer("input_std", torch.ones(cfg.input_dim))

  def set_input_normalization(
    self, mean: torch.Tensor, std: torch.Tensor
  ) -> None:
    if mean.shape != (self.cfg.input_dim,) or std.shape != (self.cfg.input_dim,):
      raise ValueError("Estimator normalization shape differs from input dimension")

    if not torch.isfinite(mean).all() or not torch.isfinite(std).all():
      raise ValueError("Estimator normalization contains non-finite values")

    if torch.any(std <= 0.0):
      raise ValueError("Estimator normalization standard deviations must be positive")

    self.input_mean.copy_(mean)
    self.input_std.copy_(std)

  def _normalized(self, history: torch.Tensor) -> torch.Tensor:
    expected = (self.cfg.history_length, self.cfg.input_dim)
    if history.ndim != 3 or tuple(history.shape[1:]) != expected:
      raise ValueError(
        f"Estimator history must have shape [batch,{expected[0]},{expected[1]}], "
        f"got {tuple(history.shape)}"
      )

    if not torch.isfinite(history).all():
      raise ValueError("Estimator history contains non-finite values")

    return (history - self.input_mean) / self.input_std

  def _bounded_output(self, output: torch.Tensor) -> torch.Tensor:
    log_sigma = torch.clamp(
      output[..., 3:6],
      min=self.cfg.min_log_sigma,
      max=self.cfg.max_log_sigma,
    )
    return torch.cat((output[..., 0:3], log_sigma, output[..., 6:10]), dim=-1)


class H2StateEstimator(_H2EstimatorInput):
  """Predict the current 10-D estimator output from a causal 0.5 s window."""

  def __init__(self, cfg: H2StateEstimatorCfg) -> None:
    super().__init__(cfg)
    if cfg.channels <= 0:
      raise ValueError("Estimator TCN channel size must be positive")

    if cfg.kernel_size < 2 or not cfg.dilations:
      raise ValueError("Estimator TCN requires a kernel and positive dilations")

    if any(dilation <= 0 for dilation in cfg.dilations):
      raise ValueError("Estimator TCN dilations must be positive")

    receptive_field = 1 + (cfg.kernel_size - 1) * sum(cfg.dilations)
    if receptive_field < cfg.history_length:
      raise ValueError(
        "Estimator receptive field does not cover its history: "
        f"{receptive_field} < {cfg.history_length}"
      )

    self.receptive_field = receptive_field
    self.encoder = CausalTemporalHistoryEncoder(
      input_dim=cfg.input_dim,
      latent_dim=cfg.channels,
      kernel_size=cfg.kernel_size,
      dilations=cfg.dilations,
    )
    self.output_head = nn.Linear(cfg.channels, cfg.output_dim)

  def forward_sequence(self, history: torch.Tensor) -> torch.Tensor:
    """Return one output at each time without accessing later samples."""
    encoded = self.encoder.forward_sequence(self._normalized(history))
    return self._bounded_output(self.output_head(encoded))

  def forward(self, history: torch.Tensor) -> torch.Tensor:
    return self.forward_sequence(history)[:, -1]


class H2MlpStateEstimator(_H2EstimatorInput):
  """Predict from the same past-only window using a flattened-history MLP."""

  def __init__(self, cfg: H2MlpStateEstimatorCfg) -> None:
    super().__init__(cfg)
    if not cfg.hidden_dims or any(width <= 0 for width in cfg.hidden_dims):
      raise ValueError("Estimator MLP hidden dimensions must be positive")

    layers: list[nn.Module] = [nn.Flatten(start_dim=1)]
    input_dim = cfg.history_length * cfg.input_dim
    for width in cfg.hidden_dims:
      layers.extend((nn.Linear(input_dim, width), nn.ELU()))
      input_dim = width

    self.encoder = nn.Sequential(*layers)
    self.output_head = nn.Linear(input_dim, cfg.output_dim)

  def forward(self, history: torch.Tensor) -> torch.Tensor:
    encoded = self.encoder(self._normalized(history))
    return self._bounded_output(self.output_head(encoded))


class H2MlpResponseEstimator(_H2EstimatorInput):
  """Shared-frame MLP with temporal mixing and a response latent for tracking."""

  def __init__(self, cfg: H2MlpResponseEstimatorCfg) -> None:
    super().__init__(cfg)
    if cfg.input_dim != 222 or cfg.history_length != 100:
      raise ValueError("Response MLP requires the 100 x 222 H2 v2 input")

    if cfg.frame_width <= 0 or cfg.latent_dim <= 0:
      raise ValueError("Response MLP hidden dimensions must be positive")

    width = cfg.frame_width
    self.frame_encoder = nn.Sequential(
      nn.Linear(97, width), nn.ELU(),
      nn.Linear(width, width), nn.ELU(),
    )
    self.temporal_mixers = nn.ModuleList(
      nn.Sequential(
        nn.Linear(cfg.history_length, 64), nn.ELU(),
        nn.Linear(64, cfg.history_length),
      )
      for _ in range(2)
    )
    self.temporal_norms = nn.ModuleList(
      nn.LayerNorm(width) for _ in range(2)
    )
    self.reference_encoder = nn.Sequential(
      nn.Linear(4 * 125, 64), nn.ELU(),
      nn.Linear(64, 32), nn.ELU(),
    )
    self.fusion = nn.Sequential(
      nn.Linear(4 * width + 32, 128), nn.ELU(),
      nn.Linear(128, 64), nn.ELU(),
    )
    self.output_head = nn.Linear(64, cfg.output_dim)
    self.latent_head = nn.Linear(64, cfg.latent_dim)
    self.response_head = nn.Sequential(
      nn.Linear(cfg.latent_dim, 128), nn.ELU(), nn.Linear(128, 67)
    )
    self.register_buffer("response_scale", torch.ones(67))

  def set_response_scale(self, scale: torch.Tensor) -> None:
    if scale.shape != (67,) or not torch.isfinite(scale).all():
      raise ValueError("Response scale must contain 67 finite values")

    if torch.any(scale <= 0.0):
      raise ValueError("Response scales must be positive")

    self.response_scale.copy_(scale)

  def forward(self, history: torch.Tensor) -> torch.Tensor:
    normalized = self._normalized(history)
    sensor = self.frame_encoder(normalized[:, :, :97])
    for mixer, norm in zip(self.temporal_mixers, self.temporal_norms, strict=True):
      mixed = mixer(sensor.transpose(1, 2)).transpose(1, 2)
      sensor = norm(sensor + mixed)

    sensor_summary = torch.cat(
      (
        sensor[:, -1],
        sensor[:, -10:].mean(dim=1),
        sensor[:, -40:].mean(dim=1),
        sensor.mean(dim=1),
      ),
      dim=1,
    )
    reference = torch.cat(
      (
        normalized[:, 0, 97:],
        normalized[:, 39, 97:],
        normalized[:, 79, 97:],
        normalized[:, -1, 97:],
      ),
      dim=1,
    )
    fused = self.fusion(
      torch.cat((sensor_summary, self.reference_encoder(reference)), dim=1)
    )
    explicit = self._bounded_output(self.output_head(fused))
    latent = torch.tanh(self.latent_head(fused))
    return torch.cat((explicit, latent), dim=1)

  def predict_response(self, output: torch.Tensor) -> torch.Tensor:
    if output.ndim != 2 or output.shape[1] != 10 + self.cfg.latent_dim:
      raise ValueError("Response MLP output has an unexpected shape")

    return self.response_head(output[:, 10:])


class H2EstimatorHistory:
  """Deployment-equivalent history with repeat-first-frame initialization."""

  def __init__(
    self,
    *,
    num_streams: int,
    history_length: int,
    input_dim: int,
    device: torch.device | str,
  ) -> None:
    if num_streams <= 0 or history_length <= 0 or input_dim <= 0:
      raise ValueError("Estimator history dimensions must be positive")

    self.history_length = history_length
    self.input_dim = input_dim
    self.history = torch.zeros(
      num_streams, history_length, input_dim, device=device
    )
    self.samples_seen = torch.zeros(
      num_streams, dtype=torch.int64, device=device
    )

  def reset(self, stream_ids: torch.Tensor | slice | None = None) -> None:
    if stream_ids is None:
      stream_ids = slice(None)

    self.samples_seen[stream_ids] = 0

  def push(self, frame: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    expected = (self.history.shape[0], self.input_dim)
    if frame.shape != expected:
      raise ValueError(f"Estimator frame must have shape {expected}, got {frame.shape}")

    if not torch.isfinite(frame).all():
      raise ValueError("Estimator frame contains non-finite values")

    active = self.samples_seen > 0
    if torch.any(active):
      shifted = torch.roll(self.history, shifts=-1, dims=1)
      self.history[active] = shifted[active]
      self.history[active, -1] = frame[active]

    pending = ~active
    if torch.any(pending):
      self.history[pending] = frame[pending, None, :].expand(
        -1, self.history_length, -1
      )

    self.samples_seen = torch.clamp(
      self.samples_seen + 1, max=self.history_length
    )
    valid = self.samples_seen >= self.history_length
    return self.history, valid


def h2_estimator_loss(
  output: torch.Tensor,
  target: torch.Tensor,
  *,
  velocity_scale: Sequence[float] = (0.5, 0.5, 0.5),
  contact_positive_weight: Sequence[float] = (1.0, 1.0),
  slip_positive_weight: Sequence[float] = (1.0, 1.0),
  weights: H2EstimatorLossWeights = H2EstimatorLossWeights(),
) -> dict[str, torch.Tensor]:
  """Compute named supervised losses without policy-gradient coupling."""
  if output.ndim != 2 or output.shape[1] != 10:
    raise ValueError(f"Estimator output must have shape [batch,10], got {output.shape}")

  if target.ndim != 2 or target.shape != (output.shape[0], 7):
    raise ValueError(f"Estimator target must have shape [batch,7], got {target.shape}")

  scale = output.new_tensor(velocity_scale)
  contact_weight = output.new_tensor(contact_positive_weight)
  slip_weight = output.new_tensor(slip_positive_weight)
  if scale.shape != (3,) or torch.any(scale <= 0.0):
    raise ValueError("Velocity loss scales must contain three positive values")

  if contact_weight.shape != (2,) or slip_weight.shape != (2,):
    raise ValueError("Contact and slip positive weights must contain two values")

  velocity_error = output[:, 0:3] - target[:, 0:3]
  velocity_huber = F.smooth_l1_loss(
    velocity_error / scale,
    torch.zeros_like(velocity_error),
  )
  log_sigma = output[:, 3:6]
  uncertainty_nll = torch.mean(
    0.5 * velocity_error.square() * torch.exp(-2.0 * log_sigma) + log_sigma
  )
  contact_bce = F.binary_cross_entropy_with_logits(
    output[:, 6:8], target[:, 3:5], pos_weight=contact_weight
  )
  slip_bce = F.binary_cross_entropy_with_logits(
    output[:, 8:10], target[:, 5:7], pos_weight=slip_weight
  )
  total = (
    weights.velocity_huber * velocity_huber
    + weights.contact_bce * contact_bce
    + weights.slip_bce * slip_bce
    + weights.uncertainty_nll * uncertainty_nll
  )
  return {
    "total": total,
    "velocity_huber": velocity_huber,
    "uncertainty_nll": uncertainty_nll,
    "contact_bce": contact_bce,
    "slip_bce": slip_bce,
  }
