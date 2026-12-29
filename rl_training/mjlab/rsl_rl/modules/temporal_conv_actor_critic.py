"""Actor-critic with a causal temporal-convolution history encoder."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .actor_critic import ActorCritic


class CausalTemporalBlock(nn.Module):
  """One residual temporal block with left-only padding."""

  def __init__(self, channels: int, kernel_size: int, dilation: int) -> None:
    super().__init__()
    self.left_padding = (kernel_size - 1) * dilation
    self.convolution = nn.Conv1d(
      channels,
      channels,
      kernel_size=kernel_size,
      dilation=dilation,
    )
    self.activation = nn.ELU()
    self.normalization = nn.LayerNorm(channels)

  def forward(self, sequence: torch.Tensor) -> torch.Tensor:
    residual = sequence
    sequence = F.pad(sequence, (self.left_padding, 0))
    sequence = self.convolution(sequence)
    sequence = self.activation(sequence)
    sequence = self.normalization(sequence.transpose(1, 2)).transpose(1, 2)
    return residual + sequence


class CausalTemporalHistoryEncoder(nn.Module):
  """Encode a finite history without accessing later frames."""

  def __init__(
    self,
    input_dim: int,
    latent_dim: int,
    kernel_size: int,
    dilations: Sequence[int],
  ) -> None:
    super().__init__()
    self.input_projection = nn.Conv1d(input_dim, latent_dim, kernel_size=1)
    self.blocks = nn.ModuleList(
      CausalTemporalBlock(latent_dim, kernel_size, dilation)
      for dilation in dilations
    )

  def forward_sequence(self, history: torch.Tensor) -> torch.Tensor:
    sequence = self.input_projection(history.transpose(1, 2))
    for block in self.blocks:
      sequence = block(sequence)

    return sequence.transpose(1, 2)

  def forward(self, history: torch.Tensor) -> torch.Tensor:
    return self.forward_sequence(history)[:, -1]


class TemporalConvActorCritic(ActorCritic):
  """Replace only the GRU encoder with a causal dilated TemporalCNN."""

  is_recurrent = False

  def __init__(
    self,
    num_actor_obs: int,
    num_critic_obs: int,
    num_actions: int,
    actor_hidden_dims: Sequence[int] = (256, 256, 256),
    critic_hidden_dims: Sequence[int] = (256, 256, 256),
    activation: str = "elu",
    history_length: int = 10,
    history_term_dims: Sequence[int] = (3, 3, 29, 29, 29),
    history_latent_dim: int = 128,
    history_kernel_size: int = 3,
    history_dilations: Sequence[int] = (1, 2, 4),
    **kwargs,
  ) -> None:
    if history_length < 1:
      raise ValueError(f"history_length must be positive, got {history_length}")

    if not history_term_dims or any(dim < 1 for dim in history_term_dims):
      raise ValueError(f"history_term_dims must be positive, got {history_term_dims}")

    if history_latent_dim < 1:
      raise ValueError(f"history_latent_dim must be positive, got {history_latent_dim}")

    if history_kernel_size < 2:
      raise ValueError(
        f"history_kernel_size must be at least two, got {history_kernel_size}"
      )

    if not history_dilations or any(dilation < 1 for dilation in history_dilations):
      raise ValueError(f"history_dilations must be positive, got {history_dilations}")

    receptive_field = 1 + (history_kernel_size - 1) * sum(history_dilations)
    if receptive_field < history_length:
      raise ValueError(
        "TemporalCNN receptive field does not cover the configured history: "
        f"receptive_field={receptive_field}, history_length={history_length}"
      )

    if not actor_hidden_dims:
      raise ValueError("actor_hidden_dims must not be empty")

    self.history_length = int(history_length)
    self.history_term_dims = tuple(int(dim) for dim in history_term_dims)
    self.history_obs_dim = sum(self.history_term_dims)
    history_flat_dim = self.history_length * self.history_obs_dim
    self.current_obs_dim = int(num_actor_obs) - history_flat_dim
    if self.current_obs_dim < 1:
      raise ValueError(
        "Actor observation is smaller than its configured history: "
        f"num_actor_obs={num_actor_obs}, history_flat_dim={history_flat_dim}"
      )

    super().__init__(
      num_actor_obs=num_actor_obs,
      num_critic_obs=num_critic_obs,
      num_actions=num_actions,
      actor_hidden_dims=list(actor_hidden_dims),
      critic_hidden_dims=list(critic_hidden_dims),
      activation=activation,
      actor_input_dim=self.current_obs_dim + history_latent_dim,
      **kwargs,
    )

    self.history_encoder = CausalTemporalHistoryEncoder(
      input_dim=self.history_obs_dim,
      latent_dim=history_latent_dim,
      kernel_size=history_kernel_size,
      dilations=tuple(int(dilation) for dilation in history_dilations),
    )
    print(f"History TemporalCNN: {self.history_encoder}")

  def _history_sequence(self, history_flat: torch.Tensor) -> torch.Tensor:
    term_histories = []
    offset = 0
    for term_dim in self.history_term_dims:
      block_size = self.history_length * term_dim
      term_history = history_flat[:, offset : offset + block_size]
      term_histories.append(
        term_history.reshape(-1, self.history_length, term_dim)
      )
      offset += block_size

    return torch.cat(term_histories, dim=-1)

  def _actor_input(self, observations: torch.Tensor) -> torch.Tensor:
    current = observations[:, : self.current_obs_dim]
    history = self._history_sequence(observations[:, self.current_obs_dim :])
    history_latent = self.history_encoder(history)
    return torch.cat((current, history_latent), dim=-1)

  def update_distribution(self, observations: torch.Tensor) -> None:
    super().update_distribution(self._actor_input(observations))

  def act_inference(self, observations: torch.Tensor) -> torch.Tensor:
    return self.actor(self._actor_input(observations))
