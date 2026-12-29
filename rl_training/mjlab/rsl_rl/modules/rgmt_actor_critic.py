"""RGMT-style causal history and dynamics-conditioned command aggregation."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn as nn

from .actor_critic import ActorCritic


def _sinusoidal_positions(length: int, width: int) -> torch.Tensor:
  positions = torch.arange(length, dtype=torch.float32).unsqueeze(1)
  frequencies = torch.exp(
    torch.arange(0, width, 2, dtype=torch.float32)
    * (-math.log(10000.0) / width)
  )
  encoding = torch.zeros(length, width, dtype=torch.float32)
  encoding[:, 0::2] = torch.sin(positions * frequencies)
  encoding[:, 1::2] = torch.cos(positions * frequencies[: width // 2])
  return encoding


def _two_layer_mlp(input_dim: int, output_dim: int) -> nn.Sequential:
  return nn.Sequential(
    nn.Linear(input_dim, output_dim),
    nn.ELU(),
    nn.Linear(output_dim, output_dim),
  )


class RgmtHistoryCommandEncoder(nn.Module):
  """Paper-aligned causal history encoder and cross-attention command encoder."""

  def __init__(
    self,
    history_obs_dim: int,
    history_length: int,
    command_frame_dim: int,
    command_frame_count: int,
    latent_dim: int,
    attention_heads: int,
  ) -> None:
    super().__init__()
    self.history_embedding = _two_layer_mlp(history_obs_dim, latent_dim)
    self.register_buffer(
      "history_positions",
      _sinusoidal_positions(history_length, latent_dim),
      persistent=False,
    )
    self.history_attention_norm = nn.LayerNorm(latent_dim)
    self.history_attention = nn.MultiheadAttention(
      embed_dim=latent_dim,
      num_heads=attention_heads,
      dropout=0.0,
      batch_first=True,
    )
    self.history_feedforward_norm = nn.LayerNorm(latent_dim)
    self.history_feedforward = nn.Sequential(
      nn.Linear(latent_dim, 2 * latent_dim),
      nn.ELU(),
      nn.Linear(2 * latent_dim, latent_dim),
    )
    self.history_output_norm = nn.LayerNorm(latent_dim)
    self.register_buffer(
      "history_causal_mask",
      torch.triu(torch.ones(history_length, history_length, dtype=torch.bool), 1),
      persistent=False,
    )

    self.dynamics_projection = _two_layer_mlp(latent_dim, latent_dim)
    self.command_embedding = _two_layer_mlp(command_frame_dim, latent_dim)
    self.register_buffer(
      "command_positions",
      _sinusoidal_positions(command_frame_count, latent_dim),
      persistent=False,
    )
    self.command_attention_norm = nn.LayerNorm(latent_dim)
    self.command_attention = nn.MultiheadAttention(
      embed_dim=latent_dim,
      num_heads=attention_heads,
      dropout=0.0,
      batch_first=True,
    )
    self.command_feedforward_norm = nn.LayerNorm(latent_dim)
    self.command_feedforward = nn.Sequential(
      nn.Linear(latent_dim, 2 * latent_dim),
      nn.ELU(),
      nn.Linear(2 * latent_dim, latent_dim),
    )
    self.command_output_norm = nn.LayerNorm(latent_dim)

  def forward(
    self,
    history: torch.Tensor,
    command_context: torch.Tensor,
  ) -> torch.Tensor:
    history_tokens = self.history_embedding(history)
    history_tokens = history_tokens + self.history_positions.unsqueeze(0)
    normalized_history = self.history_attention_norm(history_tokens)
    attended_history, _ = self.history_attention(
      normalized_history,
      normalized_history,
      normalized_history,
      attn_mask=self.history_causal_mask,
      need_weights=False,
    )
    history_tokens = history_tokens + attended_history
    history_tokens = history_tokens + self.history_feedforward(
      self.history_feedforward_norm(history_tokens)
    )
    history_tokens = self.history_output_norm(history_tokens)
    dynamics_embedding = torch.amax(history_tokens, dim=1)

    query = self.dynamics_projection(dynamics_embedding).unsqueeze(1)
    command_tokens = self.command_embedding(command_context)
    command_tokens = command_tokens + self.command_positions.unsqueeze(0)
    normalized_query = self.command_attention_norm(query)
    attended_command, _ = self.command_attention(
      normalized_query,
      command_tokens,
      command_tokens,
      need_weights=False,
    )
    command_embedding = query + attended_command
    command_embedding = command_embedding + self.command_feedforward(
      self.command_feedforward_norm(command_embedding)
    )
    return self.command_output_norm(command_embedding[:, 0])


class RgmtActorCritic(ActorCritic):
  """RGMT core architecture adapted to the unchanged GMT v2.2 MDP."""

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
    history_term_dims: Sequence[int] = (3, 3, 3, 29, 29, 29),
    legacy_command_offset: int = 6,
    legacy_command_dim: int = 120,
    command_frame_dim: int = 38,
    command_frame_count: int = 21,
    latent_dim: int = 128,
    attention_heads: int = 4,
    reference_centered_full_target: bool = False,
    reference_action_scale: Sequence[float] = (),
    reference_joint_offset: int = 9,
    reference_action_clip: float = 0.995,
    learned_logit_limit: float = 3.0,
    **kwargs,
  ) -> None:
    positive_dims = {
      "history_length": history_length,
      "command_frame_dim": command_frame_dim,
      "command_frame_count": command_frame_count,
      "latent_dim": latent_dim,
      "attention_heads": attention_heads,
    }
    invalid_dims = {name: value for name, value in positive_dims.items() if value < 1}
    if invalid_dims:
      raise ValueError(f"RGMT dimensions must be positive: {invalid_dims}")

    if not history_term_dims or any(dim < 1 for dim in history_term_dims):
      raise ValueError(f"history_term_dims must be positive, got {history_term_dims}")

    if legacy_command_offset < 0:
      raise ValueError(
        f"legacy_command_offset must be non-negative, got {legacy_command_offset}"
      )

    if legacy_command_dim < 0:
      raise ValueError(
        f"legacy_command_dim must be non-negative, got {legacy_command_dim}"
      )

    if latent_dim % attention_heads != 0:
      raise ValueError(
        f"latent_dim={latent_dim} must be divisible by attention_heads={attention_heads}"
      )

    if not actor_hidden_dims:
      raise ValueError("actor_hidden_dims must not be empty")

    self.history_length = int(history_length)
    self.history_term_dims = tuple(int(dim) for dim in history_term_dims)
    self.history_obs_dim = sum(self.history_term_dims)
    self.history_flat_dim = self.history_length * self.history_obs_dim
    self.command_frame_dim = int(command_frame_dim)
    self.command_frame_count = int(command_frame_count)
    self.command_context_flat_dim = self.command_frame_dim * self.command_frame_count
    self.reference_centered_full_target = bool(reference_centered_full_target)
    self.reference_joint_offset = int(reference_joint_offset)
    self.reference_action_clip = float(reference_action_clip)
    self.learned_logit_limit = float(learned_logit_limit)
    if not 0.0 < self.reference_action_clip < 1.0:
      raise ValueError("reference_action_clip must be between 0 and 1")

    if self.learned_logit_limit <= 0.0:
      raise ValueError("learned_logit_limit must be positive")

    if self.reference_centered_full_target:
      if len(reference_action_scale) != num_actions:
        raise ValueError(
          "reference_action_scale must match num_actions: "
          f"{len(reference_action_scale)} != {num_actions}"
        )

      if self.reference_joint_offset < 0 or (
        self.reference_joint_offset + num_actions > self.command_frame_dim
      ):
        raise ValueError("Reference joint block exceeds the RGMT command frame")

    self.base_current_obs_dim = (
      int(num_actor_obs) - self.history_flat_dim - self.command_context_flat_dim
    )
    if self.base_current_obs_dim < 1:
      raise ValueError(
        "Actor observation is smaller than the RGMT history and command context: "
        f"num_actor_obs={num_actor_obs}, history={self.history_flat_dim}, "
        f"command_context={self.command_context_flat_dim}"
      )

    self.legacy_command_offset = int(legacy_command_offset)
    self.legacy_command_dim = int(legacy_command_dim)
    self.legacy_command_end = self.legacy_command_offset + self.legacy_command_dim
    if self.legacy_command_end > self.base_current_obs_dim:
      raise ValueError(
        "Legacy command block exceeds the base current observation: "
        f"command_end={self.legacy_command_end}, "
        f"base_current_obs_dim={self.base_current_obs_dim}"
      )

    robot_current_dim = self.base_current_obs_dim - self.legacy_command_dim
    super().__init__(
      num_actor_obs=num_actor_obs,
      num_critic_obs=num_critic_obs,
      num_actions=num_actions,
      actor_hidden_dims=list(actor_hidden_dims),
      critic_hidden_dims=list(critic_hidden_dims),
      activation=activation,
      actor_input_dim=robot_current_dim + latent_dim,
      **kwargs,
    )
    if self.reference_centered_full_target:
      output_layer = self.actor[-1]
      if not isinstance(output_layer, nn.Linear):
        raise TypeError("RGMT actor output layer must be linear")

      nn.init.zeros_(output_layer.weight)
      nn.init.zeros_(output_layer.bias)

    self.register_buffer(
      "reference_action_scale",
      torch.as_tensor(reference_action_scale, dtype=torch.float32),
      persistent=True,
    )

    self.history_encoder = RgmtHistoryCommandEncoder(
      history_obs_dim=self.history_obs_dim,
      history_length=self.history_length,
      command_frame_dim=self.command_frame_dim,
      command_frame_count=self.command_frame_count,
      latent_dim=latent_dim,
      attention_heads=attention_heads,
    )
    print(f"RGMT history/command encoder: {self.history_encoder}")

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

  def _split_actor_observation(
    self, observations: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor]:
    base_current = observations[:, : self.base_current_obs_dim]
    command_context_end = (
      self.base_current_obs_dim + self.command_context_flat_dim
    )
    command_context = observations[
      :, self.base_current_obs_dim : command_context_end
    ].reshape(-1, self.command_frame_count, self.command_frame_dim)
    history = self._history_sequence(observations[:, command_context_end:])
    robot_current = torch.cat(
      (
        base_current[:, : self.legacy_command_offset],
        base_current[:, self.legacy_command_end :],
      ),
      dim=-1,
    )
    command_embedding = self.history_encoder(history, command_context)
    return torch.cat((robot_current, command_embedding), dim=-1), command_context

  def _actor_input(self, observations: torch.Tensor) -> torch.Tensor:
    actor_input, _command_context = self._split_actor_observation(observations)
    return actor_input

  def _centered_mean(self, observations: torch.Tensor) -> torch.Tensor:
    actor_input, command_context = self._split_actor_observation(observations)
    learned = self.actor(actor_input)
    if not self.reference_centered_full_target:
      return learned

    learned = self.learned_logit_limit * torch.tanh(
      learned / self.learned_logit_limit
    )
    center_index = self.command_frame_count // 2
    reference_offset = command_context[
      :,
      center_index,
      self.reference_joint_offset : self.reference_joint_offset + learned.shape[1],
    ]
    reference_action = (
      reference_offset / self.reference_action_scale.unsqueeze(0)
    ).clamp(
      -self.reference_action_clip,
      self.reference_action_clip,
    )
    return torch.atanh(reference_action) + learned

  def update_distribution(self, observations: torch.Tensor) -> None:
    self._update_distribution_from_mean(self._centered_mean(observations))

  def act_inference(self, observations: torch.Tensor) -> torch.Tensor:
    actions_mean = self._centered_mean(observations)
    if self.squash_actions:
      return torch.tanh(actions_mean)

    return actions_mean
