"""History-aware actor with dynamics-conditioned reference attention."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn

from .actor_critic import ActorCritic


class DynamicsConditionedReferenceEncoder(nn.Module):
    """Summarize robot history and attend over ordered reference poses."""

    def __init__(
        self,
        history_obs_dim: int,
        history_latent_dim: int,
        reference_pose_dim: int,
        reference_frame_count: int,
        reference_latent_dim: int,
        command_dynamics_dim: int,
        attention_heads: int,
    ) -> None:
        super().__init__()
        self.robot_history = nn.GRU(
            input_size=history_obs_dim,
            hidden_size=history_latent_dim,
            num_layers=1,
            batch_first=True,
        )
        self.pose_projection = nn.Linear(reference_pose_dim, reference_latent_dim)
        self.history_projection = nn.Linear(history_latent_dim, reference_latent_dim)
        self.dynamics_projection = nn.Linear(command_dynamics_dim, reference_latent_dim)
        self.time_embedding = nn.Parameter(
            torch.zeros(reference_frame_count, reference_latent_dim)
        )
        self.attention = nn.MultiheadAttention(
            embed_dim=reference_latent_dim,
            num_heads=attention_heads,
            batch_first=True,
        )
        self.output_norm = nn.LayerNorm(reference_latent_dim)
        nn.init.normal_(self.time_embedding, mean=0.0, std=0.02)

    def forward(
        self,
        history: torch.Tensor,
        reference_poses: torch.Tensor,
        command_dynamics: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _, hidden = self.robot_history(history)
        history_latent = hidden[-1]
        query = self.history_projection(history_latent)
        query = query + self.dynamics_projection(command_dynamics)
        query = query.unsqueeze(1)
        tokens = self.pose_projection(reference_poses) + self.time_embedding.unsqueeze(0)
        context, _ = self.attention(
            query=query,
            key=tokens,
            value=tokens,
            need_weights=False,
        )
        context = self.output_norm(context[:, 0])
        return history_latent, context


class ReferenceAttentionActorCritic(ActorCritic):
    """Attend over the current and three future reference-pose tokens.

    The actor observation contract is::

        [current observation | term_0 history | ... | term_n history]

    The current observation contains a contiguous command block composed of
    ``reference_frame_count`` pose targets followed by command dynamics. The
    actor consumes that command through attention rather than duplicating its
    raw flattened representation in the MLP. The critic path is unchanged.
    """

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
        command_offset: int = 6,
        reference_pose_dim: int = 29,
        reference_frame_count: int = 4,
        command_dynamics_dim: int = 4,
        reference_latent_dim: int = 128,
        attention_heads: int = 4,
        **kwargs,
    ) -> None:
        if history_length < 1:
            raise ValueError(f"history_length must be positive, got {history_length}")

        if not history_term_dims or any(dim < 1 for dim in history_term_dims):
            raise ValueError(f"history_term_dims must be positive, got {history_term_dims}")

        positive_dims = {
            "history_latent_dim": history_latent_dim,
            "reference_pose_dim": reference_pose_dim,
            "reference_frame_count": reference_frame_count,
            "command_dynamics_dim": command_dynamics_dim,
            "reference_latent_dim": reference_latent_dim,
            "attention_heads": attention_heads,
        }
        invalid_dims = {name: value for name, value in positive_dims.items() if value < 1}
        if invalid_dims:
            raise ValueError(f"Reference-attention dimensions must be positive: {invalid_dims}")

        if command_offset < 0:
            raise ValueError(f"command_offset must be non-negative, got {command_offset}")

        if reference_latent_dim % attention_heads != 0:
            raise ValueError(
                "reference_latent_dim must be divisible by attention_heads, got "
                f"{reference_latent_dim} and {attention_heads}"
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

        self.command_offset = int(command_offset)
        self.reference_pose_dim = int(reference_pose_dim)
        self.reference_frame_count = int(reference_frame_count)
        self.command_dynamics_dim = int(command_dynamics_dim)
        self.reference_pose_flat_dim = self.reference_pose_dim * self.reference_frame_count
        self.command_dim = self.reference_pose_flat_dim + self.command_dynamics_dim
        self.command_end = self.command_offset + self.command_dim
        if self.command_end > self.current_obs_dim:
            raise ValueError(
                "Configured command block exceeds the current observation: "
                f"command_end={self.command_end}, current_obs_dim={self.current_obs_dim}"
            )

        robot_current_dim = self.current_obs_dim - self.command_dim
        actor_input_dim = (
            robot_current_dim
            + self.command_dynamics_dim
            + history_latent_dim
            + reference_latent_dim
        )
        super().__init__(
            num_actor_obs=num_actor_obs,
            num_critic_obs=num_critic_obs,
            num_actions=num_actions,
            actor_hidden_dims=list(actor_hidden_dims),
            critic_hidden_dims=list(critic_hidden_dims),
            activation=activation,
            actor_input_dim=actor_input_dim,
            **kwargs,
        )

        self.history_encoder = DynamicsConditionedReferenceEncoder(
            history_obs_dim=self.history_obs_dim,
            history_latent_dim=history_latent_dim,
            reference_pose_dim=self.reference_pose_dim,
            reference_frame_count=self.reference_frame_count,
            reference_latent_dim=reference_latent_dim,
            command_dynamics_dim=self.command_dynamics_dim,
            attention_heads=attention_heads,
        )
        print(f"History/reference encoder: {self.history_encoder}")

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
        command = current[:, self.command_offset : self.command_end]
        reference_poses = command[:, : self.reference_pose_flat_dim].reshape(
            -1, self.reference_frame_count, self.reference_pose_dim
        )
        command_dynamics = command[:, self.reference_pose_flat_dim :]
        robot_current = torch.cat(
            (current[:, : self.command_offset], current[:, self.command_end :]), dim=-1
        )
        history_latent, reference_context = self.history_encoder(
            history, reference_poses, command_dynamics
        )
        return torch.cat(
            (robot_current, command_dynamics, history_latent, reference_context), dim=-1
        )

    def update_distribution(self, observations: torch.Tensor) -> None:
        super().update_distribution(self._actor_input(observations))

    def act_inference(self, observations: torch.Tensor) -> torch.Tensor:
        return self.actor(self._actor_input(observations))
