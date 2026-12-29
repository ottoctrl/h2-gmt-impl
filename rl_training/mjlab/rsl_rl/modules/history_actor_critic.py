"""Actor-critic with an explicit finite robot-history encoder."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn

from .actor_critic import ActorCritic


class HistoryActorCritic(ActorCritic):
    """Encode term-major proprioceptive history before the actor MLP.

    Actor observations follow one explicit contract::

        [current observation | term_0 history | ... | term_n history]

    Each history term contains ``history_length`` frames in oldest-to-newest
    order. The critic keeps the task's existing privileged observation path.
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
        **kwargs,
    ) -> None:
        if history_length < 1:
            raise ValueError(f"history_length must be positive, got {history_length}")

        if not history_term_dims or any(dim < 1 for dim in history_term_dims):
            raise ValueError(f"history_term_dims must be positive, got {history_term_dims}")

        if history_latent_dim < 1:
            raise ValueError(f"history_latent_dim must be positive, got {history_latent_dim}")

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

        self.history_encoder = nn.GRU(
            input_size=self.history_obs_dim,
            hidden_size=history_latent_dim,
            num_layers=1,
            batch_first=True,
        )
        print(f"History GRU: {self.history_encoder}")

    def _actor_input(self, observations: torch.Tensor) -> torch.Tensor:
        current = observations[:, : self.current_obs_dim]
        history_flat = observations[:, self.current_obs_dim :]
        term_histories = []
        offset = 0
        for term_dim in self.history_term_dims:
            block_size = self.history_length * term_dim
            term_history = history_flat[:, offset : offset + block_size]
            term_histories.append(
                term_history.reshape(-1, self.history_length, term_dim)
            )
            offset += block_size

        history = torch.cat(term_histories, dim=-1)
        _, hidden = self.history_encoder(history)
        return torch.cat((current, hidden[-1]), dim=-1)

    def update_distribution(self, observations: torch.Tensor) -> None:
        super().update_distribution(self._actor_input(observations))

    def act_inference(self, observations: torch.Tensor) -> torch.Tensor:
        return self.actor(self._actor_input(observations))
