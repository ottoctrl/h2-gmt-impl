"""Deterministic action-regression actor using the Flow history encoder."""

from __future__ import annotations

import torch
import torch.nn as nn

from rsl_rl.modules.flow_actor_critic import FlowActionModel, FlowActorCritic


class DirectActionModel(FlowActionModel):
    """Reuse the controlled Transformer encoder without generative action flow."""

    def __init__(
        self,
        num_observations: int,
        num_actions: int,
        history_length: int,
        history_term_dims: tuple[int, ...],
        token_dim: int,
        transformer_layers: int,
        transformer_heads: int,
        hidden_dims: tuple[int, ...],
        normalizer_eps: float,
    ) -> None:
        super().__init__(
            num_observations=num_observations,
            num_actions=num_actions,
            history_length=history_length,
            history_term_dims=history_term_dims,
            token_dim=token_dim,
            transformer_layers=transformer_layers,
            transformer_heads=transformer_heads,
            flow_hidden_dims=hidden_dims,
            integration_steps=1,
            normalizer_eps=normalizer_eps,
        )
        del self.action_encoder
        del self.time_encoder
        del self.velocity_net
        del self.initial_noise
        layers: list[nn.Module] = []
        input_dim = token_dim
        for hidden_dim in hidden_dims:
            layers.extend((nn.Linear(input_dim, hidden_dim), nn.ELU()))
            input_dim = hidden_dim

        layers.append(nn.Linear(input_dim, num_actions))
        self.action_head = nn.Sequential(*layers)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.action_head(self.encode_observation(observations))


class DirectActionActorCritic(FlowActorCritic):
    """Actor-critic interface for deterministic specialist DAgger regression."""

    def __init__(
        self,
        num_actor_obs: int,
        num_critic_obs: int,
        num_actions: int,
        history_length: int = 10,
        history_term_dims: tuple[int, ...] = (3, 3, 120, 29, 29, 29),
        flow_token_dim: int = 256,
        flow_transformer_layers: int = 2,
        flow_transformer_heads: int = 4,
        flow_hidden_dims: tuple[int, ...] = (512, 512, 256),
        flow_integration_steps: int = 1,
        flow_normalizer_eps: float = 1.0e-2,
        **kwargs,
    ) -> None:
        if flow_integration_steps != 1:
            raise ValueError("DirectActionActorCritic requires exactly one inference step")

        super().__init__(
            num_actor_obs=num_actor_obs,
            num_critic_obs=num_critic_obs,
            num_actions=num_actions,
            history_length=history_length,
            history_term_dims=history_term_dims,
            flow_token_dim=flow_token_dim,
            flow_transformer_layers=flow_transformer_layers,
            flow_transformer_heads=flow_transformer_heads,
            flow_hidden_dims=flow_hidden_dims,
            flow_integration_steps=1,
            flow_normalizer_eps=flow_normalizer_eps,
            **kwargs,
        )
        self.actor = DirectActionModel(
            num_observations=num_actor_obs,
            num_actions=num_actions,
            history_length=history_length,
            history_term_dims=history_term_dims,
            token_dim=flow_token_dim,
            transformer_layers=flow_transformer_layers,
            transformer_heads=flow_transformer_heads,
            hidden_dims=flow_hidden_dims,
            normalizer_eps=flow_normalizer_eps,
        )

    def flow_velocity(self, *args, **kwargs):
        raise RuntimeError("DirectActionActorCritic has no flow velocity field")

    def set_initial_noise(self, noise: torch.Tensor) -> None:
        raise RuntimeError("DirectActionActorCritic has no inference noise")
