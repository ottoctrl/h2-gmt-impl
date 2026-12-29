"""Deterministic real-time flow-matching actor for GMT distillation."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from rsl_rl.utils import resolve_nn_activation


class FlowActionModel(nn.Module):
    """Encode the 10-frame flat observation once, then integrate an action flow."""

    def __init__(
        self,
        num_observations: int,
        num_actions: int,
        history_length: int,
        history_term_dims: tuple[int, ...],
        token_dim: int,
        transformer_layers: int,
        transformer_heads: int,
        flow_hidden_dims: tuple[int, ...],
        integration_steps: int,
        normalizer_eps: float,
    ) -> None:
        super().__init__()
        if history_length <= 0 or integration_steps <= 0:
            raise ValueError("history_length and integration_steps must be positive")

        if sum(history_term_dims) * history_length != num_observations:
            raise ValueError(
                "Flow observation layout mismatch: "
                f"sum({history_term_dims}) * {history_length} != {num_observations}"
            )

        if token_dim % transformer_heads != 0:
            raise ValueError("token_dim must be divisible by transformer_heads")

        self.num_observations = int(num_observations)
        self.num_actions = int(num_actions)
        self.history_length = int(history_length)
        self.history_term_dims = tuple(int(dim) for dim in history_term_dims)
        self.integration_steps = int(integration_steps)
        self.normalizer_eps = float(normalizer_eps)
        self.register_buffer("obs_mean", torch.zeros(1, num_observations))
        self.register_buffer("obs_std", torch.ones(1, num_observations))
        self.register_buffer("initial_noise", torch.zeros(1, num_actions))

        frame_dim = sum(self.history_term_dims)
        self.frame_encoder = nn.Sequential(
            nn.Linear(frame_dim, token_dim),
            nn.ELU(),
            nn.Linear(token_dim, token_dim),
            nn.ELU(),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=token_dim,
            nhead=transformer_heads,
            dim_feedforward=token_dim * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.history_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=transformer_layers,
            enable_nested_tensor=False,
        )
        self.action_encoder = nn.Linear(num_actions, token_dim)
        self.time_encoder = nn.Sequential(
            nn.Linear(2 * 16, token_dim),
            nn.SiLU(),
            nn.Linear(token_dim, token_dim),
        )
        layers: list[nn.Module] = []
        input_dim = token_dim * 3
        for hidden_dim in flow_hidden_dims:
            layers.extend((nn.Linear(input_dim, hidden_dim), nn.ELU()))
            input_dim = hidden_dim

        layers.append(nn.Linear(input_dim, num_actions))
        self.velocity_net = nn.Sequential(*layers)

    def set_observation_normalizer(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        if mean.shape != self.obs_mean.shape or std.shape != self.obs_std.shape:
            raise ValueError(
                "Flow normalizer shape mismatch: "
                f"mean={tuple(mean.shape)}, std={tuple(std.shape)}, "
                f"expected={tuple(self.obs_mean.shape)}"
            )

        self.obs_mean.copy_(mean)
        self.obs_std.copy_(std)

    def set_initial_noise(self, noise: torch.Tensor) -> None:
        if noise.shape != self.initial_noise.shape:
            raise ValueError(
                "Flow initial-noise shape mismatch: "
                f"{tuple(noise.shape)} != {tuple(self.initial_noise.shape)}"
            )

        self.initial_noise.copy_(noise)

    def _frame_major_history(self, observations: torch.Tensor) -> torch.Tensor:
        normalized = (observations - self.obs_mean) / (
            self.obs_std + self.normalizer_eps
        )
        terms = []
        offset = 0
        for term_dim in self.history_term_dims:
            width = self.history_length * term_dim
            term = normalized[:, offset : offset + width]
            terms.append(term.reshape(-1, self.history_length, term_dim))
            offset += width

        if offset != self.num_observations:
            raise RuntimeError(
                f"Flow observation parser consumed {offset}, expected {self.num_observations}"
            )

        return torch.cat(terms, dim=-1)

    @staticmethod
    def _time_features(time: torch.Tensor) -> torch.Tensor:
        frequencies = torch.exp(
            torch.linspace(
                math.log(1.0),
                math.log(1000.0),
                16,
                device=time.device,
                dtype=time.dtype,
            )
        )
        angles = time[:, None] * frequencies[None, :]
        return torch.cat((torch.sin(angles), torch.cos(angles)), dim=-1)

    def encode_observation(self, observations: torch.Tensor) -> torch.Tensor:
        frames = self._frame_major_history(observations)
        tokens = self.frame_encoder(frames)
        return self.history_encoder(tokens).mean(dim=1)

    def velocity_from_embedding(
        self,
        observation_embedding: torch.Tensor,
        action: torch.Tensor,
        time: torch.Tensor,
    ) -> torch.Tensor:
        action_embedding = self.action_encoder(action)
        time_embedding = self.time_encoder(self._time_features(time))
        return self.velocity_net(
            torch.cat(
                (observation_embedding, action_embedding, time_embedding),
                dim=-1,
            )
        )

    def flow_velocity(
        self,
        observations: torch.Tensor,
        action: torch.Tensor,
        time: torch.Tensor,
    ) -> torch.Tensor:
        return self.velocity_from_embedding(
            self.encode_observation(observations), action, time
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        embedding = self.encode_observation(observations)
        action = self.initial_noise.to(dtype=observations.dtype).expand(
            observations.shape[0], -1
        )
        step_size = 1.0 / self.integration_steps
        for step in range(self.integration_steps):
            time = torch.full(
                (observations.shape[0],),
                1.0 - step * step_size,
                device=observations.device,
                dtype=observations.dtype,
            )
            velocity = self.velocity_from_embedding(embedding, action, time)
            action = action - step_size * velocity

        return action


class FlowActorCritic(nn.Module):
    """Actor-critic interface whose actor is trained by flow matching."""

    is_recurrent = False
    loaded_teacher = True

    def __init__(
        self,
        num_actor_obs: int,
        num_critic_obs: int,
        num_actions: int,
        actor_hidden_dims: list[int] | tuple[int, ...] = (512, 256, 128),
        critic_hidden_dims: list[int] | tuple[int, ...] = (512, 256, 128),
        activation: str = "elu",
        init_noise_std: float = 0.01,
        noise_std_type: str = "scalar",
        history_length: int = 10,
        history_term_dims: tuple[int, ...] = (3, 3, 120, 29, 29, 29),
        flow_token_dim: int = 256,
        flow_transformer_layers: int = 2,
        flow_transformer_heads: int = 4,
        flow_hidden_dims: tuple[int, ...] = (512, 512, 256),
        flow_integration_steps: int = 5,
        flow_normalizer_eps: float = 1.0e-2,
        **kwargs,
    ) -> None:
        super().__init__()
        if kwargs:
            raise TypeError(f"Unexpected FlowActorCritic arguments: {sorted(kwargs)}")

        if noise_std_type != "scalar":
            raise ValueError("FlowActorCritic supports only scalar action std")

        self.num_actor_obs = int(num_actor_obs)
        self.actor = FlowActionModel(
            num_observations=num_actor_obs,
            num_actions=num_actions,
            history_length=history_length,
            history_term_dims=history_term_dims,
            token_dim=flow_token_dim,
            transformer_layers=flow_transformer_layers,
            transformer_heads=flow_transformer_heads,
            flow_hidden_dims=flow_hidden_dims,
            integration_steps=flow_integration_steps,
            normalizer_eps=flow_normalizer_eps,
        )
        critic_activation = resolve_nn_activation(activation)
        critic_layers: list[nn.Module] = []
        input_dim = num_critic_obs
        for hidden_dim in critic_hidden_dims:
            critic_layers.extend((nn.Linear(input_dim, hidden_dim), critic_activation))
            input_dim = hidden_dim

        critic_layers.append(nn.Linear(input_dim, 1))
        self.critic = nn.Sequential(*critic_layers)
        self.std = nn.Parameter(
            init_noise_std * torch.ones(num_actions), requires_grad=False
        )

    @property
    def action_std(self) -> torch.Tensor:
        return torch.clamp_min(self.std, 1.0e-6)

    def reset(self, dones=None) -> None:
        return None

    def act(self, observations: torch.Tensor, **kwargs) -> torch.Tensor:
        return self.act_inference(observations)

    def act_inference(self, observations: torch.Tensor) -> torch.Tensor:
        return self.actor(observations)

    def evaluate(self, critic_observations: torch.Tensor, **kwargs) -> torch.Tensor:
        return self.critic(critic_observations)

    def flow_velocity(
        self,
        observations: torch.Tensor,
        action: torch.Tensor,
        time: torch.Tensor,
    ) -> torch.Tensor:
        return self.actor.flow_velocity(observations, action, time)

    def set_observation_normalizer(
        self, mean: torch.Tensor, std: torch.Tensor
    ) -> None:
        self.actor.set_observation_normalizer(mean, std)

    def set_initial_noise(self, noise: torch.Tensor) -> None:
        self.actor.set_initial_noise(noise)
