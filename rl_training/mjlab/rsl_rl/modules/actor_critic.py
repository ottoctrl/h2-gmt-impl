# Copyright (c) 2021-2024, The RSL-RL Project Developers.
# All rights reserved.
# Original code is licensed under the BSD-3-Clause license.
#
# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# Copyright (c) 2025-2026, The Legged Lab Project Developers.
# All rights reserved.
#
# Copyright (c) 2025-2026, The TienKung-Lab Project Developers.
# All rights reserved.
# Modifications are licensed under the BSD-3-Clause license.
#
# This file contains code derived from the RSL-RL, Isaac Lab, and Legged Lab Projects,
# with additional modifications by the TienKung-Lab Project,
# and is distributed under the BSD-3-Clause license.

from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import Normal

from rsl_rl.utils import resolve_nn_activation


class SquashedNormal:
    """Tanh-transformed diagonal Gaussian with PPO-compatible statistics."""

    def __init__(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.base_dist = Normal(mean, std)
        self._last_pre_tanh: torch.Tensor | None = None

    def rsample(self) -> torch.Tensor:
        self._last_pre_tanh = self.base_dist.rsample()
        return torch.tanh(self._last_pre_tanh)

    def log_prob(self, value: torch.Tensor) -> torch.Tensor:
        bounded = value.clamp(-1.0 + 1.0e-6, 1.0 - 1.0e-6)
        pre_tanh = torch.atanh(bounded)
        log_det = torch.log(1.0 - bounded.square() + 1.0e-6)
        return self.base_dist.log_prob(pre_tanh) - log_det

    def entropy(self) -> torch.Tensor:
        if self._last_pre_tanh is None:
            self._last_pre_tanh = self.base_dist.rsample()

        bounded = torch.tanh(self._last_pre_tanh)
        log_det = torch.log(1.0 - bounded.square() + 1.0e-6)
        return self.base_dist.entropy() + log_det


class ActorCritic(nn.Module):
    is_recurrent = False

    def __init__(
        self,
        num_actor_obs,
        num_critic_obs,
        num_actions,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        activation="elu",
        init_noise_std=1.0,
        noise_std_type: str = "scalar",
        squash_actions: bool = False,
        min_noise_std: float = 1.0e-6,
        max_noise_std: float | None = None,
        actor_input_dim: int | None = None,
        **kwargs,
    ):
        if kwargs:
            print(
                "ActorCritic.__init__ got unexpected arguments, which will be ignored: "
                + str([key for key in kwargs.keys()])
            )
        super().__init__()
        self.num_actor_obs = int(num_actor_obs)
        activation = resolve_nn_activation(activation)

        mlp_input_dim_a = num_actor_obs if actor_input_dim is None else actor_input_dim
        mlp_input_dim_c = num_critic_obs
        # Policy
        actor_layers = []
        actor_layers.append(nn.Linear(mlp_input_dim_a, actor_hidden_dims[0]))
        actor_layers.append(activation)
        for layer_index in range(len(actor_hidden_dims)):
            if layer_index == len(actor_hidden_dims) - 1:
                actor_layers.append(nn.Linear(actor_hidden_dims[layer_index], num_actions))
            else:
                actor_layers.append(nn.Linear(actor_hidden_dims[layer_index], actor_hidden_dims[layer_index + 1]))
                actor_layers.append(activation)
        self.actor = nn.Sequential(*actor_layers)

        # Value function
        critic_layers = []
        critic_layers.append(nn.Linear(mlp_input_dim_c, critic_hidden_dims[0]))
        critic_layers.append(activation)
        for layer_index in range(len(critic_hidden_dims)):
            if layer_index == len(critic_hidden_dims) - 1:
                critic_layers.append(nn.Linear(critic_hidden_dims[layer_index], 1))
            else:
                critic_layers.append(nn.Linear(critic_hidden_dims[layer_index], critic_hidden_dims[layer_index + 1]))
                critic_layers.append(activation)
        self.critic = nn.Sequential(*critic_layers)

        print(f"Actor MLP: {self.actor}")
        print(f"Critic MLP: {self.critic}")

        # Action noise
        self.noise_std_type = noise_std_type
        self.squash_actions = bool(squash_actions)

        def _action_vector(value, name):
            vector = torch.as_tensor(value, dtype=torch.float32)
            if vector.ndim == 0:
                vector = vector.repeat(num_actions)
            elif vector.shape != (num_actions,):
                raise ValueError(
                    f"{name} must be scalar or have shape ({num_actions},), "
                    f"got {tuple(vector.shape)}"
                )

            return vector

        init_noise_std = _action_vector(init_noise_std, "init_noise_std")
        min_noise_std = _action_vector(min_noise_std, "min_noise_std")
        max_noise_std = (
            None
            if max_noise_std is None
            else _action_vector(max_noise_std, "max_noise_std")
        )
        if torch.any(min_noise_std <= 0.0):
            raise ValueError("min_noise_std must be positive")

        if (
            max_noise_std is not None
            and torch.any(max_noise_std < min_noise_std)
        ):
            raise ValueError("max_noise_std must be >= min_noise_std")

        self.register_buffer(
            "min_noise_std", min_noise_std, persistent=False
        )
        self.register_buffer(
            "max_noise_std", max_noise_std, persistent=False
        )

        if self.noise_std_type == "scalar":
            self.std = nn.Parameter(init_noise_std.clone())
        elif self.noise_std_type == "log":
            self.log_std = nn.Parameter(torch.log(init_noise_std))
        else:
            raise ValueError(f"Unknown standard deviation type: {self.noise_std_type}. Should be 'scalar' or 'log'")

        # Action distribution (populated in update_distribution)
        self.distribution = None
        # disable args validation for speedup
        Normal.set_default_validate_args(False)

    @staticmethod
    # not used at the moment
    def init_weights(sequential, scales):
        [
            torch.nn.init.orthogonal_(module.weight, gain=scales[idx])
            for idx, module in enumerate(mod for mod in sequential if isinstance(mod, nn.Linear))
        ]

    def reset(self, dones=None):
        pass

    def forward(self):
        raise NotImplementedError

    @property
    def action_mean(self):
        if self.squash_actions:
            return self.distribution.base_dist.mean

        return self.distribution.mean

    @property
    def action_std(self):
        if self.squash_actions:
            return self.distribution.base_dist.stddev

        return self.distribution.stddev

    @property
    def entropy(self):
        return self.distribution.entropy().sum(dim=-1)

    def _update_distribution_from_mean(self, mean: torch.Tensor) -> None:
        # compute standard deviation
        if self.noise_std_type == "scalar":
            std = self.std
        elif self.noise_std_type == "log":
            std = torch.exp(self.log_std)
        else:
            raise ValueError(f"Unknown standard deviation type: {self.noise_std_type}. Should be 'scalar' or 'log'")

        std = torch.clamp(
            std,
            min=self.min_noise_std,
            max=self.max_noise_std,
        ).expand_as(mean)
        # create distribution
        if self.squash_actions:
            self.distribution = SquashedNormal(mean, std)
        else:
            self.distribution = Normal(mean, std)

    @torch.no_grad()
    def project_noise_std_(self) -> None:
        """Keep learned noise parameters inside their configured vector bounds."""
        if self.noise_std_type == "scalar":
            self.std.clamp_(
                min=self.min_noise_std,
                max=self.max_noise_std,
            )
        else:
            minimum = torch.log(self.min_noise_std)
            maximum = (
                None
                if self.max_noise_std is None
                else torch.log(self.max_noise_std)
            )
            self.log_std.clamp_(min=minimum, max=maximum)

    def update_distribution(self, observations):
        self._update_distribution_from_mean(self.actor(observations))


    def act(self, observations, **kwargs):
        self.update_distribution(observations)
        if self.squash_actions:
            return self.distribution.rsample()

        return self.distribution.sample()

    def get_actions_log_prob(self, actions):
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_inference(self, observations):
        actions_mean = self.actor(observations)
        if self.squash_actions:
            return torch.tanh(actions_mean)

        return actions_mean

    def evaluate(self, critic_observations, **kwargs):
        value = self.critic(critic_observations)
        return value

    def load_state_dict(self, state_dict, strict=True):
        """Load the parameters of the actor-critic model.

        Args:
            state_dict (dict): State dictionary of the model.
            strict (bool): Whether to strictly enforce that the keys in state_dict match the keys returned by this
                           module's state_dict() function.

        Returns:
            bool: Whether this training resumes a previous training. This flag is used by the `load()` function of
                  `OnPolicyRunner` to determine how to load further parameters (relevant for, e.g., distillation).
        """

        super().load_state_dict(state_dict, strict=strict)
        return True
