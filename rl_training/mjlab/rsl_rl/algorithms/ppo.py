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

import copy
import math
from itertools import chain
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim

from rsl_rl.modules import ActorCritic
from rsl_rl.modules.rnd import RandomNetworkDistillation
from rsl_rl.storage import RolloutStorage
from rsl_rl.utils import string_to_callable


class PPO:
    """Proximal Policy Optimization algorithm (https://arxiv.org/abs/1707.06347)."""

    policy: ActorCritic
    """The actor critic module."""

    @staticmethod
    def _require_finite(name: str, tensor: torch.Tensor | None) -> None:
        if tensor is None:
            return

        finite = torch.isfinite(tensor)
        if not finite.all():
            invalid = int((~finite).sum().item())
            raise FloatingPointError(f"PPO {name} contains {invalid} NaN/Inf values")

    def __init__(
        self,
        policy,
        num_learning_epochs=1,
        num_mini_batches=1,
        clip_param=0.2,
        gamma=0.998,
        lam=0.95,
        value_loss_coef=1.0,
        vq_loss_coef=0.1,
        recon_loss_coef=0.01,
        entropy_coef=0.0,
        learning_rate=1e-3,
        max_grad_norm=1.0,
        use_clipped_value_loss=True,
        schedule="fixed",
        desired_kl=0.01,
        min_learning_rate=1e-5,
        device="cpu",
        normalize_advantage_per_mini_batch=False,
        # RND parameters
        rnd_cfg: dict | None = None,
        # Symmetry parameters
        symmetry_cfg: dict | None = None,
        # Distributed training parameters
        multi_gpu_cfg: dict | None = None,
        share_cnn_encoders=False,
        optimizer: str = "adam",
        consolidation_teacher_checkpoint: str = "",
        consolidation_action_indices: tuple[int, ...] = (),
        consolidation_loss_coef: float = 0.0,
        consolidation_decay_updates: int = 0,
        consolidation_action_margin: float = 0.0,
        consolidation_teacher_observation_key: str = "",
        consolidation_teacher_weight_observation_key: str = "",
        consolidation_freeze_actor_backbone: bool = False,
        consolidation_trainable_action_indices: tuple[int, ...] = (),
        multi_objective_gradient_projection: bool = False,
        multi_objective_leg_terms: tuple[str, ...] = (),
        multi_objective_nonleg_terms: tuple[str, ...] = (),
        multi_objective_root_projection: bool = False,
        multi_objective_root_terms: tuple[str, ...] = (),
        multi_objective_value_baseline: bool = False,
        objective_value_loss_coef: float = 1.0,
    ):
        # device-related parameters
        self.device = device
        self.is_multi_gpu = multi_gpu_cfg is not None
        # Multi-GPU parameters
        if multi_gpu_cfg is not None:
            self.gpu_global_rank = multi_gpu_cfg["global_rank"]
            self.gpu_world_size = multi_gpu_cfg["world_size"]
        else:
            self.gpu_global_rank = 0
            self.gpu_world_size = 1

        # RND components
        if rnd_cfg is not None:
            # Create RND module
            self.rnd = RandomNetworkDistillation(device=self.device, **rnd_cfg)
            # Create RND optimizer
            params = self.rnd.predictor.parameters()
            self.rnd_optimizer = optim.Adam(params, lr=rnd_cfg.get("learning_rate", 1e-3))
        else:
            self.rnd = None
            self.rnd_optimizer = None

        # Symmetry components
        if symmetry_cfg is not None:
            # Check if symmetry is enabled
            use_symmetry = symmetry_cfg["use_data_augmentation"] or symmetry_cfg["use_mirror_loss"]
            # Print that we are not using symmetry
            if not use_symmetry:
                print("Symmetry not used for learning. We will use it for logging instead.")
            # If function is a string then resolve it to a function
            if isinstance(symmetry_cfg["data_augmentation_func"], str):
                symmetry_cfg["data_augmentation_func"] = string_to_callable(symmetry_cfg["data_augmentation_func"])
            # Check valid configuration
            if symmetry_cfg["use_data_augmentation"] and not callable(symmetry_cfg["data_augmentation_func"]):
                raise ValueError(
                    "Data augmentation enabled but the function is not callable:"
                    f" {symmetry_cfg['data_augmentation_func']}"
                )
            # Store symmetry configuration
            self.symmetry = symmetry_cfg
        else:
            self.symmetry = None

        # PPO components
        self.policy = policy
        self.policy.to(self.device)
        # Create optimizer
        self.optimizer = optim.Adam(self.policy.parameters(), lr=learning_rate)
        # Create rollout storage
        self.storage: RolloutStorage = None  # type: ignore
        self.transition = RolloutStorage.Transition()

        # PPO parameters
        self.clip_param = clip_param
        self.num_learning_epochs = num_learning_epochs
        self.num_mini_batches = num_mini_batches
        self.value_loss_coef = value_loss_coef
        self.vq_loss_coef = vq_loss_coef
        self.recon_loss_coef = recon_loss_coef
        self.entropy_coef = entropy_coef
        self.gamma = gamma
        self.lam = lam
        self.max_grad_norm = max_grad_norm
        self.use_clipped_value_loss = use_clipped_value_loss
        self.desired_kl = desired_kl
        self.schedule = schedule
        self.learning_rate = learning_rate
        self.min_learning_rate = float(min_learning_rate)
        if not 0.0 < self.min_learning_rate <= self.learning_rate:
            raise ValueError(
                "min_learning_rate must be positive and no greater than "
                "learning_rate"
            )

        self.normalize_advantage_per_mini_batch = normalize_advantage_per_mini_batch
        self.multi_objective_gradient_projection = bool(
            multi_objective_gradient_projection
        )
        self.multi_objective_leg_terms = tuple(multi_objective_leg_terms)
        self.multi_objective_nonleg_terms = tuple(multi_objective_nonleg_terms)
        self.multi_objective_root_projection = bool(
            multi_objective_root_projection
        )
        self.multi_objective_root_terms = tuple(multi_objective_root_terms)
        self.multi_objective_value_baseline = bool(multi_objective_value_baseline)
        self.objective_value_loss_coef = float(objective_value_loss_coef)
        self._multi_objective_actor_parameters = None
        self.objective_critic = None
        self.objective_optimizer = None
        if self.multi_objective_gradient_projection:
            if not self.multi_objective_leg_terms or not self.multi_objective_nonleg_terms:
                raise ValueError("Multi-objective PPO reward groups must not be empty")

            if set(self.multi_objective_leg_terms) & set(
                self.multi_objective_nonleg_terms
            ):
                raise ValueError("Multi-objective PPO reward groups must be disjoint")

            if self.multi_objective_root_projection:
                if not self.multi_objective_root_terms:
                    raise ValueError(
                        "Root-aware multi-objective PPO requires root reward terms"
                    )

                grouped_terms = (
                    set(self.multi_objective_leg_terms)
                    | set(self.multi_objective_nonleg_terms)
                )
                if grouped_terms & set(self.multi_objective_root_terms):
                    raise ValueError(
                        "Root, leg, and non-leg reward groups must be disjoint"
                    )

            if consolidation_loss_coef > 0.0 or consolidation_freeze_actor_backbone:
                raise ValueError(
                    "Multi-objective PPO cannot be combined with consolidation modes"
                )

            actor = getattr(self.policy, "actor", None)
            if not isinstance(actor, nn.Sequential):
                raise TypeError("Multi-objective PPO currently requires a flat MLP actor")

            self._multi_objective_actor_parameters = tuple(actor.parameters())

            if self.multi_objective_value_baseline:
                if self.objective_value_loss_coef <= 0.0:
                    raise ValueError("Objective value loss coefficient must be positive")

                critic = getattr(self.policy, "critic", None)
                if not isinstance(critic, nn.Sequential) or not isinstance(
                    critic[-1], nn.Linear
                ):
                    raise TypeError(
                        "Objective value baseline currently requires a flat MLP critic"
                    )

                objective_count = 4 if self.multi_objective_root_projection else 3
                self.objective_critic = copy.deepcopy(critic)
                final_layer = critic[-1]
                objective_head = nn.Linear(final_layer.in_features, objective_count)
                with torch.no_grad():
                    objective_head.weight.copy_(
                        final_layer.weight.expand(objective_count, -1)
                        / objective_count
                    )
                    objective_head.bias.copy_(
                        final_layer.bias.expand(objective_count) / objective_count
                    )
                self.objective_critic[-1] = objective_head
                self.objective_critic.to(self.device)
                self.objective_optimizer = optim.Adam(
                    self.objective_critic.parameters(), lr=learning_rate
                )

        elif self.multi_objective_root_projection:
            raise ValueError(
                "Root projection requires multi-objective gradient projection"
            )

        elif self.multi_objective_value_baseline:
            raise ValueError(
                "Objective value baseline requires multi-objective gradient projection"
            )

        self.consolidation_loss_coef = float(consolidation_loss_coef)
        self.consolidation_decay_updates = int(consolidation_decay_updates)
        self.consolidation_update_count = 0
        self.consolidation_action_margin = float(consolidation_action_margin)
        self.consolidation_action_indices = tuple(
            int(index) for index in consolidation_action_indices
        )
        self.consolidation_teacher_observation_key = str(
            consolidation_teacher_observation_key
        ).strip()
        self.consolidation_teacher_weight_observation_key = str(
            consolidation_teacher_weight_observation_key
        ).strip()
        self.consolidation_teacher = None
        self._consolidation_teacher_obs_norm_state = None
        self._consolidation_teacher_obs_mean = None
        self._consolidation_teacher_obs_std = None
        if self.consolidation_loss_coef < 0.0:
            raise ValueError("consolidation_loss_coef must be non-negative")

        if self.consolidation_decay_updates < 0:
            raise ValueError("consolidation_decay_updates must be non-negative")

        if self.consolidation_action_margin < 0.0:
            raise ValueError("consolidation_action_margin must be non-negative")

        teacher_checkpoint = str(consolidation_teacher_checkpoint).strip()
        if bool(teacher_checkpoint) != (self.consolidation_loss_coef > 0.0):
            raise ValueError(
                "consolidation_teacher_checkpoint and a positive "
                "consolidation_loss_coef must be configured together"
            )

        if teacher_checkpoint:
            self._load_consolidation_teacher(Path(teacher_checkpoint))

        if self.consolidation_teacher_observation_key and not teacher_checkpoint:
            raise ValueError(
                "consolidation_teacher_observation_key requires a consolidation teacher"
            )

        if (
            self.consolidation_teacher_weight_observation_key
            and not self.consolidation_teacher_observation_key
        ):
            raise ValueError(
                "consolidation_teacher_weight_observation_key requires paired "
                "clean teacher observations"
            )

        self._frozen_actor_output = None
        self._frozen_actor_weight_anchor = None
        self._frozen_actor_bias_anchor = None
        self._frozen_actor_row_mask = None
        if consolidation_freeze_actor_backbone:
            if teacher_checkpoint:
                raise ValueError(
                    "Frozen actor-backbone consolidation cannot be combined "
                    "with a teacher loss"
                )

            self._configure_frozen_actor_backbone(
                tuple(int(index) for index in consolidation_trainable_action_indices)
            )

    def _configure_frozen_actor_backbone(
        self, trainable_action_indices: tuple[int, ...]
    ) -> None:
        actor = getattr(self.policy, "actor", None)
        if not isinstance(actor, nn.Sequential) or not isinstance(actor[-1], nn.Linear):
            raise TypeError(
                "Frozen actor-backbone consolidation requires an MLP Sequential "
                "with a final Linear layer"
            )

        output = actor[-1]
        if not trainable_action_indices:
            raise ValueError("consolidation_trainable_action_indices must not be empty")

        if len(set(trainable_action_indices)) != len(trainable_action_indices):
            raise ValueError(
                "consolidation_trainable_action_indices must be unique"
            )

        if min(trainable_action_indices) < 0 or max(
            trainable_action_indices
        ) >= output.out_features:
            raise ValueError(
                "consolidation_trainable_action_indices exceed actor action size "
                f"{output.out_features}: {trainable_action_indices}"
            )

        for parameter in actor.parameters():
            parameter.requires_grad_(False)

        output.weight.requires_grad_(True)
        output.bias.requires_grad_(True)
        row_mask = torch.zeros(output.out_features, 1, device=self.device)
        row_mask[list(trainable_action_indices)] = 1.0
        output.weight.register_hook(lambda gradient: gradient * row_mask)
        output.bias.register_hook(lambda gradient: gradient * row_mask[:, 0])
        self._frozen_actor_output = output
        self._frozen_actor_row_mask = row_mask
        print(
            "[INFO] Actor backbone frozen; trainable output rows "
            f"{trainable_action_indices}"
        )

    def capture_frozen_actor_anchor(self) -> None:
        output = self._frozen_actor_output
        if output is None:
            return

        self._frozen_actor_weight_anchor = output.weight.detach().clone()
        self._frozen_actor_bias_anchor = output.bias.detach().clone()

    def _restore_frozen_actor_rows(self) -> None:
        output = self._frozen_actor_output
        if output is None:
            return

        if (
            self._frozen_actor_weight_anchor is None
            or self._frozen_actor_bias_anchor is None
            or self._frozen_actor_row_mask is None
        ):
            raise RuntimeError(
                "Frozen actor anchor was not captured after checkpoint load"
            )

        frozen_rows = self._frozen_actor_row_mask[:, 0] == 0
        with torch.no_grad():
            output.weight[frozen_rows] = self._frozen_actor_weight_anchor[frozen_rows]
            output.bias[frozen_rows] = self._frozen_actor_bias_anchor[frozen_rows]

    def _load_consolidation_teacher(self, checkpoint: Path) -> None:
        checkpoint = checkpoint.expanduser().resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)

        if not self.consolidation_action_indices:
            raise ValueError("consolidation_action_indices must not be empty")

        if len(set(self.consolidation_action_indices)) != len(
            self.consolidation_action_indices
        ):
            raise ValueError("consolidation_action_indices must be unique")

        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        actor_state = payload.get("actor_state_dict")
        if not isinstance(actor_state, dict):
            raise ValueError(
                f"Consolidation teacher has no actor_state_dict: {checkpoint}"
            )

        teacher = copy.deepcopy(self.policy).to(self.device)
        state = teacher.state_dict()
        expected_history_keys = {
            key for key in state if key.startswith("history_encoder.")
        }
        checkpoint_history_keys = {
            key for key in actor_state if key.startswith("history_encoder.")
        }
        missing_history_keys = expected_history_keys.difference(
            checkpoint_history_keys
        )
        if missing_history_keys:
            missing = ", ".join(sorted(missing_history_keys))
            raise ValueError(
                "Consolidation teacher checkpoint is missing history encoder "
                f"parameters: {missing}"
            )

        for key, value in actor_state.items():
            if key == "distribution.std_param" and "std" in state:
                state["std"] = value
            elif key == "distribution.log_std_param" and "std" in state:
                state["std"] = value.exp()
            elif key.startswith("mlp."):
                mapped = "actor." + key.removeprefix("mlp.")
                if mapped in state:
                    state[mapped] = value
            elif key.startswith("history_encoder.") and key in state:
                state[key] = value

        teacher.load_state_dict(state, strict=True)
        teacher.eval()
        teacher.requires_grad_(False)
        action_count = int(teacher.act_inference(
            torch.zeros(1, teacher.num_actor_obs, device=self.device)
        ).shape[-1])
        if min(self.consolidation_action_indices) < 0 or max(
            self.consolidation_action_indices
        ) >= action_count:
            raise ValueError(
                "consolidation_action_indices exceed teacher action size "
                f"{action_count}: {self.consolidation_action_indices}"
            )

        teacher_norm = payload.get("obs_norm_state_dict")
        if not isinstance(teacher_norm, dict):
            raise ValueError(
                f"Consolidation teacher has no obs_norm_state_dict: {checkpoint}"
            )

        self.consolidation_teacher = teacher
        self._consolidation_teacher_obs_norm_state = teacher_norm
        self._consolidation_teacher_obs_mean = teacher_norm["_mean"].to(
            self.device
        )
        self._consolidation_teacher_obs_std = teacher_norm["_std"].to(self.device)
        print(
            "[INFO] Loaded frozen consolidation teacher "
            f"{checkpoint} for action indices {self.consolidation_action_indices}"
        )

    def validate_consolidation_observation_normalizer(self, state: dict) -> None:
        teacher_state = self._consolidation_teacher_obs_norm_state
        if teacher_state is None:
            return

        if state.keys() != teacher_state.keys():
            raise ValueError(
                "Student and consolidation teacher observation normalizers have "
                "different state keys"
            )

        for key in state:
            student_value = state[key].detach().cpu()
            teacher_value = teacher_state[key].detach().cpu()
            if not torch.equal(student_value, teacher_value):
                raise ValueError(
                    "Student and consolidation teacher observation normalizers "
                    f"differ at {key}"
                )

    def _consolidation_teacher_action(
        self,
        observations: torch.Tensor,
        clean_teacher_observations: torch.Tensor | None,
    ) -> torch.Tensor | None:
        if self.consolidation_teacher is None:
            return None

        if self.consolidation_teacher_observation_key:
            if clean_teacher_observations is None:
                raise ValueError(
                    "Paired consolidation requires clean teacher observations"
                )

            mean = self._consolidation_teacher_obs_mean
            std = self._consolidation_teacher_obs_std
            if mean is None or std is None:
                raise RuntimeError("Consolidation teacher normalizer is not loaded")

            teacher_observations = (
                clean_teacher_observations - mean
            ) / (std + 1.0e-2)
        else:
            teacher_observations = observations

        with torch.no_grad():
            return self.consolidation_teacher.act_inference(teacher_observations)

    def _consolidation_loss(
        self,
        action_mean: torch.Tensor,
        teacher_action: torch.Tensor | None,
        teacher_weight: torch.Tensor | None,
    ) -> torch.Tensor:
        if teacher_action is None:
            return torch.zeros((), device=self.device)

        indices = self.consolidation_action_indices
        error = torch.abs(action_mean[:, indices] - teacher_action[:, indices])
        excess = torch.clamp_min(error - self.consolidation_action_margin, 0.0)
        loss_per_sample = torch.mean(torch.square(excess), dim=-1)
        if teacher_weight is None:
            return torch.mean(loss_per_sample)

        if teacher_weight.ndim != 2 or teacher_weight.shape != (
            action_mean.shape[0],
            1,
        ):
            raise ValueError(
                "consolidation teacher weights must have shape [batch, 1], got "
                f"{tuple(teacher_weight.shape)}"
            )

        weight = teacher_weight[:, 0]
        if torch.any(weight <= 0.0):
            raise ValueError("consolidation teacher weights must be positive")

        return torch.sum(loss_per_sample * weight) / torch.sum(weight)

    def init_storage(
        self, training_type, num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, actions_shape
    ):
        # create memory for RND as well :)
        if self.rnd:
            rnd_state_shape = [self.rnd.num_states]
        else:
            rnd_state_shape = None
        # create rollout storage
        self.storage = RolloutStorage(
            training_type,
            num_envs,
            num_transitions_per_env,
            actor_obs_shape,
            critic_obs_shape,
            actions_shape,
            rnd_state_shape,
            device=self.device,
            objective_count=(
                4
                if self.multi_objective_root_projection
                else 3 if self.multi_objective_gradient_projection else 0
            ),
            paired_consolidation=self.consolidation_teacher is not None,
            paired_consolidation_weights=bool(
                self.consolidation_teacher_weight_observation_key
            ),
        )

    def act(
        self,
        obs,
        critic_obs,
        clean_teacher_obs=None,
        consolidation_teacher_weight=None,
    ):
        if self.policy.is_recurrent:
            self.transition.hidden_states = self.policy.get_hidden_states()
        # compute the actions and values
        self.transition.actions = self.policy.act(obs).detach()
        self.transition.values = self.policy.evaluate(critic_obs).detach()
        if self.objective_critic is not None:
            self.transition.objective_values = self.objective_critic(critic_obs).detach()
        self.transition.actions_log_prob = self.policy.get_actions_log_prob(self.transition.actions).detach()
        self.transition.action_mean = self.policy.action_mean.detach()
        self.transition.action_sigma = self.policy.action_std.detach()
        self._require_finite("sampled actions", self.transition.actions)
        teacher_action = self._consolidation_teacher_action(
            obs, clean_teacher_obs
        )
        if teacher_action is not None:
            self.transition.consolidation_teacher_actions = teacher_action.detach()
            if self.consolidation_teacher_weight_observation_key:
                if consolidation_teacher_weight is None:
                    raise ValueError(
                        "Paired consolidation weights are configured but missing"
                    )

                self.transition.consolidation_teacher_weights = (
                    consolidation_teacher_weight.detach()
                )

        # need to record obs and critic_obs before env.step()
        self.transition.observations = obs
        self.transition.privileged_observations = critic_obs
        return self.transition.actions

    def process_env_step(self, rewards, dones, infos):
        self._require_finite("environment rewards", rewards)
        # Record the rewards and dones
        # Note: we clone here because later on we bootstrap the rewards based on timeouts
        self.transition.rewards = rewards.clone()
        self.transition.dones = dones
        if self.multi_objective_gradient_projection:
            objective_rewards = infos.get("gmt_objective_rewards")
            objective_count = 4 if self.multi_objective_root_projection else 3
            expected_shape = (rewards.shape[0], objective_count)
            if not isinstance(objective_rewards, torch.Tensor):
                raise ValueError("Multi-objective PPO requires gmt_objective_rewards")

            if tuple(objective_rewards.shape) != expected_shape:
                raise ValueError(
                    "gmt_objective_rewards shape mismatch: "
                    f"expected {expected_shape}, got {tuple(objective_rewards.shape)}"
                )

            self.transition.objective_rewards = objective_rewards.to(self.device).clone()

        # Compute the intrinsic rewards and add to extrinsic rewards
        if self.rnd:
            # Obtain curiosity gates / observations from infos
            rnd_state = infos["observations"]["rnd_state"]
            # Compute the intrinsic rewards
            # note: rnd_state is the gated_state after normalization if normalization is used
            self.intrinsic_rewards, rnd_state = self.rnd.get_intrinsic_reward(rnd_state)
            # Add intrinsic rewards to extrinsic rewards
            self.transition.rewards += self.intrinsic_rewards
            # Record the curiosity gates
            self.transition.rnd_state = rnd_state.clone()

        # Bootstrapping on time outs
        if "time_outs" in infos:
            time_outs = infos["time_outs"].unsqueeze(1).to(self.device)
            self.transition.rewards += self.gamma * torch.squeeze(
                self.transition.values * time_outs, 1
            )
            if self.objective_critic is not None:
                self.transition.objective_rewards += (
                    self.gamma * self.transition.objective_values * time_outs
                )

        self._require_finite("stored rewards", self.transition.rewards)
        self._require_finite(
            "stored objective rewards", self.transition.objective_rewards
        )

        # record the transition
        self.storage.add_transitions(self.transition)
        self.transition.clear()
        self.policy.reset(dones)

    def compute_returns(self, last_critic_obs):
        # compute value for the last step
        last_values = self.policy.evaluate(last_critic_obs).detach()
        self._require_finite("bootstrap values", last_values)
        self.storage.compute_returns(
            last_values, self.gamma, self.lam, normalize_advantage=not self.normalize_advantage_per_mini_batch
        )
        if self.multi_objective_gradient_projection:
            if self.objective_critic is None:
                self.storage.compute_objective_advantages(self.gamma, self.lam)
            else:
                last_objective_values = self.objective_critic(
                    last_critic_obs
                ).detach()
                self.storage.compute_objective_returns(
                    last_objective_values, self.gamma, self.lam
                )

        self._require_finite("returns", self.storage.returns)
        self._require_finite("advantages", self.storage.advantages)
        self._require_finite("objective returns", self.storage.objective_returns)
        self._require_finite(
            "objective advantages", self.storage.objective_advantages
        )

    def _mgda_pair(
        self,
        first_loss: torch.Tensor,
        second_loss: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Blend two losses using the closed-form two-task MGDA solution."""
        actor_parameters = self._multi_objective_actor_parameters
        if actor_parameters is None:
            raise RuntimeError("Multi-objective actor parameters are not configured")

        first_gradients = torch.autograd.grad(
            first_loss, actor_parameters, retain_graph=True
        )
        second_gradients = torch.autograd.grad(
            second_loss, actor_parameters, retain_graph=True
        )
        first_norm = sum(
            torch.sum(gradient.square()) for gradient in first_gradients
        )
        second_norm = sum(
            torch.sum(gradient.square()) for gradient in second_gradients
        )
        dot = sum(
            torch.sum(first * second)
            for first, second in zip(
                first_gradients, second_gradients, strict=True
            )
        )
        denominator = first_norm + second_norm - 2.0 * dot
        if denominator.detach().item() <= 1.0e-12:
            first_weight = torch.tensor(0.5, device=self.device)
        else:
            first_weight = torch.clamp(
                (second_norm - dot) / denominator, 0.0, 1.0
            )

        blended_loss = (
            first_weight.detach() * first_loss
            + (1.0 - first_weight.detach()) * second_loss
        )
        conflict = (dot.detach() < 0.0).to(dtype=torch.float)
        return blended_loss, first_weight.detach(), conflict

    def _multi_objective_surrogate_loss(
        self,
        ratio: torch.Tensor,
        objective_advantages: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Return hierarchical MGDA loss components and diagnostics."""
        objective_count = 4 if self.multi_objective_root_projection else 3
        if objective_advantages.shape[-1] != objective_count:
            raise ValueError(
                "Multi-objective advantage channel count mismatch: "
                f"expected {objective_count}, got {objective_advantages.shape[-1]}"
            )

        losses = []
        squeezed_ratio = torch.squeeze(ratio)
        clipped_ratio = torch.clamp(
            squeezed_ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
        )
        for objective_idx in range(objective_count):
            advantage = objective_advantages[:, objective_idx]
            surrogate = -advantage * squeezed_ratio
            surrogate_clipped = -advantage * clipped_ratio
            losses.append(torch.max(surrogate, surrogate_clipped).mean())

        tracking_loss, leg_weight, leg_conflict = self._mgda_pair(
            losses[0], losses[1]
        )
        root_weight = torch.zeros((), device=self.device)
        root_conflict = torch.zeros((), device=self.device)
        if self.multi_objective_root_projection:
            controlled_loss, tracking_weight, root_conflict = self._mgda_pair(
                tracking_loss, losses[2]
            )
            root_weight = 1.0 - tracking_weight
            shared_loss = losses[3]
        else:
            controlled_loss = tracking_loss
            shared_loss = losses[2]

        return (
            controlled_loss,
            shared_loss,
            leg_weight,
            leg_conflict,
            root_weight,
            root_conflict,
        )

    def update(self):  # noqa: C901
        if self.consolidation_decay_updates > 0:
            consolidation_coef = self.consolidation_loss_coef * max(
                0.0,
                1.0
                - self.consolidation_update_count
                / self.consolidation_decay_updates,
            )
        else:
            consolidation_coef = self.consolidation_loss_coef

        raw_actions = self.storage.actions
        pre_tanh_mean = self.storage.mu
        pre_tanh_std = self.storage.sigma
        executed_actions = raw_actions
        action_clip = getattr(self, "action_clip", None)
        if action_clip is not None:
            executed_actions = torch.clamp(raw_actions, -action_clip, action_clip)

        if action_clip is not None:
            saturation_threshold = 0.95 * float(action_clip)
        elif bool(getattr(self.policy, "squash_actions", False)):
            saturation_threshold = 0.95
        else:
            saturation_threshold = None

        executed_delta = executed_actions[1:] - executed_actions[:-1]
        reset_before_action = self.storage.dones[:-1].bool()
        executed_delta = torch.where(
            reset_before_action, executed_actions[1:], executed_delta
        )
        action_statistics = {
            "pre_tanh_mean_abs_max": torch.max(
                torch.abs(pre_tanh_mean)
            ).item(),
            "pre_tanh_mean_abs_p99": torch.quantile(
                torch.abs(pre_tanh_mean), 0.99
            ).item(),
            "pre_tanh_std_max": torch.max(pre_tanh_std).item(),
            "raw_action_abs_max": torch.max(torch.abs(raw_actions)).item(),
            "raw_action_abs_p99": torch.quantile(torch.abs(raw_actions), 0.99).item(),
            "action_saturation_fraction": (
                0.0
                if saturation_threshold is None
                else torch.mean(
                    (torch.abs(executed_actions) > saturation_threshold).float()
                ).item()
            ),
            "executed_action_abs_max": torch.max(torch.abs(executed_actions)).item(),
            "executed_action_abs_p99": torch.quantile(
                torch.abs(executed_actions), 0.99
            ).item(),
            "executed_action_delta_abs_max": torch.max(
                torch.abs(executed_delta)
            ).item(),
            "executed_action_delta_abs_p99": torch.quantile(
                torch.abs(executed_delta), 0.99
            ).item(),
        }
        raw_by_joint = torch.abs(raw_actions).reshape(-1, raw_actions.shape[-1])
        mean_by_joint = torch.abs(pre_tanh_mean).reshape(
            -1, pre_tanh_mean.shape[-1]
        )
        std_by_joint = pre_tanh_std.reshape(-1, pre_tanh_std.shape[-1])
        raw_p99_by_joint = torch.quantile(raw_by_joint, 0.99, dim=0)
        mean_p99_by_joint = torch.quantile(mean_by_joint, 0.99, dim=0)
        std_mean_by_joint = std_by_joint.mean(dim=0)
        for index in range(raw_actions.shape[-1]):
            suffix = f"joint_{index:02d}"
            action_statistics[f"raw_action_abs_p99/{suffix}"] = (
                raw_p99_by_joint[index].item()
            )
            action_statistics[f"policy_mean_abs_p99/{suffix}"] = (
                mean_p99_by_joint[index].item()
            )
            action_statistics[f"policy_std/{suffix}"] = (
                std_mean_by_joint[index].item()
            )

        mean_value_loss = 0
        mean_surrogate_loss = 0
        mean_entropy = 0
        mean_vq_loss = 0
        mean_recon_loss = 0
        mean_consolidation_loss = 0
        mean_mgda_leg_weight = 0
        mean_objective_gradient_conflict = 0
        mean_mgda_root_weight = 0
        mean_root_gradient_conflict = 0
        mean_objective_value_loss = 0
        # -- RND loss
        if self.rnd:
            mean_rnd_loss = 0
        else:
            mean_rnd_loss = None
        # -- Symmetry loss
        if self.symmetry:
            mean_symmetry_loss = 0
        else:
            mean_symmetry_loss = None

        # generator for mini batches
        if self.policy.is_recurrent:
            generator = self.storage.recurrent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        else:
            generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)

        # iterate over batches
        for batch in generator:
            (
                obs_batch,
                critic_obs_batch,
                actions_batch,
                target_values_batch,
                advantages_batch,
                returns_batch,
                old_actions_log_prob_batch,
                old_mu_batch,
                old_sigma_batch,
                hid_states_batch,
                masks_batch,
                rnd_state_batch,
                *optional_batches,
            ) = batch
            objective_batch_count = (
                3 if self.multi_objective_gradient_projection else 0
            )
            expected_optional_count = objective_batch_count + (
                1 if self.consolidation_teacher is not None else 0
            ) + (
                1 if self.consolidation_teacher_weight_observation_key else 0
            )
            if len(optional_batches) != expected_optional_count:
                raise RuntimeError(
                    "PPO rollout optional batch contract mismatch: "
                    f"expected {expected_optional_count}, got {len(optional_batches)}"
                )

            objective_advantages_batch = (
                optional_batches[0] if objective_batch_count else None
            )
            objective_values_batch = (
                optional_batches[1] if objective_batch_count else None
            )
            objective_returns_batch = (
                optional_batches[2] if objective_batch_count else None
            )
            teacher_action_batch = (
                optional_batches[objective_batch_count]
                if self.consolidation_teacher is not None
                else None
            )
            teacher_weight_batch = (
                optional_batches[
                    objective_batch_count
                    + (1 if self.consolidation_teacher is not None else 0)
                ]
                if self.consolidation_teacher_weight_observation_key
                else None
            )
            if self.multi_objective_gradient_projection != (
                objective_advantages_batch is not None
            ):
                raise RuntimeError("Multi-objective rollout batch contract mismatch")

            # number of augmentations per sample
            # we start with 1 and increase it if we use symmetry augmentation
            num_aug = 1
            # original batch size
            original_batch_size = obs_batch.shape[0]

            # check if we should normalize advantages per mini batch
            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    advantages_batch = (advantages_batch - advantages_batch.mean()) / (advantages_batch.std() + 1e-8)

            # Perform symmetric augmentation
            if self.symmetry and self.symmetry["use_data_augmentation"]:
                # augmentation using symmetry
                data_augmentation_func = self.symmetry["data_augmentation_func"]
                # returned shape: [batch_size * num_aug, ...]
                obs_batch, actions_batch = data_augmentation_func(
                    obs=obs_batch, actions=actions_batch, env=self.symmetry["_env"], obs_type="policy"
                )
                critic_obs_batch, _ = data_augmentation_func(
                    obs=critic_obs_batch, actions=None, env=self.symmetry["_env"], obs_type="critic"
                )
                # compute number of augmentations per sample
                num_aug = int(obs_batch.shape[0] / original_batch_size)
                # repeat the rest of the batch
                # -- actor
                old_actions_log_prob_batch = old_actions_log_prob_batch.repeat(num_aug, 1)
                # -- critic
                target_values_batch = target_values_batch.repeat(num_aug, 1)
                advantages_batch = advantages_batch.repeat(num_aug, 1)
                returns_batch = returns_batch.repeat(num_aug, 1)
                if objective_advantages_batch is not None:
                    objective_advantages_batch = objective_advantages_batch.repeat(
                        num_aug, 1
                    )
                    objective_values_batch = objective_values_batch.repeat(num_aug, 1)
                    objective_returns_batch = objective_returns_batch.repeat(num_aug, 1)

            # Recompute actions log prob and entropy for current batch of transitions
            # Note: we need to do this because we updated the policy with the new parameters
            # -- actor
            self.policy.act(obs_batch, masks=masks_batch, hidden_states=hid_states_batch[0])
            actions_log_prob_batch = self.policy.get_actions_log_prob(actions_batch)
            # -- critic
            value_batch = self.policy.evaluate(critic_obs_batch, masks=masks_batch, hidden_states=hid_states_batch[1])
            if self.objective_critic is None:
                objective_value_batch = None
            else:
                objective_value_batch = self.objective_critic(critic_obs_batch)
            # -- entropy
            # we only keep the entropy of the first augmentation (the original one)
            mu_batch = self.policy.action_mean[:original_batch_size]
            sigma_batch = self.policy.action_std[:original_batch_size]
            entropy_batch = self.policy.entropy[:original_batch_size]
            consolidation_loss = self._consolidation_loss(
                mu_batch, teacher_action_batch, teacher_weight_batch
            )

            # KL
            if self.desired_kl is not None and self.schedule == "adaptive":
                with torch.inference_mode():
                    kl = torch.sum(
                        torch.log(sigma_batch / old_sigma_batch + 1.0e-5)
                        + (torch.square(old_sigma_batch) + torch.square(old_mu_batch - mu_batch))
                        / (2.0 * torch.square(sigma_batch))
                        - 0.5,
                        axis=-1,
                    )
                    kl_mean = torch.mean(kl)

                    # Reduce the KL divergence across all GPUs
                    if self.is_multi_gpu:
                        torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
                        kl_mean /= self.gpu_world_size

                    # Update the learning rate
                    # Perform this adaptation only on the main process
                    # TODO: Is this needed? If KL-divergence is the "same" across all GPUs,
                    #       then the learning rate should be the same across all GPUs.
                    if self.gpu_global_rank == 0:
                        if kl_mean > self.desired_kl * 2.0:
                            self.learning_rate = max(
                                self.min_learning_rate,
                                self.learning_rate / 1.5,
                            )
                        elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                            self.learning_rate = min(1e-2, self.learning_rate * 1.5)

                    # Update the learning rate for all GPUs
                    if self.is_multi_gpu:
                        lr_tensor = torch.tensor(self.learning_rate, device=self.device)
                        torch.distributed.broadcast(lr_tensor, src=0)
                        self.learning_rate = lr_tensor.item()

                    # Update the learning rate for all parameter groups
                    for param_group in self.optimizer.param_groups:
                        param_group["lr"] = self.learning_rate
                    if self.objective_optimizer is not None:
                        for param_group in self.objective_optimizer.param_groups:
                            param_group["lr"] = self.learning_rate

            # Surrogate loss
            ratio = torch.exp(actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch))
            if objective_advantages_batch is None:
                surrogate = -torch.squeeze(advantages_batch) * ratio
                surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(
                    ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
                )
                surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()
                mgda_leg_weight = torch.zeros((), device=self.device)
                objective_gradient_conflict = torch.zeros((), device=self.device)
                mgda_root_weight = torch.zeros((), device=self.device)
                root_gradient_conflict = torch.zeros((), device=self.device)
            else:
                (
                    controlled_loss,
                    shared_loss,
                    mgda_leg_weight,
                    objective_gradient_conflict,
                    mgda_root_weight,
                    root_gradient_conflict,
                ) = self._multi_objective_surrogate_loss(
                    ratio, objective_advantages_batch
                )
                surrogate_loss = 0.5 * (controlled_loss + shared_loss)

            # Value function loss
            if self.use_clipped_value_loss:
                value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(
                    -self.clip_param, self.clip_param
                )
                value_losses = (value_batch - returns_batch).pow(2)
                value_losses_clipped = (value_clipped - returns_batch).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (returns_batch - value_batch).pow(2).mean()

            if objective_value_batch is None:
                objective_value_loss = torch.zeros((), device=self.device)
            elif objective_values_batch is None or objective_returns_batch is None:
                raise RuntimeError("Objective critic targets are missing")
            elif self.use_clipped_value_loss:
                objective_value_clipped = objective_values_batch + (
                    objective_value_batch - objective_values_batch
                ).clamp(-self.clip_param, self.clip_param)
                objective_value_losses = (
                    objective_value_batch - objective_returns_batch
                ).pow(2)
                objective_value_losses_clipped = (
                    objective_value_clipped - objective_returns_batch
                ).pow(2)
                objective_value_loss = torch.max(
                    objective_value_losses, objective_value_losses_clipped
                ).mean()
            else:
                objective_value_loss = (
                    objective_returns_batch - objective_value_batch
                ).pow(2).mean()

            vq_loss = getattr(getattr(self.policy, "actor", None), "vq_loss", None)
            if vq_loss is None:
                vq_loss = torch.tensor(0.0, device=self.device)
            elif not torch.is_tensor(vq_loss):
                vq_loss = torch.tensor(float(vq_loss), device=self.device)

            recon_loss = getattr(getattr(self.policy, "actor", None), "recon_loss", None)
            if recon_loss is None:
                recon_loss = torch.tensor(0.0, device=self.device)
            elif not torch.is_tensor(recon_loss):
                recon_loss = torch.tensor(float(recon_loss), device=self.device)

            loss = (
                surrogate_loss
                + self.value_loss_coef * value_loss
                - self.entropy_coef * entropy_batch.mean()
                + self.vq_loss_coef * vq_loss
                + self.recon_loss_coef * recon_loss
                + consolidation_coef * consolidation_loss
                + self.objective_value_loss_coef * objective_value_loss
            )

            # Symmetry loss
            if self.symmetry:
                # obtain the symmetric actions
                # if we did augmentation before then we don't need to augment again
                if not self.symmetry["use_data_augmentation"]:
                    data_augmentation_func = self.symmetry["data_augmentation_func"]
                    obs_batch, _ = data_augmentation_func(
                        obs=obs_batch, actions=None, env=self.symmetry["_env"], obs_type="policy"
                    )
                    # compute number of augmentations per sample
                    num_aug = int(obs_batch.shape[0] / original_batch_size)

                # actions predicted by the actor for symmetrically-augmented observations
                mean_actions_batch = self.policy.act_inference(obs_batch.detach().clone())

                # compute the symmetrically augmented actions
                # note: we are assuming the first augmentation is the original one.
                #   We do not use the action_batch from earlier since that action was sampled from the distribution.
                #   However, the symmetry loss is computed using the mean of the distribution.
                action_mean_orig = mean_actions_batch[:original_batch_size]
                _, actions_mean_symm_batch = data_augmentation_func(
                    obs=None, actions=action_mean_orig, env=self.symmetry["_env"], obs_type="policy"
                )

                # compute the loss (we skip the first augmentation as it is the original one)
                mse_loss = torch.nn.MSELoss()
                symmetry_loss = mse_loss(
                    mean_actions_batch[original_batch_size:], actions_mean_symm_batch.detach()[original_batch_size:]
                )
                # add the loss to the total loss
                if self.symmetry["use_mirror_loss"]:
                    loss += self.symmetry["mirror_loss_coeff"] * symmetry_loss
                else:
                    symmetry_loss = symmetry_loss.detach()

            # Random Network Distillation loss
            if self.rnd:
                # predict the embedding and the target
                predicted_embedding = self.rnd.predictor(rnd_state_batch)
                target_embedding = self.rnd.target(rnd_state_batch).detach()
                # compute the loss as the mean squared error
                mseloss = torch.nn.MSELoss()
                rnd_loss = mseloss(predicted_embedding, target_embedding)

            self._require_finite("total loss", loss)
            if self.rnd:
                self._require_finite("RND loss", rnd_loss)

            # Compute the gradients
            # -- For PPO
            self.optimizer.zero_grad()
            if self.objective_optimizer is not None:
                self.objective_optimizer.zero_grad()
            loss.backward()
            # -- For RND
            if self.rnd:
                self.rnd_optimizer.zero_grad()  # type: ignore
                rnd_loss.backward()

            # Collect gradients from all GPUs
            if self.is_multi_gpu:
                self.reduce_parameters()

            # Apply the gradients
            # -- For PPO
            gradient_norm = nn.utils.clip_grad_norm_(
                self.policy.parameters(), self.max_grad_norm
            )
            self._require_finite("gradient norm", gradient_norm)
            if self.objective_critic is not None:
                objective_gradient_norm = nn.utils.clip_grad_norm_(
                    self.objective_critic.parameters(), self.max_grad_norm
                )
                self._require_finite(
                    "objective gradient norm", objective_gradient_norm
                )

            if self.rnd_optimizer is not None:
                rnd_gradient_norm = nn.utils.clip_grad_norm_(
                    self.rnd.predictor.parameters(), self.max_grad_norm
                )
                self._require_finite("RND gradient norm", rnd_gradient_norm)

            self.optimizer.step()
            if self.objective_optimizer is not None:
                self.objective_optimizer.step()
            self._restore_frozen_actor_rows()
            project_noise_std = getattr(self.policy, "project_noise_std_", None)
            if project_noise_std is not None:
                project_noise_std()

            # -- For RND
            if self.rnd_optimizer:
                self.rnd_optimizer.step()

            # Store the losses
            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy += entropy_batch.mean().item()
            mean_vq_loss += vq_loss.item()
            mean_recon_loss += recon_loss.item()
            mean_consolidation_loss += consolidation_loss.item()
            mean_mgda_leg_weight += mgda_leg_weight.item()
            mean_objective_gradient_conflict += objective_gradient_conflict.item()
            mean_mgda_root_weight += mgda_root_weight.item()
            mean_root_gradient_conflict += root_gradient_conflict.item()
            mean_objective_value_loss += objective_value_loss.item()
            # -- RND loss
            if mean_rnd_loss is not None:
                mean_rnd_loss += rnd_loss.item()
            # -- Symmetry loss
            if mean_symmetry_loss is not None:
                mean_symmetry_loss += symmetry_loss.item()

        # -- For PPO
        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        mean_entropy /= num_updates
        mean_vq_loss /= num_updates
        mean_recon_loss /= num_updates
        mean_consolidation_loss /= num_updates
        mean_mgda_leg_weight /= num_updates
        mean_objective_gradient_conflict /= num_updates
        mean_mgda_root_weight /= num_updates
        mean_root_gradient_conflict /= num_updates
        mean_objective_value_loss /= num_updates
        # -- For RND
        if mean_rnd_loss is not None:
            mean_rnd_loss /= num_updates
        # -- For Symmetry
        if mean_symmetry_loss is not None:
            mean_symmetry_loss /= num_updates
        # -- Clear the storage
        self.storage.clear()

        # construct the loss dictionary
        loss_dict = {
            "value_function": mean_value_loss,
            "surrogate": mean_surrogate_loss,
            "entropy": mean_entropy,
            "vq": mean_vq_loss,
            "recon": mean_recon_loss,
            "consolidation": mean_consolidation_loss,
            "consolidation_coef": consolidation_coef,
            "mgda_leg_weight": mean_mgda_leg_weight,
            "objective_gradient_conflict": mean_objective_gradient_conflict,
            "mgda_root_weight": mean_mgda_root_weight,
            "root_gradient_conflict": mean_root_gradient_conflict,
            "objective_value": mean_objective_value_loss,
        }
        loss_dict.update(action_statistics)
        if self.rnd:
            loss_dict["rnd"] = mean_rnd_loss
        if self.symmetry:
            loss_dict["symmetry"] = mean_symmetry_loss

        self.consolidation_update_count += 1
        return loss_dict

    """
    Helper functions
    """

    def broadcast_parameters(self):
        """Broadcast model parameters to all GPUs."""
        # obtain the model parameters on current GPU
        model_params = [self.policy.state_dict()]
        if self.objective_critic is not None:
            model_params.append(self.objective_critic.state_dict())
        if self.rnd:
            model_params.append(self.rnd.predictor.state_dict())
        # broadcast the model parameters
        torch.distributed.broadcast_object_list(model_params, src=0)
        # load the model parameters on all GPUs from source GPU
        self.policy.load_state_dict(model_params[0])
        state_index = 1
        if self.objective_critic is not None:
            self.objective_critic.load_state_dict(model_params[state_index])
            state_index += 1
        if self.rnd:
            self.rnd.predictor.load_state_dict(model_params[state_index])

    def get_auxiliary_checkpoint_state(self) -> dict | None:
        """Serialize training-only objective critic state when configured."""
        has_objective = (
            self.objective_critic is not None
            and self.objective_optimizer is not None
        )
        if not has_objective and self.consolidation_decay_updates <= 0:
            return None

        state = {"consolidation_update_count": self.consolidation_update_count}
        if has_objective:
            state.update({
                "objective_critic": self.objective_critic.state_dict(),
                "objective_optimizer": self.objective_optimizer.state_dict(),
            })

        return state

    def load_auxiliary_checkpoint_state(
        self, state: dict | None, load_optimizer: bool = True
    ) -> None:
        """Restore objective critic state or keep its scalar-value partition."""
        if state is None:
            if self.objective_critic is not None:
                print(
                    "[INFO] Initializing objective critic from an exact partition "
                    "of the scalar critic."
                )

            return

        self.consolidation_update_count = int(
            state.get("consolidation_update_count", 0)
        )
        if self.objective_critic is not None and self.objective_optimizer is not None:
            self.objective_critic.load_state_dict(state["objective_critic"])
            if load_optimizer:
                self.objective_optimizer.load_state_dict(
                    state["objective_optimizer"]
                )

    def get_policy(self):
        """Return the policy module."""
        return self.policy

    def save(self) -> dict:
        """Serialize algorithm state for checkpointing (v5 format)."""
        sd = self.policy.state_dict()
        actor_sd, critic_sd = {}, {}
        for k, v in sd.items():
            if k == "std":
                actor_sd["distribution.std_param"] = v
            elif k.startswith("actor."):
                actor_sd["mlp." + k[len("actor."):]] = v
            elif k.startswith("history_encoder."):
                actor_sd[k] = v
            elif k.startswith("critic."):
                critic_sd["mlp." + k[len("critic."):]] = v
        checkpoint = {
            "actor_state_dict": actor_sd,
            "critic_state_dict": critic_sd,
            "optimizer_state_dict": self.optimizer.state_dict(),
        }
        auxiliary_state = self.get_auxiliary_checkpoint_state()
        if auxiliary_state is not None:
            checkpoint["algorithm_aux_state_dict"] = auxiliary_state

        return checkpoint

    def load(self, loaded_dict: dict, load_cfg: dict | None = None, strict: bool = True) -> bool:
        """Load algorithm state from a checkpoint dict (v5 format).

        Returns True if training should be considered resumed (i.e. all parts loaded).
        """
        load_cfg = load_cfg or {}
        load_actor = load_cfg.get("actor", True)
        load_critic = load_cfg.get("critic", load_actor)
        load_optimizer = load_cfg.get(
            "optimizer", load_actor and load_critic
        )

        sd = self.policy.state_dict()

        if load_actor and "actor_state_dict" in loaded_dict:
            actor_sd = loaded_dict["actor_state_dict"]
            if hasattr(self.policy, "history_encoder"):
                expected_history_keys = {
                    key for key in sd if key.startswith("history_encoder.")
                }
                missing_history_keys = expected_history_keys.difference(actor_sd)
                if missing_history_keys:
                    missing = ", ".join(sorted(missing_history_keys))
                    raise ValueError(
                        "History policy checkpoint is missing trained encoder parameters: "
                        f"{missing}"
                    )

            for k, v in actor_sd.items():
                if k == "distribution.std_param" and "std" in sd:
                    sd["std"] = v
                elif k.startswith("mlp."):
                    mapped = "actor." + k[len("mlp."):]
                    if mapped in sd:
                        sd[mapped] = v
                elif k.startswith("history_encoder.") and k in sd:
                    sd[k] = v
                elif k.startswith("distribution.log_std_param") and "std" in sd:
                    sd["std"] = v.exp()

        if load_critic and "critic_state_dict" in loaded_dict:
            critic_sd = loaded_dict["critic_state_dict"]
            for k, v in critic_sd.items():
                if k.startswith("mlp."):
                    mapped = "critic." + k[len("mlp."):]
                    if mapped in sd:
                        sd[mapped] = v

        self.policy.load_state_dict(sd, strict=strict)
        if load_actor and load_critic and load_optimizer:
            optimizer_state = loaded_dict.get("optimizer_state_dict")
            if optimizer_state is None:
                raise ValueError("Full PPO resume requires optimizer_state_dict")

            self.optimizer.load_state_dict(optimizer_state)
            restored_learning_rates = {
                float(group["lr"]) for group in self.optimizer.param_groups
            }
            if len(restored_learning_rates) != 1:
                raise ValueError(
                    "PPO resume requires one consistent optimizer learning rate, "
                    f"got {sorted(restored_learning_rates)}"
                )

            self.learning_rate = restored_learning_rates.pop()
            if not math.isfinite(self.learning_rate) or self.learning_rate <= 0.0:
                raise ValueError(
                    "PPO resume requires a finite positive optimizer learning "
                    f"rate, got {self.learning_rate}"
                )

            if self.learning_rate < self.min_learning_rate:
                restored_learning_rate = self.learning_rate
                self.learning_rate = self.min_learning_rate
                for param_group in self.optimizer.param_groups:
                    param_group["lr"] = self.learning_rate

                print(
                    "[INFO] Raised resumed adaptive learning rate from "
                    f"{restored_learning_rate:.4g} to configured floor "
                    f"{self.learning_rate:.4g}."
                )

        self.load_auxiliary_checkpoint_state(
            loaded_dict.get("algorithm_aux_state_dict"),
            load_optimizer=load_optimizer,
        )

        return load_actor and load_critic

    def reduce_parameters(self):
        """Collect gradients from all GPUs and average them.

        This function is called after the backward pass to synchronize the gradients across all GPUs.
        """
        # Create a tensor to store the gradients
        grads = [param.grad.view(-1) for param in self.policy.parameters() if param.grad is not None]
        if self.objective_critic is not None:
            grads += [
                param.grad.view(-1)
                for param in self.objective_critic.parameters()
                if param.grad is not None
            ]
        if self.rnd:
            grads += [param.grad.view(-1) for param in self.rnd.parameters() if param.grad is not None]
        all_grads = torch.cat(grads)

        # Average the gradients across all GPUs
        torch.distributed.all_reduce(all_grads, op=torch.distributed.ReduceOp.SUM)
        all_grads /= self.gpu_world_size

        # Get all parameters
        all_params = self.policy.parameters()
        if self.objective_critic is not None:
            all_params = chain(all_params, self.objective_critic.parameters())
        if self.rnd:
            all_params = chain(all_params, self.rnd.parameters())

        # Update the gradients for all parameters with the reduced gradients
        offset = 0
        for param in all_params:
            if param.grad is not None:
                numel = param.numel()
                # copy data back from shared buffer
                param.grad.data.copy_(all_grads[offset : offset + numel].view_as(param.grad.data))
                # update the offset for the next parameter
                offset += numel
