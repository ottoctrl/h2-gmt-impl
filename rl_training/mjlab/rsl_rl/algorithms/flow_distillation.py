"""On-policy multi-expert DAgger with a flow-matching GMT student."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn

from rsl_rl.storage import RolloutStorage


class _FrozenFlatTeacher(nn.Module):
    """Exact flat-stack actor and observation normalizer from one checkpoint."""

    def __init__(self, checkpoint: Path, device: str) -> None:
        super().__init__()
        payload = torch.load(
            checkpoint, map_location=device, weights_only=False
        )
        actor_state = payload.get("actor_state_dict")
        normalizer_state = payload.get("obs_norm_state_dict")
        if not isinstance(actor_state, dict) or not isinstance(
            normalizer_state, dict
        ):
            raise ValueError(
                f"Teacher requires actor and observation normalizer: {checkpoint}"
            )

        weight_keys = sorted(
            (
                key
                for key in actor_state
                if key.startswith("mlp.") and key.endswith(".weight")
            ),
            key=lambda key: int(key.split(".")[1]),
        )
        if not weight_keys:
            raise ValueError(f"Teacher has no flat MLP weights: {checkpoint}")

        layers: list[nn.Module] = []
        for layer_index, weight_key in enumerate(weight_keys):
            module_index = weight_key.split(".")[1]
            weight = actor_state[weight_key]
            bias_key = f"mlp.{module_index}.bias"
            if bias_key not in actor_state:
                raise ValueError(f"Teacher is missing {bias_key}: {checkpoint}")

            linear = nn.Linear(weight.shape[1], weight.shape[0])
            linear.weight.data.copy_(weight)
            linear.bias.data.copy_(actor_state[bias_key])
            layers.append(linear)
            if layer_index + 1 < len(weight_keys):
                layers.append(nn.ELU())

        self.mlp = nn.Sequential(*layers).to(device).eval()
        self.mlp.requires_grad_(False)
        mean = normalizer_state.get("_mean")
        std = normalizer_state.get("_std")
        if not isinstance(mean, torch.Tensor) or not isinstance(std, torch.Tensor):
            raise ValueError(f"Teacher normalizer is incomplete: {checkpoint}")

        self.register_buffer("obs_mean", mean.to(device).clone())
        self.register_buffer("obs_std", std.to(device).clone())
        self.normalizer_eps = 1.0e-2

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        normalized = (observations - self.obs_mean) / (
            self.obs_std + self.normalizer_eps
        )
        return self.mlp(normalized)


def _load_expert_assignment(report_path: Path, motion_path: Path) -> torch.Tensor:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    matches = [
        subset
        for subset in report.get("subsets", [])
        if Path(subset["path"]).resolve() == motion_path.resolve()
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one routing-report subset for {motion_path}, got {len(matches)}"
        )

    rows = matches[0].get("rows", [])
    if [int(row["clip_idx"]) for row in rows] != list(range(len(rows))):
        raise ValueError("Expert assignment rows must be ordered by contiguous clip_idx")

    names = {str(row["selected_expert"]) for row in rows}
    if not names.issubset({"joint", "reward"}):
        raise ValueError(f"Unsupported expert assignments: {sorted(names)}")

    return torch.tensor(
        [row["selected_expert"] == "reward" for row in rows],
        dtype=torch.bool,
    )


class FlowDistillation:
    """DAgger rollout with per-motion experts and flow-matching updates."""

    def __init__(
        self,
        policy,
        num_learning_epochs: int = 5,
        num_mini_batches: int = 4,
        learning_rate: float = 3.0e-4,
        max_grad_norm: float = 1.0,
        beta_alpha: float = 1.0,
        beta_beta: float = 1.0,
        joint_teacher_checkpoint: str = "",
        reward_teacher_checkpoint: str = "",
        expert_assignment_report: str = "",
        anchor_joint_leg_targets: bool = False,
        anchored_leg_action_count: int = 12,
        device: str = "cpu",
        multi_gpu_cfg: dict | None = None,
        optimizer: str = "adamw",
        share_cnn_encoders: bool = False,
        _env=None,
    ) -> None:
        del share_cnn_encoders
        if multi_gpu_cfg is not None:
            raise NotImplementedError("FlowDistillation currently supports one GPU")

        if _env is None:
            raise ValueError("FlowDistillation requires the training environment")

        if num_learning_epochs <= 0 or num_mini_batches <= 0:
            raise ValueError("Flow epochs and mini-batches must be positive")

        if beta_alpha <= 0.0 or beta_beta <= 0.0:
            raise ValueError("Flow beta-distribution parameters must be positive")

        if not 0 < anchored_leg_action_count <= policy.actor.num_actions:
            raise ValueError(
                "anchored_leg_action_count must be within the action dimension"
            )

        joint_path = Path(joint_teacher_checkpoint).expanduser().resolve()
        reward_path = Path(reward_teacher_checkpoint).expanduser().resolve()
        report_path = Path(expert_assignment_report).expanduser().resolve()
        for path in (joint_path, reward_path, report_path):
            if not path.is_file():
                raise FileNotFoundError(path)

        self.device = device
        self.policy = policy.to(device)
        self.joint_teacher = _FrozenFlatTeacher(joint_path, device)
        self.reward_teacher = _FrozenFlatTeacher(reward_path, device)
        motion_term = _env.unwrapped.command_manager.get_term("motion")
        motion_path = Path(motion_term.cfg.motion_npz).expanduser().resolve()
        try:
            assignment = _load_expert_assignment(report_path, motion_path)
        except ValueError as exc:
            assignment = torch.empty(0, dtype=torch.bool)
            print(
                "[INFO] Flow inference has no expert assignment for the active "
                f"motion library ({exc}). Training act() remains disabled."
            )

        motion_clip_count = int(motion_term._lengths.shape[0])
        if len(assignment) not in (0, motion_clip_count):
            raise ValueError(
                "Expert assignment count does not match motion library: "
                f"{len(assignment)} != {motion_clip_count}"
            )

        self.expert_assignment = assignment.to(device)
        self.anchor_joint_leg_targets = bool(anchor_joint_leg_targets)
        self.anchored_leg_action_count = int(anchored_leg_action_count)
        self.motion_term = motion_term
        self.policy.set_observation_normalizer(
            self.joint_teacher.obs_mean, self.joint_teacher.obs_std
        )
        parameters = [
            parameter
            for name, parameter in self.policy.named_parameters()
            if name.startswith("actor.") and parameter.requires_grad
        ]
        if not parameters:
            raise ValueError("Flow student exposes no trainable actor parameters")

        optimizer_name = optimizer.lower()
        if optimizer_name == "adam":
            self.optimizer = torch.optim.Adam(parameters, lr=learning_rate)
        elif optimizer_name == "adamw":
            self.optimizer = torch.optim.AdamW(
                parameters, lr=learning_rate, weight_decay=1.0e-4
            )
        else:
            raise ValueError(f"Unsupported flow optimizer: {optimizer}")

        self.rnd = None
        self.storage = None
        self.transition = RolloutStorage.Transition()
        self.num_learning_epochs = int(num_learning_epochs)
        self.num_mini_batches = int(num_mini_batches)
        self.learning_rate = float(learning_rate)
        self.max_grad_norm = float(max_grad_norm)
        self.beta_distribution = torch.distributions.Beta(
            torch.tensor(float(beta_alpha), device=device),
            torch.tensor(float(beta_beta), device=device),
        )

    def init_storage(
        self,
        training_type,
        num_envs,
        num_transitions_per_env,
        student_obs_shape,
        teacher_obs_shape,
        actions_shape,
    ) -> None:
        self.storage = RolloutStorage(
            training_type,
            num_envs,
            num_transitions_per_env,
            student_obs_shape,
            teacher_obs_shape,
            actions_shape,
            None,
            self.device,
        )

    def act(self, observations, teacher_observations):
        if self.storage is None:
            raise RuntimeError("FlowDistillation storage is not initialized")

        student_actions = self.policy.act_inference(observations).detach()
        if len(self.expert_assignment) == 0:
            raise RuntimeError(
                "FlowDistillation training requires an expert assignment for "
                "the active motion library"
            )

        clip_ids = self.motion_term.clip_id.to(self.device)
        teacher_actions = self._teacher_actions(observations, clip_ids)
        self.transition.actions = student_actions
        self.transition.privileged_actions = teacher_actions.detach()
        self.transition.observations = observations
        self.transition.privileged_observations = teacher_observations
        return student_actions

    def _teacher_actions(
        self, observations: torch.Tensor, clip_ids: torch.Tensor
    ) -> torch.Tensor:
        """Build the exact multi-expert label under the registered invariant."""
        joint_actions = self.joint_teacher(observations)
        reward_actions = self.reward_teacher(observations)
        if int(clip_ids.max()) >= len(self.expert_assignment):
            raise IndexError("Motion clip id exceeds expert assignment")

        use_reward = self.expert_assignment[clip_ids]
        teacher_actions = torch.where(
            use_reward[:, None], reward_actions, joint_actions
        )
        if self.anchor_joint_leg_targets:
            teacher_actions = teacher_actions.clone()
            teacher_actions[:, : self.anchored_leg_action_count] = joint_actions[
                :, : self.anchored_leg_action_count
            ]

        return teacher_actions

    def process_env_step(self, rewards, dones, infos) -> None:
        del infos
        self.transition.rewards = rewards
        self.transition.dones = dones
        self.storage.add_transitions(self.transition)
        self.transition.clear()
        self.policy.reset(dones)

    def update(self) -> dict[str, float]:
        observations = self.storage.observations.flatten(0, 1)
        targets = self.storage.privileged_actions.flatten(0, 1)
        batch_size = observations.shape[0]
        mini_batch_size = batch_size // self.num_mini_batches
        if mini_batch_size == 0:
            raise ValueError("Flow mini-batch count exceeds rollout batch size")

        total_loss = 0.0
        total_grad_norm = 0.0
        updates = 0
        for _ in range(self.num_learning_epochs):
            indices = torch.randperm(batch_size, device=self.device)
            for batch_index in range(self.num_mini_batches):
                start = batch_index * mini_batch_size
                stop = (
                    batch_size
                    if batch_index + 1 == self.num_mini_batches
                    else start + mini_batch_size
                )
                selected = indices[start:stop]
                obs_batch = observations[selected]
                target_batch = targets[selected]
                time = self.beta_distribution.sample((len(selected),))
                noise = torch.randn_like(target_batch)
                noisy_action = (
                    (1.0 - time[:, None]) * target_batch
                    + time[:, None] * noise
                )
                target_velocity = noise - target_batch
                predicted_velocity = self.policy.flow_velocity(
                    obs_batch, noisy_action, time
                )
                loss = torch.mean((predicted_velocity - target_velocity) ** 2)
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.policy.actor.parameters(), self.max_grad_norm
                )
                self.optimizer.step()
                total_loss += float(loss.detach())
                total_grad_norm += float(grad_norm)
                updates += 1

        self.storage.clear()
        return {
            "flow_matching": total_loss / updates,
            "flow_grad_norm": total_grad_norm / updates,
        }

    def get_policy(self):
        return self.policy

    def save(self) -> dict:
        actor_state = {}
        critic_state = {}
        for key, value in self.policy.state_dict().items():
            if key == "std":
                actor_state["distribution.std_param"] = value
            elif key.startswith("actor."):
                actor_state["mlp." + key.removeprefix("actor.")] = value
            elif key.startswith("critic."):
                critic_state["mlp." + key.removeprefix("critic.")] = value

        return {
            "actor_state_dict": actor_state,
            "critic_state_dict": critic_state,
            "optimizer_state_dict": self.optimizer.state_dict(),
            "flow_distillation": {
                "expert_assignment": self.expert_assignment.cpu(),
            },
        }

    def load(
        self,
        loaded_dict: dict,
        load_cfg: dict | None = None,
        strict: bool = True,
    ) -> bool:
        load_cfg = load_cfg or {}
        load_actor = load_cfg.get("actor", True)
        load_critic = load_cfg.get("critic", load_actor)
        state = self.policy.state_dict()
        if load_actor:
            for key, value in loaded_dict["actor_state_dict"].items():
                if key == "distribution.std_param":
                    state["std"] = value
                elif key.startswith("mlp."):
                    mapped = "actor." + key.removeprefix("mlp.")
                    if mapped in state:
                        state[mapped] = value

        if load_critic:
            for key, value in loaded_dict.get("critic_state_dict", {}).items():
                if key.startswith("mlp."):
                    mapped = "critic." + key.removeprefix("mlp.")
                    if mapped in state:
                        state[mapped] = value

        self.policy.load_state_dict(state, strict=strict)
        resumed = load_actor and load_critic and "optimizer_state_dict" in loaded_dict
        if resumed:
            self.optimizer.load_state_dict(loaded_dict["optimizer_state_dict"])

        return resumed

    def broadcast_parameters(self) -> None:
        raise NotImplementedError("FlowDistillation currently supports one GPU")
