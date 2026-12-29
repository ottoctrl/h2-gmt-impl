"""RSL-RL wrappers enforcing the GMT action and reward contracts."""

from __future__ import annotations

import math
from types import MethodType

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper


def _compute_finite_rewards(manager, dt: float) -> torch.Tensor:
  """Compute rewards and stop at the first non-finite term."""
  manager._reward_buf[:] = 0.0
  scale = dt if manager._scale_by_dt else 1.0
  numerical_reset_mask = torch.zeros_like(manager._reward_buf, dtype=torch.bool)
  for name in ("nan_detection", "excessive_joint_acc"):
    if name in manager._env.termination_manager.active_terms:
      numerical_reset_mask |= manager._env.termination_manager.get_term(name)

  if numerical_reset_mask.any():
    invalid = int(numerical_reset_mask.sum().item())
    env_ids = torch.nonzero(
      numerical_reset_mask, as_tuple=False
    ).flatten()[:4]
    details = []
    motion = manager._env.command_manager.get_term("motion")
    for env_id in env_ids.tolist():
      clip_id = int(motion.clip_id[env_id].item())
      clip_name = (
        motion._clip_names[clip_id]
        if clip_id < len(motion._clip_names)
        else str(clip_id)
      )
      details.append(
        f"env={env_id} clip={clip_id} frame={int(motion.frame[env_id])} "
        f"name={clip_name}"
      )

    print(
      f"[gmt-numerical-reset] envs={invalid}; " + "; ".join(details)
    )

  for term_idx, (name, term_cfg) in enumerate(
    zip(manager._term_names, manager._term_cfgs, strict=False)
  ):
    if term_cfg.weight == 0.0:
      manager._step_reward[:, term_idx] = 0.0
      continue

    value = term_cfg.func(manager._env, **term_cfg.params) * term_cfg.weight * scale
    if name != "is_terminated" and numerical_reset_mask.any():
      value = torch.where(numerical_reset_mask, torch.zeros_like(value), value)

    if not torch.isfinite(value).all():
      invalid_mask = ~torch.isfinite(value)
      invalid = int(invalid_mask.sum().item())
      env_ids = torch.nonzero(invalid_mask, as_tuple=False).flatten()[:4]
      details = []
      motion = manager._env.command_manager.get_term("motion")
      for env_id in env_ids.tolist():
        clip_id = int(motion.clip_id[env_id].item())
        clip_name = (
          motion._clip_names[clip_id]
          if clip_id < len(motion._clip_names)
          else str(clip_id)
        )
        details.append(
          f"env={env_id} clip={clip_id} frame={int(motion.frame[env_id])} "
          f"name={clip_name}"
        )

      raise FloatingPointError(
        f"GMT reward term '{name}' produced {invalid} NaN/Inf values "
        "outside numerical-reset environments; " + "; ".join(details)
      )

    manager._reward_buf += value
    manager._episode_sums[name] += value
    manager._step_reward[:, term_idx] = value / scale

  return manager._reward_buf


class GmtRslRlVecEnvWrapper(RslRlVecEnvWrapper):
  """Apply the configured GMT action contract and reject non-finite data."""

  def __init__(
    self,
    env: ManagerBasedRlEnv,
    clip_actions: float | None = None,
  ):
    if clip_actions is not None:
      if not math.isfinite(clip_actions) or clip_actions <= 0.0:
        raise ValueError("GMT action clipping threshold must be finite and positive")

    env.reward_manager.compute = MethodType(
      _compute_finite_rewards, env.reward_manager
    )
    super().__init__(env, clip_actions=clip_actions)

  def step(self, actions: torch.Tensor):
    if not torch.isfinite(actions).all():
      invalid = int((~torch.isfinite(actions)).sum().item())
      raise FloatingPointError(
        f"GMT policy produced {invalid} NaN/Inf action values before clipping"
      )

    observations, reward, dones, extras = super().step(actions)
    if not torch.isfinite(reward).all():
      raise FloatingPointError("GMT environment returned a non-finite total reward")

    return observations, reward, dones, extras


def partition_objective_rewards(
  reward: torch.Tensor,
  step_rewards: torch.Tensor,
  leg_indices: tuple[int, ...],
  nonleg_indices: tuple[int, ...],
  root_indices: tuple[int, ...] = (),
) -> torch.Tensor:
  leg_reward = step_rewards[:, leg_indices].sum(dim=-1)
  nonleg_reward = step_rewards[:, nonleg_indices].sum(dim=-1)
  if root_indices:
    root_reward = step_rewards[:, root_indices].sum(dim=-1)
    shared_reward = reward - leg_reward - nonleg_reward - root_reward
    return torch.stack(
      (leg_reward, nonleg_reward, root_reward, shared_reward), dim=-1
    )

  shared_reward = reward - leg_reward - nonleg_reward
  return torch.stack((leg_reward, nonleg_reward, shared_reward), dim=-1)


class GmtObjectiveVecEnvWrapper(GmtRslRlVecEnvWrapper):
  """Partition scalar reward into leg, non-leg, and shared components."""

  def __init__(
    self,
    env: ManagerBasedRlEnv,
    leg_terms: tuple[str, ...],
    nonleg_terms: tuple[str, ...],
    root_terms: tuple[str, ...] = (),
    clip_actions: float | None = None,
  ):
    manager = env.reward_manager
    active_terms = tuple(manager.active_terms)
    if not leg_terms or not nonleg_terms:
      raise ValueError("GMT multi-objective reward groups must not be empty")

    if set(leg_terms) & set(nonleg_terms):
      raise ValueError("GMT multi-objective reward groups must be disjoint")

    groups = (set(leg_terms), set(nonleg_terms), set(root_terms))
    if any(groups[first] & groups[second] for first, second in ((0, 1), (0, 2), (1, 2))):
      raise ValueError("GMT multi-objective reward groups must be pairwise disjoint")

    requested = set((*leg_terms, *nonleg_terms, *root_terms))
    missing = requested.difference(active_terms)
    if missing:
      raise ValueError(f"GMT multi-objective reward terms are missing: {sorted(missing)}")

    if not manager._scale_by_dt:
      raise ValueError("GMT multi-objective PPO requires dt-scaled rewards")

    self._leg_indices = tuple(active_terms.index(term) for term in leg_terms)
    self._nonleg_indices = tuple(active_terms.index(term) for term in nonleg_terms)
    self._root_indices = tuple(active_terms.index(term) for term in root_terms)
    super().__init__(env, clip_actions=clip_actions)

  def step(self, actions: torch.Tensor):
    observations, reward, dones, extras = super().step(actions)
    manager = self.unwrapped.reward_manager
    step_rewards = manager._step_reward * self.unwrapped.step_dt
    extras["gmt_objective_rewards"] = partition_objective_rewards(
      reward,
      step_rewards,
      self._leg_indices,
      self._nonleg_indices,
      self._root_indices,
    )
    return observations, reward, dones, extras
