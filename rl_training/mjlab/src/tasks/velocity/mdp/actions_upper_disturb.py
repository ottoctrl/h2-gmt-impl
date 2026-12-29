"""Joint-position action that treats upper body as an external disturbance.

Policy still outputs full-body residuals (same obs/action dims as Stand-Only),
but waist/arm targets are overwritten by resampled holds. Legs remain under
policy control — matching the layered deploy contract (legs=RL, upper=PD/ref).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.envs.mdp.actions.actions import JointPositionAction, JointPositionActionCfg
from mjlab.utils.lab_api.string import resolve_matching_names, resolve_matching_names_values

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


# G1 waist + arms (exclude legs).
DEFAULT_UPPER_NAME_EXPR: tuple[str, ...] = (
  ".*waist_.*",
  ".*shoulder_.*",
  ".*elbow_.*",
  ".*wrist_.*",
)


@dataclass(kw_only=True)
class JointPositionUpperDisturbActionCfg(JointPositionActionCfg):
  """Joint position action with forced upper-body disturbance targets."""

  upper_name_expr: tuple[str, ...] = DEFAULT_UPPER_NAME_EXPR
  """Regex patterns selecting joints whose targets are forced."""

  disturb_range: float = 0.28
  """Fallback max |Δq| from default pose for upper joints (rad)."""

  disturb_range_map: dict[str, float] | None = None
  """Optional per-joint regex → |Δq| (rad). Unmatched joints use disturb_range."""

  resample_time_s: tuple[float, float] = (2.0, 5.0)
  """Uniform range for time between upper-target resamples."""

  blend_time_s: float = 0.6
  """Seconds to blend between consecutive upper targets."""

  external_upper: bool = False
  """If True, skip random disturbance; upper targets come from set_upper_absolute()."""

  def build(self, env: ManagerBasedRlEnv) -> JointPositionUpperDisturbAction:
    return JointPositionUpperDisturbAction(self, env)


class JointPositionUpperDisturbAction(JointPositionAction):
  cfg: JointPositionUpperDisturbActionCfg

  def __init__(self, cfg: JointPositionUpperDisturbActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg=cfg, env=env)

    index_list, _ = resolve_matching_names(
      cfg.upper_name_expr, self._target_names, preserve_order=False
    )
    if len(index_list) == 0:
      raise ValueError(
        f"No upper joints matched {cfg.upper_name_expr} in {self._target_names}"
      )

    self._upper_local_ids = torch.tensor(index_list, device=self.device, dtype=torch.long)
    n_upper = len(index_list)
    upper_names = [self._target_names[i] for i in index_list]
    ranges = [float(cfg.disturb_range)] * n_upper
    if cfg.disturb_range_map:
      idx, _, vals = resolve_matching_names_values(
        cfg.disturb_range_map, upper_names
      )
      for i, v in zip(idx, vals):
        ranges[i] = float(v)
    self._upper_range = torch.tensor(ranges, device=self.device, dtype=torch.float32)

    # Absolute joint-position targets for upper body (in action target order).
    default = self._entity.data.default_joint_pos[:, self._target_ids].clone()
    self._upper_default = default[:, self._upper_local_ids].clone()
    self._upper_target = self._upper_default.clone()
    self._upper_start = self._upper_default.clone()
    self._upper_goal = self._upper_default.clone()

    self._blend_steps = max(1, int(round(cfg.blend_time_s / env.step_dt)))
    self._blend_count = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
    self._steps_to_resample = torch.zeros(
      self.num_envs, device=self.device, dtype=torch.long
    )
    self._external_upper = bool(cfg.external_upper)
    if self._external_upper:
      # Hold default upper until the play loop streams reference targets.
      self._upper_target[:] = self._upper_default
      self._upper_start[:] = self._upper_default
      self._upper_goal[:] = self._upper_default
      self._blend_count[:] = self._blend_steps
      self._steps_to_resample[:] = 10**9
    else:
      self._resample_all(torch.arange(self.num_envs, device=self.device))

  @property
  def upper_local_ids(self) -> torch.Tensor:
    return self._upper_local_ids

  @property
  def upper_joint_names(self) -> list[str]:
    return [self._target_names[int(i)] for i in self._upper_local_ids.tolist()]

  def set_external_upper(self, enabled: bool) -> None:
    """Toggle motion-ref upper mode (used by layered play)."""
    self._external_upper = bool(enabled)
    if self._external_upper:
      self._steps_to_resample[:] = 10**9

  def set_upper_absolute(self, q_upper: torch.Tensor) -> None:
    """Set absolute upper joint targets in upper-local order.

    Accepts shape ``[n_upper]`` or ``[num_envs, n_upper]``.
    """
    if q_upper.ndim == 1:
      q_upper = q_upper.unsqueeze(0).expand(self.num_envs, -1)

    if q_upper.shape[-1] != int(self._upper_local_ids.numel()):
      raise ValueError(
        f"q_upper last dim {q_upper.shape[-1]} != n_upper {self._upper_local_ids.numel()}"
      )

    q_upper = q_upper.to(device=self.device, dtype=self._upper_target.dtype)
    self._upper_target[:] = q_upper
    self._upper_start[:] = q_upper
    self._upper_goal[:] = q_upper
    self._blend_count[:] = self._blend_steps

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    super().reset(env_ids)
    if env_ids is None:
      env_ids = torch.arange(self.num_envs, device=self.device)
    elif isinstance(env_ids, slice):
      env_ids = torch.arange(self.num_envs, device=self.device)[env_ids]
    if self._external_upper:
      self._upper_target[env_ids] = self._upper_default[env_ids]
      self._upper_start[env_ids] = self._upper_default[env_ids]
      self._upper_goal[env_ids] = self._upper_default[env_ids]
      self._blend_count[env_ids] = self._blend_steps
      self._steps_to_resample[env_ids] = 10**9
    else:
      self._resample_all(env_ids, snap=True)

  def process_actions(self, actions: torch.Tensor) -> None:
    super().process_actions(actions)
    if not self._external_upper:
      self._advance_disturbance()

    # Overwrite upper absolute targets; policy upper residual is ignored.
    self._processed_actions[:, self._upper_local_ids] = self._upper_target

  def _resample_all(self, env_ids: torch.Tensor, snap: bool = False) -> None:
    if env_ids.numel() == 0:
      return

    n = env_ids.numel()
    n_upper = self._upper_local_ids.numel()
    noise = (torch.rand(n, n_upper, device=self.device) * 2.0 - 1.0) * self._upper_range
    goal = self._upper_default[env_ids] + noise

    if snap:
      self._upper_start[env_ids] = goal
      self._upper_goal[env_ids] = goal
      self._upper_target[env_ids] = goal
      self._blend_count[env_ids] = self._blend_steps
    else:
      self._upper_start[env_ids] = self._upper_target[env_ids]
      self._upper_goal[env_ids] = goal
      self._blend_count[env_ids] = 0

    lo, hi = self.cfg.resample_time_s
    dt = float(self._env.step_dt)
    seconds = torch.empty(n, device=self.device).uniform_(lo, hi)
    self._steps_to_resample[env_ids] = torch.clamp(
      (seconds / dt).long(), min=1
    )

  def _advance_disturbance(self) -> None:
    self._steps_to_resample -= 1
    due = torch.where(self._steps_to_resample <= 0)[0]
    if due.numel() > 0:
      self._resample_all(due, snap=False)

    alpha = (self._blend_count.float() / float(self._blend_steps)).clamp(0.0, 1.0)
    alpha = alpha.unsqueeze(1)
    self._upper_target = (1.0 - alpha) * self._upper_start + alpha * self._upper_goal
    self._blend_count = torch.clamp(self._blend_count + 1, max=self._blend_steps)