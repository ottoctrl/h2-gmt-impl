"""Force upper-body joint targets from packed GMR trajectories.

Same contract as random-hold 1b: policy still outputs 29 residuals, but waist/arm
targets are overwritten. Legs stay under the policy.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from mjlab.envs.mdp.actions.actions import JointPositionAction, JointPositionActionCfg
from mjlab.utils.lab_api.string import resolve_matching_names

from src.tasks.velocity.mdp.actions_upper_disturb import DEFAULT_UPPER_NAME_EXPR

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


@dataclass(kw_only=True)
class JointPositionUpperGmrActionCfg(JointPositionActionCfg):
  """Joint position action with GMR upper-body replay."""

  upper_name_expr: tuple[str, ...] = DEFAULT_UPPER_NAME_EXPR
  motion_npz: str = ""
  scale_range: tuple[float, float] = (0.60, 1.00)
  blend_time_s: float = 0.35

  def build(self, env: ManagerBasedRlEnv) -> JointPositionUpperGmrAction:
    return JointPositionUpperGmrAction(self, env)


class JointPositionUpperGmrAction(JointPositionAction):
  cfg: JointPositionUpperGmrActionCfg

  def __init__(self, cfg: JointPositionUpperGmrActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg=cfg, env=env)

    index_list, _ = resolve_matching_names(
      cfg.upper_name_expr, self._target_names, preserve_order=False
    )
    if len(index_list) == 0:
      raise ValueError(
        f"No upper joints matched {cfg.upper_name_expr} in {self._target_names}"
      )

    self._upper_local_ids = torch.tensor(
      index_list, device=self.device, dtype=torch.long
    )
    upper_names = [self._target_names[i] for i in index_list]
    default = self._entity.data.default_joint_pos[:, self._target_ids].clone()
    self._upper_default = default[:, self._upper_local_ids].clone()
    self._upper_target = self._upper_default.clone()

    path = Path(cfg.motion_npz).expanduser()
    if not path.is_file():
      raise FileNotFoundError(f"Stand-1c motion npz missing: {path}")

    blob = np.load(path, allow_pickle=True)
    lib_names = [str(x) for x in blob["joint_names"].tolist()]
    src_idx = [lib_names.index(n) for n in upper_names]
    q_np = np.asarray(blob["q_upper"], dtype=np.float32)[:, :, src_idx]
    lengths_np = np.asarray(blob["lengths"], dtype=np.int32)
    self._q_lib = torch.as_tensor(q_np, device=self.device)
    self._lengths = torch.as_tensor(lengths_np, device=self.device, dtype=torch.long)
    self._n_clips = int(self._q_lib.shape[0])
    if self._n_clips == 0:
      raise ValueError(f"{path} has zero clips")

    self._clip_id = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
    self._frame = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
    self._gmr_scale = torch.ones(self.num_envs, device=self.device)
    self._blend_steps = max(1, int(round(cfg.blend_time_s / env.step_dt)))
    self._blend_count = torch.full(
      (self.num_envs,), self._blend_steps, device=self.device, dtype=torch.long
    )
    self._blend_start = self._upper_default.clone()
    print(
      f"[stand-1c] loaded {path.name}: clips={self._n_clips} "
      f"t_max={int(self._q_lib.shape[1])} upper={len(upper_names)}"
    )
    self._resample(torch.arange(self.num_envs, device=self.device), snap=True)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    super().reset(env_ids)
    if env_ids is None:
      env_ids = torch.arange(self.num_envs, device=self.device)
    elif isinstance(env_ids, slice):
      env_ids = torch.arange(self.num_envs, device=self.device)[env_ids]
    self._resample(env_ids, snap=True)

  def process_actions(self, actions: torch.Tensor) -> None:
    super().process_actions(actions)
    self._advance()
    self._processed_actions[:, self._upper_local_ids] = self._upper_target

  def _resample(self, env_ids: torch.Tensor, snap: bool = False) -> None:
    if env_ids.numel() == 0:
      return

    n = env_ids.numel()
    self._clip_id[env_ids] = torch.randint(
      0, self._n_clips, (n,), device=self.device
    )
    clip_len = self._lengths[self._clip_id[env_ids]].clamp(min=1)
    max_start = (clip_len - 1).clamp(min=1)
    start = (torch.rand(n, device=self.device) * max_start.float()).long()
    start = torch.minimum(start, clip_len - 1)
    self._frame[env_ids] = start
    lo, hi = self.cfg.scale_range
    if hi <= lo:
      self._gmr_scale[env_ids] = float(lo)
    else:
      self._gmr_scale[env_ids] = torch.empty(n, device=self.device).uniform_(lo, hi)

    q_now = self._sample_scaled(env_ids)
    if snap:
      self._blend_start[env_ids] = q_now
      self._blend_count[env_ids] = self._blend_steps
      self._upper_target[env_ids] = q_now
    else:
      self._blend_start[env_ids] = self._upper_target[env_ids]
      self._blend_count[env_ids] = 0

  def _sample_scaled(self, env_ids: torch.Tensor) -> torch.Tensor:
    clip = self._clip_id[env_ids]
    last = (self._lengths[clip] - 1).clamp(min=0)
    frame = torch.minimum(self._frame[env_ids], last)
    q_ref = self._q_lib[clip, frame]
    default = self._upper_default[env_ids]
    scale = self._gmr_scale[env_ids].unsqueeze(1)
    return default + scale * (q_ref - default)

  def _advance(self) -> None:
    q_ref = self._sample_scaled(torch.arange(self.num_envs, device=self.device))
    alpha = (self._blend_count.float() / float(self._blend_steps)).clamp(0.0, 1.0)
    self._upper_target = (1.0 - alpha.unsqueeze(1)) * self._blend_start + alpha.unsqueeze(
      1
    ) * q_ref
    self._blend_count = torch.clamp(self._blend_count + 1, max=self._blend_steps)
    self._frame += 1
    ended = self._frame >= self._lengths[self._clip_id]
    if bool(ended.any()):
      self._resample(torch.where(ended)[0], snap=False)
