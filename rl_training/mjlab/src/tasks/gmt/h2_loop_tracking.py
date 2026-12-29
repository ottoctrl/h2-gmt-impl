"""Manager environment that projects H2 closed-loop state after GMT resets."""

from __future__ import annotations

import torch

from mjlab.envs import ManagerBasedRlEnv

from src.assets.robots.unitree_h2.h2_loop_constants import H2LoopEntity


class H2LoopTrackingEnv(ManagerBasedRlEnv):
  def _reset_idx(self, env_ids: torch.Tensor | None = None) -> None:
    super()._reset_idx(env_ids)
    if env_ids is None:
      env_ids = torch.arange(self.num_envs, device=self.device)

    robot = self.scene["robot"]
    if not isinstance(robot, H2LoopEntity):
      raise TypeError("H2LoopTrackingEnv requires H2LoopEntity as scene robot")

    robot.project_closed_loop_state(env_ids, self.sim.forward)
