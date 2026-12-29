"""Dataset-only H2 environment with an aligned 200 Hz capture hook."""

from __future__ import annotations

from collections.abc import Callable

import torch

from mjlab.envs import ManagerBasedRlEnv

from .mdp.h2_estimator_data import H2EstimatorFrameBuilder, H2EstimatorSnapshot


H2EstimatorSubstepSink = Callable[[H2EstimatorSnapshot, int, int], None]
H2EstimatorResetSink = Callable[[torch.Tensor, int], None]


class H2EstimatorCaptureEnv(ManagerBasedRlEnv):
  """Run the ordinary 50 Hz environment while sampling every physics substep.

  A post-integration ``forward`` refreshes MuJoCo kinematics and native sensor
  values before the scene sensors and estimator frame are read. The policy,
  command, reward, termination, and reset cadence remains 50 Hz.
  """

  def __init__(
    self,
    *args,
    substep_sink: H2EstimatorSubstepSink | None = None,
    reset_sink: H2EstimatorResetSink | None = None,
    **kwargs,
  ) -> None:
    super().__init__(*args, **kwargs)
    if self.cfg.decimation != 4:
      raise ValueError(
        f"H2 estimator v1 capture requires decimation=4, got {self.cfg.decimation}"
      )

    self.estimator_frame_builder = H2EstimatorFrameBuilder(self)
    self.substep_sink = substep_sink
    self.reset_sink = reset_sink

  def reset(self, **kwargs):
    observation, extras = super().reset(**kwargs)
    self.estimator_frame_builder.reset()
    if self.reset_sink is not None:
      env_ids = torch.arange(
        self.num_envs, dtype=torch.int64, device=self.device
      )
      self.reset_sink(env_ids, self._sim_step_counter)

    return observation, extras

  def step(self, action: torch.Tensor):
    """Advance one policy step and emit four aligned estimator samples."""
    self.action_manager.process_action(action.to(self.device))

    for substep_index in range(self.cfg.decimation):
      self._sim_step_counter += 1
      self.action_manager.apply_action()
      self.scene.write_data_to_sim()
      self.sim.step()

      # mj_step leaves derived values one integration step behind. Refresh
      # before invalidating scene-sensor caches and reading the sample.
      self.sim.forward()
      self.sim.sense()
      self.scene.update(dt=self.physics_dt)
      self._emit_substep(substep_index)

    self.episode_length_buf += 1
    self.common_step_counter += 1

    self.reset_buf = self.termination_manager.compute()
    self.reset_terminated = self.termination_manager.terminated
    self.reset_time_outs = self.termination_manager.time_outs
    self.reward_buf = self.reward_manager.compute(dt=self.step_dt)
    self.metrics_manager.compute()

    reset_env_ids = self.reset_buf.nonzero(as_tuple=False).squeeze(-1)
    if len(reset_env_ids) > 0:
      self._reset_idx(reset_env_ids)
      self.estimator_frame_builder.reset(reset_env_ids)
      if self.reset_sink is not None:
        self.reset_sink(reset_env_ids, self._sim_step_counter)

      self.scene.write_data_to_sim()

    # Preserve the base environment's policy-boundary ordering.
    self.sim.forward()
    self.command_manager.compute(dt=self.step_dt)
    if "step" in self.event_manager.available_modes:
      self.event_manager.apply(mode="step", dt=self.step_dt)

    if "interval" in self.event_manager.available_modes:
      self.event_manager.apply(mode="interval", dt=self.step_dt)

    self.sim.sense()
    self.obs_buf = self.observation_manager.compute(update_history=True)
    return (
      self.obs_buf,
      self.reward_buf,
      self.reset_terminated,
      self.reset_time_outs,
      self.extras,
    )

  def _emit_substep(self, substep_index: int) -> None:
    if self.substep_sink is not None:
      snapshot = self.estimator_frame_builder.capture()
      self.substep_sink(snapshot, self._sim_step_counter, substep_index)
