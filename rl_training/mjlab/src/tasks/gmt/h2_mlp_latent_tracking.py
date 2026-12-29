"""Feed a frozen 200 Hz MLP estimator's velocity and latent to H2 tracking."""

from __future__ import annotations

from pathlib import Path

import torch

from rsl_rl.modules.h2_state_estimator import (
  H2MlpResponseEstimator,
  H2MlpResponseEstimatorCfg,
)

from .h2_estimator_capture_env import H2EstimatorCaptureEnv
from .mdp.h2_estimator_contract import h2_estimator_v2_schema_sha256
from .mdp.real_observations import gmt_real_obs_reference


class _H2MlpLatentState:
  def __init__(self, env: H2EstimatorCaptureEnv, checkpoint_path: str) -> None:
    path = Path(checkpoint_path).expanduser().resolve()
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint.get("architecture") != "mlp_response":
      raise ValueError("Tracker requires an MLP response-estimator checkpoint")

    training = checkpoint["training_config"]
    if training["input_schema_sha256"] != h2_estimator_v2_schema_sha256():
      raise ValueError("Tracker estimator and H2 v2 input schemas differ")

    if training["include_torque"]:
      raise ValueError("Tracker estimator may not require torque")

    model_cfg = H2MlpResponseEstimatorCfg(**checkpoint["model_cfg"])
    self.model = H2MlpResponseEstimator(model_cfg).to(env.device)
    self.model.load_state_dict(checkpoint["model_state_dict"])
    self.model.eval().requires_grad_(False)
    self.env = env
    self.frames = torch.zeros(
      env.num_envs, model_cfg.history_length, model_cfg.input_dim,
      device=env.device,
    )
    self.samples_seen = torch.zeros(
      env.num_envs, dtype=torch.int32, device=env.device
    )
    self.cursor = 0
    self.last_output_step = -1
    self.output = torch.zeros(env.num_envs, 20, device=env.device)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)

    self.samples_seen[env_ids] = 0
    self.output[env_ids] = 0.0
    self.last_output_step = -1

  def push(self, base_frame: torch.Tensor) -> None:
    joint_count = len(self.env.scene["robot"].joint_names)
    schema = "h2_real_obs_31_v1" if joint_count == 31 else "h2_real_obs_v1"
    reference = gmt_real_obs_reference(
      self.env, observation_schema_version=schema
    )
    if joint_count == 31:
      body_indices = torch.tensor(
        [j for j in range(31) if j not in (15, 16)],
        device=reference.device,
      )
      reference = torch.cat(
        [reference[:, frame * 31 + body_indices] for frame in range(4)]
        + [reference[:, 124:]],
        dim=1,
      )

    frame = torch.cat((base_frame, reference), dim=1)
    if frame.shape != (self.env.num_envs, 222):
      raise ValueError("Tracker estimator frame must have shape [envs,222]")

    self.frames[:, self.cursor] = frame
    self.cursor = (self.cursor + 1) % self.frames.shape[1]
    self.samples_seen.clamp_(max=self.frames.shape[1] - 1)
    self.samples_seen += 1
    self.last_output_step = -1

  def get(self) -> torch.Tensor:
    step = int(self.env._sim_step_counter)
    if self.last_output_step == step:
      return self.output

    valid = self.samples_seen >= self.frames.shape[1]
    if torch.any(valid):
      history = torch.cat(
        (self.frames[:, self.cursor:], self.frames[:, :self.cursor]), dim=1
      )
      with torch.no_grad():
        predicted = self.model(history)

      self.output[:, :3] = torch.where(
        valid[:, None], predicted[:, :3], 0.0
      )
      self.output[:, 3:19] = torch.where(
        valid[:, None], predicted[:, 10:26], 0.0
      )
    else:
      self.output[:, :19] = 0.0

    self.output[:, 19] = valid.float()
    self.last_output_step = step
    return self.output


class h2_mlp_latent_aux:
  """Observation term: estimated body velocity, response latent, valid bit."""

  def __init__(self, cfg, env: H2EstimatorCaptureEnv) -> None:
    checkpoint_path = cfg.params["checkpoint_path"]
    if not checkpoint_path:
      raise ValueError("MLP latent tracker requires an estimator checkpoint")

    state = getattr(env, "_h2_mlp_latent_state", None)
    if state is None:
      state = _H2MlpLatentState(env, checkpoint_path)
      env._h2_mlp_latent_state = state

    self.state = state
    self.latent_enabled = bool(cfg.params["latent_enabled"])

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    self.state.reset(env_ids)

  def __call__(
    self, env: H2EstimatorCaptureEnv, checkpoint_path: str,
    latent_enabled: bool,
  ) -> torch.Tensor:
    del env, checkpoint_path, latent_enabled
    output = self.state.get()
    if self.latent_enabled:
      return output

    without_latent = output.clone()
    without_latent[:, 3:19] = 0.0
    return without_latent


class H2MlpLatentTrackingEnv(H2EstimatorCaptureEnv):
  """Use deployable sensor frames at every physics step, then act at 50 Hz."""

  def __init__(self, *args, **kwargs) -> None:
    super().__init__(*args, **kwargs)
    self.latent_state: _H2MlpLatentState = self._h2_mlp_latent_state
    self.reset_sink = lambda env_ids, _: self.latent_state.reset(env_ids)

  def reset(self, **kwargs):
    self.latent_state.reset()
    return super().reset(**kwargs)

  def _emit_substep(self, substep_index: int) -> None:
    del substep_index
    frame = self.estimator_frame_builder.capture_deployable_frame()
    self.latent_state.push(frame)
