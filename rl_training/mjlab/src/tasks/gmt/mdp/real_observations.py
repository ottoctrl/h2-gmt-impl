"""H2 Real-Obs v1 actor and privileged critic observations."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import (
  matrix_from_quat,
  quat_apply_inverse,
  quat_conjugate,
  quat_from_euler_xyz,
  quat_mul,
  wrap_to_pi,
)

from .real_obs_schema import h2_real_obs_v1_schema

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")
def gmt_real_obs_reference(
  env: ManagerBasedRlEnv,
  command_name: str = "motion",
  observation_schema_version: str = "h2_real_obs_v1",
) -> torch.Tensor:
  """Pack the state-independent reference block for the chosen H2 body."""
  cmd = env.command_manager.get_term(command_name)
  joint_count = int(cmd.q_cmd.shape[1])
  schema_by_joint_count = {
    29: "h2_real_obs_v1",
    31: "h2_real_obs_31_v1",
  }
  try:
    expected_schema = schema_by_joint_count[joint_count]
  except KeyError as exc:
    raise ValueError(
      f"Real-Obs reference does not support {joint_count} command joints"
    ) from exc

  if observation_schema_version != expected_schema:
    raise ValueError(
      f"Real-Obs schema {observation_schema_version!r} does not match "
      f"{joint_count} H2 joints"
    )

  if joint_count == 29:
    h2_real_obs_v1_schema()

  joint_reference = cmd.command[:, :4 * joint_count]
  reference = torch.cat(
    (
      joint_reference,
      cmd.lin_xy_cmd,
      cmd.root_ang_vel_cmd,
      cmd.root_vz_cmd[:, None],
      cmd.grav_xy_cmd,
      cmd.root_height_delta_cmd[:, None],
    ),
    dim=-1,
  )
  if reference.shape[1] != 4 * joint_count + 9:
    raise RuntimeError(
      f"H2 Real-Obs reference has {reference.shape[1]} values, expected "
      f"{4 * joint_count + 9}"
    )

  return reference


def gmt_privileged_root_state(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Expose complete floating-base truth to the training-only critic."""
  asset: Entity = env.scene[asset_cfg.name]
  root_position = asset.data.root_link_pos_w - env.scene.env_origins
  return torch.cat(
    (
      root_position,
      asset.data.root_link_quat_w,
      asset.data.root_link_lin_vel_w,
      asset.data.root_link_ang_vel_b,
    ),
    dim=-1,
  )


def gmt_privileged_key_body_state(
  env: ManagerBasedRlEnv,
  body_cfg: SceneEntityCfg,
  site_cfg: SceneEntityCfg,
) -> torch.Tensor:
  """Expose root-local key-body positions and 6D orientations to the critic."""
  if body_cfg.name != site_cfg.name:
    raise ValueError("Privileged body and site observations must use one asset")

  asset: Entity = env.scene[body_cfg.name]
  positions_w = torch.cat(
    (
      asset.data.body_link_pos_w[:, body_cfg.body_ids],
      asset.data.site_pos_w[:, site_cfg.site_ids],
    ),
    dim=1,
  )
  orientations_w = torch.cat(
    (
      asset.data.body_link_quat_w[:, body_cfg.body_ids],
      asset.data.site_quat_w[:, site_cfg.site_ids],
    ),
    dim=1,
  )
  num_frames = positions_w.shape[1]
  root_position_w = asset.data.root_link_pos_w[:, None, :]
  root_orientation_w = asset.data.root_link_quat_w[:, None, :].expand(
    -1, num_frames, -1
  )
  positions_b = quat_apply_inverse(
    root_orientation_w.reshape(-1, 4),
    (positions_w - root_position_w).reshape(-1, 3),
  ).reshape(env.num_envs, num_frames, 3)
  orientations_b = quat_mul(
    quat_conjugate(root_orientation_w.reshape(-1, 4)),
    orientations_w.reshape(-1, 4),
  )
  orientation_6d = matrix_from_quat(orientations_b)[..., :2].reshape(
    env.num_envs, num_frames, 6
  )
  return torch.cat(
    (positions_b.flatten(start_dim=1), orientation_6d.flatten(start_dim=1)),
    dim=-1,
  )


@dataclass(frozen=True)
class H2RealObsCoreSensorCfg:
  """Simulation noise for the five shared real-time sensor/action channels."""

  training: bool
  gyro_uniform_max_rad_s: float = 0.2
  gravity_uniform_max: float = 0.05
  joint_position_uniform_max_rad: float = 0.01
  joint_velocity_uniform_max_rad_s: float = 1.5
  joint_velocity_cutoff_hz: float = 30.0
  imu_mount_rpy_bias_max_rad: tuple[float, float, float] = (0.0, 0.0, 0.0)
  curriculum_start_scale: float = 1.0
  curriculum_start_step: int = 0
  curriculum_full_scale_step: int = 0
  # Ordered policy joints. Empty preserves the historical all-joints H2 path.
  joint_names: tuple[str, ...] = ()


class _H2RealObsCoreState:
  """Cache one coherent 93-D core frame for current and history terms."""

  def __init__(
    self, env: ManagerBasedRlEnv, config: H2RealObsCoreSensorCfg
  ) -> None:
    if config.joint_velocity_cutoff_hz <= 0.0:
      raise ValueError("joint velocity cutoff must be positive")

    if not 0.0 <= config.curriculum_start_scale <= 1.0:
      raise ValueError("sensor curriculum_start_scale must be in [0, 1]")

    for value in (
      config.gyro_uniform_max_rad_s,
      config.gravity_uniform_max,
      config.joint_position_uniform_max_rad,
      config.joint_velocity_uniform_max_rad_s,
      *config.imu_mount_rpy_bias_max_rad,
    ):
      if value < 0.0:
        raise ValueError("H2 Real-Obs sensor noise magnitudes must be non-negative")

    self.env = env
    self.config = config
    self.robot: Entity = env.scene["robot"]
    robot_names = list(self.robot.joint_names)
    selected_names = list(config.joint_names) if config.joint_names else robot_names
    if len(selected_names) != len(set(selected_names)):
      raise ValueError("Real-Obs joint_names must be unique")

    missing = [name for name in selected_names if name not in robot_names]
    if missing:
      raise ValueError(f"Real-Obs joints are absent from the robot: {missing}")

    self.joint_ids = torch.as_tensor(
      [robot_names.index(name) for name in selected_names],
      device=env.device,
      dtype=torch.long,
    )
    self.joint_count = len(selected_names)
    if self.joint_count not in (29, 30, 31):
      raise ValueError(
        f"Real-Obs requires 29, 30, or 31 policy joints, got {self.joint_count}"
      )

    self.core = torch.zeros(env.num_envs, 6 + 3 * self.joint_count, device=env.device)
    self.filtered_joint_velocity = torch.zeros(
      env.num_envs, self.joint_count, device=env.device
    )
    self.initialized = torch.zeros(
      env.num_envs, dtype=torch.bool, device=env.device
    )
    self.imu_mount_rpy_bias = torch.zeros(
      env.num_envs, 3, device=env.device
    )
    self.imu_mount_rpy_bias_max = torch.tensor(
      config.imu_mount_rpy_bias_max_rad,
      device=env.device,
      dtype=self.core.dtype,
    )
    self.has_imu_mount_bias = bool(
      any(value > 0.0 for value in config.imu_mount_rpy_bias_max_rad)
    )
    self.last_update_step = -1

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)

    self.initialized[env_ids] = False

  def _uniform_noise(self, width: int, maximum: float) -> torch.Tensor:
    if not self.config.training or maximum == 0.0:
      return torch.zeros(self.env.num_envs, width, device=self.env.device)

    return (
      2.0 * torch.rand(self.env.num_envs, width, device=self.env.device) - 1.0
    ) * maximum * self._curriculum_scale()

  def _curriculum_scale(self) -> float:
    full_step = int(self.config.curriculum_full_scale_step)
    if full_step <= 0:
      return 1.0

    start_step = int(self.config.curriculum_start_step)
    progress = min(
      max(
        (int(self.env.common_step_counter) - start_step)
        / max(full_step - start_step, 1),
        0.0,
      ),
      1.0,
    )
    return self.config.curriculum_start_scale + (
      1.0 - self.config.curriculum_start_scale
    ) * progress

  def _sample_episode_imu_mount_bias(self, pending: torch.Tensor) -> None:
    if not torch.any(pending):
      return

    if not self.config.training or not self.has_imu_mount_bias:
      self.imu_mount_rpy_bias[pending] = 0.0
      return

    count = int(pending.sum().item())
    self.imu_mount_rpy_bias[pending] = (
      2.0 * torch.rand(count, 3, device=self.env.device) - 1.0
    ) * self.imu_mount_rpy_bias_max * self._curriculum_scale()

  def update(self) -> None:
    step = int(self.env.common_step_counter)
    pending = ~self.initialized
    if step == self.last_update_step and not torch.any(pending):
      return

    joint_velocity = (
      self.robot.data.joint_vel[:, self.joint_ids]
      - self.robot.data.default_joint_vel[:, self.joint_ids]
    )
    if torch.any(pending):
      self._sample_episode_imu_mount_bias(pending)
      self.filtered_joint_velocity[pending] = joint_velocity[pending]
      self.initialized[pending] = True

    active = ~pending
    alpha = 1.0 - math.exp(
      -2.0
      * math.pi
      * self.config.joint_velocity_cutoff_hz
      * float(self.env.step_dt)
    )
    self.filtered_joint_velocity[active] += alpha * (
      joint_velocity[active] - self.filtered_joint_velocity[active]
    )
    angular_velocity = self.env.scene["robot/imu_ang_vel"].data
    projected_gravity = self.robot.data.projected_gravity_b
    if self.has_imu_mount_bias:
      mount_error = quat_from_euler_xyz(
        self.imu_mount_rpy_bias[:, 0],
        self.imu_mount_rpy_bias[:, 1],
        self.imu_mount_rpy_bias[:, 2],
      )
      angular_velocity = quat_apply_inverse(mount_error, angular_velocity)
      projected_gravity = quat_apply_inverse(mount_error, projected_gravity)

    joint_position = (
      self.robot.data.joint_pos_biased[:, self.joint_ids]
      - self.robot.data.default_joint_pos[:, self.joint_ids]
    )
    previous_action = self.env.action_manager.action
    if previous_action.shape[1] != self.joint_count:
      raise RuntimeError(
        "Real-Obs previous action width does not match the policy joints: "
        f"{previous_action.shape[1]} != {self.joint_count}"
      )

    self.core = torch.cat(
      (
        angular_velocity
        + self._uniform_noise(3, self.config.gyro_uniform_max_rad_s),
        projected_gravity
        + self._uniform_noise(3, self.config.gravity_uniform_max),
        joint_position
        + self._uniform_noise(
          self.joint_count, self.config.joint_position_uniform_max_rad
        ),
        self.filtered_joint_velocity
        + self._uniform_noise(
          self.joint_count, self.config.joint_velocity_uniform_max_rad_s
        ),
        previous_action,
      ),
      dim=-1,
    )
    self.last_update_step = step

  def get(self, channel: str) -> torch.Tensor:
    self.update()
    n = self.joint_count
    channels = {
      "base_ang_vel": slice(0, 3),
      "projected_gravity": slice(3, 6),
      "joint_pos": slice(6, 6 + n),
      "joint_vel": slice(6 + n, 6 + 2 * n),
      "actions": slice(6 + 2 * n, 6 + 3 * n),
    }
    try:
      channel_slice = channels[channel]
    except KeyError as exc:
      raise ValueError(f"Unknown H2 Real-Obs core channel: {channel}") from exc

    return self.core[:, channel_slice]


class h2_real_obs_core:
  """Observation facade sharing one sensor sample across current and history."""

  def __init__(self, cfg, env: ManagerBasedRlEnv) -> None:
    config = cfg.params.get("sensor_cfg")
    if not isinstance(config, H2RealObsCoreSensorCfg):
      raise TypeError("sensor_cfg must be H2RealObsCoreSensorCfg")

    state = getattr(env, "_h2_real_obs_core_state", None)
    if state is None:
      state = _H2RealObsCoreState(env, config)
      setattr(env, "_h2_real_obs_core_state", state)
    elif state.config != config:
      raise RuntimeError("All H2 Real-Obs core terms must share one sensor config")

    self.state: _H2RealObsCoreState = state

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    self.state.reset(env_ids)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    channel: str,
    sensor_cfg: H2RealObsCoreSensorCfg,
  ) -> torch.Tensor:
    del env, sensor_cfg
    return self.state.get(channel)


class filtered_joint_velocity:
  """Standalone deployment-equivalent joint velocity filter."""

  def __init__(self, cfg, env: ManagerBasedRlEnv) -> None:
    self._env = env
    self._asset_cfg = cfg.params.get("asset_cfg", _DEFAULT_ASSET_CFG)
    self._cutoff_hz = float(cfg.params.get("cutoff_hz", 30.0))
    if self._cutoff_hz <= 0.0:
      raise ValueError("joint velocity cutoff_hz must be positive")

    self._filtered = torch.zeros(
      env.num_envs,
      len(env.scene[self._asset_cfg.name].joint_names),
      device=env.device,
    )
    self._initialized = torch.zeros(
      env.num_envs, dtype=torch.bool, device=env.device
    )
    self._last_update_step = -1

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)

    self._initialized[env_ids] = False

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    cutoff_hz: float = 30.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  ) -> torch.Tensor:
    del cutoff_hz, asset_cfg
    asset: Entity = env.scene[self._asset_cfg.name]
    raw = asset.data.joint_vel - asset.data.default_joint_vel
    step = int(env.common_step_counter)
    pending = ~self._initialized
    if torch.any(pending):
      self._filtered[pending] = raw[pending]
      self._initialized[pending] = True

    if step != self._last_update_step:
      alpha = 1.0 - math.exp(
        -2.0 * math.pi * self._cutoff_hz * float(env.step_dt)
      )
      active = ~pending
      self._filtered[active] += alpha * (raw[active] - self._filtered[active])
      self._last_update_step = step

    return self._filtered


@dataclass(frozen=True)
class H2RealObsAuxRandomizationCfg:
  """Measured inEKF auxiliary corruption used only during training."""

  training: bool
  calibration_json: str = ""


def _finite_vector(payload: dict, name: str, size: int) -> torch.Tensor:
  value = torch.as_tensor(payload[name], dtype=torch.float32)
  if value.shape != (size,) or not torch.isfinite(value).all():
    raise ValueError(f"Aux calibration {name} must be a finite {size}-vector")

  return value


class h2_real_obs_inekf_aux:
  """Build relative inEKF velocity/yaw input with measured failure modes."""

  def __init__(self, cfg, env: ManagerBasedRlEnv) -> None:
    self._env = env
    self._command_name = str(cfg.params.get("command_name", "motion"))
    self._randomization: H2RealObsAuxRandomizationCfg = cfg.params[
      "randomization"
    ]
    self._velocity_noise_std = torch.zeros(3, device=env.device)
    self._velocity_bias_max = torch.zeros(3, device=env.device)
    self._yaw_noise_std = 0.0
    self._yaw_bias_max = 0.0
    self._noise_rho = 0.0
    self._delay_min = 0
    self._delay_max = 0
    self._whole_dropout_probability = 0.0
    self._segment_dropout_probability = 0.0
    self._segment_dropout_min = 0
    self._segment_dropout_max = 0
    if self._randomization.training:
      self._load_calibration(self._randomization.calibration_json)

    self._truth_history = torch.zeros(
      env.num_envs, self._delay_max + 1, 4, device=env.device
    )
    self._velocity_noise = torch.zeros(env.num_envs, 3, device=env.device)
    self._yaw_noise = torch.zeros(env.num_envs, device=env.device)
    self._velocity_bias = torch.zeros_like(self._velocity_noise)
    self._yaw_bias = torch.zeros_like(self._yaw_noise)
    self._actual_yaw_anchor = torch.zeros_like(self._yaw_noise)
    self._reference_yaw_anchor = torch.zeros_like(self._yaw_noise)
    self._delay = torch.zeros(
      env.num_envs, dtype=torch.long, device=env.device
    )
    self._whole_dropout = torch.zeros(
      env.num_envs, dtype=torch.bool, device=env.device
    )
    self._segment_start = torch.full_like(self._delay, -1)
    self._segment_end = torch.full_like(self._delay, -1)
    self._initialized = torch.zeros_like(self._whole_dropout)
    self._last_update_step = -1

  def _load_calibration(self, calibration_json: str) -> None:
    path = Path(calibration_json).expanduser()
    if not path.is_file():
      raise FileNotFoundError(
        f"H2 Real-Obs auxiliary calibration is missing: {path}"
      )

    payload = json.loads(path.read_text())
    if payload.get("schema_version") != "h2_real_obs_aux_noise_v1":
      raise ValueError(f"Unsupported auxiliary calibration schema in {path}")

    self._velocity_noise_std = _finite_vector(
      payload, "velocity_noise_std_mps", 3
    ).to(self._env.device)
    self._velocity_bias_max = _finite_vector(
      payload, "velocity_bias_max_mps", 3
    ).to(self._env.device)
    self._yaw_noise_std = float(payload["yaw_noise_std_rad"])
    self._yaw_bias_max = float(payload["yaw_bias_max_rad"])
    correlation_time = float(payload["correlation_time_s"])
    delays = tuple(int(value) for value in payload["delay_frames"])
    segment_frames = tuple(
      int(value) for value in payload["segment_dropout_frames"]
    )
    probabilities = (
      float(payload["whole_episode_dropout_probability"]),
      float(payload["segment_dropout_probability"]),
    )
    if (
      self._yaw_noise_std < 0.0
      or self._yaw_bias_max < 0.0
      or correlation_time < 0.0
      or len(delays) != 2
      or delays[0] < 0
      or delays[0] > delays[1]
      or len(segment_frames) != 2
      or segment_frames[0] < 1
      or segment_frames[0] > segment_frames[1]
      or any(probability < 0.0 or probability > 1.0 for probability in probabilities)
    ):
      raise ValueError(f"Invalid auxiliary calibration values in {path}")

    self._noise_rho = (
      math.exp(-float(self._env.step_dt) / correlation_time)
      if correlation_time > 0.0
      else 0.0
    )
    self._delay_min, self._delay_max = delays
    self._segment_dropout_min, self._segment_dropout_max = segment_frames
    (
      self._whole_dropout_probability,
      self._segment_dropout_probability,
    ) = probabilities

  def _ids(self, env_ids: torch.Tensor | slice | None) -> torch.Tensor:
    all_ids = torch.arange(self._env.num_envs, device=self._env.device)
    if env_ids is None:
      return all_ids

    if isinstance(env_ids, slice):
      return all_ids[env_ids]

    return env_ids.to(device=self._env.device, dtype=torch.long)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    ids = self._ids(env_ids)
    count = len(ids)
    self._initialized[ids] = False
    self._velocity_noise[ids] = 0.0
    self._yaw_noise[ids] = 0.0
    self._velocity_bias[ids] = (
      2.0 * torch.rand(count, 3, device=self._env.device) - 1.0
    ) * self._velocity_bias_max
    self._yaw_bias[ids] = (
      2.0 * torch.rand(count, device=self._env.device) - 1.0
    ) * self._yaw_bias_max
    self._delay[ids] = torch.randint(
      self._delay_min,
      self._delay_max + 1,
      (count,),
      device=self._env.device,
    )
    self._whole_dropout[ids] = (
      torch.rand(count, device=self._env.device)
      < self._whole_dropout_probability
    )
    self._segment_start[ids] = -1
    self._segment_end[ids] = -1
    sample_segment = (
      torch.rand(count, device=self._env.device)
      < self._segment_dropout_probability
    )
    if torch.any(sample_segment):
      segment_ids = ids[sample_segment]
      durations = torch.randint(
        self._segment_dropout_min,
        self._segment_dropout_max + 1,
        (len(segment_ids),),
        device=self._env.device,
      )
      max_start = torch.clamp(
        self._env.max_episode_length - durations, min=1
      )
      starts = (
        torch.rand(len(segment_ids), device=self._env.device)
        * max_start.float()
      ).long()
      self._segment_start[segment_ids] = starts
      self._segment_end[segment_ids] = starts + durations

  def _raw_truth(self) -> torch.Tensor:
    robot: Entity = self._env.scene["robot"]
    command = self._env.command_manager.get_term(self._command_name)
    actual_delta = wrap_to_pi(robot.data.heading_w - self._actual_yaw_anchor)
    reference_delta = wrap_to_pi(command.yaw_cmd - self._reference_yaw_anchor)
    yaw_error = wrap_to_pi(actual_delta - reference_delta)
    return torch.cat((robot.data.root_link_lin_vel_b, yaw_error[:, None]), dim=-1)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    command_name: str = "motion",
    randomization: H2RealObsAuxRandomizationCfg | None = None,
  ) -> torch.Tensor:
    del command_name, randomization
    robot: Entity = env.scene["robot"]
    command = env.command_manager.get_term(self._command_name)
    pending = ~self._initialized
    if torch.any(pending):
      self._actual_yaw_anchor[pending] = robot.data.heading_w[pending]
      self._reference_yaw_anchor[pending] = command.yaw_cmd[pending]

    raw = self._raw_truth()
    step = int(env.common_step_counter)
    if step != self._last_update_step:
      self._truth_history[:, 1:] = self._truth_history[:, :-1].clone()
      self._truth_history[:, 0] = raw
      innovation_scale = math.sqrt(max(0.0, 1.0 - self._noise_rho**2))
      self._velocity_noise = (
        self._noise_rho * self._velocity_noise
        + innovation_scale
        * torch.randn_like(self._velocity_noise)
        * self._velocity_noise_std
      )
      self._yaw_noise = (
        self._noise_rho * self._yaw_noise
        + innovation_scale
        * torch.randn_like(self._yaw_noise)
        * self._yaw_noise_std
      )
      self._last_update_step = step

    if torch.any(pending):
      self._truth_history[pending] = raw[pending, None, :]
      self._initialized[pending] = True

    history_index = self._delay[:, None, None].expand(-1, 1, 4)
    delayed = self._truth_history.gather(1, history_index).squeeze(1)
    velocity = delayed[:, :3] + self._velocity_bias + self._velocity_noise
    yaw_error = delayed[:, 3] + self._yaw_bias + self._yaw_noise
    episode_step = env.episode_length_buf
    segment_dropout = (
      (episode_step >= self._segment_start)
      & (episode_step < self._segment_end)
    )
    invalid = self._whole_dropout | segment_dropout
    valid = (~invalid).float()
    auxiliary = torch.cat(
      (
        velocity,
        torch.sin(yaw_error)[:, None],
        torch.cos(yaw_error)[:, None],
        valid[:, None],
      ),
      dim=-1,
    )
    invalid_value = torch.tensor(
      (0.0, 0.0, 0.0, 0.0, 1.0, 0.0),
      device=env.device,
      dtype=auxiliary.dtype,
    )
    auxiliary[invalid] = invalid_value
    return auxiliary
