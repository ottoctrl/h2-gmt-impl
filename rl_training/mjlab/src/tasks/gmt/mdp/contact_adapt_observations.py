"""Deployable ContactAdapt V1 observation assembly."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.utils.lab_api.math import quat_apply_inverse, quat_from_euler_xyz
from src.assets.robots.unitree_h2.contact_adapt_actuator import ContactAdaptActuator

from .actions import ContactAdaptFullTargetAction
from .contact_adapt_events import _iteration, _stochastic_interpolate_integer

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


@dataclass(frozen=True)
class ContactAdaptObservationCfg:
  training: bool
  actuator_feedback: bool = True
  command_name: str = "motion"
  action_name: str = "joint_pos"


def _contact_actuators(env: ManagerBasedRlEnv) -> list[ContactAdaptActuator]:
  actuators = [
    actuator for actuator in env.scene["robot"].actuators
    if isinstance(actuator, ContactAdaptActuator)
  ]
  if not actuators:
    raise RuntimeError("ContactAdapt observation requires ContactAdaptActuator")

  return actuators


class _ContactAdaptObservationState:
  def __init__(
    self, env: ManagerBasedRlEnv, config: ContactAdaptObservationCfg
  ) -> None:
    self.env = env
    self.config = config
    self.robot = env.scene["robot"]
    self.n = len(self.robot.joint_names)
    if self.n != 31:
      raise ValueError(f"ContactAdapt V1 requires 31 joints, got {self.n}")

    self.action = env.action_manager.get_term(config.action_name)
    if not isinstance(self.action, ContactAdaptFullTargetAction):
      raise TypeError("ContactAdapt observation requires full-target action")

    self.actuators = (
      _contact_actuators(env) if config.actuator_feedback else []
    )
    self.motor_packet_width = (3 if config.actuator_feedback else 2) * self.n
    self.state_buffer = torch.zeros(
      3, env.num_envs, self.motor_packet_width, device=env.device
    )
    self.imu_buffer = torch.zeros(2, env.num_envs, 6, device=env.device)
    self.state_buffer_pointer = -1
    self.imu_buffer_pointer = -1
    self.state_delay = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    self.imu_delay = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    self.integral = torch.zeros(env.num_envs, self.n, device=env.device)
    self.imu_mount_bias = torch.zeros(env.num_envs, 3, device=env.device)
    self.gyro_bias = torch.zeros(env.num_envs, 3, device=env.device)
    self.gyro_walk = torch.zeros(env.num_envs, 3, device=env.device)
    self.gyro_walk_scale = torch.zeros(env.num_envs, device=env.device)
    self.joint_noise_enabled = torch.zeros(
      env.num_envs, dtype=torch.bool, device=env.device
    )
    self.initialized = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    self.last_update_step = -1
    self.channels: dict[str, torch.Tensor] = {}

    imax = []
    for name in self.robot.joint_names:
      if "ankle" in name:
        imax.append(0.30)
      elif any(key in name for key in ("hip", "knee", "waist")):
        imax.append(0.20)
      else:
        imax.append(0.15)
    self.integral_max = torch.tensor(imax, device=env.device).unsqueeze(0)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = torch.arange(
        self.env.num_envs, dtype=torch.long, device=self.env.device
      )
    elif isinstance(env_ids, slice):
      env_ids = torch.arange(
        self.env.num_envs, dtype=torch.long, device=self.env.device
      )[env_ids]

    self.initialized[env_ids] = False
    self.integral[env_ids] = 0.0
    self.gyro_walk[env_ids] = 0.0
    self._sample_episode(env_ids)
    self.last_update_step = -1

  def _assemble_actuator_field(
    self, name: str, fallback: torch.Tensor | None = None
  ) -> torch.Tensor:
    if not self.actuators and fallback is not None:
      return fallback

    out = torch.zeros(self.env.num_envs, self.n, device=self.env.device)
    for actuator in self.actuators:
      value = getattr(actuator, name)
      if fallback is not None:
        value = torch.where(
          actuator._initialized[:, None],
          value,
          fallback[:, actuator.target_ids],
        )

      out[:, actuator.target_ids] = value

    return out

  def _sample_episode(self, env_ids: torch.Tensor) -> None:
    count = len(env_ids)
    if count == 0:
      return

    if not self.config.training:
      self.state_delay[env_ids] = 0
      self.imu_delay[env_ids] = 0
      self.imu_mount_bias[env_ids] = 0.0
      self.gyro_bias[env_ids] = 0.0
      self.gyro_walk_scale[env_ids] = 0.0
      self.joint_noise_enabled[env_ids] = False
      return

    iteration = _iteration(self.env)
    s_obs = min(max((iteration - 10_000.0) / 40_000.0, 0.0), 1.0)
    profile = getattr(
      self.env,
      "_contact_adapt_profile",
      torch.ones(self.env.num_envs, dtype=torch.long, device=self.env.device),
    )
    exact = profile[env_ids] == 0

    state_sample = torch.multinomial(
      torch.tensor([0.50, 0.35, 0.15], device=self.env.device),
      count,
      replacement=True,
    )
    imu_sample = torch.multinomial(
      torch.tensor([0.70, 0.30], device=self.env.device),
      count,
      replacement=True,
    )
    if iteration < 20_000.0:
      state_sample = torch.floor(
        s_obs * state_sample.float() + 0.5
      ).long()
      imu_sample = torch.floor(s_obs * imu_sample.float() + 0.5).long()
    else:
      delay_progress = min((iteration - 20_000.0) / 30_000.0, 1.0)
      state_start = torch.floor(0.25 * state_sample.float() + 0.5).long()
      imu_start = torch.floor(0.25 * imu_sample.float() + 0.5).long()
      state_sample = _stochastic_interpolate_integer(
        state_start,
        state_sample,
        delay_progress,
      )
      imu_sample = _stochastic_interpolate_integer(
        imu_start,
        imu_sample,
        delay_progress,
      )

    state_sample[exact] = 0
    imu_sample[exact] = 0
    self.state_delay[env_ids] = state_sample
    self.imu_delay[env_ids] = imu_sample

    mount_max = torch.tensor(
      [math.radians(3.0), math.radians(3.0), math.radians(1.0)],
      device=self.env.device,
    )
    mount = (2.0 * torch.rand(count, 3, device=self.env.device) - 1.0)
    mount *= mount_max * s_obs
    gyro = (2.0 * torch.rand(count, 3, device=self.env.device) - 1.0)
    gyro *= 0.03 * s_obs
    mount[exact] = 0.0
    gyro[exact] = 0.0
    self.imu_mount_bias[env_ids] = mount
    self.gyro_bias[env_ids] = gyro
    self.gyro_walk_scale[env_ids] = s_obs
    self.gyro_walk_scale[env_ids[exact]] = 0.0
    self.joint_noise_enabled[env_ids] = ~exact
    log = self.env.extras.setdefault("log", {})
    log["Metrics/contact_adapt_observation_scale"] = s_obs

  def update(self) -> None:
    step = int(self.env.common_step_counter)
    if step == self.last_update_step:
      return

    pending = ~self.initialized
    q_link = self.robot.data.joint_pos
    dq_link = self.robot.data.joint_vel
    q_encoder = self._assemble_actuator_field("q_encoder", fallback=q_link)
    dq_encoder = self._assemble_actuator_field("dq_encoder", fallback=dq_link)

    if self.config.training:
      q_encoder = q_encoder + (
        2.0 * torch.rand_like(q_encoder) - 1.0
      ) * 0.002 * self.joint_noise_enabled[:, None]

    if self.config.actuator_feedback:
      tau_est = self._assemble_actuator_field("tau_est")
      tau_limit = self._assemble_actuator_field("nominal_limit")
      tau_noise = self._assemble_actuator_field("tau_est_noise_std")
      if self.config.training:
        tau_est = tau_est + torch.randn_like(tau_est) * tau_noise

      tau_normalized = (tau_est / tau_limit.clamp_min(1.0e-6)).clamp(-1.5, 1.5)
      motor_packet = torch.cat((q_encoder, dq_encoder, tau_normalized), dim=-1)
    else:
      motor_packet = torch.cat((q_encoder, dq_encoder), dim=-1)
      tau_normalized = None

    angular_velocity = self.env.scene["robot/imu_ang_vel"].data
    projected_gravity = self.robot.data.projected_gravity_b
    mount_error = quat_from_euler_xyz(
      self.imu_mount_bias[:, 0],
      self.imu_mount_bias[:, 1],
      self.imu_mount_bias[:, 2],
    )
    angular_velocity = quat_apply_inverse(mount_error, angular_velocity)
    projected_gravity = quat_apply_inverse(mount_error, projected_gravity)
    if self.config.training:
      rho = math.exp(-self.env.step_dt / 3.5)
      self.gyro_walk.mul_(rho).add_(
        math.sqrt(1.0 - rho * rho)
        * torch.randn_like(self.gyro_walk)
        * 0.005
        * self.gyro_walk_scale[:, None]
      ).clamp_(-0.015, 0.015)

    imu_packet = torch.cat(
      (angular_velocity + self.gyro_bias + self.gyro_walk, projected_gravity),
      dim=-1,
    )

    self.state_buffer_pointer = (
      self.state_buffer_pointer + 1
    ) % self.state_buffer.shape[0]
    self.state_buffer[self.state_buffer_pointer] = motor_packet
    self.state_buffer.copy_(torch.where(
      pending[None, :, None],
      motor_packet[None, :, :],
      self.state_buffer,
    ))
    self.imu_buffer_pointer = (
      self.imu_buffer_pointer + 1
    ) % self.imu_buffer.shape[0]
    self.imu_buffer[self.imu_buffer_pointer] = imu_packet
    self.imu_buffer.copy_(torch.where(
      pending[None, :, None],
      imu_packet[None, :, :],
      self.imu_buffer,
    ))
    self.initialized.fill_(True)

    env_ids = torch.arange(self.env.num_envs, device=self.env.device)
    state_index = (
      self.state_buffer_pointer - self.state_delay
    ).remainder(self.state_buffer.shape[0])
    imu_index = (
      self.imu_buffer_pointer - self.imu_delay
    ).remainder(self.imu_buffer.shape[0])
    delayed_state = self.state_buffer[state_index, env_ids]
    delayed_imu = self.imu_buffer[imu_index, env_ids]
    q_visible = delayed_state[:, :self.n]
    dq_visible = delayed_state[:, self.n : 2 * self.n]
    previous_action, previous_q_des = self.action.previous_feedback()
    response_error = previous_q_des - q_visible

    decay = math.exp(-self.env.step_dt / 0.8)
    self.integral.mul_(decay).add_(self.env.step_dt * response_error)
    self.integral.copy_(
      torch.maximum(
        torch.minimum(self.integral, self.integral_max), -self.integral_max
      )
    )
    channels = {
      "base_ang_vel": delayed_imu[:, :3],
      "projected_gravity": delayed_imu[:, 3:],
      "joint_pos": q_visible - self.robot.data.default_joint_pos,
      "joint_vel": dq_visible,
      "previous_action": previous_action,
      "response_error": response_error,
      "slow_integral": self.integral,
    }
    if tau_normalized is not None:
      channels["tau_est"] = delayed_state[:, 2 * self.n :]

    self.channels = channels
    self.last_update_step = step

  def get(self, channel: str) -> torch.Tensor:
    self.update()
    try:
      return self.channels[channel]
    except KeyError as exc:
      raise ValueError(f"Unknown ContactAdapt observation channel: {channel}") from exc


class contact_adapt_observation:
  """Observation facade sharing one delayed sensor packet per policy step."""

  def __init__(self, cfg, env: ManagerBasedRlEnv) -> None:
    config = cfg.params.get("observation_cfg")
    if not isinstance(config, ContactAdaptObservationCfg):
      raise TypeError("observation_cfg must be ContactAdaptObservationCfg")

    state = getattr(env, "_contact_adapt_observation_state", None)
    self.owns_reset = state is None
    if state is None:
      state = _ContactAdaptObservationState(env, config)
      setattr(env, "_contact_adapt_observation_state", state)
    elif state.config != config:
      raise RuntimeError("ContactAdapt observation terms must share one config")

    self.state = state

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if self.owns_reset:
      self.state.reset(env_ids)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    channel: str,
    observation_cfg: ContactAdaptObservationCfg,
  ) -> torch.Tensor:
    del env, observation_cfg
    return self.state.get(channel)


def contact_adapt_privileged_plant(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Expose plant state to the critic only, in frozen joint order."""
  fields = (
    "q_encoder",
    "dq_encoder",
    "tau_request",
    "tau_motor",
    "tau_applied",
    "effective_tau_limit",
    "kp",
    "kd",
    "strength",
    "static_zero",
    "load_deflection",
    "lag_s",
  )
  blocks = []
  actuators = _contact_actuators(env)
  n = len(env.scene["robot"].joint_names)
  for field in fields:
    out = torch.zeros(env.num_envs, n, device=env.device)
    for actuator in actuators:
      out[:, actuator.target_ids] = getattr(actuator, field)

    blocks.append(out)

  action = env.action_manager.get_term("joint_pos")
  assert isinstance(action, ContactAdaptFullTargetAction)
  blocks.append(action.action_delay_frames[:, None].float() / 2.0)
  return torch.cat(blocks, dim=-1)
