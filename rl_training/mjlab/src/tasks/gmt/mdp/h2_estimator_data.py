"""Clean simulator samples for the H2 learned-estimator dataset."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity

from .h2_estimator_contract import (
  contact_and_slip_labels,
  h2_estimator_v1_schema,
  pack_h2_estimator_frame,
  pack_h2_estimator_target,
  root_linear_velocity_body,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


@dataclass(frozen=True)
class H2EstimatorSnapshot:
  """One aligned 200 Hz deployable frame and privileged target."""

  frame_with_torque: torch.Tensor
  frame_without_torque: torch.Tensor
  target: torch.Tensor
  imu_quaternion_wxyz: torch.Tensor
  joint_position: torch.Tensor
  joint_velocity: torch.Tensor
  joint_torque_estimate: torch.Tensor
  root_velocity_body: torch.Tensor
  foot_contact: torch.Tensor
  foot_slip: torch.Tensor
  normal_force_n: torch.Tensor
  tangential_speed_mps: torch.Tensor


class BatchedFirstOrderLowPass:
  """Exact first-order low-pass filter with explicit per-environment reset."""

  def __init__(
    self,
    *,
    num_envs: int,
    width: int,
    sample_dt_s: float,
    cutoff_hz: float,
    device: torch.device | str,
  ) -> None:
    if num_envs <= 0 or width <= 0:
      raise ValueError("Low-pass dimensions must be positive")

    if sample_dt_s <= 0.0 or cutoff_hz <= 0.0:
      raise ValueError("Low-pass sample interval and cutoff must be positive")

    self.width = width
    self.alpha = 1.0 - math.exp(-2.0 * math.pi * cutoff_hz * sample_dt_s)
    self.value = torch.zeros(num_envs, width, device=device)
    self.initialized = torch.zeros(num_envs, dtype=torch.bool, device=device)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)

    self.initialized[env_ids] = False

  def update(self, sample: torch.Tensor) -> torch.Tensor:
    if sample.shape != self.value.shape:
      raise ValueError(
        f"Low-pass sample must have shape {self.value.shape}, got {sample.shape}"
      )

    if not torch.isfinite(sample).all():
      raise ValueError("Low-pass sample contains non-finite values")

    pending = ~self.initialized
    if torch.any(pending):
      self.value[pending] = sample[pending]
      self.initialized[pending] = True

    active = ~pending
    self.value[active] += self.alpha * (
      sample[active] - self.value[active]
    )
    return self.value


class H2EstimatorFrameBuilder:
  """Extract the frozen estimator contract from an H2 MJLab environment.

  The caller must invoke :meth:`capture` once per refreshed physics sample. The
  official v1 dataset uses flat ground, so contact normal force is ``abs(Fz)``
  and tangential foot speed is the world-frame XY speed.
  """

  _FOOT_SITE_NAMES = ("left_foot", "right_foot")

  def __init__(
    self,
    env: ManagerBasedRlEnv,
    *,
    joint_velocity_cutoff_hz: float = 30.0,
  ) -> None:
    schema = h2_estimator_v1_schema()
    expected_dt = float(schema["sample_dt_s"])
    actual_dt = float(env.physics_dt)
    if not math.isclose(actual_dt, expected_dt, rel_tol=0.0, abs_tol=1.0e-12):
      raise ValueError(
        f"Estimator capture requires physics_dt={expected_dt}, got {actual_dt}"
      )

    self.env = env
    self.robot: Entity = env.scene["robot"]
    self.joint_names = tuple(schema["joint_names"])
    actual_joint_names = tuple(self.robot.joint_names)
    if actual_joint_names != self.joint_names and not (
      len(actual_joint_names) == 31
      and tuple(name for name in actual_joint_names if name not in (
        "head_pitch_joint", "head_yaw_joint"
      )) == self.joint_names
    ):
      raise ValueError(
        "H2 simulator joint order differs from the frozen estimator schema"
      )

    self._body_joint_ids = torch.tensor(
      [actual_joint_names.index(name) for name in self.joint_names],
      device=env.device,
      dtype=torch.long,
    )
    self.actuator_names = tuple(self.robot.actuator_names)
    self.actuator_to_joint = tuple(
      self.actuator_names.index(name) for name in self.joint_names
    )
    self._actuator_to_joint_tensor = torch.tensor(
      self.actuator_to_joint,
      device=env.device,
      dtype=torch.long,
    )
    foot_site_ids, foot_site_names = self.robot.find_sites(
      self._FOOT_SITE_NAMES, preserve_order=True
    )
    if tuple(foot_site_names) != self._FOOT_SITE_NAMES:
      raise ValueError(
        f"Expected foot sites {self._FOOT_SITE_NAMES}, got {foot_site_names}"
      )

    self._foot_site_ids = torch.tensor(
      foot_site_ids,
      device=env.device,
      dtype=torch.long,
    )
    self._joint_velocity_filter = BatchedFirstOrderLowPass(
      num_envs=env.num_envs,
      width=len(self.joint_names),
      sample_dt_s=expected_dt,
      cutoff_hz=joint_velocity_cutoff_hz,
      device=env.device,
    )
    self._sample_dt = torch.full(
      (env.num_envs, 1),
      expected_dt,
      device=env.device,
    )

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    self._joint_velocity_filter.reset(env_ids)

  def _deployable_components(
    self, previous_action: torch.Tensor | None
  ) -> dict[str, torch.Tensor]:
    joint_velocity = torch.index_select(
      self.robot.data.joint_vel - self.robot.data.default_joint_vel,
      dim=1,
      index=self._body_joint_ids,
    )
    filtered_joint_velocity = self._joint_velocity_filter.update(joint_velocity)
    joint_position_offset = torch.index_select(
      self.robot.data.joint_pos - self.robot.data.default_joint_pos,
      dim=1,
      index=self._body_joint_ids,
    )
    if previous_action is None:
      previous_action = self.env.action_manager.action

    previous_action = torch.index_select(
      previous_action, dim=1, index=self._body_joint_ids
    )
    return {
      "imu_accelerometer": self.env.scene["robot/imu_lin_acc"].data,
      "imu_gyroscope": self.env.scene["robot/imu_ang_vel"].data,
      "projected_gravity": self.robot.data.projected_gravity_b,
      "joint_position_offset": joint_position_offset,
      "filtered_joint_velocity": filtered_joint_velocity,
      "previous_action": previous_action,
      "sample_dt": self._sample_dt,
    }

  def capture_deployable_frame(
    self, previous_action: torch.Tensor | None = None
  ) -> torch.Tensor:
    """Read only the no-torque inputs available to the deployed estimator."""
    return pack_h2_estimator_frame(
      **self._deployable_components(previous_action),
      joint_torque_estimate=None,
    )

  def capture(
    self, previous_action: torch.Tensor | None = None
  ) -> H2EstimatorSnapshot:
    """Capture one clean, aligned simulator sample and its training labels."""
    frame_kwargs = self._deployable_components(previous_action)
    torque_estimate = torch.index_select(
      self.robot.data.actuator_force,
      dim=1,
      index=self._actuator_to_joint_tensor,
    )
    frame_with_torque = pack_h2_estimator_frame(
      **frame_kwargs,
      joint_torque_estimate=torque_estimate,
    )
    frame_without_torque = pack_h2_estimator_frame(
      **frame_kwargs,
      joint_torque_estimate=None,
    )

    contact_data = self.env.scene["feet_ground_contact"].data
    pair_found = contact_data.found.to(dtype=frame_with_torque.dtype)
    normal_force_n = torch.abs(contact_data.force[..., 2])
    foot_velocity_world = torch.index_select(
      self.robot.data.site_lin_vel_w,
      dim=1,
      index=self._foot_site_ids,
    )
    tangential_speed_mps = torch.linalg.vector_norm(
      foot_velocity_world[..., :2], dim=2
    )
    foot_contact, foot_slip = contact_and_slip_labels(
      pair_found,
      normal_force_n,
      tangential_speed_mps,
    )
    root_velocity_body = root_linear_velocity_body(
      self.robot.data.root_link_quat_w,
      self.robot.data.root_link_lin_vel_w,
    )
    target = pack_h2_estimator_target(
      root_velocity_body=root_velocity_body,
      foot_contact=foot_contact,
      foot_slip=foot_slip,
    )
    return H2EstimatorSnapshot(
      frame_with_torque=frame_with_torque,
      frame_without_torque=frame_without_torque,
      target=target,
      imu_quaternion_wxyz=self.robot.data.root_link_quat_w,
      joint_position=torch.index_select(
        self.robot.data.joint_pos, dim=1, index=self._body_joint_ids
      ),
      joint_velocity=torch.index_select(
        self.robot.data.joint_vel, dim=1, index=self._body_joint_ids
      ),
      joint_torque_estimate=torque_estimate,
      root_velocity_body=root_velocity_body,
      foot_contact=foot_contact,
      foot_slip=foot_slip,
      normal_force_n=normal_force_n,
      tangential_speed_mps=tangential_speed_mps,
    )
