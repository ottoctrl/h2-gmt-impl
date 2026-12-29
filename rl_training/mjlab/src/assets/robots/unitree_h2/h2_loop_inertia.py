"""Reduce H2_loop rigid-body inertias onto the matching serial topology."""

from __future__ import annotations

import math

import mujoco
import numpy as np

from .h2_loop_constants import get_h2_loop_spec, project_h2_loop_home


H2_LOOP_ONLY_INERTIA_TARGETS = {
  "left_ankle_A_link": "left_knee_link",
  "left_ankle_loop_rod": "left_knee_link",
  "left_knee_motor_link": "left_hip_yaw_link",
  "left_knee_loop_rod": "left_hip_yaw_link",
  "right_ankle_A_link": "right_knee_link",
  "right_ankle_loop_rod": "right_knee_link",
  "right_knee_motor_link": "right_hip_yaw_link",
  "right_knee_loop_rod": "right_hip_yaw_link",
  "torso_constraint_R_link": "torso_link",
  "right_waist_loop_rod": "torso_link",
  "torso_constraint_L_link": "torso_link",
  "left_waist_loop_rod": "torso_link",
}


def _principal_inertial(
  model: mujoco.MjModel,
  data: mujoco.MjData,
  target_id: int,
  source_ids: tuple[int, ...],
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
  target_rotation = data.xmat[target_id].reshape(3, 3)
  target_origin = data.xpos[target_id]
  masses = model.body_mass[np.asarray(source_ids)]
  centers = []
  center_inertias = []
  for source_id in source_ids:
    center = target_rotation.T @ (data.xipos[source_id] - target_origin)
    inertial_rotation = data.ximat[source_id].reshape(3, 3)
    world_inertia = (
      inertial_rotation
      @ np.diag(model.body_inertia[source_id])
      @ inertial_rotation.T
    )
    centers.append(center)
    center_inertias.append(
      target_rotation.T @ world_inertia @ target_rotation
    )

  total_mass = float(masses.sum())
  center_of_mass = np.average(np.asarray(centers), axis=0, weights=masses)
  combined_inertia = np.zeros((3, 3), dtype=np.float64)
  for mass, center, center_inertia in zip(
    masses, centers, center_inertias, strict=True
  ):
    displacement = center - center_of_mass
    combined_inertia += center_inertia + mass * (
      np.dot(displacement, displacement) * np.eye(3)
      - np.outer(displacement, displacement)
    )

  principal_moments, principal_axes = np.linalg.eigh(combined_inertia)
  if np.linalg.det(principal_axes) < 0.0:
    principal_axes[:, 0] *= -1.0

  inertial_quat = np.empty(4, dtype=np.float64)
  mujoco.mju_mat2Quat(inertial_quat, principal_axes.reshape(-1))
  return total_mass, center_of_mass, principal_moments, inertial_quat


def apply_h2_loop_full_body_inertials(spec: mujoco.MjSpec) -> None:
  """Copy common inertias and merge loop-only links at the shared home pose."""
  loop_model = get_h2_loop_spec().compile()
  loop_data = mujoco.MjData(loop_model)
  loop_data.qpos[:] = project_h2_loop_home(loop_model)
  mujoco.mj_forward(loop_model, loop_data)

  serial_model = spec.compile()
  serial_names = {
    serial_model.body(index).name.rsplit("/", 1)[-1]
    for index in range(1, serial_model.nbody)
  }
  loop_names = {
    loop_model.body(index).name.rsplit("/", 1)[-1]
    for index in range(1, loop_model.nbody)
  }
  loop_only_names = loop_names - serial_names
  if loop_only_names != set(H2_LOOP_ONLY_INERTIA_TARGETS):
    raise RuntimeError(
      "H2_loop-only body mapping is stale: "
      f"expected {sorted(H2_LOOP_ONLY_INERTIA_TARGETS)}, "
      f"got {sorted(loop_only_names)}"
    )

  extras_by_target: dict[str, list[int]] = {}
  for source_name, target_name in H2_LOOP_ONLY_INERTIA_TARGETS.items():
    extras_by_target.setdefault(target_name, []).append(
      int(loop_model.body(source_name).id)
    )

  spec_bodies = {body.name: body for body in spec.bodies}
  for name in sorted(serial_names):
    body = spec_bodies[name]
    source_id = int(loop_model.body(name).id)
    extras = extras_by_target.get(name, [])
    body.explicitinertial = True
    if extras:
      mass, center, inertia, quat = _principal_inertial(
        loop_model,
        loop_data,
        source_id,
        (source_id, *extras),
      )
      body.mass = mass
      body.ipos[:] = center
      body.inertia[:] = inertia
      body.iquat[:] = quat
    else:
      body.mass = float(loop_model.body_mass[source_id])
      body.ipos[:] = loop_model.body_ipos[source_id]
      body.inertia[:] = loop_model.body_inertia[source_id]
      body.iquat[:] = loop_model.body_iquat[source_id]

  aligned_model = spec.compile()
  aligned_mass = float(aligned_model.body_mass.sum())
  loop_mass = float(loop_model.body_mass.sum())
  if not math.isclose(aligned_mass, loop_mass, abs_tol=1.0e-8):
    raise RuntimeError(
      f"Full-inertia serial H2 mass mismatch: {aligned_mass} != {loop_mass}"
    )
