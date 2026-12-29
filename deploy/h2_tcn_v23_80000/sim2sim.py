#!/usr/bin/env python3
"""Run a metadata-described H2 TCN policy in MuJoCo."""

from __future__ import annotations

import argparse
import csv
import json
import signal
import time
from pathlib import Path

import glfw
import mujoco
import numpy as np

if __package__:
  from .motion import load_motion, quat_matrix, save_binary
  from .runtime import H2Tcn80000OnnxPolicy
else:
  from motion import load_motion, quat_matrix, save_binary
  from runtime import H2Tcn80000OnnxPolicy


HERE = Path(__file__).resolve().parent
DEFAULT_MODEL = HERE / "model/scene_h2.xml"
DEFAULT_MOTION = HERE / "motions/normal_walk.npz"
DEFAULT_POLICY = HERE / "policy.onnx"
REF_PREFIX = "ref_"
SKELETON_EDGES = (
  ("pelvis", "left_hip_roll_link"),
  ("left_hip_roll_link", "left_knee_link"),
  ("left_knee_link", "left_ankle_roll_link"),
  ("pelvis", "right_hip_roll_link"),
  ("right_hip_roll_link", "right_knee_link"),
  ("right_knee_link", "right_ankle_roll_link"),
  ("pelvis", "torso_link"),
  ("torso_link", "left_shoulder_roll_link"),
  ("left_shoulder_roll_link", "left_elbow_link"),
  ("left_elbow_link", "left_wrist_yaw_link"),
  ("torso_link", "right_shoulder_roll_link"),
  ("right_shoulder_roll_link", "right_elbow_link"),
  ("right_elbow_link", "right_wrist_yaw_link"),
)
SKELETON_BODIES = tuple(dict.fromkeys(name for edge in SKELETON_EDGES for name in edge))


def _sphere(scene, position: np.ndarray, radius: float, rgba: np.ndarray) -> None:
  if scene.ngeom >= scene.maxgeom:
    return

  mujoco.mjv_initGeom(
    scene.geoms[scene.ngeom],
    mujoco.mjtGeom.mjGEOM_SPHERE,
    np.array([radius, 0.0, 0.0]),
    position,
    np.eye(3).reshape(-1),
    rgba,
  )
  scene.ngeom += 1


def _capsule(
  scene, begin: np.ndarray, end: np.ndarray, radius: float, rgba: np.ndarray
) -> None:
  if scene.ngeom >= scene.maxgeom:
    return

  geom = scene.geoms[scene.ngeom]
  mujoco.mjv_initGeom(
    geom,
    mujoco.mjtGeom.mjGEOM_CAPSULE,
    np.zeros(3),
    np.zeros(3),
    np.eye(3).reshape(-1),
    rgba,
  )
  mujoco.mjv_connector(
    geom, mujoco.mjtGeom.mjGEOM_CAPSULE, radius, begin, end
  )
  scene.ngeom += 1


def _ids(model: mujoco.MjModel, joint_names: tuple[str, ...]) -> tuple[np.ndarray, ...]:
  joint_ids = np.asarray([model.joint(name).id for name in joint_names])
  qpos = model.jnt_qposadr[joint_ids]
  qvel = model.jnt_dofadr[joint_ids]
  actuator = np.empty(len(joint_names), dtype=np.int32)
  for index, joint_id in enumerate(joint_ids):
    matches = np.flatnonzero(model.actuator_trnid[:, 0] == joint_id)
    if matches.size != 1:
      raise ValueError(f"Expected one actuator for {joint_names[index]}")

    actuator[index] = matches[0]

  return qpos, qvel, actuator


class Simulation:
  def __init__(self, args: argparse.Namespace) -> None:
    self.policy = H2Tcn80000OnnxPolicy(args.onnx, threads=args.threads)
    self.joint_count = len(self.policy.joint_names)
    n = self.joint_count
    self.q = slice(0, n)
    self.root_pos = slice(n, n + 3)
    self.root_quat = slice(n + 3, n + 7)
    self.root_lin_body = slice(n + 7, n + 10)
    self.root_ang_body = slice(n + 10, n + 13)
    self.gravity_body = slice(n + 13, n + 16)
    self.qdot = slice(n + 16, 2 * n + 16)
    self.lin_xy = slice(2 * n + 16, 2 * n + 18)
    self.yaw_rate = 2 * n + 18
    self.raw_root_z = 2 * n + 19
    self.yaw = 2 * n + 20
    self.root_height = 2 * n + 21
    self.height_delta = 2 * n + 22
    self.root_vz = 2 * n + 23
    self.contacts = slice(2 * n + 24, 2 * n + 26)
    self.reference_rgba = np.array([0.65, 0.25, 1.0, args.ref_alpha])
    self.use_reference_mesh = args.ref_viz in ("mesh", "both")
    spec = mujoco.MjSpec.from_file(str(args.model.resolve()))
    if self.use_reference_mesh:
      reference_spec = mujoco.MjSpec.from_file(str(args.model.resolve()))
      reference_floor = reference_spec.geom("floor")
      if reference_floor is not None:
        reference_spec.delete(reference_floor)

      reference_frame = spec.worldbody.add_frame(name="reference_robot_frame")
      spec.attach(reference_spec, prefix=REF_PREFIX, frame=reference_frame)

    self.model = spec.compile()
    self.model.opt.timestep = args.sim_dt
    if args.mjlab_plant:
      self.model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
      self.model.opt.iterations = 10
      self.model.opt.ls_iterations = 20
      self.model.opt.ccd_iterations = 500

    self.data = mujoco.MjData(self.model)
    self.reference_data = mujoco.MjData(self.model)
    self.motion = load_motion(
      args.motion,
      args.model,
      self.policy.joint_names,
      args.clip,
      args.start_time,
      args.duration,
      ground_align=not args.exact_root_height,
    )
    if args.export_motion is not None:
      save_binary(self.motion, args.export_motion)

    self.qpos_ids, self.qvel_ids, self.actuator_ids = _ids(
      self.model, self.policy.joint_names
    )
    self.explicit_pd = args.explicit_pd
    if self.explicit_pd:
      self.kp = np.asarray(
        [float(value) for value in self.policy.metadata["joint_stiffness"].split(",")]
      )
      self.kd = np.asarray(
        [float(value) for value in self.policy.metadata["joint_damping"].split(",")]
      )
      if self.kp.shape != (n,) or self.kd.shape != (n,):
        raise ValueError(f"ONNX PD metadata must contain {n} values")

      held_head_names = tuple(
        name for name in ("head_pitch_joint", "head_yaw_joint")
        if name not in self.policy.joint_names
      )
      self.head_qpos_ids = np.asarray([
        self.model.jnt_qposadr[self.model.joint(name).id]
        for name in held_head_names
      ])
      self.head_qvel_ids = np.asarray([
        self.model.jnt_dofadr[self.model.joint(name).id]
        for name in held_head_names
      ])
      self.head_actuator_ids = np.asarray([
        np.flatnonzero(
          self.model.actuator_trnid[:, 0] == self.model.joint(name).id
        )[0]
        for name in held_head_names
      ], dtype=np.int32)

    self.model.dof_armature[self.qvel_ids] = 0.01
    root_joint = self.model.joint("floating_base_joint").id
    self.root_qpos = int(self.model.jnt_qposadr[root_joint])
    self.root_qvel = int(self.model.jnt_dofadr[root_joint])
    self.pelvis = self.model.body("pelvis").id
    if self.policy.observations.is_h2_real_obs_v1:
      self.imu_quat_adr = int(self.model.sensor_adr[self.model.sensor("imu_quat").id])
      gyro_name = "imu_ang_vel" if mujoco.mj_name2id(
        self.model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_ang_vel"
      ) >= 0 else "imu_gyro"
      self.imu_gyro_adr = int(self.model.sensor_adr[self.model.sensor(gyro_name).id])

    if self.use_reference_mesh:
      reference_root_joint = self.model.joint(f"{REF_PREFIX}floating_base_joint").id
      self.reference_root_qpos = int(self.model.jnt_qposadr[reference_root_joint])
      self.reference_root_qvel = int(self.model.jnt_dofadr[reference_root_joint])
      self.reference_qpos_ids = np.asarray([
        self.model.jnt_qposadr[self.model.joint(f"{REF_PREFIX}{name}").id]
        for name in self.policy.joint_names
      ])
      self.reference_qvel_ids = np.asarray([
        self.model.jnt_dofadr[self.model.joint(f"{REF_PREFIX}{name}").id]
        for name in self.policy.joint_names
      ])
      for geom_id in range(self.model.ngeom):
        body_name = self.model.body(self.model.geom_bodyid[geom_id]).name
        if body_name.startswith(REF_PREFIX):
          self.model.geom_rgba[geom_id] = self.reference_rgba
          self.model.geom_contype[geom_id] = 0
          self.model.geom_conaffinity[geom_id] = 0
    self.physics_steps = int(round(self.policy.control_dt / args.sim_dt))
    if not np.isclose(self.physics_steps * args.sim_dt, self.policy.control_dt):
      raise ValueError("control_dt must be an integer multiple of sim_dt")

    self.last_action = np.zeros(n, dtype=np.float32)
    self.q_command = self.motion.frames[0, self.q].copy()
    self.filtered_joint_velocity: np.ndarray | None = None
    self.actual_yaw_anchor: float | None = None
    self.reference_yaw_anchor: float | None = None
    self.args = args
    self.ref_body_ids = {
      name: self.model.body(name).id for name in SKELETON_BODIES
    }
    self.step_index = 0
    self.executed_steps = 0
    self.min_pelvis_z = np.inf
    self.joint_rms: list[float] = []
    self.leg_rms: list[float] = []
    self.root_xy_error: list[float] = []
    self.root_height_error: list[float] = []
    self.observation_trace = None
    if args.obs_csv is not None:
      self.observation_trace = args.obs_csv.open("w", newline="")
      self.observation_writer = csv.writer(self.observation_trace)
      self.observation_writer.writerow(
        ("step", "sim_time_s", "reference_step")
        + tuple(f"obs_{index}" for index in range(self.policy.observations.input_size))
      )

    self.reset()

  def close(self) -> None:
    if self.observation_trace is not None:
      self.observation_trace.close()

  def reset(self, *, reset_counter: bool = True) -> None:
    frame = self.motion.frames[0]
    mujoco.mj_resetData(self.model, self.data)
    self.data.qpos[self.root_qpos : self.root_qpos + 3] = frame[self.root_pos]
    self.data.qpos[self.root_qpos + 3 : self.root_qpos + 7] = frame[self.root_quat]
    self.data.qpos[self.qpos_ids] = frame[self.q]
    qpos_first = self.data.qpos.copy()
    second = self.motion.frames[1]
    self.data.qpos[self.root_qpos : self.root_qpos + 3] = second[self.root_pos]
    self.data.qpos[self.root_qpos + 3 : self.root_qpos + 7] = second[self.root_quat]
    self.data.qpos[self.qpos_ids] = second[self.q]
    qpos_second = self.data.qpos.copy()
    mujoco.mj_differentiatePos(
      self.model,
      self.data.qvel,
      self.policy.control_dt,
      qpos_first,
      qpos_second,
    )
    self.data.qpos[:] = qpos_first
    self.last_action.fill(0.0)
    self.q_command = frame[self.q].copy()
    self.filtered_joint_velocity = None
    self.actual_yaw_anchor = None
    self.reference_yaw_anchor = None
    self.step_index = 0
    if reset_counter:
      self.executed_steps = 0
      self.min_pelvis_z = np.inf
      self.joint_rms.clear()
      self.leg_rms.clear()
      self.root_xy_error.clear()
      self.root_height_error.clear()

    self._set_reference(frame)
    mujoco.mj_forward(self.model, self.data)
    self.min_pelvis_z = min(
      self.min_pelvis_z, float(self.data.qpos[self.root_qpos + 2])
    )
    for _ in range(self.args.settle_steps):
      self._advance(frame[self.q])

    self.sensor_start_time = float(self.data.time)

  def _frame(self, index: int) -> int:
    if self.args.loop:
      return index % self.motion.length

    return min(index, self.motion.length - 1)

  def _reference(self, offset: int = 0) -> np.ndarray:
    return self.motion.frames[self._frame(self.step_index + offset)]

  def _terms(self) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    reference = self._reference()
    if self.step_index:
      raw_q = reference[self.q]
      self.q_command += np.clip(raw_q - self.q_command, -0.12, 0.12)

    velocity = np.empty(6, dtype=np.float64)
    mujoco.mj_objectVelocity(
      self.model, self.data, mujoco.mjtObj.mjOBJ_XBODY, self.pelvis, velocity, 1
    )
    base_ang_vel = velocity[:3]
    base_lin_vel = velocity[3:]
    if self.policy.observations.is_h2_real_obs_v1:
      quat = self.data.sensordata[self.imu_quat_adr : self.imu_quat_adr + 4]
      base_ang_vel = self.data.sensordata[
        self.imu_gyro_adr : self.imu_gyro_adr + 3
      ]
    else:
      quat = self.data.qpos[self.root_qpos + 3 : self.root_qpos + 7]

    rotation = np.empty(9, dtype=np.float64)
    mujoco.mju_quat2Mat(rotation, quat)
    rotation = rotation.reshape(3, 3)
    gravity = rotation.T @ np.array([0.0, 0.0, -1.0])
    heading = float(np.arctan2(rotation[1, 0], rotation[0, 0]))
    future_q = tuple(
      self._reference(offset)[self.q]
      for offset in self.policy.observations.future_frames
    )
    command = self.policy.observations.command(
      self.q_command,
      future_q,
      reference[self.lin_xy],
      float(reference[self.yaw_rate]),
      float(reference[self.raw_root_z]),
      self.policy.joint_names,
      root_angular_velocity_body=reference[self.root_ang_body],
      root_vertical_velocity=float(reference[self.root_vz]),
      reference_projected_gravity_xy=reference[self.gravity_body][:2],
      root_height_delta=float(reference[self.height_delta]),
    )
    joint_velocity = self.data.qvel[self.qvel_ids].astype(np.float32)
    inekf_aux = None
    if self.policy.observations.is_h2_real_obs_v1:
      if self.filtered_joint_velocity is None:
        self.filtered_joint_velocity = joint_velocity.copy()
      else:
        alpha = 1.0 - np.exp(
          -2.0
          * np.pi
          * self.policy.observations.joint_velocity_filter_cutoff_hz
          * self.policy.control_dt
        )
        self.filtered_joint_velocity += alpha * (
          joint_velocity - self.filtered_joint_velocity
        )

      joint_velocity = self.filtered_joint_velocity
      if self.actual_yaw_anchor is None or self.reference_yaw_anchor is None:
        self.actual_yaw_anchor = heading
        self.reference_yaw_anchor = float(reference[self.yaw])

      actual_delta = heading - self.actual_yaw_anchor
      reference_delta = float(reference[self.yaw]) - self.reference_yaw_anchor
      relative_yaw_error = np.arctan2(
        np.sin(actual_delta - reference_delta),
        np.cos(actual_delta - reference_delta),
      )
      inekf_aux = self.policy.observations.inekf_aux(
        base_lin_vel,
        float(relative_yaw_error),
        True,
      )

    tracking = self.policy.observations.tracking_errors(
      self.data.qpos[self.root_qpos : self.root_qpos + 2],
      reference[self.root_pos][:2],
      float(reference[self.yaw]),
      heading,
      float(self.data.qpos[self.root_qpos + 2]),
      float(reference[self.root_height]),
      float(self.motion.frames[0, self.root_height]),
      float(reference[self.height_delta]),
      gravity[:2],
      reference[self.gravity_body][:2],
    )
    root_targets = self.policy.observations.root_targets(
      reference[self.root_ang_body],
      reference[self.root_height],
      reference[self.height_delta],
      reference[self.root_vz],
      reference[self.gravity_body][:2],
      reference[self.contacts],
    )
    terms = self.policy.observations.terms(
      base_ang_vel,
      gravity,
      command,
      self.data.qpos[self.qpos_ids],
      joint_velocity,
      self.last_action,
      self.policy.joint_names,
      base_linear_velocity=base_lin_vel,
      tracking_errors=tracking,
      root_targets=root_targets,
      rgmt_command_context=None,
      inekf_aux=inekf_aux,
    )
    return terms, self.q_command, reference[self.qdot]

  def _advance(self, q_des: np.ndarray) -> None:
    for _ in range(self.physics_steps):
      self.data.ctrl[:] = 0.0
      if self.explicit_pd:
        torque = self.kp * (q_des - self.data.qpos[self.qpos_ids]) \
          - self.kd * self.data.qvel[self.qvel_ids]
        limits = self.model.actuator_ctrlrange[self.actuator_ids]
        self.data.ctrl[self.actuator_ids] = np.clip(
          torque, limits[:, 0], limits[:, 1]
        )
        if self.head_actuator_ids.size:
          head_torque = -50.0 * self.data.qpos[self.head_qpos_ids] \
            - 5.0 * self.data.qvel[self.head_qvel_ids]
          head_limits = self.model.actuator_ctrlrange[self.head_actuator_ids]
          self.data.ctrl[self.head_actuator_ids] = np.clip(
            head_torque, head_limits[:, 0], head_limits[:, 1]
          )
      else:
        self.data.ctrl[self.actuator_ids] = q_des

      mujoco.mj_step(self.model, self.data)
      self.min_pelvis_z = min(
        self.min_pelvis_z, float(self.data.qpos[self.root_qpos + 2])
      )

    if self.policy.observations.is_h2_real_obs_v1:
      mujoco.mj_forward(self.model, self.data)

  def _set_reference(self, frame: np.ndarray) -> None:
    mujoco.mj_resetData(self.model, self.reference_data)
    self.reference_data.qpos[self.root_qpos : self.root_qpos + 3] = frame[
      self.root_pos
    ]
    self.reference_data.qpos[self.root_qpos + 3 : self.root_qpos + 7] = frame[
      self.root_quat
    ]
    self.reference_data.qpos[self.qpos_ids] = frame[self.q]
    mujoco.mj_forward(self.model, self.reference_data)
    if self.use_reference_mesh:
      offset = np.asarray(self.args.ref_offset)
      self.data.qpos[
        self.reference_root_qpos : self.reference_root_qpos + 3
      ] = frame[self.root_pos] + offset
      self.data.qpos[
        self.reference_root_qpos + 3 : self.reference_root_qpos + 7
      ] = frame[self.root_quat]
      self.data.qpos[self.reference_qpos_ids] = frame[self.q]
      self.data.qvel[self.reference_root_qvel : self.reference_root_qvel + 6] = 0.0
      self.data.qvel[self.reference_qvel_ids] = 0.0
      mujoco.mj_forward(self.model, self.data)

  def draw_reference(self, scene) -> None:
    if self.args.ref_viz not in ("skeleton", "both"):
      return

    offset = np.asarray(self.args.skeleton_offset)
    positions = {
      name: self.reference_data.xpos[body_id].copy() + offset
      for name, body_id in self.ref_body_ids.items()
    }
    for begin, end in SKELETON_EDGES:
      _capsule(
        scene, positions[begin], positions[end], 0.02, self.reference_rgba
      )

    torso_id = self.ref_body_ids["torso_link"]
    head = positions["torso_link"] + self.reference_data.xmat[torso_id].reshape(3, 3) @ np.array(
      [0.01, 0.0, 0.55]
    )
    _capsule(
      scene, positions["torso_link"], head, 0.02, self.reference_rgba
    )
    _sphere(scene, head, 0.09, self.reference_rgba)
    for position in positions.values():
      _sphere(scene, position, 0.03, self.reference_rgba)

  def step(self) -> None:
    if self.args.loop and self.step_index >= self.motion.length:
      self.reset(reset_counter=False)

    reference = self._reference()
    joint_error = self.data.qpos[self.qpos_ids] - reference[self.q]
    self.joint_rms.append(float(np.sqrt(np.mean(np.square(joint_error)))))
    self.leg_rms.append(float(np.sqrt(np.mean(np.square(joint_error[:12])))))
    self.root_xy_error.append(float(np.linalg.norm(
      self.data.qpos[self.root_qpos : self.root_qpos + 2]
      - reference[self.root_pos][:2]
    )))
    self.root_height_error.append(float(
      self.data.qpos[self.root_qpos + 2] - reference[self.root_height]
    ))
    terms, q_ref, dq_ref = self._terms()
    action = self.policy.infer(terms, reset=self.step_index == 0)
    if self.observation_trace is not None:
      expected_time = self.step_index * self.policy.control_dt
      sensor_time = float(self.data.time) - self.sensor_start_time
      if abs(sensor_time - expected_time) > 1.0e-6:
        raise RuntimeError("H2 sim2sim sensor/reference timestamps diverged")

      self.observation_writer.writerow(
        (self.step_index, sensor_time, self._frame(self.step_index))
        + tuple(self.policy.last_observation)
      )

    targets = self.policy.joint_targets(
      action, q_ref, dq_ref, self.policy.joint_names
    )
    self._advance(targets.position)
    self.last_action = targets.action
    self.step_index += 1
    self.executed_steps += 1
    self._set_reference(self._reference())

  def summary(self) -> dict[str, object]:
    def stats(values: list[float]) -> dict[str, float]:
      array = np.asarray(values, dtype=np.float64)
      return {
        "mean": float(np.mean(array)),
        "p95": float(np.quantile(array, 0.95)),
        "max": float(np.max(array)),
      }

    return {
      "motion": self.motion.name,
      "policy": str(self.args.onnx.resolve()),
      "model": str(self.args.model.resolve()),
      "joint_count": self.joint_count,
      "steps": self.executed_steps,
      "simulated_s": self.executed_steps * self.policy.control_dt,
      "min_base_z_m": float(self.min_pelvis_z),
      "final_base_z_m": float(self.data.qpos[self.root_qpos + 2]),
      "joint_rms_rad": stats(self.joint_rms),
      "leg_rms_rad": stats(self.leg_rms),
      "root_xy_error_m": stats(self.root_xy_error),
      "root_height_signed_error_m": stats(self.root_height_error),
    }

  def write_summary(self) -> None:
    if self.args.metrics_json is None:
      return

    self.args.metrics_json.parent.mkdir(parents=True, exist_ok=True)
    self.args.metrics_json.write_text(
      json.dumps(self.summary(), indent=2, ensure_ascii=False) + "\n"
    )


def run_viewer(simulation: Simulation, max_steps: int, realtime: bool) -> None:
  if not glfw.init():
    raise RuntimeError("GLFW initialization failed")

  window = glfw.create_window(
    simulation.args.window_width,
    simulation.args.window_height,
    "H2 31D JSONL sim2sim",
    None,
    None,
  )
  if window is None:
    glfw.terminate()
    raise RuntimeError("GLFW window creation failed")

  glfw.make_context_current(window)
  glfw.swap_interval(1)
  camera = mujoco.MjvCamera()
  option = mujoco.MjvOption()
  scene = mujoco.MjvScene(simulation.model, maxgeom=2000)
  context = mujoco.MjrContext(
    simulation.model, mujoco.mjtFontScale.mjFONTSCALE_150
  )
  mujoco.mjv_defaultCamera(camera)
  camera.type = mujoco.mjtCamera.mjCAMERA_TRACKING
  camera.trackbodyid = simulation.pelvis
  camera.distance = 3.0
  last_cursor = list(glfw.get_cursor_pos(window))

  def move_camera(_window: object, cursor_x: float, cursor_y: float) -> None:
    delta_x = cursor_x - last_cursor[0]
    delta_y = cursor_y - last_cursor[1]
    last_cursor[:] = (cursor_x, cursor_y)
    left = glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS
    right = glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_RIGHT) == glfw.PRESS
    middle = glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_MIDDLE) == glfw.PRESS
    if not (left or right or middle):
      return

    _, window_height = glfw.get_window_size(window)
    if window_height <= 0:
      return

    shift = (
      glfw.get_key(window, glfw.KEY_LEFT_SHIFT) == glfw.PRESS
      or glfw.get_key(window, glfw.KEY_RIGHT_SHIFT) == glfw.PRESS
    )
    if middle:
      action = mujoco.mjtMouse.mjMOUSE_ZOOM
    elif right:
      action = (
        mujoco.mjtMouse.mjMOUSE_MOVE_H
        if shift
        else mujoco.mjtMouse.mjMOUSE_MOVE_V
      )
    else:
      action = (
        mujoco.mjtMouse.mjMOUSE_ROTATE_H
        if shift
        else mujoco.mjtMouse.mjMOUSE_ROTATE_V
      )

    mujoco.mjv_moveCamera(
      simulation.model,
      action,
      delta_x / window_height,
      delta_y / window_height,
      scene,
      camera,
    )

  def zoom_camera(_window: object, _x_offset: float, y_offset: float) -> None:
    mujoco.mjv_moveCamera(
      simulation.model,
      mujoco.mjtMouse.mjMOUSE_ZOOM,
      0.0,
      -0.05 * y_offset,
      scene,
      camera,
    )

  glfw.set_cursor_pos_callback(window, move_camera)
  glfw.set_scroll_callback(window, zoom_camera)
  playing = True
  mouse_was_down = False
  space_was_down = False
  video_writer = None
  video_stride = 1
  if simulation.args.video is not None:
    import imageio.v2 as imageio

    simulation.args.video.parent.mkdir(parents=True, exist_ok=True)
    video_writer = imageio.get_writer(
      simulation.args.video,
      fps=simulation.args.video_fps,
      codec="libx264",
      quality=8,
      pixelformat="yuv420p",
      macro_block_size=2,
    )
    video_stride = max(1, int(round(
      1.0 / (simulation.policy.control_dt * simulation.args.video_fps)
    )))

  try:
    while not glfw.window_should_close(window):
      start = time.perf_counter()
      if playing:
        if simulation.executed_steps < max_steps:
          simulation.step()
        else:
          playing = False

      width, height = glfw.get_framebuffer_size(window)
      viewport = mujoco.MjrRect(0, 0, width, height)
      mujoco.mjv_updateScene(
        simulation.model,
        simulation.data,
        option,
        None,
        camera,
        mujoco.mjtCatBit.mjCAT_ALL,
        scene,
      )
      simulation.draw_reference(scene)
      mujoco.mjr_render(viewport, scene, context)
      button = mujoco.MjrRect(20, height - 70, 170, 50)
      mujoco.mjr_label(
        button,
        mujoco.mjtFont.mjFONT_BIG,
        "PAUSE" if playing else "START",
        0.10,
        0.32 if playing else 0.18,
        0.16 if playing else 0.52,
        0.92,
        1.0,
        1.0,
        1.0,
        context,
      )
      mujoco.mjr_text(
        mujoco.mjtFont.mjFONT_BIG,
        "PAUSE" if playing else "START",
        context,
        0.025,
        0.92,
        1.0,
        1.0,
        1.0,
      )
      status = (
        f"t={simulation.executed_steps * simulation.policy.control_dt:.2f}s  "
        f"base_z={simulation.data.qpos[simulation.root_qpos + 2]:.3f}m  "
        f"leg_rms={simulation.leg_rms[-1] if simulation.leg_rms else 0.0:.3f}rad"
      )
      mujoco.mjr_text(
        mujoco.mjtFont.mjFONT_NORMAL,
        status,
        context,
        0.025,
        0.04,
        1.0,
        1.0,
        1.0,
      )
      if (
        video_writer is not None
        and simulation.executed_steps % video_stride == 0
      ):
        pixels = np.empty((height, width, 3), dtype=np.uint8)
        mujoco.mjr_readPixels(pixels, None, viewport, context)
        video_writer.append_data(np.flipud(pixels))

      glfw.swap_buffers(window)
      glfw.poll_events()

      if video_writer is not None and simulation.executed_steps >= max_steps:
        glfw.set_window_should_close(window, True)

      mouse_down = glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS
      if mouse_down and not mouse_was_down:
        cursor_x, cursor_y = glfw.get_cursor_pos(window)
        window_width, window_height = glfw.get_window_size(window)
        pixel_x = cursor_x * width / window_width
        pixel_y = height - cursor_y * height / window_height
        if (
          button.left <= pixel_x <= button.left + button.width
          and button.bottom <= pixel_y <= button.bottom + button.height
        ):
          playing = not playing

      mouse_was_down = mouse_down
      space_down = glfw.get_key(window, glfw.KEY_SPACE) == glfw.PRESS
      if space_down and not space_was_down:
        playing = not playing

      space_was_down = space_down
      if realtime and playing:
        remaining = simulation.policy.control_dt - (time.perf_counter() - start)
        if remaining > 0.0:
          time.sleep(remaining)
      else:
        time.sleep(0.01)
  finally:
    if video_writer is not None:
      video_writer.close()

    context.free()
    glfw.destroy_window(window)
    glfw.terminate()


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--onnx", type=Path, default=DEFAULT_POLICY)
  parser.add_argument("--motion", type=Path, default=DEFAULT_MOTION)
  parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
  parser.add_argument("--clip", type=int, default=0)
  parser.add_argument("--start-time", type=float, default=0.0)
  parser.add_argument("--duration", type=float)
  parser.add_argument("--exact-root-height", action="store_true")
  parser.add_argument("--sim-dt", type=float, default=0.005)
  parser.add_argument("--mjlab-plant", action="store_true")
  parser.add_argument("--explicit-pd", action="store_true")
  parser.add_argument("--settle-steps", type=int, default=0)
  parser.add_argument("--threads", type=int, default=1)
  parser.add_argument("--loop", action="store_true")
  parser.add_argument("--headless", action="store_true")
  parser.add_argument("--max-steps", type=int)
  parser.add_argument("--no-realtime", action="store_true")
  parser.add_argument("--export-motion", type=Path)
  parser.add_argument("--ref-viz", choices=("mesh", "skeleton", "both"), default="both")
  parser.add_argument("--ref-offset", type=float, nargs=3, default=(0.0, 1.2, 0.0))
  parser.add_argument("--skeleton-offset", type=float, nargs=3, default=(0.0, -1.2, 0.0))
  parser.add_argument("--ref-alpha", type=float, default=0.28)
  parser.add_argument("--obs-csv", type=Path)
  parser.add_argument("--metrics-json", type=Path)
  parser.add_argument("--video", type=Path)
  parser.add_argument("--video-fps", type=float, default=25.0)
  parser.add_argument("--window-width", type=int, default=960)
  parser.add_argument("--window-height", type=int, default=720)
  return parser.parse_args()


def main() -> int:
  def stop_simulation(_signum, _frame) -> None:
    raise SystemExit(0)

  signal.signal(signal.SIGTERM, stop_simulation)
  args = parse_args()
  simulation = Simulation(args)
  max_steps = (
    args.max_steps
    if args.max_steps is not None
    else (2**63 - 1 if args.loop else simulation.motion.length)
  )
  print(
    f"[sim2sim] clip={simulation.motion.name} frames={simulation.motion.length} "
    f"model={args.model.resolve()}"
  )

  try:
    if args.headless:
      for _ in range(max_steps):
        simulation.step()

      print(
        f"[sim2sim] done steps={simulation.executed_steps} "
        f"pelvis_z={simulation.data.qpos[simulation.root_qpos + 2]:.9f} "
        f"min_pelvis_z={simulation.min_pelvis_z:.9f} "
        f"joint_pos_l1={np.abs(simulation.data.qpos[simulation.qpos_ids]).sum():.9f} "
        f"joint_vel_l1={np.abs(simulation.data.qvel[simulation.qvel_ids]).sum():.9f} "
        f"action_l1={np.abs(simulation.last_action).sum():.9f}"
      )
      return 0

    run_viewer(simulation, max_steps, not args.no_realtime)
  finally:
    if simulation.executed_steps:
      simulation.write_summary()

    simulation.close()

  return 0


if __name__ == "__main__":
  raise SystemExit(main())
