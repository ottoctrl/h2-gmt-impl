"""Closed-loop Unitree H2 plant with a 31-joint policy interface."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import mujoco
import numpy as np
import torch
import yaml

from mjlab.entity import Entity, EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.os import update_assets

from .h2_constants import HOME_KEYFRAME
from .h2_official_constants import H2_OFFICIAL_31_ACTION_SCALE

_LOOP_DIR = Path(__file__).parent / "xmls" / "h2_loop"
H2_LOOP_XML = _LOOP_DIR / "H2_loop.xml"
H2_LOOP_MAPPING = _LOOP_DIR / "h2_loop_31d_mapping.yaml"

with H2_LOOP_MAPPING.open() as mapping_file:
  _MAPPING = yaml.safe_load(mapping_file)

H2_LOOP_LOGICAL_JOINTS = tuple(_MAPPING["interface"]["logical_joint_names"])
H2_LOOP_MOTOR_JOINTS = tuple(
  _MAPPING["motor_joint_names_aligned_to_logical"]
)
H2_LOOP_GROUPS = tuple(_MAPPING["closed_loop_groups"])
H2_LOOP_MOTOR_EFFORT = _MAPPING["motor_effort_limits_nm"]
H2_LOOP_ACTION_SCALE = dict(H2_OFFICIAL_31_ACTION_SCALE)

_FOOT_SITE_POS = {
  "left": (0.04, 0.0365, -0.05),
  "right": (0.04, -0.0365, -0.05),
}

_RESET_TRANSMISSION_SINGULAR_VALUE_FLOOR = 0.1
_RESET_PHYSICAL_JOINT_VELOCITY_LIMIT = 20.0
_RESET_PROJECTION_MAX_STEP = 0.1
_RESET_PROJECTION_FIXED_OUTPUT_ITERATIONS = 10
_RESET_PROJECTION_MAX_ITERATIONS = 30


def _joint_pd(name: str) -> tuple[float, float]:
  if "head_" in name:
    return 50.0, 5.0
  if any(part in name for part in ("hip_", "knee_")):
    return 200.0, 4.0
  if "ankle_" in name:
    return 40.0, 2.0
  if "waist_" in name:
    return 150.0, 3.0
  if any(part in name for part in ("wrist_pitch", "wrist_yaw")):
    return 20.0, 1.0
  return 40.0, 2.0


def _joint_pd_245500(name: str) -> tuple[float, float]:
  """Preserve the output-side PD contract used to train model 245500."""
  if "waist_" in name:
    return 300.0, 5.0

  return _joint_pd(name)


def _name_collision_geoms(spec: mujoco.MjSpec) -> None:
  for body in spec.bodies:
    collision_geoms = [
      geom for geom in body.geoms if geom.contype != 0 or geom.conaffinity != 0
    ]
    for index, geom in enumerate(collision_geoms, start=1):
      if body.name in ("left_ankle_pitch_link", "right_ankle_pitch_link"):
        side = body.name.split("_", 1)[0]
        geom.name = f"{side}_foot{index}_collision"
      else:
        suffix = "" if len(collision_geoms) == 1 else str(index)
        geom.name = f"{body.name}{suffix}_collision"


def _add_training_sites_and_sensors(spec: mujoco.MjSpec) -> None:
  pelvis = next(body for body in spec.bodies if body.name == "pelvis")
  pelvis.add_site(name="imu", pos=(0.0, 0.0, 0.0), size=(0.01, 0.0, 0.0))

  for side, pos in _FOOT_SITE_POS.items():
    foot = next(
      body for body in spec.bodies if body.name == f"{side}_ankle_pitch_link"
    )
    foot.add_site(name=f"{side}_foot", pos=pos, size=(0.01, 0.0, 0.0))

    hand = next(
      body for body in spec.bodies if body.name == f"{side}_wrist_yaw_link"
    )
    hand.add_site(
      name=f"{side}_palm", pos=(0.08, 0.0, 0.0), size=(0.01, 0.0, 0.0)
    )

  for name, sensor_type in (
    ("imu_ang_vel", mujoco.mjtSensor.mjSENS_GYRO),
    ("imu_lin_vel", mujoco.mjtSensor.mjSENS_VELOCIMETER),
    ("imu_lin_acc", mujoco.mjtSensor.mjSENS_ACCELEROMETER),
  ):
    spec.add_sensor(
      name=name,
      type=sensor_type,
      objtype=mujoco.mjtObj.mjOBJ_SITE,
      objname="imu",
    )

  spec.add_sensor(
    name="root_angmom",
    type=mujoco.mjtSensor.mjSENS_SUBTREEANGMOM,
    objtype=mujoco.mjtObj.mjOBJ_BODY,
    objname="torso_link",
  )


def get_h2_loop_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec.from_file(str(H2_LOOP_XML))
  assets: dict[str, bytes] = {}
  update_assets(assets, H2_LOOP_XML.parent / "meshes", "meshes")
  spec.assets = assets

  for geom in list(spec.geoms):
    if geom.name == "floor":
      spec.delete(geom)

  for light in list(spec.lights):
    spec.delete(light)

  for material in list(spec.materials):
    if material.name == "groundplane":
      spec.delete(material)

  for texture in list(spec.textures):
    if texture.name == "groundplane" or not texture.name:
      spec.delete(texture)

  _name_collision_geoms(spec)
  _add_training_sites_and_sensors(spec)
  return spec


def _joint_dofs(model: mujoco.MjModel, names: list[str]) -> np.ndarray:
  result: list[int] = []
  for name in names:
    joint = model.joint(name)
    width = 3 if int(joint.type[0]) == int(mujoco.mjtJoint.mjJNT_BALL) else 1
    start = int(joint.dofadr[0])
    result.extend(range(start, start + width))

  return np.asarray(result, dtype=np.int64)


def _group_layout(model: mujoco.MjModel, group: dict) -> dict:
  output_joint_ids = np.asarray(
    [model.joint(name).id for name in group["output_joints"]], dtype=np.int64
  )
  motor_joint_ids = np.asarray(
    [model.joint(name).id for name in group["motor_joints"]], dtype=np.int64
  )
  output_dofs = model.jnt_dofadr[output_joint_ids].astype(np.int64)
  motor_dofs = model.jnt_dofadr[motor_joint_ids].astype(np.int64)
  dependent_output_dofs = np.asarray(
    [dof for dof in output_dofs if dof not in set(motor_dofs)], dtype=np.int64
  )
  auxiliary_dofs = _joint_dofs(model, group["auxiliary_joints"])
  equality_ids = {
    int(model.equality(name).id) for name in group["equalities"]
  }
  return {
    "name": group["name"],
    "output_joint_ids": output_joint_ids,
    "output_qpos": model.jnt_qposadr[output_joint_ids].astype(np.int64),
    "output_dofs": output_dofs,
    "motor_dofs": motor_dofs,
    "motor_qpos": model.jnt_qposadr[motor_joint_ids].astype(np.int64),
    "dependent_output_dofs": dependent_output_dofs,
    "auxiliary_dofs": auxiliary_dofs,
    "columns": np.concatenate(
      (motor_dofs, dependent_output_dofs, auxiliary_dofs)
    ),
    "equality_ids": equality_ids,
  }


def _project_cpu_home(
  model: mujoco.MjModel, logical_home: np.ndarray, root_pos: tuple[float, ...]
) -> np.ndarray:
  model.opt.jacobian = mujoco.mjtJacobian.mjJAC_DENSE
  data = mujoco.MjData(model)
  mujoco.mj_resetData(model, data)
  data.qpos[:3] = root_pos
  data.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)
  logical_qpos = np.asarray(
    [model.joint(name).qposadr[0] for name in H2_LOOP_LOGICAL_JOINTS]
  )
  data.qpos[logical_qpos] = logical_home
  equality_type = int(mujoco.mjtConstraint.mjCNSTR_EQUALITY)

  for layout in (_group_layout(model, group) for group in H2_LOOP_GROUPS):
    target = logical_home[
      [H2_LOOP_LOGICAL_JOINTS.index(name) for name in next(
        group for group in H2_LOOP_GROUPS if group["name"] == layout["name"]
      )["output_joints"]]
    ]
    columns = layout["columns"]
    for _ in range(80):
      mujoco.mj_forward(model, data)
      rows = [
        row
        for row in range(data.nefc)
        if int(data.efc_type[row]) == equality_type
        and int(data.efc_id[row]) in layout["equality_ids"]
      ]
      constraint_error = np.asarray(data.efc_pos[rows])
      output_error = target - data.qpos[layout["output_qpos"]]
      if max(np.linalg.norm(constraint_error), np.linalg.norm(output_error)) < 1e-9:
        break

      constraint_block = data.efc_J.reshape(data.nefc, model.nv)[
        np.ix_(rows, columns)
      ]
      output_block = np.zeros((len(layout["output_dofs"]), len(columns)))
      column_positions = {int(dof): index for index, dof in enumerate(columns)}
      for row, dof in enumerate(layout["output_dofs"]):
        output_block[row, column_positions[int(dof)]] = 1.0

      delta = np.linalg.lstsq(
        np.vstack((constraint_block, output_block)),
        np.concatenate((-constraint_error, output_error)),
        rcond=None,
      )[0]
      qvel_delta = np.zeros(model.nv)
      qvel_delta[columns] = 0.7 * delta
      mujoco.mj_integratePos(model, data.qpos, qvel_delta, 1.0)
      mujoco.mj_normalizeQuat(model, data.qpos)
    else:
      raise RuntimeError(f"{layout['name']}: home-pose projection did not converge")

  mujoco.mj_forward(model, data)
  return data.qpos.copy()


def project_h2_loop_home(model: mujoco.MjModel) -> np.ndarray:
  """Project the shared 31-DoF HOME_KEYFRAME into the loop coordinates."""
  import re

  logical_home = np.zeros(len(H2_LOOP_LOGICAL_JOINTS))
  for index, name in enumerate(H2_LOOP_LOGICAL_JOINTS):
    for expression, value in (HOME_KEYFRAME.joint_pos or {}).items():
      if re.fullmatch(expression, name):
        logical_home[index] = value

  return _project_cpu_home(model, logical_home, HOME_KEYFRAME.pos)


@dataclass
class H2LoopEntityCfg(EntityCfg):
  output_stiffness: tuple[float, ...] | None = None
  output_damping: tuple[float, ...] | None = None

  def build(self) -> Entity:
    return H2LoopEntity(self)


class H2LoopEntity(Entity):
  """Expose output joints while driving the real closed-loop motor joints."""

  def _identify_joints(self) -> None:
    super()._identify_joints()
    joint_by_name = {joint.name: joint for joint in self._non_free_joints}
    missing = [name for name in H2_LOOP_LOGICAL_JOINTS if name not in joint_by_name]
    if missing:
      raise ValueError(f"H2 loop model is missing logical joints: {missing}")

    self._physical_non_free_joints = self._non_free_joints
    self._non_free_joints = tuple(
      joint_by_name[name] for name in H2_LOOP_LOGICAL_JOINTS
    )

  @property
  def is_actuated(self) -> bool:
    return len(self.spec.actuators) > 0

  def _add_actuators(self) -> None:
    # H2_loop.xml already contains the 31 physical torque motors.
    return

  def find_joints_by_actuator_names(self, actuator_name_keys):
    # Every logical output has a physical motor transmission, although five
    # transmissions terminate at a different joint inside a closed loop.
    return self.find_joints(actuator_name_keys, preserve_order=False)

  def _add_initial_state_keyframe(self) -> None:
    logical_home = np.zeros(len(H2_LOOP_LOGICAL_JOINTS))
    for index, name in enumerate(H2_LOOP_LOGICAL_JOINTS):
      for expression, value in (self.cfg.init_state.joint_pos or {}).items():
        import re

        if re.fullmatch(expression, name):
          logical_home[index] = value

    model = self.spec.compile()
    qpos = _project_cpu_home(model, logical_home, self.cfg.init_state.pos)
    self.spec.add_key(
      name="init_state", qpos=qpos.tolist(), ctrl=np.zeros(model.nu).tolist()
    )

  def _compute_indexing(self, model: mujoco.MjModel, device: str):
    indexing = super()._compute_indexing(model, device)
    joint_q_adr = torch.tensor(
      [model.jnt_qposadr[joint.id] for joint in self._non_free_joints],
      dtype=torch.int,
      device=device,
    )
    joint_v_adr = torch.tensor(
      [model.jnt_dofadr[joint.id] for joint in self._non_free_joints],
      dtype=torch.int,
      device=device,
    )
    return replace(
      indexing, joint_q_adr=joint_q_adr, joint_v_adr=joint_v_adr
    )

  def initialize(self, mj_model, model, data, device: str) -> None:
    super().initialize(mj_model, model, data, device)
    self._device = device
    stiffness = self.cfg.output_stiffness or tuple(
      _joint_pd(name)[0] for name in H2_LOOP_LOGICAL_JOINTS
    )
    damping = self.cfg.output_damping or tuple(
      _joint_pd(name)[1] for name in H2_LOOP_LOGICAL_JOINTS
    )
    if len(stiffness) != len(H2_LOOP_LOGICAL_JOINTS):
      raise ValueError("H2 loop output stiffness must contain 31 values")

    if len(damping) != len(H2_LOOP_LOGICAL_JOINTS):
      raise ValueError("H2 loop output damping must contain 31 values")

    self._kp = torch.tensor(
      stiffness,
      dtype=torch.float,
      device=device,
    )
    self._kd = torch.tensor(
      damping,
      dtype=torch.float,
      device=device,
    )
    self._motor_effort = torch.tensor(
      [H2_LOOP_MOTOR_EFFORT[name] for name in H2_LOOP_MOTOR_JOINTS],
      dtype=torch.float,
      device=device,
    )

    actuator_for_joint = {
      mj_model.joint(int(mj_model.actuator_trnid[index, 0])).name.rsplit("/", 1)[-1]: index
      for index in range(mj_model.nu)
    }
    self._motor_ctrl_ids = torch.tensor(
      [actuator_for_joint[name] for name in H2_LOOP_MOTOR_JOINTS],
      dtype=torch.long,
      device=device,
    )
    self._dof_to_joint = {}
    for joint_id in range(mj_model.njnt):
      joint_type = int(mj_model.jnt_type[joint_id])
      width = 6 if joint_type == int(mujoco.mjtJoint.mjJNT_FREE) else (
        3 if joint_type == int(mujoco.mjtJoint.mjJNT_BALL) else 1
      )
      dof_start = int(mj_model.jnt_dofadr[joint_id])
      for offset in range(width):
        self._dof_to_joint[dof_start + offset] = (
          joint_id,
          offset,
          joint_type,
          int(mj_model.jnt_qposadr[joint_id]),
        )

    self._groups = []
    joint_name_map = {
      joint.name.rsplit("/", 1)[-1]: joint.name for joint in self.spec.joints
    }
    equality_name_map = {
      equality.name.rsplit("/", 1)[-1]: equality.name
      for equality in self.spec.equalities
    }
    for source in H2_LOOP_GROUPS:
      resolved_source = {
        **source,
        "output_joints": [joint_name_map[name] for name in source["output_joints"]],
        "motor_joints": [joint_name_map[name] for name in source["motor_joints"]],
        "auxiliary_joints": [
          joint_name_map[name] for name in source["auxiliary_joints"]
        ],
        "equalities": [
          equality_name_map[name] for name in source["equalities"]
        ],
      }
      layout = _group_layout(mj_model, resolved_source)
      equality_rows = []
      cpu_data = mujoco.MjData(mj_model)
      mujoco.mj_forward(mj_model, cpu_data)
      for row in range(cpu_data.nefc):
        if (
          int(cpu_data.efc_type[row])
          == int(mujoco.mjtConstraint.mjCNSTR_EQUALITY)
          and int(cpu_data.efc_id[row]) in layout["equality_ids"]
        ):
          equality_rows.append(row)

      max_row_nnz = int(max(cpu_data.efc_J_rownnz[equality_rows]))

      output_indices = torch.tensor(
        [H2_LOOP_LOGICAL_JOINTS.index(name) for name in source["output_joints"]],
        dtype=torch.long,
        device=device,
      )
      motor_positions = torch.tensor(
        [H2_LOOP_MOTOR_JOINTS.index(name) for name in source["motor_joints"]],
        dtype=torch.long,
        device=device,
      )
      self._groups.append(
        {
          **layout,
          "rows": torch.tensor(equality_rows, dtype=torch.long, device=device),
          "constraint_count": len(equality_rows),
          "equality_ids_t": torch.tensor(
            sorted(layout["equality_ids"]), dtype=torch.long, device=device
          ),
          "max_row_nnz": max_row_nnz,
          "columns_t": torch.tensor(
            layout["columns"], dtype=torch.long, device=device
          ),
          "motor_dofs_t": torch.tensor(
            layout["motor_dofs"], dtype=torch.long, device=device
          ),
          "dependent_dofs_t": torch.tensor(
            np.concatenate(
              (layout["dependent_output_dofs"], layout["auxiliary_dofs"])
            ),
            dtype=torch.long,
            device=device,
          ),
          "dependent_output_dofs_t": torch.tensor(
            layout["dependent_output_dofs"], dtype=torch.long, device=device
          ),
          "output_dofs_t": torch.tensor(
            layout["output_dofs"], dtype=torch.long, device=device
          ),
          "output_qpos_t": torch.tensor(
            layout["output_qpos"], dtype=torch.long, device=device
          ),
          "output_indices": output_indices,
          "motor_positions": motor_positions,
          "projection_internal_inverse_weights": torch.tensor(
            [
              0.0
              if int(dof) in set(layout["output_dofs"])
              else 1.0
              for dof in layout["columns"]
            ],
            dtype=torch.float,
            device=device,
          ),
          "limited_qpos_t": torch.tensor(
            [
              int(mj_model.jnt_qposadr[self._dof_to_joint[int(dof)][0]])
              for dof in layout["columns"]
              if self._dof_to_joint[int(dof)][2]
              in (
                int(mujoco.mjtJoint.mjJNT_HINGE),
                int(mujoco.mjtJoint.mjJNT_SLIDE),
              )
              and bool(mj_model.jnt_limited[self._dof_to_joint[int(dof)][0]])
            ],
            dtype=torch.long,
            device=device,
          ),
          "limited_column_indices_t": torch.tensor(
            [
              index
              for index, dof in enumerate(layout["columns"])
              if self._dof_to_joint[int(dof)][2]
              in (
                int(mujoco.mjtJoint.mjJNT_HINGE),
                int(mujoco.mjtJoint.mjJNT_SLIDE),
              )
              and bool(mj_model.jnt_limited[self._dof_to_joint[int(dof)][0]])
            ],
            dtype=torch.long,
            device=device,
          ),
          "limited_qpos_range_t": torch.tensor(
            np.asarray(
              [
                mj_model.jnt_range[self._dof_to_joint[int(dof)][0]]
                for dof in layout["columns"]
                if self._dof_to_joint[int(dof)][2]
                in (
                  int(mujoco.mjtJoint.mjJNT_HINGE),
                  int(mujoco.mjtJoint.mjJNT_SLIDE),
                )
                and bool(mj_model.jnt_limited[self._dof_to_joint[int(dof)][0]])
              ]
            ),
            dtype=torch.float,
            device=device,
          ),
        }
      )

    self._all_env_ids = torch.arange(
      self._data.data.qpos.shape[0], dtype=torch.long, device=device
    )
    self._equality_row_count = sum(
      group["constraint_count"] for group in self._groups
    )
    self._equality_candidate_rows = torch.arange(
      self._equality_row_count, dtype=torch.long, device=device
    )
    self._equality_type = int(mujoco.mjtConstraint.mjCNSTR_EQUALITY)

  def _constraint_rows(
    self, group: dict, env_ids: torch.Tensor | slice
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Resolve equality rows per world after MJWarp's constraint sorting."""
    world_ids = (
      self._all_env_ids[env_ids] if isinstance(env_ids, slice) else env_ids
    )
    candidates = self._equality_candidate_rows
    constraint_type = self._data.data.efc.type[
      world_ids[:, None], candidates[None, :]
    ]
    constraint_id = self._data.data.efc.id[
      world_ids[:, None], candidates[None, :]
    ]
    matches = constraint_type == self._equality_type
    matches &= (
      constraint_id.unsqueeze(-1) == group["equality_ids_t"][None, None, :]
    ).any(dim=-1)
    rows = torch.topk(
      matches.to(torch.int8), k=group["constraint_count"], dim=1
    ).indices
    return world_ids, rows

  def _constraint_jacobian(
    self,
    group: dict,
    env_ids: torch.Tensor | slice,
    rows: torch.Tensor | None = None,
  ) -> torch.Tensor:
    """Extract one small equality block from MJWarp's sparse Jacobian."""
    if rows is None:
      world_ids, rows = self._constraint_rows(group, env_ids)
    else:
      world_ids = (
        self._all_env_ids[env_ids] if isinstance(env_ids, slice) else env_ids
      )

    columns = group["columns_t"]
    row_adr = self._data.data.efc.J_rowadr[world_ids[:, None], rows]
    row_nnz = self._data.data.efc.J_rownnz[world_ids[:, None], rows]
    offsets = torch.arange(
      group["max_row_nnz"], dtype=torch.long, device=self._device
    )
    indices = row_adr.unsqueeze(-1) + offsets
    flat_values = self._data.data.efc.J[world_ids, 0]
    flat_columns = self._data.data.efc.J_colind[world_ids, 0]
    gather_shape = (-1, rows.shape[1], -1)
    values = torch.gather(
      flat_values.unsqueeze(1).expand(*gather_shape), 2, indices
    )
    column_ids = torch.gather(
      flat_columns.unsqueeze(1).expand(*gather_shape), 2, indices
    )
    valid = offsets[None, None, :] < row_nnz.unsqueeze(-1)
    matches = column_ids.unsqueeze(-1) == columns[None, None, None, :]
    return (values.unsqueeze(-1) * valid.unsqueeze(-1) * matches).sum(dim=2)

  def _transmission(self, group: dict, env_ids=slice(None)):
    jacobian = self._constraint_jacobian(group, env_ids)
    motor_count = len(group["motor_dofs"])
    dependent_block = jacobian[..., motor_count:]
    motor_block = jacobian[..., :motor_count]
    dependent_velocity = -torch.linalg.pinv(dependent_block) @ motor_block
    batch = dependent_velocity.shape[0]
    output_count = len(group["output_dofs"])
    result = torch.zeros(
      batch, output_count, motor_count, device=self._device
    )
    motor_lookup = {
      int(dof): index for index, dof in enumerate(group["motor_dofs"])
    }
    dependent_lookup = {
      int(dof): index
      for index, dof in enumerate(group["dependent_output_dofs"])
    }
    for output_index, output_dof in enumerate(group["output_dofs"]):
      motor_index = motor_lookup.get(int(output_dof))
      if motor_index is not None:
        result[:, output_index, motor_index] = 1.0
      else:
        result[:, output_index] = dependent_velocity[
          :, dependent_lookup[int(output_dof)]
        ]

    return result, dependent_velocity

  @staticmethod
  def _project_reset_velocity(
    transmission: torch.Tensor,
    dependent_velocity: torch.Tensor,
    output_velocity: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Map a reference velocity to a bounded closed-loop tangent velocity."""
    u, singular_values, vh = torch.linalg.svd(transmission.to(torch.float64))
    inverse_singular_values = torch.reciprocal(
      singular_values.clamp_min(_RESET_TRANSMISSION_SINGULAR_VALUE_FLOOR)
    )
    coordinates = torch.bmm(
      u.transpose(1, 2), output_velocity.to(torch.float64).unsqueeze(-1)
    )
    motor_velocity = torch.bmm(
      vh.transpose(1, 2), inverse_singular_values.unsqueeze(-1) * coordinates
    ).squeeze(-1).to(output_velocity.dtype)
    dependent = torch.bmm(
      dependent_velocity, motor_velocity.unsqueeze(-1)
    ).squeeze(-1)

    physical_velocity = torch.cat((motor_velocity, dependent), dim=-1)
    maximum_velocity = physical_velocity.abs().amax(dim=-1, keepdim=True)
    scale = torch.clamp(
      _RESET_PHYSICAL_JOINT_VELOCITY_LIMIT
      / maximum_velocity.clamp_min(_RESET_PHYSICAL_JOINT_VELOCITY_LIMIT),
      max=1.0,
    )
    return motor_velocity * scale, dependent * scale

  def _apply_actuator_controls(self) -> None:
    output_torque = (
      self._kp * (self._data.joint_pos_target - self._data.joint_pos)
      + self._kd * (self._data.joint_vel_target - self._data.joint_vel)
      + self._data.joint_effort_target
    )
    motor_torque = output_torque.clone()
    for group in self._groups:
      transmission, _ = self._transmission(group)
      motor_torque[:, group["motor_positions"]] = torch.bmm(
        transmission.transpose(1, 2),
        output_torque[:, group["output_indices"]].unsqueeze(-1),
      ).squeeze(-1)

    motor_torque_unclipped = motor_torque
    motor_torque = torch.clamp(
      motor_torque_unclipped, min=-self._motor_effort, max=self._motor_effort
    )
    self._last_output_torque = output_torque
    self._last_motor_torque_unclipped = motor_torque_unclipped
    self._last_motor_torque = motor_torque
    self._last_motor_saturation = (
      motor_torque_unclipped.abs() > self._motor_effort
    )
    self._data.data.ctrl[:, self._motor_ctrl_ids] = motor_torque

  @staticmethod
  def _quat_integrate(q: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    angle = torch.linalg.vector_norm(delta, dim=-1, keepdim=True)
    half = 0.5 * angle
    scale = torch.where(
      angle > 1e-8, torch.sin(half) / angle, 0.5 - angle.square() / 48.0
    )
    dq = torch.cat((torch.cos(half), delta * scale), dim=-1)
    w1, xyz1 = q[:, :1], q[:, 1:]
    w2, xyz2 = dq[:, :1], dq[:, 1:]
    product = torch.cat(
      (
        w1 * w2 - (xyz1 * xyz2).sum(dim=-1, keepdim=True),
        w1 * xyz2 + w2 * xyz1 + torch.cross(xyz1, xyz2, dim=-1),
      ),
      dim=-1,
    )
    return torch.nn.functional.normalize(product, dim=-1)

  @staticmethod
  def _minimum_norm(
    matrix: torch.Tensor, rhs: torch.Tensor
  ) -> torch.Tensor:
    """Solve small reset-only blocks without dropping loop directions."""
    solution = torch.linalg.pinv(
      matrix.to(torch.float64), atol=1.0e-12, rtol=1.0e-12
    ) @ rhs.to(torch.float64).unsqueeze(-1)
    return solution.squeeze(-1).to(matrix.dtype)

  def _integrate_columns(
    self, env_ids: torch.Tensor, columns: np.ndarray, delta: torch.Tensor
  ) -> None:
    handled_ball_joints: set[int] = set()
    for column_index, dof in enumerate(columns):
      joint_id, offset, joint_type, qpos_adr = self._dof_to_joint[int(dof)]
      if joint_type == int(mujoco.mjtJoint.mjJNT_BALL):
        if joint_id in handled_ball_joints:
          continue

        ball_columns = [
          index
          for index, candidate in enumerate(columns)
          if self._dof_to_joint[int(candidate)][0] == joint_id
        ]
        rotation = delta[:, ball_columns]
        self._data.data.qpos[env_ids[:, None], torch.arange(
          qpos_adr, qpos_adr + 4, device=self._device
        )[None, :]] = self._quat_integrate(
          self._data.data.qpos[
            env_ids[:, None],
            torch.arange(qpos_adr, qpos_adr + 4, device=self._device)[None, :],
          ],
          rotation,
        )
        handled_ball_joints.add(joint_id)
      else:
        self._data.data.qpos[env_ids, qpos_adr] += delta[:, column_index]

  def _integrate_projection_update(
    self, env_ids: torch.Tensor, group: dict, delta: torch.Tensor
  ) -> None:
    self._integrate_columns(env_ids, group["columns"], delta)
    qpos_ids = group["limited_qpos_t"]
    limits = group["limited_qpos_range_t"]
    if qpos_ids.numel() > 0:
      values = self._data.data.qpos[env_ids[:, None], qpos_ids[None, :]]
      self._data.data.qpos[env_ids[:, None], qpos_ids[None, :]] = torch.clamp(
        values, min=limits[None, :, 0], max=limits[None, :, 1]
      )

  def project_closed_loop_state(self, env_ids: torch.Tensor, forward) -> None:
    """Project reset positions and velocities onto all loop constraints."""
    if env_ids.numel() == 0:
      return

    forward()
    for iteration in range(_RESET_PROJECTION_MAX_ITERATIONS):
      maximum_constraint_error = 0.0
      updates = []
      for group in self._groups:
        _, rows = self._constraint_rows(group, env_ids)
        constraint_error = self._data.data.efc.pos[
          env_ids[:, None], rows
        ]
        maximum_constraint_error = max(
          maximum_constraint_error, float(constraint_error.abs().max())
        )
        jacobian = self._constraint_jacobian(group, env_ids, rows)
        internal_inverse_weights = group[
          "projection_internal_inverse_weights"
        ]
        base_inverse_weights = (
          internal_inverse_weights
          if iteration < _RESET_PROJECTION_FIXED_OUTPUT_ITERATIONS
          else torch.ones_like(internal_inverse_weights)
        )
        inverse_weights = base_inverse_weights[None, :].expand(
          env_ids.numel(), -1
        )
        weighted_jacobian = jacobian * inverse_weights[:, None, :]
        weighted_delta = -0.7 * self._minimum_norm(
          weighted_jacobian, constraint_error
        )
        delta = weighted_delta * inverse_weights

        limited_columns = group["limited_column_indices_t"]
        limited_qpos = group["limited_qpos_t"]
        limits = group["limited_qpos_range_t"]
        values = self._data.data.qpos[
          env_ids[:, None], limited_qpos[None, :]
        ]
        proposed = delta[:, limited_columns]
        blocked = (values <= limits[None, :, 0] + 1.0e-6) & (proposed < 0.0)
        blocked |= (values >= limits[None, :, 1] - 1.0e-6) & (proposed > 0.0)
        if bool(blocked.any()):
          inverse_weights = inverse_weights.clone()
          inverse_weights[:, limited_columns] = torch.where(
            blocked, 0.0, inverse_weights[:, limited_columns]
          )
          weighted_jacobian = jacobian * inverse_weights[:, None, :]
          weighted_delta = -0.7 * self._minimum_norm(
            weighted_jacobian, constraint_error
          )
          delta = weighted_delta * inverse_weights

        maximum_update = delta.abs().amax(dim=-1, keepdim=True)
        scale = torch.clamp(
          _RESET_PROJECTION_MAX_STEP
          / maximum_update.clamp_min(_RESET_PROJECTION_MAX_STEP),
          max=1.0,
        )
        converged = constraint_error.abs().amax(dim=-1, keepdim=True) < 1e-5
        updates.append((group, torch.where(converged, 0.0, delta * scale)))

      if maximum_constraint_error < 1e-5:
        break

      for group, delta in updates:
        self._integrate_projection_update(env_ids, group, delta)

      forward()
    else:
      details = []
      for group in self._groups:
        _, rows = self._constraint_rows(group, env_ids)
        error = self._data.data.efc.pos[
          env_ids[:, None], rows
        ].abs()
        flat_index = int(error.argmax())
        local_env = flat_index // error.shape[1]
        details.append(
          f"{group['name']}={float(error.max()):.3e}@env"
          f"{int(env_ids[local_env])}"
        )

      raise RuntimeError(
        "H2 closed-loop equality projection failed inside joint limits: "
        f"max error {maximum_constraint_error:.3e}; " + ", ".join(details)
      )

    self._last_projection_iterations = iteration + 1
    self._last_projection_max_error = maximum_constraint_error

    for group in self._groups:
      transmission, dependent_velocity = self._transmission(group, env_ids)
      output_velocity = self._data.joint_vel[
        env_ids[:, None], group["output_indices"][None, :]
      ]
      motor_velocity, dependent = self._project_reset_velocity(
        transmission, dependent_velocity, output_velocity
      )
      self._data.data.qvel[
        env_ids[:, None], group["motor_dofs_t"][None, :]
      ] = motor_velocity
      self._data.data.qvel[
        env_ids[:, None], group["dependent_dofs_t"][None, :]
      ] = dependent

    forward()
    if not torch.isfinite(self._data.data.qpos[env_ids]).all():
      raise RuntimeError("H2 closed-loop reset produced non-finite positions")

    if not torch.isfinite(self._data.data.qvel[env_ids]).all():
      raise RuntimeError("H2 closed-loop reset produced non-finite velocities")


def get_h2_loop_robot_cfg() -> H2LoopEntityCfg:
  return H2LoopEntityCfg(
    init_state=HOME_KEYFRAME,
    spec_fn=get_h2_loop_spec,
    articulation=EntityArticulationInfoCfg(
      actuators=(), soft_joint_pos_limit_factor=0.9
    ),
  )


def get_h2_loop_245500_robot_cfg() -> H2LoopEntityCfg:
  """Exact SONIC loop plant with model-245500 output-side PD gains."""
  gains = tuple(_joint_pd_245500(name) for name in H2_LOOP_LOGICAL_JOINTS)
  return H2LoopEntityCfg(
    init_state=HOME_KEYFRAME,
    spec_fn=get_h2_loop_spec,
    articulation=EntityArticulationInfoCfg(
      actuators=(), soft_joint_pos_limit_factor=0.9
    ),
    output_stiffness=tuple(gain[0] for gain in gains),
    output_damping=tuple(gain[1] for gain in gains),
  )
