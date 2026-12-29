"""Fast serial H2 plant anchored to the released SONIC H2 loop model."""

from __future__ import annotations

from functools import partial
import hashlib
import json
from pathlib import Path

import mujoco

from mjlab.actuator import IdealPdActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

from .h2_constants import HOME_KEYFRAME
from .h2_loop_inertia import apply_h2_loop_full_body_inertials
from .h2_loop_constants import (
  H2_LOOP_GROUPS,
  H2_LOOP_XML,
  _group_layout,
  get_h2_loop_spec,
)
from .h2_official_constants import (
  H2_OFFICIAL_31_ACTION_SCALE,
  get_h2_official_31_spec,
)
from .h2_sonic_serial_actuator import (
  H2LoopHiddenStateActuatorCfg,
  H2LoopTransmissionActuatorCfg,
)


_TRANSMISSION_PATH = (
  Path(__file__).parent
  / "calibration"
  / "h2_sonic_serial_transmission.json"
)
_CALIBRATION_DIR = _TRANSMISSION_PATH.parent
_PHYSICAL_DECODER_PATH = (
  _CALIBRATION_DIR / "h2_sonic_24d_physical_decoder_v4.pt"
)
_RESOLVED_DECODER_PATH = (
  _CALIBRATION_DIR / "h2_sonic_24d_resolved_port_decoder_v8.pt"
)
_CONSTRAINT_POSITION_DECODER_PATH = (
  _CALIBRATION_DIR / "h2_sonic_24d_constraint_position_decoder_v1.pt"
)
_RESET_DECODER_PATH = (
  _CALIBRATION_DIR / "h2_sonic_24d_reset_decoder_v2.pt"
)


def _nested_tuple(value):
  if isinstance(value, list):
    return tuple(_nested_tuple(item) for item in value)

  return value


def _load_transmission_data() -> dict:
  data = json.loads(_TRANSMISSION_PATH.read_text(encoding="utf-8"))
  if data.get("schema") != "h2.sonic_serial_transmission.v3":
    raise RuntimeError("Unsupported H2 SONIC serial transmission schema")

  expected_hash = data["source_h2_loop_xml_sha256"]
  actual_hash = hashlib.sha256(H2_LOOP_XML.read_bytes()).hexdigest()
  if actual_hash != expected_hash:
    raise RuntimeError(
      "H2_loop.xml changed after fitting the serial transmission proxy: "
      f"expected {expected_hash}, got {actual_hash}. Regenerate {_TRANSMISSION_PATH}."
    )

  return data


_PROXY_DATA = _load_transmission_data()
_TRANSMISSIONS = _PROXY_DATA["groups"]


def _apply_h2_loop_foot_contacts(
  spec: mujoco.MjSpec,
  *,
  serial_equivalent: bool = False,
) -> None:
  for source in _PROXY_DATA["foot_contacts"].values():
    parameters = (
      source["serial_equivalent"] if serial_equivalent else source
    )
    body = next(
      item for item in spec.bodies if item.name == source["body_name"]
    )
    mesh_geoms = [
      geom
      for geom in body.geoms
      if geom.type == mujoco.mjtGeom.mjGEOM_MESH
      and geom.meshname == source["mesh_name"]
    ]
    if len(mesh_geoms) != 1:
      raise RuntimeError(
        f"Expected one serial foot mesh {source['mesh_name']} on "
        f"{source['body_name']}, got {len(mesh_geoms)}"
      )

    contact_geom = mesh_geoms[0]
    for geom in list(body.geoms):
      if geom is not contact_geom and (geom.contype != 0 or geom.conaffinity != 0):
        spec.delete(geom)

    contact_geom.name = source["geom_name"]
    contact_geom.contype = source["contype"]
    contact_geom.conaffinity = source["conaffinity"]
    contact_geom.condim = source["condim"]
    contact_geom.priority = source["priority"]
    contact_geom.solmix = source["solmix"]
    contact_geom.solref[:] = parameters["solref"]
    contact_geom.solimp[:] = parameters["solimp"]
    contact_geom.margin = parameters["margin"]
    contact_geom.gap = parameters["gap"]
    contact_geom.friction[:] = parameters["friction"]
    contact_geom.group = 0


def _ideal_pd(
  names: tuple[str, ...],
  *,
  stiffness: float,
  damping: float,
  effort_limit: float,
) -> IdealPdActuatorCfg:
  return IdealPdActuatorCfg(
    target_names_expr=names,
    stiffness=stiffness,
    damping=damping,
    effort_limit=effort_limit,
    armature=0.01,
    frictionloss=0.2,
  )


def _loop_transmission(
  name: str,
  *,
  stiffness: float,
  damping: float,
  dynamics: str = "none",
) -> H2LoopTransmissionActuatorCfg:
  if dynamics not in (
    "none",
    "armature",
    "damping",
    "full",
    "hidden24d",
  ):
    raise ValueError(f"Unsupported H2 serial dynamics mode: {dynamics}")

  data = _TRANSMISSIONS[name]
  joint_order = tuple(data["output_joints"])
  common = dict(
    target_names_expr=joint_order,
    joint_order=joint_order,
    stiffnesses=(stiffness,) * len(joint_order),
    dampings=(damping,) * len(joint_order),
    motor_effort_limits=tuple(data["motor_effort_limits_nm"]),
    domain_low=tuple(data["domain_low"]),
    domain_high=tuple(data["domain_high"]),
    coefficients=_nested_tuple(data["coefficients"]),
    dynamics_domain_low=tuple(data["dynamics_domain_low"]),
    dynamics_domain_high=tuple(data["dynamics_domain_high"]),
    velocity_map_coefficients=_nested_tuple(
      data["velocity_map_coefficients"]
    ),
    physical_damping=tuple(data["physical_damping"]),
    physical_frictionloss=tuple(data["physical_frictionloss"]),
    output_armatures=tuple(data["output_armature_reference"]),
    serial_baseline_damping=tuple(
      data["serial_baseline"]["damping"]
    ),
    serial_baseline_frictionloss=tuple(
      data["serial_baseline"]["frictionloss"]
    ),
    enable_armature=dynamics != "none",
    enable_passive_damping=dynamics in ("damping", "full"),
    enable_passive_friction=dynamics == "full",
    armature=0.01,
    frictionloss=0.2,
  )
  if dynamics != "hidden24d":
    return H2LoopTransmissionActuatorCfg(**common)

  model = get_h2_loop_spec().compile()
  group = next(item for item in H2_LOOP_GROUPS if item["name"] == name)
  layout = _group_layout(model, group)
  output_dofs = set(int(dof) for dof in layout["output_dofs"])
  internal_dofs = [
    int(dof)
    for dof in layout["columns"]
    if int(dof) not in output_dofs
  ]
  internal_motor_names = [
    motor
    for motor in group["motor_joints"]
    if motor not in set(group["output_joints"])
  ]
  direct_output_motor_input = tuple(
    tuple(float(output == motor) for motor in group["motor_joints"])
    for output in group["output_joints"]
  )
  constraint_count = 3 * len(group["equalities"])
  return H2LoopHiddenStateActuatorCfg(
    **common,
    group_name=name,
    physical_decoder_path=str(_PHYSICAL_DECODER_PATH),
    resolved_decoder_path=str(_RESOLVED_DECODER_PATH),
    constraint_position_decoder_path=str(
      _CONSTRAINT_POSITION_DECODER_PATH
    ),
    reset_decoder_path=str(_RESET_DECODER_PATH),
    equality_position_gain=(2631.57894737,) * constraint_count,
    equality_velocity_gain=(105.26315789,) * constraint_count,
    internal_damping=tuple(
      float(model.dof_damping[dof]) for dof in internal_dofs
    ),
    internal_frictionloss=tuple(
      float(model.dof_frictionloss[dof]) for dof in internal_dofs
    ),
    internal_motor_position_limits=tuple(
      tuple(float(value) for value in model.jnt_range[model.joint(motor).id])
      for motor in internal_motor_names
    ),
    direct_output_motor_input=direct_output_motor_input,
  )


def get_h2_sonic_serial_31_articulation(
  dynamics: str = "none",
) -> EntityArticulationInfoCfg:
  return EntityArticulationInfoCfg(
    actuators=(
    _ideal_pd(
      (".*_hip_pitch_joint", ".*_hip_roll_joint", ".*_hip_yaw_joint"),
      stiffness=200.0,
      damping=4.0,
      effort_limit=360.0,
    ),
    _loop_transmission(
      "left_knee_loop",
      stiffness=200.0,
      damping=4.0,
      dynamics=dynamics,
    ),
    _loop_transmission(
      "right_knee_loop",
      stiffness=200.0,
      damping=4.0,
      dynamics=dynamics,
    ),
    _loop_transmission(
      "left_ankle_loop",
      stiffness=40.0,
      damping=2.0,
      dynamics=dynamics,
    ),
    _loop_transmission(
      "right_ankle_loop",
      stiffness=40.0,
      damping=2.0,
      dynamics=dynamics,
    ),
    _ideal_pd(
      ("waist_yaw_joint",),
      stiffness=150.0,
      damping=3.0,
      effort_limit=120.0,
    ),
    _loop_transmission(
      "waist_roll_pitch_loop",
      stiffness=150.0,
      damping=3.0,
      dynamics=dynamics,
    ),
    _ideal_pd(
      ("left_shoulder_pitch_joint", "right_shoulder_pitch_joint"),
      stiffness=40.0,
      damping=2.0,
      effort_limit=130.0,
    ),
    _ideal_pd(
      (
        ".*_shoulder_roll_joint",
        ".*_shoulder_yaw_joint",
        ".*_elbow_joint",
        ".*_wrist_roll_joint",
      ),
      stiffness=40.0,
      damping=2.0,
      effort_limit=60.0,
    ),
    _ideal_pd(
      (".*_wrist_pitch_joint", ".*_wrist_yaw_joint"),
      stiffness=20.0,
      damping=1.0,
      effort_limit=10.0,
    ),
    _ideal_pd(
      ("head_pitch_joint", "head_yaw_joint"),
      stiffness=50.0,
      damping=5.0,
      effort_limit=50.0,
    ),
    ),
    soft_joint_pos_limit_factor=0.9,
  )


H2_SONIC_SERIAL_31_ARTICULATION = get_h2_sonic_serial_31_articulation()

H2_SONIC_SERIAL_ACTION_SCALE = dict(H2_OFFICIAL_31_ACTION_SCALE)


def get_h2_sonic_serial_31_spec(contact_model: str = "loop_equivalent"):
  """Build the official serial topology with H2_loop-equivalent inertials."""
  if contact_model not in ("official", "loop_mesh", "loop_equivalent"):
    raise ValueError(f"Unsupported H2 serial contact model: {contact_model}")

  spec = get_h2_official_31_spec()
  apply_h2_loop_full_body_inertials(spec)
  if contact_model in ("loop_mesh", "loop_equivalent"):
    _apply_h2_loop_foot_contacts(
      spec,
      serial_equivalent=contact_model == "loop_equivalent",
    )

  return spec


def get_h2_sonic_serial_31_robot_cfg(
  dynamics: str = "none",
  contact_model: str = "loop_equivalent",
) -> EntityCfg:
  return EntityCfg(
    init_state=HOME_KEYFRAME,
    spec_fn=partial(
      get_h2_sonic_serial_31_spec,
      contact_model=contact_model,
    ),
    articulation=get_h2_sonic_serial_31_articulation(dynamics),
  )
