"""Calibrated serial H2 plant for matched29 policy fine-tuning."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import mujoco
import numpy as np

from mjlab.actuator import IdealPdActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

from .h2_constants import HOME_KEYFRAME
from .h2_identified_actuator import H2IdentifiedWaistActuatorCfg
from .h2_official_constants import (
  H2_OFFICIAL_31_ACTION_SCALE,
  H2_OFFICIAL_XML,
  H2_OFFICIAL_XML_SHA256,
  get_h2_official_31_spec,
)

_HERE = Path(__file__).parent
H2_IDENTIFIED_PARAMETERS = (
  _HERE / "calibration" / "h2_identified_parameters.json"
)
H2_LOOP_XML = _HERE / "xmls" / "h2_loop" / "H2_loop.xml"
H2_LOOP_TARGET_MASS_KG = 75.8276195
H2_IDENTIFIED_ACTION_SCALE = dict(H2_OFFICIAL_31_ACTION_SCALE)
_WAIST_ORDER = (
  "waist_yaw_joint",
  "waist_roll_joint",
  "waist_pitch_joint",
)


def _load_parameters() -> dict[str, Any]:
  payload = json.loads(H2_IDENTIFIED_PARAMETERS.read_text())
  if payload.get("schema_version") != 1:
    raise ValueError("Unsupported H2 identification schema")

  if payload.get("base_model", {}).get("sha256") != H2_OFFICIAL_XML_SHA256:
    raise ValueError("H2 identification base-model hash does not match training XML")

  digest = hashlib.sha256(H2_OFFICIAL_XML.read_bytes()).hexdigest()
  if digest != H2_OFFICIAL_XML_SHA256:
    raise RuntimeError(
      f"Official H2 XML hash changed: expected {H2_OFFICIAL_XML_SHA256}, got {digest}"
    )

  direct_names: list[str] = []
  for group in payload["direct_joint_groups"].values():
    count = len(group["joint_order"])
    direct_names.extend(group["joint_order"])
    for key in (
      "armature_kg_m2",
      "passive_damping_nm_s_per_rad",
      "symmetric_coulomb_friction_nm",
    ):
      values = np.asarray(group[key], dtype=np.float64)
      if values.shape != (count,) or not np.isfinite(values).all():
        raise ValueError(f"Invalid identified direct-joint field: {key}")

      if np.any(values < 0.0):
        raise ValueError(f"Identified direct-joint field must be nonnegative: {key}")

    if int(group["delay_applied_samples"]) != 0:
      raise ValueError("Identified nominal direct-joint delay must be zero")

  if len(direct_names) != 12 or len(set(direct_names)) != 12:
    raise ValueError("Identification must contain 12 unique leg/ankle joints")

  waist = payload["waist_w1"]
  if tuple(waist["joint_order"]) != _WAIST_ORDER:
    raise ValueError("Identified waist order must be yaw, roll, pitch")

  damping = np.asarray(
    waist["coupled_damping_matrix_nm_s_per_rad"], dtype=np.float64
  )
  if damping.shape != (3, 3) or not np.isfinite(damping).all():
    raise ValueError("Invalid identified waist damping matrix")

  if not np.allclose(damping, damping.T, atol=1.0e-10):
    raise ValueError("Identified waist damping matrix must be symmetric")

  if float(np.linalg.eigvalsh(damping).min()) < -1.0e-10:
    raise ValueError("Identified waist damping matrix must be positive semidefinite")

  for key in (
    "armature_kg_m2",
    "coulomb_positive_nm",
    "coulomb_negative_nm",
    "stribeck_extra_nm",
  ):
    values = np.asarray(waist[key], dtype=np.float64)
    if values.shape != (3,) or not np.isfinite(values).all():
      raise ValueError(f"Invalid identified waist field: {key}")

    if np.any(values < 0.0):
      raise ValueError(f"Identified waist field must be nonnegative: {key}")

  controller = waist["controller"]
  if controller != {
    "kp": [300.0, 300.0, 300.0],
    "kd": [5.0, 5.0, 5.0],
    "effort_limit_nm": [120.0, 180.0, 180.0],
  }:
    raise ValueError("Identified waist controller contract changed")

  return payload


_PARAMETERS = _load_parameters()


def _loop_xml_mass() -> float:
  root = ElementTree.parse(H2_LOOP_XML).getroot()
  mass = sum(
    float(inertial.attrib["mass"])
    for inertial in root.findall(".//inertial")
  )
  if not math.isclose(mass, H2_LOOP_TARGET_MASS_KG, abs_tol=1.0e-8):
    raise RuntimeError(
      f"H2 loop mass changed: expected {H2_LOOP_TARGET_MASS_KG}, got {mass}"
    )

  return mass


def _apply_loop_total_mass(spec: mujoco.MjSpec) -> None:
  target_mass = _loop_xml_mass()
  compiled = spec.compile()
  source_mass = float(compiled.body_mass.sum())
  pelvis_id = int(compiled.body("pelvis").id)
  pelvis_mass = float(compiled.body_mass[pelvis_id])
  target_pelvis_mass = pelvis_mass + target_mass - source_mass
  if target_pelvis_mass <= 0.0:
    raise RuntimeError("H2 loop target mass produces a nonpositive pelvis mass")

  pelvis = next(body for body in spec.bodies if body.name == "pelvis")
  pelvis.explicitinertial = True
  pelvis.mass = target_pelvis_mass
  pelvis.ipos[:] = compiled.body_ipos[pelvis_id]
  pelvis.iquat[:] = compiled.body_iquat[pelvis_id]
  pelvis.inertia[:] = (
    compiled.body_inertia[pelvis_id] * target_pelvis_mass / pelvis_mass
  )


def _direct_joint_parameters() -> dict[str, dict[str, float]]:
  result: dict[str, dict[str, float]] = {}
  for group in _PARAMETERS["direct_joint_groups"].values():
    controller = group["controller"]
    for index, name in enumerate(group["joint_order"]):
      result[name] = {
        "armature": float(group["armature_kg_m2"][index]),
        "passive_damping": float(
          group["passive_damping_nm_s_per_rad"][index]
        ),
        "frictionloss": float(
          group["symmetric_coulomb_friction_nm"][index]
        ),
        "kp": float(controller["kp"][index]),
        "kd": float(controller["kd"][index]),
        "effort_limit": float(controller["effort_limit_nm"][index]),
      }

  return result


H2_IDENTIFIED_DIRECT_JOINTS = _direct_joint_parameters()


def get_h2_identified_31_spec() -> mujoco.MjSpec:
  spec = get_h2_official_31_spec()
  _apply_loop_total_mass(spec)
  for name, parameters in H2_IDENTIFIED_DIRECT_JOINTS.items():
    spec.joint(name).damping[0] = parameters["passive_damping"]

  for name in _WAIST_ORDER:
    joint = spec.joint(name)
    joint.damping[0] = 0.0
    joint.frictionloss = 0.0

  return spec


def _identified_direct_actuator(
  name: str, parameters: dict[str, float]
) -> IdealPdActuatorCfg:
  return IdealPdActuatorCfg(
    target_names_expr=(name,),
    stiffness=parameters["kp"],
    damping=parameters["kd"],
    effort_limit=parameters["effort_limit"],
    armature=parameters["armature"],
    frictionloss=parameters["frictionloss"],
  )


def _official_actuator(
  names: tuple[str, ...], stiffness: float, damping: float, effort_limit: float
) -> IdealPdActuatorCfg:
  return IdealPdActuatorCfg(
    target_names_expr=names,
    stiffness=stiffness,
    damping=damping,
    effort_limit=effort_limit,
    armature=0.01,
    frictionloss=0.2,
  )


_WAIST = _PARAMETERS["waist_w1"]
_WAIST_CONTROLLER = _WAIST["controller"]
H2_IDENTIFIED_31_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(
    *(
      _identified_direct_actuator(name, parameters)
      for name, parameters in H2_IDENTIFIED_DIRECT_JOINTS.items()
    ),
    H2IdentifiedWaistActuatorCfg(
      target_names_expr=_WAIST_ORDER,
      joint_order=_WAIST_ORDER,
      armatures=tuple(_WAIST["armature_kg_m2"]),
      stiffnesses=tuple(_WAIST_CONTROLLER["kp"]),
      dampings=tuple(_WAIST_CONTROLLER["kd"]),
      effort_limits=tuple(_WAIST_CONTROLLER["effort_limit_nm"]),
      coupled_damping=tuple(
        tuple(row) for row in _WAIST["coupled_damping_matrix_nm_s_per_rad"]
      ),
      coulomb_positive=tuple(_WAIST["coulomb_positive_nm"]),
      coulomb_negative=tuple(_WAIST["coulomb_negative_nm"]),
      stribeck_extra=tuple(_WAIST["stribeck_extra_nm"]),
      stribeck_velocity=float(_WAIST["stribeck_velocity_rad_per_s"]),
      smoothing_velocity=float(
        _WAIST["friction_smoothing_velocity_rad_per_s"]
      ),
    ),
    _official_actuator((".*_shoulder_pitch.*",), 40.0, 2.0, 130.0),
    _official_actuator(
      (
        ".*_shoulder_roll.*",
        ".*_shoulder_yaw.*",
        ".*_elbow.*",
        ".*_wrist_roll.*",
      ),
      40.0,
      2.0,
      60.0,
    ),
    _official_actuator(
      (".*_wrist_pitch.*", ".*_wrist_yaw.*"), 20.0, 1.0, 10.0
    ),
    _official_actuator(
      ("head_pitch_joint", "head_yaw_joint"), 50.0, 5.0, 50.0
    ),
  ),
  soft_joint_pos_limit_factor=0.9,
)


def get_h2_identified_31_robot_cfg() -> EntityCfg:
  return EntityCfg(
    init_state=HOME_KEYFRAME,
    spec_fn=get_h2_identified_31_spec,
    articulation=H2_IDENTIFIED_31_ARTICULATION,
  )
