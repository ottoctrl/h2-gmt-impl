"""Unitree H2 asset derived from the official ``unitree_mujoco`` model."""

from __future__ import annotations

import hashlib
from pathlib import Path

import mujoco

from mjlab.actuator import IdealPdActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.os import update_assets

from .h2_constants import H2_ACTION_SCALE, HOME_KEYFRAME

H2_OFFICIAL_XML = Path(__file__).resolve().parents[4] / "assets/unitree_h2/supermimic_official_2ac63ffc/h2_mujoco.xml"
H2_OFFICIAL_XML_SHA256 = (
  "2ac63ffc436fd4a368a448acacfd4f0915e7f986596b254fa681b6a95b69c47f"
)

_HEAD_JOINTS = {"head_pitch_joint", "head_yaw_joint"}
_FOOT_SITE_POS = {
  "left": (0.04, 0.0365, -0.05),
  "right": (0.04, -0.0365, -0.05),
}


def _verify_source() -> None:
  if not H2_OFFICIAL_XML.is_file():
    raise FileNotFoundError(f"Official Unitree H2 model missing: {H2_OFFICIAL_XML}")

  digest = hashlib.sha256(H2_OFFICIAL_XML.read_bytes()).hexdigest()
  if digest != H2_OFFICIAL_XML_SHA256:
    raise RuntimeError(
      "Official Unitree H2 model changed; update the pinned training contract "
      f"after review: expected {H2_OFFICIAL_XML_SHA256}, got {digest}"
    )


def _name_collision_geoms(spec: mujoco.MjSpec) -> None:
  for body in spec.bodies:
    collision_geoms = [
      geom for geom in body.geoms if geom.contype != 0 or geom.conaffinity != 0
    ]
    if not collision_geoms:
      continue

    if body.name in ("left_ankle_pitch_link", "right_ankle_pitch_link"):
      if len(collision_geoms) != 7:
        raise RuntimeError(
          f"Official H2 {body.name} must have 7 collision geoms, "
          f"got {len(collision_geoms)}"
        )

      side = body.name.split("_", 1)[0]
      for index, geom in enumerate(collision_geoms, start=1):
        geom.name = f"{side}_foot{index}_collision"

      continue

    for index, geom in enumerate(collision_geoms, start=1):
      suffix = "" if len(collision_geoms) == 1 else str(index)
      geom.name = f"{body.name}{suffix}_collision"


def _add_tracking_sites(spec: mujoco.MjSpec) -> None:
  for side, pos in _FOOT_SITE_POS.items():
    body = next(
      body for body in spec.bodies if body.name == f"{side}_ankle_pitch_link"
    )
    body.add_site(name=f"{side}_foot", pos=pos, size=(0.01, 0.0, 0.0))

  for side in ("left", "right"):
    body = next(
      body for body in spec.bodies if body.name == f"{side}_wrist_yaw_link"
    )
    body.add_site(name=f"{side}_palm", pos=(0.08, 0.0, 0.0), size=(0.01, 0.0, 0.0))


def _add_training_sensors(spec: mujoco.MjSpec) -> None:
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


def _get_h2_official_spec(*, include_head: bool) -> mujoco.MjSpec:
  """Load the pinned Unitree MuJoCo H2 body, optionally retaining its head."""
  _verify_source()
  spec = mujoco.MjSpec.from_file(str(H2_OFFICIAL_XML))

  assets: dict[str, bytes] = {}
  update_assets(assets, H2_OFFICIAL_XML.parent / "meshes", spec.meshdir)
  spec.assets = assets

  for actuator in list(spec.actuators):
    spec.delete(actuator)

  for sensor in list(spec.sensors):
    spec.delete(sensor)

  if not include_head:
    for joint in list(spec.joints):
      if joint.name in _HEAD_JOINTS:
        spec.delete(joint)

  _name_collision_geoms(spec)
  _add_tracking_sites(spec)
  _add_training_sensors(spec)
  return spec


def get_h2_official_spec() -> mujoco.MjSpec:
  return _get_h2_official_spec(include_head=False)


def get_h2_official_31_spec() -> mujoco.MjSpec:
  return _get_h2_official_spec(include_head=True)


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


H2_OFFICIAL_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(
    _ideal_pd(
      (".*_hip_pitch.*", ".*_hip_roll.*", ".*_hip_yaw.*", ".*_knee.*"),
      stiffness=200.0,
      damping=4.0,
      effort_limit=360.0,
    ),
    _ideal_pd(
      (".*_ankle_roll.*",),
      stiffness=40.0,
      damping=2.0,
      effort_limit=19.0,
    ),
    _ideal_pd(
      (".*_ankle_pitch.*",),
      stiffness=40.0,
      damping=2.0,
      effort_limit=66.88,
    ),
    _ideal_pd(
      ("waist_yaw.*",),
      stiffness=150.0,
      damping=3.0,
      effort_limit=120.0,
    ),
    _ideal_pd(
      ("waist_roll.*", "waist_pitch.*"),
      stiffness=150.0,
      damping=3.0,
      effort_limit=180.0,
    ),
    _ideal_pd(
      (".*_shoulder_pitch.*",),
      stiffness=40.0,
      damping=2.0,
      effort_limit=130.0,
    ),
    _ideal_pd(
      (
        ".*_shoulder_roll.*",
        ".*_shoulder_yaw.*",
        ".*_elbow.*",
        ".*_wrist_roll.*",
      ),
      stiffness=40.0,
      damping=2.0,
      effort_limit=60.0,
    ),
    _ideal_pd(
      (".*_wrist_pitch.*", ".*_wrist_yaw.*"),
      stiffness=20.0,
      damping=1.0,
      effort_limit=10.0,
    ),
  ),
  soft_joint_pos_limit_factor=0.9,
)

H2_OFFICIAL_ACTION_SCALE = dict(H2_ACTION_SCALE)

# Unitree MuJoCo defines each head motor with a 50 N m limit. Its MJCF does
# not specify position-servo gains; these match the H2 SDK head hold in IOSDK.
H2_OFFICIAL_31_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(
    *H2_OFFICIAL_ARTICULATION.actuators,
    _ideal_pd(
      ("head_pitch_joint", "head_yaw_joint"),
      stiffness=50.0,
      damping=5.0,
      effort_limit=50.0,
    ),
  ),
  soft_joint_pos_limit_factor=0.9,
)
H2_OFFICIAL_31_ACTION_SCALE = {
  **H2_OFFICIAL_ACTION_SCALE,
  "head_pitch_joint": 0.25,
  "head_yaw_joint": 0.25,
}


def get_h2_official_robot_cfg() -> EntityCfg:
  return EntityCfg(
    init_state=HOME_KEYFRAME,
    spec_fn=get_h2_official_spec,
    articulation=H2_OFFICIAL_ARTICULATION,
  )


def get_h2_official_31_robot_cfg() -> EntityCfg:
  return EntityCfg(
    init_state=HOME_KEYFRAME,
    spec_fn=get_h2_official_31_spec,
    articulation=H2_OFFICIAL_31_ARTICULATION,
  )
