"""Pinned H2 ContactAdapt V1 asset and control constants."""

from __future__ import annotations

from dataclasses import replace

from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

from .contact_adapt_actuator import ContactAdaptActuatorCfg
from .h2_constants import FULL_COLLISION, HOME_KEYFRAME
from .h2_official_constants import get_h2_official_31_spec


H2_CONTACT_ADAPT_ACTION_SCALE = {
  "left_hip_pitch_joint": 2.168118715,
  "left_hip_roll_joint": 0.864103436,
  "left_hip_yaw_joint": 1.424938321,
  "left_knee_joint": 1.876939893,
  "left_ankle_roll_joint": 0.383972585,
  "left_ankle_pitch_joint": 0.924792171,
  "right_hip_pitch_joint": 2.211830616,
  "right_hip_roll_joint": 0.949252069,
  "right_hip_yaw_joint": 1.015894294,
  "right_knee_joint": 1.940253854,
  "right_ankle_roll_joint": 0.383972585,
  "right_ankle_pitch_joint": 0.946951509,
  "waist_yaw_joint": 1.919830084,
  "waist_roll_joint": 0.575959980,
  "waist_pitch_joint": 0.575959980,
  "head_pitch_joint": 0.921525061,
  "head_yaw_joint": 1.919830084,
  "left_shoulder_pitch_joint": 3.264800072,
  "left_shoulder_roll_joint": 2.545399904,
  "left_shoulder_yaw_joint": 2.879800081,
  "left_elbow_joint": 2.130261660,
  "left_wrist_roll_joint": 1.825948596,
  "left_wrist_pitch_joint": 0.633599997,
  "left_wrist_yaw_joint": 1.342000008,
  "right_shoulder_pitch_joint": 3.264800072,
  "right_shoulder_roll_joint": 2.545399904,
  "right_shoulder_yaw_joint": 2.879800081,
  "right_elbow_joint": 2.041599989,
  "right_wrist_roll_joint": 2.879800081,
  "right_wrist_pitch_joint": 0.633599997,
  "right_wrist_yaw_joint": 1.342000008,
}


def _actuator(
  names: tuple[str, ...],
  *,
  kp: float,
  kd: float,
  limit: float,
  x1: float,
  x2: float,
) -> ContactAdaptActuatorCfg:
  return ContactAdaptActuatorCfg(
    target_names_expr=names,
    stiffness=kp,
    damping=kd,
    effort_limit=limit,
    full_torque_speed=x1,
    no_load_speed=x2,
    armature=0.01,
    frictionloss=0.0,
  )


H2_CONTACT_ADAPT_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(
    _actuator(
      (".*_hip_pitch.*", ".*_hip_roll.*", ".*_hip_yaw.*", ".*_knee.*"),
      kp=200.0, kd=4.0, limit=360.0, x1=14.5, x2=22.7,
    ),
    _actuator(
      (".*_ankle_roll.*",),
      kp=40.0, kd=2.0, limit=19.0, x1=30.86, x2=40.13,
    ),
    _actuator(
      (".*_ankle_pitch.*",),
      kp=40.0, kd=2.0, limit=66.88, x1=30.86, x2=40.13,
    ),
    _actuator(
      ("waist_yaw.*",),
      kp=150.0, kd=3.0, limit=120.0, x1=22.63, x2=35.52,
    ),
    _actuator(
      ("waist_roll.*", "waist_pitch.*"),
      kp=150.0, kd=3.0, limit=180.0, x1=22.63, x2=35.52,
    ),
    _actuator(
      (".*_shoulder_pitch.*",),
      kp=40.0, kd=2.0, limit=130.0, x1=22.63, x2=35.52,
    ),
    _actuator(
      (
        ".*_shoulder_roll.*", ".*_shoulder_yaw.*", ".*_elbow.*",
        ".*_wrist_roll.*",
      ),
      kp=40.0, kd=2.0, limit=60.0, x1=22.63, x2=35.52,
    ),
    _actuator(
      (".*_wrist_pitch.*", ".*_wrist_yaw.*"),
      kp=20.0, kd=1.0, limit=10.0, x1=27.0, x2=41.5,
    ),
    _actuator(
      ("head_pitch_joint", "head_yaw_joint"),
      kp=50.0, kd=5.0, limit=50.0, x1=22.63, x2=35.52,
    ),
  ),
  soft_joint_pos_limit_factor=0.9,
)


def _fast_joint_spec(name: str) -> tuple[float, float, float, float, float]:
  if any(key in name for key in ("hip_pitch", "hip_roll", "hip_yaw", "knee")):
    return 200.0, 4.0, 360.0, 14.5, 22.7

  if "ankle_roll" in name:
    return 40.0, 2.0, 19.0, 30.86, 40.13

  if "ankle_pitch" in name:
    return 40.0, 2.0, 66.88, 30.86, 40.13

  if name == "waist_yaw_joint":
    return 150.0, 3.0, 120.0, 22.63, 35.52

  if name in ("waist_roll_joint", "waist_pitch_joint"):
    return 150.0, 3.0, 180.0, 22.63, 35.52

  if "shoulder_pitch" in name:
    return 40.0, 2.0, 130.0, 22.63, 35.52

  if any(
    key in name
    for key in ("shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll")
  ):
    return 40.0, 2.0, 60.0, 22.63, 35.52

  if any(key in name for key in ("wrist_pitch", "wrist_yaw")):
    return 20.0, 1.0, 10.0, 27.0, 41.5

  if name in ("head_pitch_joint", "head_yaw_joint"):
    return 50.0, 5.0, 50.0, 22.63, 35.52

  raise ValueError(f"No ContactAdapt actuator specification for {name!r}")


_FAST_JOINT_SPECS = {
  name: _fast_joint_spec(name) for name in H2_CONTACT_ADAPT_ACTION_SCALE
}

# Linear FullTarget normalization derived from the H2 ContactAdapt actuator
# contract.  The H2 mature 0.45-rad exploration anchor caps unusually large
# upper-body effort/Kp ratios without restricting the unbounded policy output.
H2_CONTACT_ADAPT_LINEAR_ACTION_SCALE = {
  name: min(0.25 * values[2] / values[0], 0.45)
  for name, values in _FAST_JOINT_SPECS.items()
}

H2_CONTACT_ADAPT_FAST_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(
    ContactAdaptActuatorCfg(
      target_names_expr=tuple(H2_CONTACT_ADAPT_ACTION_SCALE),
      stiffness={name: values[0] for name, values in _FAST_JOINT_SPECS.items()},
      damping={name: values[1] for name, values in _FAST_JOINT_SPECS.items()},
      effort_limit={name: values[2] for name, values in _FAST_JOINT_SPECS.items()},
      full_torque_speed={
        name: values[3] for name, values in _FAST_JOINT_SPECS.items()
      },
      no_load_speed={
        name: values[4] for name, values in _FAST_JOINT_SPECS.items()
      },
      armature=0.01,
      frictionloss=0.0,
      fast_mode=True,
    ),
  ),
  soft_joint_pos_limit_factor=0.9,
)


def get_h2_contact_adapt_robot_cfg() -> EntityCfg:
  return EntityCfg(
    init_state=replace(HOME_KEYFRAME),
    collisions=(FULL_COLLISION,),
    spec_fn=get_h2_official_31_spec,
    articulation=H2_CONTACT_ADAPT_ARTICULATION,
  )


def get_h2_contact_adapt_fast_robot_cfg() -> EntityCfg:
  return EntityCfg(
    init_state=replace(HOME_KEYFRAME),
    collisions=(FULL_COLLISION,),
    spec_fn=get_h2_official_31_spec,
    articulation=H2_CONTACT_ADAPT_FAST_ARTICULATION,
  )
