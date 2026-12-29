"""Unitree H2 constants, aligned with the official unitree_rl_mjlab model."""

from pathlib import Path

import mujoco

from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.os import update_assets
from mjlab.utils.spec_config import CollisionCfg
from src import SRC_PATH
from src.assets.robots.unitree_g1.unitree_actuators import UnitreeActuatorCfg

H2_XML: Path = (
  SRC_PATH / "assets" / "robots" / "unitree_h2" / "xmls" / "h2.xml"
)
assert H2_XML.exists()


def get_assets(meshdir: str) -> dict[str, bytes]:
  assets: dict[str, bytes] = {}
  update_assets(assets, H2_XML.parent / "assets", meshdir)
  return assets


def get_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec.from_file(str(H2_XML))
  spec.assets = get_assets(spec.meshdir)
  return spec


H2_ACTUATOR_LEG = BuiltinPositionActuatorCfg(
  target_names_expr=(
    ".*_hip_pitch.*",
    ".*_hip_roll.*",
    ".*_hip_yaw.*",
    ".*_knee.*",
  ),
  stiffness=200.0,
  damping=4.0,
  effort_limit=360.0,
  armature=0.01,
)
H2_ACTUATOR_ANKLE_ROLL = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_ankle_roll.*",),
  stiffness=40.0,
  damping=2.0,
  effort_limit=19.0,
  armature=0.01,
)
H2_ACTUATOR_ANKLE_PITCH = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_ankle_pitch.*",),
  stiffness=40.0,
  damping=2.0,
  effort_limit=66.0,
  armature=0.01,
)
H2_ACTUATOR_WAIST = BuiltinPositionActuatorCfg(
  target_names_expr=("waist_.*",),
  stiffness=150.0,
  damping=3.0,
  effort_limit=120.0,
  armature=0.01,
)
H2_ACTUATOR_ARM = BuiltinPositionActuatorCfg(
  target_names_expr=(
    ".*_shoulder_pitch.*",
    ".*_shoulder_roll.*",
    ".*_shoulder_yaw.*",
    ".*_elbow.*",
    ".*_wrist_roll.*",
  ),
  stiffness=40.0,
  damping=2.0,
  effort_limit=54.0,
  armature=0.01,
)
H2_ACTUATOR_WRIST = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_wrist_pitch.*", ".*_wrist_yaw.*"),
  stiffness=20.0,
  damping=1.0,
  effort_limit=25.0,
  armature=0.01,
)


def _physical_proxy_actuator(
  baseline: BuiltinPositionActuatorCfg,
  *,
  full_torque_speed: float,
  no_load_speed: float,
) -> UnitreeActuatorCfg:
  """Add a G1-style motor envelope using explicitly uncalibrated H2 proxies.

  Unitree's public H2 model supplies PD gains, torque limits, and armature but
  not torque-speed or friction measurements.  The normalized friction levels
  match the order used by the public G1 actuator model; they are intended for
  sensitivity testing, not as identified H2 motor parameters.
  """
  effort_limit = baseline.effort_limit
  assert effort_limit is not None
  return UnitreeActuatorCfg(
    target_names_expr=baseline.target_names_expr,
    stiffness=baseline.stiffness,
    damping=baseline.damping,
    effort_limit=effort_limit,
    armature=baseline.armature,
    X1=full_torque_speed,
    X2=no_load_speed,
    Y1=effort_limit,
    Y2=effort_limit,
    Fs=0.02 * effort_limit,
    Fd=0.002 * effort_limit,
    Va=0.01,
  )


H2_PHYSICAL_PROXY_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(
    _physical_proxy_actuator(
      H2_ACTUATOR_LEG, full_torque_speed=14.5, no_load_speed=22.7
    ),
    _physical_proxy_actuator(
      H2_ACTUATOR_ANKLE_ROLL, full_torque_speed=30.86, no_load_speed=40.13
    ),
    _physical_proxy_actuator(
      H2_ACTUATOR_ANKLE_PITCH, full_torque_speed=30.86, no_load_speed=40.13
    ),
    _physical_proxy_actuator(
      H2_ACTUATOR_WAIST, full_torque_speed=22.63, no_load_speed=35.52
    ),
    _physical_proxy_actuator(
      H2_ACTUATOR_ARM, full_torque_speed=22.63, no_load_speed=35.52
    ),
    _physical_proxy_actuator(
      H2_ACTUATOR_WRIST, full_torque_speed=27.0, no_load_speed=41.5
    ),
  ),
  soft_joint_pos_limit_factor=0.9,
)

HOME_KEYFRAME = EntityCfg.InitialStateCfg(
  pos=(0, 0, 1.03),
  joint_pos={
    ".*_hip_pitch_joint": -0.25,
    ".*_knee_joint": 0.5,
    ".*_ankle_pitch_joint": -0.25,
    ".*_shoulder_pitch_joint": 0.35,
    ".*_elbow_joint": 0.87,
    "left_shoulder_roll_joint": 0.18,
    "right_shoulder_roll_joint": -0.18,
  },
  joint_vel={".*": 0.0},
)

FULL_COLLISION = CollisionCfg(
  geom_names_expr=(".*_collision",),
  condim={r"^(left|right)_foot[1-7]_collision$": 3, ".*_collision": 1},
  priority={r"^(left|right)_foot[1-7]_collision$": 1},
  friction={r"^(left|right)_foot[1-7]_collision$": (0.6,)},
)

H2_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(
    H2_ACTUATOR_LEG,
    H2_ACTUATOR_ANKLE_ROLL,
    H2_ACTUATOR_ANKLE_PITCH,
    H2_ACTUATOR_WAIST,
    H2_ACTUATOR_ARM,
    H2_ACTUATOR_WRIST,
  ),
  soft_joint_pos_limit_factor=0.9,
)


def get_h2_robot_cfg() -> EntityCfg:
  return EntityCfg(
    init_state=HOME_KEYFRAME,
    collisions=(FULL_COLLISION,),
    spec_fn=get_spec,
    articulation=H2_ARTICULATION,
  )


def get_h2_physical_proxy_robot_cfg() -> EntityCfg:
  """Return H2 with a G1-style, not-yet-calibrated actuator model."""
  return EntityCfg(
    init_state=HOME_KEYFRAME,
    collisions=(FULL_COLLISION,),
    spec_fn=get_spec,
    articulation=H2_PHYSICAL_PROXY_ARTICULATION,
  )


H2_ACTION_SCALE: dict[str, float] = {}
for actuator in H2_ARTICULATION.actuators:
  assert isinstance(actuator, BuiltinPositionActuatorCfg)
  assert actuator.effort_limit is not None
  for name in actuator.target_names_expr:
    H2_ACTION_SCALE[name] = 0.25 * actuator.effort_limit / actuator.stiffness
