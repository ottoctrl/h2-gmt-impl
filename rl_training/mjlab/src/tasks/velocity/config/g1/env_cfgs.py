"""Unitree G1 velocity environment configurations."""

from pathlib import Path

from src.assets.robots import (
  G1_ACTION_SCALE,
  get_g1_robot_cfg,
)
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg, RayCastSensorCfg
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from src.tasks.velocity.mdp.actions_upper_disturb import (
  JointPositionUpperDisturbActionCfg,
)
from src.tasks.velocity.mdp.actions_upper_gmr import JointPositionUpperGmrActionCfg
from src.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg


def unitree_g1_rough_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create Unitree G1 rough terrain velocity configuration."""
  cfg = make_velocity_env_cfg()

  cfg.sim.mujoco.ccd_iterations = 1000
  cfg.sim.contact_sensor_maxmatch = 500
  cfg.sim.nconmax = 48

  cfg.scene.entities = {"robot": get_g1_robot_cfg()}

  # Set raycast sensor frame to G1 pelvis.
  for sensor in cfg.scene.sensors or ():
    if sensor.name == "terrain_scan":
      assert isinstance(sensor, RayCastSensorCfg)
      sensor.frame.name = "pelvis"

  site_names = ("left_foot", "right_foot")
  geom_names = tuple(
    f"{side}_foot{i}_collision" for side in ("left", "right") for i in range(1, 8)
  )

  feet_ground_cfg = ContactSensorCfg(
    name="feet_ground_contact",
    primary=ContactMatch(
      mode="subtree",
      pattern=r"^(left_ankle_roll_link|right_ankle_roll_link)$",
      entity="robot",
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    track_air_time=True,
  )
  self_collision_cfg = ContactSensorCfg(
    name="self_collision",
    primary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
    secondary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=4,
  )
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (
    feet_ground_cfg,
    self_collision_cfg,
  )

  if cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None:
    cfg.scene.terrain.terrain_generator.curriculum = True

  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.scale = G1_ACTION_SCALE

  cfg.viewer.body_name = "torso_link"

  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  twist_cmd.viz.z_offset = 1.15

  cfg.observations["critic"].terms["foot_height"].params[
    "asset_cfg"
  ].site_names = site_names

  cfg.events["foot_friction"].params["asset_cfg"].geom_names = geom_names
  cfg.events["base_com"].params["asset_cfg"].body_names = ("torso_link",)

  # Rationale for std values:
  # - Knees/hip_pitch get the loosest std to allow natural leg bending during stride.
  # - Hip roll/yaw stay tighter to prevent excessive lateral sway and keep gait stable.
  # - Ankle roll is very tight for balance; ankle pitch looser for foot clearance.
  # - Waist roll/pitch stay tight to keep the torso upright and stable.
  # - Shoulders/elbows get moderate freedom for natural arm swing during walking.
  # - Wrists are loose (0.3) since they don't affect balance much.
  # Running values are ~1.5-2x walking values to accommodate larger motion range.
  cfg.rewards["pose"].params["std_standing"] = {".*": 0.05}
  cfg.rewards["pose"].params["std_walking"] = {
    # Lower body.
    r".*hip_pitch.*": 0.5,
    r".*hip_roll.*": 0.15,
    r".*hip_yaw.*": 0.15,
    r".*knee.*": 0.5,
    r".*ankle_pitch.*": 0.15,
    r".*ankle_roll.*": 0.1,
    # Waist.
    r".*waist_yaw.*": 0.15,
    r".*waist_roll.*": 0.1,
    r".*waist_pitch.*": 0.1,
    # Arms.
    r".*shoulder_pitch.*": 0.15,
    r".*shoulder_roll.*": 0.1,
    r".*shoulder_yaw.*": 0.1,
    r".*elbow.*": 0.1,
    r".*wrist.*": 0.1,
  }
  cfg.rewards["pose"].params["std_running"] = {
    # Lower body.
    r".*hip_pitch.*": 0.5,
    r".*hip_roll.*": 0.25,
    r".*hip_yaw.*": 0.25,
    r".*knee.*": 0.5,
    r".*ankle_pitch.*": 0.25,
    r".*ankle_roll.*": 0.1,
    # Waist.
    r".*waist_yaw.*": 0.25,
    r".*waist_roll.*": 0.1,
    r".*waist_pitch.*": 0.1,
    # Arms.
    r".*shoulder_pitch.*": 0.25,
    r".*shoulder_roll.*": 0.1,
    r".*shoulder_yaw.*": 0.1,
    r".*elbow.*": 0.1,
    r".*wrist.*": 0.1,
  }

  cfg.rewards["body_orientation_l2"].params["asset_cfg"].body_names = ("torso_link",)
  cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("torso_link",)
  cfg.rewards["foot_clearance"].params["asset_cfg"].site_names = site_names
  cfg.rewards["foot_slip"].params["asset_cfg"].site_names = site_names
  cfg.rewards["self_collisions"] = RewardTermCfg(
    func=mdp.self_collision_cost,
    weight=-1.0,
    params={"sensor_name": self_collision_cfg.name, "force_threshold": 10.0},
  )

  # Apply play mode overrides.
  if play:
    # Effectively infinite episode length.
    cfg.episode_length_s = int(1e9)

    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    cfg.curriculum = {}
    cfg.events["randomize_terrain"] = EventTermCfg(
      func=envs_mdp.randomize_terrain,
      mode="reset",
      params={},
    )

    if cfg.scene.terrain is not None:
      if cfg.scene.terrain.terrain_generator is not None:
        cfg.scene.terrain.terrain_generator.curriculum = False
        cfg.scene.terrain.terrain_generator.num_cols = 5
        cfg.scene.terrain.terrain_generator.num_rows = 5
        cfg.scene.terrain.terrain_generator.border_width = 10.0

  return cfg


def unitree_g1_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create Unitree G1 flat terrain velocity configuration."""
  cfg = unitree_g1_rough_env_cfg(play=play)

  cfg.sim.njmax = 300
  cfg.sim.mujoco.ccd_iterations = 50
  cfg.sim.contact_sensor_maxmatch = 64
  cfg.sim.nconmax = None

  # Switch to flat terrain.
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "plane"
  cfg.scene.terrain.terrain_generator = None

  # Remove raycast sensor and height scan (no terrain to scan).
  cfg.scene.sensors = tuple(
    s for s in (cfg.scene.sensors or ()) if s.name != "terrain_scan"
  )
  del cfg.observations["actor"].terms["height_scan"]
  del cfg.observations["critic"].terms["height_scan"]

  # Disable terrain curriculum (not present in play mode since rough clears all).
  cfg.curriculum.pop("terrain_levels", None)

  if play:
    twist_cmd = cfg.commands["twist"]
    assert isinstance(twist_cmd, UniformVelocityCommandCfg)
    twist_cmd.ranges.lin_vel_x = (-0.5, 1.0)
    twist_cmd.ranges.lin_vel_y = (-0.5, 0.5)
    twist_cmd.ranges.ang_vel_z = (-0.5, 0.5)

  return cfg


def unitree_g1_stand_only_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Flat-plane free-base standing skill (no locomotion command).

  Used as the self-trained lower-body stand layer for teleop methodology
  (G1 is the test platform; swap robot assets later).
  """
  cfg = unitree_g1_flat_env_cfg(play=play)

  # Always sample standing envs; command stays near zero.
  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  twist_cmd.rel_standing_envs = 1.0
  twist_cmd.heading_command = False
  twist_cmd.ranges.lin_vel_x = (0.0, 0.0)
  twist_cmd.ranges.lin_vel_y = (0.0, 0.0)
  twist_cmd.ranges.ang_vel_z = (0.0, 0.0)
  # Must be None when heading_command=False (mjlab UniformVelocityCommand guard).
  twist_cmd.ranges.heading = None

  # Tighter reset around stand pose.
  cfg.events["reset_base"].params["pose_range"] = {
    "x": (-0.05, 0.05),
    "y": (-0.05, 0.05),
    "z": (0.0, 0.0),
    "yaw": (-0.3, 0.3),
  }
  cfg.events["reset_robot_joints"].params["position_range"] = (-0.08, 0.08)
  cfg.events["reset_robot_joints"].params["velocity_range"] = (-0.1, 0.1)

  # Milder pushes than locomotion (still need disturbance for robustness).
  if "push_robot" in cfg.events:
    cfg.events["push_robot"].interval_range_s = (3.0, 8.0)
    cfg.events["push_robot"].params["velocity_range"] = {
      "x": (-0.2, 0.2),
      "y": (-0.2, 0.2),
      "z": (-0.05, 0.05),
      "roll": (-0.15, 0.15),
      "pitch": (-0.15, 0.15),
      "yaw": (-0.2, 0.2),
    }

  # Drop locomotion-centric rewards; emphasize upright stand + nominal pose.
  for key in (
    "track_linear_velocity",
    "track_angular_velocity",
    "foot_gait",
    "foot_clearance",
    "foot_slip",
    "soft_landing",
  ):
    cfg.rewards.pop(key, None)

  cfg.rewards["stand_still"].weight = -2.0
  cfg.rewards["pose"].weight = 2.0
  cfg.rewards["pose"].params["std_standing"] = {".*": 0.08}
  cfg.rewards["body_orientation_l2"].weight = -2.0
  cfg.rewards["body_ang_vel"].weight = -0.1
  cfg.rewards["is_terminated"].weight = -100.0

  # No velocity curriculum.
  cfg.curriculum.pop("command_vel", None)

  cfg.episode_length_s = 20.0
  if play:
    cfg.episode_length_s = int(1e9)

  return cfg


_LEG_JOINT_EXPR = (".*_hip_.*", ".*_knee_.*", ".*_ankle_.*")


def unitree_g1_stand_1b_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Stand-only + upper-body disturbance (phase 1b).

  Same obs/action dims as Stand-Only so we can fine-tune from that checkpoint.
  Upper waist/arm targets are forced (policy upper residual ignored); legs stay
  under policy control. Pose / stand_still rewards apply to legs only.
  """
  cfg = unitree_g1_stand_only_env_cfg(play=play)

  old = cfg.actions["joint_pos"]
  assert isinstance(old, JointPositionActionCfg)
  cfg.actions["joint_pos"] = JointPositionUpperDisturbActionCfg(
    entity_name=old.entity_name,
    actuator_names=old.actuator_names,
    scale=old.scale,
    use_default_offset=old.use_default_offset,
    disturb_range=0.28,
    disturb_range_map={
      ".*waist_.*": 0.12,
      ".*shoulder_.*": 0.28,
      ".*elbow_.*": 0.25,
      ".*wrist_.*": 0.18,
    },
    resample_time_s=(2.0, 5.0),
    blend_time_s=0.6,
  )

  # Play-only: larger / faster upper motion so disturbance is obvious in the viewer.
  # Training amplitude stays mild (curriculum); this does not change train-1b.
  if play:
    action = cfg.actions["joint_pos"]
    assert isinstance(action, JointPositionUpperDisturbActionCfg)
    action.disturb_range = 0.55
    action.disturb_range_map = {
      ".*waist_.*": 0.25,
      ".*shoulder_.*": 0.70,
      ".*elbow_.*": 0.60,
      ".*wrist_.*": 0.40,
    }
    action.resample_time_s = (1.0, 2.0)
    action.blend_time_s = 0.35

  # Pose / stand_still should not fight the forced upper motion.
  cfg.rewards["pose"].params["asset_cfg"] = SceneEntityCfg(
    "robot", joint_names=_LEG_JOINT_EXPR
  )
  cfg.rewards["pose"].params["std_standing"] = {".*": 0.08}
  cfg.rewards["pose"].params["std_walking"] = {".*": 0.15}
  cfg.rewards["pose"].params["std_running"] = {".*": 0.25}

  cfg.rewards["stand_still"].params["asset_cfg"] = SceneEntityCfg(
    "robot", joint_names=_LEG_JOINT_EXPR
  )

  # Slightly stronger push so legs practice recovering while arms move.
  if "push_robot" in cfg.events:
    cfg.events["push_robot"].params["velocity_range"] = {
      "x": (-0.25, 0.25),
      "y": (-0.25, 0.25),
      "z": (-0.05, 0.05),
      "roll": (-0.2, 0.2),
      "pitch": (-0.2, 0.2),
      "yaw": (-0.25, 0.25),
    }

  return cfg


_STAND_1C_MOTION_NPZ = (
  f"{Path(__file__).resolve().parents[7]}/experiments/g1_stand_track_v1/"
  "trajectories/stand_1c_upper_gmr.npz"
)


def unitree_g1_stand_1c_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Stand-1b + GMR upper replay (phase 1c).

  Same obs/action dims as Stand-1b / Stand-Only. Upper targets stream from
  packed in-place GMR clips (scaled toward default); legs stay under policy.
  """
  cfg = unitree_g1_stand_1b_env_cfg(play=play)
  old = cfg.actions["joint_pos"]
  cfg.actions["joint_pos"] = JointPositionUpperGmrActionCfg(
    entity_name=old.entity_name,
    actuator_names=old.actuator_names,
    scale=old.scale,
    use_default_offset=old.use_default_offset,
    motion_npz=_STAND_1C_MOTION_NPZ,
    scale_range=(0.60, 1.00),
    blend_time_s=0.35,
  )
  if play:
    action = cfg.actions["joint_pos"]
    assert isinstance(action, JointPositionUpperGmrActionCfg)
    action.scale_range = (1.0, 1.0)
    action.blend_time_s = 0.25

  return cfg
