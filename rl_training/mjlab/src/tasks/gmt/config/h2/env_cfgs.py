"""Unitree H2 variants of the established GMT tasks."""

from pathlib import Path
import math
from copy import deepcopy
from dataclasses import asdict, fields, replace

import mujoco

from mjlab.actuator import DelayedActuatorCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.envs.mdp import rewards as base_mdp_rewards
from mjlab.envs.mdp import terminations as base_mdp_terminations
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from src.assets.robots import (
  H2_CONTACT_ADAPT_ACTION_SCALE,
  H2_CONTACT_ADAPT_LINEAR_ACTION_SCALE,
  H2_ACTION_SCALE,
  H2_IDENTIFIED_ACTION_SCALE,
  H2_FULL_INERTIA_ACTION_SCALE,
  H2_PADDED_31_ACTION_SCALE,
  H2_OFFICIAL_ACTION_SCALE,
  H2_OFFICIAL_31_ACTION_SCALE,
  H2_LOOP_ACTION_SCALE,
  H2_SONIC_SERIAL_ACTION_SCALE,
  get_h2_physical_proxy_robot_cfg,
  get_h2_contact_adapt_fast_robot_cfg,
  get_h2_contact_adapt_robot_cfg,
  get_h2_identified_31_robot_cfg,
  get_h2_identified_full_inertia_31_robot_cfg,
  get_h2_padded_31_robot_cfg,
  get_h2_loop_245500_robot_cfg,
  get_h2_loop_robot_cfg,
  get_h2_official_31_robot_cfg,
  get_h2_official_robot_cfg,
  get_h2_robot_cfg,
  get_h2_sonic_serial_31_robot_cfg,
)
from src.tasks.gmt import mdp as gmt_mdp
from src.tasks.gmt.h2_mlp_latent_tracking import h2_mlp_latent_aux
from src.assets.robots.unitree_h2.velocity_position_actuator import VelocityPositionActuatorCfg
from src.tasks.gmt.config.g1.env_cfgs import (
  GMT_ACTION_CLIP,
  unitree_g1_gmt_history_tcn_reward_v2_2_env_cfg,
  unitree_g1_gmt_history_tcn_reward_v2_3_env_cfg,
  unitree_g1_gmt_history_tcn_reward_v2_2_zero_vdes_env_cfg,
  unitree_g1_gmt_rgmt_reward_v2_2_env_cfg,
)

H2_GMT_MOTION_NPZ = (
  f"{Path(__file__).resolve().parents[7]}/experiments/h2_gmt_v1/"
  "trajectories/h2_gmt_train_flat2415_v1.npz"
)
H2_OFFICIAL_GMT_MOTION_NPZ = (
  f"{Path(__file__).resolve().parents[7]}/experiments/h2_gmt_v1/"
  "trajectories/h2_gmt_train_flat2498_official_mujoco_v1.npz"
)
H2_OFFICIAL_31_GMT_MOTION_NPZ = (
  f"{Path(__file__).resolve().parents[7]}/experiments/h2_gmt_v1/"
  "trajectories/h2_gmt_train_31_stability_curated_plus_field_noitom_aug_v1.npz"
)
H2_OFFICIAL_31_MOCAP_MOTION_NPZ = (
  f"{Path(__file__).resolve().parents[7]}/experiments/h2_gmt_v1/"
  "trajectories/h2_gmt_train_31_curated2492_field318_v1.npz"
)
H2_OFFICIAL_31_MOCAP_FAMILY_JSON = (
  f"{Path(__file__).resolve().parents[7]}/experiments/h2_gmt_v1/"
  "trajectories/h2_gmt_train_31_curated2492_field318_v1.families.json"
)
H2_CONTACT_ADAPT_TRAIN_MOTION_NPZ = (
  f"{Path(__file__).resolve().parents[7]}/experiments/h2_gmt_v1/"
  "trajectories/h2_gmt_contact_adapt_seed42_v1.train.npz"
)
H2_CONTACT_ADAPT_TRAIN_FAMILY_JSON = (
  f"{Path(__file__).resolve().parents[7]}/experiments/h2_gmt_v1/"
  "trajectories/h2_gmt_contact_adapt_seed42_v1.train.families.json"
)


def _disable_multiccd(spec: mujoco.MjSpec) -> None:
  spec.option.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_MULTICCD)


H2_OFFICIAL_31_MOCAP_REFERENCE_DYNAMICS_NPZ = (
  f"{Path(__file__).resolve().parents[7]}/experiments/h2_gmt_v1/"
  "trajectories/h2_gmt_train_31_curated2492_field318_v1."
  "reference_dynamics_v1.npz"
)
H2_OFFICIAL_31_NATIVE_RECOVERY_MOTION_NPZ = (
  f"{Path(__file__).resolve().parents[7]}/experiments/h2_gmt_v1/"
  "trajectories/h2_gmt_train_31_curated2492_field318_093822transitions_v1.npz"
)
H2_OFFICIAL_31_NATIVE_RECOVERY_FAMILY_JSON = (
  f"{Path(__file__).resolve().parents[7]}/experiments/h2_gmt_v1/"
  "trajectories/h2_gmt_train_31_curated2492_field318_093822transitions_v1."
  "families.json"
)
H2_OFFICIAL_31_NATIVE_RECOVERY_REFERENCE_DYNAMICS_NPZ = (
  f"{Path(__file__).resolve().parents[7]}/experiments/h2_gmt_v1/"
  "trajectories/h2_gmt_train_31_curated2492_field318_093822transitions_v1."
  "reference_dynamics_v1.npz"
)
H2_REAL_OBS_REFERENCE_DYNAMICS_NPZ = (
  f"{Path(__file__).resolve().parents[7]}/experiments/h2_gmt_v1/"
  "trajectories/h2_gmt_train_flat2498_official_mujoco_v1."
  "reference_dynamics_v1.npz"
)
H2_REAL_OBS_AUX_CALIBRATION_JSON = (
  f"{Path(__file__).resolve().parents[7]}/experiments/h2_gmt_v1/"
  "h2_real_obs_aux_noise_v1.json"
)

_LEG_JOINTS = (".*_hip_.*", ".*_knee_.*", ".*_ankle_.*")
_WAIST_JOINTS = (".*waist_.*",)
_UPPER_JOINTS = (".*_shoulder_.*", ".*_elbow_.*", ".*_wrist_.*")
_ANKLE_JOINTS = (".*_ankle_.*",)
_H2_NONFOOT_BODY = (
  r"^(pelvis|torso_link|head_(?:pitch|yaw)_link|.*waist_.*_link|"
  r".*_hip_.*_link|.*_knee_link|.*_shoulder_.*_link|.*_elbow_link|"
  r".*_wrist_.*_link)$"
)

_CONTACT_ADAPT_CORRECTION_SCALE = {
  (
    r"(?:left|right)_(?:hip_pitch|hip_roll|hip_yaw|knee)_joint|"
    r"waist_(?:yaw|roll|pitch)_joint"
  ): 0.25,
  r"(?:left|right)_ankle_(?:roll|pitch)_joint": 0.20,
  (
    r"(?:left|right)_(?:shoulder_pitch|shoulder_roll|shoulder_yaw|elbow|"
    r"wrist_roll|wrist_pitch|wrist_yaw)_joint|head_(?:pitch|yaw)_joint"
  ): 0.35,
}


def _convert_g1_gmt_cfg_to_h2(
  cfg: ManagerBasedRlEnvCfg,
  *,
  physical_proxy: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Swap only the embodiment while preserving the tested GMT contract."""
  cfg.scene.entities["robot"] = (
    get_h2_physical_proxy_robot_cfg() if physical_proxy else get_h2_robot_cfg()
  )
  cfg.sim.mujoco.ccd_iterations = 500

  action = cfg.actions["joint_pos"]
  assert isinstance(action, gmt_mdp.JointPositionRefResidualActionCfg)
  action.scale = H2_ACTION_SCALE

  motion = cfg.commands["motion"]
  assert isinstance(motion, gmt_mdp.GmtMotionCommandCfg)
  motion.motion_npz = H2_GMT_MOTION_NPZ

  sensors = []
  for sensor in cfg.scene.sensors or ():
    if sensor.name == "feet_ground_contact":
      sensor = replace(
        sensor,
        primary=ContactMatch(
          mode="subtree",
          pattern=r"^(left_ankle_pitch_link|right_ankle_pitch_link)$",
          entity="robot",
        ),
      )
    elif sensor.name == "nonfoot_ground_contact":
      sensor = replace(
        sensor,
        primary=ContactMatch(
          mode="body",
          pattern=_H2_NONFOOT_BODY,
          entity="robot",
        ),
      )

    sensors.append(sensor)

  cfg.scene.sensors = tuple(sensors)
  cfg.viewer.body_name = "torso_link"
  return cfg


def unitree_h2_gmt_history_tcn_reward_v2_2_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  cfg = unitree_g1_gmt_history_tcn_reward_v2_2_env_cfg(play=play)
  return _convert_g1_gmt_cfg_to_h2(cfg)


def unitree_h2_gmt_history_tcn_reward_v2_3_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  cfg = unitree_g1_gmt_history_tcn_reward_v2_3_env_cfg(play=play)
  return _convert_g1_gmt_cfg_to_h2(cfg)


def unitree_h2_gmt_history_tcn_reward_v2_3_original_53500_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Exact action-rate reward contract used to produce H2 v2.3 model 53500."""
  cfg = unitree_h2_gmt_history_tcn_reward_v2_3_env_cfg(play=play)
  cfg.rewards["action_rate_l2"].func = base_mdp_rewards.action_rate_l2
  cfg.rewards["action_rate_l2"].params = {}
  return cfg


def unitree_h2_gmt_history_tcn_reward_v2_3_physical_proxy_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """H2 v2.3 with an uncalibrated G1-style actuator sensitivity model."""
  cfg = unitree_g1_gmt_history_tcn_reward_v2_3_env_cfg(play=play)
  return _convert_g1_gmt_cfg_to_h2(cfg, physical_proxy=True)


def unitree_h2_gmt_history_tcn_reward_v2_3_body_velocity_relaxed_env_cfg(play=False):
  """Test body-velocity reward pressure without changing pose or actuation."""
  cfg = unitree_h2_gmt_history_tcn_reward_v2_3_env_cfg(play=play)
  for name in ("track_lin_xy", "track_lin_xy_coarse", "track_root_ang_vel", "track_root_ang_vel_coarse"):
    cfg.rewards[name].weight *= 0.5

  return cfg


def unitree_h2_gmt_history_tcn_reward_v2_3_foot_height_scale_env_cfg(play=False):
  """Only tighten pelvis-frame foot Z scale; retain XY scale and six-coordinate mean."""
  cfg = unitree_h2_gmt_history_tcn_reward_v2_3_env_cfg(play=play)
  cfg.rewards["track_foot"].params["std_z"] = 0.02
  return cfg


def unitree_h2_gmt_history_tcn_reward_v2_3_angvel_tolerance_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Single-factor candidate, not a validated landing fix; legacy servo."""
  cfg = unitree_h2_gmt_history_tcn_reward_v2_3_env_cfg(play=play)
  cfg.rewards["track_root_ang_vel"].params["std"] = 0.50
  return cfg


def unitree_h2_gmt_history_tcn_reward_v2_3_vdes_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Only enable the velocity reference; preserve baseline gains and physics."""
  cfg = unitree_h2_gmt_history_tcn_reward_v2_3_env_cfg(play=play)
  robot = cfg.scene.entities["robot"]
  robot.articulation = replace(
    robot.articulation,
    actuators=tuple(VelocityPositionActuatorCfg(**asdict(a))
                    for a in robot.articulation.actuators),
  )
  cfg.actions["joint_pos"].v_des_from_ref = True
  return cfg


def unitree_h2_gmt_history_tcn_official_mujoco_v1_zero_vdes_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Stable v2.3 contract on the official H2 model at the proven 200 Hz rate."""
  cfg = unitree_h2_gmt_history_tcn_reward_v2_3_env_cfg(play=play)
  cfg.scene.entities["robot"] = get_h2_official_robot_cfg()

  action = cfg.actions["joint_pos"]
  assert isinstance(action, gmt_mdp.JointPositionRefResidualActionCfg)
  action.scale = H2_OFFICIAL_ACTION_SCALE
  action.velocity_ff = False
  action.v_des_from_ref = False

  motion = cfg.commands["motion"]
  assert isinstance(motion, gmt_mdp.GmtMotionCommandCfg)
  motion.motion_npz = H2_OFFICIAL_GMT_MOTION_NPZ

  # Preserve the non-bounded action-rate term used by the stable H2 branch.
  cfg.rewards["action_rate_l2"].func = base_mdp_rewards.action_rate_l2
  cfg.rewards["action_rate_l2"].params = {}

  # Keep the official robot plant, but preserve the stable H2 training and
  # standalone sim2sim timing: 200 Hz physics and 50 Hz policy control.
  cfg.sim.mujoco.timestep = 0.005
  cfg.sim.mujoco.integrator = "implicitfast"
  cfg.sim.mujoco.iterations = 10
  cfg.sim.mujoco.ls_iterations = 20
  cfg.sim.mujoco.ccd_iterations = 500
  cfg.sim.mujoco.multiccd = False
  cfg.sim.njmax = 2000
  cfg.sim.contact_sensor_maxmatch = 1024
  cfg.decimation = 4
  return cfg


def unitree_h2_gmt_history_tcn_real_obs_v1_official_mujoco_zero_vdes_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Independent 1154-D actor MDP for the H2 real-time sensor contract."""
  cfg = unitree_h2_gmt_history_tcn_official_mujoco_v1_zero_vdes_env_cfg(
    play=play
  )
  schema = gmt_mdp.h2_real_obs_v1_schema()
  motion = cfg.commands["motion"]
  assert isinstance(motion, gmt_mdp.GmtMotionCommandCfg)
  motion.reference_dynamics_cache = H2_REAL_OBS_REFERENCE_DYNAMICS_NPZ

  core_sensor_cfg = gmt_mdp.H2RealObsCoreSensorCfg(training=not play)
  actor_terms: dict[str, ObservationTermCfg] = {}
  core_names = tuple(
    term["name"] for term in schema["history"]["terms"]
  )
  for name in core_names:
    actor_terms[name] = ObservationTermCfg(
      func=gmt_mdp.h2_real_obs_core,
      params={"channel": name, "sensor_cfg": core_sensor_cfg},
    )

  actor_terms["reference"] = ObservationTermCfg(
    func=gmt_mdp.gmt_real_obs_reference,
    params={
      "command_name": "motion",
      "observation_schema_version": schema["schema_version"],
    },
  )
  actor_terms["inekf_aux"] = ObservationTermCfg(
    func=gmt_mdp.h2_real_obs_inekf_aux,
    params={
      "command_name": "motion",
      "randomization": gmt_mdp.H2RealObsAuxRandomizationCfg(
        training=not play,
        calibration_json=H2_REAL_OBS_AUX_CALIBRATION_JSON,
      ),
    },
  )
  for name in core_names:
    history_term = deepcopy(actor_terms[name])
    history_term.history_length = int(schema["history"]["length"])
    history_term.flatten_history_dim = True
    actor_terms[f"history_{name}"] = history_term

  cfg.observations["actor"] = ObservationGroupCfg(
    terms=actor_terms,
    concatenate_terms=True,
    enable_corruption=False,
    history_length=None,
    history_ordering="term",
    flatten_history_dim=True,
    nan_policy="disabled",
  )

  critic = cfg.observations["critic"]
  critic.terms["privileged_root_state"] = ObservationTermCfg(
    func=gmt_mdp.gmt_privileged_root_state,
  )
  critic.history_length = 1
  critic.enable_corruption = False

  for reward_name in (
    "track_foot_contact_phase",
    "track_root_xy_trajectory",
    "track_heading",
  ):
    cfg.rewards.pop(reward_name, None)

  cfg.rewards["track_leg_velocity"] = RewardTermCfg(
    func=gmt_mdp.track_gmt_joint_vel,
    weight=0.5,
    params={
      "command_name": "motion",
      "std": 2.2,
      "std_speed_scale": 0.25,
      "metric_name": "leg",
      "asset_cfg": SceneEntityCfg("robot", joint_names=_LEG_JOINTS),
    },
  )
  cfg.rewards["track_waist_velocity"] = RewardTermCfg(
    func=gmt_mdp.track_gmt_joint_vel,
    weight=0.25,
    params={
      "command_name": "motion",
      "std": 1.5,
      "std_speed_scale": 0.25,
      "metric_name": "waist",
      "asset_cfg": SceneEntityCfg("robot", joint_names=_WAIST_JOINTS),
    },
  )
  cfg.rewards["track_upper_velocity"] = RewardTermCfg(
    func=gmt_mdp.track_gmt_joint_vel,
    weight=0.25,
    params={
      "command_name": "motion",
      "std": 2.0,
      "std_speed_scale": 0.25,
      "metric_name": "upper",
      "asset_cfg": SceneEntityCfg("robot", joint_names=_UPPER_JOINTS),
    },
  )
  cfg.rewards["track_foot_velocity"] = RewardTermCfg(
    func=gmt_mdp.track_gmt_foot_velocity,
    weight=0.75,
    params={
      "command_name": "motion",
      "std_xy": 0.75,
      "std_z": 0.35,
      "std_speed_scale": 0.20,
      "asset_cfg": SceneEntityCfg(
        "robot", site_names=("left_foot", "right_foot")
      ),
    },
  )
  return cfg


def unitree_h2_gmt_history_tcn_real_obs_v1_reference_vertical_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Real-Obs treatment: emphasize reference takeoff/elevated dynamics only."""
  cfg = unitree_h2_gmt_history_tcn_real_obs_v1_official_mujoco_zero_vdes_env_cfg(
    play=play
  )
  cfg.rewards["track_reference_vertical_dynamics"] = RewardTermCfg(
    func=gmt_mdp.track_reference_vertical_dynamics,
    weight=2.0,
    params={
      "command_name": "motion",
      "height_std": 0.08,
      "vz_std": 0.25,
      "vz_std_speed_scale": 0.15,
      "minimum_upward_speed": 0.30,
      "minimum_positive_height": 0.06,
      "upward_speed_scale": 0.25,
      "positive_height_scale": 0.06,
    },
  )
  return cfg


def unitree_h2_gmt_mlp_response_latent_v1_env_cfg(
  play: bool = False, *, latent_enabled: bool = True,
) -> ManagerBasedRlEnvCfg:
  """Tracker observes frozen MLP velocity and 16-D response latent."""
  cfg = unitree_h2_gmt_history_tcn_real_obs_v1_official_mujoco_zero_vdes_env_cfg(
    play=play
  )
  actor = cfg.observations["actor"]
  terms = {}
  for name, term in actor.terms.items():
    if name == "inekf_aux":
      terms["mlp_latent_aux"] = ObservationTermCfg(
        func=h2_mlp_latent_aux,
        params={"checkpoint_path": "", "latent_enabled": latent_enabled},
      )
    else:
      terms[name] = term

  actor.terms = terms
  return cfg


def unitree_h2_gmt_mlp_response_latent_31_v1_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """31-joint official H2 tracker with the frozen 29-joint EstNet."""
  cfg = unitree_h2_gmt_mlp_response_latent_v1_env_cfg(play=play)
  cfg.scene.entities["robot"] = get_h2_official_31_robot_cfg()
  cfg.actions["joint_pos"].scale = H2_OFFICIAL_31_ACTION_SCALE
  cfg.commands["motion"].motion_npz = H2_OFFICIAL_31_GMT_MOTION_NPZ
  cfg.commands["motion"].reference_dynamics_cache = ""
  cfg.observations["actor"].terms["reference"].params[
    "observation_schema_version"
  ] = "h2_real_obs_31_v1"
  cfg.rewards["track_head"] = RewardTermCfg(
    func=gmt_mdp.track_gmt_joint_pos,
    weight=1.0,
    params={
      "command_name": "motion",
      "std": 0.2,
      "metric_name": "head",
      "asset_cfg": SceneEntityCfg(
        "robot", joint_names=("head_pitch_joint", "head_yaw_joint")
      ),
    },
  )
  cfg.rewards["track_head_velocity"] = RewardTermCfg(
    func=gmt_mdp.track_gmt_joint_vel,
    weight=0.25,
    params={
      "command_name": "motion",
      "std": 2.0,
      "std_speed_scale": 0.25,
      "metric_name": "head",
      "asset_cfg": SceneEntityCfg(
        "robot", joint_names=("head_pitch_joint", "head_yaw_joint")
      ),
    },
  )
  return cfg


def unitree_h2_gmt_real_obs_31_stable_v1_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """31-joint Real-Obs tracker with stop and failure-frame training."""
  cfg = unitree_h2_gmt_history_tcn_real_obs_v1_official_mujoco_zero_vdes_env_cfg(
    play=play
  )
  cfg.scene.entities["robot"] = get_h2_official_31_robot_cfg()
  cfg.actions["joint_pos"].scale = H2_OFFICIAL_31_ACTION_SCALE

  motion = cfg.commands["motion"]
  assert isinstance(motion, gmt_mdp.GmtMotionCommandCfg)
  motion.motion_npz = H2_OFFICIAL_31_GMT_MOTION_NPZ
  motion.reference_dynamics_cache = ""
  motion.random_start_fraction = 1.0
  motion.freeze_frame_prob = 0.15 if not play else 0.0
  motion.freeze_hold_time_range_s = (1.0, 3.0)
  motion.tail_hold_time_range_s = (1.0, 3.0) if not play else (2.0, 2.0)
  motion.failure_adaptive_sampling = False
  motion.failure_bin_size = 50
  motion.failure_uniform_mix = 0.1
  motion.failure_pre_window_frames = 100
  motion.rewind_prob = 0.8 if not play else 0.0
  motion.rewind_frames = 50

  cfg.observations["actor"].terms["reference"].params[
    "observation_schema_version"
  ] = "h2_real_obs_31_v1"

  cfg.rewards["track_head"] = RewardTermCfg(
    func=gmt_mdp.track_gmt_joint_pos,
    weight=1.0,
    params={
      "command_name": "motion",
      "std": 0.2,
      "metric_name": "head",
      "asset_cfg": SceneEntityCfg(
        "robot", joint_names=("head_pitch_joint", "head_yaw_joint")
      ),
    },
  )
  cfg.rewards["track_head_velocity"] = RewardTermCfg(
    func=gmt_mdp.track_gmt_joint_vel,
    weight=0.25,
    params={
      "command_name": "motion",
      "std": 2.0,
      "std_speed_scale": 0.25,
      "metric_name": "head",
      "asset_cfg": SceneEntityCfg(
        "robot", joint_names=("head_pitch_joint", "head_yaw_joint")
      ),
    },
  )
  cfg.rewards["action_rate_l2"].func = gmt_mdp.bounded_action_rate_l2
  cfg.rewards["action_rate_l2"].weight = -0.10
  cfg.rewards["action_rate_l2"].params = {"action_clip": GMT_ACTION_CLIP}
  cfg.rewards["ankle_joint_acc_l2"] = RewardTermCfg(
    func=base_mdp_rewards.joint_acc_l2,
    weight=-2.5e-6,
    params={
      "asset_cfg": SceneEntityCfg("robot", joint_names=_ANKLE_JOINTS),
    },
  )
  return cfg


def unitree_h2_gmt_real_obs_31_h2_mocap_v1_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Compact 31-joint tracker over the curated motion set and field mocap."""
  cfg = unitree_h2_gmt_real_obs_31_stable_v1_env_cfg(play=play)
  motion = cfg.commands["motion"]
  assert isinstance(motion, gmt_mdp.GmtMotionCommandCfg)
  motion.motion_npz = H2_OFFICIAL_31_MOCAP_MOTION_NPZ
  motion.freeze_frame_prob = 0.0
  motion.tail_hold_time_range_s = (0.0, 0.0)
  motion.failure_adaptive_sampling = False
  motion.rewind_prob = 0.0

  cfg.rewards["action_rate_l2"].weight = -0.02
  cfg.rewards.pop("track_root_height_delta", None)
  return cfg


def unitree_h2_gmt_real_obs_31_h2_mocap_matched29_v1_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """31-DoF/data counterpart of the frozen 29-DoF Real-Obs contract."""
  cfg = unitree_h2_gmt_history_tcn_real_obs_v1_official_mujoco_zero_vdes_env_cfg(
    play=play
  )
  cfg.scene.entities["robot"] = get_h2_official_31_robot_cfg()
  cfg.actions["joint_pos"].scale = H2_OFFICIAL_31_ACTION_SCALE

  motion = cfg.commands["motion"]
  assert isinstance(motion, gmt_mdp.GmtMotionCommandCfg)
  motion.motion_npz = H2_OFFICIAL_31_MOCAP_MOTION_NPZ
  motion.reference_dynamics_cache = (
    H2_OFFICIAL_31_MOCAP_REFERENCE_DYNAMICS_NPZ
  )
  motion.random_start_fraction = 1.0
  motion.rewind_prob = 0.8
  motion.rewind_frames = 50
  motion.adaptive_sampling = True
  motion.adaptive_alpha = 0.5
  motion.adaptive_beta = 1.0
  motion.adaptive_ema_decay = 0.95
  motion.adaptive_min_prob_scale = 0.2
  motion.adaptive_update_interval = 64
  motion.adaptive_error_mode = "composite"
  motion.adaptive_composite_scales = (0.2, 0.4, 0.75, 0.75, 0.2, 1.0)
  motion.adaptive_composite_weights = (1.0, 0.5, 0.5, 0.5, 0.5, 1.0)
  motion.family_balanced_sampling = True
  motion.family_map_json = H2_OFFICIAL_31_MOCAP_FAMILY_JSON
  motion.high_dynamic_family_budget = 0.0
  motion.family_clip_cap = 0.2
  motion.freeze_frame_prob = 0.0
  motion.tail_hold_time_range_s = (0.0, 0.0)
  motion.failure_adaptive_sampling = False
  motion.handoff_prob = 0.0
  motion.reset_joint_position_noise_rad = 0.0
  motion.reset_joint_velocity_noise_rad_s = 0.0
  motion.reset_root_position_noise_m = (0.0, 0.0, 0.0)
  motion.reset_root_rpy_noise_rad = (0.0, 0.0, 0.0)
  motion.reset_root_linear_velocity_noise_m_s = (0.0, 0.0, 0.0)
  motion.reset_root_angular_velocity_noise_rad_s = (0.0, 0.0, 0.0)

  cfg.terminations["nan_detection"] = TerminationTermCfg(
    func=base_mdp_terminations.nan_detection,
  )
  cfg.terminations["excessive_joint_acc"] = TerminationTermCfg(
    func=gmt_mdp.gmt_excessive_joint_acc,
    params={"limit_rad_s2": 10_000.0},
  )

  cfg.observations["actor"].terms["reference"].params[
    "observation_schema_version"
  ] = "h2_real_obs_31_v1"

  cfg.rewards["track_head"] = RewardTermCfg(
    func=gmt_mdp.track_gmt_joint_pos,
    weight=1.0,
    params={
      "command_name": "motion",
      "std": 0.2,
      "metric_name": "head",
      "asset_cfg": SceneEntityCfg(
        "robot", joint_names=("head_pitch_joint", "head_yaw_joint")
      ),
    },
  )
  cfg.rewards["track_head_velocity"] = RewardTermCfg(
    func=gmt_mdp.track_gmt_joint_vel,
    weight=0.25,
    params={
      "command_name": "motion",
      "std": 2.0,
      "std_speed_scale": 0.25,
      "metric_name": "head",
      "asset_cfg": SceneEntityCfg(
        "robot", joint_names=("head_pitch_joint", "head_yaw_joint")
      ),
    },
  )
  return cfg


def unitree_h2_gmt_real_obs_31_h2_mocap_matched29_sim2real_robust_v1_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Original 187.5k task with conservative sim-to-real randomization."""
  cfg = unitree_h2_gmt_real_obs_31_h2_mocap_matched29_v1_env_cfg(
    play=play
  )
  if play:
    return cfg

  motion = cfg.commands["motion"]
  assert isinstance(motion, gmt_mdp.GmtMotionCommandCfg)
  motion.reset_joint_position_noise_rad = 0.04
  motion.reset_joint_velocity_noise_rad_s = 0.20
  motion.reset_root_position_noise_m = (0.02, 0.02, 0.015)
  motion.reset_root_rpy_noise_rad = (0.04, 0.04, 0.08)
  motion.reset_root_linear_velocity_noise_m_s = (0.12, 0.12, 0.05)
  motion.reset_root_angular_velocity_noise_rad_s = (0.12, 0.12, 0.18)
  motion.disturbance_curriculum_start_scale = 0.25
  motion.disturbance_curriculum_full_scale_step = 10_000 * 24

  actor = cfg.observations["actor"]
  sensor_cfg = replace(
    actor.terms["base_ang_vel"].params["sensor_cfg"],
    imu_mount_rpy_bias_max_rad=(
      math.radians(2.0),
      math.radians(2.0),
      0.0,
    ),
  )
  for term in actor.terms.values():
    if term.func is gmt_mdp.h2_real_obs_core:
      term.params["sensor_cfg"] = sensor_cfg

  cfg.events["foot_friction"].params["ranges"] = (0.2, 1.5)
  cfg.events["encoder_bias"].params["bias_range"] = (-0.025, 0.025)

  base_com = cfg.events.pop("base_com")
  base_com.params["ranges"] = {
    0: (-0.04, 0.04),
    1: (-0.04, 0.04),
    2: (-0.05, 0.05),
  }

  all_joints = SceneEntityCfg("robot", joint_names=(".*",))
  all_actuators = SceneEntityCfg("robot")
  cfg.events["body_inertia"] = EventTermCfg(
    func=dr.pseudo_inertia,
    mode="startup",
    params={
      "alpha_range": (-0.025, 0.025),
      "asset_cfg": SceneEntityCfg("robot", body_names=(".*",)),
    },
  )
  cfg.events["base_com"] = base_com
  cfg.events["motor_pd"] = EventTermCfg(
    func=dr.pd_gains,
    mode="startup",
    params={
      "kp_range": (0.9, 1.1),
      "kd_range": (0.85, 1.15),
      "asset_cfg": all_actuators,
      "operation": "scale",
    },
  )
  cfg.events["motor_effort"] = EventTermCfg(
    func=dr.effort_limits,
    mode="startup",
    params={
      "effort_limit_range": (0.9, 1.1),
      "asset_cfg": all_actuators,
      "operation": "scale",
    },
  )
  cfg.events["joint_friction"] = EventTermCfg(
    func=dr.joint_friction,
    mode="startup",
    params={
      "ranges": (0.5, 1.5),
      "asset_cfg": all_joints,
      "operation": "scale",
    },
  )
  return cfg


def unitree_h2_gmt_real_obs_31_h2_mocap_matched29_identified_v1_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Matched29 TCN MDP on the calibrated serial H2 plant."""
  cfg = unitree_h2_gmt_real_obs_31_h2_mocap_matched29_v1_env_cfg(play=play)
  cfg.scene.entities["robot"] = get_h2_identified_31_robot_cfg()
  cfg.actions["joint_pos"].scale = H2_IDENTIFIED_ACTION_SCALE
  cfg.events["base_com"].params["ranges"] = {
    0: (-0.05, 0.05),
    1: (-0.075, 0.075),
    2: (-0.075, 0.075),
  }
  cfg.events["foot_friction"].params["ranges"] = (0.2, 1.5)
  return cfg


def unitree_h2_gmt_real_obs_31_h2_mocap_matched29_identified_full_inertia_v1_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """245.5k MDP on the calibrated serial H2 with full loop inertials."""
  cfg = unitree_h2_gmt_real_obs_31_h2_mocap_matched29_v1_env_cfg(play=play)
  cfg.scene.entities["robot"] = get_h2_identified_full_inertia_31_robot_cfg()
  cfg.actions["joint_pos"].scale = H2_FULL_INERTIA_ACTION_SCALE
  cfg.events["base_com"].params["ranges"] = {
    0: (-0.05, 0.05),
    1: (-0.075, 0.075),
    2: (-0.075, 0.075),
  }
  cfg.events["foot_friction"].params["ranges"] = (0.2, 1.5)
  return cfg


def unitree_h2_gmt_real_obs_31_h2_mocap_matched29_sonic_serial_v1_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Matched29 MDP on the fast serial proxy of the SONIC H2 plant."""
  cfg = unitree_h2_gmt_real_obs_31_h2_mocap_matched29_v1_env_cfg(play=play)
  cfg.scene.entities["robot"] = get_h2_sonic_serial_31_robot_cfg()
  cfg.scene.spec_fn = _disable_multiccd
  cfg.actions["joint_pos"].scale = H2_SONIC_SERIAL_ACTION_SCALE
  # Keep the 50 Hz policy contract while reducing integration error relative
  # to the original 200 Hz serial task. This remains much cheaper than solving
  # the full closed-chain constraints in every physics step.
  cfg.sim.mujoco.timestep = 0.002
  cfg.decimation = 10
  cfg.events["base_com"].params["ranges"] = {
    0: (-0.05, 0.05),
    1: (-0.075, 0.075),
    2: (-0.075, 0.075),
  }
  cfg.events["foot_friction"].params["ranges"] = (0.2, 1.5)
  cfg.events["foot_friction"].params["asset_cfg"].geom_names = (
    r"^(left|right)_foot[0-9]+_collision$",
  )
  return cfg


def unitree_h2_gmt_real_obs_31_h2_mocap_matched29_sonic_hidden24d_v1_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """SONIC serial candidate with explicit 24-DoF closed-chain memory."""
  cfg = (
    unitree_h2_gmt_real_obs_31_h2_mocap_matched29_sonic_serial_v1_env_cfg(
      play=play
    )
  )
  cfg.scene.entities["robot"] = get_h2_sonic_serial_31_robot_cfg(
    dynamics="hidden24d"
  )
  return cfg


def unitree_h2_gmt_real_obs_31_h2_mocap_matched29_padded_v1_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Exact model-187500 MDP on the H2 external-padding approximation."""
  cfg = unitree_h2_gmt_real_obs_31_h2_mocap_matched29_v1_env_cfg(play=play)
  cfg.scene.entities["robot"] = get_h2_padded_31_robot_cfg()
  cfg.actions["joint_pos"].scale = H2_PADDED_31_ACTION_SCALE
  return cfg


def _apply_h2_loop_training_plant(
  cfg: ManagerBasedRlEnvCfg,
) -> ManagerBasedRlEnvCfg:
  """Replace the serial H2 plant without changing its 31-DoF MDP contract."""
  cfg.scene.entities["robot"] = get_h2_loop_robot_cfg()

  action = cfg.actions["joint_pos"]
  assert isinstance(action, gmt_mdp.JointPositionRefResidualActionCfg)
  action.scale = H2_LOOP_ACTION_SCALE
  action.velocity_ff = False
  action.v_des_from_ref = False

  cfg.events["base_com"].params["ranges"] = {
    0: (-0.05, 0.05),
    1: (-0.075, 0.075),
    2: (-0.075, 0.075),
  }
  cfg.events["foot_friction"].params["ranges"] = (0.2, 1.5)
  cfg.events["foot_friction"].params["asset_cfg"].geom_names = (
    r"^(left|right)_foot[0-9]+_collision$",
  )

  cfg.sim.mujoco.jacobian = "sparse"
  cfg.sim.njmax = 768
  cfg.viewer.body_name = "torso_link"
  return cfg


def unitree_h2_gmt_real_obs_31_h2_mocap_loop_tcn_finetune_v1_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Exact model-187500 TCN/MDP contract on the closed-loop H2 plant."""
  cfg = unitree_h2_gmt_real_obs_31_h2_mocap_matched29_v1_env_cfg(play=play)
  return _apply_h2_loop_training_plant(cfg)


def unitree_h2_gmt_real_obs_31_h2_mocap_loop_245500_finetune_v1_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Fine-tune model 245500 on the exact 500 Hz SONIC H2 loop plant."""
  cfg = unitree_h2_gmt_real_obs_31_h2_mocap_matched29_v1_env_cfg(play=play)
  cfg = _apply_h2_loop_training_plant(cfg)
  cfg.scene.entities["robot"] = get_h2_loop_245500_robot_cfg()
  cfg.sim.mujoco.timestep = 0.002
  cfg.sim.mujoco.integrator = "implicitfast"
  cfg.sim.mujoco.solver = "newton"
  cfg.sim.mujoco.iterations = 50
  cfg.sim.mujoco.ls_iterations = 10
  cfg.decimation = 10
  return cfg


def unitree_h2_gmt_rgmt_clean200_imu_31_h2_mocap_loop_v1_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Closed-loop H2 with low-latency RGMT and deployable IMU observations."""
  cfg = unitree_h2_gmt_real_obs_31_h2_mocap_matched29_v1_env_cfg(play=play)
  cfg = _apply_h2_loop_training_plant(cfg)

  motion = cfg.commands["motion"]
  assert isinstance(motion, gmt_mdp.GmtMotionCommandCfg)
  motion.rgmt_command_half_window = 10
  motion.rgmt_q_cmd_context = True

  actor_terms = cfg.observations["actor"].terms
  actor_terms.pop("reference")
  actor_terms.pop("inekf_aux")
  history_terms = {
    name: actor_terms.pop(name)
    for name in tuple(actor_terms)
    if name.startswith("history_")
  }
  actor_terms["rgmt_command_context"] = ObservationTermCfg(
    func=gmt_mdp.gmt_rgmt_command_context,
    params={"command_name": "motion"},
  )
  actor_terms.update(history_terms)

  for reward_name in ("track_lin_xy", "track_lin_xy_coarse", "track_root_vz"):
    cfg.rewards.pop(reward_name, None)

  return cfg


def unitree_h2_gmt_matched29_rgmt_clean200_contact_curriculum_v1_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Original model-187500 MDP with RGMT Clean200 and staged plant DR."""
  cfg = unitree_h2_gmt_real_obs_31_h2_mocap_matched29_v1_env_cfg(
    play=play
  )

  old_action = cfg.actions["joint_pos"]
  cfg.actions["joint_pos"] = gmt_mdp.ContactAdaptFullTargetActionCfg(
    entity_name=old_action.entity_name,
    actuator_names=old_action.actuator_names,
    scale=H2_OFFICIAL_31_ACTION_SCALE,
    correction_scale=H2_OFFICIAL_31_ACTION_SCALE,
    command_name="motion",
    max_action_delay_frames=2,
    unbounded_policy_output=True,
    residual_policy_io=True,
  )

  motion = cfg.commands["motion"]
  assert isinstance(motion, gmt_mdp.GmtMotionCommandCfg)
  motion.rgmt_command_half_window = 10
  motion.rgmt_q_cmd_context = True
  motion.failure_adaptive_sampling = not play
  motion.contact_adapt_sampling = not play
  motion.contact_adapt_preserve_base_sampling_before_failure = True
  motion.contact_adapt_failure_start_iteration = 20_000
  motion.contact_adapt_failure_mid_iteration = 50_000
  motion.contact_adapt_failure_full_iteration = 100_000
  motion.contact_adapt_failure_mid_mix = 0.10
  motion.contact_adapt_failure_target_mix = 0.25

  actor_terms = cfg.observations["actor"].terms
  actor_terms.pop("reference")
  actor_terms.pop("inekf_aux")
  history_terms = {
    name: actor_terms.pop(name)
    for name in tuple(actor_terms)
    if name.startswith("history_")
  }
  actor_terms["rgmt_command_context"] = ObservationTermCfg(
    func=gmt_mdp.gmt_rgmt_command_context,
    params={"command_name": "motion"},
  )
  actor_terms.update(history_terms)

  if not play:
    cfg.events["matched29_contact_curriculum"] = EventTermCfg(
      func=gmt_mdp.randomize_contact_adapt_fast_domain,
      mode="reset",
      params={"matched29_schedule": True},
    )

  return cfg


def unitree_h2_gmt_contact_adapt_rgmt_clean200_v1_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """ContactAdapt V1: deployable response history and structured H2 plant."""
  cfg = unitree_h2_gmt_real_obs_31_h2_mocap_matched29_v1_env_cfg(play=play)
  cfg.scene.entities["robot"] = get_h2_contact_adapt_robot_cfg()

  old_action = cfg.actions["joint_pos"]
  cfg.actions["joint_pos"] = gmt_mdp.ContactAdaptFullTargetActionCfg(
    entity_name=old_action.entity_name,
    actuator_names=old_action.actuator_names,
    scale=H2_CONTACT_ADAPT_ACTION_SCALE,
    correction_scale=_CONTACT_ADAPT_CORRECTION_SCALE,
    command_name="motion",
    max_action_delay_frames=2,
  )

  motion = cfg.commands["motion"]
  assert isinstance(motion, gmt_mdp.GmtMotionCommandCfg)
  motion.motion_npz = H2_CONTACT_ADAPT_TRAIN_MOTION_NPZ
  motion.reference_dynamics_cache = ""
  motion.family_map_json = H2_CONTACT_ADAPT_TRAIN_FAMILY_JSON
  motion.rgmt_command_half_window = 10
  motion.rgmt_q_cmd_context = True
  motion.reset_joint_position_noise_rad = 0.04
  motion.reset_joint_velocity_noise_rad_s = 0.20
  motion.reset_root_position_noise_m = (0.02, 0.02, 0.015)
  motion.reset_root_rpy_noise_rad = (0.04, 0.04, 0.08)
  motion.reset_root_linear_velocity_noise_m_s = (0.12, 0.12, 0.05)
  motion.reset_root_angular_velocity_noise_rad_s = (0.12, 0.12, 0.18)
  motion.disturbance_curriculum_start_scale = 1.0
  motion.freeze_frame_prob = 0.15 if not play else 0.0
  motion.freeze_hold_time_range_s = (0.5, 2.0)
  motion.tail_hold_time_range_s = (1.0, 2.0) if not play else (0.0, 0.0)
  motion.tail_hold_requires_still_frame = True
  motion.freeze_max_joint_speed_rad_s = 0.50
  motion.freeze_max_root_speed_m_s = 0.15
  motion.freeze_max_yaw_rate_rad_s = 0.25
  motion.rewind_prob = 0.8
  motion.rewind_frames = 50
  motion.failure_adaptive_sampling = False
  motion.contact_adapt_sampling = False

  observation_cfg = gmt_mdp.ContactAdaptObservationCfg(training=not play)
  current_channels = (
    "base_ang_vel",
    "projected_gravity",
    "joint_pos",
    "joint_vel",
    "previous_action",
    "response_error",
    "tau_est",
    "slow_integral",
  )
  history_channels = current_channels[:-1]
  actor_terms: dict[str, ObservationTermCfg] = {}
  for channel in current_channels:
    actor_terms[channel] = ObservationTermCfg(
      func=gmt_mdp.contact_adapt_observation,
      params={"channel": channel, "observation_cfg": observation_cfg},
    )

  actor_terms["rgmt_command_context"] = ObservationTermCfg(
    func=gmt_mdp.gmt_rgmt_command_context,
    params={"command_name": "motion"},
  )
  for channel in history_channels:
    actor_terms[f"history_{channel}"] = ObservationTermCfg(
      func=gmt_mdp.contact_adapt_observation,
      params={"channel": channel, "observation_cfg": observation_cfg},
      history_length=10,
      flatten_history_dim=True,
    )

  cfg.observations["actor"] = ObservationGroupCfg(
    terms=actor_terms,
    concatenate_terms=True,
    enable_corruption=False,
    history_length=None,
    history_ordering="term",
    flatten_history_dim=True,
    nan_policy="disabled",
  )
  cfg.observations["critic"].terms["contact_adapt_plant"] = ObservationTermCfg(
    func=gmt_mdp.contact_adapt_privileged_plant,
  )

  foot_geom_contact = ContactSensorCfg(
    name="foot_geom_contact",
    primary=ContactMatch(
      mode="geom",
      pattern=r"^(left|right)_foot[1-7]_collision$",
      entity="robot",
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force", "pos", "normal", "tangent"),
    reduce="maxforce",
    num_slots=2,
    secondary_policy="first",
    track_air_time=False,
    global_frame=True,
  )
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (foot_geom_contact,)

  cfg.events.pop("foot_friction", None)
  cfg.events.pop("encoder_bias", None)
  cfg.events.pop("base_com", None)
  cfg.events.pop("push_robot", None)
  if not play:
    cfg.events["contact_adapt_domain"] = EventTermCfg(
      func=gmt_mdp.randomize_contact_adapt_domain,
      mode="reset",
      params={},
    )
    cfg.events["contact_adapt_push"] = EventTermCfg(
      func=gmt_mdp.contact_adapt_push,
      mode="step",
      params={},
    )

  cfg.rewards["action_rate_l2"].func = (
    gmt_mdp.contact_adapt_delta_action_rate_l2
  )
  cfg.rewards["action_rate_l2"].params = {}
  cfg.rewards["cop_margin"] = RewardTermCfg(
    func=gmt_mdp.contact_adapt_cop_margin,
    weight=-0.40,
    params={
      "sensor_name": "foot_geom_contact",
      "command_name": "motion",
      "margin_m": 0.012,
    },
  )
  cfg.rewards["torque_saturation"] = RewardTermCfg(
    func=gmt_mdp.contact_adapt_torque_saturation,
    weight=-0.05,
  )
  cfg.rewards["touchdown_velocity"] = RewardTermCfg(
    func=gmt_mdp.contact_adapt_touchdown_velocity,
    weight=-0.10,
    params={"command_name": "motion"},
  )

  cfg.terminations["track_lost"].params.update({
    "height_threshold": 0.35,
    "turn_heading_threshold": 1.0,
    "turn_yaw_rate_eps": 0.10,
    "min_steps": 25,
  })
  cfg.terminations["bad_orientation"] = TerminationTermCfg(
    func=base_mdp_terminations.bad_orientation,
    params={"limit_angle": math.radians(60.0)},
  )
  cfg.episode_length_s = 20.0
  return cfg


def unitree_h2_gmt_contact_adapt_fast_rgmt_clean200_v1_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Throughput-bounded ContactAdapt with the irreducible plant mismatch set."""
  cfg = unitree_h2_gmt_contact_adapt_rgmt_clean200_v1_env_cfg(play=play)
  cfg.scene.entities["robot"] = get_h2_official_31_robot_cfg()
  motion = cfg.commands["motion"]
  assert isinstance(motion, gmt_mdp.GmtMotionCommandCfg)
  motion.failure_adaptive_sampling = not play
  motion.contact_adapt_sampling = not play
  if not play:
    cfg.events["contact_adapt_domain"].func = (
      gmt_mdp.randomize_contact_adapt_fast_domain
    )

  observation_cfg = gmt_mdp.ContactAdaptObservationCfg(
    training=not play,
    actuator_feedback=False,
  )
  current_channels = (
    "base_ang_vel",
    "projected_gravity",
    "joint_pos",
    "joint_vel",
    "previous_action",
    "response_error",
    "slow_integral",
  )
  history_channels = (
    "base_ang_vel",
    "projected_gravity",
    "joint_pos",
    "joint_vel",
    "previous_action",
  )
  actor_terms: dict[str, ObservationTermCfg] = {}
  for channel in current_channels:
    actor_terms[channel] = ObservationTermCfg(
      func=gmt_mdp.contact_adapt_observation,
      params={"channel": channel, "observation_cfg": observation_cfg},
    )

  actor_terms["rgmt_command_context"] = ObservationTermCfg(
    func=gmt_mdp.gmt_rgmt_command_context,
    params={"command_name": "motion"},
  )
  for channel in history_channels:
    actor_terms[f"history_{channel}"] = ObservationTermCfg(
      func=gmt_mdp.contact_adapt_observation,
      params={"channel": channel, "observation_cfg": observation_cfg},
      history_length=10,
      flatten_history_dim=True,
    )

  cfg.observations["actor"] = ObservationGroupCfg(
    terms=actor_terms,
    concatenate_terms=True,
    enable_corruption=False,
    history_length=None,
    history_ordering="term",
    flatten_history_dim=True,
    nan_policy="disabled",
  )
  cfg.observations["critic"].terms.pop("contact_adapt_plant")
  cfg.scene.sensors = tuple(
    sensor for sensor in (cfg.scene.sensors or ())
    if sensor.name != "foot_geom_contact"
  )
  cfg.rewards.pop("cop_margin")
  cfg.rewards.pop("torque_saturation")
  return cfg


def unitree_h2_gmt_contact_adapt_fast_rgmt_clean200_v2_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """V1 plant/data contract with actions already bounded by the policy."""
  cfg = unitree_h2_gmt_contact_adapt_fast_rgmt_clean200_v1_env_cfg(play=play)
  action = cfg.actions["joint_pos"]
  assert isinstance(action, gmt_mdp.ContactAdaptFullTargetActionCfg)
  action.bounded_policy_output = True
  return cfg


def unitree_h2_gmt_contact_adapt_fast_rgmt_clean200_residual_v3_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """V2 physics and sampling with residual policy observations and output."""
  cfg = unitree_h2_gmt_contact_adapt_fast_rgmt_clean200_v2_env_cfg(play=play)
  action = cfg.actions["joint_pos"]
  assert isinstance(action, gmt_mdp.ContactAdaptFullTargetActionCfg)
  action.residual_policy_io = True
  return cfg


def unitree_h2_gmt_contact_adapt_fast_rgmt_clean200_fulltarget_v4_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Reference-centered full-target policy for the 200k ContactAdapt run."""
  cfg = unitree_h2_gmt_contact_adapt_fast_rgmt_clean200_v2_env_cfg(play=play)
  action = cfg.actions["joint_pos"]
  assert isinstance(action, gmt_mdp.ContactAdaptFullTargetActionCfg)
  action.direct_full_target_policy_io = True
  action.residual_policy_io = False

  motion = cfg.commands["motion"]
  assert isinstance(motion, gmt_mdp.GmtMotionCommandCfg)
  motion.freeze_frame_prob = 0.0
  motion.reset_joint_position_noise_rad = 0.015
  motion.reset_joint_velocity_noise_rad_s = 0.08
  motion.reset_root_position_noise_m = (0.01, 0.01, 0.0075)
  motion.reset_root_rpy_noise_rad = (0.02, 0.02, 0.04)
  motion.reset_root_linear_velocity_noise_m_s = (0.06, 0.06, 0.025)
  motion.reset_root_angular_velocity_noise_rad_s = (0.06, 0.06, 0.09)
  motion.contact_adapt_failure_start_iteration = 20_000
  motion.contact_adapt_failure_mid_iteration = 50_000
  motion.contact_adapt_failure_full_iteration = 100_000
  motion.contact_adapt_failure_mid_mix = 0.10
  motion.contact_adapt_failure_target_mix = 0.25
  return cfg


def unitree_h2_gmt_contact_adapt_fast_rgmt_clean200_fulltarget_linear_v5_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """H2-derived linear FullTarget action with failure-local rewind."""
  cfg = unitree_h2_gmt_contact_adapt_fast_rgmt_clean200_fulltarget_v4_env_cfg(
    play=play
  )
  action = cfg.actions["joint_pos"]
  assert isinstance(action, gmt_mdp.ContactAdaptFullTargetActionCfg)
  action.scale = H2_CONTACT_ADAPT_LINEAR_ACTION_SCALE
  action.bounded_policy_output = False
  action.unbounded_policy_output = True
  action.linear_action_clip = None
  action.clip_to_joint_limits = True
  action.direct_full_target_policy_io = True
  action.residual_policy_io = False

  cfg.rewards["target_limit_overflow"] = RewardTermCfg(
    func=gmt_mdp.contact_adapt_target_limit_overflow,
    weight=-1.0,
  )

  motion = cfg.commands["motion"]
  assert isinstance(motion, gmt_mdp.GmtMotionCommandCfg)
  motion.failure_adaptive_sampling = not play
  motion.contact_adapt_sampling = not play
  motion.contact_adapt_preserve_base_sampling_before_failure = True
  motion.rewind_prob = 0.8 if not play else 0.0
  motion.rewind_frames = 50
  return cfg


def unitree_h2_gmt_contact_adapt_fulltarget_linear_v6_recovery_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """V5 continuation with a 62k--72k failure/push recovery plateau."""
  cfg = unitree_h2_gmt_contact_adapt_fast_rgmt_clean200_fulltarget_linear_v5_env_cfg(
    play=play
  )
  motion = cfg.commands["motion"]
  assert isinstance(motion, gmt_mdp.GmtMotionCommandCfg)
  if not play:
    motion.contact_adapt_recovery_hold_start_iteration = 62_000
    motion.contact_adapt_recovery_hold_end_iteration = 72_000
    motion.contact_adapt_recovery_full_iteration = 120_000

  return cfg


def _copy_cfg_fields(source: object, target_type: type) -> dict[str, object]:
  """Copy only inherited constructor fields into a specialized config."""
  target_names = {field.name for field in fields(target_type) if field.init}
  return {
    field.name: getattr(source, field.name)
    for field in fields(source)
    if field.init and field.name in target_names
  }


def unitree_h2_gmt_contact_adapt_phase0_recovery_v1_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """V5 with a real-data-guided static entry phase before clip playback."""
  cfg = unitree_h2_gmt_contact_adapt_fast_rgmt_clean200_fulltarget_linear_v5_env_cfg(
    play=play
  )

  base_motion = cfg.commands["motion"]
  assert isinstance(base_motion, gmt_mdp.GmtMotionCommandCfg)
  motion = gmt_mdp.Phase0GmtMotionCommandCfg(
    **_copy_cfg_fields(base_motion, gmt_mdp.Phase0GmtMotionCommandCfg),
    phase0_hold_time_range_s=(2.0, 3.0),
  )
  motion.start_from_zero = True
  motion.random_start_fraction = 0.0
  motion.failure_adaptive_sampling = False
  motion.contact_adapt_sampling = False
  motion.rewind_prob = 0.0
  # Offsets are computed from the three measured Phase 0 projected-gravity
  # vectors relative to the H2_loop frame-zero reference.
  motion.reset_root_rpy_empirical_offsets_rad = (
    (0.047951881, 0.075804157, 0.0),
    (0.043862487, 0.064256525, 0.0),
    (0.041562738, 0.056288143, 0.0),
  )
  motion.reset_root_rpy_noise_rad = (0.004, 0.006, 0.010)
  cfg.commands["motion"] = motion

  base_action = cfg.actions["joint_pos"]
  assert isinstance(base_action, gmt_mdp.ContactAdaptFullTargetActionCfg)
  cfg.actions["joint_pos"] = gmt_mdp.Phase0ContactAdaptFullTargetActionCfg(
    **_copy_cfg_fields(
      base_action, gmt_mdp.Phase0ContactAdaptFullTargetActionCfg
    )
  )
  return cfg


def unitree_h2_gmt_matched29_fast_recovery_v2_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """231.5k residual contract plus narrowly evidenced Phase 0 gaps."""
  cfg = unitree_h2_gmt_real_obs_31_h2_mocap_matched29_sim2real_robust_v1_env_cfg(
    play=play
  )

  base_motion = cfg.commands["motion"]
  assert isinstance(base_motion, gmt_mdp.GmtMotionCommandCfg)
  motion = gmt_mdp.Phase0GmtMotionCommandCfg(
    **_copy_cfg_fields(base_motion, gmt_mdp.Phase0GmtMotionCommandCfg),
    phase0_hold_time_range_s=(2.0, 3.0),
    phase0_episode_probability=0.0 if play else 0.25,
    phase0_reset_root_rpy_noise_rad=(0.006, 0.006, 0.010),
  )
  motion.reset_root_rpy_empirical_offsets_rad = (
    (0.047951881, 0.075804157, 0.0),
    (0.043862487, 0.064256525, 0.0),
    (0.041562738, 0.056288143, 0.0),
  )
  motion.reset_root_rpy_empirical_probability = 0.0 if play else 0.25
  motion.rewind_prob = 0.0
  motion.failure_adaptive_sampling = False
  cfg.commands["motion"] = motion

  base_action = cfg.actions["joint_pos"]
  assert isinstance(base_action, gmt_mdp.JointPositionRefResidualActionCfg)
  cfg.actions["joint_pos"] = gmt_mdp.Phase0ResidualActionCfg(
    **_copy_cfg_fields(base_action, gmt_mdp.Phase0ResidualActionCfg),
    target_delay_probabilities=(1.0, 0.0, 0.0) if play else (0.70, 0.28, 0.02),
  )
  return cfg


def unitree_h2_gmt_real_obs_31_native_recovery_v1_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Matched29 policy with recovery training around locomotion transitions."""
  cfg = unitree_h2_gmt_real_obs_31_h2_mocap_matched29_v1_env_cfg(
    play=play
  )
  motion = cfg.commands["motion"]
  assert isinstance(motion, gmt_mdp.GmtMotionCommandCfg)
  motion.motion_npz = H2_OFFICIAL_31_NATIVE_RECOVERY_MOTION_NPZ
  motion.family_map_json = H2_OFFICIAL_31_NATIVE_RECOVERY_FAMILY_JSON
  motion.reference_dynamics_cache = (
    H2_OFFICIAL_31_NATIVE_RECOVERY_REFERENCE_DYNAMICS_NPZ
  )
  motion.tail_hold_time_range_s = (2.0, 3.0) if not play else (0.0, 0.0)
  motion.tail_hold_requires_still_frame = True
  motion.failure_adaptive_sampling = not play
  motion.failure_bin_size = 50
  motion.failure_uniform_mix = 0.1
  motion.failure_pre_window_frames = 100
  if not play:
    motion.reset_joint_position_noise_rad = 0.015
    motion.reset_joint_velocity_noise_rad_s = 0.08
    motion.reset_root_position_noise_m = (0.008, 0.008, 0.005)
    motion.reset_root_rpy_noise_rad = (0.015, 0.015, 0.03)
    motion.reset_root_linear_velocity_noise_m_s = (0.06, 0.06, 0.025)
    motion.reset_root_angular_velocity_noise_rad_s = (0.05, 0.05, 0.08)
    motion.disturbance_curriculum_start_scale = 0.02
    motion.disturbance_curriculum_full_scale_step = 50_000 * 24

  return cfg


def unitree_h2_gmt_real_obs_31_native_recovery_v2_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Stronger transition recovery curriculum for native MuJoCo deployment."""
  cfg = unitree_h2_gmt_real_obs_31_native_recovery_v1_env_cfg(play=play)
  motion = cfg.commands["motion"]
  assert isinstance(motion, gmt_mdp.GmtMotionCommandCfg)
  motion.freeze_frame_prob = 0.35 if not play else 0.0
  motion.freeze_hold_time_range_s = (2.0, 4.0)
  motion.tail_hold_time_range_s = (2.0, 4.0) if not play else (0.0, 0.0)
  motion.failure_uniform_mix = 0.05
  motion.failure_pre_window_frames = 150
  if not play:
    motion.reset_joint_position_noise_rad = 0.03
    motion.reset_joint_velocity_noise_rad_s = 0.15
    motion.reset_root_position_noise_m = (0.015, 0.015, 0.01)
    motion.reset_root_rpy_noise_rad = (0.03, 0.03, 0.06)
    motion.reset_root_linear_velocity_noise_m_s = (0.12, 0.12, 0.05)
    motion.reset_root_angular_velocity_noise_rad_s = (0.10, 0.10, 0.16)
    motion.disturbance_curriculum_start_scale = 0.35
    motion.disturbance_curriculum_full_scale_step = 8_000 * 24

  return cfg


def unitree_h2_gmt_real_obs_31_handoff_v1_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """31-joint tracker trained for controller-agnostic mid-episode handoff."""
  cfg = unitree_h2_gmt_real_obs_31_stable_v1_env_cfg(play=play)
  motion = cfg.commands["motion"]
  assert isinstance(motion, gmt_mdp.GmtMotionCommandCfg)
  motion.handoff_prob = 0.70 if not play else 0.0
  motion.handoff_time_range_s = (0.5, 3.0)
  motion.handoff_candidate_count = 12
  motion.handoff_difficulty_probs = (0.40, 0.40, 0.20)
  if not play:
    motion.reset_joint_position_noise_rad = 0.04
    motion.reset_joint_velocity_noise_rad_s = 0.20
    motion.reset_root_position_noise_m = (0.02, 0.02, 0.015)
    motion.reset_root_rpy_noise_rad = (0.04, 0.04, 0.08)
    motion.reset_root_linear_velocity_noise_m_s = (0.12, 0.12, 0.05)
    motion.reset_root_angular_velocity_noise_rad_s = (0.12, 0.12, 0.18)
    motion.disturbance_curriculum_start_scale = 0.10
    motion.disturbance_curriculum_full_scale_step = 30_000 * 24

    robot = cfg.scene.entities["robot"]
    assert robot.articulation is not None
    robot.articulation = replace(
      robot.articulation,
      actuators=tuple(
        DelayedActuatorCfg(
          base_cfg=actuator,
          delay_target="position",
          delay_min_lag=0,
          delay_max_lag=8,
        )
        for actuator in robot.articulation.actuators
      ),
    )

    motor_curriculum = {
      "start_step": 5_000 * 24,
      "full_scale_step": 60_000 * 24,
    }
    all_actuators = SceneEntityCfg("robot")
    all_joints = SceneEntityCfg("robot", joint_names=(".*",))
    cfg.events["motor_pd"] = EventTermCfg(
      func=gmt_mdp.curriculum_pd_gains,
      mode="reset",
      params={
        "kp_range": (0.9, 1.1),
        "kd_range": (0.9, 1.1),
        "asset_cfg": all_actuators,
        **motor_curriculum,
      },
    )
    cfg.events["motor_effort"] = EventTermCfg(
      func=gmt_mdp.curriculum_effort_limits,
      mode="reset",
      params={
        "effort_limit_range": (0.9, 1.1),
        "asset_cfg": all_actuators,
        **motor_curriculum,
      },
    )
    cfg.events["joint_friction"] = EventTermCfg(
      func=gmt_mdp.curriculum_joint_friction,
      mode="reset",
      params={
        "ranges": (0.9, 1.1),
        "asset_cfg": all_joints,
        **motor_curriculum,
      },
    )
    cfg.events["action_delay"] = EventTermCfg(
      func=gmt_mdp.curriculum_action_delay,
      mode="reset",
      params={
        "max_lag": 8,
        "asset_cfg": all_actuators,
        **motor_curriculum,
      },
    )

    foot_friction = cfg.events["foot_friction"]
    foot_friction.func = gmt_mdp.curriculum_foot_friction
    foot_friction.mode = "reset"
    foot_friction.params = {
      "ranges": (0.8, 1.2),
      "asset_cfg": foot_friction.params["asset_cfg"],
      **motor_curriculum,
    }

    cfg.events["push_robot"].func = gmt_mdp.curriculum_push_by_setting_velocity
    cfg.events["push_robot"].params.update({
      "start_scale": 0.0,
      "start_step": 20_000 * 24,
      "full_scale_step": 70_000 * 24,
    })

    cfg.events["body_impulse"] = EventTermCfg(
      func=gmt_mdp.curriculum_body_impulse,
      mode="step",
      params={
        "force_range": (-80.0, 80.0),
        "torque_range": (-10.0, 10.0),
        "duration_s": (0.08, 0.20),
        "cooldown_s": (3.0, 8.0),
        "asset_cfg": SceneEntityCfg("robot", body_names=("torso_link",)),
        "start_scale": 0.0,
        "start_step": 30_000 * 24,
        "full_scale_step": 80_000 * 24,
        "body_point_offset": (0.0, 0.0, 0.15),
      },
    )

  cfg.rewards["handoff_action_rate_l2"] = RewardTermCfg(
    func=gmt_mdp.handoff_action_rate_l2,
    weight=-0.05,
    params={
      "command_name": "motion",
      "duration_s": 1.0,
      "action_clip": GMT_ACTION_CLIP,
    },
  )
  cfg.rewards["handoff_joint_target_rate_l2"] = RewardTermCfg(
    func=gmt_mdp.handoff_joint_target_rate_l2,
    weight=-0.20,
    params={
      "command_name": "motion",
      "action_name": "joint_pos",
      "duration_s": 1.0,
      "max_step_rad": 0.12,
    },
  )
  return cfg


def unitree_h2_gmt_real_obs_31_handoff_curriculum_v2_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """69499 baseline with staged, locomotion-preserving reference handoffs."""
  cfg = unitree_h2_gmt_real_obs_31_stable_v1_env_cfg(play=play)
  motion = cfg.commands["motion"]
  assert isinstance(motion, gmt_mdp.GmtMotionCommandCfg)
  motion.handoff_prob = 0.50 if not play else 0.0
  motion.handoff_start_prob = 0.10 if not play else 0.0
  motion.handoff_curriculum_full_scale_step = 30_000 * 24
  motion.handoff_time_range_s = (0.5, 3.0)
  motion.handoff_candidate_count = 12
  motion.handoff_start_difficulty_probs = (0.75, 0.20, 0.05)
  motion.handoff_difficulty_probs = (0.40, 0.40, 0.20)
  motion.reset_joint_velocity_from_reference = False

  # Keep the proven 69499 dynamics contract except for the explicitly excluded
  # foot-friction randomization. Motor, PD, joint-friction, and delay curricula
  # are not installed by this task.
  cfg.events.pop("foot_friction", None)
  cfg.rewards["handoff_action_rate_l2"] = RewardTermCfg(
    func=gmt_mdp.handoff_action_rate_l2,
    weight=-0.05,
    params={
      "command_name": "motion",
      "duration_s": 1.0,
      "action_clip": GMT_ACTION_CLIP,
    },
  )
  cfg.rewards.pop("handoff_joint_target_rate_l2", None)
  return cfg


def unitree_h2_gmt_real_obs_31_mimiclite_v1_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Train the 69499 task design from zero with explicit swing quality."""
  cfg = unitree_h2_gmt_real_obs_31_stable_v1_env_cfg(play=play)
  motion = cfg.commands["motion"]
  assert isinstance(motion, gmt_mdp.GmtMotionCommandCfg)

  # MimicLite learns coherent motion clips and rewinds failures. Disable the
  # unrelated mid-episode cross-clip handoff during this foot-motion stage.
  motion.handoff_prob = 0.0
  cfg.rewards.pop("handoff_action_rate_l2", None)
  cfg.rewards.pop("handoff_joint_target_rate_l2", None)

  cfg.rewards["track_swing_foot_height"] = RewardTermCfg(
    func=gmt_mdp.track_gmt_swing_foot_height,
    weight=1.5,
    params={
      "command_name": "motion",
      "std": 0.04,
      "asset_cfg": SceneEntityCfg(
        "robot", site_names=("left_foot", "right_foot")
      ),
    },
  )
  cfg.rewards["feet_air_time"] = RewardTermCfg(
    func=gmt_mdp.reference_gated_feet_air_time,
    weight=4.0,
    params={
      "command_name": "motion",
      "sensor_name": "feet_ground_contact",
      "asset_cfg": SceneEntityCfg(
        "robot", site_names=("left_foot", "right_foot")
      ),
      "threshold_s": 0.8,
      "height_range_m": (0.05, 0.15),
      "time_factor_range": (0.2, 1.0),
    },
  )
  return cfg


def unitree_h2_gmt_mlp_response_no_latent_v1_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  return unitree_h2_gmt_mlp_response_latent_v1_env_cfg(
    play=play, latent_enabled=False
  )


def unitree_h2_gmt_history_tcn_reward_v2_4_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Overnight H2 candidate: physical proxy plus reference-relative landing."""
  cfg = unitree_g1_gmt_history_tcn_reward_v2_3_env_cfg(play=play)
  cfg = _convert_g1_gmt_cfg_to_h2(cfg, physical_proxy=True)
  cfg.rewards["track_touchdown_vertical_velocity"] = RewardTermCfg(
    func=gmt_mdp.track_gmt_touchdown_vertical_velocity,
    weight=1.0,
    params={
      "command_name": "motion",
      "std": 0.35,
      "std_speed_scale": 0.25,
      "asset_cfg": SceneEntityCfg(
        "robot", site_names=("left_foot", "right_foot")
      ),
    },
  )
  return cfg


def unitree_h2_gmt_history_tcn_reward_v2_2_zero_vdes_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  cfg = unitree_g1_gmt_history_tcn_reward_v2_2_zero_vdes_env_cfg(play=play)
  return _convert_g1_gmt_cfg_to_h2(cfg)


def unitree_h2_gmt_rgmt_reward_v2_2_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  cfg = unitree_g1_gmt_rgmt_reward_v2_2_env_cfg(play=play)
  return _convert_g1_gmt_cfg_to_h2(cfg)
