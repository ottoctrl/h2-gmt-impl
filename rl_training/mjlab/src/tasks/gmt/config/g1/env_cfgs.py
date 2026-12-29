"""Unitree G1 GMT: one policy, many GMR clips, command fed every step."""

from pathlib import Path

import os
from copy import deepcopy
from dataclasses import replace

import mujoco
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.envs.mdp import rewards as base_mdp_rewards
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from src.assets.robots.unitree_g1.g1_constants import get_g1_robot_cfg, get_spec
from src.tasks.gmt import mdp as gmt_mdp
from src.tasks.velocity.config.g1.env_cfgs import unitree_g1_flat_env_cfg
from src.tasks.velocity.mdp.rewards import self_collision_cost
from src.tasks.velocity.mdp.terminations import illegal_contact

_GMT_MOTION_NPZ = (
  f"{Path(__file__).resolve().parents[7]}/experiments/g1_gmt_v1/"
  "trajectories/ladder/l3p_walk4.npz"
)
# L0 only: fixed base + 3-DoF sine. L1+ uses floating base.
_GMT_WELD_BASE = False

_NONFOOT_BODY = (
  r"^(pelvis|torso_link|.*waist_.*_link|.*_hip_.*_link|"
  r".*_knee_link|.*_shoulder_.*_link|.*_elbow_link|.*_wrist_.*_link)$"
)

_LEG_JOINTS = (".*_hip_.*", ".*_knee_.*", ".*_ankle_.*")
_WAIST_JOINTS = (".*waist_.*",)
_UPPER_JOINTS = (".*_shoulder_.*", ".*_elbow_.*", ".*_wrist_.*")

GMT_HISTORY_LENGTH = 10
GMT_HISTORY_TERMS = (
  ("base_ang_vel", 3),
  ("projected_gravity", 3),
  ("joint_pos", 29),
  ("joint_vel", 29),
  ("actions", 29),
)
GMT_COMMAND_OFFSET = 6
GMT_ACTION_CLIP = 5.0
GMT_REFERENCE_POSE_DIM = 29
GMT_REFERENCE_FUTURE_FRAMES = (5, 10, 20)
GMT_COMMAND_DYNAMICS_DIM = 4
GMT_COMMAND_DIM = (
  GMT_REFERENCE_POSE_DIM * (1 + len(GMT_REFERENCE_FUTURE_FRAMES))
  + GMT_COMMAND_DYNAMICS_DIM
)
# TCN-v2: encode command history with proprioception so root tracking can see
# how the reference evolved, matching the flat-stack MLP information content.
GMT_HISTORY_TERMS_WITH_COMMAND = (
  ("base_ang_vel", 3),
  ("projected_gravity", 3),
  ("command", GMT_COMMAND_DIM),
  ("joint_pos", 29),
  ("joint_vel", 29),
  ("actions", 29),
)
GMT_V21_HISTORY_TERMS = (
  ("base_lin_vel", 3),
  *GMT_HISTORY_TERMS,
)
GMT_RGMT_COMMAND_HALF_WINDOW = 10
GMT_RGMT_COMMAND_FRAME_DIM = 38
GMT_RGMT_COMMAND_FRAME_COUNT = 2 * GMT_RGMT_COMMAND_HALF_WINDOW + 1


def _gmt_fixed_spec() -> mujoco.MjSpec:
  spec = get_spec()
  free = None
  for jnt in spec.joints:
    if jnt.type == mujoco.mjtJoint.mjJNT_FREE:
      free = jnt
      break

  if free is None:
    raise RuntimeError("G1 spec has no freejoint to weld")

  spec.delete(free)
  return spec


def apply_gmt_weld_base(cfg: ManagerBasedRlEnvCfg, weld: bool) -> None:
  """Match train-time plant (L0 = welded pelvis, L1+ = floating base)."""
  if not weld:
    return

  cfg.scene.entities["robot"] = replace(get_g1_robot_cfg(), spec_fn=_gmt_fixed_spec)
  cfg.events.pop("push_robot", None)


def unitree_g1_gmt_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = unitree_g1_flat_env_cfg(play=play)
  apply_gmt_weld_base(cfg, _GMT_WELD_BASE)
  cfg.rewards["action_rate_l2"].func = gmt_mdp.bounded_action_rate_l2
  cfg.rewards["action_rate_l2"].params = {"action_clip": GMT_ACTION_CLIP}

  old = cfg.actions["joint_pos"]
  assert isinstance(old, JointPositionActionCfg)
  cfg.actions["joint_pos"] = gmt_mdp.JointPositionRefResidualActionCfg(
    entity_name=old.entity_name,
    actuator_names=old.actuator_names,
    scale=old.scale,
    use_default_offset=False,
    command_name="motion",
    velocity_ff=False,
    v_des_from_ref=True,
  )

  # v0.25 config (turn-gated heading termination, eps=0.30), resumed from
  # v25@6000 -> 8000 to check the late-training convergence form (v25r).
  cfg.commands.clear()
  cfg.commands["motion"] = gmt_mdp.GmtMotionCommandCfg(
    entity_name="robot",
    motion_npz=_GMT_MOTION_NPZ,
    max_dq=0.12,
    future_frames=GMT_REFERENCE_FUTURE_FRAMES,
    sample_temperature=0.08,
    hard_mix=1.0,
    resampling_time_range=(1.0e9, 1.0e9),
    rewind_prob=0.8,
    rewind_frames=50,
    foot_contact_mode="fixed",
    foot_contact_z=0.04,
    # Adaptive sampling (disabled by default; override via CLI for experiments).
    adaptive_sampling=False,
    adaptive_alpha=0.5,
    adaptive_beta=1.0,
    adaptive_ema_decay=0.95,
    adaptive_min_prob_scale=0.2,
    adaptive_update_interval=64,
    adaptive_error_mode="joint",
    family_balanced_sampling=False,
    family_map_json="",
    family_clip_cap=0.20,
  )

  cfg.observations["actor"].terms["command"].params["command_name"] = "motion"
  cfg.observations["actor"].terms.pop("phase", None)
  cfg.observations["critic"].terms.pop("phase", None)
  cfg.observations["actor"].history_length = 10
  cfg.observations["critic"].history_length = 1

  cfg.events.pop("reset_base", None)
  cfg.events.pop("reset_robot_joints", None)
  if "push_robot" in cfg.events:
    cfg.events["push_robot"].interval_range_s = (4.0, 10.0)
    cfg.events["push_robot"].params["velocity_range"] = {
      "x": (-0.2, 0.2),
      "y": (-0.2, 0.2),
      "z": (-0.05, 0.05),
      "roll": (-0.15, 0.15),
      "pitch": (-0.15, 0.15),
      "yaw": (-0.2, 0.2),
    }

  nonfoot_cfg = ContactSensorCfg(
    name="nonfoot_ground_contact",
    primary=ContactMatch(mode="body", pattern=_NONFOOT_BODY, entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="maxforce",
    num_slots=1,
    history_length=4,
  )
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (nonfoot_cfg,)

  for key in (
    "track_linear_velocity",
    "track_angular_velocity",
    "pose",
    "stand_still",
    "foot_gait",
    "foot_clearance",
    "foot_slip",
    "soft_landing",
    "body_orientation_l2",
  ):
    cfg.rewards.pop(key, None)

  cfg.rewards["track_leg"] = RewardTermCfg(
    func=gmt_mdp.track_gmt_joint_pos,
    weight=3.0,
    params={
      "command_name": "motion",
      "std": 0.2,
      "metric_name": "leg",
      "asset_cfg": SceneEntityCfg("robot", joint_names=_LEG_JOINTS),
    },
  )
  cfg.rewards["track_waist"] = RewardTermCfg(
    func=gmt_mdp.track_gmt_joint_pos,
    weight=1.0,
    params={
      "command_name": "motion",
      "std": 0.2,
      "metric_name": "waist",
      "asset_cfg": SceneEntityCfg("robot", joint_names=_WAIST_JOINTS),
    },
  )
  cfg.rewards["track_upper"] = RewardTermCfg(
    func=gmt_mdp.track_gmt_joint_pos,
    weight=1.0,
    params={
      "command_name": "motion",
      "std": 0.35,
      "metric_name": "upper",
      "asset_cfg": SceneEntityCfg("robot", joint_names=_UPPER_JOINTS),
    },
  )
  cfg.rewards["track_tilt"] = RewardTermCfg(
    func=gmt_mdp.track_gmt_tilt,
    weight=1.0,
    params={"command_name": "motion", "std": 0.15},
  )
  cfg.rewards["track_foot"] = RewardTermCfg(
    func=gmt_mdp.track_gmt_foot_pos,
    weight=2.0,
    params={
      "command_name": "motion",
      "std": 0.15,
      "stance_xy_only": True,
      "sensor_name": "feet_ground_contact",
      "asset_cfg": SceneEntityCfg("robot", site_names=("left_foot", "right_foot")),
    },
  )
  cfg.rewards["track_lin_xy"] = RewardTermCfg(
    func=gmt_mdp.track_gmt_lin_xy,
    weight=2.0,
    params={"command_name": "motion", "std": 0.2, "std_speed_scale": 0.0},
  )
  cfg.rewards["track_yaw_rate"] = RewardTermCfg(
    func=gmt_mdp.track_gmt_yaw_rate,
    weight=1.0,
    params={"command_name": "motion", "std": 0.5},
  )
  cfg.rewards["track_heading"] = RewardTermCfg(
    func=gmt_mdp.track_gmt_heading,
    weight=1.0,
    params={"command_name": "motion", "std": 0.5},
  )
  cfg.rewards["track_height"] = RewardTermCfg(
    func=gmt_mdp.track_gmt_height,
    weight=1.0,
    params={"command_name": "motion", "std": 0.12},
  )
  cfg.rewards["foot_slip"] = RewardTermCfg(
    func=gmt_mdp.feet_slip_gmt,
    weight=-0.2,
    params={
      "sensor_name": "feet_ground_contact",
      "asset_cfg": SceneEntityCfg("robot", site_names=("left_foot", "right_foot")),
    },
  )
  cfg.rewards["self_collisions"] = RewardTermCfg(
    func=self_collision_cost,
    weight=-1.0,
    params={"sensor_name": "self_collision", "force_threshold": 10.0},
  )
  cfg.rewards["nonfoot_ground"] = RewardTermCfg(
    func=self_collision_cost,
    weight=-1.0,
    params={"sensor_name": nonfoot_cfg.name, "force_threshold": 10.0},
  )
  cfg.rewards["is_terminated"].weight = -100.0

  cfg.terminations["self_collision"] = TerminationTermCfg(
    func=illegal_contact,
    params={"sensor_name": "self_collision", "force_threshold": 10.0},
  )
  cfg.terminations["nonfoot_ground"] = TerminationTermCfg(
    func=illegal_contact,
    params={"sensor_name": nonfoot_cfg.name, "force_threshold": 10.0},
  )
  cfg.terminations["track_lost"] = TerminationTermCfg(
    func=gmt_mdp.gmt_track_lost,
    params={
      "command_name": "motion",
      "heading_threshold": 4.0,
      "turn_heading_threshold": 1.0,
      "turn_yaw_rate_eps": 0.30,
      "height_threshold": 0.18,
      "min_steps": 25,
    },
  )
  cfg.terminations["clip_done"] = TerminationTermCfg(
    func=gmt_mdp.gmt_clip_done,
    time_out=True,
    params={"command_name": "motion"},
  )

  cfg.curriculum = {}
  cfg.episode_length_s = 20.0
  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)

  return cfg


def _attach_actor_history_terms(
  cfg: ManagerBasedRlEnvCfg,
  history_terms: tuple[tuple[str, int], ...],
) -> None:
  """Append per-term history buffers in the declared contract order."""
  actor_cfg = cfg.observations["actor"]
  actor_cfg.history_length = None
  for term_name, _term_dim in history_terms:
    if term_name not in actor_cfg.terms:
      raise KeyError(
        f"History term '{term_name}' is absent from actor observations"
      )

    history_term = deepcopy(actor_cfg.terms[term_name])
    history_term.history_length = GMT_HISTORY_LENGTH
    history_term.flatten_history_dim = True
    actor_cfg.terms[f"history_{term_name}"] = history_term


def unitree_g1_gmt_history_gru_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """GMT v1 with current observations plus proprioceptive robot history.

  The base GMT task remains the flat-stack control group. Here the current
  observation is present once, while only the five robot-dynamics terms are
  buffered for the GRU. History terms are appended in ``GMT_HISTORY_TERMS``
  order, which is the model's observation contract.
  """
  cfg = unitree_g1_gmt_env_cfg(play=play)
  _attach_actor_history_terms(cfg, GMT_HISTORY_TERMS)
  return cfg


def unitree_g1_gmt_history_tcn_reward_v2_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Formal TCN-v1 environment with balanced joint and Cartesian tracking."""
  cfg = unitree_g1_gmt_history_gru_env_cfg(play=play)

  cfg.rewards["track_leg"].weight = 2.5
  cfg.rewards["track_waist"].weight = 1.5
  cfg.rewards["track_upper"].weight = 2.0

  cfg.rewards["track_foot"].weight = 2.0
  cfg.rewards["track_foot"].params["std"] = 0.15
  cfg.rewards["track_foot"].params["stance_xy_only"] = False
  cfg.rewards["track_foot"].params["ref_swing_xy_only"] = False
  cfg.rewards["track_hand"] = RewardTermCfg(
    func=gmt_mdp.track_gmt_hand_pos,
    weight=1.5,
    params={
      "command_name": "motion",
      "std": 0.15,
      "asset_cfg": SceneEntityCfg(
        "robot", site_names=("left_palm", "right_palm")
      ),
    },
  )

  cfg.rewards["track_lin_xy"].weight = 3.0
  cfg.rewards["track_lin_xy"].params["std"] = 0.08
  cfg.rewards["track_lin_xy"].params["std_speed_scale"] = 0.25
  cfg.rewards["track_yaw_rate"].weight = 1.5

  cfg.rewards["action_rate_l2"].weight = -0.02
  cfg.rewards["joint_acc_l2"].weight = -1.0e-7
  cfg.rewards["body_ang_vel"].weight = -0.02
  cfg.rewards["angular_momentum"].weight = -0.01
  return cfg


def unitree_g1_gmt_history_tcn_reward_v2_1_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Formal v2.1 root/Cartesian task with deployable closed-loop observations."""
  cfg = unitree_g1_gmt_env_cfg(play=play)
  motion_cfg = cfg.commands["motion"]
  assert isinstance(motion_cfg, gmt_mdp.GmtMotionCommandCfg)
  motion_cfg.ground_aligned_reference = True
  motion_cfg.foot_contact_mode = "adaptive"

  base_lin_vel = deepcopy(cfg.observations["critic"].terms["base_lin_vel"])
  cfg.observations["actor"].terms["base_lin_vel"] = base_lin_vel
  tracking_errors = ObservationTermCfg(
    func=gmt_mdp.gmt_v21_tracking_errors,
    params={"command_name": "motion"},
  )
  root_targets = ObservationTermCfg(
    func=gmt_mdp.gmt_v21_root_targets,
    params={"command_name": "motion"},
  )
  cfg.observations["actor"].terms["tracking_errors"] = tracking_errors
  cfg.observations["actor"].terms["root_targets"] = root_targets
  cfg.observations["critic"].terms["tracking_errors"] = deepcopy(tracking_errors)
  cfg.observations["critic"].terms["root_targets"] = deepcopy(root_targets)
  _attach_actor_history_terms(cfg, GMT_V21_HISTORY_TERMS)

  cfg.rewards["track_leg"].weight = 2.5
  cfg.rewards["track_waist"].weight = 1.5
  cfg.rewards["track_upper"].weight = 2.0
  cfg.rewards["track_foot"].weight = 2.0
  cfg.rewards["track_foot"].params["std"] = 0.15
  cfg.rewards["track_foot"].params["stance_xy_only"] = False
  cfg.rewards["track_foot"].params["ref_swing_xy_only"] = False
  cfg.rewards["track_hand"] = RewardTermCfg(
    func=gmt_mdp.track_gmt_hand_pos,
    weight=1.5,
    params={
      "command_name": "motion",
      "std": 0.15,
      "asset_cfg": SceneEntityCfg(
        "robot", site_names=("left_palm", "right_palm")
      ),
    },
  )

  cfg.rewards["track_root_xy_trajectory"] = RewardTermCfg(
    func=gmt_mdp.track_root_xy_trajectory,
    weight=1.25,
    params={
      "command_name": "motion",
      "forward_std": 0.30,
      "lateral_std": 0.20,
    },
  )
  cfg.rewards["track_root_height_relative"] = RewardTermCfg(
    func=gmt_mdp.track_root_height_relative,
    weight=0.5,
    params={"command_name": "motion", "std": 0.10},
  )
  cfg.rewards["track_root_height_delta"] = RewardTermCfg(
    func=gmt_mdp.track_root_height_delta,
    weight=0.5,
    params={"command_name": "motion", "std": 0.08},
  )
  cfg.rewards["track_root_vz"] = RewardTermCfg(
    func=gmt_mdp.track_root_vz,
    weight=1.0,
    params={"command_name": "motion", "std": 0.25, "std_speed_scale": 0.15},
  )
  cfg.rewards["track_root_ang_vel"] = RewardTermCfg(
    func=gmt_mdp.track_root_ang_vel,
    weight=1.0,
    params={"command_name": "motion", "std": 0.35, "std_speed_scale": 0.20},
  )
  cfg.rewards["track_foot_contact_phase"] = RewardTermCfg(
    func=gmt_mdp.track_gmt_foot_contact,
    weight=0.5,
    params={"command_name": "motion", "sensor_name": "feet_ground_contact"},
  )
  cfg.rewards["track_tilt"].weight = 0.75
  cfg.rewards["track_tilt"].params["std"] = 0.15
  cfg.rewards["track_heading"].weight = 0.75
  cfg.rewards["track_heading"].params["std"] = 0.35
  cfg.rewards["track_lin_xy"].weight = 2.0
  cfg.rewards["track_lin_xy"].params["std"] = 0.10
  cfg.rewards["track_lin_xy"].params["std_speed_scale"] = 0.20
  cfg.rewards.pop("track_height", None)
  cfg.rewards.pop("track_yaw_rate", None)
  cfg.rewards.pop("body_ang_vel", None)
  cfg.rewards.pop("angular_momentum", None)
  cfg.rewards["action_rate_l2"].weight = -0.02
  cfg.rewards["joint_acc_l2"].weight = -1.0e-7
  cfg.terminations["track_lost"].params["relative_height"] = True
  return cfg


def unitree_g1_gmt_history_tcn_reward_v2_2_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """v2.1 tracking contract with stronger timing and stance-foot physics."""
  cfg = unitree_g1_gmt_history_tcn_reward_v2_1_env_cfg(play=play)

  cfg.rewards["track_lin_xy"].weight = 1.0
  cfg.rewards["track_lin_xy"].params["std"] = 0.10
  cfg.rewards["track_lin_xy"].params["std_speed_scale"] = 0.05
  cfg.rewards["track_lin_xy_coarse"] = RewardTermCfg(
    func=gmt_mdp.track_gmt_lin_xy,
    weight=1.5,
    params={
      "command_name": "motion",
      "std": 0.35,
      "std_speed_scale": 0.20,
    },
  )

  cfg.rewards["track_root_xy_trajectory"].weight = 0.75
  cfg.rewards["track_foot_contact_phase"].weight = 0.75
  cfg.rewards["foot_slip"].weight = -0.8
  cfg.rewards["foot_slip"].params.update(
    {
      "speed_scale": 0.20,
      "deadzone": 0.02,
      "normalize_by_contact_count": True,
    }
  )
  cfg.rewards["stance_foot_anchor_drift"] = RewardTermCfg(
    func=gmt_mdp.stance_foot_anchor_drift,
    weight=-0.5,
    params={
      "sensor_name": "feet_ground_contact",
      "asset_cfg": SceneEntityCfg(
        "robot", site_names=("left_foot", "right_foot")
      ),
      "deadzone": 0.02,
      "distance_scale": 0.05,
      "max_normalized_drift": 3.0,
    },
  )
  return cfg


def unitree_g1_gmt_history_tcn_reward_v2_3_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """v2.2 with contact-tolerant upper tracking and reference-relative stability."""
  cfg = unitree_g1_gmt_history_tcn_reward_v2_2_env_cfg(play=play)

  # Physical self-contact remains enabled in MuJoCo. It is no longer an
  # absorbing failure because valid crossed-arm motions necessarily touch.
  cfg.terminations.pop("self_collision", None)
  cfg.rewards["self_collisions"].weight = -0.1
  cfg.rewards["self_collisions"].params["force_threshold"] = 40.0

  # Do not kill a freshly reset pose before contacts have settled. The
  # reference-relative height termination still detects an actual fall.
  cfg.terminations.pop("fell_over", None)
  cfg.terminations["nonfoot_ground"] = TerminationTermCfg(
    func=gmt_mdp.gmt_illegal_contact_after_grace,
    params={
      "sensor_name": "nonfoot_ground_contact",
      "force_threshold": 40.0,
      "min_steps": 25,
    },
  )

  cfg.rewards["track_upper"].weight = 2.5
  cfg.rewards["track_upper"].params["std"] = 0.25
  cfg.rewards["track_hand"].weight = 2.0
  cfg.rewards["track_hand"].params["std"] = 0.12

  cfg.rewards["track_waist"].weight = 2.0
  cfg.rewards["track_waist"].params["std"] = 0.15
  cfg.rewards["track_waist_velocity"] = RewardTermCfg(
    func=gmt_mdp.track_gmt_joint_vel,
    weight=0.25,
    params={
      "command_name": "motion",
      "std": 1.0,
      "metric_name": "waist",
      "asset_cfg": SceneEntityCfg("robot", joint_names=_WAIST_JOINTS),
    },
  )
  cfg.rewards["track_root_ang_vel_coarse"] = RewardTermCfg(
    func=gmt_mdp.track_root_ang_vel,
    weight=0.25,
    params={
      "command_name": "motion",
      "std": 1.5,
      "std_speed_scale": 0.30,
    },
  )
  return cfg


def unitree_g1_gmt_history_tcn_reward_v2_2_zero_vdes_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """TCN v2.2 control-interface ablation with zero MIT velocity target."""
  cfg = unitree_g1_gmt_history_tcn_reward_v2_2_env_cfg(play=play)
  action = cfg.actions["joint_pos"]
  assert isinstance(action, gmt_mdp.JointPositionRefResidualActionCfg)
  action.velocity_ff = False
  action.v_des_from_ref = False
  return cfg


def _apply_estimator_actor_observations(
  cfg: ManagerBasedRlEnvCfg,
  *,
  training: bool,
  state_only_v2: bool = False,
  profile_probabilities: tuple[float, float, float, float] | None = None,
  state_randomization_cfg: gmt_mdp.GmtEstimatorStateDrV2Cfg | None = None,
) -> None:
  """Replace actor-only robot/reference terms with one coherent estimator."""
  if state_only_v2:
    if state_randomization_cfg is not None:
      randomization_cfg = state_randomization_cfg
    else:
      kwargs = {"training": training}
      if profile_probabilities is not None:
        kwargs["profile_probabilities"] = profile_probabilities

      randomization_cfg = gmt_mdp.GmtEstimatorStateDrV2Cfg(**kwargs)
  else:
    start_iteration = int(os.environ.get("GMT_ESTIMATOR_DR_START_ITERATION", "0"))
    randomization_cfg = gmt_mdp.GmtEstimatorRandomizationCfg(
      training=training,
      curriculum_start_step=24 * start_iteration,
    )

  state_channels = {
    "base_ang_vel": "base_ang_vel",
    "projected_gravity": "projected_gravity",
    "joint_pos": "joint_pos",
    "joint_vel": "joint_vel",
    "base_lin_vel": "base_lin_vel",
    "tracking_errors": "tracking_errors",
  }
  reference_channels = {
    "command": "command",
    "root_targets": "root_targets",
  }
  channels = state_channels
  if not state_only_v2:
    channels = {**state_channels, **reference_channels}

  actor_terms = cfg.observations["actor"].terms
  for term_name, channel in channels.items():
    old = actor_terms[term_name]
    actor_terms[term_name] = ObservationTermCfg(
      func=gmt_mdp.gmt_estimated_observation,
      params={
        "channel": channel,
        "command_name": "motion",
        "randomization_cfg": randomization_cfg,
      },
      history_length=old.history_length,
      flatten_history_dim=old.flatten_history_dim,
      clip=old.clip,
      scale=old.scale,
    )

    history_name = f"history_{term_name}"
    if history_name in actor_terms:
      history_old = actor_terms[history_name]
      actor_terms[history_name] = ObservationTermCfg(
        func=gmt_mdp.gmt_estimated_observation,
        params={
          "channel": channel,
          "command_name": "motion",
          "randomization_cfg": randomization_cfg,
        },
        history_length=history_old.history_length,
        flatten_history_dim=history_old.flatten_history_dim,
        clip=history_old.clip,
        scale=history_old.scale,
      )


def unitree_g1_gmt_history_tcn_reward_v2_2_estimator_dr_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """v2.2 TCN with coherent actor-side estimator/reference randomization."""
  cfg = unitree_g1_gmt_history_tcn_reward_v2_2_env_cfg(play=play)
  _apply_estimator_actor_observations(cfg, training=not play)
  action = cfg.actions["joint_pos"]
  assert isinstance(action, gmt_mdp.JointPositionRefResidualActionCfg)
  action.use_estimated_reference = True
  return cfg


def unitree_g1_gmt_history_tcn_reward_v2_2_estimator_dr_v2_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """v2.2 TCN with synchronized state-only estimator randomization."""
  cfg = unitree_g1_gmt_history_tcn_reward_v2_2_env_cfg(play=play)
  _apply_estimator_actor_observations(
    cfg,
    training=not play,
    state_only_v2=True,
  )
  action = cfg.actions["joint_pos"]
  assert isinstance(action, gmt_mdp.JointPositionRefResidualActionCfg)
  assert action.v_des_from_ref
  assert not action.use_estimated_reference
  return cfg


def unitree_g1_gmt_history_tcn_reward_v2_2_estimator_dr_v3_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """State DR with paired clean observations for a frozen action teacher."""
  cfg = unitree_g1_gmt_history_tcn_reward_v2_2_env_cfg(play=play)
  cfg.observations["clean_teacher"] = deepcopy(cfg.observations["actor"])
  cfg.observations["clean_teacher"].enable_corruption = False
  _apply_estimator_actor_observations(
    cfg,
    training=not play,
    state_only_v2=True,
    profile_probabilities=(0.70, 0.25, 0.05, 0.00),
  )
  action = cfg.actions["joint_pos"]
  assert isinstance(action, gmt_mdp.JointPositionRefResidualActionCfg)
  assert action.v_des_from_ref
  assert not action.use_estimated_reference
  return cfg


def unitree_g1_gmt_history_tcn_reward_v2_2_estimator_dr_v4_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """EstDR-v3 plus high-dynamic sampling and phase-aware teacher protection."""
  cfg = unitree_g1_gmt_history_tcn_reward_v2_2_env_cfg(play=play)
  cfg.observations["clean_teacher"] = deepcopy(cfg.observations["actor"])
  cfg.observations["clean_teacher"].enable_corruption = False
  cfg.observations["consolidation_weight"] = ObservationGroupCfg(
    terms={
      "dynamic_teacher_weight": ObservationTermCfg(
        func=gmt_mdp.gmt_dynamic_teacher_weight,
        params={
          "command_name": "motion",
          "base_weight": 1.0,
          "high_dynamic_weight": 3.0,
          "joint_speed_rms_threshold": 2.0,
          "root_vertical_speed_threshold": 0.4,
          "root_planar_speed_threshold": 1.0,
          "root_angular_speed_threshold": 1.5,
        },
      )
    },
    concatenate_terms=True,
    enable_corruption=False,
    history_length=1,
  )
  _apply_estimator_actor_observations(
    cfg,
    training=not play,
    state_only_v2=True,
    profile_probabilities=(0.70, 0.25, 0.05, 0.00),
  )
  action = cfg.actions["joint_pos"]
  assert isinstance(action, gmt_mdp.JointPositionRefResidualActionCfg)
  assert action.v_des_from_ref
  assert not action.use_estimated_reference
  return cfg


def unitree_g1_gmt_history_tcn_reward_v2_2_estimator_dr_v5_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """No-lag, filtered-noise EstDR with v4 high-dynamic protection."""
  cfg = unitree_g1_gmt_history_tcn_reward_v2_2_env_cfg(play=play)
  cfg.observations["clean_teacher"] = deepcopy(cfg.observations["actor"])
  cfg.observations["clean_teacher"].enable_corruption = False
  cfg.observations["consolidation_weight"] = ObservationGroupCfg(
    terms={
      "dynamic_teacher_weight": ObservationTermCfg(
        func=gmt_mdp.gmt_dynamic_teacher_weight,
        params={
          "command_name": "motion",
          "base_weight": 1.0,
          "high_dynamic_weight": 3.0,
          "joint_speed_rms_threshold": 2.0,
          "root_vertical_speed_threshold": 0.4,
          "root_planar_speed_threshold": 1.0,
          "root_angular_speed_threshold": 1.5,
        },
      )
    },
    concatenate_terms=True,
    enable_corruption=False,
    history_length=1,
  )
  _apply_estimator_actor_observations(
    cfg,
    training=not play,
    state_only_v2=True,
    state_randomization_cfg=gmt_mdp.GmtEstimatorStateDrV5Cfg(
      training=not play
    ),
  )

  action = cfg.actions["joint_pos"]
  assert isinstance(action, gmt_mdp.JointPositionRefResidualActionCfg)
  assert action.v_des_from_ref
  assert not action.use_estimated_reference
  return cfg


def unitree_g1_gmt_flat_history_large_mlp_reward_v2_2_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Use the exact v2.2 observation contract with a flat-history MLP."""
  return unitree_g1_gmt_history_tcn_reward_v2_2_env_cfg(play=play)


def unitree_g1_gmt_rgmt_reward_v2_2_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Add the paper-aligned 21-frame RGMT command window to v2.2."""
  cfg = unitree_g1_gmt_history_tcn_reward_v2_2_env_cfg(play=play)
  motion_cfg = cfg.commands["motion"]
  assert isinstance(motion_cfg, gmt_mdp.GmtMotionCommandCfg)
  motion_cfg.rgmt_command_half_window = GMT_RGMT_COMMAND_HALF_WINDOW

  actor_terms = cfg.observations["actor"].terms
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
  return cfg


def unitree_g1_gmt_rgmt_reward_v2_2_clean200_zero_vdes_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Low-latency RGMT using the proven G1 v2.2 reward contract."""
  cfg = unitree_g1_gmt_rgmt_reward_v2_2_env_cfg(play=play)
  actor_terms = cfg.observations["actor"].terms
  actor_terms.pop("command")

  motion = cfg.commands["motion"]
  assert isinstance(motion, gmt_mdp.GmtMotionCommandCfg)
  motion.rgmt_q_cmd_context = True

  action = cfg.actions["joint_pos"]
  assert isinstance(action, gmt_mdp.JointPositionRefResidualActionCfg)
  action.velocity_ff = False
  action.v_des_from_ref = False

  # Preserve all successfully trained G1 reward-v2.2 tracking weights while
  # allowing valid crossed-arm contact, as in the stable H2 contract.
  cfg.terminations.pop("self_collision", None)
  cfg.rewards["self_collisions"].weight = -0.1
  cfg.rewards["self_collisions"].params["force_threshold"] = 40.0

  # The successful G1 RGMT predates global action clipping. PPO and the
  # environment must therefore see the same, unbounded action-rate signal.
  cfg.rewards["action_rate_l2"].func = base_mdp_rewards.action_rate_l2
  cfg.rewards["action_rate_l2"].params = {}
  return cfg


def unitree_g1_gmt_history_tcn_v2_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """TCN-v2: proprioceptive history plus command history for the TemporalCNN."""
  cfg = unitree_g1_gmt_env_cfg(play=play)
  _attach_actor_history_terms(cfg, GMT_HISTORY_TERMS_WITH_COMMAND)
  return cfg


def unitree_g1_gmt_current_mlp_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """GMT control group with only the current actor observation."""
  cfg = unitree_g1_gmt_env_cfg(play=play)
  cfg.observations["actor"].history_length = 1
  return cfg
