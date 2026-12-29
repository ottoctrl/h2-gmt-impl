"""Resolved, machine-readable manifests for an H2 ContactAdapt run."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from pathlib import Path

import torch

from mjlab.actuator import IdealPdActuator
from mjlab.utils.os import dump_yaml
from src.assets.robots.unitree_h2.contact_adapt_actuator import (
  ContactAdaptActuator,
)
from src.assets.robots.unitree_h2.h2_official_constants import (
  H2_OFFICIAL_XML,
  H2_OFFICIAL_XML_SHA256,
)
from src.tasks.gmt.mdp.actions import ContactAdaptFullTargetAction


REVISION = "contactadapt-v1-final-20261021-r5"
TASK = "Unitree-H2-GMT-ContactAdapt-RGMT-Clean200-V1"
FAST_REVISION = "contactadapt-fast-v1-final-20261022-r3"
FAST_TASK = "Unitree-H2-GMT-ContactAdapt-Fast-RGMT-Clean200-V1"
FAST_V2_REVISION = "contactadapt-fast-v2-final-20261022-r2"
FAST_V2_TASK = "Unitree-H2-GMT-ContactAdapt-Fast-RGMT-Clean200-V2"
RESIDUAL_V3_REVISION = "contactadapt-residual-v3-fromzero2k-20261022-r1"
RESIDUAL_V3_TASK = (
  "Unitree-H2-GMT-ContactAdapt-Fast-RGMT-Clean200-Residual-V3"
)
FULLTARGET_V4_REVISION = "contactadapt-fulltarget-v4-200k-20261022-r2"
FULLTARGET_V4_TASK = (
  "Unitree-H2-GMT-ContactAdapt-Fast-RGMT-Clean200-FullTarget-V4"
)
LINEAR_V5_REVISION = "contactadapt-fulltarget-linear-v5-200k-20261023-r5"
LINEAR_V5_TASK = (
  "Unitree-H2-GMT-ContactAdapt-Fast-RGMT-Clean200-FullTarget-Linear-V5"
)
LINEAR_V6_RECOVERY_REVISION = (
  "contactadapt-fulltarget-linear-v6-recovery-from62000-20261025-r1"
)
LINEAR_V6_RECOVERY_TASK = (
  "Unitree-H2-GMT-ContactAdapt-FullTarget-Linear-V6-Recovery"
)


def _sha256(path: Path) -> str:
  digest = hashlib.sha256()
  with path.open("rb") as stream:
    for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
      digest.update(chunk)

  return digest.hexdigest()


def _json_write(path: Path, payload: object) -> None:
  path.write_text(json.dumps(payload, indent=2, default=str) + "\n")


def _git_output(repo: Path, *args: str) -> str:
  result = subprocess.run(
    ("git", *args),
    cwd=repo,
    check=False,
    capture_output=True,
    text=True,
  )
  return result.stdout.strip()


def write_contact_adapt_manifests(
  task_id: str, cfg, env, log_dir: Path, resume_path
) -> None:
  """Freeze the resolved control, data, source, and evaluation contracts."""
  repo = Path(__file__).resolve().parents[3]
  log_dir.mkdir(parents=True, exist_ok=True)
  (log_dir / "exports").mkdir(exist_ok=True)
  (log_dir / "evaluation").mkdir(exist_ok=True)
  split_manifest = (
    repo / "experiments/h2_gmt_v1/trajectories/"
    "h2_gmt_contact_adapt_seed42_v1.split_manifest.json"
  )
  residual_contract = task_id == RESIDUAL_V3_TASK
  linear_contract = task_id in (LINEAR_V5_TASK, LINEAR_V6_RECOVERY_TASK)
  direct_full_target_contract = task_id in (
    FULLTARGET_V4_TASK,
    LINEAR_V5_TASK,
    LINEAR_V6_RECOVERY_TASK,
  )
  fast_contract = task_id in (
    FAST_TASK,
    FAST_V2_TASK,
    RESIDUAL_V3_TASK,
    FULLTARGET_V4_TASK,
    LINEAR_V5_TASK,
    LINEAR_V6_RECOVERY_TASK,
  )
  v2_contract = task_id in (
    FAST_V2_TASK,
    RESIDUAL_V3_TASK,
    FULLTARGET_V4_TASK,
    LINEAR_V5_TASK,
  )
  contract = (
    repo / "experiments/h2_gmt_v1/"
    / (
      "H2_CONTACT_ADAPT_FULLTARGET_LINEAR_V6_RECOVERY_2026-10-25.md"
      if task_id == LINEAR_V6_RECOVERY_TASK
      else "H2_CONTACT_ADAPT_FULLTARGET_LINEAR_V5_200K_CONTRACT_2026-10-22.md"
      if linear_contract
      else "H2_CONTACT_ADAPT_FULLTARGET_V4_200K_CHANGES_2026-10-22.md"
      if direct_full_target_contract
      else "H2_CONTACT_ADAPT_RESIDUAL_IO_2K_EXPERIMENT_CONTRACT_2026-10-22.md"
      if residual_contract
      else (
        "H2_CONTACT_ADAPT_FAST_V2_TRAINING_CONTRACT_2026-10-22.md"
        if v2_contract
        else (
          "H2_CONTACT_ADAPT_FAST_V1_TRAINING_CONTRACT_2026-10-22.md"
          if fast_contract
          else "H2_CONTACT_ADAPT_V1_TRAINING_CONTRACT_2026-10-21.md"
        )
      )
    )
  )
  revision = (
    LINEAR_V6_RECOVERY_REVISION
    if task_id == LINEAR_V6_RECOVERY_TASK
    else LINEAR_V5_REVISION
    if linear_contract
    else FULLTARGET_V4_REVISION
    if direct_full_target_contract
    else RESIDUAL_V3_REVISION
    if residual_contract
    else FAST_V2_REVISION
    if v2_contract
    else FAST_REVISION
    if fast_contract
    else REVISION
  )
  split_payload = json.loads(split_manifest.read_text())
  train_data = split_payload["outputs"]["train"]

  robot = env.scene["robot"]
  action = env.action_manager.get_term("joint_pos")
  if not isinstance(action, ContactAdaptFullTargetAction):
    raise TypeError("ContactAdapt run manifest requires full-target action")

  joint_count = len(robot.joint_names)
  nominal_kp = torch.full((joint_count,), torch.nan)
  nominal_kd = torch.full((joint_count,), torch.nan)
  effort_limit = torch.full((joint_count,), torch.nan)
  for actuator in robot.actuators:
    ids = actuator.target_ids.detach().cpu().long()
    if isinstance(actuator, ContactAdaptActuator):
      nominal_kp[ids] = actuator.nominal_kp[0].detach().cpu()
      nominal_kd[ids] = actuator.nominal_kd[0].detach().cpu()
      effort_limit[ids] = actuator.nominal_limit[0].detach().cpu()
      continue

    if isinstance(actuator, IdealPdActuator):
      assert actuator.default_stiffness is not None
      assert actuator.default_damping is not None
      assert actuator.default_force_limit is not None
      nominal_kp[ids] = actuator.default_stiffness[0].detach().cpu()
      nominal_kd[ids] = actuator.default_damping[0].detach().cpu()
      effort_limit[ids] = actuator.default_force_limit[0].detach().cpu()

  if not all(
    torch.isfinite(values).all()
    for values in (nominal_kp, nominal_kd, effort_limit)
  ):
    raise RuntimeError("ContactAdapt control manifest has uncovered joints")

  _json_write(log_dir / "control_contract.json", {
    "schema_version": "h2_contact_adapt_control_v1",
    "joint_names": list(robot.joint_names),
    "joint_default_position": (
      robot.data.default_joint_pos[0].detach().cpu().tolist()
    ),
    "action_scale": (
      action.correction_scale[0].detach().cpu().tolist()
      if residual_contract
      else action._scale[0].detach().cpu().tolist()
    ),
    "full_target_action_scale": action._scale[0].detach().cpu().tolist(),
    "correction_scale": action.correction_scale[0].detach().cpu().tolist(),
    "nominal_kp": nominal_kp.tolist(),
    "nominal_kd": nominal_kd.tolist(),
    "effort_limit_nm": effort_limit.tolist(),
    "joint_position_lower": (
      robot.data.default_joint_pos_limits[0, :, 0].detach().cpu().tolist()
    ),
    "joint_position_upper": (
      robot.data.default_joint_pos_limits[0, :, 1].detach().cpu().tolist()
    ),
    "action_lower_bound": (
      action.raw_action_lower_bound[0].detach().cpu().tolist()
      if bool(getattr(action.cfg, "clip_to_joint_limits", False))
      else []
    ),
    "action_upper_bound": (
      action.raw_action_upper_bound[0].detach().cpu().tolist()
      if bool(getattr(action.cfg, "clip_to_joint_limits", False))
      else []
    ),
    "action_formula": (
      "q_des=q_ref+correction_scale*action"
      if residual_contract
      else "q_des=q_default+action_scale*actor_output"
    ),
    "training_raw_action_transform": (
      "actor_output=clamp_per_joint(raw_gaussian_action,"
      "action_lower_bound,action_upper_bound)"
      if linear_contract
      else "a=tanh(reference_logit+bounded_learned_logit); actor_output=a"
      if direct_full_target_contract
      else "a=tanh(z); actor_output=a"
      if residual_contract
      else (
        "a=tanh(z); actor_output=(q_ref-q_default+correction_scale*a)"
        "/action_scale"
        if v2_contract
        else (
          "actor_output=(q_ref-q_default)/action_scale+"
          "correction_scale*tanh(raw_u)/action_scale"
        )
      )
    ),
    "policy_output_semantics": (
      "reference_residual" if residual_contract else "full_actor_output"
    ),
    "v_des": 0.0,
    "control_hz": 50,
    "physics_hz": 200,
  })

  run_payload = {
    "schema_version": "h2_contact_adapt_run_v1",
    "contract_revision": revision,
    "contract_path": str(contract),
    "contract_sha256": _sha256(contract),
    "task": task_id,
    "experiment": cfg.agent.experiment_name,
    "seed": cfg.agent.seed,
    "num_envs": cfg.env.scene.num_envs,
    "max_iterations_exclusive": cfg.agent.max_iterations,
    "target_checkpoint": cfg.agent.max_iterations - 1,
    "save_interval": cfg.agent.save_interval,
    "resume_checkpoint": str(resume_path) if resume_path is not None else None,
    "actor_observation_dim": sum(
      int(torch.tensor(shape).prod().item())
      for shape in env.observation_manager.group_obs_term_dim["actor"]
    ),
    "critic_observation_dim": sum(
      int(torch.tensor(shape).prod().item())
      for shape in env.observation_manager.group_obs_term_dim["critic"]
    ),
    "action_dim": action.action_dim,
    "dataset_split_manifest": str(split_manifest),
    "dataset_split_manifest_sha256": _sha256(split_manifest),
  }
  dump_yaml(log_dir / "run_contract.yaml", run_payload)

  _json_write(log_dir / "dataset_manifest.json", {
    "frozen_split_manifest": str(split_manifest),
    "frozen_split_manifest_sha256": _sha256(split_manifest),
    "source_motion": split_payload["source_motion"],
    "source_motion_sha256": split_payload["source_motion_sha256"],
    "training_motion": train_data["motion"],
    "training_motion_sha256": train_data["motion_sha256"],
    "training_family_map": train_data["family_map"],
    "training_family_map_sha256": train_data["family_map_sha256"],
    "clip_counts": {
      split: split_payload["outputs"][split]["clip_count"]
      for split in ("train", "validation", "held_out")
    },
  })
  _json_write(log_dir / "randomization_manifest.json", {
    "schema_version": "h2_contact_adapt_randomization_v1",
    "slow_plant_bank": {
      "environment_count": cfg.env.scene.num_envs,
      "refresh_iterations": (
        "per_env_first_reset_each_5000_iterations"
        if fast_contract else "per_episode"
      ),
      "held_between_refreshes": [
        "body_mass_inertia_com",
        "foot_geometry_friction_compliance",
        "floor_pose",
      ] if fast_contract else [],
      "episode_resampled": [
        "kp_kd",
        "actuator_strength",
        "static_zero",
        "load_deflection",
        "compliance_time_constant",
        "action_delay",
      ],
    },
    "profiles_at_50k": {
      "exact_nominal": 0.10,
      "structured": 0.70,
      "mirrored_tail": 0.20,
    },
    "profile_curriculum": (
      "continuous_to_50k_then_fixed; refreshed_per_env_on_reset"
    ),
    "gain_curriculum": "fixed_0_20k,ramp_20_50k,full_50_200k",
    "kp_scale": [0.50, 1.50],
    "kd_scale": [0.50, 2.00],
    "actuator_strength": [0.55, 1.15],
    "action_delay_policy_frames": [0, 2],
    "motor_observation_delay_distribution": {
      "frames": [0, 1, 2], "probabilities": [0.50, 0.35, 0.15]
    },
    "imu_observation_delay_distribution": {
      "frames": [0, 1], "probabilities": [0.70, 0.30]
    },
    "foot_friction_global": [0.35, 1.25],
    "foot_friction_effective_clip": [0.20, 1.50],
    "floor_roll_pitch_deg": [-3.0, 3.0],
    "push_probability_curriculum": "0@50k,linear_to_0.30@100k",
    "push_probability_non_nominal_after_100k": 0.30,
    "push_force_n": [40.0, 100.0],
    "push_duration_s": [0.10, 0.25],
    "integer_delay_curriculum": (
      "preserve_model_20000_distribution_then_stochastic_interpolation_to_50k"
    ),
  })
  _json_write(log_dir / "evaluation_manifest.json", {
    "quick_interval": 250 if residual_contract else 10_000,
    "milestones": (
      list(range(250, 2001, 250))
      if residual_contract
      else [100_000, 160_000, 180_000, 200_000]
    ),
    "profile_seeds": [11, 23, 47, 89],
    "validation_selection_only": True,
    "held_out_after_final_selection_only": True,
    "onnx_parity_max_abs": 2.0e-4,
  })

  source_paths = [
    repo / "rl_training/mjlab/scripts/train.py",
    repo / "rl_training/mjlab/src/tasks/gmt/config/h2/env_cfgs.py",
    repo / "rl_training/mjlab/src/tasks/gmt/config/h2/rl_cfg.py",
    repo / "rl_training/mjlab/src/tasks/gmt/mdp/actions.py",
    repo / "rl_training/mjlab/src/tasks/gmt/mdp/contact_adapt_events.py",
    repo / "rl_training/mjlab/src/tasks/gmt/mdp/contact_adapt_observations.py",
    repo / "rl_training/mjlab/src/tasks/gmt/mdp/contact_adapt_rewards.py",
    repo / "rl_training/mjlab/src/assets/robots/unitree_h2/contact_adapt_actuator.py",
    repo / "rl_training/mjlab/src/assets/robots/unitree_h2/h2_contact_adapt_constants.py",
    repo / "rl_training/mjlab/rsl_rl/modules/rgmt_actor_critic.py",
    repo / "rl_training/mjlab/rsl_rl/modules/actor_critic.py",
    repo / "rl_training/mjlab/rsl_rl/algorithms/ppo.py",
    repo / "rl_training/mjlab/src/tasks/velocity/rl/runner.py",
    repo / "rl_training/mjlab/scripts/contact_adapt_run_manifest.py",
  ]
  diff = _git_output(repo, "diff", "HEAD", "--no-ext-diff", "--binary")
  _json_write(log_dir / "source_manifest.json", {
    "git_commit": _git_output(repo, "rev-parse", "HEAD"),
    "git_status": _git_output(repo, "status", "--short").splitlines(),
    "tracked_diff_sha256": hashlib.sha256(diff.encode()).hexdigest(),
    "tracked_diff_path": "git/h2-gmt-impl.diff",
    "files": {
      str(path.relative_to(repo)): _sha256(path) for path in source_paths
    },
  })
  _json_write(log_dir / "asset_manifest.json", {
    "official_h2_xml": str(H2_OFFICIAL_XML),
    "expected_sha256": H2_OFFICIAL_XML_SHA256,
    "actual_sha256": _sha256(H2_OFFICIAL_XML),
    "collision_model": "full_collision",
    "foot_contact_geoms_per_side": 7,
  })
  (log_dir / "environment.txt").write_text(
    "\n".join((
      f"python={platform.python_version()}",
      f"platform={platform.platform()}",
      f"torch={torch.__version__}",
      f"cuda={torch.version.cuda}",
      f"gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}",
    )) + "\n"
  )
  (log_dir / "train_metrics.jsonl").write_text(json.dumps({
    "event": "run_started",
    "contract_revision": revision,
    "resume_checkpoint": str(resume_path) if resume_path is not None else None,
  }) + "\n")
