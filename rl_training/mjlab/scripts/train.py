"""Script to train RL agent with RSL-RL."""

import logging
import math
import os
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal, cast

import tyro
import torch

from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.rl import MjlabOnPolicyRunner, RslRlBaseRunnerCfg, RslRlVecEnvWrapper
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.utils.gpu import select_gpus
from mjlab.utils.os import dump_yaml, get_checkpoint_path
from mjlab.utils.torch import configure_torch_backends
from mjlab.utils.wrappers import VideoRecorder

from src.tasks.gmt.objective_vecenv import (
  GmtObjectiveVecEnvWrapper,
  GmtRslRlVecEnvWrapper,
)
from src.tasks.gmt.h2_mlp_latent_tracking import H2MlpLatentTrackingEnv
from src.tasks.gmt.h2_loop_tracking import H2LoopTrackingEnv
from src.tasks.gmt.mdp.commands import GmtMotionCommandCfg
from contact_adapt_run_manifest import write_contact_adapt_manifests

_H2_MLP_LATENT_TASK = "Unitree-H2-GMT-MLP-Response-Latent-V1"
_H2_MLP_NO_LATENT_TASK = "Unitree-H2-GMT-MLP-Response-No-Latent-V1"
_H2_MLP_LATENT_31_TASK = "Unitree-H2-GMT-MLP-Response-Latent-31-V1"
_H2_MLP_TASKS = (
  _H2_MLP_LATENT_TASK, _H2_MLP_NO_LATENT_TASK, _H2_MLP_LATENT_31_TASK
)
_H2_LOOP_RGMT_TASK = "Unitree-H2-GMT-RGMT-Clean200-IMU-31-H2-Mocap-Loop-V1"
_H2_LOOP_TCN_FINETUNE_TASK = (
  "Unitree-H2-GMT-Real-Obs-31-H2-Mocap-Loop-TCN-Finetune-V1"
)
_H2_LOOP_245500_FINETUNE_TASK = (
  "Unitree-H2-GMT-Real-Obs-31-H2-Mocap-Loop-245500-Finetune-V1"
)
_H2_LOOP_TASKS = (
  _H2_LOOP_RGMT_TASK,
  _H2_LOOP_TCN_FINETUNE_TASK,
  _H2_LOOP_245500_FINETUNE_TASK,
)
_H2_CONTACT_ADAPT_TASK = "Unitree-H2-GMT-ContactAdapt-RGMT-Clean200-V1"
_H2_CONTACT_ADAPT_FAST_TASK = (
  "Unitree-H2-GMT-ContactAdapt-Fast-RGMT-Clean200-V1"
)
_H2_CONTACT_ADAPT_FAST_V2_TASK = (
  "Unitree-H2-GMT-ContactAdapt-Fast-RGMT-Clean200-V2"
)
_H2_CONTACT_ADAPT_RESIDUAL_V3_TASK = (
  "Unitree-H2-GMT-ContactAdapt-Fast-RGMT-Clean200-Residual-V3"
)
_H2_CONTACT_ADAPT_FULLTARGET_V4_TASK = (
  "Unitree-H2-GMT-ContactAdapt-Fast-RGMT-Clean200-FullTarget-V4"
)
_H2_CONTACT_ADAPT_LINEAR_V5_TASK = (
  "Unitree-H2-GMT-ContactAdapt-Fast-RGMT-Clean200-FullTarget-Linear-V5"
)
_H2_CONTACT_ADAPT_LINEAR_V6_RECOVERY_TASK = (
  "Unitree-H2-GMT-ContactAdapt-FullTarget-Linear-V6-Recovery"
)
_H2_MATCHED29_RGMT_CONTACT_CURRICULUM_TASK = (
  "Unitree-H2-GMT-Matched29-RGMT-Clean200-Contact-Curriculum-V1"
)
_H2_CONTACT_ADAPT_TASKS = (
  _H2_CONTACT_ADAPT_TASK,
  _H2_CONTACT_ADAPT_FAST_TASK,
  _H2_CONTACT_ADAPT_FAST_V2_TASK,
  _H2_CONTACT_ADAPT_RESIDUAL_V3_TASK,
  _H2_CONTACT_ADAPT_FULLTARGET_V4_TASK,
  _H2_CONTACT_ADAPT_LINEAR_V5_TASK,
  _H2_CONTACT_ADAPT_LINEAR_V6_RECOVERY_TASK,
)

_UNCLIPPED_GMT_TASKS = {
  "Unitree-H2-GMT-History-TCN-Real-Obs-V1-Official-Mujoco-Zero-Vdes",
  "Unitree-H2-GMT-History-TCN-Real-Obs-V1-Reference-Vertical",
  _H2_MLP_LATENT_TASK,
  _H2_MLP_NO_LATENT_TASK,
  _H2_MLP_LATENT_31_TASK,
  "Unitree-H2-GMT-History-TCN-Reward-V2-3-Original-53500",
  "Unitree-H2-GMT-History-TCN-Official-Mujoco-V1-Zero-Vdes",
  _H2_LOOP_RGMT_TASK,
  _H2_LOOP_TCN_FINETUNE_TASK,
  _H2_LOOP_245500_FINETUNE_TASK,
  _H2_CONTACT_ADAPT_TASK,
  _H2_CONTACT_ADAPT_FAST_TASK,
  _H2_MATCHED29_RGMT_CONTACT_CURRICULUM_TASK,
}


@dataclass(frozen=True)
class TrainConfig:
  env: ManagerBasedRlEnvCfg
  agent: RslRlBaseRunnerCfg
  motion_file: str | None = None
  video: bool = False
  video_length: int = 200
  video_interval: int = 2000
  enable_nan_guard: bool = False
  torchrunx_log_dir: str | None = None
  # Optional deliberate LR reset after loading optimizer state from a checkpoint.
  resume_learning_rate: float | None = None
  reset_resume_optimizer: bool = False
  resume_action_std: float | None = None
  estimator_checkpoint: str | None = None
  warm_start_checkpoint: str | None = None
  gpu_ids: list[int] | Literal["all"] | None = field(default_factory=lambda: [0])

  @staticmethod
  def from_task(task_id: str) -> "TrainConfig":
    env_cfg = load_env_cfg(task_id)
    agent_cfg = load_rl_cfg(task_id)
    return TrainConfig(env=env_cfg, agent=agent_cfg)


def _warm_start_h2_mlp_latent_tracker(runner, checkpoint_path: Path) -> None:
  """Map the 1154-D Real-Obs policy into the 1168-D MLP-latent policy."""
  checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
  actor_source = checkpoint["actor_state_dict"]
  critic_source = checkpoint["critic_state_dict"]
  policy_state = runner.alg.policy.state_dict()

  old_first = actor_source["mlp.0.weight"]
  new_first = policy_state["actor.0.weight"].clone()
  if old_first.shape != (512, 352) or new_first.shape != (512, 366):
    raise ValueError("Unexpected H2 warm-start actor input dimensions")

  new_first.zero_()
  new_first[:, :221] = old_first[:, :221]
  new_first[:, 237] = old_first[:, 223]
  new_first[:, 238:] = old_first[:, 224:]
  policy_state["actor.0.weight"] = new_first

  for key, value in actor_source.items():
    if key == "mlp.0.weight":
      continue

    if key == "distribution.std_param":
      policy_state["std"] = value
    elif key.startswith("mlp."):
      policy_state["actor." + key.removeprefix("mlp.")] = value
    elif key.startswith("history_encoder."):
      policy_state[key] = value

  for key, value in critic_source.items():
    if key.startswith("mlp."):
      policy_state["critic." + key.removeprefix("mlp.")] = value

  runner.alg.policy.load_state_dict(policy_state)

  old_norm = checkpoint["obs_norm_state_dict"]
  new_norm = runner.obs_normalizer.state_dict()
  for key in ("_mean", "_var", "_std"):
    old_value = old_norm[key]
    new_value = new_norm[key]
    if old_value.shape != (1, 1154) or new_value.shape != (1, 1168):
      raise ValueError("Unexpected H2 warm-start normalizer dimensions")

    new_value[:, :221] = old_value[:, :221]
    new_value[:, 221:237] = 0.0 if key == "_mean" else 1.0
    new_value[:, 237] = old_value[:, 223]
    new_value[:, 238:] = old_value[:, 224:]

  new_norm["count"] = old_norm["count"]
  runner.obs_normalizer.load_state_dict(new_norm)
  runner.privileged_obs_normalizer.load_state_dict(
    checkpoint["privileged_obs_norm_state_dict"]
  )
  print(f"[INFO] Warm-started MLP latent Tracker from: {checkpoint_path}")


def run_train(task_id: str, cfg: TrainConfig, log_dir: Path) -> None:
  cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
  if cuda_visible == "":
    device = "cpu"
    seed = cfg.agent.seed
    rank = 0
  else:
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    # Set EGL device to match the CUDA device.
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(local_rank)
    device = f"cuda:{local_rank}"
    # Set seed to have diversity in different processes.
    seed = cfg.agent.seed + local_rank

  configure_torch_backends()

  cfg.agent.seed = seed
  cfg.env.seed = seed

  print(f"[INFO] Training with: device={device}, seed={seed}, rank={rank}")

  # Check if this is a tracking task by checking for motion command.
  is_tracking_task = "motion" in cfg.env.commands and isinstance(
    cfg.env.commands["motion"], MotionCommandCfg
  )

  if is_tracking_task:
    if not cfg.motion_file:
      raise ValueError("For tracking tasks, --motion-file must be set ...")
    motion_path = Path(cfg.motion_file).expanduser().resolve()
    if not motion_path.exists():
      raise FileNotFoundError(f"Motion file not found: {motion_path}")
    motion_cmd = cfg.env.commands["motion"]
    assert isinstance(motion_cmd, MotionCommandCfg)
    motion_cmd.motion_file = str(motion_path)
    print(f"[INFO] Using motion file: {motion_cmd.motion_file}")

    # Check if motion_file is already set (e.g., via CLI --env.commands.motion.motion-file).
    if motion_cmd.motion_file and Path(motion_cmd.motion_file).exists():
      print(f"[INFO] Using local motion file: {motion_cmd.motion_file}")

  if task_id in _H2_MLP_TASKS:
    motion_cmd = cfg.env.commands["motion"]
    assert isinstance(motion_cmd, GmtMotionCommandCfg)
    if cfg.motion_file is not None:
      motion_path = Path(cfg.motion_file).expanduser().resolve()
      if not motion_path.is_file():
        raise FileNotFoundError(f"Missing GMT motion file: {motion_path}")

      if motion_path != Path(motion_cmd.motion_npz).resolve():
        motion_cmd.motion_npz = str(motion_path)
        motion_cmd.reference_dynamics_cache = ""

  log_root_path = log_dir.parent  # Go up from specific run dir to experiment dir.
  resume_path: Path | None = None
  if cfg.agent.resume:
    resume_path = get_checkpoint_path(
      log_root_path, cfg.agent.load_run, cfg.agent.load_checkpoint
    )

  if task_id in _H2_CONTACT_ADAPT_TASKS and resume_path is not None:
    resume_payload = torch.load(resume_path, map_location="cpu", weights_only=False)
    resume_iteration = int(resume_payload["iter"]) + 1
    os.environ["GMT_CONTACT_ADAPT_RESUME_ITERATION"] = str(resume_iteration)
    del resume_payload
    print(
      "[INFO] ContactAdapt curriculum resumes at iteration "
      f"{resume_iteration}."
    )
  else:
    os.environ.pop("GMT_CONTACT_ADAPT_RESUME_ITERATION", None)


  # Enable NaN guard if requested.
  if cfg.enable_nan_guard:
    cfg.env.sim.nan_guard.enabled = True
    print(f"[INFO] NaN guard enabled, output dir: {cfg.env.sim.nan_guard.output_dir}")

  if rank == 0:
    print(f"[INFO] Logging experiment in directory: {log_dir}")

  env_cls = ManagerBasedRlEnv
  if task_id in _H2_LOOP_TASKS:
    env_cls = H2LoopTrackingEnv

  if task_id in _H2_MLP_TASKS:
    if cfg.estimator_checkpoint is None:
      raise ValueError("MLP latent tracking requires --estimator-checkpoint")

    checkpoint = Path(cfg.estimator_checkpoint).expanduser().resolve()
    if not checkpoint.is_file():
      raise FileNotFoundError(f"Missing MLP estimator checkpoint: {checkpoint}")

    cfg.env.observations["actor"].terms["mlp_latent_aux"].params[
      "checkpoint_path"
    ] = str(checkpoint)
    env_cls = H2MlpLatentTrackingEnv

  env = env_cls(
    cfg=cfg.env, device=device, render_mode="rgb_array" if cfg.video else None
  )
  if rank == 0 and task_id in _H2_CONTACT_ADAPT_TASKS:
    write_contact_adapt_manifests(task_id, cfg, env, log_dir, resume_path)

  # Only record videos on rank 0 to avoid multiple workers writing to the same files.
  if cfg.video and rank == 0:
    env = VideoRecorder(  # 写一个自己的包装器，用于motion tracking
      env,
      video_folder=Path(log_dir) / "videos" / "train",
      step_trigger=lambda step: step % cfg.video_interval == 0,
      video_length=cfg.video_length,
      disable_logger=True,
    )
    print("[INFO] Recording videos during training.")

  algorithm_cfg = cfg.agent.algorithm
  if getattr(algorithm_cfg, "multi_objective_gradient_projection", False):
    env = GmtObjectiveVecEnvWrapper(
      env,
      leg_terms=tuple(algorithm_cfg.multi_objective_leg_terms),
      nonleg_terms=tuple(algorithm_cfg.multi_objective_nonleg_terms),
      root_terms=(
        tuple(algorithm_cfg.multi_objective_root_terms)
        if algorithm_cfg.multi_objective_root_projection
        else ()
      ),
      clip_actions=cfg.agent.clip_actions,
    )
  elif task_id in _UNCLIPPED_GMT_TASKS:
    env = RslRlVecEnvWrapper(env, clip_actions=cfg.agent.clip_actions)
  elif "GMT" in task_id:
    env = GmtRslRlVecEnvWrapper(env, clip_actions=cfg.agent.clip_actions)
  else:
    env = RslRlVecEnvWrapper(env, clip_actions=cfg.agent.clip_actions) # 因为我要接上自己的rsl_rl，所以要重新写一个包装器

  agent_cfg = asdict(cfg.agent)
  env_cfg = asdict(cfg.env)

  runner_cls = load_runner_cls(task_id)
  if runner_cls is None:
    runner_cls = MjlabOnPolicyRunner   # 

  runner_kwargs = {}
  runner = runner_cls(env, agent_cfg, str(log_dir), device, **runner_kwargs)

  runner.add_git_repo_to_log(__file__)
  num_learning_iterations = cfg.agent.max_iterations
  if cfg.warm_start_checkpoint is not None:
    if task_id != _H2_MLP_LATENT_TASK:
      raise ValueError("Tracker warm start is only defined for the MLP latent task")

    if resume_path is not None:
      raise ValueError("Tracker warm start and PPO resume are mutually exclusive")

    warm_start_path = Path(cfg.warm_start_checkpoint).expanduser().resolve()
    if not warm_start_path.is_file():
      raise FileNotFoundError(f"Missing Tracker warm-start checkpoint: {warm_start_path}")

    _warm_start_h2_mlp_latent_tracker(runner, warm_start_path)

  if resume_path is not None:
    print(f"[INFO]: Loading model checkpoint from: {resume_path}")
    runner.load(
      str(resume_path),
      load_cfg={"optimizer": not cfg.reset_resume_optimizer},
    )
    if cfg.reset_resume_optimizer:
      print("[INFO] Resumed actor/critic with a fresh PPO optimizer.")
    else:
      optimizer_lrs = {
        float(group["lr"]) for group in runner.alg.optimizer.param_groups
      }
      print(
        "[INFO] Restored resumed adaptive learning rate: "
        f"internal={runner.alg.learning_rate:.3e}, "
        f"optimizer={sorted(optimizer_lrs)}."
      )

    if cfg.resume_action_std is not None:
      if cfg.resume_action_std <= 0.0:
        raise ValueError("resume_action_std must be positive")

      policy = runner.alg.get_policy()
      with torch.no_grad():
        if hasattr(policy, "std"):
          policy.std.fill_(cfg.resume_action_std)
        elif hasattr(policy, "log_std"):
          policy.log_std.fill_(math.log(cfg.resume_action_std))
        else:
          raise TypeError("Resumed policy has no trainable action std")

      print(
        "[INFO] Reset resumed policy action std to "
        f"{cfg.resume_action_std:.4f}."
      )

    if cfg.resume_learning_rate is not None:
      if cfg.resume_learning_rate <= 0.0:
        raise ValueError("resume_learning_rate must be positive")

      runner.alg.learning_rate = cfg.resume_learning_rate
      for param_group in runner.alg.optimizer.param_groups:
        param_group["lr"] = cfg.resume_learning_rate

      print(
        "[INFO] Reset resumed optimizer learning rate to "
        f"{cfg.resume_learning_rate:.3e}."
      )

    last_completed_iteration = runner.current_learning_iteration
    runner.current_learning_iteration = last_completed_iteration + 1
    num_learning_iterations = (
      cfg.agent.max_iterations - runner.current_learning_iteration
    )
    if num_learning_iterations <= 0:
      raise ValueError(
        f"Checkpoint already completed iteration {last_completed_iteration}, "
        f"which meets or exceeds max_iterations={cfg.agent.max_iterations}."
      )

    print(
      "[INFO] Resuming after completed iteration "
      f"{last_completed_iteration}; next={runner.current_learning_iteration}, "
      f"remaining={num_learning_iterations}, target={cfg.agent.max_iterations}."
    )

  # Only write config files from rank 0 to avoid race conditions.
  if rank == 0:
    dump_yaml(log_dir / "params" / "env.yaml", env_cfg)
    dump_yaml(log_dir / "params" / "agent.yaml", agent_cfg)

  runner.learn(
    num_learning_iterations=num_learning_iterations, init_at_random_ep_len=True
  )

  env.close()


def launch_training(task_id: str, args: TrainConfig | None = None):
  args = args or TrainConfig.from_task(task_id)

  # Create log directory once before launching workers.
  log_root_path = Path("logs") / "rsl_rl" / args.agent.experiment_name
  log_root_path.resolve()
  log_dir_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
  if args.agent.run_name:
    log_dir_name += f"_{args.agent.run_name}"
  log_dir = log_root_path / log_dir_name

  # Select GPUs based on CUDA_VISIBLE_DEVICES and user specification.
  selected_gpus, num_gpus = select_gpus(args.gpu_ids)

  # Set environment variables for all modes.
  if selected_gpus is None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
  else:
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, selected_gpus))
  os.environ["MUJOCO_GL"] = "egl"

  if num_gpus <= 1:
    # CPU or single GPU: run directly without torchrunx.
    run_train(task_id, args, log_dir)
  else:
    # Multi-GPU: use torchrunx.
    import torchrunx

    # torchrunx redirects stdout to logging.
    logging.basicConfig(level=logging.INFO)

    # Configure torchrunx logging directory.
    # Priority: 1) existing env var, 2) user flag, 3) default to {log_dir}/torchrunx.
    if "TORCHRUNX_LOG_DIR" not in os.environ:
      if args.torchrunx_log_dir is not None:
        # User specified a value via flag (could be "" to disable).
        os.environ["TORCHRUNX_LOG_DIR"] = args.torchrunx_log_dir
      else:
        # Default: put logs in training directory.
        os.environ["TORCHRUNX_LOG_DIR"] = str(log_dir / "torchrunx")

    print(f"[INFO] Launching training with {num_gpus} GPUs", flush=True)
    torchrunx.Launcher(
      hostnames=["localhost"],
      workers_per_host=num_gpus,
      backend=None,  # Let rsl_rl handle process group initialization.
      copy_env_vars=torchrunx.DEFAULT_ENV_VARS_FOR_COPY + ("MUJOCO*",),
    ).run(run_train, task_id, args, log_dir)


def main():
  # Parse first argument to choose the task.
  # Import tasks to populate the registry.
  import mjlab.tasks  # noqa: F401
  import src.tasks

  all_tasks = list_tasks()
  chosen_task, remaining_args = tyro.cli(
    tyro.extras.literal_type_from_choices(all_tasks),
    add_help=False,
    return_unknown_args=True,
    config=mjlab.TYRO_FLAGS,
  )

  args = tyro.cli(
    TrainConfig,
    args=remaining_args,
    default=TrainConfig.from_task(chosen_task),
    prog=sys.argv[0] + f" {chosen_task}",
    config=mjlab.TYRO_FLAGS,
  )
  del remaining_args

  launch_training(task_id=chosen_task, args=args)


if __name__ == "__main__":
  main()
