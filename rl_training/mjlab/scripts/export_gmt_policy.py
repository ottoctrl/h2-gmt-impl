#!/usr/bin/env python3
"""Export one GMT checkpoint as a self-describing deployment ONNX."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

import src.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends
from src.tasks.gmt.objective_vecenv import GmtRslRlVecEnvWrapper
from src.tasks.velocity.rl.runner import _onnx_policy_model
from rsl_rl.utils.history_observation import GmtOnlineObservationAssembler
from scripts.gmt_checkpoint_contract import validate_checkpoint


def deployment_contract(metadata: dict[str, str]) -> dict:
  """Interpret the realtime lookahead contract embedded in a GMT ONNX."""
  required = (
    "control_dt",
    "reference_max_lookahead_s",
    "realtime_max_reference_lookahead_s",
    "realtime_reference_lookahead_compliant",
  )
  missing = [key for key in required if key not in metadata]
  if missing:
    raise ValueError(f"ONNX is missing realtime deployment metadata: {missing}")

  control_dt = float(metadata["control_dt"])
  if control_dt <= 0.0:
    raise ValueError(f"Invalid ONNX control_dt metadata: {control_dt}")

  max_lookahead = float(metadata["reference_max_lookahead_s"])
  limit = float(metadata["realtime_max_reference_lookahead_s"])
  declared = metadata["realtime_reference_lookahead_compliant"]
  if declared not in ("true", "false"):
    raise ValueError(f"Invalid realtime compliance metadata: {declared}")

  compliant = max_lookahead <= limit
  if compliant != (declared == "true"):
    raise ValueError("ONNX realtime compliance metadata contradicts its lookahead values")

  return {
    "control_frequency_hz": 1.0 / control_dt,
    "motion_lookahead_s": max_lookahead,
    "motion_lookahead_limit_s": limit,
    "motion_lookahead_compliant": compliant,
  }


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("task")
  parser.add_argument("checkpoint", type=Path)
  parser.add_argument("output", type=Path)
  parser.add_argument("--gmt-version", default="auto")
  parser.add_argument("--device", default="cpu")
  parser.add_argument("--parity-samples", type=int, default=32)
  parser.add_argument("--parity-seed", type=int, default=42)
  parser.add_argument("--max-abs-error", type=float, default=1.0e-5)
  parser.add_argument("--future-frames", type=int, nargs="+")
  parser.add_argument("--report", type=Path)
  args = parser.parse_args()
  if args.parity_samples < 1 or args.max_abs_error <= 0.0:
    parser.error("--parity-samples and --max-abs-error must be positive")

  future_frames = (
    tuple(args.future_frames) if args.future_frames is not None else None
  )
  if future_frames is not None and (
    not future_frames or any(frame < 1 for frame in future_frames)
  ):
    parser.error("--future-frames must contain positive frame offsets")

  checkpoint = args.checkpoint.expanduser().resolve()
  validate_checkpoint(checkpoint, args.gmt_version)
  configure_torch_backends()

  env_cfg = load_env_cfg(args.task, play=True)
  if future_frames is not None:
    env_cfg.commands["motion"].future_frames = future_frames

  agent_cfg = load_rl_cfg(args.task)
  env_cfg.scene.num_envs = 1
  env_cfg.terminations = {}
  base_env = ManagerBasedRlEnv(cfg=env_cfg, device=args.device)
  if agent_cfg.clip_actions is None:
    env = RslRlVecEnvWrapper(base_env, clip_actions=None)
  else:
    env = GmtRslRlVecEnvWrapper(
      base_env,
      clip_actions=agent_cfg.clip_actions,
    )

  try:
    runner_cls = load_runner_cls(args.task) or MjlabOnPolicyRunner
    runner = runner_cls(env, asdict(agent_cfg), device=args.device)
    runner.load(str(checkpoint), load_optimizer=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    runner.export_policy_to_onnx(str(args.output.parent), args.output.name)

    rng = np.random.default_rng(args.parity_seed)
    observations = rng.standard_normal(
      (args.parity_samples, runner.alg.get_policy().num_actor_obs), dtype=np.float32
    )
    policy = runner.alg.get_policy().to("cpu").eval()
    normalizer = runner.obs_normalizer.to("cpu").eval()
    export_model = _onnx_policy_model(
      policy,
      normalizer,
      int(policy.num_actor_obs),
      env.unwrapped,
    ).eval()
    with torch.no_grad():
      torch_actions = export_model(torch.from_numpy(observations)).numpy()

    session = ort.InferenceSession(
      str(args.output), providers=["CPUExecutionProvider"]
    )
    input_name = session.get_inputs()[0].name
    onnx_actions = np.concatenate(
      [
        session.run(None, {input_name: observation[None]})[0]
        for observation in observations
      ]
    )
    max_abs_error = float(np.max(np.abs(torch_actions - onnx_actions)))
  finally:
    env.close()

  model = onnx.load(str(args.output))
  metadata = {entry.key: entry.value for entry in model.metadata_props}
  realtime_contract = deployment_contract(metadata)
  online_assembler = GmtOnlineObservationAssembler(metadata)
  onnx_input_shape = session.get_inputs()[0].shape
  if onnx_input_shape != [1, online_assembler.input_size]:
    raise ValueError(
      f"ONNX input shape {onnx_input_shape} contradicts online observation "
      f"contract {[1, online_assembler.input_size]}"
    )

  parity_passed = max_abs_error <= args.max_abs_error
  sim2sim_ready = parity_passed
  realtime_teleop_ready = (
    parity_passed and realtime_contract["motion_lookahead_compliant"]
  )
  report = {
    "checkpoint": str(checkpoint),
    "onnx": str(args.output.resolve()),
    "parity_samples": args.parity_samples,
    "parity_seed": args.parity_seed,
    "max_abs_error": max_abs_error,
    "max_abs_error_limit": args.max_abs_error,
    "passed": parity_passed,
    "sim2sim_ready": sim2sim_ready,
    "realtime_teleop_ready": realtime_teleop_ready,
    "deployable": realtime_teleop_ready,
    "deployment_contract": realtime_contract,
    "online_observation_contract": {
      "actor_input_layout": online_assembler.input_layout,
      "actor_observation_size": online_assembler.input_size,
      "history_length": online_assembler.history_length,
      "joint_count": len(online_assembler.joint_names),
      "joint_position_limits": f"finite_{len(online_assembler.joint_names)}dof",
      "command_dim": online_assembler.command_dim,
      "future_frames": list(online_assembler.future_frames),
      "rgmt_command_frame_offsets": list(
        online_assembler.rgmt_command_frame_offsets
      ),
    },
    "metadata": metadata,
  }
  if args.report is not None:
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")

  print(f"[export] {args.output.resolve()}")
  print(
    f"  parity: max_abs_error={max_abs_error:.9g} "
    f"limit={args.max_abs_error:.9g} samples={args.parity_samples}"
  )
  for key in (
    "policy_class",
    "actor_observation_size",
    "history_layout",
    "history_length",
    "history_current_obs_dim",
    "history_term_names",
    "history_term_dims",
    "control_dt",
    "reference_future_frames",
    "reference_lookahead_s",
    "reference_max_lookahead_s",
    "realtime_max_reference_lookahead_s",
    "realtime_reference_lookahead_compliant",
  ):
    if key in metadata:
      print(f"  {key}: {metadata[key]}")

  if sim2sim_ready and not realtime_teleop_ready:
    print(
      "  deployment: ready for sim2sim with a prerecorded reference; "
      "not realtime-teleop compliant because "
      f"motion lookahead {realtime_contract['motion_lookahead_s']:.3f}s exceeds "
      f"the realtime limit {realtime_contract['motion_lookahead_limit_s']:.3f}s"
    )

  return 0 if report["passed"] else 2


if __name__ == "__main__":
  raise SystemExit(main())
