"""CPU runtime for metadata-described H2 TCN policies."""

from __future__ import annotations

import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort


_REPO_ROOT = Path(__file__).resolve().parents[2]
_MJLAB_ROOT = _REPO_ROOT / "rl_training" / "mjlab"
if str(_MJLAB_ROOT) not in sys.path:
  sys.path.insert(0, str(_MJLAB_ROOT))

from rsl_rl.utils.history_observation import GmtOnlineObservationAssembler  # noqa: E402


_H2_29_JOINT_NAMES = (
  "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
  "left_knee_joint", "left_ankle_roll_joint", "left_ankle_pitch_joint",
  "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
  "right_knee_joint", "right_ankle_roll_joint", "right_ankle_pitch_joint",
  "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
  "left_shoulder_pitch_joint", "left_shoulder_roll_joint",
  "left_shoulder_yaw_joint", "left_elbow_joint", "left_wrist_roll_joint",
  "left_wrist_pitch_joint", "left_wrist_yaw_joint",
  "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
  "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_roll_joint",
  "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)
_H2_31_JOINT_NAMES = (
  *_H2_29_JOINT_NAMES[:15],
  "head_pitch_joint", "head_yaw_joint",
  *_H2_29_JOINT_NAMES[15:],
)
_H2_29_ACTION_SCALE = (
    0.45, 0.45, 0.45, 0.45, 0.11875, 0.4125,
    0.45, 0.45, 0.45, 0.45, 0.11875, 0.4125,
    0.2, 0.2, 0.2,
    0.3375, 0.3375, 0.3375, 0.3375, 0.3375, 0.3125, 0.3125,
    0.3375, 0.3375, 0.3375, 0.3375, 0.3375, 0.3125, 0.3125,
)
_H2_ACTION_SCALE_BY_NAME = dict(zip(_H2_29_JOINT_NAMES, _H2_29_ACTION_SCALE))
_H2_ACTION_SCALE_BY_NAME.update({
  "head_pitch_joint": 0.25,
  "head_yaw_joint": 0.25,
})


@dataclass(frozen=True)
class JointTargets:
  """One policy result in the policy's joint order."""

  action: np.ndarray
  position: np.ndarray
  velocity: np.ndarray


def _csv_floats(metadata: Mapping[str, str], name: str) -> np.ndarray:
  try:
    values = np.asarray(
      [float(value) for value in metadata[name].split(",")], dtype=np.float32
    )
  except (KeyError, ValueError) as exc:
    raise ValueError(f"ONNX metadata is missing a valid {name}") from exc

  if not np.isfinite(values).all():
    raise ValueError(f"ONNX metadata {name} contains NaN or Inf")

  return values


class H2Tcn80000OnnxPolicy:
  """Own TCN history and reproduce the H2 position actuator contract."""

  def __init__(self, model: str | Path | None = None, threads: int = 1) -> None:
    if threads < 1:
      raise ValueError("threads must be positive")

    self.model_path = (
      Path(model) if model is not None else Path(__file__).with_name("policy.onnx")
    ).expanduser().resolve()
    if not self.model_path.is_file():
      raise FileNotFoundError(self.model_path)

    graph = onnx.load(str(self.model_path), load_external_data=False)
    self.metadata = {entry.key: entry.value for entry in graph.metadata_props}
    self.observations = GmtOnlineObservationAssembler(self.metadata)
    if self.observations.input_layout != "current_plus_term_major_history":
      raise ValueError("The supplied ONNX is not a TCN policy")

    self.action_dim = len(self.observations.joint_names)
    metadata_action_scale = _csv_floats(self.metadata, "action_scale")
    if metadata_action_scale.shape == ():
      metadata_action_scale = np.full(
        self.action_dim, metadata_action_scale.item(), dtype=np.float32
      )

    if metadata_action_scale.shape != (self.action_dim,):
      raise ValueError(
        f"TCN action_scale must be scalar or a {self.action_dim}-vector"
      )

    if self.observations.joint_names not in (
      _H2_29_JOINT_NAMES, _H2_31_JOINT_NAMES
    ):
      raise ValueError("The supplied policy does not use a supported H2 joint order")

    exact_action_scale = np.asarray(
      [_H2_ACTION_SCALE_BY_NAME[name] for name in self.observations.joint_names],
      dtype=np.float32,
    )

    if not np.allclose(metadata_action_scale, exact_action_scale, atol=5.1e-4):
      raise ValueError("The supplied policy has unexpected H2 action scales")

    # The generic exporter stores only three decimals. Use the exact values
    # from the checkpoint's action config for actuator-level parity.
    self.action_scale = exact_action_scale

    if self.metadata.get("action_position_target") != (
      "q_ref_current + action_scale * policy_action"
    ):
      raise ValueError("Unsupported TCN position-target contract")

    self.action_velocity_target = self.metadata.get("action_velocity_target")
    expected_velocity_target = (
      "zero" if self.observations.is_h2_real_obs_v1 else "qdot_ref_current"
    )
    if self.action_velocity_target != expected_velocity_target:
      raise ValueError("The supplied H2 policy has the wrong action contract")

    action_clip = self.metadata.get("action_clip")
    if action_clip is None:
      raise ValueError("ONNX metadata is missing the training action_clip contract")

    self.action_clip = None if action_clip == "none" else float(action_clip)
    if self.action_clip is not None and (
      not np.isfinite(self.action_clip) or self.action_clip <= 0.0
    ):
      raise ValueError("ONNX action_clip must be positive or 'none'")

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    self.session = ort.InferenceSession(
      str(self.model_path),
      sess_options=options,
      providers=["CPUExecutionProvider"],
    )
    self.input = self.session.get_inputs()[0]
    self.output = self.session.get_outputs()[0]
    if self.input.shape != [1, self.observations.input_size]:
      raise ValueError(
        f"ONNX input shape {self.input.shape} does not match its metadata contract"
      )

    if self.output.shape != [1, self.action_dim]:
      raise ValueError(
        f"TCN ONNX output must be [1, {self.action_dim}], got {self.output.shape}"
      )

    self.last_observation: np.ndarray | None = None

  @property
  def joint_names(self) -> tuple[str, ...]:
    return self.observations.joint_names

  @property
  def control_dt(self) -> float:
    return float(self.metadata["control_dt"])

  def infer(
    self, terms: Mapping[str, np.ndarray], *, reset: bool = False
  ) -> np.ndarray:
    """Assemble one observation and return the executed residual action."""
    observation = (
      self.observations.reset(terms) if reset else self.observations.step(terms)
    )
    self.last_observation = observation
    action = self.session.run(
      [self.output.name],
      {self.input.name: observation[np.newaxis, :]},
    )[0][0]
    if action.shape != (self.action_dim,) or not np.isfinite(action).all():
      raise RuntimeError("TCN inference returned an invalid action")

    if self.action_clip is not None:
      action = np.clip(action, -self.action_clip, self.action_clip)

    return action.astype(np.float32, copy=False)

  def joint_targets(
    self,
    action: np.ndarray,
    reference_joint_pos: np.ndarray,
    reference_joint_vel: np.ndarray,
    reference_joint_names: Sequence[str],
  ) -> JointTargets:
    """Convert the residual action to metadata-defined joint targets."""
    executed_action = np.asarray(action, dtype=np.float32)
    if (
      executed_action.shape != (self.action_dim,)
      or not np.isfinite(executed_action).all()
    ):
      raise ValueError(
        f"action must be a finite policy-order {self.action_dim}-vector"
      )

    q_ref = self.observations._policy_order(
      reference_joint_pos, reference_joint_names, "reference_joint_pos"
    )
    self.observations._policy_order(
      reference_joint_vel, reference_joint_names, "reference_joint_vel"
    )
    # Both supported H2 contracts use the built-in position actuator, whose
    # derivative term is -Kd*qdot. The reference velocity is not fed forward.
    return JointTargets(
      action=executed_action,
      position=q_ref + self.action_scale * executed_action,
      velocity=np.zeros(self.action_dim, dtype=np.float32),
    )
