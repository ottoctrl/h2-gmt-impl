"""Online assembler for finite-history policy observations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np


HISTORY_LAYOUT = "term_major_oldest_to_newest"


def _metadata_integer(value: str) -> int:
  number = float(value)
  if not number.is_integer():
    raise ValueError(f"Expected integer-valued ONNX metadata, got {value}")

  return int(number)


class TermMajorHistoryAssembler:
  """Build one deployable actor observation with MJLab's history semantics."""

  def __init__(
    self,
    current_obs_dim: int,
    history_length: int,
    term_names: Sequence[str],
    term_dims: Sequence[int],
    dtype: np.dtype = np.dtype(np.float32),
  ) -> None:
    if current_obs_dim < 0 or history_length < 1:
      raise ValueError("current_obs_dim must be non-negative and history_length positive")

    if not term_names or len(term_names) != len(term_dims):
      raise ValueError("history term names and dimensions must be non-empty and aligned")

    if any(int(dim) < 1 for dim in term_dims):
      raise ValueError(f"history term dimensions must be positive: {term_dims}")

    self.current_obs_dim = int(current_obs_dim)
    self.history_length = int(history_length)
    self.term_names = tuple(str(name) for name in term_names)
    self.term_dims = tuple(int(dim) for dim in term_dims)
    self.dtype = np.dtype(dtype)
    self._history: tuple[np.ndarray, ...] | None = None

  @classmethod
  def from_onnx_metadata(
    cls, metadata: Mapping[str, str], dtype: np.dtype = np.dtype(np.float32)
  ) -> "TermMajorHistoryAssembler":
    """Construct from the metadata embedded by ``VelocityOnPolicyRunner``."""
    if metadata.get("history_layout") != HISTORY_LAYOUT:
      raise ValueError(f"Unsupported history layout: {metadata.get('history_layout')}")

    try:
      current_obs_dim = _metadata_integer(metadata["history_current_obs_dim"])
      history_length = _metadata_integer(metadata["history_length"])
      term_names = metadata["history_term_names"].split(",")
      term_dims = [
        _metadata_integer(value)
        for value in metadata["history_term_dims"].split(",")
      ]
    except (KeyError, ValueError) as exc:
      raise ValueError("Incomplete ONNX history metadata") from exc

    return cls(current_obs_dim, history_length, term_names, term_dims, dtype)

  @property
  def input_size(self) -> int:
    return self.current_obs_dim + self.history_length * sum(self.term_dims)

  @property
  def initialized(self) -> bool:
    return self._history is not None

  def _current(self, current_obs: np.ndarray) -> np.ndarray:
    current = np.asarray(current_obs, dtype=self.dtype)
    if current.shape != (self.current_obs_dim,):
      raise ValueError(
        f"Expected current observation shape {(self.current_obs_dim,)}, got {current.shape}"
      )

    if not np.isfinite(current).all():
      raise ValueError("Current observation contains NaN or Inf")

    return current

  def _terms(self, history_terms: Sequence[np.ndarray]) -> tuple[np.ndarray, ...]:
    if len(history_terms) != len(self.term_dims):
      raise ValueError(
        f"Expected {len(self.term_dims)} history terms, got {len(history_terms)}"
      )

    terms = tuple(np.asarray(term, dtype=self.dtype) for term in history_terms)
    for name, dim, term in zip(self.term_names, self.term_dims, terms, strict=True):
      if term.shape != (dim,):
        raise ValueError(f"Expected history term {name} shape {(dim,)}, got {term.shape}")

      if not np.isfinite(term).all():
        raise ValueError(f"History term {name} contains NaN or Inf")

    return terms

  def _pack(self, current: np.ndarray) -> np.ndarray:
    if self._history is None:
      raise RuntimeError("History is uninitialized; call reset() before step()")

    return np.concatenate((current, *(history.reshape(-1) for history in self._history)))

  def reset(
    self, current_obs: np.ndarray, history_terms: Sequence[np.ndarray]
  ) -> np.ndarray:
    """Backfill every history slot with the first post-reset observation."""
    current = self._current(current_obs)
    terms = self._terms(history_terms)
    self._history = tuple(
      np.repeat(term[np.newaxis, :], self.history_length, axis=0) for term in terms
    )
    return self._pack(current)

  def step(
    self, current_obs: np.ndarray, history_terms: Sequence[np.ndarray]
  ) -> np.ndarray:
    """Append one frame and return current + term-major oldest→newest history."""
    current = self._current(current_obs)
    terms = self._terms(history_terms)
    if self._history is None:
      raise RuntimeError("History is uninitialized; call reset() before step()")

    self._history = tuple(
      np.concatenate((history[1:], term[np.newaxis, :]), axis=0)
      for history, term in zip(self._history, terms, strict=True)
    )
    return self._pack(current)


class GmtOnlineObservationAssembler:
  """Build GMT actor inputs and commands from one self-describing ONNX contract."""

  _INPUT_LAYOUTS = {
    "current",
    "term_major_history",
    "current_plus_term_major_history",
    "current_plus_rgmt_context_plus_term_major_history",
  }

  def __init__(self, metadata: Mapping[str, str]) -> None:
    self.observation_schema_version = metadata.get("observation_schema_version", "")
    self.is_h2_real_obs_v1 = self.observation_schema_version in (
      "h2_real_obs_v1",
      "h2_real_obs_31_v1",
    )
    try:
      self.input_layout = metadata["actor_input_layout"]
      self.input_size = _metadata_integer(metadata["actor_observation_size"])
      self.current_term_names = tuple(
        metadata["actor_current_term_names"].split(",")
      )
      self.current_term_dims = tuple(
        _metadata_integer(value)
        for value in metadata["actor_current_term_dims"].split(",")
      )
      self.group_history_length = _metadata_integer(
        metadata["actor_group_history_length"]
      )
      self.joint_names = tuple(metadata["joint_names"].split(","))
      self.default_joint_pos = np.asarray(
        [float(value) for value in metadata["default_joint_pos"].split(",")],
        dtype=np.float32,
      )
      self.joint_position_lower = np.asarray(
        [float(value) for value in metadata["joint_position_lower"].split(",")],
        dtype=np.float32,
      )
      self.joint_position_upper = np.asarray(
        [float(value) for value in metadata["joint_position_upper"].split(",")],
        dtype=np.float32,
      )
      future_frames = metadata["reference_future_frames"].strip()
      self.future_frames = (
        tuple(
          _metadata_integer(value)
          for value in future_frames.split(",")
        )
        if future_frames
        else ()
      )
      self.command_dim = _metadata_integer(metadata["command_dim"])
    except (KeyError, ValueError) as exc:
      raise ValueError("Incomplete GMT online observation metadata") from exc

    self.joint_count = len(self.joint_names)

    if self.input_layout not in self._INPUT_LAYOUTS:
      raise ValueError(f"Unsupported GMT actor input layout: {self.input_layout}")

    if (
      not self.current_term_names
      or len(self.current_term_names) != len(self.current_term_dims)
    ):
      raise ValueError("GMT current observation terms are empty or misaligned")

    if (
      self.joint_count not in (29, 30, 31)
      or len(self.joint_names) != self.joint_count
      or len(set(self.joint_names)) != self.joint_count
    ):
      raise ValueError(
        "GMT online contract requires 29, 30, or 31 unique policy joints"
      )

    if self.default_joint_pos.shape != (self.joint_count,):
      raise ValueError(
        f"GMT default_joint_pos must contain {self.joint_count} values"
      )

    if (
      self.joint_position_lower.shape != (self.joint_count,)
      or self.joint_position_upper.shape != (self.joint_count,)
      or not np.isfinite(self.joint_position_lower).all()
      or not np.isfinite(self.joint_position_upper).all()
      or np.any(self.joint_position_lower >= self.joint_position_upper)
    ):
      raise ValueError(
        "GMT joint position limits must be finite ordered "
        f"{self.joint_count}-vectors"
      )

    if metadata.get("joint_position_encoding") != "offset_from_default_joint_pos":
      raise ValueError("Unsupported GMT joint position encoding")

    expected_joint_velocity_encoding = (
      "first_order_low_pass" if self.is_h2_real_obs_v1 else "raw_joint_velocity"
    )
    if metadata.get("joint_velocity_encoding") != expected_joint_velocity_encoding:
      raise ValueError("Unsupported GMT joint velocity encoding")

    self.joint_velocity_filter_cutoff_hz = 0.0
    self.joint_velocity_filter_sample_rate_hz = 0.0
    if self.is_h2_real_obs_v1:
      if metadata.get("joint_velocity_filter_type") != "first_order_low_pass_exact":
        raise ValueError("Unsupported H2 Real-Obs joint velocity filter")

      try:
        self.joint_velocity_filter_cutoff_hz = float(
          metadata["joint_velocity_filter_cutoff_hz"]
        )
        self.joint_velocity_filter_sample_rate_hz = float(
          metadata["joint_velocity_filter_sample_rate_hz"]
        )
      except (KeyError, ValueError) as exc:
        raise ValueError("Missing H2 Real-Obs joint velocity filter contract") from exc

      if (
        self.joint_velocity_filter_cutoff_hz <= 0.0
        or not np.isclose(self.joint_velocity_filter_sample_rate_hz, 50.0)
        or metadata.get("history_initialization") != "repeat_first_valid_frame"
        or metadata.get("estimator_aux_in_history") != "false"
      ):
        raise ValueError("Unsupported H2 Real-Obs filter/history contract")

    if metadata.get("last_action_encoding") not in (
      "executed_policy_action_after_clip_before_scale",
      "raw_policy_action",
      "full_actor_output",
      "reference_residual",
    ):
      raise ValueError("Unsupported GMT last action encoding")

    if self.is_h2_real_obs_v1:
      expected_command_layout = (
        "joint_position_offsets_current_then_future,"
        "root_linear_velocity_body_xy,root_angular_velocity_body,"
        "root_vertical_velocity_world_z,projected_gravity_body_xy,"
        "root_height_delta_from_motion_start"
      )
    else:
      expected_command_layout = (
        "joint_position_offsets_current_then_future,root_linear_velocity_xy,"
        "root_yaw_rate,root_height"
      )

    if metadata.get("command_layout") != expected_command_layout:
      raise ValueError("Unsupported GMT command layout")

    current_dim = sum(self.current_term_dims)
    self.rgmt_command_frame_count = 0
    self.rgmt_command_frame_offsets: tuple[int, ...] = ()
    self.rgmt_command_context_dim = 0
    if self.input_layout == "current_plus_rgmt_context_plus_term_major_history":
      try:
        frame_dim = _metadata_integer(metadata["rgmt_command_frame_dim"])
        self.rgmt_command_frame_count = _metadata_integer(
          metadata["rgmt_command_frame_count"]
        )
        self.rgmt_command_frame_offsets = tuple(
          _metadata_integer(value)
          for value in metadata["rgmt_command_frame_offsets"].split(",")
        )
      except (KeyError, ValueError) as exc:
        raise ValueError("Incomplete RGMT command context metadata") from exc

      expected_layout = (
        "root_linear_velocity_body,root_angular_velocity_body,"
        "projected_gravity_body,joint_position_offsets"
      )
      if metadata.get("rgmt_command_context_layout") != expected_layout:
        raise ValueError("Unsupported RGMT command context layout")

      expected_frame_dim = 9 + self.joint_count
      if frame_dim != expected_frame_dim:
        raise ValueError(
          "RGMT command frame must contain "
          f"{expected_frame_dim} values, got {frame_dim}"
        )

      half_window = self.rgmt_command_frame_count // 2
      expected_offsets = tuple(range(-half_window, half_window + 1))
      if self.rgmt_command_frame_offsets != expected_offsets:
        raise ValueError(
          "RGMT command frame offsets must be one symmetric contiguous window"
        )

      self.rgmt_command_context_dim = frame_dim * self.rgmt_command_frame_count

    if self.input_layout == "current":
      self._history = None
      self.history_length = 1
      expected_size = current_dim
    elif self.input_layout == "term_major_history":
      self._history = TermMajorHistoryAssembler(
        0,
        self.group_history_length,
        self.current_term_names,
        self.current_term_dims,
      )
      self.history_length = self.group_history_length
      expected_size = self._history.input_size
    else:
      self._history = TermMajorHistoryAssembler.from_onnx_metadata(metadata)
      self.history_length = self._history.history_length
      expected_size = self._history.input_size

    if expected_size != self.input_size:
      raise ValueError(
        f"GMT actor input size mismatch: metadata={self.input_size}, "
        f"assembled={expected_size}"
      )

  def _policy_order(
    self, values: np.ndarray, source_joint_names: Sequence[str], label: str
  ) -> np.ndarray:
    names = tuple(str(name) for name in source_joint_names)
    if (
      len(names) != self.joint_count
      or len(set(names)) != self.joint_count
      or set(names) != set(self.joint_names)
    ):
      raise ValueError(
        f"{label} joint names do not match the "
        f"{self.joint_count}-DoF policy contract"
      )

    array = np.asarray(values, dtype=np.float32)
    if array.shape != (self.joint_count,) or not np.isfinite(array).all():
      raise ValueError(
        f"{label} must be a finite {self.joint_count}-vector"
      )

    source_index = {name: index for index, name in enumerate(names)}
    return array[[source_index[name] for name in self.joint_names]]

  def _policy_order_frames(
    self, values: np.ndarray, source_joint_names: Sequence[str], label: str
  ) -> np.ndarray:
    names = tuple(str(name) for name in source_joint_names)
    if (
      len(names) != self.joint_count
      or len(set(names)) != self.joint_count
      or set(names) != set(self.joint_names)
    ):
      raise ValueError(
        f"{label} joint names do not match the "
        f"{self.joint_count}-DoF policy contract"
      )

    array = np.asarray(values, dtype=np.float32)
    expected_shape = (self.rgmt_command_frame_count, self.joint_count)
    if array.shape != expected_shape or not np.isfinite(array).all():
      raise ValueError(f"{label} must have finite shape {expected_shape}")

    source_index = {name: index for index, name in enumerate(names)}
    return array[:, [source_index[name] for name in self.joint_names]]

  def command(
    self,
    current_joint_pos: np.ndarray,
    future_joint_pos: Sequence[np.ndarray],
    root_linear_velocity_xy: np.ndarray,
    root_yaw_rate: float,
    root_height: float,
    reference_joint_names: Sequence[str],
    *,
    root_angular_velocity_body: np.ndarray | None = None,
    root_vertical_velocity: float | None = None,
    reference_projected_gravity_xy: np.ndarray | None = None,
    root_height_delta: float | None = None,
  ) -> np.ndarray:
    """Pack the live reference stream exactly as GmtMotionCommand does."""
    if len(future_joint_pos) != len(self.future_frames):
      raise ValueError(
        f"Expected {len(self.future_frames)} future poses, got {len(future_joint_pos)}"
      )

    poses = [current_joint_pos, *future_joint_pos]
    offsets = [
      self._policy_order(pose, reference_joint_names, "reference")
      - self.default_joint_pos
      for pose in poses
    ]
    lin_xy = np.asarray(root_linear_velocity_xy, dtype=np.float32)
    if lin_xy.shape != (2,) or not np.isfinite(lin_xy).all():
      raise ValueError("root_linear_velocity_xy must be a finite 2-vector")

    if self.is_h2_real_obs_v1:
      angular_velocity = np.asarray(
        root_angular_velocity_body, dtype=np.float32
      )
      gravity_xy = np.asarray(
        reference_projected_gravity_xy, dtype=np.float32
      )
      if angular_velocity.shape != (3,) or not np.isfinite(angular_velocity).all():
        raise ValueError("root_angular_velocity_body must be a finite 3-vector")

      if gravity_xy.shape != (2,) or not np.isfinite(gravity_xy).all():
        raise ValueError(
          "reference_projected_gravity_xy must be a finite 2-vector"
        )

      real_obs_scalars = np.asarray(
        (root_vertical_velocity, root_height_delta), dtype=np.float32
      )
      if not np.isfinite(real_obs_scalars).all():
        raise ValueError("Real-Obs reference scalars contain NaN or Inf")

      dynamics = np.concatenate(
        (
          lin_xy,
          angular_velocity,
          real_obs_scalars[:1],
          gravity_xy,
          real_obs_scalars[1:],
        )
      )
    else:
      dynamics = np.asarray(
        [lin_xy[0], lin_xy[1], root_yaw_rate, root_height], dtype=np.float32
      )

    if not np.isfinite(dynamics).all():
      raise ValueError("GMT root command contains NaN or Inf")

    command = np.concatenate((*offsets, dynamics))
    if command.shape != (self.command_dim,):
      raise ValueError(
        f"GMT command size mismatch: expected={self.command_dim}, got={command.size}"
      )

    return command

  def rgmt_command_context(
    self,
    root_linear_velocity_body: np.ndarray,
    root_angular_velocity_body: np.ndarray,
    projected_gravity_body: np.ndarray,
    reference_joint_pos: np.ndarray,
    reference_joint_names: Sequence[str],
  ) -> np.ndarray:
    """Pack the RGMT reference window in frame-major chronological order."""
    if not self.rgmt_command_frame_count:
      raise ValueError("This policy does not declare an RGMT command context")

    frame_count = self.rgmt_command_frame_count
    vectors = {
      "root_linear_velocity_body": np.asarray(
        root_linear_velocity_body, dtype=np.float32
      ),
      "root_angular_velocity_body": np.asarray(
        root_angular_velocity_body, dtype=np.float32
      ),
      "projected_gravity_body": np.asarray(
        projected_gravity_body, dtype=np.float32
      ),
    }
    for name, value in vectors.items():
      if value.shape != (frame_count, 3) or not np.isfinite(value).all():
        raise ValueError(f"{name} must have finite shape {(frame_count, 3)}")

    q_ref = self._policy_order_frames(
      reference_joint_pos, reference_joint_names, "reference_joint_pos"
    )
    frames = np.concatenate(
      (
        vectors["root_linear_velocity_body"],
        vectors["root_angular_velocity_body"],
        vectors["projected_gravity_body"],
        q_ref - self.default_joint_pos[np.newaxis, :],
      ),
      axis=1,
    )
    context = frames.reshape(-1)
    if context.shape != (self.rgmt_command_context_dim,):
      raise ValueError(
        "RGMT command context size mismatch: "
        f"expected={self.rgmt_command_context_dim}, got={context.size}"
      )

    return context

  @staticmethod
  def inekf_aux(
    linear_velocity_body: np.ndarray,
    relative_yaw_error: float,
    estimator_valid: bool,
  ) -> np.ndarray:
    """Build the six-dimensional optional inEKF block."""
    if not estimator_valid:
      return np.asarray((0.0, 0.0, 0.0, 0.0, 1.0, 0.0), dtype=np.float32)

    velocity = np.asarray(linear_velocity_body, dtype=np.float32)
    yaw_error = float(relative_yaw_error)
    if velocity.shape != (3,) or not np.isfinite(velocity).all():
      raise ValueError("inEKF body velocity must be a finite 3-vector")

    if not np.isfinite(yaw_error):
      raise ValueError("inEKF relative yaw error must be finite")

    return np.concatenate(
      (
        velocity,
        np.asarray(
          (np.sin(yaw_error), np.cos(yaw_error), 1.0),
          dtype=np.float32,
        ),
      )
    )

  @staticmethod
  def tracking_errors(
    root_position_xy_world: np.ndarray,
    reference_root_position_xy_world: np.ndarray,
    reference_yaw: float,
    measured_heading: float,
    root_height: float,
    reference_root_height: float,
    root_height_anchor: float,
    reference_root_height_delta: float,
    measured_projected_gravity_xy: np.ndarray,
    reference_projected_gravity_xy: np.ndarray,
  ) -> np.ndarray:
    """Build the v2.1/v2.2 eight-dimensional closed-loop error term."""
    root_xy = np.asarray(root_position_xy_world, dtype=np.float32)
    reference_xy = np.asarray(reference_root_position_xy_world, dtype=np.float32)
    gravity_xy = np.asarray(measured_projected_gravity_xy, dtype=np.float32)
    reference_gravity_xy = np.asarray(
      reference_projected_gravity_xy, dtype=np.float32
    )
    vectors = (root_xy, reference_xy, gravity_xy, reference_gravity_xy)
    if any(value.shape != (2,) or not np.isfinite(value).all() for value in vectors):
      raise ValueError("Tracking-error XY inputs must be finite 2-vectors")

    scalars = np.asarray(
      (
        reference_yaw,
        measured_heading,
        root_height,
        reference_root_height,
        root_height_anchor,
        reference_root_height_delta,
      ),
      dtype=np.float32,
    )
    if not np.isfinite(scalars).all():
      raise ValueError("Tracking-error scalar inputs contain NaN or Inf")

    delta_world = root_xy - reference_xy
    cosine = np.cos(reference_yaw)
    sine = np.sin(reference_yaw)
    delta_reference = np.asarray(
      (
        cosine * delta_world[0] + sine * delta_world[1],
        -sine * delta_world[0] + cosine * delta_world[1],
      ),
      dtype=np.float32,
    )
    heading_error = measured_heading - reference_yaw
    height_error = root_height - reference_root_height
    height_delta_error = (
      root_height - root_height_anchor - reference_root_height_delta
    )
    return np.concatenate(
      (
        delta_reference,
        np.asarray(
          (
            np.sin(heading_error),
            np.cos(heading_error),
            height_error,
            height_delta_error,
          ),
          dtype=np.float32,
        ),
        gravity_xy - reference_gravity_xy,
      )
    )

  @staticmethod
  def root_targets(
    reference_root_angular_velocity: np.ndarray,
    reference_root_height: float,
    reference_root_height_delta: float,
    reference_root_vertical_velocity: float,
    reference_projected_gravity_xy: np.ndarray,
    reference_foot_contacts: np.ndarray,
  ) -> np.ndarray:
    """Build the v2.1/v2.2 ten-dimensional root-dynamics target term."""
    values = np.concatenate(
      (
        np.asarray(reference_root_angular_velocity, dtype=np.float32),
        np.asarray(
          (
            reference_root_height,
            reference_root_height_delta,
            reference_root_vertical_velocity,
          ),
          dtype=np.float32,
        ),
        np.asarray(reference_projected_gravity_xy, dtype=np.float32),
        np.asarray(reference_foot_contacts, dtype=np.float32),
      )
    )
    if values.shape != (10,) or not np.isfinite(values).all():
      raise ValueError("Root-target inputs must form one finite 10-vector")

    return values

  def terms(
    self,
    base_angular_velocity: np.ndarray,
    projected_gravity: np.ndarray,
    command: np.ndarray,
    joint_pos: np.ndarray,
    joint_vel: np.ndarray,
    last_action: np.ndarray,
    sensor_joint_names: Sequence[str],
    *,
    base_linear_velocity: np.ndarray | None = None,
    tracking_errors: np.ndarray | None = None,
    root_targets: np.ndarray | None = None,
    rgmt_command_context: np.ndarray | None = None,
    inekf_aux: np.ndarray | None = None,
    response_error: np.ndarray | None = None,
    slow_integral: np.ndarray | None = None,
  ) -> dict[str, np.ndarray]:
    """Encode one robot/reference frame in policy term order."""
    q = self._policy_order(joint_pos, sensor_joint_names, "joint_pos")
    dq = self._policy_order(joint_vel, sensor_joint_names, "joint_vel")
    action = np.asarray(last_action, dtype=np.float32)
    if action.shape != (self.joint_count,) or not np.isfinite(action).all():
      raise ValueError(
        "last_action must be a finite policy-order "
        f"{self.joint_count}-vector"
      )

    values = {
      "base_ang_vel": np.asarray(base_angular_velocity, dtype=np.float32),
      "projected_gravity": np.asarray(projected_gravity, dtype=np.float32),
      "command": np.asarray(command, dtype=np.float32),
      "reference": np.asarray(command, dtype=np.float32),
      "joint_pos": q - self.default_joint_pos,
      "joint_vel": dq,
      "actions": action,
      "previous_action": action,
    }
    optional_values = {
      "base_lin_vel": base_linear_velocity,
      "tracking_errors": tracking_errors,
      "root_targets": root_targets,
      "rgmt_command_context": rgmt_command_context,
      "inekf_aux": inekf_aux,
      "response_error": response_error,
      "slow_integral": slow_integral,
    }
    values.update(
      {
        name: np.asarray(value, dtype=np.float32)
        for name, value in optional_values.items()
        if value is not None
      }
    )
    terms: dict[str, np.ndarray] = {}
    for name, dim in zip(
      self.current_term_names, self.current_term_dims, strict=True
    ):
      if name not in values:
        raise ValueError(f"Unsupported GMT observation term: {name}")

      value = values[name]
      if value.shape != (dim,) or not np.isfinite(value).all():
        raise ValueError(f"GMT observation term {name} must be a finite {dim}-vector")

      terms[name] = value

    if self.rgmt_command_context_dim:
      context = values.get("rgmt_command_context")
      if context is None:
        raise ValueError("RGMT policy requires rgmt_command_context")

      if context.shape != (self.rgmt_command_context_dim,) or not np.isfinite(context).all():
        raise ValueError(
          "rgmt_command_context must be a finite "
          f"{self.rgmt_command_context_dim}-vector"
        )

      terms["rgmt_command_context"] = context

    return terms

  def _assemble(self, terms: Mapping[str, np.ndarray], reset: bool) -> np.ndarray:
    ordered = tuple(terms[name] for name in self.current_term_names)
    current = np.concatenate(ordered).astype(np.float32, copy=False)
    if self.rgmt_command_context_dim:
      try:
        context = np.asarray(terms["rgmt_command_context"], dtype=np.float32)
      except KeyError as exc:
        raise ValueError("RGMT policy requires rgmt_command_context") from exc

      if context.shape != (self.rgmt_command_context_dim,) or not np.isfinite(context).all():
        raise ValueError(
          "rgmt_command_context must be a finite "
          f"{self.rgmt_command_context_dim}-vector"
        )

      current = np.concatenate((current, context))

    if self._history is None:
      return current

    if self.input_layout == "term_major_history":
      empty = np.empty(0, dtype=np.float32)
      return (
        self._history.reset(empty, ordered)
        if reset
        else self._history.step(empty, ordered)
      )

    history_terms = tuple(terms[name] for name in self._history.term_names)
    return (
      self._history.reset(current, history_terms)
      if reset
      else self._history.step(current, history_terms)
    )

  def reset(self, terms: Mapping[str, np.ndarray]) -> np.ndarray:
    """Reset history and backfill it from the first valid online frame."""
    return self._assemble(terms, reset=True)

  def step(self, terms: Mapping[str, np.ndarray]) -> np.ndarray:
    """Append one online frame after reset and return the policy actor input."""
    return self._assemble(terms, reset=False)
