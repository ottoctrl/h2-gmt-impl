"""Validate GMT policy checkpoints before allocating simulation resources."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import torch
import torch.nn as nn

from rsl_rl.modules.reference_attention_actor_critic import (
  DynamicsConditionedReferenceEncoder,
)
from rsl_rl.modules.rgmt_actor_critic import RgmtHistoryCommandEncoder
from rsl_rl.modules.temporal_conv_actor_critic import CausalTemporalHistoryEncoder
from scripts.play_gmt_track import resolve_gmt_version


HISTORY_OBS_DIM = 93
HISTORY_OBS_DIM_REWARD_V2_1 = 96
HISTORY_OBS_DIM_WITH_COMMAND = 213
HISTORY_LATENT_DIM = 128
REFERENCE_POSE_DIM = 29
REFERENCE_FRAME_COUNT = 4
REFERENCE_LATENT_DIM = 128
COMMAND_DYNAMICS_DIM = 4
ATTENTION_HEADS = 4
FORBIDDEN_CHECKPOINTS = {
  (
    "2026-09-07_22-14-58_direct2498_v24_physical_reference_landing_"
    "53500_to100k_seed42_attempt1",
    "model_55000.pt",
  ),
}
FLOW_REQUIRED_KEYS = {
  "mlp.obs_mean",
  "mlp.obs_std",
  "mlp.frame_encoder.0.weight",
  "mlp.history_encoder.layers.0.self_attn.in_proj_weight",
  "mlp.action_encoder.weight",
  "mlp.time_encoder.0.weight",
  "mlp.velocity_net.6.weight",
}
DIRECT_REQUIRED_KEYS = {
  "mlp.obs_mean",
  "mlp.obs_std",
  "mlp.frame_encoder.0.weight",
  "mlp.history_encoder.layers.0.self_attn.in_proj_weight",
  "mlp.action_head.6.weight",
}


def _prefixed_state_keys(module: nn.Module) -> set[str]:
  return {f"history_encoder.{key}" for key in module.state_dict()}


EXPECTED_ENCODER_KEYS = {
  "history_gru_v1": _prefixed_state_keys(
    nn.GRU(HISTORY_OBS_DIM, HISTORY_LATENT_DIM, batch_first=True)
  ),
  "history_tcn_v1": _prefixed_state_keys(
    CausalTemporalHistoryEncoder(
      input_dim=HISTORY_OBS_DIM,
      latent_dim=HISTORY_LATENT_DIM,
      kernel_size=3,
      dilations=(1, 2, 4),
    )
  ),
  "h2_real_obs_v1_official_mujoco_zero_vdes": _prefixed_state_keys(
    CausalTemporalHistoryEncoder(
      input_dim=HISTORY_OBS_DIM,
      latent_dim=HISTORY_LATENT_DIM,
      kernel_size=3,
      dilations=(1, 2, 4),
    )
  ),
  "history_tcn_v1_reward_v2_1": _prefixed_state_keys(
    CausalTemporalHistoryEncoder(
      input_dim=HISTORY_OBS_DIM_REWARD_V2_1,
      latent_dim=HISTORY_LATENT_DIM,
      kernel_size=3,
      dilations=(1, 2, 4),
    )
  ),
  "history_tcn_v1_reward_v2_2": _prefixed_state_keys(
    CausalTemporalHistoryEncoder(
      input_dim=HISTORY_OBS_DIM_REWARD_V2_1,
      latent_dim=HISTORY_LATENT_DIM,
      kernel_size=3,
      dilations=(1, 2, 4),
    )
  ),
  "history_tcn_v1_reward_v2_2_zero_vdes": _prefixed_state_keys(
    CausalTemporalHistoryEncoder(
      input_dim=HISTORY_OBS_DIM_REWARD_V2_1,
      latent_dim=HISTORY_LATENT_DIM,
      kernel_size=3,
      dilations=(1, 2, 4),
    )
  ),
  "history_tcn_v2": _prefixed_state_keys(
    CausalTemporalHistoryEncoder(
      input_dim=HISTORY_OBS_DIM_WITH_COMMAND,
      latent_dim=HISTORY_LATENT_DIM,
      kernel_size=3,
      dilations=(1, 2, 4),
    )
  ),
  "reference_attention_v1": _prefixed_state_keys(
    DynamicsConditionedReferenceEncoder(
      history_obs_dim=HISTORY_OBS_DIM,
      history_latent_dim=HISTORY_LATENT_DIM,
      reference_pose_dim=REFERENCE_POSE_DIM,
      reference_frame_count=REFERENCE_FRAME_COUNT,
      reference_latent_dim=REFERENCE_LATENT_DIM,
      command_dynamics_dim=COMMAND_DYNAMICS_DIM,
      attention_heads=ATTENTION_HEADS,
    )
  ),
  "rgmt_v1_reward_v2_2": _prefixed_state_keys(
    RgmtHistoryCommandEncoder(
      history_obs_dim=HISTORY_OBS_DIM_REWARD_V2_1,
      history_length=10,
      command_frame_dim=38,
      command_frame_count=21,
      latent_dim=HISTORY_LATENT_DIM,
      attention_heads=ATTENTION_HEADS,
    )
  ),
}
EXPECTED_ENCODER_KEYS[
  "rgmt_v1_reward_v2_2_clean200_zero_vdes"
] = EXPECTED_ENCODER_KEYS["rgmt_v1_reward_v2_2"]


def validate_actor_encoder(
  version: str, actor_state: Mapping[str, torch.Tensor]
) -> bool | None:
  """Return encoder completeness and reject partial history checkpoints."""
  if version == "flow_dagger_v1":
    missing = FLOW_REQUIRED_KEYS.difference(actor_state)
    if missing:
      raise ValueError(
        f"{version} checkpoint is missing flow parameters: {sorted(missing)}"
      )

    return True

  if version == "direct_dagger_v1":
    missing = DIRECT_REQUIRED_KEYS.difference(actor_state)
    if missing:
      raise ValueError(
        f"{version} checkpoint is missing direct parameters: {sorted(missing)}"
      )

    return True

  expected = EXPECTED_ENCODER_KEYS.get(version)
  if expected is None:
    return None

  present = {key for key in actor_state if key.startswith("history_encoder.")}
  missing = expected.difference(present)
  if missing:
    raise ValueError(
      f"{version} checkpoint is missing trained encoder parameters: {sorted(missing)}"
    )

  return True


def validate_checkpoint(checkpoint: Path, version_override: str = "auto") -> dict:
  """Load and validate one checkpoint under its inferred policy contract."""
  checkpoint = checkpoint.expanduser().resolve()
  if (checkpoint.parent.name, checkpoint.name) in FORBIDDEN_CHECKPOINTS:
    raise ValueError(f"Known contaminated GMT checkpoint is forbidden: {checkpoint}")

  version = resolve_gmt_version(checkpoint, version_override)
  payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
  for section_name, section in payload.items():
    if not isinstance(section, dict):
      continue

    for tensor_name, value in section.items():
      if (
        torch.is_tensor(value)
        and value.is_floating_point()
        and not torch.isfinite(value).all()
      ):
        raise ValueError(
          f"GMT checkpoint contains NaN/Inf: {section_name}.{tensor_name}"
        )

  actor_state = payload.get("actor_state_dict")
  if not isinstance(actor_state, dict):
    raise ValueError(f"GMT checkpoint has no actor_state_dict: {checkpoint}")

  complete = validate_actor_encoder(version, actor_state)
  return {
    "path": str(checkpoint),
    "version": version,
    "iteration": int(payload.get("iter", -1)),
    "history_encoder_complete": complete,
  }
