"""Sharded, episode-aware storage for H2 estimator simulator samples."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .mdp.h2_estimator_contract import (
  h2_estimator_v1_metadata,
  h2_estimator_v2_metadata,
)
from .mdp.h2_estimator_data import H2EstimatorSnapshot


class H2EstimatorShardWriter:
  """Write immutable compressed shards and a reproducibility manifest."""

  def __init__(
    self,
    output_dir: Path,
    *,
    num_envs: int,
    run_metadata: dict[str, object],
    shard_samples: int = 250_000,
    include_reference: bool = False,
  ) -> None:
    if num_envs <= 0 or shard_samples <= 0:
      raise ValueError("Dataset dimensions must be positive")

    self.output_dir = output_dir.expanduser().resolve()
    self.output_dir.mkdir(parents=True, exist_ok=True)
    existing = list(self.output_dir.iterdir())
    if existing:
      raise FileExistsError(
        f"Refusing to overwrite non-empty dataset directory: {self.output_dir}"
      )

    self.num_envs = num_envs
    self.shard_samples = shard_samples
    self.run_metadata = run_metadata
    self.include_reference = include_reference
    self.episode_id = torch.full((num_envs,), -1, dtype=torch.int64)
    self.sample_in_episode = torch.zeros(num_envs, dtype=torch.int64)
    self._buffers: dict[str, list[np.ndarray]] = {
      name: []
      for name in (
        "frame",
        "target",
        "imu_quaternion_wxyz",
        "joint_position",
        "joint_velocity",
        "joint_torque_estimate",
        "normal_force_n",
        "tangential_speed_mps",
        "env_id",
        "episode_id",
        "sample_in_episode",
        "sim_step_counter",
        "substep_index",
        "clip_id",
        "clip_frame",
      )
    }
    if include_reference:
      self._buffers["reference"] = []

    self._buffered_samples = 0
    self._total_samples = 0
    self._shards: list[dict[str, object]] = []
    self._closed = False
    self._write_json(
      self.output_dir / "dataset_in_progress.json",
      {
        "status": "in_progress",
        "run_metadata": run_metadata,
      },
    )

  @staticmethod
  def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")

  @staticmethod
  def _cpu_numpy(value: torch.Tensor, dtype: np.dtype) -> np.ndarray:
    return value.detach().to(device="cpu").numpy().astype(dtype, copy=True)

  def on_reset(self, env_ids: torch.Tensor, sim_step_counter: int) -> None:
    del sim_step_counter
    ids = env_ids.detach().to(device="cpu", dtype=torch.int64)
    if ids.ndim != 1 or len(torch.unique(ids)) != len(ids):
      raise ValueError("Reset environment ids must be a unique vector")

    if torch.any(ids < 0) or torch.any(ids >= self.num_envs):
      raise ValueError(f"Reset environment ids are out of range: {ids.tolist()}")

    self.episode_id[ids] += 1
    self.sample_in_episode[ids] = 0

  def append(
    self,
    snapshot: H2EstimatorSnapshot,
    *,
    sim_step_counter: int,
    substep_index: int,
    clip_id: torch.Tensor,
    clip_frame: torch.Tensor,
    reference: torch.Tensor | None = None,
  ) -> None:
    if self._closed:
      raise RuntimeError("Cannot append to a closed estimator dataset")

    if torch.any(self.episode_id < 0):
      raise RuntimeError("Every environment must receive an initial reset marker")

    if snapshot.frame_with_torque.shape != (self.num_envs, 126):
      raise ValueError(
        "Estimator frame shape differs from the frozen full-input schema"
      )

    if snapshot.target.shape != (self.num_envs, 7):
      raise ValueError("Estimator target shape differs from the frozen schema")

    if self.include_reference:
      if reference is None or reference.shape != (self.num_envs, 125):
        raise ValueError("Estimator v2 requires a [num_envs,125] reference")

      if not torch.isfinite(reference).all():
        raise ValueError("Estimator v2 reference contains non-finite values")
    elif reference is not None:
      raise ValueError("Estimator v1 writer does not accept a reference")

    sidecar_shapes = {
      "imu_quaternion_wxyz": (self.num_envs, 4),
      "joint_position": (self.num_envs, 29),
      "joint_velocity": (self.num_envs, 29),
      "joint_torque_estimate": (self.num_envs, 29),
    }
    for name, expected in sidecar_shapes.items():
      value = getattr(snapshot, name)
      if value.shape != expected or not torch.isfinite(value).all():
        raise ValueError(
          f"Estimator sidecar {name} must be finite with shape {expected}"
        )

    for name, value in (("clip_id", clip_id), ("clip_frame", clip_frame)):
      if value.shape != (self.num_envs,):
        raise ValueError(
          f"{name} must have shape ({self.num_envs},), got {value.shape}"
        )

    env_id = np.arange(self.num_envs, dtype=np.int32)
    count = self.num_envs
    self._buffers["frame"].append(
      self._cpu_numpy(snapshot.frame_with_torque, np.float32)
    )
    self._buffers["target"].append(
      self._cpu_numpy(snapshot.target, np.float32)
    )
    if reference is not None:
      self._buffers["reference"].append(self._cpu_numpy(reference, np.float32))

    self._buffers["imu_quaternion_wxyz"].append(
      self._cpu_numpy(snapshot.imu_quaternion_wxyz, np.float32)
    )
    self._buffers["joint_position"].append(
      self._cpu_numpy(snapshot.joint_position, np.float32)
    )
    self._buffers["joint_velocity"].append(
      self._cpu_numpy(snapshot.joint_velocity, np.float32)
    )
    self._buffers["joint_torque_estimate"].append(
      self._cpu_numpy(snapshot.joint_torque_estimate, np.float32)
    )
    self._buffers["normal_force_n"].append(
      self._cpu_numpy(snapshot.normal_force_n, np.float32)
    )
    self._buffers["tangential_speed_mps"].append(
      self._cpu_numpy(snapshot.tangential_speed_mps, np.float32)
    )
    self._buffers["env_id"].append(env_id)
    self._buffers["episode_id"].append(
      self.episode_id.numpy().astype(np.int64, copy=True)
    )
    self._buffers["sample_in_episode"].append(
      self.sample_in_episode.numpy().astype(np.int64, copy=True)
    )
    self._buffers["sim_step_counter"].append(
      np.full(count, sim_step_counter, dtype=np.int64)
    )
    self._buffers["substep_index"].append(
      np.full(count, substep_index, dtype=np.int8)
    )
    self._buffers["clip_id"].append(self._cpu_numpy(clip_id, np.int32))
    self._buffers["clip_frame"].append(self._cpu_numpy(clip_frame, np.int32))
    self.sample_in_episode += 1
    self._buffered_samples += count
    self._total_samples += count
    if self._buffered_samples >= self.shard_samples:
      self._flush()

  def _flush(self) -> None:
    if self._buffered_samples == 0:
      return

    arrays = {
      name: np.concatenate(chunks, axis=0)
      for name, chunks in self._buffers.items()
    }
    shard_name = f"samples_{len(self._shards):05d}.npz"
    shard_path = self.output_dir / shard_name
    np.savez_compressed(shard_path, **arrays)
    digest = hashlib.sha256(shard_path.read_bytes()).hexdigest()
    self._shards.append(
      {
        "file": shard_name,
        "samples": int(arrays["frame"].shape[0]),
        "sha256": digest,
      }
    )
    for chunks in self._buffers.values():
      chunks.clear()

    self._buffered_samples = 0

  def close(self) -> Path:
    if self._closed:
      raise RuntimeError("Estimator dataset writer was already closed")

    self._flush()
    manifest = {
      "status": "complete",
      "schema": (
        h2_estimator_v2_metadata(include_torque=True)
        if self.include_reference
        else h2_estimator_v1_metadata(include_torque=True)
      ),
      "run_metadata": self.run_metadata,
      "storage": {
        "format": "numpy_npz_compressed_shards",
        "full_frame_key": "frame",
        "target_key": "target",
        "reference_key": "reference" if self.include_reference else None,
        "deployable_baseline_sidecars": [
          "imu_quaternion_wxyz",
          "joint_position",
          "joint_velocity",
          "joint_torque_estimate",
        ],
        "no_torque_frame_derivation": "concatenate frame[:,0:67] and frame[:,96:126]",
        "sample_order": "callback_major_then_environment_index",
      },
      "num_envs": self.num_envs,
      "total_samples": self._total_samples,
      "shards": self._shards,
    }
    manifest_path = self.output_dir / "manifest.json"
    self._write_json(manifest_path, manifest)
    in_progress = self.output_dir / "dataset_in_progress.json"
    in_progress.unlink()
    self._closed = True
    return manifest_path
