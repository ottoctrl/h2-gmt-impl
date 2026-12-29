"""Clip-safe sequence loading for standalone H2 estimator training."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def _sha256(path: Path) -> str:
  return hashlib.sha256(path.read_bytes()).hexdigest()


class H2EstimatorDatasetStore:
  """Validated in-memory view of immutable estimator dataset shards."""

  def __init__(
    self, dataset_dir: Path, *, split_manifest: Path | None = None
  ) -> None:
    self.dataset_dir = dataset_dir.expanduser().resolve()
    self.manifest_path = self.dataset_dir / "manifest.json"
    self.split_path = (
      split_manifest.expanduser().resolve()
      if split_manifest is not None
      else self.dataset_dir / "split_manifest.json"
    )
    for path in (self.manifest_path, self.split_path):
      if not path.is_file():
        raise FileNotFoundError(f"Missing estimator dataset contract: {path}")

    self.manifest = json.loads(self.manifest_path.read_text())
    self.split_manifest = json.loads(self.split_path.read_text())
    if self.manifest.get("status") != "complete":
      raise ValueError("Estimator dataset is not marked complete")

    if self.split_manifest.get("schema_version") != "h2_estimator_split_v1":
      raise ValueError("Unexpected estimator split schema")

    if self.split_manifest.get("dataset_manifest_sha256") != _sha256(
      self.manifest_path
    ):
      raise ValueError("Estimator split belongs to a different dataset manifest")

    chunks: dict[str, list[np.ndarray]] = {}
    for shard in self.manifest["shards"]:
      shard_path = self.dataset_dir / shard["file"]
      if _sha256(shard_path) != shard["sha256"]:
        raise ValueError(f"Estimator shard hash mismatch: {shard_path}")

      with np.load(shard_path, allow_pickle=False) as payload:
        for name in payload.files:
          chunks.setdefault(name, []).append(payload[name])

    self.arrays = {
      name: np.concatenate(parts, axis=0) for name, parts in chunks.items()
    }
    count = int(self.manifest["total_samples"])
    if self.arrays["frame"].shape != (count, 126):
      raise ValueError("Estimator full frames have an unexpected shape")

    if self.arrays["target"].shape != (count, 7):
      raise ValueError("Estimator targets have an unexpected shape")

    self.input_schema_version = self.manifest["schema"]["schema_version"]
    if self.input_schema_version not in ("h2_estimator_v1", "h2_estimator_v2"):
      raise ValueError("Unexpected estimator dataset input schema")

    if self.input_schema_version == "h2_estimator_v2":
      if self.arrays.get("reference", np.empty((0, 0))).shape != (count, 125):
        raise ValueError("Estimator v2 references have an unexpected shape")

      if not np.isfinite(self.arrays["reference"]).all():
        raise ValueError("Estimator v2 references contain non-finite values")

  def frames(
    self, *, include_torque: bool, indices: np.ndarray | None = None
  ) -> np.ndarray:
    full = self.arrays["frame"] if indices is None else self.arrays["frame"][indices]
    base = full if include_torque else np.concatenate(
      (full[:, :67], full[:, 96:126]), axis=1
    )
    if self.input_schema_version == "h2_estimator_v2":
      reference = self.arrays["reference"]
      if indices is not None:
        reference = reference[indices]

      return np.concatenate((base, reference), axis=1)

    return base

  def clip_ids(self, split: str) -> tuple[int, ...]:
    if split == "all":
      return tuple(int(value) for value in np.unique(self.arrays["clip_id"]))

    try:
      values = self.split_manifest["splits"][split]["clip_ids"]
    except KeyError as error:
      raise ValueError(f"Unknown estimator split: {split}") from error

    return tuple(int(value) for value in values)

  def input_normalization(
    self, *, include_torque: bool
  ) -> tuple[torch.Tensor, torch.Tensor]:
    train_clips = self.clip_ids("train")
    mask = np.isin(self.arrays["clip_id"], train_clips)
    if not np.any(mask):
      raise ValueError("Estimator training split contains no samples")

    frame = self.frames(include_torque=include_torque)[mask].astype(np.float64)
    mean = np.mean(frame, axis=0)
    std = np.std(frame, axis=0)
    std[std < 1.0e-6] = 1.0
    return (
      torch.from_numpy(mean.astype(np.float32)),
      torch.from_numpy(std.astype(np.float32)),
    )

  def positive_weights(self, split: str = "train") -> tuple[list[float], list[float]]:
    mask = np.isin(self.arrays["clip_id"], self.clip_ids(split))
    target = self.arrays["target"][mask]
    if len(target) == 0:
      raise ValueError(f"Estimator {split} split contains no targets")

    def weights(labels: np.ndarray) -> list[float]:
      positive = np.sum(labels, axis=0)
      negative = len(labels) - positive
      return np.clip(negative / np.maximum(positive, 1.0), 0.25, 20.0).tolist()

    return weights(target[:, 3:5]), weights(target[:, 5:7])


class H2EstimatorWindowDataset(Dataset):
  """Causal windows that never cross environment or episode boundaries."""

  def __init__(
    self,
    store: H2EstimatorDatasetStore,
    *,
    split: str,
    include_torque: bool,
    history_length: int = 100,
    future_offset: int = 0,
  ) -> None:
    if history_length <= 0:
      raise ValueError("Estimator history length must be positive")

    if future_offset < 0:
      raise ValueError("Estimator future offset cannot be negative")

    self.frames = store.frames(include_torque=include_torque)
    self.targets = store.arrays["target"]
    arrays = store.arrays
    selected = np.isin(arrays["clip_id"], store.clip_ids(split))
    indices = np.flatnonzero(selected)
    order = np.lexsort(
      (
        arrays["sample_in_episode"][indices],
        arrays["episode_id"][indices],
        arrays["env_id"][indices],
      )
    )
    indices = indices[order]
    env_ids = arrays["env_id"][indices]
    episode_ids = arrays["episode_id"][indices]
    boundaries = np.flatnonzero(
      (env_ids[1:] != env_ids[:-1])
      | (episode_ids[1:] != episode_ids[:-1])
    ) + 1
    starts = np.concatenate(([0], boundaries))
    stops = np.concatenate((boundaries, [len(indices)]))
    self.sequences: list[np.ndarray] = []
    window_sequence: list[np.ndarray] = []
    window_end: list[np.ndarray] = []
    for start, stop in zip(starts, stops, strict=True):
      sequence = indices[start:stop]
      if len(sequence) == 0:
        continue

      sample_numbers = arrays["sample_in_episode"][sequence]
      if not np.array_equal(
        sample_numbers,
        np.arange(sample_numbers[0], sample_numbers[0] + len(sequence)),
      ):
        raise ValueError("Estimator episode contains a sample gap")

      if sample_numbers[0] != 0:
        raise ValueError("Estimator split contains a partial episode")

      if not np.all(arrays["clip_id"][sequence] == arrays["clip_id"][sequence[0]]):
        raise ValueError("Estimator episode changes clip without a reset")

      if len(sequence) < history_length:
        continue

      sequence_id = len(self.sequences)
      self.sequences.append(sequence)
      ends = np.arange(
        history_length - 1, len(sequence) - future_offset, dtype=np.int64
      )
      window_sequence.append(
        np.full(len(ends), sequence_id, dtype=np.int32)
      )
      window_end.append(ends)

    self.window_sequence = (
      np.concatenate(window_sequence)
      if window_sequence
      else np.empty((0,), dtype=np.int32)
    )
    self.window_end = (
      np.concatenate(window_end)
      if window_end
      else np.empty((0,), dtype=np.int64)
    )
    self.history_length = history_length
    self.future_offset = future_offset

  def __len__(self) -> int:
    return len(self.window_end)

  def __getitem__(
    self, index: int
  ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    sequence = self.sequences[int(self.window_sequence[index])]
    end = int(self.window_end[index])
    indices = sequence[end - self.history_length + 1 : end + 1]
    history = torch.from_numpy(self.frames[indices])
    target = torch.from_numpy(self.targets[indices[-1]])
    if self.future_offset:
      future = self.frames[sequence[end + self.future_offset], :67]
      current = self.frames[indices[-1], :67]
      response = torch.from_numpy(future - current)
      return history, target, response

    return history, target
