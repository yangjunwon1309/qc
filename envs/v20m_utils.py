"""Action and observation adapters for the robomimic v2.0m experiment."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium.spaces import Box
from scipy.spatial.transform import Rotation


def array_content_sha256(array) -> str:
    value = np.asarray(array)
    digest = hashlib.sha256()
    digest.update(value.dtype.str.encode() + b"\0")
    digest.update(json.dumps(list(value.shape), separators=(",", ":")).encode() + b"\0")
    digest.update(memoryview(np.ascontiguousarray(value)).cast("B"))
    return digest.hexdigest()


def load_action_override(action_path, metadata_path, observations, dataset_id):
    """Load converted actions as a read-only memmap and verify QC row order."""
    metadata = json.loads(Path(metadata_path).read_text())
    actions = np.load(action_path, mmap_mode="r", allow_pickle=False)
    if actions.dtype != np.float32 or actions.ndim != 2 or actions.shape[1] != 10:
        raise ValueError("v2.0m normalized actions must be an N x 10 float32 array")
    if metadata.get("action_dim") != 10 or metadata.get("row_count") != len(observations):
        raise ValueError("v2.0m action metadata row count or action dimension mismatch")
    if metadata.get("dataset_id") != dataset_id:
        raise ValueError("v2.0m action dataset ID mismatch")
    if metadata.get("actions_normalized_sha256") != array_content_sha256(actions):
        raise ValueError("v2.0m normalized action content hash mismatch")
    if metadata.get("qc_observation_content_sha256") != array_content_sha256(observations):
        raise ValueError("v2.0m action row order differs from QC observations")
    if not np.all(np.isfinite(actions)) or np.max(np.abs(actions)) > 1.00001:
        raise ValueError("v2.0m normalized actions are non-finite or outside [-1,1]")
    return actions, metadata


def load_observation_override(observations_path, next_observations_path, metadata_path,
                             observations, next_observations, dataset_id):
    """Load row-aligned, reconstructed v2.0m observation memmaps and validate hashes."""
    metadata = json.loads(Path(metadata_path).read_text())
    current = np.load(observations_path, mmap_mode="r", allow_pickle=False)
    following = np.load(next_observations_path, mmap_mode="r", allow_pickle=False)
    expected_shape = tuple(np.asarray(observations).shape)
    if (current.dtype != np.float32 or following.dtype != np.float32
            or current.shape != expected_shape or following.shape != tuple(np.asarray(next_observations).shape)):
        raise ValueError("v2.0m observation overrides must be row-aligned float32 arrays")
    if metadata.get("schema_version") != "robomimic_v20m_relative_pose_v1":
        raise ValueError("unsupported v2.0m observation override schema")
    if metadata.get("dataset_id") != dataset_id or metadata.get("row_count") != len(observations):
        raise ValueError("v2.0m observation override dataset ID or row count mismatch")
    if metadata.get("input_observations_sha256") != array_content_sha256(observations):
        raise ValueError("v2.0m observation override source row order mismatch")
    if metadata.get("input_next_observations_sha256") != array_content_sha256(next_observations):
        raise ValueError("v2.0m next-observation override source row order mismatch")
    if metadata.get("observations_sha256") != array_content_sha256(current):
        raise ValueError("v2.0m observation override content hash mismatch")
    if metadata.get("next_observations_sha256") != array_content_sha256(following):
        raise ValueError("v2.0m next-observation override content hash mismatch")
    return current, following, metadata


def canonicalize_relative_pose(observations):
    """Rebuild hand-relative pose from the row's EEF and object world poses.

    Robosuite 1.5.1 uses an EEF-site position and an EEF-body xyzw quaternion.
    Rebuilding both relative fields from these stable world fields gives the
    offline and live paths the same convention and fixes quaternion signs.
    """
    value = np.array(observations, dtype=np.float32, copy=True)
    if value.shape[-1] < 23:
        raise ValueError("relative-pose reconstruction requires the 23D robomimic observation")
    eef_rotation = Rotation.from_quat(value[..., 3:7])
    object_rotation = Rotation.from_quat(value[..., 19:23])
    value[..., 9:12] = eef_rotation.inv().apply(value[..., 16:19] - value[..., 0:3])
    relative_rotation = eef_rotation.inv() * object_rotation
    relative_quaternion = relative_rotation.as_quat().astype(np.float32)
    flip = relative_quaternion[..., 3] < 0
    relative_quaternion[flip] *= -1.0
    value[..., 12:16] = relative_quaternion
    return value


def canonicalize_relative_pose_fields(fields):
    """Rebuild current and next-observation relative poses without changing rows."""
    result = dict(fields)
    for key in ("observations", "next_observations"):
        if key in result:
            result[key] = canonicalize_relative_pose(result[key])
    return result


def canonicalize_relative_quaternion(observations):
    """Return observations with the xyzw hand-relative quaternion in one hemisphere.

    Quaternion ``q`` and ``-q`` encode the same rotation, but an actor sees
    different input vectors. Dataset and live robosuite observations can pick
    opposite signs for the relative pose, so use w >= 0 consistently.
    """
    value = np.array(observations, dtype=np.float32, copy=True)
    if value.shape[-1] < 16:
        raise ValueError("relative-quaternion canonicalization requires obs[12:16]")
    quaternion = value[..., 12:16]
    flip = quaternion[..., 3] < 0
    quaternion[flip] *= -1.0
    return value


def canonicalize_relative_quaternion_fields(fields):
    """Canonicalize QC observations and next observations without changing rows."""
    result = dict(fields)
    for key in ("observations", "next_observations"):
        if key in result:
            result[key] = canonicalize_relative_quaternion(result[key])
    return result


def rot6d_to_matrix(value):
    """Decode the row-major first-two-rows representation used by v2.0m."""
    value = np.asarray(value, dtype=np.float64)
    first, second = value[:3], value[3:6]
    norm_first = np.linalg.norm(first)
    if norm_first < 1e-10:
        raise ValueError("degenerate first rotation-6D row")
    row0 = first / norm_first
    second = second - np.dot(row0, second) * row0
    norm_second = np.linalg.norm(second)
    if norm_second < 1e-10:
        raise ValueError("degenerate second rotation-6D row")
    row1 = second / norm_second
    row2 = np.cross(row0, row1)
    return np.stack((row0, row1, row2), axis=0)


class AbsoluteActionHistoryWrapper(gym.Wrapper):
    """Decode normalized absolute-pose actions and optionally stack two obs."""

    def __init__(self, env, metadata, *, two_frame_history: bool, canonicalize_relative_pose: bool = False):
        super().__init__(env)
        self.action_min = np.asarray(metadata["action_min"], dtype=np.float32)
        self.action_max = np.asarray(metadata["action_max"], dtype=np.float32)
        if self.action_min.shape != (10,) or self.action_max.shape != (10,):
            raise ValueError("v2.0m action bounds must each have dimension 10")
        self.two_frame_history = bool(two_frame_history)
        self.canonicalize_relative_pose = bool(canonicalize_relative_pose)
        self._previous_observation = None
        low = np.full(10, -1.0, dtype=np.float32)
        high = np.full(10, 1.0, dtype=np.float32)
        self.action_space = Box(low=low, high=high, dtype=np.float32)
        if self.two_frame_history:
            self.observation_space = Box(
                low=np.concatenate((env.observation_space.low, env.observation_space.low), axis=-1),
                high=np.concatenate((env.observation_space.high, env.observation_space.high), axis=-1),
                dtype=env.observation_space.dtype,
            )

    def _observation(self, current):
        current = np.asarray(current, dtype=np.float32)
        if self.canonicalize_relative_pose:
            current = canonicalize_relative_pose(current)
        if not self.two_frame_history:
            return current
        previous = current if self._previous_observation is None else self._previous_observation
        self._previous_observation = current.copy()
        return np.concatenate((previous, current), axis=-1)

    def _decode_action(self, normalized):
        action = np.clip(np.asarray(normalized, dtype=np.float32), -1.0, 1.0)
        action = (action + 1.0) * 0.5
        action = self.action_min + action * (self.action_max - self.action_min)
        rotvec = Rotation.from_matrix(rot6d_to_matrix(action[3:9])).as_rotvec().astype(np.float32)
        return np.concatenate((action[:3], rotvec, action[9:10])).astype(np.float32)

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        self._previous_observation = None
        return self._observation(observation), info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(self._decode_action(action))
        return self._observation(observation), reward, terminated, truncated, info


class ObservationHistoryWrapper(gym.Wrapper):
    """Optionally canonicalize live poses and stack [previous, current] observations."""

    def __init__(self, env, *, two_frame_history: bool, canonicalize_relative_pose: bool = False):
        super().__init__(env)
        self.two_frame_history = bool(two_frame_history)
        self.canonicalize_relative_pose = bool(canonicalize_relative_pose)
        self._previous_observation = None
        if self.two_frame_history:
            self.observation_space = Box(
                low=np.concatenate((env.observation_space.low, env.observation_space.low), axis=-1),
                high=np.concatenate((env.observation_space.high, env.observation_space.high), axis=-1),
                dtype=env.observation_space.dtype,
            )

    def _observation(self, current):
        current = np.asarray(current, dtype=np.float32)
        if self.canonicalize_relative_pose:
            current = canonicalize_relative_pose(current)
        if not self.two_frame_history:
            return current
        previous = current if self._previous_observation is None else self._previous_observation
        self._previous_observation = current.copy()
        return np.concatenate((previous, current), axis=-1)

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        self._previous_observation = None
        return self._observation(observation), info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        return self._observation(observation), reward, terminated, truncated, info
