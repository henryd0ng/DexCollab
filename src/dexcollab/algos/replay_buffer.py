"""Fixed-horizon episodic replay with GoalEnv future hindsight relabeling."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


class HERReplayBuffer:
    """Sample transitions uniformly from complete, equal-length Shadow Hand episodes.

    A trajectory contains T actions and T+1 physical observations, ending with the
    terminal observation returned before reset. The native Shadow Hand tasks reach
    TimeLimit at T. Only true MDP terminations suppress SAC bootstrapping.
    """

    def __init__(self, capacity, horizon, obs_dim, goal_dim, action_dim, compute_reward, seed, k=4):
        if min(horizon, obs_dim, goal_dim, action_dim) < 1 or capacity < horizon:
            raise ValueError("Replay must hold at least one complete, nonempty episode")
        if k < 0 or not np.isfinite(k):
            raise ValueError("HER k must be finite and nonnegative")
        self.horizon = horizon
        self.max_episodes = capacity // horizon
        self.capacity = self.max_episodes * horizon
        self.compute_reward = compute_reward
        self._future_probability = k / (k + 1)
        self._rng = np.random.default_rng(seed)
        self._count = 0
        self._write = 0
        n = self.max_episodes
        self._observations = np.empty((n, horizon + 1, obs_dim), dtype=np.float32)
        # Keep native MuJoCo quaternion precision for evaluation of acos in the reward.
        self._achieved = np.empty((n, horizon + 1, goal_dim), dtype=np.float64)
        self._desired = np.empty((n, horizon, goal_dim), dtype=np.float64)
        self._actions = np.empty((n, horizon, action_dim), dtype=np.float32)
        self._terminated = np.empty((n, horizon), dtype=np.bool_)

    def __len__(self):
        return self._count * self.horizon

    def _storage(self):
        return {
            "observations": self._observations,
            "achieved": self._achieved,
            "desired": self._desired,
            "actions": self._actions,
            "terminated": self._terminated,
        }

    def save(self, path):
        """Atomically save initialized slots, their physical order, and the next RNG state."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        metadata = {
            "version": 1,
            "capacity": self.capacity,
            "horizon": self.horizon,
            "future_probability": self._future_probability,
            "count": self._count,
            "write": self._write,
            "rng": self._rng.bit_generator.state,
        }
        arrays = {name: array[: self._count] for name, array in self._storage().items()}
        with TemporaryDirectory(dir=path.parent, prefix=f".{path.name}.") as staging:
            temporary_path = Path(staging) / "replay.npz"
            with temporary_path.open("wb") as stream:
                np.savez(stream, metadata=json.dumps(metadata), **arrays)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary_path, path)

    def load(self, path):
        """Restore into a matching buffer, validating the archive before replacing live slots."""
        storage = self._storage()
        with np.load(path, allow_pickle=False) as archive:
            metadata = json.loads(archive["metadata"].item())
            expected = {
                "version": 1,
                "capacity": self.capacity,
                "horizon": self.horizon,
                "future_probability": self._future_probability,
            }
            if any(metadata.get(key) != value for key, value in expected.items()):
                raise ValueError("Checkpoint configuration differs from initialized HER buffer")
            count, write = metadata["count"], metadata["write"]
            if (
                type(count) is not int
                or type(write) is not int
                or not 0 <= count <= self.max_episodes
                or not 0 <= write < self.max_episodes
                or (count < self.max_episodes and write != count)
            ):
                raise ValueError("Invalid checkpoint ring indexes")
            rng = np.random.default_rng(0)
            rng.bit_generator.state = metadata["rng"]
            arrays = {key: archive[key] for key in storage}
        for key, array in arrays.items():
            if array.shape != (count, *storage[key].shape[1:]) or array.dtype != storage[key].dtype:
                raise ValueError(f"Invalid checkpoint shape or dtype for {key}")
        if np.any(arrays["terminated"][:, :-1]):
            raise ValueError("Invalid termination inside a saved fixed-horizon episode")
        for key, target in storage.items():
            target[:count] = arrays[key]
        self._count, self._write, self._rng = count, write, rng

    def add_episodes(self, observations, achieved_goals, desired_goals, actions, terminated):
        """Append an env-major batch of complete episodes, evicting the oldest."""
        observations = np.asarray(observations, dtype=self._observations.dtype)
        achieved_goals = np.asarray(achieved_goals, dtype=self._achieved.dtype)
        desired_goals = np.asarray(desired_goals, dtype=self._desired.dtype)
        actions = np.asarray(actions, dtype=self._actions.dtype)
        terminated = np.asarray(terminated)
        if terminated.ndim == 3 and terminated.shape[-1] == 1:
            terminated = terminated[..., 0]
        if observations.ndim != 3:
            raise ValueError("Expected observations shaped (episodes, horizon + 1, obs_dim)")
        n = len(observations)
        storage_batch = (
            (self._observations, observations),
            (self._achieved, achieved_goals),
            (self._desired, desired_goals),
            (self._actions, actions),
            (self._terminated, terminated),
        )
        for storage, source in storage_batch:
            if source.shape != (n, *storage.shape[1:]):
                raise ValueError(
                    f"Unexpected episode array shape {source.shape} for {storage.shape[1:]}"
                )
        if not np.all((terminated == 0) | (terminated == 1)) or np.any(terminated[:, :-1]):
            raise ValueError("Fixed-horizon episodes may only terminate at their last transition")
        # For oversized insertions only the last capacity transitions survive the write.
        keep = min(n, self.max_episodes)
        slots = (self._write + np.arange(n - keep, n)) % self.max_episodes
        for storage, source in storage_batch:
            storage[slots] = source[n - keep :]
        self._write = (self._write + n) % self.max_episodes
        self._count = min(self.max_episodes, self._count + n)

    def sample(self, batch_size):
        if self._count == 0 or batch_size <= 0:
            raise ValueError("Sampling requires complete episodes and a positive batch size")
        episode = self._rng.integers(self._count, size=batch_size)
        t = self._rng.integers(self.horizon, size=batch_size)
        goal = self._desired[episode, t]
        relabel = self._rng.random(batch_size) < self._future_probability
        # Uniformly choose an achieved goal in [t+1, T] of the SAME episode.
        future = self._rng.integers(t[relabel] + 1, self.horizon + 1)
        goal[relabel] = self._achieved[episode[relabel], future]
        next_achieved = self._achieved[episode, t + 1]
        # Official Shadow Hand sparse/dense rewards depend only on these two GoalEnv fields.
        reward = np.asarray(self.compute_reward(next_achieved, goal, {}), dtype=np.float32)
        if reward.shape != (batch_size,):
            raise ValueError(f"Expected one scalar reward per transition, got {reward.shape}")
        return {
            "obs": self._observations[episode, t],
            "next_obs": self._observations[episode, t + 1],
            "achieved": self._achieved[episode, t].astype(np.float32),
            "next_achieved": next_achieved.astype(np.float32),
            "goal": goal.astype(np.float32),
            "action": self._actions[episode, t],
            "reward": reward[:, None],
            "terminated": self._terminated[episode, t].astype(np.float32)[:, None],
        }
