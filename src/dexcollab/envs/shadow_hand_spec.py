"""Verified projections between the official GoalEnv arrays and six anatomical nodes."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dexcollab.envs.inspect_model import AGENTS, inspect_model

DEFAULT_SPEC = Path(__file__).resolve().parents[3] / "results/logs/b0_shadow_hand_spec.json"


def _sees_goal(agent, obs_regime):
    if obs_regime not in ("shared", "hub_only"):
        raise ValueError(f"Unknown observation regime {obs_regime!r}")
    return obs_regime == "shared" or agent == "palm_wrist"


def _concat(parts):
    if isinstance(parts[0], np.ndarray):
        return np.concatenate(parts, axis=-1)
    import torch

    return torch.cat(parts, dim=-1)


def _check_unique(records, key):
    values = [r[key] for r in records]
    if len(set(values)) != len(values):
        raise ValueError(f"Duplicate {key} in measured mapping")


@dataclass(frozen=True)
class NodeSpec:
    name: str
    qpos_indices: tuple[int, ...]
    qvel_indices: tuple[int, ...]
    touch_indices: tuple[int, ...]
    action_indices: tuple[int, ...]
    joint_ids: tuple[int, ...]
    sensor_ids: tuple[int, ...]
    goal_dim: int

    @property
    def local_touch_slice(self):
        start = len(self.qpos_indices) + len(self.qvel_indices)
        return slice(start, start + len(self.touch_indices))

    def observation_dim(self, obs_regime):
        goal_dims = 2 * self.goal_dim if _sees_goal(self.name, obs_regime) else 0
        return self.local_touch_slice.stop + goal_dims


class ShadowHandSpec:
    def __init__(self, measured):
        self._measured = measured
        self.env_ids = measured["continuous_touch_ids"]
        shapes = measured["observation_shapes"]
        (self.observation_dim,) = shapes["observation"]
        (self.goal_dim,) = shapes["desired_goal"]
        (self.action_dim,) = measured["action_shape"]
        self.pose_slice = slice(*measured["observation_layout"]["object_pose"])
        self.velocity_slice = slice(*measured["observation_layout"]["object_velocity"])
        self.nodes = {}

        # The raw IDs are MuJoCo IDs, while the obs indices are positions in the
        # official observation vector. Their ranges need not start at the same value.
        for field, total in (("joints", 24), ("actuators", 20), ("touch_sensors", 92)):
            records = measured[field]
            if len(records) != total or {r["agent"] for r in records} != set(AGENTS):
                raise ValueError(f"Incomplete anatomical coverage for {field}")
            for key in ("id", "name"):
                _check_unique(records, key)
        for name in AGENTS:
            joints = [r for r in measured["joints"] if r["agent"] == name]
            actuators = [r for r in measured["actuators"] if r["agent"] == name]
            sensors = [r for r in measured["touch_sensors"] if r["agent"] == name]
            self.nodes[name] = NodeSpec(
                name,
                tuple(j["obs_qpos"] for j in joints),
                tuple(j["obs_qvel"] for j in joints),
                tuple(s["obs_index"] for s in sensors),
                tuple(a["id"] for a in actuators),
                tuple(j["id"] for j in joints),
                tuple(s["id"] for s in sensors),
                self.goal_dim,
            )
        for attr, field in (
            ("qpos_indices", "qpos"),
            ("qvel_indices", "qvel"),
            ("touch_indices", "touch"),
        ):
            expected = range(*measured["observation_layout"][field])
            actual = sorted(i for node in self.nodes.values() for i in getattr(node, attr))
            if actual != list(expected):
                raise ValueError(f"Incomplete or overlapping {field} observation columns")
        action_order = [i for node in self.nodes.values() for i in node.action_indices]
        if sorted(action_order) != list(range(self.action_dim)):
            raise ValueError("Incomplete or overlapping actuator partition")
        self._to_xml_order = np.argsort(action_order).tolist()

    @classmethod
    def load(cls, path=DEFAULT_SPEC):
        with Path(path).open(encoding="utf-8") as stream:
            return cls(json.load(stream))

    def verify_live(self, env):
        """Check the reset environment against B0, allowing a new reward or geometry."""
        live = inspect_model(env)
        for field in (
            "control",
            "joints",
            "actuators",
            "touch_sensors",
            "observation_shapes",
            "observation_layout",
            "action_shape",
        ):
            if live[field] != self._measured[field]:
                raise ValueError(f"Live {env.spec.id} {field} differs from the B0 mapping")

    def local_observations(self, goal_obs, obs_regime="shared", mask_touch=False):
        """Build local observations, preserving any batch axes and Torch autograd."""
        raw = goal_obs["observation"]
        pose, goal = goal_obs["achieved_goal"], goal_obs["desired_goal"]
        expected_goal_shape = (*raw.shape[:-1], self.goal_dim)
        if raw.shape[-1] != self.observation_dim or any(
            x.shape != expected_goal_shape for x in (pose, goal)
        ):
            raise ValueError("GoalEnv observation does not match the measured dimensions")
        local = {}
        for name, node in self.nodes.items():
            touch = raw[..., list(node.touch_indices)]
            if mask_touch:
                touch = (
                    np.zeros_like(touch)
                    if isinstance(touch, np.ndarray)
                    else touch.new_zeros(touch.shape)
                )
            parts = [raw[..., list(node.qpos_indices)], raw[..., list(node.qvel_indices)], touch]
            if _sees_goal(name, obs_regime):
                parts.extend((pose, goal))
            local[name] = _concat(parts)
        return local

    def assemble_actions(self, actions):
        """Scatter named local actions to MuJoCo's actuator order, with optional batching."""
        if set(actions) != set(AGENTS):
            raise ValueError(f"Expected actions for {AGENTS}")
        batch_shape = actions[AGENTS[0]].shape[:-1]
        for name, node in self.nodes.items():
            if actions[name].shape != (*batch_shape, len(node.action_indices)):
                raise ValueError(f"Invalid action shape for {name}: {actions[name].shape}")
        return _concat([actions[name] for name in AGENTS])[..., self._to_xml_order]
