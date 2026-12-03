"""Six-agent execution interface over a registered continuous-touch Shadow Hand."""

import gymnasium as gym
import numpy as np

from dexcollab.envs.shadow_hand_spec import AGENTS, ShadowHandSpec
from dexcollab.envs.topology import adjacency_matrix


def _parse_fault(mode, evaluation):
    if mode == "none":
        return "none", None, 0.0
    if not evaluation:
        raise ValueError("Deployment faults require evaluation=True")
    parts = mode.split(":")
    kind = parts[0]
    if kind == "lock_finger" and len(parts) == 2 and parts[1] in ("ff", "mf", "rf", "lf"):
        return kind, parts[1], 0.0
    if len(parts) >= 2 and parts[1] in AGENTS[:-1]:
        if kind == "touch_dropout" and len(parts) == 2:
            return kind, parts[1], 0.0
        if kind == "touch_noise" and len(parts) == 3:
            sigma = float(parts[2])
            if np.isfinite(sigma) and sigma >= 0:
                return kind, parts[1], sigma
    raise ValueError(f"Invalid finger fault: {mode!r}")


class ShadowHandFault(gym.Wrapper):
    """Inject a deployment fault at the native GoalEnv observation or command boundary."""

    def __init__(self, env, hand_spec, mode="none", evaluation=False):
        super().__init__(env)
        self.hand_spec = hand_spec
        self._evaluation = evaluation
        self._fault_rng = np.random.default_rng()
        self.set_fault_mode(mode)

    def set_fault_mode(self, mode):
        self._fault, self._finger, self._sigma = _parse_fault(mode, self._evaluation)

    def _observe(self, observation):
        if self._fault in ("touch_noise", "touch_dropout"):
            indices = list(self.hand_spec.nodes[self._finger].touch_indices)
            readings = observation["observation"].copy()
            if self._fault == "touch_dropout":
                readings[indices] = 0
            else:
                readings[indices] += self._fault_rng.normal(0, self._sigma, len(indices))
            observation = {**observation, "observation": readings}
        return observation

    def reset(self, *, seed=None, options=None):
        observation, info = self.env.reset(seed=seed, options=options)
        if seed is not None:
            # Keep sensor noise independent from simulation resets and goal sampling.
            self._fault_rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])
        return self._observe(observation), info

    def step(self, action):
        if self._fault == "lock_finger":
            action = action.copy()
            action[list(self.hand_spec.nodes[self._finger].action_indices)] = 0
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self._observe(obs), reward, terminated, truncated, info


class ShadowHandMARL(gym.Wrapper):
    """One official physics step per joint command, with six named observations/actions.

    Actions use the official normalized command range. A lock supplies zero commands
    to the selected finger's servos. The underlying joint dynamics remain active.
    """

    def __init__(
        self,
        *,
        env_id=None,
        obs_regime="shared",
        topology="no_comm",
        mask_touch=False,
        fault_mode="none",
        evaluation=False,
        render_mode=None,
    ):
        self.hand_spec = ShadowHandSpec.load()
        self.obs_regime = obs_regime
        self.mask_touch = mask_touch
        self.adjacency = adjacency_matrix(topology)
        self._verified = False
        if obs_regime not in ("shared", "hub_only"):
            raise ValueError(f"Unsupported observation regime: {obs_regime!r}")
        env_id = env_id or self.hand_spec.env_ids["BlockRotateZ"]["sparse"]
        super().__init__(
            ShadowHandFault(
                gym.make(env_id, render_mode=render_mode), self.hand_spec, fault_mode, evaluation
            )
        )
        self.observation_space = gym.spaces.Dict(
            {
                name: gym.spaces.Box(
                    -np.inf, np.inf, (node.observation_dim(obs_regime),), dtype=np.float64
                )
                for name, node in self.hand_spec.nodes.items()
            }
        )
        self.action_space = gym.spaces.Dict(
            {
                name: gym.spaces.Box(
                    -1, 1, (len(node.action_indices),), dtype=self.env.action_space.dtype
                )
                for name, node in self.hand_spec.nodes.items()
            }
        )

    def _observe(self, observation):
        return self.hand_spec.local_observations(observation, self.obs_regime, self.mask_touch)

    def reset(self, *, seed=None, options=None):
        observation, info = self.env.reset(seed=seed, options=options)
        if not self._verified:
            self.hand_spec.verify_live(self.env)
            self._verified = True
        return self._observe(observation), info

    def step(self, action):
        joint_action = self.hand_spec.assemble_actions(action)
        if joint_action.shape != self.env.action_space.shape or not np.isfinite(joint_action).all():
            raise ValueError("Expected finite joint action for one hand")
        obs, reward, terminated, truncated, info = self.env.step(joint_action)
        return self._observe(obs), reward, terminated, truncated, info
