"""Deterministic Shadow Hand evaluation at the official episode boundary."""

import numpy as np


def check_end(terminated, truncated, final):
    if np.any(terminated) or not np.all(truncated == final):
        raise RuntimeError("Expected the official continuing task with a fixed TimeLimit")


def evaluate(env, learner, horizon, episodes, first_seed, on_final_info=None):
    """One final official is_success per complete, independently seeded episode."""
    scores, returns, distances = [], [], []
    for start in range(0, episodes, env.num_envs):
        obs, _ = env.reset(seed=first_seed + start)
        totals = np.zeros(env.num_envs)
        for t in range(horizon):
            action = learner.act(
                obs["observation"], obs["achieved_goal"], obs["desired_goal"], deterministic=True
            )
            obs, reward, term, trunc, info = env.step(action)
            totals += reward
            check_end(term, trunc, t == horizon - 1)
        if on_final_info is not None:
            on_final_info(info)
        dot = (obs["desired_goal"][:, 3:] * obs["achieved_goal"][:, 3:]).sum(axis=1)
        distances.extend((2 * np.arccos(np.clip(dot, -1, 1))).tolist())
        scores.extend(info["is_success"].astype(int).tolist())
        returns.extend(totals.tolist())
    assert len(scores) == episodes
    return {
        "first_seed": first_seed,
        "episodes": episodes,
        "successes": sum(scores),
        "success_rate": float(np.mean(scores)),
        "mean_return": float(np.mean(returns)),
        "median_final_rotation_error_rad": float(np.median(distances)),
        "episode_final_success": scores,
    }
