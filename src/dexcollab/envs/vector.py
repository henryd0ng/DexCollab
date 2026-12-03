"""Fork independent official environments with shared read-only MuJoCo mesh pages."""

import os

import gymnasium as gym


def vector_env(env_id, count):
    # On this Linux host the official hand meshes otherwise occupy one copy per
    # worker. Fork retains copy-on-write isolation for model, data and RNG; CUDA
    # is initialized only in the learner and workers only call native CPU MuJoCo.
    parent = os.getpid()
    prototype = gym.make(env_id)

    def factory():
        # Gymnasium creates and closes a temporary env in the parent for spaces.
        return gym.make(env_id) if os.getpid() == parent else prototype

    try:
        return gym.vector.AsyncVectorEnv(
            [factory] * count, autoreset_mode="Disabled", context="fork"
        )
    finally:
        # Workers own forked copies by this point.
        prototype.close()
