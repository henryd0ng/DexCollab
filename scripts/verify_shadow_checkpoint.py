"""Independently score a frozen B2 actor on new episodes using the native success flag."""

import argparse
import hashlib
import json
import time
from contextlib import closing
from functools import partial
from importlib.metadata import version
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from dexcollab.algos.evaluation import evaluate
from dexcollab.algos.sac_her import SACLearner
from dexcollab.envs.shadow_hand_spec import ShadowHandSpec

FIRST_SEED = 300_000_000
EPISODES = 100
WORKERS = 10


class FinalFloorContact(gym.Wrapper):
    """Read MuJoCo contacts at the official boundary without changing any observations."""

    def __init__(self, env_id):
        super().__init__(gym.make(env_id))
        model = self.unwrapped.model
        self.floor = model.geom("floor0").id
        self.object_geometries = np.flatnonzero(model.geom_bodyid == model.body("object").id)

    def step(self, action):
        obs, reward, term, trunc, info = self.env.step(action)
        if term or trunc:
            data = self.unwrapped.data
            # Include both geometry orderings; ignore inactive solver constraints.
            contacts = data.contact
            first, second = contacts.geom1, contacts.geom2
            floor_object = ((first == self.floor) & np.isin(second, self.object_geometries)) | (
                (second == self.floor) & np.isin(first, self.object_geometries)
            )
            info = dict(
                info, object_floor_contact=bool(np.any(floor_object & (contacts.efc_address >= 0)))
            )
        return obs, reward, term, trunc, info


def verify(path, device, first_seed, episodes):
    if episodes < 50 or episodes % WORKERS:
        raise ValueError(f"Use at least 50 episodes in multiples of {WORKERS}")
    start = time.monotonic()
    # Hash and load the same file descriptor even if a training process replaces the path.
    with path.open("rb") as stream:
        sha = hashlib.sha256()
        while chunk := stream.read(1 << 20):
            sha.update(chunk)
        stream.seek(0)
        saved = torch.load(stream, map_location="cpu", weights_only=True)
    meta = saved["config"]
    spec = ShadowHandSpec.load()
    env_id = meta["env_id"]
    if env_id not in spec.env_ids["BlockRotateZ"].values():
        raise ValueError("B2 verification requires a continuous-touch BlockRotateZ checkpoint")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision(meta["matmul_precision"])
    floor_contacts = []

    def record_floor(info):
        floor_contacts.extend(info["object_floor_contact"].tolist())

    with gym.make(env_id) as native:
        native.reset(seed=first_seed)
        spec.verify_live(native)
        horizon = native.spec.max_episode_steps
        if horizon != meta["horizon"] or 1 / native.unwrapped.dt != meta["hz"]:
            raise ValueError(
                "Checkpoint control rate or horizon differs from the current environment"
            )
    env = gym.vector.AsyncVectorEnv(
        [partial(FinalFloorContact, env_id)] * WORKERS, context="fork", autoreset_mode="Disabled"
    )
    with closing(env):
        learner = SACLearner(
            obs_dim=spec.observation_dim + spec.goal_dim + 4,
            action_dim=spec.action_dim,
            actor_hidden=meta["architecture"]["actor_hidden_dims"],
            critic_hidden=meta["architecture"]["critic_hidden_dims"],
            device=device,
        )
        for name in ("actor", "normalizer"):
            module = getattr(learner, name)
            module.load_state_dict(saved["learner"][name])
            module.eval()
        scores = evaluate(env, learner, horizon, episodes, first_seed, on_final_info=record_floor)
    successes = np.asarray(scores["episode_final_success"], dtype=bool)
    floor = np.asarray(floor_contacts, dtype=bool)
    return {
        "checkpoint": str(path),
        "checkpoint_sha256": sha.hexdigest(),
        "training_steps": saved["steps"],
        "gradient_updates": saved["updates"],
        "env_id": env_id,
        "official_control_hz": meta["hz"],
        "horizon": horizon,
        "eval_interactions": episodes * horizon,
        "versions": {name: version(name) for name in meta["versions"]},
        "device": torch.cuda.get_device_name(device) if device.startswith("cuda") else "CPU",
        **scores,
        "episodes_with_final_floor_contact": int(floor.sum()),
        "successes_with_final_floor_contact": int((successes & floor).sum()),
        "episode_final_floor_contact": floor_contacts,
        "elapsed_s": time.monotonic() - start,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--first-seed", type=int, default=FIRST_SEED)
    parser.add_argument("--episodes", type=int, default=EPISODES)
    parser.add_argument("--output", type=Path, default=Path("results/logs/b2_checkpoint_eval.json"))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    report = verify(args.checkpoint, args.device, args.first_seed, args.episodes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(
        f"{report['successes']}/{args.episodes} official successes, "
        f"{report['successes_with_final_floor_contact']} successes with final floor contact. "
        f"Report saved to {args.output}"
    )


if __name__ == "__main__":
    main()
