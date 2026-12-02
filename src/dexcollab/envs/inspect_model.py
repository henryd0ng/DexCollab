"""Inspect the official Gymnasium-Robotics Shadow Hand and its GoalEnv observation layout."""

from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import mujoco
import numpy as np

AGENTS = ("thumb", "ff", "mf", "rf", "lf", "palm_wrist")
_FINGER_PREFIXES = {"th": "thumb", "ff": "ff", "mf": "mf", "rf": "rf", "lf": "lf"}


def discover_registry():
    """Enumerate installed registrations, including legacy mujoco-py IDs."""
    gym.register_envs(gymnasium_robotics)
    specs = [
        spec
        for spec in gym.registry.values()
        if str(spec.entry_point).startswith("gymnasium_robotics.envs.shadow_dexterous_hand.")
    ]
    continuous = {}
    for task in ("BlockRotateZ", "EggRotate", "BlockRotateParallel"):
        continuous[task] = {}
        for reward in ("sparse", "dense"):
            matches = [
                spec
                for spec in specs
                if spec.name.startswith(f"HandManipulate{task}_")
                and "MujocoPy" not in spec.entry_point
                and spec.kwargs.get("touch_get_obs") == "sensordata"
                and spec.kwargs.get("reward_type") == reward
            ]
            if not matches:
                raise ValueError(f"Missing native MuJoCo registration for {task} / {reward}")
            continuous[task][reward] = max(matches, key=lambda spec: spec.version).id
    return {
        "registered_ids": sorted(spec.id for spec in specs),
        "continuous_touch_ids": continuous,
    }


def _owner(model, body_id):
    """Follow a link's kinematic ancestry to its branch at the palm."""
    palm = model.body("robot0:palm").id
    wrist = model.body("robot0:wrist").id
    if body_id in (palm, wrist):
        return "palm_wrist"
    while body_id:
        parent_id = int(model.body_parentid[body_id])
        if parent_id == palm:
            branch = model.body(body_id).name.removeprefix("robot0:")[:2]
            if branch in _FINGER_PREFIXES:
                return _FINGER_PREFIXES[branch]
            break
        body_id = parent_id
    raise ValueError(f"Unrecognized robot branch at body {model.body(body_id).name}")


def _inspect_joints(robot):
    model = robot.model
    names = [n for n in robot._model_names.joint_names if n.startswith("robot")]
    joints = []
    for obs_index, name in enumerate(names):
        joint = model.joint(name)
        if model.jnt_type[joint.id] != mujoco.mjtJoint.mjJNT_HINGE:
            raise ValueError(f"Unexpected non-hinge robot joint {name}")
        body = model.body(model.jnt_bodyid[joint.id])
        joints.append(
            {
                "id": joint.id,
                "name": name,
                "body": body.name,
                "agent": _owner(model, body.id),
                "qpos_adr": int(model.jnt_qposadr[joint.id]),
                "qvel_adr": int(model.jnt_dofadr[joint.id]),
                "obs_qpos": obs_index,
                "obs_qvel": len(names) + obs_index,
            }
        )
    return joints


def _inspect_actuators(model):
    records = []
    for i in range(model.nu):
        actuator = model.actuator(i)
        if model.actuator_trntype[i] != mujoco.mjtTrn.mjTRN_JOINT:
            raise ValueError(f"Unexpected transmission for {actuator.name}")
        joint = model.joint(model.actuator_trnid[i, 0])
        body = model.body(model.jnt_bodyid[joint.id])
        records.append(
            {
                "id": actuator.id,
                "name": actuator.name,
                "target_joint": joint.name,
                "body": body.name,
                "agent": _owner(model, body.id),
            }
        )
    return records


def _inspect_touch(robot, offset):
    model = robot.model
    # The official wrapper omits five legacy fingertip sensors from its observation.
    exposed = list(map(int, robot._touch_sensor_id))
    all_touch = set(np.flatnonzero(model.sensor_type == mujoco.mjtSensor.mjSENS_TOUCH))
    if len(set(exposed)) != len(exposed) or not set(exposed) <= all_touch:
        raise ValueError("Official touch ordering contains duplicate or non-touch sensor IDs")
    records = []
    for obs_index, i in enumerate(exposed, start=offset):
        sensor = model.sensor(i)
        if model.sensor_dim[i] != 1 or model.sensor_objtype[i] != mujoco.mjtObj.mjOBJ_SITE:
            raise ValueError(f"Expected a scalar site-mounted touch sensor for {sensor.name}")
        site = model.site(model.sensor_objid[i])
        body = model.body(model.site_bodyid[site.id])
        records.append(
            {
                "id": sensor.id,
                "name": sensor.name,
                "site": site.name,
                "body": body.name,
                "agent": _owner(model, body.id),
                "data_adr": int(model.sensor_adr[i]),
                "obs_index": obs_index,
            }
        )
    return records, [model.sensor(i).name for i in sorted(all_touch - set(exposed))]


def inspect_model(env):
    """Return the live map for a reset native continuous-touch manipulation environment."""
    robot = env.unwrapped
    model, data = robot.model, robot.data
    obs = robot._get_obs()
    if robot.touch_get_obs != "sensordata":
        raise ValueError("Expected the continuous raw touch sensor variant")
    if obs["desired_goal"].shape != obs["achieved_goal"].shape:
        raise ValueError("Reset the official environment before inspecting its goal")
    timestep = float(model.opt.timestep)
    if (timestep, robot.n_substeps) != (0.002, 20) or not np.isclose(robot.dt, 0.04):
        raise ValueError(f"Unexpected Shadow Hand control clock {timestep} × {robot.n_substeps}")

    joints = _inspect_joints(robot)
    actuators = _inspect_actuators(model)
    object_vel = robot._utils.get_joint_qvel(model, data, "object:joint")
    object_pose = robot._utils.get_joint_qpos(model, data, "object:joint")
    pieces = {
        "qpos": data.qpos[[j["qpos_adr"] for j in joints]],
        "qvel": data.qvel[[j["qvel_adr"] for j in joints]],
        "object_velocity": object_vel,
        "object_pose": object_pose,
    }
    touch, unobserved = _inspect_touch(robot, sum(part.size for part in pieces.values()))
    pieces["touch"] = data.sensordata[[s["data_adr"] for s in touch]]
    # Check the layout against upstream _get_obs and its declared observation space.
    np.testing.assert_array_equal(np.concatenate(list(pieces.values())), obs["observation"])
    np.testing.assert_array_equal(object_pose, obs["achieved_goal"])
    if not env.observation_space.contains(obs):
        raise ValueError("Live observation violates the official observation space")
    if (len(joints), len(actuators), len(touch)) != (24, 20, 92):
        raise ValueError("Expected the 24-joint, 20-actuator, 92-channel Shadow Hand")
    layout, start = {}, 0
    for key, part in pieces.items():
        layout[key] = [start, start + part.size]
        start += part.size
    agents = {
        name: {
            "joints": sum(j["agent"] == name for j in joints),
            "actuators": sum(a["agent"] == name for a in actuators),
            "touch_sensors": sum(s["agent"] == name for s in touch),
        }
        for name in AGENTS
    }
    if [agents[n]["actuators"] for n in AGENTS] != [5, 3, 3, 3, 4, 2]:
        raise ValueError(f"Unexpected actuator partition: {agents}")
    return {
        "env_id": env.spec.id,
        "model_file": Path(robot.fullpath).name,
        "control": {
            "timestep": timestep,
            "n_substeps": robot.n_substeps,
            "control_period_s": robot.dt,
            "hz": 1 / robot.dt,
        },
        "observation_shapes": {k: list(v.shape) for k, v in obs.items()},
        "observation_layout": layout,
        "action_shape": list(env.action_space.shape),
        "joints": joints,
        "actuators": actuators,
        "touch_sensors": touch,
        "unobserved_touch_sensor_names": unobserved,
        "agents": agents,
    }
