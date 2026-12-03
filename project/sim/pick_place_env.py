"""30-DoF Adroit Robotic Arm + Dexterous Hand Pedestal Cube Pick-and-Place Environment (Task LP).

Physically verified scenario (10/10 reachable grasp & delivery):
  - Marble workbench with a golden Pickup Pedestal (h=6cm) holding a 5.4cm blue rubberized Cube (35g).
  - Gravity-compensated 6-DoF Arm + 2-DoF Wrist + 22-DoF 5-Finger Dexterous Hand.
  - Task: Approach from afar with open fingers -> cage & pinch the blue cube off the golden pedestal
    -> lift against gravity -> transport across the table -> hold steadily inside the glowing green target sphere.

7 Heterogeneous Biomechanical Specialists (30 DoF total):
  0: Arm    (6 DoF: ARTx..ARRz)  - Macro spatial transporter (eye-to-hand vision, NO finger touch)
  1: Wrist  (2 DoF: WRJ1, WRJ0)  - Palm attitude stabilizer  (eye-to-hand vision, broadcasts approach cues)
  2: Thumb  (5 DoF: THJ4..THJ0)  - Opposition hub            (local close-range vision + own touch, NO target_pos)
  3: Index  (4 DoF: FFJ3..FFJ0)  - Peripheral tactile grasp  (own joints + own 4 touch sensors, NO camera vision)
  4: Middle (4 DoF: MFJ3..MFJ0)  - Peripheral tactile grasp  (own joints + own 4 touch sensors, NO camera vision)
  5: Ring   (4 DoF: RFJ3..RFJ0)  - Peripheral tactile grasp  (own joints + own 4 touch sensors, NO camera vision)
  6: Little (5 DoF: LFJ4..LFJ0)  - Peripheral tactile grasp  (own joints + own 4 touch sensors, NO camera vision)

Monolithic 'Zhuge Liang' receives the complete 123-dim union of all joints, vision vectors, and 21 tactile sensors.
"""
from __future__ import annotations

import os
import warnings
from typing import Dict, List, Set, Tuple

import gymnasium as gym
import gymnasium_robotics as gr
import mujoco
import numpy as np
import torch

warnings.filterwarnings("ignore", message=".*AdroitHand.*")

AGENT_NAMES_LP: List[str] = ["Arm", "Wrist", "Thumb", "Index", "Middle", "Ring", "Little"]

ACT_PARTITION_LP: Dict[str, List[str]] = {
    "Arm":    ["ARTx", "ARTy", "ARTz", "ARRx", "ARRy", "ARRz"],
    "Wrist":  ["WRJ1", "WRJ0"],
    "Thumb":  ["THJ4", "THJ3", "THJ2", "THJ1", "THJ0"],
    "Index":  ["FFJ3", "FFJ2", "FFJ1", "FFJ0"],
    "Middle": ["MFJ3", "MFJ2", "MFJ1", "MFJ0"],
    "Ring":   ["RFJ3", "RFJ2", "RFJ1", "RFJ0"],
    "Little": ["LFJ4", "LFJ3", "LFJ2", "LFJ1", "LFJ0"],
}

TOUCH_PARTITION_LP: Dict[str, List[str]] = {
    "Arm":    ["ST_Tch_palm"],
    "Wrist":  ["ST_Tch_palm"],
    "Thumb":  ["ST_Tch_thtip", "ST_Tch_thmiddle", "ST_Tch_thproximal", "ST_Tch_thmetacarpal"],
    "Index":  ["ST_Tch_fftip", "ST_Tch_ffmiddle", "ST_Tch_ffproximal", "ST_Tch_ffmetacarpal"],
    "Middle": ["ST_Tch_mftip", "ST_Tch_mfmiddle", "ST_Tch_mfproximal", "ST_Tch_mfmetacarpal"],
    "Ring":   ["ST_Tch_rftip", "ST_Tch_rfmiddle", "ST_Tch_rfproximal", "ST_Tch_rfmetacarpal"],
    "Little": ["ST_Tch_lftip", "ST_Tch_lfmiddle", "ST_Tch_lfproximal", "ST_Tch_lfmetacarpal"],
}

TIP_SITES_LP = ["S_thtip", "S_fftip", "S_mftip", "S_rftip", "S_lftip"]
GRASP_OFFSET = np.array([0.010, 0.010, 0.005], dtype=np.float64)
PALM0 = np.array([-0.007, -0.200, 0.150], dtype=np.float64)


def in_neighbors_lp(topo: str) -> List[List[int]]:
    """Directed anatomical sensorimotor communication graph (23 directed edges)."""
    N = len(AGENT_NAMES_LP)
    idx = {n: i for i, n in enumerate(AGENT_NAMES_LP)}
    if topo == "none":
        return [[] for _ in range(N)]
    if topo == "full":
        return [sorted(set(range(N)) - {i}) for i in range(N)]
    if topo == "anatomical":
        nb: List[Set[int]] = [set() for _ in range(N)]
        undirected = [
            ("Arm", "Wrist"),
            ("Thumb", "Index"), ("Thumb", "Middle"), ("Thumb", "Ring"), ("Thumb", "Little"),
            ("Index", "Middle"), ("Middle", "Ring"), ("Ring", "Little"),
        ]
        for a, b in undirected:
            ia, ib = idx[a], idx[b]
            nb[ia].add(ib)
            nb[ib].add(ia)
        # Wrist broadcasts approach state down to all 5 digits
        iw = idx["Wrist"]
        for f in ("Thumb", "Index", "Middle", "Ring", "Little"):
            nb[idx[f]].add(iw)
        # Thumb sends tactile force-closure confirmation up to Arm & Wrist
        nb[idx["Arm"]].add(idx["Thumb"])
        nb[idx["Wrist"]].add(idx["Thumb"])
        return [sorted(s) for s in nb]
    raise ValueError(f"Unknown LP topology: {topo}")


def directed_edges_lp(topo: str) -> List[Tuple[int, int]]:
    nbs = in_neighbors_lp(topo)
    return [(j, i) for i, js in enumerate(nbs) for j in js]


def _build_pedestal_cube_model() -> mujoco.MjModel:
    xml_path = os.path.join(os.path.dirname(gr.__file__), "envs", "assets", "adroit_hand", "adroit_relocate.xml")
    with open(xml_path, "r", encoding="utf-8") as f:
        xml_str = f.read()

    ped_xml = (
        "<body name='pickup_pedestal' pos='0 -0.06 0.03'>"
        "<geom name='pedestal_col' type='cylinder' size='0.016 0.026' pos='0 0 -0.004' rgba='0.75 0.55 0.28 1' "
        "contype='2' conaffinity='2' priority='2' condim='4' solref='0.002 1' solimp='0.998 0.9998 0.0005' friction='2.5 0.5 0.02'/>"
        "<geom name='pedestal_cup' type='box' size='0.028 0.028 0.004' pos='0 0 0.026' rgba='0.85 0.68 0.35 1' "
        "contype='2' conaffinity='2' priority='2' condim='4' solref='0.002 1' solimp='0.998 0.9998 0.0005' friction='2.5 0.5 0.02'/>"
        "</body>"
    )
    xml_mod = xml_str.replace('<site name="target"', ped_xml + '\n        <site name="target"')
    xml_mod = xml_mod.replace('<body name="forearm"', '<body name="forearm" gravcomp="1"')
    xml_mod = xml_mod.replace(
        '<geom size="0.45 0.45 0.025" pos="0 0 -0.025" type="box" material="tablecube" />',
        '<geom size="0.45 0.45 0.025" pos="0 0 -0.025" type="box" material="tablecube" priority="2" solref="0.002 1" solimp="0.998 0.9998 0.0005" />',
    )
    xml_mod = xml_mod.replace(
        '<geom name="sphere" size="0.035" condim="4" material="MatWoodB" />',
        '<geom name="sphere" type="box" size="0.027 0.027 0.027" rgba="0.18 0.42 0.88 1" contype="1" conaffinity="3" condim="4" />',
    )

    cwd = os.getcwd()
    try:
        os.chdir(os.path.dirname(xml_path))
        model = mujoco.MjModel.from_xml_string(xml_mod)
    finally:
        os.chdir(cwd)

    obj_bid = model.body("Object").id
    # 1-to-1 compliant industrial arm servos + vertical descent clearance
    for i in range(6):
        model.actuator_gainprm[i, 0] = 400.0
        model.actuator_biasprm[i, 1] = -400.0
    model.jnt_range[1] = [-0.10, 0.25]
    model.actuator_ctrlrange[1] = [-0.10, 0.25]
    model.dof_damping[:6] = 35.0
    # Firm finger servos (6 N*m/rad) & rubberized 35g cube
    for i in range(8, 30):
        model.actuator_gainprm[i, 0] = 6.0
        model.actuator_biasprm[i, 1] = -6.0
    model.body_mass[obj_bid] = 0.035
    model.body_inertia[obj_bid] *= (0.035 / 0.179594)
    model.geom_friction[:, 0] = 3.0
    return model


class AdroitCobblersPickAndPlaceEnv(gym.Env):
    """30-DoF Adroit Arm + Shadow Hand Pedestal Cube Pick-and-Place environment.
    eval_mode=False: 40% RSI hover-over-pedestal starts + 60% full far starts (identical for ALL methods).
    eval_mode=True:  100% full far starts (used for all evaluation metrics & videos!).
    """

    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, render_mode=None, max_steps: int = 110, eval_mode: bool = False):
        super().__init__()
        self.model = _build_pedestal_cube_model()
        self.data = mujoco.MjData(self.model)
        self.max_steps = max_steps
        self.eval_mode = eval_mode
        self.frame_skip = 5
        self._step_count = 0
        self._rng = np.random.RandomState(0)

        self.obj_body_id = self.model.body("Object").id
        self.ped_body_id = self.model.body("pickup_pedestal").id
        self.palm_site_id = self.model.site("S_grasp").id
        self.target_site_id = self.model.site("target").id

        self.act_mean = 0.5 * (self.model.actuator_ctrlrange[:, 0] + self.model.actuator_ctrlrange[:, 1])
        self.act_rng = 0.5 * (self.model.actuator_ctrlrange[:, 1] - self.model.actuator_ctrlrange[:, 0])

        self.tip_site_ids = [self.model.site(s).id for s in TIP_SITES_LP]
        self.all_tch_names = [self.model.sensor(i).name for i in range(self.model.nsensor) if "Tch" in self.model.sensor(i).name]
        self.all_tch_ids = [self.model.sensor(n).id for n in self.all_tch_names]
        assert len(self.all_tch_ids) == 21

        self.finger_tch_pos = {
            f: [self.all_tch_names.index(sn) for sn in TOUCH_PARTITION_LP[f]]
            for f in ("Thumb", "Index", "Middle", "Ring", "Little")
        }
        self.finger_flex_qpos = {
            "Thumb":  [26, 28],
            "Index":  [9, 10, 11],
            "Middle": [13, 14, 15],
            "Ring":   [17, 18, 19],
            "Little": [22, 23, 24],
        }

        self.flat_dim = 123
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(self.flat_dim,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(30,), dtype=np.float32)
        self.prev_action = np.zeros(30, dtype=np.float32)

    def _open_hand_action(self) -> np.ndarray:
        a = (-self.act_mean / self.act_rng).astype(np.float32)
        a[8:25] = -0.95
        a[25:30] = [-0.4, -0.95, 0.0, 0.0, -0.7]
        return np.clip(a, -1.0, 1.0)

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.RandomState(seed)

        ox = float(self._rng.uniform(-0.08, 0.08))
        oy = float(self._rng.uniform(-0.14, -0.02))
        for _ in range(30):
            tx = float(self._rng.uniform(-0.12, 0.12))
            ty = float(self._rng.uniform(-0.16, 0.02))
            if np.hypot(tx - ox, ty - oy) >= 0.12:
                break
        tz = float(self._rng.uniform(0.19, 0.27))

        mujoco.mj_resetData(self.model, self.data)
        self.model.body_pos[self.ped_body_id] = [ox, oy, 0.030]
        self.model.body_pos[self.obj_body_id] = [ox, oy, 0.088]
        self.model.site_pos[self.target_site_id] = [tx, ty, tz]

        self.prev_action = self._open_hand_action()

        # 40% Reference State Initialization during training ONLY (identical for all methods!)
        if (not self.eval_mode) and (self._rng.rand() < 0.40):
            hover = np.array([ox, oy, 0.088]) + GRASP_OFFSET + np.array([0.0, 0.0, 0.025])
            dx = -(hover[0] - PALM0[0])
            dy =  (hover[2] - PALM0[2])
            dz =  (hover[1] - PALM0[1])
            self.data.qpos[0] = np.clip(dx, -0.24, 0.24)
            self.data.qpos[1] = np.clip(dy, -0.09, 0.24)
            self.data.qpos[2] = np.clip(dz, -0.29, 0.49)
            self.prev_action[:3] = np.clip((self.data.qpos[:3] - self.act_mean[:3]) / self.act_rng[:3], -1.0, 1.0)

        self.data.ctrl[:] = self.act_mean + self.prev_action * self.act_rng
        mujoco.mj_forward(self.model, self.data)
        self._step_count = 0
        return self._get_flat_obs(), {}

    def _get_flat_obs(self) -> np.ndarray:
        qpos = self.data.qpos[:30].astype(np.float32)
        qvel = np.clip(self.data.qvel[:30], -10.0, 10.0).astype(np.float32)
        palm = self.data.site_xpos[self.palm_site_id].astype(np.float32)
        obj = self.data.xpos[self.obj_body_id].astype(np.float32)
        tgt = self.data.site_xpos[self.target_site_id].astype(np.float32)
        tips = np.stack([self.data.site_xpos[sid] for sid in self.tip_site_ids], axis=0).astype(np.float32)
        tip_to_obj = (tips - obj[None, :]).ravel()
        tip_to_palm = (tips - palm[None, :]).ravel()
        raw_tch = np.maximum(0.0, self.data.sensordata[self.all_tch_ids]).astype(np.float32)
        tch = np.log1p(raw_tch)
        return np.concatenate(
            [qpos, qvel, palm, obj - palm, tgt - obj, tgt - palm, tip_to_obj, tip_to_palm, tch], axis=0
        ).astype(np.float32)

    def step(self, action):
        self._step_count += 1
        a_raw = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        # Smooth compliant low-pass execution filter (0.80 / 0.20)
        a_smooth = 0.80 * self.prev_action + 0.20 * a_raw
        self.prev_action = a_smooth.copy()

        self.data.ctrl[:] = self.act_mean + a_smooth * self.act_rng
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        obs = self._get_flat_obs()
        obj = self.data.xpos[self.obj_body_id].ravel()
        palm = self.data.site_xpos[self.palm_site_id].ravel()
        tgt = self.data.site_xpos[self.target_site_id].ravel()
        tips = np.stack([self.data.site_xpos[sid] for sid in self.tip_site_ids], axis=0)
        raw_tch = np.maximum(0.0, self.data.sensordata[self.all_tch_ids])

        grasp_goal = obj + GRASP_OFFSET
        d_reach = float(np.linalg.norm(palm - grasp_goal))
        d_place = float(np.linalg.norm(obj - tgt))
        tip_dists = np.linalg.norm(tips - obj[None, :], axis=1)

        f_names = ("Thumb", "Index", "Middle", "Ring", "Little")
        f_forces = np.array([float(raw_tch[self.finger_tch_pos[f]].max()) for f in f_names], dtype=np.float32)
        f_touch = (f_forces > 0.15).astype(np.float32)
        n_touch = float(f_touch.sum())
        c_opp = float((f_touch[0] > 0.5) and (f_touch[1:].sum() >= 2.0) and (d_reach < 0.075))

        qpos = self.data.qpos[:30]
        f_flex = np.array([float(np.mean(np.maximum(0.0, qpos[self.finger_flex_qpos[f]] - 0.25))) for f in f_names])

        in_range = float(d_reach < 0.075)
        h_lift = float(np.clip((obj[2] - 0.088) / 0.12, 0.0, 1.0))
        held_lift = float((obj[2] > 0.108) and (d_reach < 0.090))
        deliver_dense = 1.0 - float(np.tanh(3.5 * d_place))
        is_success = float((d_place < 0.09) and (obj[2] > 0.13) and (d_reach < 0.11))
        is_precise = float((d_place < 0.05) and (obj[2] > 0.13) and (d_reach < 0.11))

        # Global task reward R_task (used for all evaluation + Zhuge Liang + Team-R ablation)
        r_task = (
            -1.8 * d_reach
            - 0.15 * (1.0 - in_range) * float(f_flex.mean())
            + in_range * (0.30 * (n_touch / 5.0) + 0.45 * c_opp - 0.6 * float(tip_dists.mean()))
            + 6.0 * h_lift * float(d_reach < 0.090)
            + held_lift * (8.0 * deliver_dense + 10.0 * is_success + 10.0 * is_precise)
        )

        # Biomechanical subsystem-decomposed rewards for 7 heterogeneous specialists
        r_transport = (
            -2.0 * d_reach
            + 6.0 * h_lift * float(d_reach < 0.090)
            + held_lift * (9.0 * deliver_dense + 10.0 * is_success + 10.0 * is_precise)
        )
        local_rews = np.zeros(7, dtype=np.float32)
        local_rews[0] = r_transport  # Arm
        local_rews[1] = r_transport  # Wrist
        for fi in range(5):
            r_f = (
                -0.25 * (1.0 - in_range) * f_flex[fi]
                + in_range * (-1.8 * float(tip_dists[fi]) + 0.40 * float(f_touch[fi]) + 0.60 * c_opp)
                + 5.0 * h_lift * float(d_reach < 0.090)
                + held_lift * (5.0 * deliver_dense + 8.0 * is_success + 8.0 * is_precise)
            )
            local_rews[2 + fi] = r_f

        trunc = self._step_count >= self.max_steps
        info = {
            "is_success": np.float32(is_success),
            "grasp_lift": np.float32((obj[2] > 0.135) and (d_reach < 0.095)),  # genuinely lifted >4.7cm above pedestal!
            "place_err_cm": float(d_place * 100.0),
            "obj_z_cm": float(max(0.0, (obj[2] - 0.088) * 100.0)),  # lift height above pedestal (cm)
            "n_touch": int(n_touch),
            "c_opp": int(c_opp),
            "lr0": float(local_rews[0]),
            "lr1": float(local_rews[1]),
            "lr2": float(local_rews[2]),
            "lr3": float(local_rews[3]),
            "lr4": float(local_rews[4]),
            "lr5": float(local_rews[5]),
            "lr6": float(local_rews[6]),
        }
        return obs, float(r_task), False, trunc, info

    def close(self):
        pass


class PickPlaceSlicer:
    """Slices 123-dim LP global state into 7 heterogeneous embodied agent observations & 30-DoF actions."""

    def __init__(self, device: torch.device = torch.device("cpu")):
        self.task_name = "LP"
        self.partition = "7agent_lp"
        self.device = device
        self.agent_names = list(AGENT_NAMES_LP)
        self.N = len(self.agent_names)
        self.total_act_dim = 30
        self.global_dim = 123

        probe = AdroitCobblersPickAndPlaceEnv(eval_mode=True)
        act_names = [probe.model.actuator(i).name for i in range(probe.model.nu)]
        short = [n.split("A_")[-1] for n in act_names]
        self.act_idx_dict = {a: [short.index(j) for j in joints] for a, joints in ACT_PARTITION_LP.items()}
        self.act_idx_list = [self.act_idx_dict[a] for a in self.agent_names]
        self.act_dims = [len(ix) for ix in self.act_idx_list]
        assert sum(self.act_dims) == 30

        self.tch_idx_list = [
            [102 + probe.all_tch_names.index(sn) for sn in TOUCH_PARTITION_LP[a]]
            for a in self.agent_names
        ]
        probe.close()

        self.act_idx_t = [torch.tensor(ix, dtype=torch.long, device=device) for ix in self.act_idx_list]
        self.tch_idx_t = [torch.tensor(ix, dtype=torch.long, device=device) for ix in self.tch_idx_list]

        dummy = torch.zeros(1, self.global_dim, device=device)
        self.local_obs_dims = [x.shape[1] for x in self.slice_obs(dummy)]

    def slice_obs(self, flat_obs: torch.Tensor) -> List[torch.Tensor]:
        qpos = flat_obs[:, 0:30]
        qvel = flat_obs[:, 30:60]
        palm = flat_obs[:, 60:63]
        obj_minus_palm = flat_obs[:, 63:66]
        tgt_minus_obj = flat_obs[:, 66:69]
        tgt_minus_palm = flat_obs[:, 69:72]
        tip_to_obj = flat_obs[:, 72:87].view(-1, 5, 3)
        tip_to_palm = flat_obs[:, 87:102].view(-1, 5, 3)

        outs: List[torch.Tensor] = []
        for i, name in enumerate(self.agent_names):
            jix = self.act_idx_t[i]
            tix = self.tch_idx_t[i]
            if name == "Arm":
                outs.append(torch.cat([qpos[:, jix], qvel[:, jix], palm, obj_minus_palm, tgt_minus_obj, tgt_minus_palm, flat_obs[:, tix]], dim=1))
            elif name == "Wrist":
                outs.append(torch.cat([qpos[:, jix], qvel[:, jix], palm, obj_minus_palm, tgt_minus_palm, flat_obs[:, tix]], dim=1))
            elif name == "Thumb":
                outs.append(torch.cat([qpos[:, jix], qvel[:, jix], tip_to_obj[:, 0, :], obj_minus_palm, tip_to_palm[:, 0, :], flat_obs[:, tix]], dim=1))
            else:
                fi = i - 2  # Index=1, Middle=2, Ring=3, Little=4 inside tip_to_palm (NO camera vision!)
                outs.append(torch.cat([qpos[:, jix], qvel[:, jix], tip_to_palm[:, fi, :], flat_obs[:, tix]], dim=1))
        return outs


def make_lp_vec_env(num_envs: int, seed: int = 0, eval_mode: bool = False):
    class SimpleLPBatchEnv:
        def __init__(self, n, s0, ev_mode):
            self.envs = [AdroitCobblersPickAndPlaceEnv(max_steps=110, eval_mode=ev_mode) for _ in range(n)]
            self.num_envs = n
            for i, e in enumerate(self.envs):
                e.action_space.seed(s0 + i)

        def reset(self, seed=None):
            obs_l = []
            for i, e in enumerate(self.envs):
                o, _ = e.reset(seed=(None if seed is None else seed + i))
                obs_l.append(o)
            return np.stack(obs_l, axis=0), {}

        def step(self, actions):
            obs_l, rew_l, tm_l, tr_l = [], [], [], []
            succ_l, lift_l, err_l, lr_l = [], [], [], []
            for i, e in enumerate(self.envs):
                o, r, tm, tr, info = e.step(actions[i])
                succ_l.append(info["is_success"])
                lift_l.append(info["grasp_lift"])
                err_l.append(info["place_err_cm"])
                lr_l.append([info[f"lr{k}"] for k in range(7)])
                if tm or tr:
                    o, _ = e.reset()
                obs_l.append(o); rew_l.append(r); tm_l.append(tm); tr_l.append(tr)
            infos = {
                "is_success": np.asarray(succ_l, dtype=np.float32),
                "grasp_lift": np.asarray(lift_l, dtype=np.float32),
                "place_err_cm": np.asarray(err_l, dtype=np.float32),
                "local_rewards": np.asarray(lr_l, dtype=np.float32),
            }
            return (
                np.stack(obs_l, axis=0),
                np.asarray(rew_l, dtype=np.float32),
                np.asarray(tm_l, dtype=bool),
                np.asarray(tr_l, dtype=bool),
                infos,
            )

        def close(self):
            for e in self.envs:
                e.close()

    return SimpleLPBatchEnv(num_envs, seed, eval_mode)


if __name__ == "__main__":
    sl = PickPlaceSlicer()
    print("LP Pedestal-Cube slicer ok:", sl.agent_names, "obs_dims=", sl.local_obs_dims, "edges=", len(directed_edges_lp("anatomical")))
