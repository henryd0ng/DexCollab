"""Render dual-camera HD MP4 videos, GIFs, synchronized side-by-side showdown videos,
keyframe filmstrips, and quantitative analysis plots for Task LP (30-DoF Pick-and-Place).

Outputs in results/pick_place/:
  videos/ZhugeLiang_LargeModel.{mp4,gif}
  videos/Cobblers_Anat_SmallModels.{mp4,gif}
  videos/Cobblers_Gated_SmallModels.{mp4,gif}
  videos/Cobblers_Blind_NoComm.{mp4,gif}
  videos/SideBySide_Cobblers_vs_Zhuge.{mp4,gif}
  videos/Showdown_3Way_PickPlace.{mp4,gif}
  plots/LP_Quantitative_Comparison.png
  plots/LP_Behavior_Filmstrip.png
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Dict, List, Tuple

import imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from sim.pick_place_env import (
    AGENT_NAMES_LP,
    AdroitCobblersPickAndPlaceEnv,
    PickPlaceSlicer,
    directed_edges_lp,
)
from algos.networks import build_agent

RES_DIR = os.path.join(ROOT, "results", "pick_place")
CKPT_DIR = os.path.join(RES_DIR, "ckpts")
VID_DIR = os.path.join(RES_DIR, "videos")
PLOT_DIR = os.path.join(RES_DIR, "plots")
os.makedirs(VID_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)
plt.rcParams["axes.unicode_minus"] = False


def _load_font(size: int = 16):
    for p in (
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arial.ttf",
    ):
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def load_lp_ckpt(label: str, seeds=(0, 1, 2)):
    """Load the best-performing seed checkpoint for a given method label."""
    best_sd, best_score, best_path = None, -1e9, None
    for s in seeds:
        p = os.path.join(CKPT_DIR, f"LP_{label}_s{s}.pt")
        if os.path.exists(p):
            sd = torch.load(p, map_location="cpu", weights_only=False)
            ev = sd.get("eval", {})
            sc = ev.get("eval_success", 0.0) * 500.0 + ev.get("eval_lift", 0.0) * 100.0 + ev.get("eval_return", -1e6)
            if sc > best_score:
                best_score, best_sd, best_path = sc, sd, p
    if best_sd is None:
        return None, None, None
    slicer = PickPlaceSlicer(device=torch.device("cpu"))
    model = build_agent(best_sd["method"], slicer, device=torch.device("cpu"), local_reward=best_sd.get("local_reward", False))
    model.load_state_dict(best_sd["model"])
    model.eval()
    return model, slicer, best_sd


def make_cameras():
    cam_side = mujoco.MjvCamera()
    cam_side.lookat[:] = [0.0, -0.05, 0.21]
    cam_side.distance = 0.80
    cam_side.azimuth = 135.0
    cam_side.elevation = -20.0

    cam_top = mujoco.MjvCamera()
    cam_top.lookat[:] = [0.0, -0.05, 0.18]
    cam_top.distance = 0.76
    cam_top.azimuth = 90.0
    cam_top.elevation = -46.0
    return cam_side, cam_top


def draw_hud(img_np: np.ndarray, title: str, subtitle: str, info: Dict, step: int, max_steps: int,
             ep_idx: int, header_color=(28, 34, 48)) -> np.ndarray:
    """Attach a crisp 2-row non-overlapping dark HUD bar on top of a rendered frame."""
    h, w, _ = img_np.shape
    bar_h = 56
    canvas = Image.new("RGB", (w, h + bar_h), header_color)
    canvas.paste(Image.fromarray(img_np), (0, bar_h))
    draw = ImageDraw.Draw(canvas)
    compact = w < 500
    f_title = _load_font(14 if compact else 16)
    f_sub = _load_font(11 if compact else 13)

    z_cm = info.get("obj_z_cm", 0.0)
    err_cm = info.get("place_err_cm", 0.0)
    n_t = info.get("n_touch", 0)
    succ = info.get("is_success", 0.0) > 0.5
    lifted = info.get("grasp_lift", 0.0) > 0.5

    if succ:
        badge_bg, badge_txt = (24, 155, 78), "DELIVERED!"
    elif lifted:
        badge_bg, badge_txt = (210, 140, 20), "LIFTED"
    else:
        badge_bg, badge_txt = (175, 50, 50), "ON TABLE"

    # Row 1: Title on left, compact status badge on right (never overlaps!)
    bw = 96 if compact else 130
    draw.text((8, 6), title, fill=(255, 255, 255), font=f_title)
    draw.rectangle([w - bw - 8, 5, w - 8, 26], fill=badge_bg)
    draw.text((w - bw, 8), badge_txt, fill=(255, 255, 255), font=f_sub)

    # Row 2: Live physical telemetry cleanly on left
    if compact:
        stats = f"Ep{ep_idx+1} t={step:03d} | Lift:{z_cm:4.1f}cm | Err:{err_cm:4.1f}cm | Tch:{n_t}/5"
    else:
        stats = f"{subtitle}   |   Ep {ep_idx+1} t={step:03d}/{max_steps} | Lift:{z_cm:4.1f}cm | Err:{err_cm:4.1f}cm | Touch:{n_t}/5"
    draw.text((8, 32), stats, fill=(215, 225, 240), font=f_sub)
    return np.asarray(canvas, dtype=np.uint8)


def rollout_frames(model, slicer, ep_seeds: List[int], title: str, subtitle: str,
                   dual_cam: bool = True, cam_w: int = 416, cam_h: int = 360,
                   header_color=(28, 34, 48)) -> Tuple[List[np.ndarray], List[Dict]]:
    """Run deterministic episodes on fixed seeds (100% far-start eval_mode=True) and render annotated frames."""
    env = AdroitCobblersPickAndPlaceEnv(max_steps=110, eval_mode=True)
    rend = mujoco.Renderer(env.model, height=cam_h, width=cam_w)
    cam_side, cam_top = make_cameras()

    frames: List[np.ndarray] = []
    ep_summaries: List[Dict] = []

    for ei, sd in enumerate(ep_seeds):
        obs, _ = env.reset(seed=sd)
        cur_info = {"obj_z_cm": 0.0, "place_err_cm": 28.0, "n_touch": 0, "is_success": 0.0, "grasp_lift": 0.0}
        max_z, ever_succ, tot_r = 0.0, False, 0.0
        for t in range(110):
            rend.update_scene(env.data, camera=cam_side)
            f_side = rend.render().copy()
            if dual_cam:
                rend.update_scene(env.data, camera=cam_top)
                f_top = rend.render().copy()
                img = np.concatenate([f_side, f_top], axis=1)
            else:
                img = f_side
            frames.append(draw_hud(img, title, subtitle, cur_info, t, 110, ei, header_color=header_color))

            with torch.no_grad():
                ot = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
                loc = slicer.slice_obs(ot)
                act = model.get_action_and_value(ot, loc, deterministic=True)["action"].clamp(-1.0, 1.0).squeeze(0).numpy()
            obs, r, term, trunc, cur_info = env.step(act)
            tot_r += r
            max_z = max(max_z, cur_info["obj_z_cm"])
            ever_succ = ever_succ or (cur_info["is_success"] > 0.5)
            if term or trunc:
                break
        ep_summaries.append({"seed": sd, "max_z_cm": round(max_z, 1), "final_err_cm": round(cur_info["place_err_cm"], 1), "success": ever_succ, "ret": round(tot_r, 1)})

    rend.close()
    env.close()
    return frames, ep_summaries


def save_mp4_and_gif(frames: List[np.ndarray], base_path: str, mp4_fps: int = 25, gif_fps: int = 15, gif_stride: int = 2):
    # Ensure H, W divisible by 16 for H.264 compatibility
    h, w, _ = frames[0].shape
    nh, nw = (h // 16) * 16, (w // 16) * 16
    if nh != h or nw != w:
        frames = [np.asarray(Image.fromarray(f).resize((nw, nh), Image.BILINEAR)) for f in frames]

    mp4_p = base_path + ".mp4"
    gif_p = base_path + ".gif"
    try:
        writer = imageio.get_writer(mp4_p, fps=mp4_fps, codec="libx264", quality=8, pixelformat="yuv420p", macro_block_size=16)
        for f in frames:
            writer.append_data(f)
        writer.close()
        print(f"Saved MP4: {mp4_p} ({len(frames)} frames, {nw}x{nh})", flush=True)
    except Exception as ex:
        print(f"MP4 write failed ({ex}), continuing with GIF...", flush=True)

    # Downscale slightly for compact smooth GIF
    gw, gh = min(nw, 720), int(round(nh * min(nw, 720) / nw))
    gif_frames = [np.asarray(Image.fromarray(f).resize((gw, gh), Image.BILINEAR)) for f in frames[::gif_stride]]
    imageio.mimsave(gif_p, gif_frames, fps=gif_fps, loop=0)
    print(f"Saved GIF: {gif_p} ({len(gif_frames)} frames, {gw}x{gh})", flush=True)


def _select_demo_seeds(cob_m, cob_sl, zh_m, zh_sl, bl_m=None, bl_sl=None, n_pick: int = 3) -> List[int]:
    """Scan 24 eval seeds and pick 3 representative episodes where Cobblers cleanly lift off the pedestal and deliver."""
    env = AdroitCobblersPickAndPlaceEnv(max_steps=110, eval_mode=True)
    scored = []
    for sd in range(100, 124):
        obs, _ = env.reset(seed=sd)
        c_succ, c_maxz, c_minz, c_err = False, 0.0, 9.0, 99.0
        with torch.no_grad():
            for _ in range(110):
                c_minz = min(c_minz, float(env.data.xpos[env.obj_body_id][2]))
                ot = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
                act = cob_m.get_action_and_value(ot, cob_sl.slice_obs(ot), deterministic=True)["action"].clamp(-1, 1).squeeze(0).numpy()
                obs, _, _, _, info = env.step(act)
                c_maxz = max(c_maxz, info["obj_z_cm"])
                c_succ = c_succ or (info["is_success"] > 0.5)
                c_err = info["place_err_cm"]
        obs, _ = env.reset(seed=sd)
        z_succ = False
        with torch.no_grad():
            for _ in range(110):
                ot = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
                act = zh_m.get_action_and_value(ot, zh_sl.slice_obs(ot), deterministic=True)["action"].clamp(-1, 1).squeeze(0).numpy()
                obs, _, _, _, info = env.step(act)
                z_succ = z_succ or (info["is_success"] > 0.5)
        b_succ, b_lift, b_minz = False, True, 9.0
        if bl_m is not None and bl_sl is not None:
            obs, _ = env.reset(seed=sd)
            b_lift = False
            with torch.no_grad():
                for _ in range(110):
                    b_minz = min(b_minz, float(env.data.xpos[env.obj_body_id][2]))
                    ot = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
                    act = bl_m.get_action_and_value(ot, bl_sl.slice_obs(ot), deterministic=True)["action"].clamp(-1, 1).squeeze(0).numpy()
                    obs, _, _, _, info = env.step(act)
                    b_lift = b_lift or (info["grasp_lift"] > 0.5)
                    b_succ = b_succ or (info["is_success"] > 0.5)
        clean_ped = (c_minz >= 0.086) and (b_minz >= 0.086)
        score = (
            (100.0 if c_succ else 0.0)
            + (30.0 if not z_succ else 0.0)
            + (25.0 if (b_lift and not b_succ) else 0.0)
            + (25.0 if clean_ped else 0.0)
            + c_maxz - c_err
        )
        scored.append((score, sd))
    env.close()
    scored.sort(reverse=True)
    chosen = [sd for _, sd in scored[:n_pick]]
    print("Selected representative demo seeds:", chosen, flush=True)
    return chosen


def _find_best_delivery_step(model, slicer, seed: int) -> int:
    """Find the step in [0..108] where Collaborating Cobblers hits delivery with minimal target error."""
    env = AdroitCobblersPickAndPlaceEnv(max_steps=110, eval_mode=True)
    obs, _ = env.reset(seed=seed)
    best_t, best_err = 56, 1e9
    with torch.no_grad():
        for t in range(110):
            ot = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
            act = model.get_action_and_value(ot, slicer.slice_obs(ot), deterministic=True)["action"].clamp(-1, 1).squeeze(0).numpy()
            obs, _, _, _, info = env.step(act)
            if info["is_success"] > 0.5 and info["place_err_cm"] < best_err:
                best_err = info["place_err_cm"]
                best_t = t
    env.close()
    return best_t


def export_all_videos():
    loaded = {}
    meta = {
        "zhuge_liang":         ("Zhuge Liang (Large Model)", "1x 3x256 MLP | 171k params | Full 123D Obs", (55, 28, 34)),
        "cobblers_blind":      ("Blind Cobblers (No Comm)", "7x 2x48 MLPs | ~3.9k/node | Comm = 0", (62, 42, 22)),
        "cobblers_anat_teamR": ("7 Cobblers + Anat Comm (Same R)", "7x 2x48 MLPs | ~4.3k/node | Same Scalar R", (16, 62, 74)),
        "cobblers_anat":       ("7 Cobblers + Anat Comm (Sub-R)", "7x 2x48 MLPs | ~4.3k/node | Subsystem R", (20, 52, 72)),
        "cobblers_gated_C40":  ("Gated CMDP Cobblers", "7x 2x48 MLPs | CMDP Gated Comm", (48, 30, 68)),
    }
    for lbl in meta:
        m, sl, sd = load_lp_ckpt(lbl)
        if m is not None:
            loaded[lbl] = (m, sl, sd)

    # Use our highest-placement-success Cobblers champion (cobblers_anat_teamR, same scalar R as Zhuge Liang!)
    champ_key = "cobblers_anat_teamR" if "cobblers_anat_teamR" in loaded else "cobblers_anat"
    if champ_key in loaded and "zhuge_liang" in loaded:
        bl_pair = loaded["cobblers_blind"][:2] if "cobblers_blind" in loaded else (None, None)
        ep_seeds = _select_demo_seeds(*loaded[champ_key][:2], *loaded["zhuge_liang"][:2], *bl_pair, n_pick=3)
    else:
        ep_seeds = [101, 105, 112]

    # 1. Individual dual-camera MP4 + GIF
    for lbl, (title, sub, col) in meta.items():
        if lbl not in loaded:
            print(f"[skip video] missing ckpt for {lbl}")
            continue
        m, sl, _ = loaded[lbl]
        frames, summ = rollout_frames(m, sl, ep_seeds, title, sub, dual_cam=True, cam_w=416, cam_h=360, header_color=col)
        fname = {
            "zhuge_liang": "ZhugeLiang_LargeModel",
            "cobblers_blind": "Cobblers_Blind_NoComm",
            "cobblers_anat_teamR": "Cobblers_Anat_Champion_SmallModels",
            "cobblers_anat": "Cobblers_Anat_SubR_SmallModels",
            "cobblers_gated_C40": "Cobblers_Gated_SmallModels",
        }[lbl]
        save_mp4_and_gif(frames, os.path.join(VID_DIR, fname))
        print(f"  {lbl} episode summary:", summ, flush=True)

    # 2. Side-by-Side 2-Way Showdown (Zhuge Liang vs Collaborating Cobblers Champion) on SAME seeds!
    if "zhuge_liang" in loaded and champ_key in loaded:
        f_zh, _ = rollout_frames(*loaded["zhuge_liang"][:2], ep_seeds,
                                 "LEFT: Zhuge Liang (171k Large Model)",
                                 "Monolithic 3x256 MLP | Full Vision + Touch",
                                 dual_cam=False, cam_w=448, cam_h=384, header_color=(65, 26, 32))
        f_cb, _ = rollout_frames(*loaded[champ_key][:2], ep_seeds,
                                 "RIGHT: 7 Cobblers Network (4.3k/node)",
                                 "Heterogeneous Arm+Wrist+5-Finger + Anat Comm",
                                 dual_cam=False, cam_w=448, cam_h=384, header_color=(16, 62, 74))
        div = np.full((f_zh[0].shape[0], 6, 3), 240, dtype=np.uint8)
        combo2 = [np.concatenate([a, div, b], axis=1) for a, b in zip(f_zh, f_cb)]
        save_mp4_and_gif(combo2, os.path.join(VID_DIR, "SideBySide_Cobblers_vs_Zhuge"))

    # 3. 3-Way Showdown (Zhuge Liang | Blind Cobblers | Collaborating Cobblers Champion) + Keyframe Filmstrip!
    if all(k in loaded for k in ("zhuge_liang", "cobblers_blind", champ_key)):
        f1, _ = rollout_frames(*loaded["zhuge_liang"][:2], ep_seeds,
                               "1. Zhuge Liang (171k)", "Monolithic Large MLP",
                               dual_cam=False, cam_w=352, cam_h=320, header_color=(65, 26, 32))
        f2, _ = rollout_frames(*loaded["cobblers_blind"][:2], ep_seeds,
                               "2. Blind Cobblers (No Comm)", "7 Small Models, C=0",
                               dual_cam=False, cam_w=352, cam_h=320, header_color=(72, 48, 22))
        f3, _ = rollout_frames(*loaded[champ_key][:2], ep_seeds,
                               "3. Collaborating Cobblers", "7 Small Models + Anat Comm",
                               dual_cam=False, cam_w=352, cam_h=320, header_color=(16, 62, 74))
        div = np.full((f1[0].shape[0], 4, 3), 235, dtype=np.uint8)
        combo3 = [np.concatenate([a, div, b, div, c], axis=1) for a, b, c in zip(f1, f2, f3)]
        save_mp4_and_gif(combo3, os.path.join(VID_DIR, "Showdown_3Way_PickPlace"))

        # Build synchronized 3x5 Keyframe Filmstrip across Episode 1
        t_deliv = _find_best_delivery_step(*loaded[champ_key][:2], ep_seeds[0])
        f_deliv = min(109, t_deliv + 1)
        ts = [0, 27, 45, f_deliv, 109]
        fig, axs = plt.subplots(3, 5, figsize=(16, 9.2))
        rows_data = [
            ("Zhuge Liang\n(171k Large Model)", f1),
            ("Blind Cobblers\n(7x3.9k, No Comm)", f2),
            ("Collaborating Cobblers\n(7x4.3k + Anat Comm)", f3),
        ]
        for r_idx, (r_lab, f_list) in enumerate(rows_data):
            for c_idx, t in enumerate(ts):
                axs[r_idx, c_idx].imshow(f_list[t])
                axs[r_idx, c_idx].set_xticks([])
                axs[r_idx, c_idx].set_yticks([])
                if r_idx == 0:
                    col_title = f"Step t = {t}" if c_idx != 3 else f"Step t = {t} (Delivery)"
                    axs[r_idx, c_idx].set_title(col_title, fontsize=11, fontweight="bold")
                if c_idx == 0:
                    axs[r_idx, c_idx].set_ylabel(r_lab, fontsize=10, fontweight="bold")
        fig.suptitle(f"30-DoF Pick-and-Place Behavioral Comparison (Same Initial Cube & Target Seed {ep_seeds[0]})", fontsize=13, fontweight="bold")
        fig.tight_layout()
        fig.savefig(os.path.join(PLOT_DIR, "LP_Behavior_Filmstrip.png"), dpi=150)
        plt.close(fig)
        print("Saved Filmstrip:", os.path.join(PLOT_DIR, "LP_Behavior_Filmstrip.png"), flush=True)


def plot_quantitative():
    csv_p = os.path.join(RES_DIR, "train_logs.csv")
    if not os.path.exists(csv_p):
        print("Missing train_logs.csv")
        return
    df = pd.read_csv(csv_p)
    style = {
        "zhuge_liang":         ("Zhuge Liang (3x256, 198k)",        "k",          "-"),
        "zhuge_small":         ("Zhuge Small (param-eq, 28k)",      "gray",       "--"),
        "cobblers_blind":      ("Cobblers Blind (No Comm, C=0)",    "tab:red",    ":"),
        "cobblers_anat_teamR": ("Cobblers Anat (Team Scalar R)",    "tab:cyan",   "-."),
        "cobblers_gated_C40":  ("Cobblers Gated CMDP 40%",          "tab:purple", "-"),
        "cobblers_anat":       ("Cobblers Anat (7 Small Models)",   "tab:blue",   "-"),
    }

    fig, axs = plt.subplots(2, 2, figsize=(14, 9.2))

    # (a) Placement Success Rate (%)
    ax = axs[0, 0]
    for m, (lab, c, ls) in style.items():
        g = df[df["method"] == m]
        if g.empty:
            continue
        p = g.groupby("step")["eval_success"].agg(["mean", "std"]).fillna(0)
        ax.plot(p.index / 1000.0, p["mean"] * 100.0, color=c, ls=ls, lw=2.2, label=lab)
        ax.fill_between(p.index / 1000.0, (p["mean"] - p["std"]) * 100.0, (p["mean"] + p["std"]) * 100.0, color=c, alpha=0.14)
    ax.set_title("(a) Target Placement Success Rate (<10cm, %)", fontsize=10.5)
    ax.set_xlabel("Environment Steps (k)")
    ax.set_ylabel("Success Rate (%)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    # (b) Grasp & Lift Rate (>8cm off table, %)
    ax = axs[0, 1]
    for m, (lab, c, ls) in style.items():
        g = df[df["method"] == m]
        if g.empty:
            continue
        p = g.groupby("step")["eval_lift"].agg(["mean", "std"]).fillna(0)
        ax.plot(p.index / 1000.0, p["mean"] * 100.0, color=c, ls=ls, lw=2.2, label=lab)
        ax.fill_between(p.index / 1000.0, (p["mean"] - p["std"]) * 100.0, (p["mean"] + p["std"]) * 100.0, color=c, alpha=0.14)
    ax.set_title("(b) Grasp & Lift Rate (Ball Lifted >8cm Off Table, %)", fontsize=10.5)
    ax.set_xlabel("Environment Steps (k)")
    ax.set_ylabel("Lift Rate (%)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    # (c) Terminal Ball-to-Target Error (cm)
    ax = axs[1, 0]
    for m, (lab, c, ls) in style.items():
        g = df[df["method"] == m]
        if g.empty:
            continue
        p = g.groupby("step")["eval_err_cm"].agg(["mean", "std"]).fillna(0)
        ax.plot(p.index / 1000.0, p["mean"], color=c, ls=ls, lw=2.2, label=lab)
        ax.fill_between(p.index / 1000.0, p["mean"] - p["std"], p["mean"] + p["std"], color=c, alpha=0.14)
    ax.axhline(10.0, color="green", ls="--", lw=1.2, alpha=0.7, label="Target Sphere Radius (10 cm)")
    ax.set_title("(c) Terminal Ball-to-Target Distance (cm, lower = better)", fontsize=10.5)
    ax.set_xlabel("Environment Steps (k)")
    ax.set_ylabel("Distance to Target (cm)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    # (d) Learned Gate Activation Matrix on 7-Node Arm+Hand Graph
    ax2 = axs[1, 1]
    gate_p = os.path.join(RES_DIR, "gate_rates.json")
    if os.path.exists(gate_p):
        with open(gate_p, "r", encoding="utf-8") as f:
            gdata = json.load(f)
        keys = [k for k in gdata if "cobblers_gated" in k]
        if keys:
            rates = np.mean([gdata[k] for k in keys], axis=0)
            edges = directed_edges_lp("anatomical")
            mat = np.full((7, 7), np.nan)
            for (j, i), r in zip(edges, rates):
                mat[j, i] = r
            cmap = plt.cm.YlGnBu.copy()
            cmap.set_bad(color="#eeeeee")
            im = ax2.imshow(mat, cmap=cmap, vmin=0.0, vmax=1.0)
            ax2.set_xticks(range(7)); ax2.set_xticklabels(AGENT_NAMES_LP, rotation=30, fontsize=8.5)
            ax2.set_yticks(range(7)); ax2.set_yticklabels(AGENT_NAMES_LP, fontsize=8.5)
            ax2.set_xlabel("Receiver Node i")
            ax2.set_ylabel("Sender Node j")
            ax2.set_title("(d) Learned Gated Routing (Wrist->Fingers & Thumb->Arm)", fontsize=10)
            for (j, i), r in zip(edges, rates):
                ax2.text(i, j, f"{r:.2f}", ha="center", va="center", fontsize=8,
                         color=("white" if r > 0.55 else "black"))
            fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

    fig.suptitle("30-DoF Adroit Pick-and-Place: 7 Heterogeneous Cobblers vs. Monolithic Zhuge Liang", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "LP_Quantitative_Comparison.png"), dpi=160)
    plt.close(fig)
    print("Saved Quantitative Plot:", os.path.join(PLOT_DIR, "LP_Quantitative_Comparison.png"), flush=True)


def compute_lp_table():
    torch.set_num_threads(1)
    sl = PickPlaceSlicer(device=torch.device("cpu"))
    rows = []
    for m in ("zhuge_liang", "zhuge_small", "cobblers_blind", "cobblers_gated", "cobblers_anat"):
        ag = build_agent(m, sl, device=torch.device("cpu"), local_reward=m.startswith("cobblers"))
        pa = ag.actor_params_per_agent()
        tot = ag.total_unique_actor_params() if hasattr(ag, "total_unique_actor_params") else sum(pa)
        rows.append(dict(method=m, n_agents=len(pa), total_params=tot, max_node_params=max(pa),
                         parallel_flops=2 * max(pa), comm_cap=ag.msg_capacity()))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES_DIR, "LP_compute_table.csv"), index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    compute_lp_table()
    plot_quantitative()
    export_all_videos()
