"""Reproduce the LAV2/LAV60 experiments in the week-9 report.

Run from the LAV2 tutorial environment:
    uv run python ../submissions/.../实验脚本/run_lav2_experiments.py
The script never edits the tutorial source files; XML variants are generated
under the report folder's _work directory.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from lav2.controller.mixer import Mixer
from lav2.controller.pid import FlightController
from lav2.controller.run import _quat_to_euler
from lav2.dynamics.params import VehicleParams
from lav2.dynamics.rotor import RotorDynamics

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1]
DATA = OUT / "数据"
VARIANTS = OUT / "_work" / "variants"
SRC = ROOT / "LAV2-tutorial/lav2/assets/mjcf"
ORIG_XML = (SRC / "LAV2.xml").read_text(encoding="utf-8")
ORIG_SCENE = (SRC / "scene.xml").read_text(encoding="utf-8")

COL = {
    "base": "#2457C6",
    "a": "#D9485F",
    "mass": "#E07A2D",
    "inertia": "#7A4FD0",
    "imu": "#D97706",
    "rot": "#168E86",
    "target": "#222222",
    "gray": "#6B7280",
}
plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "font.size": 10.5,
    "axes.titlesize": 12.5,
    "axes.labelsize": 10.5,
    "legend.fontsize": 9.2,
    "axes.edgecolor": "#4B5563",
    "axes.linewidth": 0.8,
    "grid.color": "#D6DCE5",
    "grid.linewidth": 0.65,
    "figure.dpi": 200,
    "savefig.dpi": 220,
})

T0 = np.array([1.0, 1.0, 2.5, 0, 0, 0, 0, 0, 1.0, 0, 0, 0], dtype=float)
T1 = np.array([3.0, -2.0, 3.5, 0, 0, 0, 0, 0, np.pi / 2, 0, 0, 0], dtype=float)
HOVER = np.array([0.0, 0.0, 1.5, 0, 0, 0, 0, 0, 0.0, 0, 0, 0], dtype=float)
SWITCH = np.array([3.0, 2.0, 3.5, 0, 0, 0, 0, 0, np.pi / 2, 0, 0, 0], dtype=float)
DESCENT = np.array([0.0, 0.0, 0.8, 0, 0, 0, 0, 0, 0.0, 0, 0, 0], dtype=float)
EVAL_MASK = [1, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0]


def variant(name: str, replacements: list[tuple[str, str]]) -> Path:
    """Create a temporary scene identical to the original except for the edits."""
    dest = VARIANTS / name
    if dest.exists():
        shutil.rmtree(dest)
    (dest / "meshes").mkdir(parents=True)
    for mesh in (SRC / "meshes").iterdir():
        os.link(mesh, dest / "meshes" / mesh.name)
    text = ORIG_XML
    for old, new in replacements:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    (dest / "LAV2.xml").write_text(text, encoding="utf-8")
    (dest / "scene.xml").write_text(ORIG_SCENE, encoding="utf-8")
    return dest / "scene.xml"


def simulate(
    xml_path: Path,
    target: np.ndarray,
    duration: float,
    params: VehicleParams | None = None,
    switch_time: float | None = None,
    switch_target: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Run the same cascade PID + mixer + rotor model as run.py, at 100 Hz."""
    p = params or VehicleParams()
    m = mujoco.MjModel.from_xml_path(str(xml_path))
    d = mujoco.MjData(m)
    mujoco.mj_resetData(m, d)
    mujoco.mj_forward(m, d)
    fc = FlightController(params=p, control_mask=EVAL_MASK)
    mixer = Mixer(params=p)
    rotor = RotorDynamics(params=p)
    fc.reset()
    rotor.reset()
    root = m.body("LAV2").id
    keys = (
        "t", "origin", "sensor", "vel", "rpy", "rpy_body", "angvel", "linacc",
        "cmd", "rpm_cmd", "rpm", "thrust", "torque",
    )
    rec: dict[str, list] = {k: [] for k in keys}
    for _ in range(int(round(duration / p.sim_dt))):
        tgt = (
            switch_target
            if switch_time is not None and d.time >= switch_time - 1e-9
            else target
        )
        state = np.concatenate([
            d.sensor("world_pos").data,
            d.sensor("world_linvel").data,
            _quat_to_euler(d.sensor("world_quat").data),
            d.sensor("body_gyro").data,
        ])
        cmd = fc.update(tgt, state)
        rpm_cmd = mixer.calculate_rotor_commands(cmd)
        out = rotor.update(rpm_cmd)
        for i in range(4):
            d.actuator(f"spin{i + 1}").ctrl[0] = rotor.commands[i] * np.pi / 30
            d.actuator(f"thrust{i + 1}").ctrl[0] = out[i]
            d.actuator(f"torque{i + 1}").ctrl[0] = out[i + 4]
        rec["t"].append(d.time)
        rec["origin"].append(d.xpos[root].copy())
        rec["sensor"].append(d.sensor("world_pos").data.copy())
        rec["vel"].append(d.sensor("world_linvel").data.copy())
        rec["rpy"].append(_quat_to_euler(d.sensor("world_quat").data).copy())
        rec["rpy_body"].append(_quat_to_euler(d.xquat[root]).copy())
        rec["angvel"].append(d.sensor("world_angvel").data.copy())
        rec["linacc"].append(d.sensor("world_linacc").data.copy())
        rec["cmd"].append(cmd.copy())
        rec["rpm_cmd"].append(rpm_cmd.copy())
        rec["rpm"].append(rotor.commands.copy())
        rec["thrust"].append(out[:4].copy())
        rec["torque"].append(out[4:].copy())
        assert np.isfinite(d.qpos).all(), f"non-finite state at t={d.time}"
        mujoco.mj_step(m, d)
    return {k: np.asarray(v) for k, v in rec.items()}


def save_csv(name: str, header: list[str], columns: list[np.ndarray]) -> None:
    np.savetxt(
        DATA / name,
        np.column_stack(columns),
        delimiter=",",
        header=",".join(header),
        comments="",
        fmt="%.9g",
    )


def rlist(x, nd: int = 6):
    return np.round(np.asarray(x, dtype=float), nd).tolist()


def crossing_time(t: np.ndarray, y: np.ndarray, level: float) -> float:
    idx = int(np.argmax(y >= level))
    if idx == 0:
        return float(t[0])
    return float(np.interp(level, [y[idx - 1], y[idx]], [t[idx - 1], t[idx]]))


def style(ax, xlabel="", ylabel="", title="", legend=True):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontweight="bold")
    ax.grid(True, alpha=0.75)
    if legend and ax.get_legend_handles_labels()[0]:
        ax.legend(frameon=False, loc="best")


def model_summary(a: dict[str, np.ndarray], target_xy=(1.0, 1.0)) -> dict:
    rpy_deg = np.degrees(a["rpy"])
    body_deg = np.degrees(a["rpy_body"])
    err = a["origin"][-1, :2] - np.asarray(target_xy)
    return {
        "final_sensor": rlist(a["sensor"][-1]),
        "final_origin": rlist(a["origin"][-1]),
        "xy_error_m": float(np.linalg.norm(err)),
        "xy_error_vector_m": rlist(err),
        "final_rpy_deg": rlist(rpy_deg[-1], 4),
        "final_body_rpy_deg": rlist(body_deg[-1], 4),
        "peak_abs_rpy_deg": rlist(np.max(np.abs(rpy_deg), axis=0), 4),
        "peak_abs_body_rpy_deg": rlist(np.max(np.abs(body_deg), axis=0), 4),
        "final_rpm": rlist(a["rpm"][-1], 2),
        "final_thrust_N": rlist(a["thrust"][-1], 4),
        "final_total_thrust_N": float(a["thrust"][-1].sum()),
        "final_cmd": rlist(a["cmd"][-1], 4),
    }


def rotor_step(params: VehicleParams, command: float, duration: float) -> dict[str, np.ndarray]:
    rotor = RotorDynamics(params)
    n = int(round(duration / params.sim_dt))
    t = np.arange(n + 1) * params.sim_dt
    rpm = np.empty(n + 1)
    thrust = np.empty(n + 1)
    rpm[0] = rotor.commands[0]
    thrust[0] = 4 * params.cT * rotor.commands[0] ** 2
    for k in range(1, n + 1):
        out = rotor.update(np.full(4, command))
        rpm[k] = rotor.commands[0]
        thrust[k] = out[:4].sum()
    return {"t": t, "rpm": rpm, "thrust": thrust}


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    VARIANTS.mkdir(parents=True, exist_ok=True)
    results: dict = {
        "targets": {
            "task_1_1": rlist(T1, 8), "default": rlist(T0, 8), "switch": rlist(SWITCH, 8),
        }
    }
    original_scene = SRC / "scene.xml"

    # ---------------- Task 1.1 ----------------
    a11 = simulate(original_scene, T1, 15.0)
    t = a11["t"]
    sensor = a11["sensor"]
    metrics11 = {}
    for j, axis in enumerate("xyz"):
        values = sensor[:, j]
        target = float(T1[j])
        band = max(0.02 * abs(target), 0.01)
        peak = float(values.max() if target > 0 else values.min())
        ip = int(np.argmax(values) if target > 0 else np.argmin(values))
        outside = np.where(np.abs(values - target) > band)[0]
        metrics11[axis] = {
            "target": target,
            "final": float(values[-1]),
            "steady_mean_last2s": float(values[t >= t[-1] - 2].mean()),
            "peak": peak,
            "peak_time_s": float(t[ip]),
            "signed_overshoot": float((peak - target) if target > 0 else (target - peak)),
            "settle_2pct_s": float(0 if len(outside) == 0 else t[min(int(outside[-1]) + 1, len(t) - 1)]),
        }
    yaw_deg = np.degrees(a11["rpy"][:, 2])
    yaw_peak_i = int(np.argmax(yaw_deg))
    outside = np.where(np.abs(yaw_deg - 90.0) > 1.8)[0]
    metrics11["yaw_deg"] = {
        "target": 90.0, "final": float(yaw_deg[-1]), "peak": float(yaw_deg[yaw_peak_i]),
        "peak_time_s": float(t[yaw_peak_i]), "overshoot_deg": float(yaw_deg[yaw_peak_i] - 90.0),
        "settle_2pct_s": float(0 if len(outside) == 0 else t[min(int(outside[-1]) + 1, len(t) - 1)]),
    }
    metrics11.update({
        "final_origin": rlist(a11["origin"][-1]),
        "final_sensor": rlist(sensor[-1]),
        "max_up_speed_mps": float(a11["vel"][:, 2].max()),
        "max_down_speed_mps": float(a11["vel"][:, 2].min()),
        "max_abs_roll_pitch_deg": rlist(np.degrees(np.max(np.abs(a11["rpy"][:, :2]), axis=0)), 3),
        "initial_sensor": rlist(sensor[0]),
        "sample_table": [],
    })
    for tt in (0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 15.0):
        idx = min(int(np.searchsorted(t, tt)), len(t) - 1)
        metrics11["sample_table"].append({
            "t": float(t[idx]), "x": float(sensor[idx, 0]), "y": float(sensor[idx, 1]),
            "z": float(sensor[idx, 2]), "vz": float(a11["vel"][idx, 2]),
            "yaw_deg": float(yaw_deg[idx]),
        })
    results["task_1_1"] = metrics11
    save_csv(
        "task1_1_target_step.csv",
        ["time_s", "x_m", "y_m", "z_m", "vx_mps", "vy_mps", "vz_mps", "roll_deg", "pitch_deg", "yaw_deg", "rpm1", "rpm2", "rpm3", "rpm4"],
        [t, sensor[:, 0], sensor[:, 1], sensor[:, 2], a11["vel"][:, 0], a11["vel"][:, 1], a11["vel"][:, 2],
         np.degrees(a11["rpy"][:, 0]), np.degrees(a11["rpy"][:, 1]), yaw_deg,
         *[a11["rpm"][:, i] for i in range(4)]],
    )

    fig, axs = plt.subplots(2, 2, figsize=(11.0, 6.6), sharex=True)
    fig.suptitle("任务 1.1  目标点 [3, −2, 3.5] m、偏航 90° 的闭环收敛（PID / cmd_pos）", fontsize=14, fontweight="bold")
    configs = [
        (0, "x 位置 / m", "(a) x 方向", T1[0], metrics11["x"], "峰值 3.0024 m，超调 2.4 mm", 2.45),
        (1, "y 位置 / m", "(b) y 方向", T1[1], metrics11["y"], "最小值 −1.9985 m，未越过目标", 2.55),
        (2, "z 高度 / m", "(c) z 方向", T1[2], metrics11["z"], "无高度超调，稳态 3.500 m", 2.10),
    ]
    for idx, (j, ylabel, title, target, mt, note, tx) in enumerate(configs):
        ax = axs[idx // 2, idx % 2]
        mask = t <= 8.2
        ax.axhspan(target - max(0.02 * abs(target), 0.01), target + max(0.02 * abs(target), 0.01),
                   color="#9FB4D8", alpha=0.22, label="目标 ±2% 带" if idx == 0 else None)
        ax.plot(t[mask], sensor[mask, j], color=COL["base"], lw=2.0, label="IMU 反馈位置")
        ax.axhline(target, color=COL["target"], ls="--", lw=1.3, label="目标值")
        ax.scatter([mt["peak_time_s"]], [mt["peak"]], s=24, color=COL["a"], zorder=5)
        ax.annotate(note, xy=(mt["peak_time_s"], mt["peak"]), xytext=(tx, 0.64 if j != 2 else 0.68),
                    textcoords=("data", "axes fraction"), fontsize=8.6,
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#CBD5E1", alpha=0.95),
                    arrowprops=dict(arrowstyle="-", color=COL["gray"], lw=0.8))
        ax.set_xlim(0, 8.2)
        style(ax, "时间 / s", ylabel, title)
    ax = axs[1, 1]
    mask = t <= 8.2
    ax.plot(t[mask], yaw_deg[mask], color=COL["base"], lw=2.0, label="IMU 姿态")
    ax.axhline(90, color=COL["target"], ls="--", lw=1.3, label="目标 90°")
    ax.scatter([metrics11["yaw_deg"]["peak_time_s"]], [metrics11["yaw_deg"]["peak"]], s=24, color=COL["a"], zorder=5)
    ax.annotate("峰值 90.189°，超调仅 0.189°", xy=(metrics11["yaw_deg"]["peak_time_s"], metrics11["yaw_deg"]["peak"]),
                xytext=(3.2, 0.36), textcoords=("data", "axes fraction"), fontsize=8.6,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#CBD5E1", alpha=0.95),
                arrowprops=dict(arrowstyle="-", color=COL["gray"], lw=0.8))
    ax.set_xlim(0, 8.2)
    ax.set_ylim(-3, 98)
    style(ax, "时间 / s", "偏航角 / (°)", "(d) 偏航角")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT / "fig_1_1_convergence.png", bbox_inches="tight")
    plt.close(fig)
    print("[1/8] Task 1.1 done")

    # ---------------- Task 1.2 A ----------------
    base_model = simulate(original_scene, T0, 20.0)
    rotor_old = '<body name="rotor1" pos=".0952 -.114423 .036"'
    a_xml = variant("A_rotor1_x0", [(rotor_old, '<body name="rotor1" pos="0 -.114423 .036"')])
    a_model = simulate(a_xml, T0, 20.0)
    resA = {
        "baseline": model_summary(base_model), "perturbed": model_summary(a_model),
        "change": {"file": "lav2/assets/mjcf/LAV2.xml", "element": "rotor1", "parameter": "pos[0]",
                   "from_m": 0.0952, "to_m": 0.0, "delta_m": -0.0952},
    }
    results["task_1_2_A"] = resA
    save_csv(
        "task1_2_A_rotor1_x.csv",
        ["time_s", "sensor_x", "sensor_y", "sensor_z", "origin_x", "origin_y", "origin_z", "pitch_deg", "yaw_deg", "rpm1", "rpm2", "rpm3", "rpm4"],
        [base_model["t"], *[base_model["sensor"][:, i] for i in range(3)], *[base_model["origin"][:, i] for i in range(3)],
         np.degrees(base_model["rpy"][:, 1]), np.degrees(base_model["rpy"][:, 2]), *[base_model["rpm"][:, i] for i in range(4)]],
    )
    save_csv(
        "task1_2_A_rotor1_x_shifted.csv",
        ["time_s", "sensor_x", "sensor_y", "sensor_z", "origin_x", "origin_y", "origin_z", "pitch_deg", "yaw_deg", "rpm1", "rpm2", "rpm3", "rpm4"],
        [a_model["t"], *[a_model["sensor"][:, i] for i in range(3)], *[a_model["origin"][:, i] for i in range(3)],
         np.degrees(a_model["rpy"][:, 1]), np.degrees(a_model["rpy"][:, 2]), *[a_model["rpm"][:, i] for i in range(4)]],
    )
    fig = plt.figure(figsize=(10.8, 7.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1])
    axs = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])]
    fig.suptitle("任务 1.2-A  将 rotor1 的 x 安装位置由 0.0952 m 改为 0（其余模型与控制器不变）", fontsize=14, fontweight="bold")
    ax = axs[0]
    for data, color, label in [(base_model, COL["base"], "原始模型"), (a_model, COL["a"], "rotor1 内移至 x=0")]:
        ax.plot(data["origin"][:, 0], data["origin"][:, 1], color=color, lw=1.8, label=label)
        ax.scatter([data["origin"][-1, 0]], [data["origin"][-1, 1]], color=color, s=36, zorder=4)
    ax.scatter([0], [0], marker="o", facecolors="white", edgecolors=COL["gray"], s=42, zorder=5, label="起点 (0, 0)")
    ax.scatter([1], [1], marker="*", s=170, color="#F5B301", edgecolors="#7A4B00", zorder=6, label="目标 (1, 1)")
    ax.annotate("终点 (1.366, 1.497)\n位置误差 0.617 m", xy=(1.366, 1.497), xytext=(1.40, 1.25), fontsize=8.8,
                arrowprops=dict(arrowstyle="->", color=COL["a"], lw=1.0),
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#F1B8C1"))
    ax.set_aspect("equal", adjustable="box")
    style(ax, "机体系原点 x / m", "机体系原点 y / m", "(a) 水平轨迹（俯视）")
    ax = axs[1]
    mask = base_model["t"] <= 4.0
    for data, color, label in [(base_model, COL["base"], "原始模型"), (a_model, COL["a"], "rotor1 内移至 x=0")]:
        ax.plot(data["t"][mask], np.degrees(data["rpy_body"][mask, 1]), color=color, lw=1.9, label=label)
        idx = int(np.argmax(np.abs(np.degrees(data["rpy_body"][:400, 1]))))
        ax.scatter([data["t"][idx]], [np.degrees(data["rpy_body"][idx, 1])], s=28, color=color, zorder=5)
    ax.axhline(0, color=COL["gray"], ls=":", lw=1)
    ax.annotate("峰值俯仰 23.47°", xy=(0.44, 23.47), xytext=(1.4, 20.0), fontsize=8.8, color=COL["a"],
                arrowprops=dict(arrowstyle="->", color=COL["a"], lw=0.9))
    ax.annotate("基准峰值 11.1°", xy=(0.38, 11.1), xytext=(1.4, 10.0), fontsize=8.8, color=COL["base"],
                arrowprops=dict(arrowstyle="->", color=COL["base"], lw=0.9))
    style(ax, "时间 / s", "俯仰角 / (°)", "(b) 姿态瞬态（实际机体）")
    ax = axs[2]
    x = np.arange(4)
    w = 0.36
    ax.bar(x - w/2, base_model["rpm"][-1], w, color=COL["base"], label="原始模型")
    ax.bar(x + w/2, a_model["rpm"][-1], w, color=COL["a"], label="rotor1 内移至 x=0")
    for i in range(4):
        ax.text(x[i] - w/2, base_model["rpm"][-1, i] + 120, f"{base_model['rpm'][-1, i]:.0f}", ha="center", fontsize=8)
        ax.text(x[i] + w/2, a_model["rpm"][-1, i] + 120, f"{a_model['rpm'][-1, i]:.0f}", ha="center", fontsize=8)
    ax.set_xticks(x, ["旋翼 1", "旋翼 2", "旋翼 3", "旋翼 4"])
    ax.set_ylim(0, 10000)
    style(ax, "旋翼编号", "稳态转速 / RPM", "(c) 稳态转速分配（t = 20 s）")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT / "02_模型对照实验_A_旋翼位置.png", bbox_inches="tight")
    plt.close(fig)
    print("[2/8] Task 1.2-A done")

    # ---------------- Task 1.2 B ----------------
    imu_old = '<site name="imu" pos="0 0 -.01"/>'
    b_pos_xml = variant("B_imu_x0p10", [(imu_old, '<site name="imu" pos=".10 0 -.01"/>')])
    b_pos = simulate(b_pos_xml, T0, 12.0)
    roll_bias = math.radians(10.0)
    quat = f"{math.cos(roll_bias/2):.10f} {math.sin(roll_bias/2):.10f} 0 0"
    b_rot_xml = variant("B_imu_roll10", [(imu_old, f'<site name="imu" pos="0 0 -.01" quat="{quat}"/>')])
    b_rot = simulate(b_rot_xml, T0, 12.0)
    yaw_final = float(b_pos["rpy"][-1, 2])
    lever_world = [0.10 * math.cos(yaw_final), 0.10 * math.sin(yaw_final)]
    resB_offset = {
        "change": {"file": "lav2/assets/mjcf/LAV2.xml", "element": "imu site", "parameter": "pos",
                   "from_m": [0, 0, -0.01], "to_m": [0.10, 0, -0.01], "offset_m": 0.10},
        "baseline": model_summary(base_model),
        "perturbed": model_summary(b_pos),
        "final_sensor": rlist(b_pos["sensor"][-1]),
        "final_origin": rlist(b_pos["origin"][-1]),
        "origin_minus_sensor": rlist(b_pos["origin"][-1] - b_pos["sensor"][-1]),
        "expected_lever_world": rlist(lever_world),
        "feedback_xy_error_m": float(np.linalg.norm(b_pos["sensor"][-1, :2] - [1, 1])),
    }
    resB_rot = {
        "change": {"file": "lav2/assets/mjcf/LAV2.xml", "element": "imu site", "parameter": "quat",
                   "rotation": "绕 x 轴 10°", "quat": quat},
        "baseline": model_summary(base_model),
        "perturbed": model_summary(b_rot),
        "final_reported_rpy_deg": rlist(np.degrees(b_rot["rpy"][-1]), 4),
        "final_actual_body_rpy_deg": rlist(np.degrees(b_rot["rpy_body"][-1]), 4),
    }
    results["task_1_2_B"] = {"position_offset": resB_offset, "orientation_rotation": resB_rot}
    save_csv(
        "task1_2_B_imu_offset.csv",
        ["time_s", "sensor_x", "sensor_y", "sensor_z", "origin_x", "origin_y", "origin_z", "roll_deg", "pitch_deg", "yaw_deg"],
        [b_pos["t"], *[b_pos["sensor"][:, i] for i in range(3)], *[b_pos["origin"][:, i] for i in range(3)],
         *[np.degrees(b_pos["rpy"][:, i]) for i in range(3)]],
    )
    save_csv(
        "task1_2_B_imu_rotation.csv",
        ["time_s", "reported_roll_deg", "reported_pitch_deg", "reported_yaw_deg", "actual_roll_deg", "actual_pitch_deg", "actual_yaw_deg", "origin_x", "origin_y"],
        [b_rot["t"], *[np.degrees(b_rot["rpy"][:, i]) for i in range(3)], *[np.degrees(b_rot["rpy_body"][:, i]) for i in range(3)],
         b_rot["origin"][:, 0], b_rot["origin"][:, 1]],
    )
    fig = plt.figure(figsize=(10.8, 7.35))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.12, 1])
    axs = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])]
    fig.suptitle("任务 1.2-B  IMU site 位置偏移与坐标系旋转对照实验（目标 [1, 1, 2.5] m，偏航 1 rad）", fontsize=14, fontweight="bold")
    ax = axs[0]
    for data, color, label in [(base_model, COL["base"], "原始 IMU"), (b_pos, COL["imu"], "IMU 前移 0.10 m"),
                                (b_rot, COL["rot"], "IMU 绕 x 轴旋转 10°")]:
        ax.plot(data["origin"][:, 0], data["origin"][:, 1], color=color, lw=1.8, label=label)
        ax.scatter([data["origin"][-1, 0]], [data["origin"][-1, 1]], color=color, s=32, zorder=4)
    ax.scatter([0], [0], marker="o", facecolors="white", edgecolors=COL["gray"], s=42, zorder=5)
    ax.scatter([1], [1], marker="*", s=170, color="#F5B301", edgecolors="#7A4B00", zorder=6, label="目标 (1, 1)")
    ax.text(0.73, 1.16, "原始 IMU", color=COL["base"], fontsize=8.3)
    ax.annotate("IMU 前移 0.10 m", xy=(0.946, 0.916), xytext=(0.58, 0.67), color="#B85F00", fontsize=8.3,
                arrowprops=dict(arrowstyle="->", color=COL["imu"], lw=0.9))
    ax.annotate("IMU 旋转 10°\n终点 (0.456, 1.351)", xy=(0.456, 1.351), xytext=(0.56, 1.40), color="#0D6F68", fontsize=8.3,
                arrowprops=dict(arrowstyle="->", color=COL["rot"], lw=0.9))
    ax.set_ylim(-0.07, 1.67)
    ax.set_aspect("equal", adjustable="box")
    style(ax, "机体根刚体原点 x / m", "机体根刚体原点 y / m", "(a) 实际机体水平轨迹", legend=False)
    ax = axs[1]
    labels = ["原始", "IMU 偏移", "IMU 旋转"]
    fb = [np.linalg.norm(base_model["sensor"][-1, :2] - [1, 1]), np.linalg.norm(b_pos["sensor"][-1, :2] - [1, 1]),
          np.linalg.norm(b_rot["sensor"][-1, :2] - [1, 1])]
    real = [np.linalg.norm(base_model["origin"][-1, :2] - [1, 1]), np.linalg.norm(b_pos["origin"][-1, :2] - [1, 1]),
            np.linalg.norm(b_rot["origin"][-1, :2] - [1, 1])]
    x = np.arange(3); w = 0.35
    ax.bar(x - w/2, fb, w, color="#8FB0E8", label="控制器反馈位置误差")
    ax.bar(x + w/2, real, w, color="#334A73", label="机体原点真实位置误差")
    for i in range(3):
        ax.text(x[i] - w/2, fb[i] + 0.015, f"{fb[i]:.3f}", ha="center", fontsize=8.4)
        ax.text(x[i] + w/2, real[i] + 0.015, f"{real[i]:.3f}", ha="center", fontsize=8.4)
    ax.set_xticks(x, labels); ax.set_ylim(0, 0.78)
    style(ax, "", "水平位置误差 / m", "(b) 稳态误差：反馈量≠真实位置")
    ax = axs[2]
    mask = b_rot["t"] <= 6.0
    ax.plot(b_rot["t"][mask], np.degrees(b_rot["rpy"][mask, 0]), color=COL["rot"], lw=2.0, label="控制器读到的 IMU 滚转角")
    ax.plot(b_rot["t"][mask], np.degrees(b_rot["rpy_body"][mask, 0]), color=COL["a"], lw=2.0, ls="--", label="机体真实滚转角")
    ax.axhline(10, color=COL["gray"], ls=":", lw=1)
    ax.axhline(0, color=COL["gray"], ls=":", lw=1)
    ax.annotate("反馈稳态 10.001°", xy=(5.5, 10.0), xytext=(3.1, 11.6), fontsize=8.6, color=COL["rot"])
    ax.annotate("真实稳态 0.009°", xy=(5.5, 0.0), xytext=(3.2, 1.8), fontsize=8.6, color=COL["a"])
    style(ax, "时间 / s", "滚转角 / (°)", "(c) IMU 旋转 10°：反馈帧与真实姿态")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT / "02_模型对照实验_B_IMU.png", bbox_inches="tight")
    plt.close(fig)
    print("[3/8] Task 1.2-B done")

    # ---------------- Task 1.3: mass and inertia ----------------
    inertial = '<inertial pos="0 0 -.0125" mass="2.1" diaginertia=".015 .0348 .042503"/>'
    mass_xml = variant("mass_2x", [(inertial, '<inertial pos="0 0 -.0125" mass="4.2" diaginertia=".015 .0348 .042503"/>')])
    inertia_xml = variant("inertia_2x", [(inertial, '<inertial pos="0 0 -.0125" mass="2.1" diaginertia=".03 .0696 .085006"/>')])
    mass_a = simulate(mass_xml, T0, 12.0)
    inertia_a = simulate(inertia_xml, T0, 12.0)
    base12 = base_model  # same length (20 s) is not used for 12-s rise metrics
    base12 = simulate(original_scene, T0, 12.0)
    res_mass = {}
    for label, data in [("baseline", base12), ("mass_2x", mass_a), ("inertia_2x", inertia_a)]:
        t = data["t"]; z = data["sensor"][:, 2]
        start_z = float(z[0]); target_z = 2.5
        max_z = float(z.max())
        reach = max_z >= start_z + 0.9 * (target_z - start_z)
        res_mass[label] = {
            **model_summary(data),
            "sensor_z_start": start_z, "sensor_z_final": float(z[-1]), "sensor_z_max": max_z,
            "height_steady_error_m": float(target_z - z[-1]),
            "height_max_shortfall_m": float(target_z - max_z),
            "max_up_velocity_mps": float(data["vel"][:, 2].max()),
            "t10_s": crossing_time(t, z, start_z + 0.1 * (target_z - start_z)),
            "t90_s": crossing_time(t, z, start_z + 0.9 * (target_z - start_z)) if reach else None,
        }
    results["task_1_3_mass_inertia"] = res_mass
    save_csv(
        "task1_3_mass_inertia.csv",
        ["time_s", "base_z_m", "mass2x_z_m", "inertia2x_z_m", "base_roll_deg", "base_pitch_deg", "inertia2x_roll_deg", "inertia2x_pitch_deg", "base_vz_mps", "mass2x_vz_mps", "inertia2x_vz_mps"],
        [base12["t"], base12["sensor"][:, 2], mass_a["sensor"][:, 2], inertia_a["sensor"][:, 2],
         np.degrees(base12["rpy"][:, 0]), np.degrees(base12["rpy"][:, 1]),
         np.degrees(inertia_a["rpy"][:, 0]), np.degrees(inertia_a["rpy"][:, 1]),
         base12["vel"][:, 2], mass_a["vel"][:, 2], inertia_a["vel"][:, 2]],
    )
    fig, axs = plt.subplots(2, 2, figsize=(11.6, 7.0))
    fig.suptitle("任务 1.3-1  机身质量与主轴转动惯量加倍（控制器与 params.py 保持默认）", fontsize=14, fontweight="bold")
    ax = axs[0, 0]
    for data, color, label, ls in [(base12, COL["base"], "基准：m=2.1 kg，J=J0", "-"),
                                    (mass_a, COL["mass"], "质量加倍：m=4.2 kg", "-"),
                                    (inertia_a, COL["inertia"], "惯量加倍：J=2J0", "--")]:
        ax.plot(data["t"], data["sensor"][:, 2], color=color, ls=ls, lw=1.9, label=label)
    ax.axhline(2.5, color=COL["target"], ls=":", lw=1.2)
    ax.annotate("质量×2：最终仅 0.076 m\n稳态高度误差 2.424 m", xy=(8.0, 0.076), xytext=(4.2, 0.45), fontsize=8.8,
                arrowprops=dict(arrowstyle="->", color=COL["mass"], lw=1.0),
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#F3C59D"))
    style(ax, "时间 / s", "IMU 高度 z / m", "(a) 高度响应：质量×2 无法离地")
    ax = axs[0, 1]
    mask = base12["t"] <= 2.2
    ax.plot(base12["t"][mask], base12["sensor"][mask, 2], color=COL["base"], lw=2.0, label="基准")
    ax.plot(inertia_a["t"][mask], inertia_a["sensor"][mask, 2], color=COL["inertia"], lw=2.0, ls="--", label="惯量×2")
    ax.axhline(2.5, color=COL["target"], ls=":", lw=1.2)
    ax.annotate("90% 上升时间：1.63 s → 1.61 s\n最大爬升速度：3.09 → 3.07 m/s", xy=(1.62, 2.26), xytext=(0.22, 0.55),
                textcoords=("data", "axes fraction"), fontsize=8.8,
                bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#CFC2E8"))
    style(ax, "时间 / s", "IMU 高度 z / m", "(b) 上升沿局部放大：惯量几乎不影响平动")
    ax = axs[1, 0]
    mask = base12["t"] <= 4.0
    ax.plot(base12["t"][mask], np.degrees(base12["rpy"][mask, 0]), color=COL["base"], lw=1.7, label="基准滚转")
    ax.plot(base12["t"][mask], np.degrees(base12["rpy"][mask, 1]), color=COL["base"], lw=1.7, ls="--", label="基准俯仰")
    ax.plot(inertia_a["t"][mask], np.degrees(inertia_a["rpy"][mask, 0]), color=COL["inertia"], lw=1.7, label="惯量×2 滚转")
    ax.plot(inertia_a["t"][mask], np.degrees(inertia_a["rpy"][mask, 1]), color=COL["inertia"], lw=1.7, ls="--", label="惯量×2 俯仰")
    ax.axhline(0, color=COL["gray"], ls=":", lw=0.9)
    style(ax, "时间 / s", "姿态角 / (°)", "(c) 姿态瞬态：惯量×2 降低角加速度与姿态峰值", legend=True)
    ax = axs[1, 1]
    values = [res_mass[k]["height_steady_error_m"] for k in ("baseline", "inertia_2x", "mass_2x")]
    bars = ax.bar(["基准", "惯量×2", "质量×2"], values, color=[COL["base"], COL["inertia"], COL["mass"]], width=0.58)
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width()/2, v + 0.045, f"{v:.3f} m", ha="center", fontsize=9)
    ax.set_ylim(0, 2.75)
    style(ax, "", "最终高度稳态误差 / m", "(d) 稳态高度误差（目标 2.5 m）", legend=False)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT / "03_质量惯量.png", bbox_inches="tight")
    plt.close(fig)
    print("[4/8] Task 1.3 mass/inertia done")

    # ---------------- Task 1.3: cT and motor time constant ----------------
    ct_multipliers = [0.5, 1.0, 2.0]
    ct_results = {}
    ct_curves = {}
    for mult in ct_multipliers:
        p = VehicleParams(Ct=0.666 * mult)
        curve = rotor_step(p, 2600.0, 0.24)
        ct_curves[mult] = curve
        ct_results[str(mult)] = {
            "Ct": p.Ct, "cT": p.cT, "initial_rpm": float(curve["rpm"][0]),
            "final_rpm": float(curve["rpm"][-1]), "initial_total_thrust_N": float(curve["thrust"][0]),
            "final_total_thrust_N": float(curve["thrust"][-1]),
            "delta_thrust_N": float(curve["thrust"][-1] - curve["thrust"][0]),
        }
    tau_results = {}
    tau_curves = {}
    for tau in (0.01, 0.05, 0.10, 0.20):
        p = VehicleParams(tau_m=tau)
        # 1.2 s = six time constants for the slowest motor, so the plateau is settled.
        curve = rotor_step(p, 2600.0, 1.2)
        norm = (curve["thrust"] - curve["thrust"][0]) / (curve["thrust"][-1] - curve["thrust"][0])
        tau_curves[tau] = {**curve, "norm": norm}
        tau_results[str(tau)] = {
            "tau_m_s": tau, "alpha_up": float(1 - math.exp(-p.sim_dt / p.tau_up)),
            "initial_total_thrust_N": float(curve["thrust"][0]),
            "final_total_thrust_N": float(curve["thrust"][-1]),
            "delta_thrust_N": float(curve["thrust"][-1] - curve["thrust"][0]),
            "t63_2_s": crossing_time(curve["t"], norm, 1 - math.exp(-1)),
            "t90_s": crossing_time(curve["t"], norm, 0.90),
            "first_step_delta_rpm": float(curve["rpm"][1] - curve["rpm"][0]),
        }
    results["task_1_3_cT"] = ct_results
    results["task_1_3_tau"] = tau_results
    fig = plt.figure(figsize=(10.8, 7.25))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1])
    axs = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])]
    fig.suptitle("任务 1.3-2  推进单元开环阶跃：同转速指令下推力系数与电机时间常数的作用", fontsize=14, fontweight="bold")
    ax = axs[0]
    for mult, color in [(0.5, "#168E86"), (1.0, COL["base"]), (2.0, COL["a"])]:
        curve = ct_curves[mult]
        ax.plot(curve["t"], curve["thrust"], color=color, lw=2.0)
        ax.scatter([curve["t"][-1]], [curve["thrust"][-1]], color=color, s=26, zorder=4)
        ax.text(curve["t"][-1] + 0.008, curve["thrust"][-1], f"Ct×{mult:g}", color=color, va="center", fontsize=9)
    ax.set_xlim(-0.005, 0.285)
    ax.set_title("(a) 推力系数 Ct：稳态增益改变", loc="left", fontweight="bold")
    style(ax, "时间 / s", "四桨总推力 / N", "(a) 推力系数 Ct：稳态增益改变", legend=False)
    ax = axs[1]
    for tau, color in [(0.01, COL["rot"]), (0.05, COL["base"]), (0.10, COL["inertia"]), (0.20, COL["mass"])]:
        curve = tau_curves[tau]
        ax.plot(curve["t"], curve["norm"]*100, color=color, lw=1.9, label=f"τ = {tau:.2f} s")
    ax.axhline((1-math.exp(-1))*100, color=COL["gray"], ls="--", lw=1.0)
    ax.text(0.36, (1-math.exp(-1))*100 + 4.0, "63.2% 稳态增量", color=COL["gray"], fontsize=8.7)
    ax.set_xlim(0, 0.70)
    ax.set_ylim(-3, 108)
    style(ax, "时间 / s", "归一化推力增量 / %", "(b) 电机时间常数 τ：一阶滞后快慢")
    ax = axs[2]
    rate_open = {}
    for rate, color, label, ls in [(20000.0, COL["mass"], "限幅 20 000 rpm/s", "-."),
                                   (50000.0, COL["base"], "默认限幅 50 000 rpm/s", "-"),
                                   (1e9, COL["a"], "取消限幅（不限斜率）", "--")]:
        p = VehicleParams(rotor_rpm_rate_limit=rate)
        curve = rotor_step(p, 8000.0, 0.14)
        rate_open[rate] = curve
        ax.plot(curve["t"], curve["thrust"], color=color, ls=ls, lw=1.9, label=label)
    style(ax, "时间 / s", "四桨总推力 / N", "(c) 大指令阶跃 2000→8000 RPM")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT / "03_推进参数_推力系数与时间常数.png", bbox_inches="tight")
    plt.close(fig)
    print("[5/8] Task 1.3 cT/tau done")

    # ---------------- Task 1.3: rate limiter closed-loop target switch ----------------
    rate_specs = [(20000.0, "限幅 20 000 rpm/s", COL["mass"], "-."),
                  (50000.0, "默认 50 000 rpm/s", COL["base"], "-"),
                  (1e9, "取消限幅", COL["a"], "--")]
    rate_closed = {}
    down_curves, switch_curves = {}, {}
    for rate, label, color, ls in rate_specs:
        p = VehicleParams(rotor_rpm_rate_limit=rate)
        down = simulate(original_scene, HOVER, 7.5, p, switch_time=4.0, switch_target=DESCENT)
        sw = simulate(original_scene, T0, 7.5, p, switch_time=4.0, switch_target=SWITCH)
        down_curves[rate] = down
        switch_curves[rate] = sw
        s = int(round(4.0 / p.sim_dt))
        def metrics(data):
            T = data["thrust"].sum(axis=1)
            rpm = data["rpm"]
            T_post = T[s-1:]
            dTdt = np.diff(T_post) / p.sim_dt
            rpm_step = np.abs(np.diff(rpm[s-1:], axis=0))
            rpy_deg = np.degrees(data["rpy"])
            rates = np.degrees(np.gradient(data["rpy"][s-2:, :2], axis=0) / p.sim_dt)
            return {
                "first_step_total_thrust_change_N": float(T[s] - T[s-1]),
                "max_abs_total_thrust_rate_Nps": float(np.max(np.abs(dTdt))),
                "max_single_rotor_step_rpm": float(rpm_step.max()),
                "max_abs_roll_rate_degps": float(np.max(np.abs(rates[:, 0]))),
                "max_abs_pitch_rate_degps": float(np.max(np.abs(rates[:, 1]))),
                "post_peak_roll_deg": float(np.max(np.abs(rpy_deg[s:, 0]))),
                "post_peak_pitch_deg": float(np.max(np.abs(rpy_deg[s:, 1]))),
                "final_origin": rlist(data["origin"][-1]),
                "finite": bool(np.isfinite(data["origin"]).all()),
                "rpm_at_switch": rlist(rpm[s:s+3, :], 1),
                "total_thrust_at_switch": rlist(T[s-1:s+5], 3),
            }
        rate_closed[str(rate)] = {"label": label, "open_loop": {}}
        for rate2 in (20000.0, 50000.0, 1e9):
            open_curve = rate_open[rate2]
            norm = (open_curve["thrust"] - open_curve["thrust"][0]) / (open_curve["thrust"][-1] - open_curve["thrust"][0])
            rate_closed.setdefault(str(rate2), {"label": dict((r[0], r[1]) for r in rate_specs)[rate2], "open_loop": {}})
            rate_closed[str(rate2)]["open_loop"] = {
                "first_step_delta_rpm": float(open_curve["rpm"][1] - open_curve["rpm"][0]),
                "max_dTdt_Nps": float(np.max(np.diff(open_curve["thrust"]) / p.sim_dt)),
                "first_step_delta_thrust_N": float(open_curve["thrust"][1] - open_curve["thrust"][0]),
                "t90_s": crossing_time(open_curve["t"], norm, 0.90),
            }
        rate_closed[str(rate)]["descent_step"] = metrics(down)
        rate_closed[str(rate)]["six_channel_step"] = metrics(sw)
    results["task_1_3_rate_limit"] = rate_closed
    # Save compact time histories around the switch.
    header = ["time_s", "limit20k_totalT_N", "default50k_totalT_N", "unlimited_totalT_N", "limit20k_pitch_deg", "default50k_pitch_deg", "unlimited_pitch_deg"]
    mask = slice(380, 470)
    save_csv(
        "task1_3_rate_limit_switch.csv", header,
        [down_curves[20000.0]["t"][mask],
         down_curves[20000.0]["thrust"][mask].sum(axis=1), down_curves[50000.0]["thrust"][mask].sum(axis=1),
         down_curves[1e9]["thrust"][mask].sum(axis=1),
         np.degrees(down_curves[20000.0]["rpy"][mask, 1]), np.degrees(down_curves[50000.0]["rpy"][mask, 1]),
         np.degrees(down_curves[1e9]["rpy"][mask, 1])],
    )
    fig = plt.figure(figsize=(10.8, 7.25))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1])
    axs = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])]
    fig.suptitle("任务 1.3-3  旋翼转速变化率限幅：大阶跃切换瞬间的推力边沿与姿态冲击", fontsize=14, fontweight="bold")
    ax = axs[0]
    mask = slice(398, 413)
    for rate, label, color, ls in rate_specs:
        data = down_curves[rate]
        ax.plot(data["t"][mask], data["thrust"][mask].sum(axis=1), color=color, ls=ls, lw=2.0, label=label)
    ax.axvline(4.0, color=COL["gray"], ls=":", lw=1)
    style(ax, "时间 / s", "四桨总推力 / N", "(a) 纯高度阶跃：总推力突变")
    ax = axs[1]
    masksw = slice(398, 430)
    for rate, label, color, ls in rate_specs:
        data = switch_curves[rate]
        ax.plot(data["t"][masksw], np.degrees(data["rpy"][masksw, 0]), color=color, ls=ls, lw=1.8, label=label)
    ax.axvline(4.0, color=COL["gray"], ls=":", lw=1)
    style(ax, "时间 / s", "滚转角 / (°)", "(b) 六通道大阶跃：滚转响应")
    ax = axs[2]
    names = ["20k", "50k", "∞"]
    rates_r = [rate_closed[str(r)]["six_channel_step"]["max_abs_roll_rate_degps"] for r in (20000.0, 50000.0, 1e9)]
    rates_p = [rate_closed[str(r)]["six_channel_step"]["max_abs_pitch_rate_degps"] for r in (20000.0, 50000.0, 1e9)]
    x = np.arange(3); w = 0.35
    ax.bar(x - w/2, rates_r, w, color="#5D8BE0", label="最大 |滚转角速度|")
    ax.bar(x + w/2, rates_p, w, color="#E59A4A", label="最大 |俯仰角速度|")
    for i in range(3):
        ax.text(x[i] - w/2, rates_r[i] + 1.2, f"{rates_r[i]:.0f}", ha="center", fontsize=8.8)
        ax.text(x[i] + w/2, rates_p[i] + 1.2, f"{rates_p[i]:.0f}", ha="center", fontsize=8.8)
    ax.set_xticks(x, ["20 000", "50 000（默认）", "不限"])
    ax.set_ylim(0, max(rates_r + rates_p) * 1.2)
    style(ax, "转速变化率限幅 / (rpm/s)", "姿态角速度峰值 / (°/s)", "(c) 六通道阶跃的瞬态姿态冲击")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT / "03_转速限幅.png", bbox_inches="tight")
    plt.close(fig)
    print("[6/8] Task 1.3 rate limiter done")

    # ---------------- Task 2.1 ----------------
    import sys
    sys.path.insert(0, str(ROOT))
    from dynamics.params import VehicleParams as P60
    p60 = P60()
    mass, g, rho, R, Ct, Nmax = 3.18, 9.81, 1.184, 0.114, 0.513579, 7000.0
    cT_hand = rho * Ct * (2 * R) ** 4 / 3600.0
    Tmax_hand = cT_hand * Nmax ** 2
    Thover_hand = mass * g / 4.0
    Nhover_hand = math.sqrt(Thover_hand / cT_hand)
    twr_hand = 4.0 * Tmax_hand / (mass * g)
    res21 = {
        "inputs": {"mass_kg": mass, "g_mps2": g, "rho_kgm3": rho, "radius_m": R, "Ct": Ct, "max_rpm": Nmax},
        "hand": {
            "cT_N_per_rpm2": cT_hand, "max_thrust_per_rotor_N": Tmax_hand,
            "hover_thrust_per_rotor_N": Thover_hand, "hover_rpm": Nhover_hand,
            "hover_throttle_fraction": Nhover_hand / Nmax, "thrust_to_weight": twr_hand,
            "weight_N": mass * g, "total_max_thrust_N": 4.0 * Tmax_hand,
        },
        "params": {
            "cT": p60.cT, "max_thrust_per_rotor": p60.max_thrust_per_rotor,
            "hover_thrust_per_rotor": p60.hover_thrust_per_rotor, "hover_rpm": p60.hover_rpm,
            "hover_throttle": p60.hover_throttle,
            "thrust_to_weight": 4 * p60.max_thrust_per_rotor / (p60.mass * p60.g),
        },
        "rel_errors": {
            "cT": abs(cT_hand - p60.cT) / p60.cT, "Tmax": abs(Tmax_hand - p60.max_thrust_per_rotor) / p60.max_thrust_per_rotor,
            "hover_rpm": abs(Nhover_hand - p60.hover_rpm) / p60.hover_rpm,
        },
    }
    assert max(res21["rel_errors"].values()) < 1e-10

    m60 = mujoco.MjModel.from_xml_path(str(ROOT / "LAV60/scene.xml"))
    d60 = mujoco.MjData(m60)
    def yaw_of(q):
        w, x, y, z = q
        return math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    def sim60(kind, torque=None):
        mujoco.mj_resetDataKeyframe(m60, d60, 0)
        d60.ctrl[:] = 0
        if kind == "spin":
            omega = p60.max_rpm * 2 * math.pi / 60
            for i in range(4): d60.actuator(f"rotor{i+1}_spin").ctrl[0] = omega
        elif kind == "torque":
            for i in range(4):
                d60.actuator(f"rotor{i+1}_motor").ctrl[0] = p60.hover_thrust_per_rotor
                d60.actuator(f"rotor{i+1}_torque").ctrl[0] = torque[i]
        else:
            for i in range(4): d60.actuator(f"rotor{i+1}_motor").ctrl[0] = p60.hover_thrust_per_rotor
        ts = [0.0]; zs = [float(d60.qpos[2])]; yaws = [yaw_of(d60.qpos[3:7])]
        for _ in range(100):
            mujoco.mj_step(m60, d60)
            ts.append(float(d60.time)); zs.append(float(d60.qpos[2])); yaws.append(yaw_of(d60.qpos[3:7]))
        return {
            "t": np.asarray(ts), "z": np.asarray(zs), "yaw": np.asarray(yaws),
            "final_z": float(d60.qpos[2]),
            "final_yaw": yaw_of(d60.qpos[3:7]),
            "final_gyro_z": float(d60.sensor("base_gyro").data[2]),
        }, (ts, zs, yaws)
    spin_res, spin_curves = sim60("spin")
    motor_res, motor_curves = sim60("motor")
    torque_patterns = {
        "all_plus_0p02": [0.02, 0.02, 0.02, 0.02],
        "spin_sign_balanced_pm0p02": [-0.02, -0.02, 0.02, 0.02],
        "positive_yaw_bias_pm": [-0.009, -0.009, 0.011, 0.011],
    }
    torque_res = {}
    torque_curves = {}
    for name, pattern in torque_patterns.items():
        torque_res[name], torque_curves[name] = sim60("torque", pattern)
    spin_omega = p60.max_rpm * 2 * math.pi / 60
    res21.update({
        "spin_only": {"input_radps": spin_omega, **{k: v for k, v in spin_res.items() if k != "t"}},
        "motor_hover": {k: v for k, v in motor_res.items() if k != "t"},
        "torque_cases": {name: {"pattern_Nm": torque_patterns[name],
                                **{k: v for k, v in torque_res[name].items() if k != "t"}} for name in torque_patterns},
        "compiled_total_mass_kg": float(mujoco.mj_getTotalmass(m60)),
        "model_nq": int(m60.nq), "model_nu": int(m60.nu),
    })
    results["task_2_1"] = res21
    save_csv(
        "task2_1_lav60_actuator_identification.csv",
        ["time_s", "spin_only_z_m", "motor_hover_z_m", "torque_all_plus_yaw_deg", "torque_balanced_yaw_deg", "torque_bias_yaw_deg"],
        [np.asarray(spin_curves[0]), np.asarray(spin_curves[1]), np.asarray(motor_curves[1]),
         np.asarray(torque_curves["all_plus_0p02"][2]), np.asarray(torque_curves["spin_sign_balanced_pm0p02"][2]),
         np.asarray(torque_curves["positive_yaw_bias_pm"][2])],
    )
    fig, axs = plt.subplots(1, 2, figsize=(10.8, 4.65))
    fig.suptitle("任务 2.1  LAV60 执行器通道辨识：视觉自转不产生升力，电机推力与反扭矩独立作用", fontsize=13.5, fontweight="bold")
    ax = axs[0]
    ax.plot(spin_curves[0], spin_curves[1], color=COL["a"], lw=2.0, label=f"仅 spin=max（{spin_omega:.1f} rad/s）")
    ax.plot(motor_curves[0], motor_curves[1], color=COL["base"], lw=2.0, label="仅 motor=mg/4（每桨 7.799 N）")
    ax.axhline(1.5, color=COL["gray"], ls=":", lw=1)
    ax.annotate("1 s 后 z = 0.0868 m\n自由下落并触地", xy=(0.65, spin_res["z"][65]), xytext=(0.19, 0.52), fontsize=8.8,
                color=COL["a"], arrowprops=dict(arrowstyle="->", color=COL["a"], lw=0.9))
    ax.annotate("1 s 后 z = 1.5000 m\n近似悬停", xy=(0.95, motor_res["z"][-1]), xytext=(0.38, 1.91), fontsize=8.8,
                color=COL["base"], arrowprops=dict(arrowstyle="->", color=COL["base"], lw=0.9))
    ax.set_ylim(0, 2.18)
    style(ax, "时间 / s", "高度 qpos[2] / m", "(a) 仅赋转速 vs 仅赋悬停推力")
    ax = axs[1]
    for name, color, ls in [
        ("all_plus_0p02", COL["base"], "-"),
        ("positive_yaw_bias_pm", COL["rot"], "-"),
        ("spin_sign_balanced_pm0p02", COL["mass"], "--"),
    ]:
        ax.plot(torque_curves[name][0], torque_curves[name][2], color=color, ls=ls, lw=2.0)
    ax.axhline(0, color=COL["gray"], ls=":", lw=0.9)
    ax.text(0.06, 8.25, "四轴全 +0.02 N·m（净 +0.08）→ +8.894°", color=COL["base"], fontsize=8.4)
    ax.text(0.21, 2.35, "微偏置 (−0.009, −0.009, +0.011, +0.011)\n净 +0.04 N·m → +0.445°", color=COL["rot"], fontsize=8.1)
    ax.text(0.08, -1.55, "对称偏置 (−0.02, −0.02, +0.02, +0.02)，净 0 → ≈0°（精确抵消）", color="#8C520C", fontsize=8.2)
    ax.set_ylim(-2, 10)
    style(ax, "时间 / s", "绕机体 +z 的偏航角 / (°)", "(b) 悬停推力上的反扭矩偏置试验", legend=False)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(OUT / "04_LAV60执行器辨识.png", bbox_inches="tight")
    plt.close(fig)
    print("[7/8] Task 2.1 done")

    # Source-integrity record.
    watched = [
        ROOT / "LAV2-tutorial/lav2/assets/mjcf/LAV2.xml",
        ROOT / "LAV2-tutorial/lav2/controller/run.py",
        ROOT / "LAV2-tutorial/lav2/dynamics/params.py",
        ROOT / "LAV2-tutorial/lav2/dynamics/rotor.py",
        ROOT / "LAV60/flycar.xml",
    ]
    results["source_hashes"] = {
        p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in watched
    }
    assert results["source_hashes"]["LAV2-tutorial/lav2/controller/run.py"] == "cdc1bcc8556eaaacc15a162f7f2b755e8e30d165f71bac57a429f34e02bd1450"
    def json_default(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.generic):
            return obj.item()
        raise TypeError(f"Not JSON serializable: {type(obj)}")
    (DATA / "experiment_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2, default=json_default), encoding="utf-8"
    )
    print("[8/8] Results saved:", DATA / "experiment_results.json")
    print("Key metrics:")
    for key in ("x", "y", "z", "yaw_deg"):
        print("  1.1", key, metrics11[key])
    print("  1.2-A base/perturbed:", resA["baseline"]["final_origin"], resA["perturbed"]["final_origin"], resA["perturbed"]["peak_abs_rpy_deg"])
    print("  1.2-B offset:", resB_offset["final_sensor"], resB_offset["final_origin"], "rot:", resB_rot["final_reported_rpy_deg"], resB_rot["final_actual_body_rpy_deg"])
    print("  1.3 mass:", res_mass["mass_2x"]["height_steady_error_m"], "inertia peaks:", res_mass["inertia_2x"]["peak_abs_rpy_deg"])
    print("  cT:", {k: (v["Ct"], v["cT"], v["delta_thrust_N"]) for k, v in ct_results.items()})
    print("  tau:", {k: (v["t63_2_s"], v["t90_s"]) for k, v in tau_results.items()})
    print("  2.1:", spin_res["final_z"], motor_res["final_z"], {k: (v["final_yaw"], v["final_gyro_z"]) for k, v in torque_res.items()})


if __name__ == "__main__":
    main()
