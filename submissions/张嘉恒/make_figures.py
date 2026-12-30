"""Create report figures from saved traces (work/traces/*.npz)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
T = HERE / "lav2_experiment_out"          # run_experiments.py 的输出目录
FIG = HERE / "figures"                    # 重新生成的图片输出目录
FIG.mkdir(exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3
plt.rcParams["font.size"] = 10
C = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b"]
LW = 1.6


def L(n):
    return np.load(T / f"{n}.npz")


def tilt(r):
    return np.degrees(np.arccos(np.clip(np.cos(r["roll"]) * np.cos(r["pitch"]), -1, 1)))


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=150)
    plt.close(fig)
    print("saved", name)


# ---------------- Fig 01: task 1.1 ----------------
r = L("t11_target")
t = r["t"]
fig, axs = plt.subplots(2, 2, figsize=(10.5, 6.4))
for ax, key, tgt, name in zip(axs.flat, ["x", "y", "z", "yaw"], [3.0, -2.0, 3.5, np.pi / 2],
                              ["x (m)", "y (m)", "z (m)", "yaw (rad)"]):
    ax.plot(t, r[key], color=C[0], lw=LW, label="实际状态")
    ax.axhline(tgt, color=C[1], ls="--", lw=1.2, label="目标值")
    ax.set_xlim(0, 8)
    ax.set_xlabel("时间 t (s)")
    ax.set_ylabel(name)
    ax.legend(loc="best", fontsize=9)
axs[0, 0].set_title("(a) x→3.0 m：峰值超调 2.4 mm", fontsize=10)
axs[0, 1].set_title("(b) y→-2.0 m：无超调", fontsize=10)
axs[1, 0].set_title("(c) z→3.5 m：无超调，稳态误差≈0", fontsize=10)
axs[1, 1].set_title("(d) yaw→π/2：峰值超调 0.003 rad", fontsize=10)
fig.suptitle("任务1.1 目标点改为 [3.0, -2.0, 3.5]、偏航 π/2 后的位置/偏航收敛过程（LAV2 原始 PID 控制器）", fontsize=11)
save(fig, "01_目标点控制_响应曲线.png")

# ---------------- Fig 02a: rotor1 arm outward ----------------
r = L("rotor1_pos")
b = L("baseline")
t = r["t"]
fig, axs = plt.subplots(2, 2, figsize=(10.5, 6.4))
ax = axs[0, 0]
ax.plot(t, r["x"], color=C[0], label="x (rotor1 外移)")
ax.plot(t, r["y"], color=C[2], label="y (rotor1 外移)")
ax.axhline(1.0, color=C[1], ls="--", lw=1, label="目标 x=y=1.0")
ax.set_ylim(-0.15, 1.15)
ax.set_xlabel("时间 t (s)"); ax.set_ylabel("位置 (m)"); ax.legend(fontsize=8)
ax.set_title("(a) 水平位置：终值 x=0.839, y=0.728（静差 0.16/0.27 m）", fontsize=10)
ax = axs[0, 1]
for i, c in enumerate(C[:4]):
    ax.plot(t, r[f"rpm{i+1}"], color=c, lw=1.4, label=f"rotor{i+1}")
ax.axhline(6414, color="k", ls="--", lw=1, label="额定悬停 6414 RPM")
ax.set_xlabel("时间 t (s)"); ax.set_ylabel("电机实际转速 (RPM)"); ax.legend(fontsize=8, ncol=2)
ax.set_title("(b) 配平转速严重不对称：5394/6742/6070/7293 RPM", fontsize=10)
ax = axs[1, 0]
ax.plot(t, np.degrees(r["roll"]), color=C[0], label="roll")
ax.plot(t, np.degrees(r["pitch"]), color=C[2], label="pitch")
ax.set_xlabel("时间 t (s)"); ax.set_ylabel("姿态角 (deg)"); ax.legend(fontsize=8)
ax.set_title("(c) 滚转/俯仰：机身最终仍保持水平", fontsize=10)
ax = axs[1, 1]
ax.plot(t, r["yaw"], color=C[0], label="yaw (rotor1 外移)")
ax.axhline(1.0, color=C[1], ls="--", lw=1, label="目标 1.0 rad")
ax.set_xlabel("时间 t (s)"); ax.set_ylabel("yaw (rad)"); ax.legend(fontsize=8)
ax.set_title("(d) 偏航：稳态偏差 +0.037 rad", fontsize=10)
fig.suptitle("任务1.2-A 旋翼位姿修改：rotor1 的 pos 由 (0.0952, -0.1144, 0.036) 改为 (0.20, -0.1144, 0.036)", fontsize=11)
save(fig, "02a_旋翼位置外移_响应曲线.png")

# ---------------- Fig 02b: rotor1 over rotor3 (flip) ----------------
r = L("rotor1_over_r3")
f = L("rotor1_cant_flip")
t = r["t"]
fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.9))
ax = axs[0]
ax.plot(t, tilt(r), color=C[1], label="rotor1 移到 rotor3 位置")
ax.plot(b["t"][:800], tilt(b)[:800], color=C[0], ls="--", lw=1.2, label="基线（正常）")
ax.set_xlabel("时间 t (s)"); ax.set_ylabel("机身倾角 (deg)"); ax.legend(fontsize=8)
ax.set_title("(a) 倾角：约 1 s 内翻转至 180°", fontsize=10)
ax = axs[1]
ax.plot(t, r["z"], color=C[1], label="rotor1 移到 rotor3 位置")
ax.plot(b["t"][:800], b["z"][:800], color=C[0], ls="--", lw=1.2, label="基线")
ax.set_xlabel("时间 t (s)"); ax.set_ylabel("z (m)"); ax.set_ylim(-0.05, 1.0); ax.set_xlim(0, 8); ax.legend(fontsize=8)
ax.set_title("(b) 高度：0.6 s 后坠地（z<0.1 m）", fontsize=10)
ax = axs[2]
ax.plot(t, r["yaw"], color=C[1], label="rotor1 移到 rotor3 位置")
ax.axhline(1.0, color="k", ls="--", lw=1, label="目标 1.0 rad")
ax.set_xlabel("时间 t (s)"); ax.set_ylabel("yaw (rad)"); ax.legend(fontsize=8)
ax.set_title("(c) 偏航失控（翻滚后 yaw 无意义）", fontsize=10)
fig.suptitle("任务1.2-A 极端对照：rotor1 的 pos 改为 (0.0952, +0.1144, 0.036)（与 rotor3 重叠）", fontsize=11)
save(fig, "02b_旋翼移至rotor3位置_响应曲线.png")

# ---------------- Fig 02c: IMU offset ----------------
i = L("imu_offset")
fig, axs = plt.subplots(1, 2, figsize=(11.0, 4.4))
ax = axs[0]
ax.plot(b["bx"], b["by"], color=C[0], label="基线 机身原点轨迹")
ax.plot(i["x"], i["y"], color=C[2], ls="--", label="IMU偏移 传感器点(=控制器测量)")
ax.plot(i["bx"], i["by"], color=C[1], label="IMU偏移 机身原点轨迹")
ax.plot([1.0], [1.0], marker="*", ms=14, color="k", ls="none", label="目标点 (1,1)")
ax.annotate("", xy=(i["bx"][-1], i["by"][-1]), xytext=(i["x"][-1], i["y"][-1]),
            arrowprops=dict(arrowstyle="->", color="purple", lw=1.6))
ax.text(0.50, 0.30, "稳态偏差 0.20 m\n方向 = 偏航旋转后的 x 轴", color="purple", fontsize=9)
ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.legend(fontsize=8, loc="upper left")
ax.set_title("(a) xy 平面轨迹", fontsize=10)
ax = axs[1]
ax.plot(b["t"], b["bx"], color=C[0], label="基线 x (机身原点)")
ax.plot(i["t"], i["x"], color=C[2], ls="--", label="偏移后 x (IMU 站点, 被控量)")
ax.plot(i["t"], i["bx"], color=C[1], label="偏移后 x (机身原点)")
ax.axhline(1.0, color="k", ls=":", lw=1, label="目标 1.0")
ax.set_xlim(0, 8); ax.set_xlabel("时间 t (s)"); ax.set_ylabel("x (m)"); ax.legend(fontsize=8)
ax.set_title("(b) x 方向：IMU 点收敛到 1.000，机身停在 0.892", fontsize=10)
fig.suptitle("任务1.2-B IMU 偏移：imu site 的 pos 由 (0, 0, -0.01) 改为 (0.2, 0, -0.01)", fontsize=11)
save(fig, "02c_IMU偏移_位置对比曲线.png")

# ---------------- Fig 03a: mass x2 ----------------
m2 = L("mass2"); ms = L("mass2_synced")
fig, axs = plt.subplots(1, 2, figsize=(11.0, 4.2))
ax = axs[0]
ax.plot(b["t"], b["z"], color=C[0], label="基线（2.1 kg）")
ax.plot(m2["t"], m2["z"], color=C[1], label="XML mass×2（4.2 kg，控制器未改）")
ax.plot(ms["t"], ms["z"], color=C[2], ls="--", label="XML mass×2 + params.mass 同步 4.2 kg")
ax.axhline(2.5, color="k", ls=":", lw=1, label="目标 2.5 m")
ax.set_xlabel("时间 t (s)"); ax.set_ylabel("z (m)"); ax.legend(fontsize=8)
ax.set_title("(a) 高度响应：仅改 XML 时始终贴地(z≈0.08 m)", fontsize=10)
ax = axs[1]
F = m2["f1"] + m2["f2"] + m2["f3"] + m2["f4"]
Fb = b["f1"] + b["f2"] + b["f3"] + b["f4"]
ax.plot(m2["t"], m2["Tcmd"], color=C[1], label="mass×2 控制器推力指令 Tcmd")
ax.plot(m2["t"], F, color=C[1], ls="--", lw=1.2, label="mass×2 四桨实际总推力")
ax.axhline(4.2 * 9.81, color="k", ls=":", label="4.2 kg 重力 41.2 N")
ax.axhline(2.1 * 9.81 + 18.0, color="gray", ls="-.", lw=1, label="指令上限 2.1g+18=38.6 N")
ax.axhline(20.6, color=C[0], ls=":", lw=1, label="2.1 kg 重力 20.6 N")
ax.set_xlabel("时间 t (s)"); ax.set_ylabel("推力 (N)"); ax.legend(fontsize=7.5, loc="lower right")
ax.set_title("(b) 推力：38.6 N 指令上限 < 41.2 N 重力", fontsize=10)
fig.suptitle("任务1.3-1 质量摄动：XML inertial mass 2.1→4.2 kg（转动惯量不变）", fontsize=11)
save(fig, "03a_质量x2_高度与推力.png")

# ---------------- Fig 03b: inertia x2 ----------------
i2 = L("inertia2"); ys1 = L("yawstep_base"); ys2 = L("yawstep_inertia2")
fig, axs = plt.subplots(1, 2, figsize=(11.0, 4.2))
ax = axs[0]
ax.plot(b["t"], tilt(b), color=C[0], label="基线 J")
ax.plot(i2["t"], tilt(i2), color=C[1], label="J×2")
ax.set_xlim(0, 4); ax.set_xlabel("时间 t (s)"); ax.set_ylabel("机身倾角 (deg)"); ax.legend(fontsize=8)
ax.set_title("(a) 起飞阶段倾角：峰值 15.1°→11.9°", fontsize=10)
ax = axs[1]
m = ys1["t"] >= 4.5
ax.plot(ys1["t"][m], ys1["yaw"][m], color=C[0], label="基线 J")
ax.plot(ys2["t"][m], ys2["yaw"][m], color=C[1], label="J×2")
ax.axhline(2.5, color="k", ls=":", lw=1, label="t=5 s 偏航阶跃 1.0→2.5 rad")
ax.set_xlim(4.5, 9); ax.set_xlabel("时间 t (s)"); ax.set_ylabel("yaw (rad)"); ax.legend(fontsize=8)
ax.set_title("(b) 悬停中偏航阶跃：峰值偏航角速度 2.37→2.07 rad/s", fontsize=10)
fig.suptitle("任务1.3-1 转动惯量摄动：XML diaginertia (.015,.0348,.042503)→(.03,.0696,.085006)", fontsize=11)
save(fig, "03b_转动惯量x2_姿态与偏航.png")

# ---------------- Fig 03c: Ct ----------------
ch = L("ct_half"); cd = L("ct_double")
fig, axs = plt.subplots(1, 2, figsize=(11.0, 4.2))
ax = axs[0]
ax.plot(b["t"], b["z"], color=C[0], label="Ct=0.666 (默认)")
ax.plot(ch["t"], ch["z"], color=C[1], label="Ct=0.333 (-50%)")
ax.plot(cd["t"], cd["z"], color=C[2], ls="--", label="Ct=1.332 (+100%)")
ax.axhline(2.5, color="k", ls=":", lw=1)
ax.set_xlabel("时间 t (s)"); ax.set_ylabel("z (m)"); ax.legend(fontsize=8)
ax.set_title("(a) 高度响应：10–90% 上升时间 1.51 / 1.12 / 1.11 s", fontsize=10)
ax = axs[1]
ax.plot(b["t"], b["rpm1"], color=C[0], label="Ct=0.666 悬停 6414 RPM")
ax.plot(ch["t"], ch["rpm1"], color=C[1], label="Ct=0.333 悬停 9070 RPM")
ax.plot(cd["t"], cd["rpm1"], color=C[2], ls="--", label="Ct=1.332 悬停 4535 RPM")
ax.axhline(10000, color="k", ls="--", lw=1, label="max_rpm 10000")
ax.set_xlim(0, 4); ax.set_xlabel("时间 t (s)"); ax.set_ylabel("电机1 实际转速 (RPM)"); ax.legend(fontsize=8)
ax.set_title("(b) 转速：Ct 越小，悬停转速越高、越接近 10000 RPM 上限", fontsize=10)
fig.suptitle("任务1.3-2 推力系数摄动：lav2/dynamics/params.py 中 Ct", fontsize=11)
save(fig, "03c_推力系数Ct_高度与转速.png")

# ---------------- Fig 03d: tau_m ----------------
ts = L("tau_slow"); tf = L("tau_fast")
fig, axs = plt.subplots(1, 2, figsize=(11.0, 4.2))
ax = axs[0]
for rr, c, lab in [(b, C[0], "tau_m=0.05 s (默认)"), (ts, C[1], "tau_m=0.25 s (5×慢)"), (tf, C[2], "tau_m=0.01 s (5×快)")]:
    ax.plot(rr["t"], rr["rpm1"], color=c, label=lab)
ax.set_xlim(0, 1.2); ax.set_xlabel("时间 t (s)"); ax.set_ylabel("电机1 实际转速 (RPM)"); ax.legend(fontsize=8)
ax.set_title("(a) 起飞大阶跃下的转速响应（前 1.2 s）", fontsize=10)
ax = axs[1]
for rr, c, lab in [(b, C[0], "tau_m=0.05 s"), (ts, C[1], "tau_m=0.25 s"), (tf, C[2], "tau_m=0.01 s")]:
    ax.plot(rr["t"], rr["z"], color=c, label=lab)
ax.axhline(2.5, color="k", ls=":", lw=1)
ax.set_xlabel("时间 t (s)"); ax.set_ylabel("z (m)"); ax.legend(fontsize=8)
ax.set_title("(b) 高度：tau=0.25 s 时爬升变慢并出现低频振荡", fontsize=10)
fig.suptitle("任务1.3-2 电机时间常数摄动：params.py 中 tau_m（tau_up=tau_down=tau_m）", fontsize=11)
save(fig, "03d_电机时间常数tau_响应.png")

# ---------------- Fig 03e: rate limit ----------------
ru = L("rate_unlimited"); rt = L("rate_tight")
fig, axs = plt.subplots(1, 3, figsize=(13.0, 3.9))
ax = axs[0]
ax.plot(b["t"][:60], b["rpm1"][:60], color=C[0], label="默认 50000 rpm/s")
ax.plot(ru["t"][:60], ru["rpm1"][:60], color=C[2], ls="--", label="放开限幅(∞)")
ax.plot(rt["t"][:60], rt["rpm1"][:60], color=C[1], label="收紧 5000 rpm/s")
ax.set_xlabel("时间 t (s)"); ax.set_ylabel("电机1 实际转速 (RPM)"); ax.legend(fontsize=8)
ax.set_title("(a) 起飞瞬间转速爬升（前 0.6 s）", fontsize=10)
ax = axs[1]
ax.plot(b["t"], b["z"], color=C[0], label="默认 50000 rpm/s")
ax.plot(ru["t"], ru["z"], color=C[2], ls="--", label="放开限幅(∞)")
ax.plot(rt["t"], rt["z"], color=C[1], label="收紧 5000 rpm/s")
ax.axhline(2.5, color="k", ls=":", lw=1)
ax.set_xlim(0, 6); ax.set_ylim(0, 4); ax.set_xlabel("时间 t (s)"); ax.set_ylabel("z (m)"); ax.legend(fontsize=8)
ax.set_title("(b) 高度：收紧后 2 s 内失稳飞散", fontsize=10)
ax = axs[2]
ax.plot(b["t"], tilt(b), color=C[0], label="默认 50000 rpm/s")
ax.plot(ru["t"], tilt(ru), color=C[2], ls="--", label="放开限幅(∞)")
ax.plot(rt["t"], tilt(rt), color=C[1], label="收紧 5000 rpm/s")
ax.set_xlim(0, 4); ax.set_xlabel("时间 t (s)"); ax.set_ylabel("机身倾角 (deg)"); ax.legend(fontsize=8)
ax.set_title("(c) 倾角：默认峰值 15.1°，放开后 7.3°", fontsize=10)
fig.suptitle("任务1.3-2 转速变化率限幅对照（params.py: rotor_rpm_rate_limit / rotor.py: commands_rate 裁剪）", fontsize=11)
save(fig, "03e_转速限幅_转速高度倾角.png")
print("done")
