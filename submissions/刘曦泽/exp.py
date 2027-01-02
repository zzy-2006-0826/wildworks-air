"""LAV2 第九周实验驱动脚本（复用课程自带 pid 控制器 / mixer / rotor 动力学）。

用法： python exp.py <实验名>
输出： work/<实验名>/ 下 记录.csv + 汇总.json + 渲染帧
"""

import json
import os
import sys

import numpy as np
import mujoco

ROOT = os.environ.get("LAV2_ROOT", r"D:\第九周作业_刘曦泽\LAV2-tutorial\LAV2-tutorial")
MJCF = os.path.join(ROOT, "lav2", "assets", "mjcf")
OUT = os.environ.get("WORK_DIR", r"D:\第九周作业_刘曦泽\work")
sys.path.insert(0, ROOT)

from lav2.controller.mixer import Mixer          # noqa: E402
from lav2.controller.pid import FlightController  # noqa: E402
from lav2.controller.run import _quat_to_euler  # noqa: E402
from lav2.dynamics.params import VehicleParams  # noqa: E402
from lav2.dynamics.rotor import RotorDynamics   # noqa: E402

TARGET = np.array([3.0, -2.0, 3.5, 0.0, 0.0, 0.0, 0.0, 0.0, np.pi / 2, 0.0, 0.0, 0.0])
MASK = [1, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0]


class Sim:
    def __init__(self, patch=None, params=None):
        self.p = params or VehicleParams()
        self.ctrl = FlightController(params=self.p, control_mask=MASK)
        self.mixer = Mixer(params=self.p)
        self.rotor = RotorDynamics(params=self.p)
        self.xml = os.path.join(MJCF, "LAV2.xml")
        self.backup = None
        if patch:
            self.backup = open(self.xml, encoding="utf-8").read()
            open(self.xml, "w", encoding="utf-8").write(self.backup.replace(*patch))
        self.m = mujoco.MjModel.from_xml_path(os.path.join(MJCF, "scene.xml"))
        self.d = mujoco.MjData(self.m)

    def restore(self):
        if self.backup is not None:
            open(self.xml, "w", encoding="utf-8").write(self.backup)

    def run(self, target, T=15.0):
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        self.ctrl.reset()
        self.rotor.reset()
        d.ctrl[:] = 0.0
        dt = m.opt.timestep
        rec = []
        for _ in range(int(T / dt)):
            gyro = d.sensor("body_gyro").data.copy()
            wq = d.sensor("world_quat").data.copy()
            wp = d.sensor("world_pos").data.copy()
            wv = d.sensor("world_linvel").data.copy()
            euler = _quat_to_euler(wq)
            cmd = self.ctrl.update(target, np.concatenate([wp, wv, euler, gyro]))
            rc = self.mixer.calculate_rotor_commands(cmd)
            out = self.rotor.update(rc)
            for i in range(4):
                d.actuator(f"spin{i + 1}").ctrl[0] = self.rotor.commands[i] * np.pi / 30
                d.actuator(f"thrust{i + 1}").ctrl[0] = out[i]
                d.actuator(f"torque{i + 1}").ctrl[0] = out[i + 4]
            mujoco.mj_step(m, d)
            rec.append([d.time, *d.qpos[:3], *wp, *euler, *wv, *self.rotor.commands])
        return np.array(rec)


def metrics(rec, target, T):
    t, pos, eul, vel = rec[:, 0], rec[:, 1:4], rec[:, 7:10], rec[:, 10:13]
    err = pos - target[0:3]
    tail = t > T - 2.0
    out = {
        "final_pos": pos[-1].round(4).tolist(),
        "final_err_norm": round(float(np.linalg.norm(err[-1])), 4),
        "final_err_xyz": err[-1].round(4).tolist(),
        "err_tail_mean_xyz": err[tail].mean(axis=0).round(4).tolist(),
        "sensor_err_tail_xyz": (rec[tail, 4:7] - target[0:3]).mean(axis=0).round(4).tolist(),
        "z_overshoot_pct": round(float((pos[:, 2].max() - target[2]) / target[2] * 100), 2),
        "z_max": round(float(pos[:, 2].max()), 4),
        "xy_overshoot_m": round(float(max(pos[:, 0].max() - target[0], pos[:, 1].min() - target[1], 0.0)), 4),
        "t_reach_2pct": round(float(t[np.argmax(np.linalg.norm(err, axis=1) < 0.02 * np.linalg.norm(target[0:3]))]), 2),
        "yaw_final": round(float(eul[-1, 2]), 4),
        "roll_pitch_max_deg": round(float(np.degrees(np.abs(eul[:, :2]).max())), 2),
        "roll_pitch_rms_tail_deg": round(float(np.degrees(np.sqrt((eul[tail, :2] ** 2).mean()))), 3),
        "rpm_final": rec[-1, 13:17].round(1).tolist(),
    }
    return out


def render(sim, name, target=None):
    try:
        r = mujoco.Renderer(sim.m, 480, 640)
        r.update_scene(sim.d, camera="track")
        img = r.render()
        r.close()
    except Exception as exc:  # noqa: BLE001
        print("render failed:", exc)
        return None
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9.6, 7.2), dpi=110)
    ax.imshow(img)
    ax.axis("off")
    p = sim.d.qpos[:3]
    ax.set_title(
        f"LAV2 @ MuJoCo  t={sim.d.time:.2f}s   pos=({p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f})"
        + (f"   target=({target[0]:.2f}, {target[1]:.2f}, {target[2]:.2f})" if target is not None else ""),
        fontsize=12,
    )
    path = os.path.join(OUT, name, "frame.png")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def experiment(name, patch=None, params=None, T=15.0, do_render=True):
    os.makedirs(os.path.join(OUT, name), exist_ok=True)
    sim = Sim(patch=patch, params=params)
    sid = mujoco.mj_name2id(sim.m, mujoco.mjtObj.mjOBJ_SITE, "imu")
    print("imu site pos =", sim.m.site_pos[sid], "| mass =", sim.m.body_mass[1] if sim.m.nbody > 1 else None)
    try:
        rec = sim.run(TARGET, T=T)
        res = metrics(rec, TARGET, T)
        np.savetxt(os.path.join(OUT, name, "record.csv"), rec, delimiter=",",
                   header="t,x,y,z,xm,ym,zm,roll,pitch,yaw,vx,vy,vz,rpm1,rpm2,rpm3,rpm4", comments="")
        res["name"] = name
        res["patch"] = list(patch) if patch else None
        res["params"] = params_desc
        json.dump(res, open(os.path.join(OUT, name, "summary.json"), "w", encoding="utf-8"),
                  ensure_ascii=False, indent=2)
        if do_render:
            render(sim, name, TARGET)
        print(json.dumps(res, ensure_ascii=False))
        return res
    finally:
        sim.restore()


params_desc = None

if __name__ == "__main__":
    name = sys.argv[1]
    if name == "all":  # 依次跑完全部实验（每组独立进程，保证参数互不污染）
        import subprocess

        for n in ("baseline", "imu_offset", "rotor_offset", "mass2x", "inertia2x",
                  "ct_up", "ct_down", "tau_up", "rate_limit_soft", "rate_limit", "rate_free"):
            subprocess.run([sys.executable, __file__, n], check=True)
        raise SystemExit(0)
    if name == "baseline":
        experiment(name, T=15.0)
    elif name == "imu_offset":
        experiment(name, patch=('<site name="imu" pos="0 0 -.01"/>',
                                '<site name="imu" pos="0.08 0 -.01"/>'))
    elif name == "rotor_offset":
        experiment(name, patch=('<body name="rotor3" pos=".0952 .114423 .036"',
                                '<body name="rotor3" pos=".1452 .114423 .036"'))
    elif name == "mass2x":
        experiment(name, patch=('mass="2.1" diaginertia=".015 .0348 .042503"',
                                'mass="4.2" diaginertia=".015 .0348 .042503"'))
    elif name == "inertia2x":
        experiment(name, patch=('mass="2.1" diaginertia=".015 .0348 .042503"',
                                'mass="2.1" diaginertia=".03 .0696 .085006"'))
    elif name == "ct_up":
        p = VehicleParams()
        p.cT = 1.2 * p.cT
        p.hover_throttle = (p.mass * p.g) / (4.0 * p.cT * np.cos(p.alpha) * p.max_rpm ** 2)
        params_desc = "cT x1.2（等价 params.py: Ct=0.7992）"
        experiment(name, params=p)
    elif name == "ct_down":
        p = VehicleParams()
        p.cT = 0.8 * p.cT
        p.hover_throttle = (p.mass * p.g) / (4.0 * p.cT * np.cos(p.alpha) * p.max_rpm ** 2)
        params_desc = "cT x0.8（等价 params.py: Ct=0.5328）"
        experiment(name, params=p)
    elif name == "tau_up":
        p = VehicleParams()
        p.tau_up = 0.10
        p.tau_down = 0.10
        params_desc = "tau_m=0.10（up/down 同）"
        experiment(name, params=p)
    elif name == "rate_limit":
        p = VehicleParams()
        p.rotor_rpm_rate_limit = 3000.0
        params_desc = "rotor_rpm_rate_limit=3000 rpm/s"
        experiment(name, params=p)
    elif name == "rate_limit_soft":
        p = VehicleParams()
        p.rotor_rpm_rate_limit = 20000.0
        params_desc = "rotor_rpm_rate_limit=20000 rpm/s"
        experiment(name, params=p)
    elif name == "rate_free":
        p = VehicleParams()
        p.rotor_rpm_rate_limit = 1e9
        params_desc = "rotor_rpm_rate_limit=1e9 rpm/s（等效放开限幅）"
        experiment(name, params=p)
    else:
        raise SystemExit(f"unknown experiment {name}")
