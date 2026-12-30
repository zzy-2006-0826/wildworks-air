"""在独立进程中运行一个场景并保存 npz 轨迹 + json 指标。
用法: python run_one.py <name> <outdir> [duration] [target_json] [schedule_json]
"""
import importlib.resources as ir
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sim_lav2

name = sys.argv[1]
outdir = Path(sys.argv[2])
outdir.mkdir(parents=True, exist_ok=True)
duration = float(sys.argv[3]) if len(sys.argv) > 3 else 15.0
target = np.array(json.loads(sys.argv[4]), float) if len(sys.argv) > 4 else sim_lav2.DEFAULT_TARGET.copy()
schedule = None
if len(sys.argv) > 5:
    schedule = [(float(t0), np.array(vec, float)) for t0, vec in json.loads(sys.argv[5])]

scene = str(ir.files("lav2.assets").joinpath("mjcf/scene.xml"))
res = sim_lav2.run(scene, target0=target, duration=duration, target_schedule=schedule)
np.savez(outdir / f"{name}.npz", **res)

t = res["t"]
tx, ty, tz, tyaw = res["tx"][0], res["ty"][0], res["tz"][0], res["tyaw"][0]
m = {}
last = t > t[-1] - 2.0
m["final_x"] = float(res["x"][last].mean()); m["final_y"] = float(res["y"][last].mean())
m["final_z"] = float(res["z"][last].mean())
m["ss_err_x"] = float(tx - res["x"][last].mean()); m["ss_err_y"] = float(ty - res["y"][last].mean())
m["ss_err_z"] = float(tz - res["z"][last].mean())
yaw_err = np.arctan2(np.sin(tyaw - res["yaw"]), np.cos(tyaw - res["yaw"]))
m["ss_err_yaw"] = float(yaw_err[last].mean())
m["max_roll"] = float(np.abs(res["roll"]).max()); m["max_pitch"] = float(np.abs(res["pitch"]).max())


def overshoot(v, tgt, tt):
    """首次到达目标之后的最大超调（只在越过目标后统计）。"""
    if tgt >= 0:
        idx = np.nonzero(v >= tgt)[0]
        if len(idx) == 0:
            return 0.0, None
        i0 = idx[0]; k = i0 + int(np.argmax(v[i0:]))
        return float(max(0.0, v[k] - tgt)), float(tt[k])
    idx = np.nonzero(v <= tgt)[0]
    if len(idx) == 0:
        return 0.0, None
    i0 = idx[0]; k = i0 + int(np.argmin(v[i0:]))
    return float(max(0.0, tgt - v[k])), float(tt[k])


m["x_overshoot"], m["t_xpeak"] = overshoot(res["x"], tx, t)
m["y_overshoot"], m["t_ypeak"] = overshoot(res["y"], ty, t)
m["yaw_overshoot"], m["t_yawpeak"] = overshoot(res["yaw"], tyaw, t)
m["z_overshoot"], m["t_zpeak"] = overshoot(res["z"], tz, t)
m["tilt_deg_max"] = float(np.degrees(np.arccos(np.clip(np.cos(res["roll"]) * np.cos(res["pitch"]), -1, 1))).max())
z = res["z"]
i10 = np.argmax(z >= 0.1 * tz) if (z >= 0.1 * tz).any() else -1
i90 = np.argmax(z >= 0.9 * tz) if (z >= 0.9 * tz).any() else -1
m["rise_10_90"] = float(t[i90] - t[i10]) if (i10 >= 0 and i90 >= 0) else None
outside = (np.abs(res["x"] - tx) > 0.05) | (np.abs(res["y"] - ty) > 0.05) | (np.abs(res["z"] - tz) > 0.05) | (np.abs(yaw_err) > 0.05)
idx = np.nonzero(outside)[0]
m["settle_t_5cm"] = float(t[idx[-1]]) if len(idx) else 0.0
rpm = np.stack([res["rpm1"], res["rpm2"], res["rpm3"], res["rpm4"]], 1)
rate = np.abs(np.diff(rpm, axis=0)) / np.diff(t)[:, None]
m["rpm_rate_peak_1s"] = float(rate[t[1:] < 1.0].max())
m["rpm_peak"] = float(rpm.max()); m["rpm_final"] = float(rpm[last].mean())
m["Tcmd_max"] = float(res["Tcmd"].max())
m["thrust_peak_sum"] = float((res["f1"] + res["f2"] + res["f3"] + res["f4"]).max())
(outdir / f"{name}.json").write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
print("DONE", name, json.dumps(m, ensure_ascii=False))
