# LAV60 执行器通道辨识（选做 2.2）：spin / motor / torque 三类通道对比；用法 python test_lav60.py [scene.xml]
import sys
import numpy as np
import mujoco

RHO, R, CT, MAXRPM, G, M = 1.184, 0.114, 0.513579, 7000.0, 9.81, 3.18
TMAX = CT * RHO * (MAXRPM / 60) ** 2 * (2 * R) ** 4   # 22.366 N，单桨最大推力
K = TMAX / MAXRPM**2                                  # 4.5645e-7 N/rpm^2
TH, NH = M * G / 4, (M * G / 4 / (TMAX / MAXRPM**2)) ** 0.5   # 悬停 7.799 N @ 4133.5 rpm
m = mujoco.MjModel.from_xml_path(sys.argv[1] if len(sys.argv) > 1 else "scene.xml")
d = mujoco.MjData(m)
def run(ch, v, tor=0.0, sec=2.0):
    """清零全通道 → 只驱动 rotor1..4 的 ch 通道（可叠加反扭矩）→ 仿真 sec 秒。"""
    mujoco.mj_resetData(m, d)
    d.ctrl[:] = 0.0
    for k in range(4):
        for nm, val in ((f"rotor{k+1}_{ch}", v), (f"rotor{k+1}_torque", tor)):
            d.ctrl[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, nm)] = val
    for _ in range(int(sec / m.opt.timestep)):
        mujoco.mj_step(m, d)
    w, x, y, z = d.qpos[3:7]
    return d.qpos[:3].copy(), np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


print(f"dt={m.opt.timestep}s Tmax={TMAX:.3f}N 悬停={TH:.3f}N@{NH:.1f}rpm 推重比={4*TMAX/(M*G):.3f}")
for tag, a in [("spin@悬停转速", ("spin", NH, 0)), ("motor@mg/4", ("motor", TH, 0)),
               ("motor+扭矩+0.05", ("motor", TH, 0.05)), ("motor+扭矩-0.05", ("motor", TH, -0.05))]:
    p, yaw = run(*a)
    print(f"{tag:<16} z={p[2]:+.4f} m |xy|={np.hypot(*p[:2]):.4f} yaw={yaw:+.4f} rad")
