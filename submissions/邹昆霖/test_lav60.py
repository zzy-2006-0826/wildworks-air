"""用已安装 MuJoCo 的 Python 在 LAV60-platform 根目录运行本脚本。"""
from pathlib import Path
import sys
import math
import mujoco as mj

sys.path.insert(0, str(Path.cwd()))
from dynamics.params import VehicleParams

p = VehicleParams()
m = mj.MjModel.from_xml_path("LAV60/scene.xml")
f = p.mass * p.g / 4
omega = math.sqrt(f / p.cT) * math.pi / 30
print(f"cT={p.cT:.9g}, Fmax={p.cT*p.max_rpm**2:.6f} N, Fh={f:.5f} N")
print(f"nh={omega*30/math.pi:.3f} RPM, T/W={p.cT*p.max_rpm**2/f:.5f}")
for case, spin, lift, bias in (("spin", omega, 0, 0), ("motor", 0, f, 0),
                               ("+yaw", 0, f, .01), ("-yaw", 0, f, -.01)):
    d = mj.MjData(m)
    mj.mj_resetDataKeyframe(m, d, m.key("hover").id)
    d.ctrl[:] = 0  # hover 关键帧自带非零转速和推力，必须清空
    for i in range(1, 5):
        d.actuator(f"rotor{i}_spin").ctrl[0] = spin
        d.actuator(f"rotor{i}_motor").ctrl[0] = lift
        d.actuator(f"rotor{i}_torque").ctrl[0] = bias
    for k in range(1, 101):
        mj.mj_step(m, d)
        if k in (30, 100):
            w, x, y, z = d.qpos[3:7]
            yaw = math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
            print(f"{case:5s} t={d.time:.2f} z={d.qpos[2]:.7f} yaw={math.degrees(yaw):+.4f} deg wz={d.qvel[5]:+.6f} rad/s")
