"""一键复现全部对照实验：逐个场景临时修改 LAV2-tutorial 源文件 -> 子进程运行 run_one.py ->
最后（含异常中断）还原为原始文件。运行环境：已配好依赖的 LAV2-tutorial 虚拟环境 python。
用法: python run_experiments.py [场景名 ...]    # 不带参数则跑全部场景
输出: ./lav2_experiment_out/<场景名>.npz / .json
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def find_root():
    for q in [HERE, *HERE.parents]:
        if (q / "LAV2-tutorial").exists():
            return q
    raise SystemExit("未找到 LAV2-tutorial 目录，请把本脚本放在包含 LAV2-tutorial 的项目目录下")


ROOT = find_root()
P = ROOT / "LAV2-tutorial"
OUT = HERE / "lav2_experiment_out"
OUT.mkdir(exist_ok=True)

XML = "lav2/assets/mjcf/LAV2.xml"
PARAMS = "lav2/dynamics/params.py"
ROTOR = "lav2/dynamics/rotor.py"
RUN = "lav2/controller/run.py"
FILES = [XML, PARAMS, ROTOR, RUN]

# 快照原始文件到临时目录，结束时还原
BACKUP = Path(tempfile.mkdtemp(prefix="lav2_orig_"))
for rel in FILES:
    dst = BACKUP / rel.replace("/", "__")
    shutil.copyfile(P / rel, dst)


def orig_text(rel):
    return (BACKUP / rel.replace("/", "__")).read_text(encoding="utf-8")


def restore():
    for rel in FILES:
        shutil.copyfile(BACKUP / rel.replace("/", "__"), P / rel)
    for pc in P.rglob("__pycache__"):
        shutil.rmtree(pc, ignore_errors=True)


T11 = [3.0, -2.0, 3.5, 0, 0, 0, 0, 0, 1.5707963267948966, 0, 0, 0]

ROTOR_CLIP = """        commands_rate = np.clip(
            commands_rate,
            -self.params.rotor_rpm_rate_limit,
            self.params.rotor_rpm_rate_limit,
        )
"""
ROTOR_CLIP_COMMENTED = """        # commands_rate = np.clip(
        #     commands_rate,
        #     -self.params.rotor_rpm_rate_limit,
        #     self.params.rotor_rpm_rate_limit,
        # )
"""

SCEN = {
    # ---- 任务 1.1 交互控制：目标改为 (3, -2, 3.5), yaw=pi/2 ----
    "baseline": ([], 15.0, None),
    "t11_target": ([], 15.0, T11),
    # ---- 任务 1.2 结构对照：旋翼位姿 / IMU 偏移 ----
    "rotor1_pos": ([(XML, '<body name="rotor1" pos=".0952 -.114423 .036"', '<body name="rotor1" pos=".20 -.114423 .036"')], 8.0, None),
    "rotor1_cant_flip": ([(XML, '<body name="rotor1" pos=".0952 -.114423 .036" axisangle="1 0 0 -8">', '<body name="rotor1" pos=".0952 -.114423 .036" axisangle="1 0 0 8">')], 8.0, None),
    "rotor1_over_r3": ([(XML, '<body name="rotor1" pos=".0952 -.114423 .036" axisangle="1 0 0 -8">', '<body name="rotor1" pos=".0952 .114423 .036" axisangle="1 0 0 8">')], 8.0, None),
    "imu_offset": ([(XML, '<site name="imu" pos="0 0 -.01"/>', '<site name="imu" pos=".2 0 -.01"/>')], 15.0, None),
    # ---- 任务 1.3 质量/惯量 ----
    "mass2": ([(XML, 'mass="2.1" diaginertia=".015 .0348 .042503"', 'mass="4.2" diaginertia=".015 .0348 .042503"')], 15.0, None),
    "inertia2": ([(XML, 'mass="2.1" diaginertia=".015 .0348 .042503"', 'mass="2.1" diaginertia=".03 .0696 .085006"')], 15.0, None),
    "mass2_inertia2": ([(XML, 'mass="2.1" diaginertia=".015 .0348 .042503"', 'mass="4.2" diaginertia=".03 .0696 .085006"')], 15.0, None),
    # ---- 任务 1.3 推进参数 ----
    "ct_half": ([(PARAMS, "    Ct: float = 0.666", "    Ct: float = 0.333")], 15.0, None),
    "ct_double": ([(PARAMS, "    Ct: float = 0.666", "    Ct: float = 1.332")], 15.0, None),
    "ct_rotor_only_half": ([(ROTOR, "self._output[:4] = self.params.cT * commands_sq  # 推力", "self._output[:4] = 0.5 * self.params.cT * commands_sq  # 推力")], 15.0, None),
    "tau_slow": ([(PARAMS, "    tau_m: float = 0.05", "    tau_m: float = 0.25")], 15.0, None),
    "tau_fast": ([(PARAMS, "    tau_m: float = 0.05", "    tau_m: float = 0.01")], 15.0, None),
    # ---- 任务 1.3 转速限幅 ----
    "rate_unlimited": ([(ROTOR, ROTOR_CLIP, ROTOR_CLIP_COMMENTED)], 15.0, None),
    "rate_tight": ([(PARAMS, "    rotor_rpm_rate_limit: float = 50000.0", "    rotor_rpm_rate_limit: float = 5000.0")], 15.0, None),
}

# 带中途偏航阶跃（t=5 s: yaw 1.0 -> 2.5 rad）或质量同步的场景
YAW_STEP = json.dumps([[5.0, [1.0, 1.0, 2.5, 0, 0, 0, 0, 0, 2.5, 0, 0, 0]]])
SCHED = {
    "yawstep_base": ([], 12.0, None, YAW_STEP),
    "yawstep_inertia2": ([(XML, 'mass="2.1" diaginertia=".015 .0348 .042503"', 'mass="2.1" diaginertia=".03 .0696 .085006"')], 12.0, None, YAW_STEP),
    "mass2_synced": ([(XML, 'mass="2.1" diaginertia=".015 .0348 .042503"', 'mass="4.2" diaginertia=".015 .0348 .042503"'),
                      (PARAMS, "    mass: float = 2.1", "    mass: float = 4.2")], 15.0, None, None),
}

only = sys.argv[1:] or (list(SCEN) + list(SCHED))
restore()
try:
    for name in only:
        if name in SCHED:
            patches, dur, target, sched = SCHED[name]
        else:
            patches, dur, target = SCEN[name]
            sched = None
        try:
            for rel, old, new in patches:
                txt = orig_text(rel)
                assert old in txt, (name, rel, old)
                (P / rel).write_text(txt.replace(old, new, 1), encoding="utf-8")
            cmd = [sys.executable, str(HERE / "run_one.py"), name, str(OUT), str(dur)]
            if target is not None:
                cmd.append(json.dumps(target))
            if sched is not None:
                if target is None:
                    cmd.append(json.dumps([1.0, 1.0, 2.5, 0, 0, 0, 0, 0, 1.0, 0, 0, 0]))
                cmd.append(sched)
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=900, env=env)
            if r.returncode != 0:
                print(name, "FAILED", r.stderr[-2000:])
            else:
                m = json.loads((OUT / f"{name}.json").read_text(encoding="utf-8"))
                print(f"== {name}: final=({m['final_x']:.3f},{m['final_y']:.3f},{m['final_z']:.3f}) "
                      f"ss_err=({m['ss_err_x']:+.4f},{m['ss_err_y']:+.4f},{m['ss_err_z']:+.4f},{m['ss_err_yaw']:+.4f}) "
                      f"over(x,y,yaw)=({m['x_overshoot']:.3f},{m['y_overshoot']:.3f},{m['yaw_overshoot']:.3f}) "
                      f"tiltMax={m['tilt_deg_max']:.1f}deg rpmPeak={m['rpm_peak']:.0f} rise={m['rise_10_90']} settle={m['settle_t_5cm']:.2f}")
        finally:
            restore()
finally:
    restore()
    shutil.rmtree(BACKUP, ignore_errors=True)
print("all originals restored")
