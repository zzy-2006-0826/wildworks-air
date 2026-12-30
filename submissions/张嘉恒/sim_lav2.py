"""LAV2 无界面仿真脚本：按 lav2.controller.run._run_flight_control 的同一套流程
(PID 控制器 -> Mixer -> RotorDynamics -> 写入 thrust/torque/spin 执行器) 逐步 mj_step，
用于批量参数对照实验并记录状态量。
用法示例: python sim_lav2.py   # 运行一次默认目标 [1,1,2.5, yaw=1.0]，打印收敛结果
"""
from __future__ import annotations

import importlib.resources as ir

import mujoco
import numpy as np

from lav2.controller.mixer import Mixer
from lav2.controller.pid import FlightController
from lav2.dynamics.params import VehicleParams
from lav2.dynamics.rotor import RotorDynamics


def quat_to_euler(q):
    q1, q2, q3, q4 = q
    return np.array(
        [
            np.arctan2(2 * (q1 * q2 + q3 * q4), 1 - 2 * (q2**2 + q3**2)),
            np.arcsin(np.clip(2 * (q1 * q3 - q4 * q2), -1.0, 1.0)),
            np.arctan2(2 * (q1 * q4 + q2 * q3), 1 - 2 * (q3**2 + q4**2)),
        ]
    )


# target: [x, y, z, vx, vy, vz, roll, pitch, yaw, wx, wy, wz]
DEFAULT_TARGET = np.array([1.0, 1.0, 2.5, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])


def run(scene_xml: str, target0=None, duration: float = 15.0, target_schedule=None, log: bool = True):
    """运行一次无界面飞行，返回各状态量的时间序列字典。

    target_schedule: [(t_start, new_target_12vec), ...] 用于在中途切换目标(如偏航阶跃)。
    """
    m = mujoco.MjModel.from_xml_path(scene_xml)
    d = mujoco.MjData(m)
    ctrl = FlightController()
    mixer = Mixer()
    rotor = RotorDynamics()
    target = (DEFAULT_TARGET if target0 is None else np.asarray(target0, float)).copy()
    sched = sorted(target_schedule or [], key=lambda x: x[0])

    rows = []
    n = int(round(duration / m.opt.timestep))
    for _ in range(n):
        if d.time < 1e-4:  # 与 run.py control_callback 的复位逻辑一致
            ctrl.reset()
            rotor.reset()
            d.ctrl[:] = 0.0
        while sched and d.time >= sched[0][0] - 1e-9:
            target = np.asarray(sched.pop(0)[1], float).copy()
        # 与 run.py _run_flight_control 完全相同的传感器读取与状态拼接
        body_gyro = d.sensor("body_gyro").data.copy()
        world_quat = d.sensor("world_quat").data.copy()
        world_pos = d.sensor("world_pos").data.copy()
        world_linvel = d.sensor("world_linvel").data.copy()
        euler = quat_to_euler(world_quat)
        flight_cmd = ctrl.update(target, np.concatenate([world_pos, world_linvel, euler, body_gyro]))
        rotor_commands = mixer.calculate_rotor_commands(flight_cmd)
        output = rotor.update(rotor_commands)
        for i in range(4):
            d.actuator(f"spin{i + 1}").ctrl[0] = rotor.commands[i] * np.pi / 30
            d.actuator(f"thrust{i + 1}").ctrl[0] = output[i]
            d.actuator(f"torque{i + 1}").ctrl[0] = output[i + 4]
        if log:
            rows.append(
                np.concatenate(
                    [[d.time], world_pos, world_linvel, euler, body_gyro, flight_cmd,
                     rotor.commands.copy(), rotor_commands, output[:4], target[:3], [target[8]], d.qpos[0:3]]
                )
            )
        mujoco.mj_step(m, d)
    arr = np.array(rows)
    keys = ["t", "x", "y", "z", "vx", "vy", "vz", "roll", "pitch", "yaw", "wx", "wy", "wz",
            "Tcmd", "Mx", "My", "Mz", "rpm1", "rpm2", "rpm3", "rpm4", "cmd1", "cmd2", "cmd3", "cmd4",
            "f1", "f2", "f3", "f4", "tx", "ty", "tz", "tyaw", "bx", "by", "bz"]
    return {k: arr[:, i] for i, k in enumerate(keys)}


if __name__ == "__main__":
    scene = str(ir.files("lav2.assets").joinpath("mjcf/scene.xml"))
    res = run(scene, duration=15.0)
    print("final pos (IMU site) = (%.4f, %.4f, %.4f), yaw=%.4f rad" % (res["x"][-1], res["y"][-1], res["z"][-1], res["yaw"][-1]))
    print("final body origin (qpos) = (%.4f, %.4f, %.4f)" % (res["bx"][-1], res["by"][-1], res["bz"][-1]))
