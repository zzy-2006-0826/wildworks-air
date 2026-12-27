"""已安装 lav2 时，直接运行可导出 results/week09/*.csv，传 --demo 可交互飞行。"""
import argparse
from pathlib import Path
from importlib.resources import files
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from lav2.controller import run
from lav2.dynamics.params import VehicleParams
from lav2.dynamics.rotor import RotorDynamics

# (初始目标, 6 秒时的新目标, XML 修改, 电机参数)。每个目标取 x, y, z, yaw。
POINT = (3, -2, 3.5, np.pi / 2)
UP = (0, 0, 2.5, 0)
SIDE = (3, 0, 2.5, 0)
HIGH = (0, 0, 5.5, 0)
STEP = (3, 0, 5.5, np.pi / 2)
CASES = {
    "point": (POINT, None, "", {}),
    "imu": (POINT, None, "imu", {}),
    "up": (UP, None, "", {}),
    "rotor": (UP, None, "rotor", {}),
    "mass": (UP, None, "mass", {}),
    "feedforward": (UP, None, "mass", {}),  # 单独诊断质量前馈，保留原 mass 组
    "side": (UP, SIDE, "", {}),
    "inertia": (UP, SIDE, "inertia", {}),
    "rise": (UP, HIGH, "", {}),
    "slow": (UP, HIGH, "", {"tau_m": 0.10}),
    "limit": (UP, STEP, "", {}),
    "free": (UP, STEP, "", {"rotor_rpm_rate_limit": np.inf}),
}
HEADER = ("t,x,y,z,vx,vy,vz,roll,pitch,yaw,p,q,r,cx,cy,cz,bx,by,bz,"
          "n1,n2,n3,n4,F1,F2,F3,F4,Fsum,Fz,ncon,ax,ay,az,lvx,lvy,lvz,support_z,tau_z")
# t 单位 s，位置 m，速度 m/s，欧拉角 °，角速度 rad/s，转速 RPM，力 N，比力 m/s²。
# x/y/z 对应 imu，c 对应根刚体质心，b 对应机体原点，Fz 为四桨推力在世界 z 上的投影。
# lv 为站点与质心的速度差 (m/s)。support_z 是竖直约束力 (N)，tau_z 是执行器偏航力矩 (N·m)。


def model(change):
    folder = Path(str(files("lav2.assets"))) / "mjcf"
    tree = ET.parse(folder / "LAV2.xml")
    if change == "rotor":
        tree.find(".//body[@name='rotor1']").set("pos", ".1152 -.114423 .036")
    if change == "imu":
        tree.find(".//site[@name='imu']").set("pos", ".15 0 -.01")
    inertia = tree.find(".//body[@name='LAV2']/inertial")
    if change == "mass":
        inertia.set("mass", "4.2")
    if change == "inertia":
        inertia.set("diaginertia", ".030 .0696 .085006")
    # 虚拟文件系统让同名模型彼此独立，不写回 XML。
    assets = {"meshes/" + path.name: path.read_bytes()
              for path in (folder / "meshes").glob("*.stl")}
    assets["LAV2.xml"] = ET.tostring(tree.getroot(), encoding="utf-8")
    return mj.MjModel.from_xml_string((folder / "scene.xml").read_text(encoding="utf-8"), assets=assets)


def flight(name, capture=None):
    start, step, change, motor = CASES[name]
    m = model(change)
    d = mj.MjData(m)
    assert np.isclose(m.opt.timestep, 0.01)
    run.target = np.zeros(12)
    idx = [0, 1, 2, 8]
    run.target[idx] = start
    run.input_mode = run.previous_input_mode = 0
    run.flight_control_mode = "cmd_pos"
    run.flight_controller = run._init_flight_controller("pid", "cmd_pos")
    if name == "feedforward":
        run.flight_controller = run.FlightController(params=VehicleParams(mass=4.2))
    run.rotor_dynamics = RotorDynamics(VehicleParams())
    run.logger = run.Logger(logging_freq_hz=100, duration_sec=13)
    axes = [m.site(f"rotor{i}_site").id for i in range(1, 5)]
    rows = []
    jac = np.empty((3, m.nv))
    mj.set_mjcb_control(run.control_callback)
    try:
        for i in range(1201):
            if i == 600 and step is not None:
                run.target[idx] = step
                if motor:  # 悬停段保持完全一致，切换参数时继承四个电机的已有转速
                    rpm = run.rotor_dynamics.commands.copy()
                    run.rotor_dynamics = RotorDynamics(VehicleParams(**motor))
                    run.rotor_dynamics.commands[:] = rpm
            # Euler 积分器下，传感器、xpos 及 actuator_force 均对应本步计算时刻。
            t = d.time
            v = d.qvel.copy()
            mj.mj_step(m, d)
            pos, vel = d.sensor("world_pos").data, d.sensor("world_linvel").data
            angles = np.degrees(run._quat_to_euler(d.sensor("world_quat").data))
            body = d.body("LAV2")
            forces = d.actuator_force[4:8]
            mj.mj_jacBodyCom(m, d, jac, None, body.id)
            lever_v = vel - jac @ v
            row = [t, *pos, *vel, *angles, *d.sensor("body_gyro").data,
                   *body.xipos, *body.xpos, *run.rotor_dynamics.commands,
                   *forces, forces.sum(), forces @ d.site_xmat[axes, 8],
                   d.ncon, *d.sensor("body_linacc").data, *lever_v,
                   d.qfrc_constraint[2], d.qfrc_actuator[5]]
            rows.append(row)
            if capture is not None:
                capture(i, m, d, row)
    finally:
        mj.set_mjcb_control(None)
    return np.asarray(rows)


def demo(seconds=None):
    """用课程加载器、键盘和控制回调运行，可调整目标并实时读取站点坐标。"""
    import glfw
    import time

    run.INITIAL_TARGET[[0, 1, 2, 8]] = POINT
    run.target = run.INITIAL_TARGET.copy()
    run.flight_controller = run._init_flight_controller("pid", "cmd_pos")
    if not glfw.init():
        raise RuntimeError("需要图形桌面。无显示器时可不带 --demo 导出数据。")
    window = glfw.create_window(1000, 640, "LAV2 | MuJoCo | PID cmd_pos", None, None)
    if not window:
        glfw.terminate()
        raise RuntimeError("无法打开 GLFW 窗口。")
    paused = False

    def keys(win, key, scancode, action, mods):
        nonlocal paused
        if action != glfw.PRESS:
            return
        if key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(win, True)
        elif key == glfw.KEY_SPACE:
            paused = not paused
        elif glfw.KEY_0 <= key <= glfw.KEY_8:
            run.key_callback(key)

    glfw.set_key_callback(window, keys)
    glfw.make_context_current(window)
    glfw.swap_interval(1)
    m, d = run.load_callback()
    scene, cam, opts = mj.MjvScene(m, maxgeom=1000), mj.MjvCamera(), mj.MjvOption()
    cam.distance, cam.elevation, cam.azimuth = .88, -32, 136
    width, _ = glfw.get_framebuffer_size(window)
    ctx = mj.MjrContext(m, 200 if width >= 1600 else 150)
    t0 = time.monotonic()
    print("1 至 8 改目标，0 恢复目标，空格暂停，Esc 退出。")
    try:
        while not glfw.window_should_close(window):
            glfw.poll_events()
            if paused:
                t0 = time.monotonic() - d.time
            else:
                now = time.monotonic()
                t0 = max(t0, now - d.time - .1)  # 窗口拖动等长停顿后避免一次追赶过多步
                while d.time <= now - t0:
                    mj.mj_step(m, d)
                    if int(round(d.time * 100)) % 100 == 1:
                        print(f"t={d.time-.01:.2f}  xyz (m) =", d.sensor("world_pos").data.round(6))
                if seconds and d.time >= seconds:
                    break
            cam.lookat[:] = d.body("LAV2").xpos
            mj.mjv_updateScene(m, d, opts, None, cam, mj.mjtCatBit.mjCAT_ALL, scene)
            rect = mj.MjrRect(0, 0, *glfw.get_framebuffer_size(window))
            mj.mjr_render(rect, scene, ctx)
            pos = d.sensor("world_pos").data
            yaw = np.degrees(run._quat_to_euler(d.sensor("world_quat").data)[2])
            label = (f"t = {max(d.time-.01,0):.2f} s    {'PAUSED' if paused else 'PID / cmd_pos'}\n"
                     f"Target (m)   {run.target[:3].round(3)}\nIMU (m)      {pos.round(4)}\n"
                     f"Yaw (deg)   {yaw:.2f}  /  {np.degrees(run.target[8]):.2f}")
            mj.mjr_overlay(mj.mjtFont.mjFONT_NORMAL, mj.mjtGridPos.mjGRID_TOPLEFT, rect, label, "", ctx)
            glfw.swap_buffers(window)
            time.sleep(.002)
    finally:
        mj.set_mjcb_control(None)
        ctx.free()
        glfw.destroy_window(window)
        glfw.terminate()


def batch():
    output = Path("results/week09")
    output.mkdir(exist_ok=True, parents=True)
    for key in CASES:
        data = flight(key)
        np.savetxt(output / f"{key}.csv", data, delimiter=",", header=HEADER,
                   comments="", fmt="%.12g")
        print(key, "  t(s)  x(m)  y(m)  z(m)  yaw(deg)  Fz(N)")
        for k in (0, 100, 200, 400, 599, 600, 610, 700, 1000, 1200):
            print("  ", data[k, [0, 1, 2, 3, 9, 28]].round(6))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="打开交互窗口并使用新目标")
    if parser.parse_args().demo:
        demo()
    else:
        batch()
