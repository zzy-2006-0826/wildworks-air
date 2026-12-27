"""重跑六对实验，用 MuJoCo 的两个视口显示并截帧。与 replay_lav2.py 放在一起。"""
from pathlib import Path
from types import SimpleNamespace
import glfw
import mujoco as mj
import numpy as np
from PIL import Image
from replay_lav2 import flight, HEADER

# 两个视口取同一采样点，左列基准，右列单项修改。视角参数为方位、仰角、距离。
PAIRS = [
    ("02_旋翼位置", "up", "rotor", 178, (90, -66, .76)),
    ("03_IMU偏移", "point", "imu", 1000, (180, -90, .78)),
    ("04_机身质量", "up", "mass", 200, (133, -24, .76)),
    ("05_转动惯量", "side", "inertia", 605, (74, -19, .72)),
    ("06_电机滞后", "rise", "slow", 650, (132, -22, .96)),
    ("07_转速变化率", "limit", "free", 601, (132, -32, .83)),
]


def mark(scene, point, color, size=.015):
    g = scene.geoms[scene.ngeom]
    mj.mjv_initGeom(g, mj.mjtGeom.mjGEOM_SPHERE, [size]*3, point,
                    np.eye(3).ravel(), color)
    g.emission = .35
    scene.ngeom += 1


def thrust_vectors(scene, d):
    for i in range(1, 5):
        site = d.site(f"rotor{i}_site")
        length = .021 * d.actuator(f"thrust{i}").force[0]
        g = scene.geoms[scene.ngeom]
        kind = mj.mjtGeom.mjGEOM_ARROW
        mj.mjv_initGeom(g, kind, np.zeros(3), site.xpos, np.eye(3).ravel(), [1, .63, .06, 1])
        mj.mjv_connector(g, kind, .006, site.xpos, site.xpos + length*site.xmat[2::3])
        g.emission = .4
        scene.ngeom += 1


def view(index, right, m, d, row, rect, view_angles, scale):
    v = SimpleNamespace(**dict(zip(HEADER.split(","), row)))
    scene = mj.MjvScene(m, maxgeom=1200)
    ctx = mj.MjrContext(m, scale)
    cam = mj.MjvCamera()
    cam.azimuth, cam.elevation, cam.distance = view_angles
    cam.lookat[:] = d.body("LAV2").xpos
    if index == 2:
        cam.lookat[0] = -.04
    if index == 3:
        cam.lookat[1] = -2.075
    if index == 6:
        cam.lookat[2] = 3.36
    if index == 7:
        cam.lookat[2] += .04
    opt = mj.MjvOption()
    mj.mjv_updateScene(m, d, opt, None, cam, mj.mjtCatBit.mjCAT_ALL, scene)
    if index == 2:
        mark(scene, d.site("rotor1_site").xpos, [1, .55, .05, 1])
        title = f"Rotor 1     x = {1000*m.body('rotor1').pos[0]:.1f} mm"
        readout = f"x = {v.x:+.4f} m     pitch = {v.pitch:+.3f} deg     yaw = {v.yaw:.3f} deg"
    elif index == 3:
        # 俯视图只标注水平坐标。抬高标记避免机壳遮挡，重合时显示双色。
        plane = v.bz + .09
        mark(scene, [v.cx, v.cy, plane], [0, .85, .89, 1], .020)
        mark(scene, [v.x, v.y, plane+.014], [1, .52, .01, 1], .012)
        title = f"IMU     x = {1000*m.site('imu').pos[0]:.0f} mm"
        readout = f"IMU y = {v.y:.4f} m     COM y = {v.cy:.4f} m     yaw = {v.yaw:.2f} deg"
    elif index == 4:
        title = f"Body mass     {m.body('LAV2').mass[0]:.1f} kg"
        readout = f"z = {v.z:.4f} m     Fz = {v.Fz:.3f} N     contacts = {v.ncon}"
    elif index == 5:
        title = f"Pitch inertia     {m.body('LAV2').inertia[1]:.4f} kg m^2"
        readout = f"pitch = {v.pitch:.4f} deg     q = {v.q:.4f} rad/s"
    elif index == 6:
        title = "Motor time constant     " + ("100 ms" if right else "50 ms")
        readout = f"z = {v.z:.4f} m     vz = {v.vz:.3f} m/s     Fz = {v.Fz:.3f} N"
    else:
        thrust_vectors(scene, d)
        title = "RPM rate limit     " + ("off" if right else "50000 RPM/s")
        readout = f"Fz = {v.Fz:.3f} N     r = {v.r:.4f} rad/s     yaw = {v.yaw:.4f} deg"
    mj.mjr_render(rect, scene, ctx)
    font = mj.mjtFont.mjFONT_NORMAL
    grid = mj.mjtGridPos
    mj.mjr_overlay(font, grid.mjGRID_TOPLEFT, rect, ("B   " if right else "A   ") + title, "", ctx)
    mj.mjr_overlay(font, grid.mjGRID_TOPRIGHT, rect, f"t = {v.t:.2f} s", "", ctx)
    mj.mjr_overlay(font, grid.mjGRID_BOTTOMLEFT, rect, readout, "", ctx)
    return ctx


def main():
    out = Path("results/week09/shots")
    out.mkdir(parents=True, exist_ok=True)
    if not glfw.init():
        raise RuntimeError("需要本地图形桌面。")
    glfw.window_hint(glfw.FOCUSED, glfw.FALSE)
    win = glfw.create_window(1120, 400, "MuJoCo  |  LAV2  |  PID  cmd_pos", None, None)
    if not win:
        glfw.terminate()
        raise RuntimeError("GLFW 无法创建窗口。")
    glfw.make_context_current(win)
    w, h = glfw.get_framebuffer_size(win)
    scale = 200 if w >= 2000 else 100
    try:
        for idx, (file, a, b, frame, angles) in enumerate(PAIRS, 2):
            if glfw.window_should_close(win):
                break
            contexts = []
            for right, name in enumerate([a, b]):
                rect = mj.MjrRect(right*w//2, 0, w//2, h)

                def capture(i, m, d, row):
                    if i == frame:
                        contexts.append(view(idx, right, m, d, row, rect, angles, scale))

                flight(name, capture)
                glfw.poll_events()
            mj.mjr_rectangle(mj.MjrRect(w//2-2, 0, 4, h), .92, .94, .96, 1.)
            pixels = np.empty((h, w, 3), dtype=np.uint8)
            mj.mjr_readPixels(pixels, None, mj.MjrRect(0, 0, w, h), contexts[-1])
            Image.fromarray(pixels[::-1]).save(out / (file + ".png"))
            glfw.swap_buffers(win)
            glfw.poll_events()
            for ctx in contexts:
                ctx.free()
            print(file, frame/100, "s")
    finally:
        glfw.destroy_window(win)
        glfw.terminate()


if __name__ == "__main__":
    main()
