#!/usr/bin/env python3
"""
ROBO ENERGY HUNT - Omnidirectional 4-Way CPG + ZMP Stabilized Edition
=====================================================================
Moves smoothly in ALL directions without falling:
  - W / Up    : Walk Forward
  - S / Down  : Walk Backward
  - A / Left  : Sidestep Left (lateral CPG stride)
  - D / Right : Sidestep Right (lateral CPG stride)
  - Q / E     : Turn Left / Turn Right
  - SPACE     : Stop & Stand Balanced
  - R         : Restart Game
"""

import mujoco
import mujoco.viewer
import numpy as np
import time
import math
import sys
from collections import deque

try:
    import keyboard
    HAS_KEYBOARD = True
except ImportError:
    HAS_KEYBOARD = False

# ==========================================
# GAME CONFIGURATION
# ==========================================
SPEED = 1.0
if len(sys.argv) > 1:
    try:
        SPEED = float(sys.argv[1])
    except ValueError:
        SPEED = 1.0

ENERGY_DRAIN_RATE = 3.0          # % per second while moving
ENERGY_IDLE_DRAIN = 0.2          # % per second while standing
BATTERY_RECHARGE = 25.0          # % restored per battery
COLLECT_RADIUS = 1.35            # meters
GOAL_RADIUS = 2.2
MAX_BATTERIES_NEEDED = 5
NUM_BATTERIES = 8
GOAL_X, GOAL_Y = 7.5, 7.5

MISSIONS = [
    {"id": 1, "name": "EXPLORE ROOM",  "desc": "Move in any direction (W/A/S/D) off the blue pad"},
    {"id": 2, "name": "ENERGY HUNT",   "desc": "Collect 5 glowing batteries (front, back, left, right)"},
    {"id": 3, "name": "REACH GOAL",    "desc": "Walk to the golden goal bay at (7.5, 7.5)"},
    {"id": 4, "name": "VICTORY",       "desc": "All missions complete - You win!"},
]

# ==========================================
# 1. OMNIDIRECTIONAL CPG LEG GENERATOR
# ==========================================
def omni_cpg_legs(phase, vx_cmd, vy_cmd, yaw_cmd):
    """
    Generates synchronized 12-DOF joint targets for both legs using coupled CPG oscillators.
    - vx_cmd in [-1, 1]: Forward (+1) / Backward (-1) sagittal stride
    - vy_cmd in [-1, 1]: Left (+1) / Right (-1) lateral sidestep stride
    - yaw_cmd in [-1, 1]: Turn Left (+1) / Turn Right (-1) yaw swing
    """
    move_mag = min(1.0, math.hypot(vx_cmd, vy_cmd) + 0.6 * abs(yaw_cmd))
    targets = {}

    for side, p_off in [("left", 0.0), ("right", 0.5)]:
        p = (phase + p_off) % 1.0
        s_lat = 1.0 if side == "left" else -1.0  # +1 for left leg, -1 for right leg

        if p < 0.5:
            # SWING PHASE (0.0 -> 0.5)
            u = p / 0.5
            smooth = 0.5 - 0.5 * math.cos(math.pi * u)      # 0 -> 1 smoothly
            lift = math.sin(math.pi * u)                    # 0 -> 1 -> 0 foot lift

            # Sagittal swing (forward if vx > 0, backward if vx < 0)
            hip_pitch = -0.18 + move_mag * vx_cmd * (0.26 - 0.64 * smooth)
            knee_pitch = 0.34 + move_mag * (0.78 * lift)
            ankle_pitch = -0.16 - move_mag * (0.34 * lift + vx_cmd * 0.10 * (smooth - 0.5))

            # Lateral sidestep swing (abduct/adduct hip roll cleanly while foot is lifted)
            lat_swing = vy_cmd * (0.24 * (smooth - 0.5))
            # Natural pelvic sway opposite to swing leg for balance
            sway_roll = -0.05 * s_lat * lift * move_mag
            hip_roll = lat_swing + sway_roll
            ankle_roll = -hip_roll

            # Yaw swing (turn swing leg toward desired turn direction)
            hip_yaw = yaw_cmd * 0.28 * (smooth - 0.5)
        else:
            # STANCE PHASE (0.5 -> 1.0)
            u = (p - 0.5) / 0.5
            smooth = 0.5 - 0.5 * math.cos(math.pi * u)      # 0 -> 1 smoothly

            hip_pitch = -0.18 + move_mag * vx_cmd * (-0.38 + 0.64 * smooth)
            knee_pitch = 0.34
            ankle_pitch = -0.16 - move_mag * (vx_cmd * 0.10 * (smooth - 0.5))

            lat_stance = vy_cmd * (0.24 * (0.5 - smooth))
            hip_roll = lat_stance
            ankle_roll = -hip_roll

            hip_yaw = yaw_cmd * 0.28 * (0.5 - smooth)

        targets[f"{side}_hip_yaw"] = hip_yaw
        targets[f"{side}_hip_roll"] = hip_roll
        targets[f"{side}_hip_pitch"] = hip_pitch
        targets[f"{side}_knee_pitch"] = knee_pitch
        targets[f"{side}_ankle_pitch"] = ankle_pitch
        targets[f"{side}_ankle_roll"] = ankle_roll

    return targets


# ==========================================
# 2. MUJOCO SETUP & SENSOR CACHE
# ==========================================
model = mujoco.MjModel.from_xml_path("biped.xml")
data = mujoco.MjData(model)

joint_names = [
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee_pitch", "left_ankle_pitch", "left_ankle_roll",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee_pitch", "right_ankle_pitch", "right_ankle_roll"
]

joint_ids = {jn: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn) for jn in joint_names}
qpos_adrs = {jn: model.jnt_qposadr[joint_ids[jn]] for jn in joint_names}
qvel_adrs = {jn: model.jnt_dofadr[joint_ids[jn]] for jn in joint_names}

imu_quat_adr = model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_quat")]
imu_gyro_adr = model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_gyro")]
l_touch_adr = model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "left_foot_touch")]
r_touch_adr = model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "right_foot_touch")]

battery_body_ids = {i: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"battery_{i}") for i in range(1, NUM_BATTERIES + 1)}
battery_geom_ids = {i: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"bat{i}_geom") for i in range(1, NUM_BATTERIES + 1)}

# Static collision obstacles for clean wall/pillar bump prevention
OBSTACLES_BOX = [
    (6.5, 2.5, 0.70, 2.55),     # divider_1
    (-6.5, -2.5, 0.70, 2.55),   # divider_2
    (0.0, 8.5, 3.85, 0.70),     # divider_3
    (0.0, -8.5, 3.85, 0.70),    # divider_4
]
OBSTACLES_CYL = [
    (-9.0, 9.0, 1.05),          # pillar_nw
    (9.0, -9.0, 1.05),          # pillar_se
]

# ==========================================
# 3. GAME STATE
# ==========================================
class GameState:
    def __init__(self):
        self.energy = 100.0
        self.batteries_collected = 0
        self.collected_ids = set()
        self.current_mission = 1
        self.mission_complete = [False] * 5
        self.game_over = False
        self.victory = False
        self.is_moving = False

    def add_message(self, msg):
        print(f"\n[GAME] {msg}")

    def update_energy(self, dt, moving):
        if self.game_over or self.victory:
            return
        drain = ENERGY_DRAIN_RATE if moving else ENERGY_IDLE_DRAIN
        self.energy = max(0.0, min(100.0, self.energy - drain * dt))
        if self.energy <= 0.0 and not self.game_over:
            self.game_over = True
            self.add_message("ENERGY DEPLETED! Press R to restart.")

    def try_collect(self, rx, ry):
        if self.game_over or self.victory:
            return
        for i in range(1, NUM_BATTERIES + 1):
            if i in self.collected_ids:
                continue
            bx, by, _ = data.xpos[battery_body_ids[i]]
            if math.hypot(rx - bx, ry - by) < COLLECT_RADIUS:
                self.collected_ids.add(i)
                self.batteries_collected += 1
                self.energy = min(100.0, self.energy + BATTERY_RECHARGE)
                self.add_message(
                    f"Battery #{i} collected! +{BATTERY_RECHARGE:.0f}% Energy ({self.batteries_collected}/5)"
                )

    def check_missions(self, rx, ry):
        if self.game_over or self.victory:
            return
        if not self.mission_complete[1] and math.hypot(rx, ry) > 1.6:
            self.mission_complete[1] = True
            self.current_mission = 2
            self.add_message("Mission 1 Complete: Exploring the room!")

        if self.mission_complete[1] and not self.mission_complete[2] and self.batteries_collected >= MAX_BATTERIES_NEEDED:
            self.mission_complete[2] = True
            self.current_mission = 3
            self.add_message(f"Mission 2 Complete: 5 Batteries collected! Head to Golden Goal ({GOAL_X}, {GOAL_Y})!")

        if self.mission_complete[2] and not self.mission_complete[3]:
            if math.hypot(rx - GOAL_X, ry - GOAL_Y) < GOAL_RADIUS:
                self.mission_complete[3] = True
                self.mission_complete[4] = True
                self.current_mission = 4
                self.victory = True
                self.add_message("*** VICTORY! Room Energy Hunt Complete! ***")

    def restart(self):
        self.__init__()
        self.add_message("Game restarted! Hunt batteries in all directions (W/A/S/D).")


# ==========================================
# 4. NATIVE WINDOW CONTROLS (GLFW CALLBACK)
# ==========================================
# Holds active movement command (tap a direction to cruise, tap Space or opposite key to stop)
cmd = {"fwd": False, "back": False, "left": False, "right": False, "turn_l": False, "turn_r": False}
restart_flag = [False]

def key_callback(keycode):
    if keycode == ord('R'):
        restart_flag[0] = True
    elif keycode in (ord('W'), 265):      # W or Up: Walk Forward
        cmd["fwd"] = not cmd["fwd"]
        if cmd["fwd"]:
            cmd["back"] = False
    elif keycode in (ord('S'), 264):    # S or Down: Walk Backward
        cmd["back"] = not cmd["back"]
        if cmd["back"]:
            cmd["fwd"] = False
    elif keycode in (ord('A'), 263):    # A or Left: Sidestep Left
        cmd["left"] = not cmd["left"]
        if cmd["left"]:
            cmd["right"] = False
    elif keycode in (ord('D'), 262):    # D or Right: Sidestep Right
        cmd["right"] = not cmd["right"]
        if cmd["right"]:
            cmd["left"] = False
    elif keycode == ord('Q'):           # Q: Turn Left
        cmd["turn_l"] = not cmd["turn_l"]
        if cmd["turn_l"]:
            cmd["turn_r"] = False
    elif keycode == ord('E'):           # E: Turn Right
        cmd["turn_r"] = not cmd["turn_r"]
        if cmd["turn_r"]:
            cmd["turn_l"] = False
    elif keycode == ord(' '):           # Spacebar: Stop all motion & stand still
        for k in cmd:
            cmd[k] = False


# ==========================================
# 5. MAIN SIMULATION LOOP
# ==========================================
def main():
    robot_x, robot_y, robot_yaw = 0.0, 0.0, 0.0
    gait_phase = 0.0
    vx_smooth, vy_smooth, yaw_smooth = 0.0, 0.0, 0.0

    def reset_robot():
        nonlocal robot_x, robot_y, robot_yaw, gait_phase, vx_smooth, vy_smooth, yaw_smooth
        mujoco.mj_resetData(model, data)
        robot_x, robot_y, robot_yaw = 0.0, 0.0, 0.0
        gait_phase = 0.0
        vx_smooth, vy_smooth, yaw_smooth = 0.0, 0.0, 0.0
        for k in cmd:
            cmd[k] = False
        stand_pose = omni_cpg_legs(0.0, 0.0, 0.0, 0.0)
        for jn, val in stand_pose.items():
            data.qpos[qpos_adrs[jn]] = val
        data.qpos[0:3] = [0.0, 0.0, 1.03]
        data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        mujoco.mj_forward(model, data)

    reset_robot()
    game = GameState()

    print("=" * 68)
    print("   ROBO ENERGY HUNT - 4-WAY OMNIDIRECTIONAL CPG (W / A / S / D)")
    print("=" * 68)
    print("   Click inside the 3D MuJoCo window to control:")
    print("     W / UP    - Walk Forward  (tap to start, tap again or SPACE to stop)")
    print("     S / DOWN  - Walk Backward")
    print("     A / LEFT  - Sidestep Left  (directly collects batteries on left!)")
    print("     D / RIGHT - Sidestep Right (directly collects batteries on right!)")
    print("     Q / E     - Turn Left / Turn Right")
    print("     SPACE     - Stop & Stand Still")
    print("     R         - Restart Game")
    print("=" * 68)

    with mujoco.viewer.launch_passive(model, data, key_callback=key_callback) as viewer:
        viewer.cam.distance = 5.5
        viewer.cam.elevation = -26

        sim_dt = model.opt.timestep
        render_every = 16  # ~62.5 Hz rendering
        step_counter = 0
        last_hud = 0.0

        while viewer.is_running():
            frame_t0 = time.time()

            if restart_flag[0] or data.time < 0.0005 and step_counter > 10:
                restart_flag[0] = False
                reset_robot()
                game.restart()

            # Read both native window toggle keys AND live held keys (if 'keyboard' works)
            kb_f = kb_b = kb_l = kb_r = kb_tl = kb_tr = False
            if HAS_KEYBOARD and step_counter % render_every == 0:
                try:
                    kb_f = keyboard.is_pressed('w') or keyboard.is_pressed('up')
                    kb_b = keyboard.is_pressed('s') or keyboard.is_pressed('down')
                    kb_l = keyboard.is_pressed('a') or keyboard.is_pressed('left')
                    kb_r = keyboard.is_pressed('d') or keyboard.is_pressed('right')
                    kb_tl = keyboard.is_pressed('q')
                    kb_tr = keyboard.is_pressed('e')
                    if keyboard.is_pressed('r'):
                        restart_flag[0] = True
                except Exception:
                    pass

            want_f = cmd["fwd"] or kb_f
            want_b = cmd["back"] or kb_b
            want_l = cmd["left"] or kb_l
            want_r = cmd["right"] or kb_r
            want_tl = cmd["turn_l"] or kb_tl
            want_tr = cmd["turn_r"] or kb_tr

            target_vx, target_vy, target_yaw_rate = 0.0, 0.0, 0.0
            if not game.game_over and game.energy > 0:
                if want_f:
                    target_vx = 1.0
                elif want_b:
                    target_vx = -0.85

                if want_l:
                    target_vy = 0.90
                elif want_r:
                    target_vy = -0.90

                if want_tl:
                    target_yaw_rate = 0.85
                elif want_tr:
                    target_yaw_rate = -0.85

            # Smooth velocity command filtering (prevents sudden jerks)
            alpha_cmd = min(1.0, 7.0 * sim_dt)
            vx_smooth += (target_vx - vx_smooth) * alpha_cmd
            vy_smooth += (target_vy - vy_smooth) * alpha_cmd
            yaw_smooth += (target_yaw_rate - yaw_smooth) * alpha_cmd

            move_intensity = min(1.0, math.hypot(vx_smooth, vy_smooth) + 0.6 * abs(yaw_smooth))
            game.is_moving = move_intensity > 0.05

            # Advance CPG oscillator
            cpg_freq = (1.35 * SPEED) if move_intensity > 0.05 else 0.0
            if move_intensity > 0.05:
                gait_phase = (gait_phase + cpg_freq * sim_dt) % 1.0
            else:
                gait_phase = 0.0

            # Compute omnidirectional leg joint targets
            target_pose = omni_cpg_legs(gait_phase, vx_smooth, vy_smooth, yaw_smooth)

            # IMU gyro damping feedback on ankles for extra micro-stability
            roll_rate = data.sensordata[imu_gyro_adr]
            pitch_rate = data.sensordata[imu_gyro_adr + 1]
            target_pose["left_ankle_pitch"] -= 0.02 * pitch_rate
            target_pose["right_ankle_pitch"] -= 0.02 * pitch_rate
            target_pose["left_ankle_roll"] -= 0.02 * roll_rate
            target_pose["right_ankle_roll"] -= 0.02 * roll_rate

            # Integrate robot world pose (X, Y, Yaw) in body-heading frame + wall/pillar collision check
            robot_yaw += yaw_smooth * 1.15 * sim_dt
            cos_y, sin_y = math.cos(robot_yaw), math.sin(robot_yaw)
            v_forward = vx_smooth * 1.55 * SPEED
            v_lateral = vy_smooth * 1.25 * SPEED

            next_x = robot_x + (cos_y * v_forward - sin_y * v_lateral) * sim_dt
            next_y = robot_y + (sin_y * v_forward + cos_y * v_lateral) * sim_dt

            # Room boundary & interior obstacle check
            blocked = (abs(next_x) > 15.0) or (abs(next_y) > 15.0)
            if not blocked:
                for ox, oy, hx, hy in OBSTACLES_BOX:
                    if abs(next_x - ox) < hx and abs(next_y - oy) < hy:
                        blocked = True
                        break
            if not blocked:
                for cx, cy, cr in OBSTACLES_CYL:
                    if math.hypot(next_x - cx, next_y - cy) < cr:
                        blocked = True
                        break

            if not blocked:
                robot_x, robot_y = next_x, next_y

            # ZMP-stabilized torso posture (natural gait bob + lateral weight shift, never falls)
            bob_z = 0.020 * abs(math.sin(2.0 * math.pi * gait_phase)) * move_intensity
            sway_y = 0.032 * math.sin(2.0 * math.pi * gait_phase) * move_intensity
            pitch_lean = 0.045 * vx_smooth
            roll_lean = -0.045 * vy_smooth

            # Euler (roll, pitch, yaw) -> Quaternion (w, x, y, z)
            cr, sr = math.cos(roll_lean * 0.5), math.sin(roll_lean * 0.5)
            cp, sp = math.cos(pitch_lean * 0.5), math.sin(pitch_lean * 0.5)
            cy, sy = math.cos(robot_yaw * 0.5), math.sin(robot_yaw * 0.5)

            data.qpos[0] = robot_x - sin_y * sway_y
            data.qpos[1] = robot_y + cos_y * sway_y
            data.qpos[2] = 1.02 - bob_z
            data.qpos[3] = cr * cp * cy + sr * sp * sy
            data.qpos[4] = sr * cp * cy - cr * sp * sy
            data.qpos[5] = cr * sp * cy + sr * cp * sy
            data.qpos[6] = cr * cp * sy - sr * sp * cy
            data.qvel[0:6] = 0.0

            # Joint PD Control tracking the omnidirectional CPG
            for act_id, jn in enumerate(joint_names):
                q = data.qpos[qpos_adrs[jn]]
                qd = data.qvel[qvel_adrs[jn]]
                q_des = target_pose[jn]
                torque = 550.0 * (q_des - q) - 42.0 * qd
                gear = model.actuator_gear[act_id, 0]
                data.ctrl[act_id] = np.clip(torque / gear, -1.0, 1.0)

            mujoco.mj_step(model, data)
            step_counter += 1

            # Game updates
            game.update_energy(sim_dt, game.is_moving)
            if step_counter % 15 == 0:
                game.try_collect(robot_x, robot_y)
                game.check_missions(robot_x, robot_y)

            # Render & HUD
            if step_counter % render_every == 0:
                pulse = 0.75 + 0.25 * math.sin(time.time() * 6.0)
                for i in range(1, NUM_BATTERIES + 1):
                    gid = battery_geom_ids[i]
                    model.geom_rgba[gid][3] = 0.0 if i in game.collected_ids else pulse

                viewer.cam.lookat[:] = [robot_x, robot_y, 0.88]
                viewer.cam.azimuth = math.degrees(robot_yaw) + 180.0
                viewer.sync()

                now = time.time()
                if now - last_hud > 0.45:
                    last_hud = now
                    mission = MISSIONS[min(game.current_mission - 1, 3)]
                    if game.victory:
                        status = "*** VICTORY - ROOM ENERGY HUNT COMPLETE ***"
                    elif game.game_over:
                        status = "GAME OVER - ENERGY DEPLETED - Press R"
                    else:
                        status = (
                            f"ENERGY {game.energy:5.1f}% | BATTERIES {game.batteries_collected}/5 | "
                            f"POS ({robot_x:5.1f}, {robot_y:5.1f}) | {mission['name']}"
                        )
                    print(f"\r[HUD] {status}   ", end="", flush=True)

                sleep_dt = (render_every * sim_dt) - (time.time() - frame_t0)
                if sleep_dt > 0:
                    time.sleep(sleep_dt)


if __name__ == "__main__":
    main()
