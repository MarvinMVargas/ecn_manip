#!/usr/bin/env python3
"""
Experimental Validation Suite for KR16 Hand-Pose Control (kuka_video.md Section 3).

Runs the 4 structured tests against a running kr16_hand_control + arm_bridge.py stack
(or monitors live /hand_target, /hand_clutch, /kr16/ee_pose, /joint_states):
  1. Static Hold & Noise
  2. Step & Latency Response
  3. Trajectory Following (Circle & Figure-Eight)
  4. Edge & Failsafe Cases (Occlusion timeout, workspace limits, wrist singularity)

Usage:
  # Run automated closed-loop validation (launches /hand_target stimulus):
  ros2 run ecn_manip validate_hand_control.py --mode synthetic

  # Or passively evaluate live hand_pose_node output for N seconds:
  ros2 run ecn_manip validate_hand_control.py --mode monitor --duration 15
"""

import argparse
import math
import time
import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool


# KR16 URDF joint limits and velocity limits
KR16_Q_MIN = np.array([-3.22886, -2.70526, -2.26893, -6.10865, -2.26893, -6.10865])
KR16_Q_MAX = np.array([ 3.22886,  0.61087,  2.68781,  6.10865,  2.26893,  6.10865])
KR16_V_MAX = np.array([ 2.72271,  2.72271,  2.72271,  5.75959,  5.75959, 10.73377])


def quat_from_axis_angle(axis, angle):
    axis = np.asarray(axis, dtype=float)
    axis /= max(np.linalg.norm(axis), 1e-12)
    s = math.sin(0.5 * angle)
    return np.array([axis[0] * s, axis[1] * s, axis[2] * s, math.cos(0.5 * angle)])


def quat_mul(q1, q2):
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array([
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ])


def quat_angle_deg(q1, q2):
    q1 = np.asarray(q1, dtype=float)
    q2 = np.asarray(q2, dtype=float)
    q1 /= max(np.linalg.norm(q1), 1e-12)
    q2 /= max(np.linalg.norm(q2), 1e-12)
    dot = min(1.0, abs(float(np.dot(q1, q2))))
    return math.degrees(2.0 * math.acos(dot))


class HandControlValidator(Node):
    def __init__(self, publish_stimulus: bool):
        super().__init__('kr16_hand_validator')
        self.publish_stimulus = publish_stimulus

        if publish_stimulus:
            self.target_pub = self.create_publisher(PoseStamped, '/hand_target', 10)
            self.clutch_pub = self.create_publisher(Bool, '/hand_clutch', 10)

        self.ee_pose = None
        self.ee_stamp = None
        self.hand_target = None
        self.hand_target_times = []
        self.clutch = False
        self.joint_pos = None
        self.joint_cmd_vel = None

        self.ee_history = []       # (t, pos[3], quat[4])
        self.target_history = []   # (t, pos[3], quat[4])
        self.joint_history = []    # (t, q[6])
        self.cmd_vel_history = []  # (t, qdot[6])

        self.create_subscription(PoseStamped, '/kr16/ee_pose', self._on_ee, 50)
        self.create_subscription(PoseStamped, '/hand_target', self._on_target, 50)
        self.create_subscription(Bool, '/hand_clutch', self._on_clutch, 50)
        self.create_subscription(JointState, '/joint_states', self._on_js, 50)
        self.create_subscription(JointState, '/main_control/command', self._on_cmd, 50)

    def _now(self):
        return time.monotonic()

    def _on_ee(self, msg: PoseStamped):
        t = self._now()
        p = np.array([msg.pose.position.x, msg.pose.position.y, msg.pose.position.z])
        q = np.array([msg.pose.orientation.x, msg.pose.orientation.y,
                      msg.pose.orientation.z, msg.pose.orientation.w])
        self.ee_pose = (p, q)
        self.ee_stamp = t
        self.ee_history.append((t, p, q))

    def _on_target(self, msg: PoseStamped):
        t = self._now()
        p = np.array([msg.pose.position.x, msg.pose.position.y, msg.pose.position.z])
        q = np.array([msg.pose.orientation.x, msg.pose.orientation.y,
                      msg.pose.orientation.z, msg.pose.orientation.w])
        self.hand_target = (p, q)
        self.hand_target_times.append(t)
        self.target_history.append((t, p, q))

    def _on_clutch(self, msg: Bool):
        self.clutch = msg.data

    def _on_js(self, msg: JointState):
        if len(msg.position) == 6:
            q = np.array(msg.position, dtype=float)
            self.joint_pos = q
            self.joint_history.append((self._now(), q))

    def _on_cmd(self, msg: JointState):
        if len(msg.velocity) == 6:
            v = np.array(msg.velocity, dtype=float)
            self.joint_cmd_vel = v
            self.cmd_vel_history.append((self._now(), v))

    def clear_history(self):
        self.ee_history.clear()
        self.target_history.clear()
        self.joint_history.clear()
        self.cmd_vel_history.clear()
        self.hand_target_times.clear()

    def publish_pose(self, pos, quat, clutch=True):
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_link'
        msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = map(float, pos)
        msg.pose.orientation.x, msg.pose.orientation.y, msg.pose.orientation.z, msg.pose.orientation.w = map(float, quat)
        self.target_pub.publish(msg)
        cmsg = Bool()
        cmsg.data = bool(clutch)
        self.clutch_pub.publish(cmsg)

    def wait_for_stack(self, timeout=8.0):
        t0 = self._now()
        while self._now() - t0 < timeout and rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.05)
            if self.ee_pose is not None and self.joint_pos is not None:
                return True
        return False

    def spin_for(self, duration, fn=None, rate_hz=30.0):
        dt = 1.0 / rate_hz
        t0 = self._now()
        while self._now() - t0 < duration and rclpy.ok():
            elapsed = self._now() - t0
            if fn is not None:
                fn(elapsed)
            step_end = self._now() + dt
            while self._now() < step_end:
                rclpy.spin_once(self, timeout_sec=0.005)


def run_synthetic_suite(node: HandControlValidator):
    q_neutral = quat_from_axis_angle([0, 1, 0], 0.5 * math.pi + 0.45)

    # Pre-position arm to center of workspace [1.1, 0.0, 1.0]
    print('Pre-positioning KR16 to workspace center (1.10, 0.00, 1.00)...')
    node.spin_for(3.5, lambda _: node.publish_pose([1.1, 0.0, 1.0], q_neutral, True))

    # ---- Test 1: Static Hold & Noise ----
    print('\n=== Test 1: Static Hold & Noise ===')
    node.clear_history()
    rng = np.random.default_rng(42)

    def static_fn(_):
        # Small simulated webcam noise (~2 mm, ~0.4 deg)
        p = np.array([1.1, 0.0, 1.0]) + rng.normal(0.0, 0.001, size=3)
        node.publish_pose(p, q_neutral, True)

    node.spin_for(3.0, static_fn)
    ee_positions = np.array([h[1] for h in node.ee_history])
    ee_quats = [h[2] for h in node.ee_history]
    pos_std_mm = float(np.linalg.norm(np.std(ee_positions, axis=0)) * 1000.0)
    rot_err_deg = np.array([quat_angle_deg(q, q_neutral) for q in ee_quats])
    rot_jitter_deg = float(np.std(rot_err_deg))
    print(f'  Position std: {pos_std_mm:.3f} mm | Orientation jitter: {rot_jitter_deg:.3f} deg')

    # ---- Test 2: Step & Latency Response ----
    print('\n=== Test 2: Step & Latency Response ===')
    node.clear_history()
    step_target = np.array([1.25, 0.25, 1.15])
    start_pos = node.ee_pose[0].copy()
    t_step_sent = time.monotonic()
    node.spin_for(3.0, lambda _: node.publish_pose(step_target, q_neutral, True))

    latency_ms = None
    settling_s = None
    overshoot_mm = 0.0
    step_vec = step_target - start_pos
    step_dist = float(np.linalg.norm(step_vec))
    step_dir = step_vec / max(step_dist, 1e-9)

    for t, p, _ in node.ee_history:
        if t < t_step_sent:
            continue
        moved = float(np.linalg.norm(p - start_pos))
        if latency_ms is None and moved > 0.003:
            latency_ms = (t - t_step_sent) * 1000.0
        proj = float(np.dot(p - start_pos, step_dir))
        if proj > step_dist:
            overshoot_mm = max(overshoot_mm, (proj - step_dist) * 1000.0)
        err = float(np.linalg.norm(p - step_target))
        if err > 0.02 * step_dist:
            settling_s = t - t_step_sent

    final_step_err_mm = float(np.linalg.norm(node.ee_pose[0] - step_target) * 1000.0)
    print(f'  Latency: {latency_ms if latency_ms is not None else -1:.1f} ms | '
          f'Settling time: {settling_s if settling_s is not None else 0.0:.2f} s | '
          f'Overshoot: {overshoot_mm:.2f} mm | Final err: {final_step_err_mm:.2f} mm')

    # ---- Test 3: Trajectory Following (Circle & Figure-Eight) ----
    print('\n=== Test 3: Trajectory Following (Circle & Figure-8) ===')
    for traj_name in ('circle', 'figure8'):
        # Move smoothly to trajectory start
        p_init = [1.1, 0.20, 1.0] if traj_name == 'circle' else [1.1, 0.0, 1.0]
        node.spin_for(2.0, lambda _: node.publish_pose(p_init, q_neutral, True))
        node.clear_history()

        def traj_fn(elapsed, name=traj_name):
            w = 0.65
            if name == 'circle':
                p = [1.1 + 0.06 * math.sin(0.5 * w * elapsed),
                     0.20 * math.cos(w * elapsed),
                     1.0 + 0.16 * math.sin(w * elapsed)]
            else:
                p = [1.1 + 0.05 * math.cos(w * elapsed),
                     0.22 * math.sin(w * elapsed),
                     1.0 + 0.14 * math.sin(2.0 * w * elapsed)]
            q_roll = quat_from_axis_angle([1, 0, 0], 0.18 * math.sin(w * elapsed))
            node.publish_pose(p, quat_mul(q_roll, q_neutral), True)

        node.spin_for(5.0, traj_fn, rate_hz=30.0)
        # Compute RMS error between latest target and EE pose
        errs = []
        t_idx = 0
        for t_ee, p_ee, _ in node.ee_history:
            while t_idx + 1 < len(node.target_history) and node.target_history[t_idx + 1][0] <= t_ee:
                t_idx += 1
            if t_idx < len(node.target_history):
                errs.append(np.linalg.norm(p_ee - node.target_history[t_idx][1]))
        rms_mm = float(np.sqrt(np.mean(np.square(errs))) * 1000.0) if errs else -1.0
        dts = np.diff(node.hand_target_times)
        fps = float(1.0 / np.mean(dts)) if len(dts) > 1 else 0.0
        print(f'  [{traj_name}] Target rate: {fps:.1f} Hz | RMS tracking error: {rms_mm:.2f} mm')

    # ---- Test 4: Edge & Failsafe Cases ----
    print('\n=== Test 4: Edge & Failsafe Cases ===')
    # 4a. Out-of-bounds target + wrist singularity orientation (Ry(pi/2))
    node.clear_history()
    q_wrist_sing = quat_from_axis_angle([0, 1, 0], 0.5 * math.pi)
    node.spin_for(2.0, lambda _: node.publish_pose([2.5, -1.5, 2.5], q_wrist_sing, True))

    joint_viol = any(
        np.any(q < KR16_Q_MIN - 1e-3) or np.any(q > KR16_Q_MAX + 1e-3)
        for _, q in node.joint_history
    )
    vel_viol = any(
        np.any(np.abs(v) > KR16_V_MAX + 1e-3)
        for _, v in node.cmd_vel_history
    )
    ee_clamped = node.ee_pose[0]
    in_box = (0.78 <= ee_clamped[0] <= 1.42 and
              -0.52 <= ee_clamped[1] <= 0.52 and
              0.58 <= ee_clamped[2] <= 1.42)

    # 4b. Occlusion / stream loss freeze time
    node.clear_history()
    node.spin_for(0.4, lambda _: node.publish_pose([1.0, 0.3, 0.9], q_neutral, True))
    t_occlude = time.monotonic()
    # Stop publishing completely to simulate abrupt occlusion/crash
    node.spin_for(0.8, None)

    freeze_ms = None
    for t, v in node.cmd_vel_history:
        if t >= t_occlude and float(np.linalg.norm(v)) < 1e-6:
            freeze_ms = (t - t_occlude) * 1000.0
            break

    print(f'  Workspace clamping held: {in_box} (EE={np.round(ee_clamped, 3)})')
    print(f'  Joint limit violations: {joint_viol} | Velocity limit violations: {vel_viol}')
    print(f'  Time to zero-velocity freeze on occlusion: {freeze_ms if freeze_ms is not None else -1:.1f} ms')

    passed = (
        pos_std_mm < 5.0
        and final_step_err_mm < 15.0
        and not joint_viol
        and not vel_viol
        and in_box
        and freeze_ms is not None
        and freeze_ms < 400.0
    )
    print(f'\nOVERALL VALIDATION: {"PASS" if passed else "CHECK METRICS"}')
    return 0 if passed else 1


def run_monitor_mode(node: HandControlValidator, duration: float):
    print(f'Monitoring live hand-control session for {duration:.1f} s...')
    node.clear_history()
    node.spin_for(duration)
    dts = np.diff(node.hand_target_times)
    fps = float(1.0 / np.mean(dts)) if len(dts) > 1 else 0.0
    errs = []
    t_idx = 0
    for t_ee, p_ee, _ in node.ee_history:
        while t_idx + 1 < len(node.target_history) and node.target_history[t_idx + 1][0] <= t_ee:
            t_idx += 1
        if t_idx < len(node.target_history):
            errs.append(np.linalg.norm(p_ee - node.target_history[t_idx][1]))
    rms_mm = float(np.sqrt(np.mean(np.square(errs))) * 1000.0) if errs else -1.0
    joint_viol = any(
        np.any(q < KR16_Q_MIN - 1e-3) or np.any(q > KR16_Q_MAX + 1e-3)
        for _, q in node.joint_history
    )
    vel_viol = any(
        np.any(np.abs(v) > KR16_V_MAX + 1e-3)
        for _, v in node.cmd_vel_history
    )
    print(f'  Vision /hand_target FPS: {fps:.1f} Hz ({len(node.target_history)} msgs)')
    print(f'  EE samples recorded:     {len(node.ee_history)}')
    print(f'  RMS tracking error:      {rms_mm:.2f} mm')
    print(f'  Joint limit violations:  {joint_viol} | Velocity violations: {vel_viol}')
    return 0


def main():
    parser = argparse.ArgumentParser(description='Validate KR16 hand-pose control')
    parser.add_argument('--mode', choices=('synthetic', 'monitor'), default='synthetic')
    parser.add_argument('--duration', type=float, default=15.0)
    args, ros_args = parser.parse_known_args()

    rclpy.init(args=ros_args)
    node = HandControlValidator(publish_stimulus=(args.mode == 'synthetic'))
    try:
        if not node.wait_for_stack():
            print('ERROR: Timed out waiting for /kr16/ee_pose and /joint_states.')
            return 1
        if args.mode == 'synthetic':
            return run_synthetic_suite(node)
        return run_monitor_mode(node, args.duration)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    raise SystemExit(main())
