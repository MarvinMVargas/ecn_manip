#include <ecn_manip/node.h>
#include <ecn_manip/quintic_trajectory.h>
#include <ecn_manip/robot_kr16.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <mutex>

#include <geometry_msgs/msg/pose_stamped.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/bool.hpp>

int main(int argc, char **argv)
{
  ecn::Node::init(argc, argv);
  auto node = std::make_shared<ecn::Node>(100.0, "kr16_arm_control");

  const double kp_joint = node->declare_parameter<double>("kp_joint", 4.0);
  const double velocity_scale = node->declare_parameter<double>("velocity_scale", 0.80);
  const double command_timeout_ms = node->declare_parameter<double>("command_timeout_ms", 500.0);
  const double big_jump_traj_rad = node->declare_parameter<double>("big_jump_traj_rad", 0.25);
  const double traj_min_duration = node->declare_parameter<double>("traj_min_duration", 0.40);
  const double traj_max_duration = node->declare_parameter<double>("traj_max_duration", 2.50);

  const auto model = node->robot();
  if (!model) {
    RCLCPP_ERROR(node->get_logger(), "Could not read URDF model from /robot_state_publisher.");
    rclcpp::shutdown();
    return 1;
  }

  ecn::RobotKr16 robot(node, *model);
  const unsigned int n = robot.getDofs();
  const vpColVector q_min = robot.jointMin();
  const vpColVector q_max = robot.jointMax();
  const vpColVector v_max = robot.vMax();
  const vpColVector a_max = robot.aMax();

  ecn::QuinticJointTrajectory quintic_traj;
  vpColVector safe_v_max = v_max * std::clamp(velocity_scale, 0.05, 1.0);
  vpColVector safe_a_max = a_max * std::clamp(velocity_scale, 0.05, 1.0);

  std::mutex state_mutex;
  vpColVector q_target = robot.jointPosition();
  bool has_target = false;
  bool clutch_active = false;
  auto last_target_time = std::chrono::steady_clock::time_point{};
  auto last_clutch_time = std::chrono::steady_clock::time_point{};

  auto joints_sub = node->create_subscription<sensor_msgs::msg::JointState>(
    "/arm_target_joints", 10,
    [&](const sensor_msgs::msg::JointState::SharedPtr msg)
    {
      if (msg->position.size() < n) {
        return;
      }
      vpColVector q_clamped(n);
      for (unsigned int i = 0; i < n; ++i) {
        q_clamped[i] = std::clamp(msg->position[i], q_min[i], q_max[i]);
      }
      std::lock_guard<std::mutex> lock(state_mutex);
      q_target = q_clamped;
      has_target = true;
      last_target_time = std::chrono::steady_clock::now();
    });

  auto clutch_sub = node->create_subscription<std_msgs::msg::Bool>(
    "/arm_clutch", 10,
    [&](const std_msgs::msg::Bool::SharedPtr msg)
    {
      std::lock_guard<std::mutex> lock(state_mutex);
      clutch_active = msg->data;
      last_clutch_time = std::chrono::steady_clock::now();
    });

  RCLCPP_INFO(
    node->get_logger(),
    "kr16_arm_control started (100 Hz) | kp=%.2f | velocity_scale=%.2f | timeout=%.0f ms",
    kp_joint, velocity_scale, command_timeout_ms);

  const vpColVector zero_vel(n, 0.0);
  bool was_active = false;

  while (node->ok()) {
    const vpColVector q = robot.jointPosition();

    vpColVector target_copy(n);
    bool target_ready = false;
    bool clutch_copy = false;
    double target_age_ms = 1e9;
    double clutch_age_ms = 1e9;

    {
      const auto now_steady = std::chrono::steady_clock::now();
      std::lock_guard<std::mutex> lock(state_mutex);
      target_copy = q_target;
      target_ready = has_target;
      clutch_copy = clutch_active;
      if (last_target_time.time_since_epoch().count() > 0) {
        target_age_ms = std::chrono::duration<double, std::milli>(
          now_steady - last_target_time).count();
      }
      if (last_clutch_time.time_since_epoch().count() > 0) {
        clutch_age_ms = std::chrono::duration<double, std::milli>(
          now_steady - last_clutch_time).count();
      }
    }

    const bool motion_enabled = target_ready && clutch_copy &&
      (target_age_ms <= command_timeout_ms) && (clutch_age_ms <= command_timeout_ms);

    const double t_now = node->time();
    vpColVector v_cmd = zero_vel;
    if (motion_enabled) {
      // Check if the incoming target is a big jump from the current robot/goal state
      double max_jump = 0.0;
      const vpColVector &ref_q = quintic_traj.isActive(t_now) ? quintic_traj.goal() : q;
      for (unsigned int i = 0; i < n; ++i) {
        max_jump = std::max(max_jump, std::abs(target_copy[i] - ref_q[i]));
      }

      if (max_jump >= big_jump_traj_rad) {
        quintic_traj.start(
          q, target_copy, safe_v_max, safe_a_max, t_now, traj_min_duration, traj_max_duration);
        RCLCPP_INFO(
          node->get_logger(),
          "Big jump (%.2f rad): planning 5th-degree polynomial trajectory (T=%.2f s)",
          max_jump, quintic_traj.duration());
      }

      if (quintic_traj.isActive(t_now)) {
        vpColVector q_des(n), qd_des(n);
        quintic_traj.sample(t_now, q_des, qd_des);
        for (unsigned int i = 0; i < n; ++i) {
          v_cmd[i] = qd_des[i] + kp_joint * (q_des[i] - q[i]);
        }
      } else {
        for (unsigned int i = 0; i < n; ++i) {
          v_cmd[i] = kp_joint * (target_copy[i] - q[i]);
        }
      }

      double max_ratio = 0.0;
      const double safety = std::clamp(velocity_scale, 0.05, 1.0);
      for (unsigned int i = 0; i < n; ++i) {
        const double limit = std::max(1e-4, safety * v_max[i]);
        max_ratio = std::max(max_ratio, std::abs(v_cmd[i]) / limit);
      }
      if (max_ratio > 1.0) {
        v_cmd *= (1.0 / max_ratio);
      }
    } else {
      quintic_traj.cancel();
    }

    node->setJointVelocity(v_cmd, 1.0);

    const vpHomogeneousMatrix M_curr = robot.fMe(q);
    const vpHomogeneousMatrix M_targ = robot.fMe(target_ready ? target_copy : q);
    node->sendTransform(M_curr, "estim_DG");
    node->sendTransform(M_targ, "target");

    if (motion_enabled != was_active) {
      RCLCPP_INFO(
        node->get_logger(),
        motion_enabled ? "Whole-arm mirror ENGAGED"
                       : "Whole-arm mirror DISENGAGED / timed out (v=0)");
      was_active = motion_enabled;
    }
  }

  node->setJointVelocity(zero_vel, 1.0);
  rclcpp::shutdown();
  return 0;
}
