#include <ecn_manip/kr16_dls_controller.h>
#include <ecn_manip/node.h>
#include <ecn_manip/robot_kr16.h>

#include <chrono>
#include <cmath>
#include <memory>
#include <mutex>
#include <string>

#include <geometry_msgs/msg/pose_stamped.hpp>
#include <std_msgs/msg/bool.hpp>

namespace
{

vpHomogeneousMatrix poseMsgToVisp(const geometry_msgs::msg::Pose &pose)
{
  vpTranslationVector t(pose.position.x, pose.position.y, pose.position.z);
  vpQuaternionVector q(
    pose.orientation.x,
    pose.orientation.y,
    pose.orientation.z,
    pose.orientation.w);
  const double qn = std::sqrt(q.x() * q.x() + q.y() * q.y() + q.z() * q.z() + q.w() * q.w());
  if (qn > 1e-9 && std::isfinite(qn)) {
    q.set(q.x() / qn, q.y() / qn, q.z() / qn, q.w() / qn);
  } else {
    q.set(0.0, 0.0, 0.0, 1.0);
  }
  return vpHomogeneousMatrix(t, q);
}

geometry_msgs::msg::PoseStamped vispToPoseMsg(const vpHomogeneousMatrix &M,
                                              const rclcpp::Time &stamp,
                                              const std::string &frame_id)
{
  geometry_msgs::msg::PoseStamped msg;
  msg.header.stamp = stamp;
  msg.header.frame_id = frame_id;
  const vpTranslationVector t = M.getTranslationVector();
  vpQuaternionVector q;
  M.extract(q);
  msg.pose.position.x = t[0];
  msg.pose.position.y = t[1];
  msg.pose.position.z = t[2];
  msg.pose.orientation.x = q.x();
  msg.pose.orientation.y = q.y();
  msg.pose.orientation.z = q.z();
  msg.pose.orientation.w = q.w();
  return msg;
}

}  // namespace

int main(int argc, char **argv)
{
  ecn::Node::init(argc, argv);

  // Use a 100 Hz deterministic control loop by default
  auto node = std::make_shared<ecn::Node>(100.0, "kr16_hand_control");

  // Declare controller parameters
  ecn::Kr16ControlConfig cfg;
  cfg.workspace.x_min = node->declare_parameter<double>("x_min", 0.8);
  cfg.workspace.x_max = node->declare_parameter<double>("x_max", 1.4);
  cfg.workspace.y_min = node->declare_parameter<double>("y_min", -0.5);
  cfg.workspace.y_max = node->declare_parameter<double>("y_max", 0.5);
  cfg.workspace.z_min = node->declare_parameter<double>("z_min", 0.6);
  cfg.workspace.z_max = node->declare_parameter<double>("z_max", 1.4);
  cfg.lambda_lin = node->declare_parameter<double>("lambda_lin", 2.5);
  cfg.lambda_rot = node->declare_parameter<double>("lambda_rot", 2.0);
  cfg.max_linear_vel = node->declare_parameter<double>("max_linear_vel", 0.65);
  cfg.max_angular_vel = node->declare_parameter<double>("max_angular_vel", 1.5);
  cfg.dls_lambda_min = node->declare_parameter<double>("dls_lambda_min", 0.02);
  cfg.dls_lambda_max = node->declare_parameter<double>("dls_lambda_max", 0.20);
  cfg.manipulability_thresh = node->declare_parameter<double>("manipulability_thresh", 0.08);
  cfg.wrist_singularity_thresh = node->declare_parameter<double>("wrist_singularity_thresh", 0.18);
  cfg.joint_limit_margin = node->declare_parameter<double>("joint_limit_margin", 0.08);
  cfg.velocity_scale = node->declare_parameter<double>("velocity_scale", 0.85);
  cfg.command_timeout_ms = node->declare_parameter<double>("command_timeout_ms", 500.0);
  cfg.enable_orientation = node->declare_parameter<bool>("enable_orientation", true);

  const auto model = node->robot();
  if (!model) {
    RCLCPP_ERROR(node->get_logger(), "Could not read URDF model from /robot_state_publisher.");
    rclcpp::shutdown();
    return 1;
  }

  if (model->getName() != "kuka_kr16") {
    RCLCPP_WARN(
      node->get_logger(),
      "Loaded robot '%s' instead of 'kuka_kr16'; proceeding with RobotKr16 kinematics.",
      model->getName().c_str());
  }

  ecn::RobotKr16 robot(node, *model);
  ecn::Kr16DlsController controller(cfg);

  const unsigned int n = robot.getDofs();
  const vpColVector q_min = robot.jointMin();
  const vpColVector q_max = robot.jointMax();
  const vpColVector v_max = robot.vMax();

  // Shared hand command state guarded by mutex
  std::mutex state_mutex;
  vpHomogeneousMatrix M_target = robot.fMe(robot.jointPosition());
  bool has_target = false;
  bool clutch_active = false;
  auto last_target_time = std::chrono::steady_clock::time_point{};
  auto last_clutch_time = std::chrono::steady_clock::time_point{};

  auto target_sub = node->create_subscription<geometry_msgs::msg::PoseStamped>(
    "/hand_target", 10,
    [&](const geometry_msgs::msg::PoseStamped::SharedPtr msg)
    {
      const vpHomogeneousMatrix M_clamped =
        controller.clampTargetPose(poseMsgToVisp(msg->pose));
      std::lock_guard<std::mutex> lock(state_mutex);
      M_target = M_clamped;
      has_target = true;
      last_target_time = std::chrono::steady_clock::now();
    });

  auto clutch_sub = node->create_subscription<std_msgs::msg::Bool>(
    "/hand_clutch", 10,
    [&](const std_msgs::msg::Bool::SharedPtr msg)
    {
      std::lock_guard<std::mutex> lock(state_mutex);
      clutch_active = msg->data;
      last_clutch_time = std::chrono::steady_clock::now();
    });

  auto ee_pose_pub = node->create_publisher<geometry_msgs::msg::PoseStamped>("/kr16/ee_pose", 10);

  RCLCPP_INFO(
    node->get_logger(),
    "kr16_hand_control started (100 Hz) | workspace=[%.2f..%.2f, %.2f..%.2f, %.2f..%.2f] | "
    "lambda=(%.2f, %.2f) | timeout=%.0f ms",
    cfg.workspace.x_min, cfg.workspace.x_max,
    cfg.workspace.y_min, cfg.workspace.y_max,
    cfg.workspace.z_min, cfg.workspace.z_max,
    cfg.lambda_lin, cfg.lambda_rot, cfg.command_timeout_ms);

  const vpColVector zero_vel(n, 0.0);
  bool was_active = false;
  size_t tick = 0;

  while (node->ok()) {
    const vpColVector q = robot.jointPosition();
    const vpHomogeneousMatrix M_curr = robot.fMe(q);

    vpHomogeneousMatrix target_copy;
    bool target_ready = false;
    bool clutch_copy = false;
    double target_age_ms = 1e9;
    double clutch_age_ms = 1e9;

    {
      const auto now_steady = std::chrono::steady_clock::now();
      std::lock_guard<std::mutex> lock(state_mutex);
      target_copy = M_target;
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

    const bool target_fresh = target_ready && (target_age_ms <= cfg.command_timeout_ms);
    const bool clutch_fresh = (clutch_age_ms <= cfg.command_timeout_ms);
    const bool motion_enabled = target_fresh && clutch_fresh && clutch_copy;

    vpColVector v_cmd = zero_vel;
    ecn::Kr16ControlDiagnostics diag;

    if (motion_enabled) {
      const vpMatrix J = robot.fJe(q);
      v_cmd = controller.computeJointVelocity(
        M_curr, target_copy, J, q, q_min, q_max, v_max, &diag);
    }

    // Publish joint velocity directly to /main_control/command (arm_bridge.py)
    node->setJointVelocity(v_cmd, 1.0);

    // Visualize current EE and active target in RViz & publish telemetry
    const rclcpp::Time ros_now = node->get_clock()->now();
    node->sendTransform(M_curr, "estim_DG");
    node->sendTransform(target_ready ? target_copy : M_curr, "target");

    const vpPoseVector pd(target_ready ? target_copy : M_curr);
    node->setDesiredPose(pd);
    ee_pose_pub->publish(vispToPoseMsg(M_curr, ros_now, "base_link"));

    if (motion_enabled != was_active) {
      RCLCPP_INFO(
        node->get_logger(),
        motion_enabled ? "Hand clutch ENGAGED: tracking /hand_target"
                       : "Hand clutch DISENGAGED / timed out: robot frozen (v=0)");
      was_active = motion_enabled;
    }

    if (++tick % 100 == 0 && motion_enabled) {
      RCLCPP_DEBUG(
        node->get_logger(),
        "pos_err=%.4f m rot_err=%.3f rad sigma_min=%.4f lambda_d=%.4f",
        diag.pos_error_norm, diag.rot_error_rad, diag.sigma_min, diag.damping_used);
    }
  }

  // Send final zero velocity on clean exit
  node->setJointVelocity(zero_vel, 1.0);
  rclcpp::shutdown();
  return 0;
}
