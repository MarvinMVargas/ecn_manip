#include <ecn_manip/hand_pose_estimator.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>

#include <opencv2/imgproc.hpp>

namespace ecn
{

namespace
{

constexpr double kPi = 3.14159265358979323846;

inline double clampDouble(double val, double lo, double hi)
{
  return std::max(lo, std::min(hi, val));
}

inline double lerp(double a, double b, double t)
{
  return a + (b - a) * t;
}

inline double sigmoid(double x)
{
  if (x >= 0.0) {
    const double z = std::exp(-x);
    return 1.0 / (1.0 + z);
  }
  const double z = std::exp(x);
  return z / (1.0 + z);
}

inline cv::Vec3d safeNormalize(const cv::Vec3d &v, const cv::Vec3d &fallback)
{
  const double n = cv::norm(v);
  if (n < 1e-6 || !std::isfinite(n)) {
    return fallback;
  }
  return v * (1.0 / n);
}

// Convert BGR image into an NHWC float32 tensor [1, H, W, 3] in RGB order.
cv::Mat makeNhwcRgbTensor(const cv::Mat &bgr, int width, int height, double scale, double offset)
{
  cv::Mat resized;
  cv::resize(bgr, resized, cv::Size(width, height), 0.0, 0.0, cv::INTER_LINEAR);
  cv::Mat rgb;
  cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);
  cv::Mat rgb_f;
  rgb.convertTo(rgb_f, CV_32FC3, scale, offset);

  const int sizes[4] = {1, height, width, 3};
  cv::Mat tensor(4, sizes, CV_32F);
  std::memcpy(tensor.data, rgb_f.data, static_cast<size_t>(width) * height * 3 * sizeof(float));
  return tensor;
}

// Hand landmark skeleton connections for debug visualization (MediaPipe 21 keypoints)
constexpr std::array<std::pair<int, int>, 21> kHandConnections = {{
  {0, 1}, {1, 2}, {2, 3}, {3, 4},        // Thumb
  {0, 5}, {5, 6}, {6, 7}, {7, 8},        // Index
  {5, 9}, {9, 10}, {10, 11}, {11, 12},   // Middle
  {9, 13}, {13, 14}, {14, 15}, {15, 16}, // Ring
  {13, 17}, {17, 18}, {18, 19}, {19, 20},// Pinky
  {0, 17}                                // Palm base
}};

}  // namespace

// ============================================================================
// WorkspaceBounds
// ============================================================================

cv::Vec3d WorkspaceBounds::clamp(const cv::Vec3d &p) const
{
  return cv::Vec3d(
    clampDouble(p[0], x_min, x_max),
    clampDouble(p[1], y_min, y_max),
    clampDouble(p[2], z_min, z_max));
}

// ============================================================================
// Quaterniond
// ============================================================================

void Quaterniond::normalize()
{
  const double n = std::sqrt(x * x + y * y + z * z + w * w);
  if (n < 1e-12 || !std::isfinite(n)) {
    x = 0.0;
    y = 0.0;
    z = 0.0;
    w = 1.0;
    return;
  }
  const double inv = 1.0 / n;
  x *= inv;
  y *= inv;
  z *= inv;
  w *= inv;
}

cv::Matx33d Quaterniond::toRotationMatrix() const
{
  Quaterniond q = *this;
  q.normalize();
  const double xx = q.x * q.x;
  const double yy = q.y * q.y;
  const double zz = q.z * q.z;
  const double xy = q.x * q.y;
  const double xz = q.x * q.z;
  const double yz = q.y * q.z;
  const double wx = q.w * q.x;
  const double wy = q.w * q.y;
  const double wz = q.w * q.z;

  return cv::Matx33d(
    1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz),       2.0 * (xz + wy),
    2.0 * (xy + wz),       1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx),
    2.0 * (xz - wy),       2.0 * (yz + wx),       1.0 - 2.0 * (xx + yy));
}

Quaterniond Quaterniond::fromRotationMatrix(const cv::Matx33d &R)
{
  Quaterniond q;
  const double trace = R(0, 0) + R(1, 1) + R(2, 2);
  if (trace > 0.0) {
    const double s = std::sqrt(trace + 1.0) * 2.0;
    q.w = 0.25 * s;
    q.x = (R(2, 1) - R(1, 2)) / s;
    q.y = (R(0, 2) - R(2, 0)) / s;
    q.z = (R(1, 0) - R(0, 1)) / s;
  } else if (R(0, 0) > R(1, 1) && R(0, 0) > R(2, 2)) {
    const double s = std::sqrt(1.0 + R(0, 0) - R(1, 1) - R(2, 2)) * 2.0;
    q.w = (R(2, 1) - R(1, 2)) / s;
    q.x = 0.25 * s;
    q.y = (R(0, 1) + R(1, 0)) / s;
    q.z = (R(0, 2) + R(2, 0)) / s;
  } else if (R(1, 1) > R(2, 2)) {
    const double s = std::sqrt(1.0 + R(1, 1) - R(0, 0) - R(2, 2)) * 2.0;
    q.w = (R(0, 2) - R(2, 0)) / s;
    q.x = (R(0, 1) + R(1, 0)) / s;
    q.y = 0.25 * s;
    q.z = (R(1, 2) + R(2, 1)) / s;
  } else {
    const double s = std::sqrt(1.0 + R(2, 2) - R(0, 0) - R(1, 1)) * 2.0;
    q.w = (R(1, 0) - R(0, 1)) / s;
    q.x = (R(0, 2) + R(2, 0)) / s;
    q.y = (R(1, 2) + R(2, 1)) / s;
    q.z = 0.25 * s;
  }
  q.normalize();
  return q;
}

Quaterniond Quaterniond::fromAxisAngle(const cv::Vec3d &axis, double angle_rad)
{
  const cv::Vec3d u = safeNormalize(axis, cv::Vec3d(0.0, 0.0, 1.0));
  const double half = 0.5 * angle_rad;
  const double s = std::sin(half);
  Quaterniond q{u[0] * s, u[1] * s, u[2] * s, std::cos(half)};
  q.normalize();
  return q;
}

Quaterniond Quaterniond::slerp(const Quaterniond &a_in, const Quaterniond &b_in, double t)
{
  t = clampDouble(t, 0.0, 1.0);
  Quaterniond a = a_in;
  Quaterniond b = b_in;
  a.normalize();
  b.normalize();

  double dot = a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
  if (dot < 0.0) {
    dot = -dot;
    b.x = -b.x;
    b.y = -b.y;
    b.z = -b.z;
    b.w = -b.w;
  }

  if (dot > 0.9995) {
    Quaterniond out{
      a.x + t * (b.x - a.x),
      a.y + t * (b.y - a.y),
      a.z + t * (b.z - a.z),
      a.w + t * (b.w - a.w)};
    out.normalize();
    return out;
  }

  const double theta_0 = std::acos(clampDouble(dot, -1.0, 1.0));
  const double sin_theta_0 = std::sin(theta_0);
  const double theta = theta_0 * t;
  const double s0 = std::sin(theta_0 - theta) / sin_theta_0;
  const double s1 = std::sin(theta) / sin_theta_0;

  Quaterniond out{
    s0 * a.x + s1 * b.x,
    s0 * a.y + s1 * b.y,
    s0 * a.z + s1 * b.z,
    s0 * a.w + s1 * b.w};
  out.normalize();
  return out;
}

double Quaterniond::angularDistance(const Quaterniond &a_in, const Quaterniond &b_in)
{
  Quaterniond a = a_in;
  Quaterniond b = b_in;
  a.normalize();
  b.normalize();
  const double dot = std::abs(a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w);
  return 2.0 * std::acos(clampDouble(dot, 0.0, 1.0));
}

// ============================================================================
// PoseConditioner
// ============================================================================

PoseConditioner::PoseConditioner(const HandEstimatorConfig &config)
  : config_(config)
{
  reset();
}

void PoseConditioner::setConfig(const HandEstimatorConfig &config)
{
  config_ = config;
}

Quaterniond PoseConditioner::neutralOrientation() const
{
  return HandPoseEstimator::neutralKr16Orientation(config_.neutral_pitch_offset_rad);
}

void PoseConditioner::reset()
{
  initialized_ = false;
  prev_clutch_active_ = false;
  ema_pose_.position = cv::Vec3d(
    0.5 * (config_.workspace.x_min + config_.workspace.x_max),
    0.5 * (config_.workspace.y_min + config_.workspace.y_max),
    0.5 * (config_.workspace.z_min + config_.workspace.z_max));
  ema_pose_.orientation = neutralOrientation();
  smoothed_hand_ = ema_pose_;
  hand_anchor_ = ema_pose_;
  robot_anchor_ = ema_pose_;
  output_pose_ = ema_pose_;
}

TargetPose PoseConditioner::mapToWorkspace(double u_norm,
                                           double v_norm,
                                           double depth_norm,
                                           const Quaterniond &orientation) const
{
  const double u = clampDouble(u_norm, 0.0, 1.0);
  const double v = clampDouble(v_norm, 0.0, 1.0);
  const double d = clampDouble(depth_norm, 0.0, 1.0);

  TargetPose pose;
  // In KR16 base_link: +X forward, +Y left, +Z up.
  // With a mirrored webcam view:
  //   - u=0 (left)  -> +y_max, u=1 (right) -> y_min
  //   - v=0 (top)   -> +z_max, v=1 (bottom)-> z_min
  //   - d=0 (far)   ->  x_min, d=1 (close) -> x_max
  pose.position[0] = lerp(config_.workspace.x_min, config_.workspace.x_max, d);
  pose.position[1] = lerp(config_.workspace.y_max, config_.workspace.y_min, u);
  pose.position[2] = lerp(config_.workspace.z_max, config_.workspace.z_min, v);
  pose.position = config_.workspace.clamp(pose.position);

  pose.orientation = config_.enable_orientation ? orientation : neutralOrientation();
  pose.orientation.normalize();
  return pose;
}

ConditionedHandOutput PoseConditioner::update(const RawHandDetection &detection,
                                              double timestamp_sec)
{
  ConditionedHandOutput out;
  out.detection = detection;

  const double timeout_sec = std::max(0.05, config_.tracking_timeout_ms * 1e-3);

  if (detection.detected) {
    last_detection_time_sec_ = timestamp_sec;
    has_ever_detected_ = true;

    const TargetPose raw = mapToWorkspace(
      detection.u_norm, detection.v_norm, detection.depth_norm, detection.orientation);
    out.raw_pose = raw;
    out.hand_detected = true;
    out.valid_pose = true;
    out.tracking_timed_out = false;

    const double alpha = clampDouble(config_.ema_alpha, 0.01, 1.0);
    if (!initialized_) {
      ema_pose_ = raw;
      smoothed_hand_ = raw;
      if (!config_.relative_mode) {
        output_pose_ = raw;
      }
      initialized_ = true;
    } else {
      ema_pose_.position = alpha * raw.position + (1.0 - alpha) * ema_pose_.position;
      ema_pose_.position = config_.workspace.clamp(ema_pose_.position);
      ema_pose_.orientation = Quaterniond::slerp(ema_pose_.orientation, raw.orientation, alpha);

      // Apply deadzone to suppress micro-oscillations during static hold
      const double pos_delta = cv::norm(ema_pose_.position - smoothed_hand_.position);
      if (pos_delta > config_.deadzone_pos) {
        smoothed_hand_.position = ema_pose_.position;
      }

      const double rot_delta = Quaterniond::angularDistance(
        ema_pose_.orientation, smoothed_hand_.orientation);
      if (rot_delta > config_.deadzone_rot) {
        smoothed_hand_.orientation = ema_pose_.orientation;
      }
    }

    if (!config_.relative_mode) {
      output_pose_ = smoothed_hand_;
    } else {
      if (detection.clutch_active) {
        if (!prev_clutch_active_) {
          // Rising edge: anchor hand & robot poses so re-engaging never jumps
          hand_anchor_ = smoothed_hand_;
          robot_anchor_ = output_pose_;
        }

        const cv::Vec3d delta_pos =
          config_.relative_pos_gain * (smoothed_hand_.position - hand_anchor_.position);
        output_pose_.position = config_.workspace.clamp(robot_anchor_.position + delta_pos);

        if (config_.enable_orientation) {
          const cv::Matx33d R_hand = smoothed_hand_.orientation.toRotationMatrix();
          const cv::Matx33d R_hand0 = hand_anchor_.orientation.toRotationMatrix();
          const cv::Matx33d R_rob0 = robot_anchor_.orientation.toRotationMatrix();
          output_pose_.orientation = Quaterniond::fromRotationMatrix(R_hand * R_hand0.t() * R_rob0);
        } else {
          output_pose_.orientation = neutralOrientation();
        }
      }
      // When clutch is inactive (closed fist), hold output_pose_ steady
      prev_clutch_active_ = detection.clutch_active;
    }

    out.filtered_pose = output_pose_;
    out.clutch_active = detection.clutch_active;
    return out;
  }

  // No hand detected in this frame: check timeout failsafe
  prev_clutch_active_ = false;
  out.hand_detected = false;
  out.valid_pose = has_ever_detected_;
  out.raw_pose = output_pose_;
  out.filtered_pose = output_pose_;

  const bool timed_out = (!has_ever_detected_) ||
    (last_detection_time_sec_ < 0.0) ||
    ((timestamp_sec - last_detection_time_sec_) > timeout_sec);

  out.tracking_timed_out = timed_out;
  if (timed_out) {
    out.clutch_active = false;
    initialized_ = false;  // Re-initialize cleanly when hand returns
  } else {
    // Brief single-frame drop within timeout: hold pose and release clutch safely
    out.clutch_active = false;
  }
  return out;
}

// ============================================================================
// HandPoseEstimator
// ============================================================================

HandPoseEstimator::HandPoseEstimator(const HandEstimatorConfig &config)
  : config_(config), conditioner_(config)
{
  initPalmAnchors();
  configure(config);
}

Quaterniond HandPoseEstimator::neutralKr16Orientation(double pitch_offset_rad)
{
  // At q=0, KR16 tool0 has R = Ry(pi/2) (tool Z along +X_base, X along -Z_base, Y along +Y_base).
  // Adding a modest pitch offset keeps joint_a5 away from the spherical wrist singularity (q5 = 0).
  return Quaterniond::fromAxisAngle(cv::Vec3d(0.0, 1.0, 0.0), 0.5 * kPi + pitch_offset_rad);
}

bool HandPoseEstimator::configure(const HandEstimatorConfig &config)
{
  config_ = config;
  conditioner_.setConfig(config_);
  conditioner_.reset();

  palm_net_loaded_ = false;
  landmark_net_loaded_ = false;
  active_backend_ = "skin";

  if (config_.backend == "skin") {
    return true;
  }

  const bool onnx_ok = tryLoadOnnxModels();
  if (config_.backend == "onnx" && !onnx_ok) {
    std::cerr << "[HandPoseEstimator] Requested ONNX backend, but models could not be loaded. "
              << "Falling back to skin+contour detector." << std::endl;
    active_backend_ = "skin";
    return false;
  }

  return true;
}

void HandPoseEstimator::initPalmAnchors()
{
  // Standard MediaPipe Palm Detection 192x192 SSD anchor grid (2016 anchors total):
  //   stride 8  -> 24x24 grid x 2 anchors = 1152
  //   stride 16 -> 12x12 grid x 6 anchors = 864
  palm_anchors_.clear();
  palm_anchors_.reserve(2016);

  const std::array<std::pair<int, int>, 2> specs = {{{8, 2}, {16, 6}}};
  constexpr int input_size = 192;

  for (const auto &[stride, num_anchors] : specs) {
    const int grid = input_size / stride;
    for (int y = 0; y < grid; ++y) {
      for (int x = 0; x < grid; ++x) {
        const float cx = (static_cast<float>(x) + 0.5f) / static_cast<float>(grid);
        const float cy = (static_cast<float>(y) + 0.5f) / static_cast<float>(grid);
        for (int a = 0; a < num_anchors; ++a) {
          palm_anchors_.emplace_back(cx, cy);
        }
      }
    }
  }
}

bool HandPoseEstimator::tryLoadOnnxModels()
{
  namespace fs = std::filesystem;

  if (!config_.palm_model_path.empty() && fs::exists(config_.palm_model_path)) {
    try {
      palm_net_ = cv::dnn::readNetFromONNX(config_.palm_model_path);
      palm_net_.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
      palm_net_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
      palm_net_loaded_ = !palm_net_.empty();
    } catch (const cv::Exception &e) {
      std::cerr << "[HandPoseEstimator] Failed to load palm ONNX model ("
                << config_.palm_model_path << "): " << e.what() << std::endl;
      palm_net_loaded_ = false;
    }
  }

  if (!config_.landmark_model_path.empty() && fs::exists(config_.landmark_model_path)) {
    try {
      landmark_net_ = cv::dnn::readNetFromONNX(config_.landmark_model_path);
      landmark_net_.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
      landmark_net_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
      landmark_net_loaded_ = !landmark_net_.empty();
    } catch (const cv::Exception &e) {
      std::cerr << "[HandPoseEstimator] Failed to load landmark ONNX model ("
                << config_.landmark_model_path << "): " << e.what() << std::endl;
      landmark_net_loaded_ = false;
    }
  }

  if (palm_net_loaded_ && landmark_net_loaded_) {
    active_backend_ = "onnx_two_stage";
    return true;
  }
  if (landmark_net_loaded_) {
    active_backend_ = "onnx_landmarks";
    return true;
  }

  active_backend_ = "skin";
  return false;
}

bool HandPoseEstimator::evaluateClutch(bool has_landmarks,
                                       double pinch_ratio,
                                       double openness_ratio,
                                       int finger_count,
                                       double solidity) const
{
  std::string mode = config_.clutch_gesture;
  if (mode == "auto") {
    mode = has_landmarks ? "pinch" : "open_hand";
  }

  if (mode == "always") {
    return true;
  }
  if (mode == "pinch") {
    if (has_landmarks) {
      return pinch_ratio < config_.pinch_threshold;
    }
    return finger_count <= 2 && solidity < 0.88;
  }
  if (mode == "open_hand") {
    if (has_landmarks) {
      return openness_ratio >= config_.open_hand_ratio && finger_count >= 3;
    }
    return finger_count >= 3 || solidity < 0.80;
  }
  if (mode == "fist") {
    if (has_landmarks) {
      return openness_ratio <= config_.fist_ratio;
    }
    return finger_count <= 1 && solidity >= 0.82;
  }
  return false;
}

RawHandDetection HandPoseEstimator::computeFromLandmarks(
  const std::array<cv::Point3f, 21> &landmarks_norm,
  double confidence,
  const cv::Size &frame_size) const
{
  RawHandDetection det;
  det.detected = true;
  det.has_landmarks = true;
  det.confidence = confidence;
  det.landmarks_norm = landmarks_norm;
  det.active_backend = isOnnxActive() ? active_backend_ : "onnx_landmarks";

  // Palm center: average of wrist (0) and MCP joints (5, 9, 13, 17)
  constexpr std::array<int, 5> palm_indices = {0, 5, 9, 13, 17};
  double u_sum = 0.0;
  double v_sum = 0.0;
  for (int idx : palm_indices) {
    u_sum += landmarks_norm[idx].x;
    v_sum += landmarks_norm[idx].y;
  }
  det.u_norm = clampDouble(u_sum / 5.0, 0.0, 1.0);
  det.v_norm = clampDouble(v_sum / 5.0, 0.0, 1.0);
  det.palm_px = cv::Point2f(
    static_cast<float>(det.u_norm * frame_size.width),
    static_cast<float>(det.v_norm * frame_size.height));

  // Bounding box around all 21 landmarks
  float min_x = 1.0f, min_y = 1.0f, max_x = 0.0f, max_y = 0.0f;
  for (const auto &pt : landmarks_norm) {
    min_x = std::min(min_x, pt.x);
    min_y = std::min(min_y, pt.y);
    max_x = std::max(max_x, pt.x);
    max_y = std::max(max_y, pt.y);
  }
  det.bounding_box = cv::Rect(
    cv::Point(static_cast<int>(clampDouble(min_x, 0.0, 1.0) * frame_size.width),
              static_cast<int>(clampDouble(min_y, 0.0, 1.0) * frame_size.height)),
    cv::Point(static_cast<int>(clampDouble(max_x, 0.0, 1.0) * frame_size.width),
              static_cast<int>(clampDouble(max_y, 0.0, 1.0) * frame_size.height)));

  // Apparent hand scale: Euclidean distance between wrist (0) and middle MCP (9)
  const double dx_scale = landmarks_norm[9].x - landmarks_norm[0].x;
  const double dy_scale = landmarks_norm[9].y - landmarks_norm[0].y;
  const double palm_scale = std::hypot(dx_scale, dy_scale);
  const double scale_span = std::max(1e-4, config_.scale_max - config_.scale_min);
  det.depth_norm = clampDouble((palm_scale - config_.scale_min) / scale_span, 0.0, 1.0);

  // Local 3D orthonormal hand frame:
  //   v1: wrist (0) -> middle MCP (9)
  //   v2: pinky MCP (17) -> index MCP (5)
  //   v3: v1 x v2 (palm normal)
  const cv::Vec3d v1_raw(
    landmarks_norm[9].x - landmarks_norm[0].x,
    landmarks_norm[9].y - landmarks_norm[0].y,
    landmarks_norm[9].z - landmarks_norm[0].z);
  const cv::Vec3d v2_raw(
    landmarks_norm[5].x - landmarks_norm[17].x,
    landmarks_norm[5].y - landmarks_norm[17].y,
    landmarks_norm[5].z - landmarks_norm[17].z);

  const cv::Vec3d e1 = safeNormalize(v1_raw, cv::Vec3d(0.0, -1.0, 0.0));
  const cv::Vec3d v3_raw = e1.cross(v2_raw);
  const cv::Vec3d e3 = safeNormalize(v3_raw, cv::Vec3d(0.0, 0.0, -1.0));
  const cv::Vec3d e2 = safeNormalize(e3.cross(e1), cv::Vec3d(-1.0, 0.0, 0.0));

  const cv::Matx33d R_hand(
    e1[0], e2[0], e3[0],
    e1[1], e2[1], e3[1],
    e1[2], e2[2], e3[2]);

  // Neutral upright palm facing camera: e1_0 = (0,-1,0), e2_0 = (-1,0,0), e3_0 = (0,0,-1)
  const cv::Matx33d R_hand0(
     0.0, -1.0,  0.0,
    -1.0,  0.0,  0.0,
     0.0,  0.0, -1.0);

  const cv::Matx33d R_rel_cam = R_hand * R_hand0.t();

  // Camera frame (x right, y down, z forward) -> KR16 base_link (x forward, y left, z up)
  const cv::Matx33d R_cam2base(
     0.0,  0.0,  1.0,
    -1.0,  0.0,  0.0,
     0.0, -1.0,  0.0);

  const cv::Matx33d R_rel_base = R_cam2base * R_rel_cam * R_cam2base.t();
  const cv::Matx33d R_neutral = neutralKr16Orientation(config_.neutral_pitch_offset_rad).toRotationMatrix();
  const cv::Matx33d R_target = R_rel_base * R_neutral;

  det.orientation = Quaterniond::fromRotationMatrix(R_target);

  // Clutch & gesture metrics
  const double safe_scale = std::max(palm_scale, 1e-4);
  const double pinch_dist = std::hypot(
    landmarks_norm[4].x - landmarks_norm[8].x,
    landmarks_norm[4].y - landmarks_norm[8].y);
  det.pinch_ratio = pinch_dist / safe_scale;

  constexpr std::array<int, 4> fingertips = {8, 12, 16, 20};
  double tip_sum = 0.0;
  int extended_fingers = 0;
  for (int tip : fingertips) {
    const double d_tip = std::hypot(
      landmarks_norm[tip].x - landmarks_norm[0].x,
      landmarks_norm[tip].y - landmarks_norm[0].y);
    const double d_pip = std::hypot(
      landmarks_norm[tip - 2].x - landmarks_norm[0].x,
      landmarks_norm[tip - 2].y - landmarks_norm[0].y);
    tip_sum += d_tip;
    if (d_tip > d_pip * 1.15) {
      extended_fingers++;
    }
  }
  const double d_thumb_tip = std::hypot(
    landmarks_norm[4].x - landmarks_norm[17].x,
    landmarks_norm[4].y - landmarks_norm[17].y);
  const double d_thumb_ip = std::hypot(
    landmarks_norm[3].x - landmarks_norm[17].x,
    landmarks_norm[3].y - landmarks_norm[17].y);
  if (d_thumb_tip > d_thumb_ip * 1.1) {
    extended_fingers++;
  }

  det.finger_count = extended_fingers;
  det.openness_ratio = (tip_sum / 4.0) / safe_scale;
  det.clutch_active = evaluateClutch(
    true, det.pinch_ratio, det.openness_ratio, det.finger_count, det.solidity);

  return det;
}

bool HandPoseEstimator::runLandmarkModel(const cv::Mat &crop_bgr,
                                         const cv::Mat &inv_affine_2x3,
                                         const cv::Size &frame_size,
                                         std::array<cv::Point3f, 21> &landmarks_out,
                                         double &score_out) const
{
  if (!landmark_net_loaded_ || crop_bgr.empty()) {
    return false;
  }

  constexpr int kInputSize = 224;
  std::vector<cv::Mat> outputs;
  const std::vector<std::string> out_names = landmark_net_.getUnconnectedOutLayersNames();

  try {
    // OpenCV Zoo MediaPipe Handpose ONNX uses NHWC [1, 224, 224, 3] in [0, 1] RGB.
    cv::Mat blob = makeNhwcRgbTensor(crop_bgr, kInputSize, kInputSize, 1.0 / 255.0, 0.0);
    landmark_net_.setInput(blob);
    landmark_net_.forward(outputs, out_names);
  } catch (const cv::Exception &) {
    // Fallback to standard NCHW [1, 3, 224, 224] layout for generic single-stage ONNX models
    try {
      cv::Mat blob = cv::dnn::blobFromImage(
        crop_bgr, 1.0 / 255.0, cv::Size(kInputSize, kInputSize), cv::Scalar(), true, false);
      landmark_net_.setInput(blob);
      landmark_net_.forward(outputs, out_names);
    } catch (const cv::Exception &e) {
      std::cerr << "[HandPoseEstimator] Landmark ONNX forward failed: " << e.what() << std::endl;
      return false;
    }
  }

  if (outputs.empty()) {
    return false;
  }

  // Locate the 63-element screen landmarks tensor ("Identity") and handflag score ("Identity_1").
  // Note: "Identity_2" is handedness (0=left, 1=right) and must NOT be treated as confidence!
  const cv::Mat *lm_mat = nullptr;
  bool found_handflag = false;
  score_out = 1.0;

  for (size_t i = 0; i < outputs.size(); ++i) {
    const std::string name = (i < out_names.size()) ? out_names[i] : "";
    const auto &m = outputs[i];
    const size_t total = m.total();
    if (total == 63 && (name == "Identity" || lm_mat == nullptr)) {
      lm_mat = &m;
    } else if (total == 1 && name != "Identity_2") {
      if (name == "Identity_1" || !found_handflag) {
        const float raw_score = m.ptr<float>()[0];
        score_out = (raw_score >= 0.0f && raw_score <= 1.0f)
                      ? static_cast<double>(raw_score)
                      : sigmoid(static_cast<double>(raw_score));
        if (name == "Identity_1") {
          found_handflag = true;
        }
      }
    }
  }

  if (lm_mat == nullptr || score_out < config_.landmark_score_threshold) {
    return false;
  }

  const float *data = lm_mat->ptr<float>();
  const double inv_w = 1.0 / std::max(1, frame_size.width);
  const double inv_h = 1.0 / std::max(1, frame_size.height);

  // Check if model outputs pixel-space [0, 224] or normalized [0, 1]
  float max_xy = 0.0f;
  for (int i = 0; i < 21; ++i) {
    max_xy = std::max(max_xy, std::max(std::abs(data[3 * i]), std::abs(data[3 * i + 1])));
  }
  const float coord_scale = (max_xy <= 2.0f) ? static_cast<float>(kInputSize) : 1.0f;

  for (int i = 0; i < 21; ++i) {
    const double cx = static_cast<double>(data[3 * i]) * coord_scale;
    const double cy = static_cast<double>(data[3 * i + 1]) * coord_scale;
    const double cz = static_cast<double>(data[3 * i + 2]) * coord_scale / static_cast<double>(kInputSize);

    const double px = inv_affine_2x3.at<double>(0, 0) * cx +
                      inv_affine_2x3.at<double>(0, 1) * cy +
                      inv_affine_2x3.at<double>(0, 2);
    const double py = inv_affine_2x3.at<double>(1, 0) * cx +
                      inv_affine_2x3.at<double>(1, 1) * cy +
                      inv_affine_2x3.at<double>(1, 2);

    landmarks_out[i] = cv::Point3f(
      static_cast<float>(px * inv_w),
      static_cast<float>(py * inv_h),
      static_cast<float>(cz));
  }

  return true;
}

RawHandDetection HandPoseEstimator::detectOnnxTwoStage(const cv::Mat &bgr_frame) const
{
  RawHandDetection empty;
  empty.active_backend = "onnx_two_stage";
  if (!palm_net_loaded_ || !landmark_net_loaded_ || bgr_frame.empty()) {
    return empty;
  }

  // Letterbox square pad for 192x192 palm detector
  const int w = bgr_frame.cols;
  const int h = bgr_frame.rows;
  const int max_dim = std::max(w, h);
  const int pad_x = (max_dim - w) / 2;
  const int pad_y = (max_dim - h) / 2;

  cv::Mat padded;
  cv::copyMakeBorder(
    bgr_frame, padded, pad_y, max_dim - h - pad_y, pad_x, max_dim - w - pad_x,
    cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));

  constexpr int kPalmInput = 192;
  std::vector<cv::Mat> outputs;
  try {
    // OpenCV Zoo palm_detection_mediapipe_2023feb.onnx expects [0, 1] RGB NHWC
    cv::Mat blob = makeNhwcRgbTensor(padded, kPalmInput, kPalmInput, 1.0 / 255.0, 0.0);
    palm_net_.setInput(blob);
    palm_net_.forward(outputs, palm_net_.getUnconnectedOutLayersNames());
  } catch (const cv::Exception &e) {
    std::cerr << "[HandPoseEstimator] Palm ONNX forward failed: " << e.what() << std::endl;
    return empty;
  }

  const cv::Mat *reg_mat = nullptr;
  const cv::Mat *cls_mat = nullptr;
  for (const auto &m : outputs) {
    if (m.total() == palm_anchors_.size() * 18) {
      reg_mat = &m;
    } else if (m.total() == palm_anchors_.size()) {
      cls_mat = &m;
    }
  }
  if (!reg_mat || !cls_mat) {
    return empty;
  }

  const float *regs = reg_mat->ptr<float>();
  const float *clss = cls_mat->ptr<float>();

  std::vector<PalmDetection> candidates;
  std::vector<cv::Rect> nms_boxes;
  std::vector<float> nms_scores;

  for (size_t i = 0; i < palm_anchors_.size(); ++i) {
    const float score = static_cast<float>(sigmoid(static_cast<double>(clss[i])));
    if (score < static_cast<float>(config_.palm_score_threshold)) {
      continue;
    }

    const float *r = regs + i * 18;
    const float ax = palm_anchors_[i].x * kPalmInput;
    const float ay = palm_anchors_[i].y * kPalmInput;

    const float cx = (r[0] + ax) / kPalmInput * max_dim - pad_x;
    const float cy = (r[1] + ay) / kPalmInput * max_dim - pad_y;
    const float bw = r[2] / kPalmInput * max_dim;
    const float bh = r[3] / kPalmInput * max_dim;

    PalmDetection p;
    p.score = score;
    p.box = cv::Rect2f(cx - 0.5f * bw, cy - 0.5f * bh, bw, bh);
    for (int k = 0; k < 7; ++k) {
      p.keypoints[k].x = (r[4 + 2 * k] + ax) / kPalmInput * max_dim - pad_x;
      p.keypoints[k].y = (r[5 + 2 * k] + ay) / kPalmInput * max_dim - pad_y;
    }
    candidates.push_back(p);
    nms_boxes.emplace_back(
      static_cast<int>(p.box.x), static_cast<int>(p.box.y),
      static_cast<int>(p.box.width), static_cast<int>(p.box.height));
    nms_scores.push_back(score);
  }

  if (candidates.empty()) {
    return empty;
  }

  std::vector<int> keep;
  cv::dnn::NMSBoxes(
    nms_boxes, nms_scores, static_cast<float>(config_.palm_score_threshold), 0.3f, keep);
  if (keep.empty()) {
    return empty;
  }

  // Pick highest-confidence palm detection
  int best_idx = keep[0];
  for (int idx : keep) {
    if (candidates[idx].score > candidates[best_idx].score) {
      best_idx = idx;
    }
  }
  const PalmDetection &palm = candidates[best_idx];

  // Build oriented ROI for 224x224 hand landmarker using wrist (kp 0) and middle MCP (kp 2)
  const cv::Point2f kp0 = palm.keypoints[0];
  const cv::Point2f kp2 = palm.keypoints[2];
  const double angle_rad = std::atan2(kp0.y - kp2.y, kp0.x - kp2.x) - 0.5 * kPi;
  const double box_size = std::max(palm.box.width, palm.box.height) * 2.9;
  const cv::Point2f box_center(
    palm.box.x + 0.5f * palm.box.width + static_cast<float>(0.4 * palm.box.height * std::sin(angle_rad)),
    palm.box.y + 0.5f * palm.box.height - static_cast<float>(0.4 * palm.box.height * std::cos(angle_rad)));

  constexpr int kCropSize = 224;
  const double scale = static_cast<double>(kCropSize) / std::max(10.0, box_size);
  cv::Mat affine = cv::getRotationMatrix2D(box_center, angle_rad * 180.0 / kPi, scale);
  affine.at<double>(0, 2) += 0.5 * kCropSize - box_center.x;
  affine.at<double>(1, 2) += 0.5 * kCropSize - box_center.y;

  cv::Mat crop;
  cv::warpAffine(bgr_frame, crop, affine, cv::Size(kCropSize, kCropSize), cv::INTER_LINEAR);

  cv::Mat inv_affine;
  cv::invertAffineTransform(affine, inv_affine);

  std::array<cv::Point3f, 21> landmarks{};
  double lm_score = 0.0;
  if (!runLandmarkModel(crop, inv_affine, bgr_frame.size(), landmarks, lm_score)) {
    return empty;
  }

  return computeFromLandmarks(landmarks, lm_score, bgr_frame.size());
}

RawHandDetection HandPoseEstimator::detectOnnxSingleStage(const cv::Mat &bgr_frame) const
{
  RawHandDetection empty;
  empty.active_backend = "onnx_landmarks";
  if (!landmark_net_loaded_ || bgr_frame.empty()) {
    return empty;
  }

  // Use skin ROI to localize hand crop; fall back to central square if no skin ROI found
  const RawHandDetection skin_hint = detectSkinFallback(bgr_frame);
  cv::Rect roi;
  if (skin_hint.detected && skin_hint.bounding_box.area() > 100) {
    const int side = static_cast<int>(
      std::max(skin_hint.bounding_box.width, skin_hint.bounding_box.height) * 1.45);
    const int cx = skin_hint.bounding_box.x + skin_hint.bounding_box.width / 2;
    const int cy = skin_hint.bounding_box.y + skin_hint.bounding_box.height / 2;
    roi = cv::Rect(cx - side / 2, cy - side / 2, side, side) &
          cv::Rect(0, 0, bgr_frame.cols, bgr_frame.rows);
  } else {
    const int side = std::min(bgr_frame.cols, bgr_frame.rows);
    roi = cv::Rect((bgr_frame.cols - side) / 2, (bgr_frame.rows - side) / 2, side, side);
  }

  if (roi.width < 16 || roi.height < 16) {
    return empty;
  }

  constexpr int kCropSize = 224;
  cv::Mat crop = bgr_frame(roi);
  cv::Mat inv_affine = (cv::Mat_<double>(2, 3) <<
    static_cast<double>(roi.width) / kCropSize, 0.0, static_cast<double>(roi.x),
    0.0, static_cast<double>(roi.height) / kCropSize, static_cast<double>(roi.y));

  std::array<cv::Point3f, 21> landmarks{};
  double lm_score = 0.0;
  if (!runLandmarkModel(crop, inv_affine, bgr_frame.size(), landmarks, lm_score)) {
    return empty;
  }

  return computeFromLandmarks(landmarks, lm_score, bgr_frame.size());
}

RawHandDetection HandPoseEstimator::detectSkinFallback(const cv::Mat &bgr_frame) const
{
  RawHandDetection det;
  det.active_backend = "skin";
  if (bgr_frame.empty()) {
    return det;
  }

  cv::Mat blurred;
  cv::GaussianBlur(bgr_frame, blurred, cv::Size(5, 5), 0.0);

  // Dual color-space skin segmentation (YCrCb + HSV)
  cv::Mat ycrcb, hsv;
  cv::cvtColor(blurred, ycrcb, cv::COLOR_BGR2YCrCb);
  cv::cvtColor(blurred, hsv, cv::COLOR_BGR2HSV);

  cv::Mat mask_ycrcb, mask_hsv1, mask_hsv2, mask_hsv, skin_mask;
  cv::inRange(ycrcb, cv::Scalar(30, 133, 77), cv::Scalar(255, 173, 127), mask_ycrcb);
  cv::inRange(hsv, cv::Scalar(0, 25, 40), cv::Scalar(24, 225, 255), mask_hsv1);
  cv::inRange(hsv, cv::Scalar(160, 25, 40), cv::Scalar(179, 225, 255), mask_hsv2);
  cv::bitwise_or(mask_hsv1, mask_hsv2, mask_hsv);
  cv::bitwise_and(mask_ycrcb, mask_hsv, skin_mask);

  const cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5));
  cv::morphologyEx(skin_mask, skin_mask, cv::MORPH_OPEN, kernel, cv::Point(-1, -1), 1);
  cv::morphologyEx(skin_mask, skin_mask, cv::MORPH_CLOSE, kernel, cv::Point(-1, -1), 2);

  std::vector<std::vector<cv::Point>> contours;
  cv::findContours(skin_mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
  if (contours.empty()) {
    return det;
  }

  const double frame_area = static_cast<double>(bgr_frame.cols) * bgr_frame.rows;
  const double min_area = config_.min_skin_area_ratio * frame_area;
  const double max_area = config_.max_skin_area_ratio * frame_area;

  int best_idx = -1;
  double best_area = 0.0;
  for (size_t i = 0; i < contours.size(); ++i) {
    const double area = cv::contourArea(contours[i]);
    if (area >= min_area && area <= max_area && area > best_area) {
      best_area = area;
      best_idx = static_cast<int>(i);
    }
  }

  if (best_idx < 0) {
    return det;
  }

  const auto &contour = contours[best_idx];
  det.detected = true;
  det.has_landmarks = false;
  det.contour_px = contour;
  det.bounding_box = cv::boundingRect(contour);
  det.confidence = clampDouble(best_area / std::max(1.0, min_area * 4.0), 0.3, 1.0);

  // Palm center via distance transform inside the filled hand contour (stable against finger jitter)
  cv::Mat contour_mask = cv::Mat::zeros(bgr_frame.size(), CV_8UC1);
  cv::drawContours(contour_mask, contours, best_idx, cv::Scalar(255), cv::FILLED);

  cv::Mat dist_map;
  cv::distanceTransform(contour_mask, dist_map, cv::DIST_L2, 5);
  double max_dist = 0.0;
  cv::Point palm_max_pt;
  cv::minMaxLoc(dist_map, nullptr, &max_dist, nullptr, &palm_max_pt);

  const cv::Moments mom = cv::moments(contour);
  cv::Point2f centroid(
    static_cast<float>(palm_max_pt.x),
    static_cast<float>(palm_max_pt.y));
  if (std::abs(mom.m00) > 1e-5) {
    centroid.x = static_cast<float>(mom.m10 / mom.m00);
    centroid.y = static_cast<float>(mom.m01 / mom.m00);
  }

  // Blend distance-transform palm peak (70%) with contour centroid (30%)
  det.palm_px = cv::Point2f(
    0.70f * static_cast<float>(palm_max_pt.x) + 0.30f * centroid.x,
    0.70f * static_cast<float>(palm_max_pt.y) + 0.30f * centroid.y);

  det.u_norm = clampDouble(det.palm_px.x / std::max(1, bgr_frame.cols), 0.0, 1.0);
  det.v_norm = clampDouble(det.palm_px.y / std::max(1, bgr_frame.rows), 0.0, 1.0);

  // Apparent hand scale from palm inscribed diameter + sqrt(area)
  const double min_dim = static_cast<double>(std::min(bgr_frame.cols, bgr_frame.rows));
  const double palm_diam_norm = (2.0 * max_dist) / std::max(1.0, min_dim);
  const double area_scale_norm = std::sqrt(best_area) / std::max(1.0, min_dim);
  const double apparent_scale = 0.5 * palm_diam_norm + 0.5 * (0.55 * area_scale_norm);
  const double scale_span = std::max(1e-4, config_.scale_max - config_.scale_min);
  det.depth_norm = clampDouble((apparent_scale - config_.scale_min) / scale_span, 0.0, 1.0);

  // Principal axis orientation via contour PCA -> roll around robot +X_base
  double roll_rad = 0.0;
  if (contour.size() >= 5) {
    cv::Mat pts(static_cast<int>(contour.size()), 2, CV_64F);
    for (size_t i = 0; i < contour.size(); ++i) {
      pts.at<double>(static_cast<int>(i), 0) = contour[i].x;
      pts.at<double>(static_cast<int>(i), 1) = contour[i].y;
    }
    cv::PCA pca(pts, cv::Mat(), cv::PCA::DATA_AS_ROW);
    double vx = pca.eigenvectors.at<double>(0, 0);
    double vy = pca.eigenvectors.at<double>(0, 1);
    // Point principal vector upward (negative y in image) so angle is continuous around upright hand
    if (vy > 0.0) {
      vx = -vx;
      vy = -vy;
    }
    // Angle relative to vertical up (0, -1): positive when tilted right
    roll_rad = clampDouble(std::atan2(vx, -vy), -0.9, 0.9);
  }

  const cv::Matx33d R_roll = Quaterniond::fromAxisAngle(cv::Vec3d(1.0, 0.0, 0.0), roll_rad).toRotationMatrix();
  const cv::Matx33d R_neutral = neutralKr16Orientation(config_.neutral_pitch_offset_rad).toRotationMatrix();
  det.orientation = Quaterniond::fromRotationMatrix(R_roll * R_neutral);

  // Convex hull & convexity defects for finger counting / clutch gesture
  std::vector<cv::Point> approx;
  cv::approxPolyDP(contour, approx, 0.005 * cv::arcLength(contour, true), true);
  if (approx.size() < 4) {
    approx = contour;
  }

  std::vector<cv::Point> hull_pts;
  std::vector<int> hull_idx;
  cv::convexHull(approx, hull_pts, false, true);
  cv::convexHull(approx, hull_idx, false, false);

  const double hull_area = cv::contourArea(hull_pts);
  det.solidity = (hull_area > 1e-3) ? clampDouble(best_area / hull_area, 0.0, 1.0) : 1.0;

  int valid_defects = 0;
  if (hull_idx.size() >= 3 && approx.size() >= 4) {
    std::vector<cv::Vec4i> defects;
    try {
      cv::convexityDefects(approx, hull_idx, defects);
    } catch (const cv::Exception &) {
      defects.clear();
    }

    const double min_defect_depth = std::max(10.0, 0.35 * max_dist);
    for (const auto &d : defects) {
      const cv::Point &p_start = approx[d[0]];
      const cv::Point &p_end = approx[d[1]];
      const cv::Point &p_far = approx[d[2]];
      const double depth = static_cast<double>(d[3]) / 256.0;
      if (depth < min_defect_depth) {
        continue;
      }

      const cv::Point2d a = p_start - p_far;
      const cv::Point2d b = p_end - p_far;
      const double na = cv::norm(a);
      const double nb = cv::norm(b);
      if (na < 1e-3 || nb < 1e-3) {
        continue;
      }
      const double cos_ang = clampDouble(a.dot(b) / (na * nb), -1.0, 1.0);
      const double angle_deg = std::acos(cos_ang) * 180.0 / kPi;

      if (angle_deg < 95.0 && p_far.y < det.palm_px.y + 0.85 * max_dist) {
        valid_defects++;
      }
    }
  }

  if (valid_defects > 0) {
    det.finger_count = std::min(5, valid_defects + 1);
  } else {
    const double aspect = static_cast<double>(det.bounding_box.height) /
                          std::max(1, det.bounding_box.width);
    det.finger_count = (aspect > 1.45 && det.solidity < 0.88) ? 1 : 0;
  }

  det.clutch_active = evaluateClutch(
    false, det.pinch_ratio, det.openness_ratio, det.finger_count, det.solidity);

  return det;
}

ConditionedHandOutput HandPoseEstimator::processFrame(const cv::Mat &bgr_frame,
                                                      double timestamp_sec)
{
  RawHandDetection raw;
  if (active_backend_ == "onnx_two_stage") {
    raw = detectOnnxTwoStage(bgr_frame);
  } else if (active_backend_ == "onnx_landmarks") {
    raw = detectOnnxSingleStage(bgr_frame);
  } else {
    raw = detectSkinFallback(bgr_frame);
  }

  return conditioner_.update(raw, timestamp_sec);
}

void HandPoseEstimator::drawOverlay(cv::Mat &bgr_frame,
                                    const ConditionedHandOutput &output,
                                    double fps) const
{
  if (bgr_frame.empty()) {
    return;
  }

  const auto &det = output.detection;
  const cv::Scalar color_active(50, 220, 60);
  const cv::Scalar color_hold(0, 185, 255);
  const cv::Scalar color_lost(40, 60, 235);
  const cv::Scalar status_color =
    output.clutch_active ? color_active : (output.hand_detected ? color_hold : color_lost);

  if (det.detected) {
    if (!det.contour_px.empty()) {
      const std::vector<std::vector<cv::Point>> draw_contours = {det.contour_px};
      cv::drawContours(bgr_frame, draw_contours, 0, status_color, 2);
    }

    if (det.bounding_box.area() > 0) {
      cv::rectangle(bgr_frame, det.bounding_box, status_color, 2);
    }

    if (det.has_landmarks) {
      for (const auto &[a, b] : kHandConnections) {
        const cv::Point pa(
          static_cast<int>(det.landmarks_norm[a].x * bgr_frame.cols),
          static_cast<int>(det.landmarks_norm[a].y * bgr_frame.rows));
        const cv::Point pb(
          static_cast<int>(det.landmarks_norm[b].x * bgr_frame.cols),
          static_cast<int>(det.landmarks_norm[b].y * bgr_frame.rows));
        cv::line(bgr_frame, pa, pb, cv::Scalar(220, 220, 220), 2);
      }
      for (int i = 0; i < 21; ++i) {
        const cv::Point pt(
          static_cast<int>(det.landmarks_norm[i].x * bgr_frame.cols),
          static_cast<int>(det.landmarks_norm[i].y * bgr_frame.rows));
        const cv::Scalar lm_color = (i == 0 || i == 4 || i == 8 || i == 9)
                                      ? cv::Scalar(0, 120, 255)
                                      : cv::Scalar(255, 190, 50);
        cv::circle(bgr_frame, pt, 4, lm_color, cv::FILLED);
      }
    }

    cv::circle(bgr_frame, det.palm_px, 7, status_color, cv::FILLED);
    cv::circle(bgr_frame, det.palm_px, 11, cv::Scalar(255, 255, 255), 2);
  }

  // Semi-transparent HUD banner
  const int banner_h = 84;
  cv::Mat overlay = bgr_frame.clone();
  cv::rectangle(overlay, cv::Rect(0, 0, bgr_frame.cols, banner_h), cv::Scalar(20, 20, 20), cv::FILLED);
  cv::addWeighted(overlay, 0.65, bgr_frame, 0.35, 0.0, bgr_frame);

  std::string status_str = "NO HAND (FROZEN)";
  if (output.clutch_active) {
    status_str = "CLUTCH: ACTIVE";
  } else if (output.hand_detected) {
    status_str = "CLUTCH: HOLD";
  }

  std::ostringstream line1, line2, line3;
  line1 << status_str << " | Backend: " << det.active_backend
        << " | FPS: " << std::fixed << std::setprecision(1) << fps;
  line2 << "Target [m]: x=" << std::fixed << std::setprecision(3) << output.filtered_pose.position[0]
        << " y=" << output.filtered_pose.position[1]
        << " z=" << output.filtered_pose.position[2];
  line3 << "Fingers: " << det.finger_count
        << " | Depth: " << std::fixed << std::setprecision(2) << det.depth_norm;
  if (det.has_landmarks) {
    line3 << " | Pinch: " << std::setprecision(2) << det.pinch_ratio;
  } else {
    line3 << " | Solidity: " << std::setprecision(2) << det.solidity;
  }

  cv::putText(bgr_frame, line1.str(), cv::Point(12, 24), cv::FONT_HERSHEY_SIMPLEX, 0.58, status_color, 2);
  cv::putText(bgr_frame, line2.str(), cv::Point(12, 50), cv::FONT_HERSHEY_SIMPLEX, 0.52, cv::Scalar(240, 240, 240), 1);
  cv::putText(bgr_frame, line3.str(), cv::Point(12, 73), cv::FONT_HERSHEY_SIMPLEX, 0.48, cv::Scalar(195, 210, 225), 1);
}

}  // namespace ecn
