#include <ecn_manip/arm_pose_estimator.h>

#include <algorithm>
#include <cmath>
#include <cstring>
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

inline cv::Vec3d safeNormalize(const cv::Vec3d &v, const cv::Vec3d &fallback)
{
  const double n = cv::norm(v);
  if (n < 1e-6 || !std::isfinite(n)) {
    return fallback;
  }
  return v * (1.0 / n);
}

inline double oneEuroAlpha(double cutoff_hz, double dt_sec)
{
  const double tau = 1.0 / (2.0 * kPi * std::max(1e-3, cutoff_hz));
  return 1.0 / (1.0 + tau / std::max(1e-4, dt_sec));
}

inline double maxAbsJointDiff(const std::array<double, 6> &a, const std::array<double, 6> &b)
{
  double m = 0.0;
  for (size_t i = 0; i < 6; ++i) {
    m = std::max(m, std::abs(a[i] - b[i]));
  }
  return m;
}

// BlazePose upper-body + arm skeleton connections for overlay
constexpr std::array<std::pair<int, int>, 13> kPoseConnections = {{
  {11, 12},            // Shoulders
  {11, 23}, {12, 24},  // Torso sides
  {23, 24},            // Hips
  {12, 14}, {14, 16},  // Right arm
  {16, 18}, {16, 20},  // Right hand
  {11, 13}, {13, 15},  // Left arm
  {15, 17}, {15, 19},  // Left hand
  {0, 12}              // Nose -> right shoulder reference
}};

// Convert BGR image into an NHWC float32 tensor [1, 256, 256, 3] in [0, 1] RGB.
cv::Mat makeBlazePoseTensor(const cv::Mat &bgr, int size)
{
  cv::Mat resized;
  cv::resize(bgr, resized, cv::Size(size, size), 0.0, 0.0, cv::INTER_LINEAR);
  cv::Mat rgb;
  cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);
  cv::Mat rgb_f;
  rgb.convertTo(rgb_f, CV_32FC3, 1.0 / 255.0, 0.0);

  const int sizes[4] = {1, size, size, 3};
  cv::Mat tensor(4, sizes, CV_32F);
  std::memcpy(tensor.data, rgb_f.data, static_cast<size_t>(size) * size * 3 * sizeof(float));
  return tensor;
}

}  // namespace

ArmPoseEstimator::ArmPoseEstimator(const ArmEstimatorConfig &config)
  : config_(config)
{
  configure(config);
}

bool ArmPoseEstimator::configure(const ArmEstimatorConfig &config)
{
  config_ = config;
  initialized_ = false;
  has_ever_detected_ = false;
  last_detection_time_sec_ = -1.0;
  last_filter_time_sec_ = -1.0;
  pending_jump_count_ = 0;
  filter_x_ = {0.0, -0.7, 0.7, 0.0, config_.wrist_pitch_offset_rad, 0.0};
  filter_dx_.fill(0.0);
  output_joints_ = filter_x_;
  pending_jump_joints_ = filter_x_;
  return tryLoadModel();
}

bool ArmPoseEstimator::tryLoadModel()
{
  net_loaded_ = false;
  is_movenet_ = false;
  if (config_.pose_model_path.empty() || !std::filesystem::exists(config_.pose_model_path)) {
    std::cerr << "[ArmPoseEstimator] Pose ONNX model not found: "
              << config_.pose_model_path << std::endl;
    return false;
  }

  try {
    pose_net_ = cv::dnn::readNetFromONNX(config_.pose_model_path);
    pose_net_.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
    pose_net_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
    net_loaded_ = !pose_net_.empty();
    is_movenet_ = (config_.pose_model_path.find("movenet") != std::string::npos);
  } catch (const cv::Exception &e) {
    std::cerr << "[ArmPoseEstimator] Failed to load Pose ONNX: " << e.what() << std::endl;
    net_loaded_ = false;
  }
  return net_loaded_;
}

RawArmDetection ArmPoseEstimator::computeFromMoveNetKeypoints(
  const std::array<cv::Point2f, 17> &kpts_norm,
  const std::array<float, 17> &scores) const
{
  RawArmDetection det;
  const bool use_right = (config_.arm_side != "left");
  const int idx_s = use_right ? 6 : 5;
  const int idx_e = use_right ? 8 : 7;
  const int idx_w = use_right ? 10 : 9;
  const int idx_other_s = use_right ? 5 : 6;
  const int idx_other_w = use_right ? 9 : 10;

  const double arm_conf = std::min({scores[idx_s], scores[idx_e], scores[idx_w]});
  if (arm_conf < config_.conf_threshold * 0.6) {
    return det;
  }

  det.detected = true;
  det.confidence = arm_conf;

  // Populate MediaPipe-compatible indices in landmarks_norm for unified overlay drawing
  det.landmarks_norm[0]  = kpts_norm[0];
  det.landmarks_norm[11] = kpts_norm[5];
  det.landmarks_norm[12] = kpts_norm[6];
  det.landmarks_norm[13] = kpts_norm[7];
  det.landmarks_norm[14] = kpts_norm[8];
  det.landmarks_norm[15] = kpts_norm[9];
  det.landmarks_norm[16] = kpts_norm[10];
  det.landmarks_norm[23] = kpts_norm[11];
  det.landmarks_norm[24] = kpts_norm[12];
  det.landmarks_norm[17] = kpts_norm[9];
  det.landmarks_norm[19] = kpts_norm[9];
  det.landmarks_norm[18] = kpts_norm[10];
  det.landmarks_norm[20] = kpts_norm[10];

  const double shoulder_span = std::max<double>(
    0.08, std::hypot(kpts_norm[6].x - kpts_norm[5].x, kpts_norm[6].y - kpts_norm[5].y));

  // Upper arm (shoulder -> elbow) and forearm (elbow -> wrist) in image coords (y down)
  const double dx1 = kpts_norm[idx_e].x - kpts_norm[idx_s].x;
  const double dy1 = kpts_norm[idx_e].y - kpts_norm[idx_s].y;
  const double dx2 = kpts_norm[idx_w].x - kpts_norm[idx_e].x;
  const double dy2 = kpts_norm[idx_w].y - kpts_norm[idx_e].y;

  // Base yaw (q1): horizontal wrist offset relative to shoulder, normalized by shoulder width
  const double reach_x = (kpts_norm[idx_w].x - kpts_norm[idx_s].x) / shoulder_span;
  const double q1 = clampDouble((use_right ? 1.0 : -1.0) * 0.85 * reach_x, -2.0, 2.0);

  // Shoulder pitch (q2): 0=horizontal, negative=UP, positive=DOWN
  const double q2 = clampDouble(-std::atan2(-dy1, std::max(0.02, std::abs(dx1))), -2.2, 0.55);

  // Elbow pitch (q3): forearm world pitch minus q2
  const double pitch_f = -std::atan2(-dy2, std::max(0.02, std::abs(dx2)));
  const double q3 = clampDouble(pitch_f - q2, -2.0, 2.2);

  // Wrist: keep tool level/forward away from q5=0 singularity
  const double q4 = 0.0;
  const double q5 = clampDouble(-(q2 + q3) + config_.wrist_pitch_offset_rad, -2.1, 2.1);
  const double q6 = 0.0;

  det.joints = {q1, q2, q3, q4, q5, q6};

  if (config_.clutch_mode == "other_hand_up") {
    const bool other_raised =
      (scores[idx_other_w] > 0.25f) &&
      (kpts_norm[idx_other_w].y < kpts_norm[idx_other_s].y - 0.05f);
    det.clutch_active = !other_raised;
  } else {
    det.clutch_active = true;
  }

  return det;
}

RawArmDetection ArmPoseEstimator::computeFromPoseLandmarks(
  const std::array<cv::Point3f, 33> &world_landmarks,
  const std::array<cv::Point2f, 33> &screen_landmarks_norm,
  const std::array<float, 33> &visibility,
  double confidence) const
{
  RawArmDetection det;
  det.detected = true;
  det.confidence = confidence;
  det.landmarks_norm = screen_landmarks_norm;
  det.landmark_vis = visibility;

  const bool use_right = (config_.arm_side != "left");
  const int idx_shoulder = use_right ? 12 : 11;
  const int idx_elbow    = use_right ? 14 : 13;
  const int idx_wrist    = use_right ? 16 : 15;
  const int idx_other_shoulder = use_right ? 11 : 12;
  const int idx_other_wrist    = use_right ? 15 : 16;

  // Convert BlazePose world coords (x right, y down, z away) to KR16 base_link (x forward, y left, z up)
  auto toBase = [](const cv::Point3f &p) {
    return cv::Vec3d(-p.z, -p.x, -p.y);
  };

  const cv::Vec3d S = toBase(world_landmarks[idx_shoulder]);
  const cv::Vec3d E = toBase(world_landmarks[idx_elbow]);
  const cv::Vec3d W = toBase(world_landmarks[idx_wrist]);

  const cv::Vec3d u = safeNormalize(E - S, cv::Vec3d(1.0, 0.0, 0.0));  // Upper arm
  const cv::Vec3d f = safeNormalize(W - E, u);                           // Forearm
  const cv::Vec3d reach = W - S;

  // 1. Base yaw (joint_a1): KR16 axis is (0, 0, -1), so q1 > 0 turns right (-Y), q1 < 0 turns left (+Y).
  // Use shoulder->wrist horizontal projection when extended; fall back to upper arm.
  const double horiz_reach = std::hypot(reach[0], reach[1]);
  const cv::Vec3d yaw_vec = (horiz_reach > 0.12) ? reach : u;
  const double horiz_len = std::hypot(yaw_vec[0], yaw_vec[1]);
  double q1 = 0.0;
  if (horiz_len > 0.08) {
    q1 = clampDouble(std::atan2(-yaw_vec[1], yaw_vec[0]), -2.0, 2.0);
  }

  // 2. Shoulder pitch (joint_a2): q2 = 0 is horizontal forward, negative pitches UP, positive pitches DOWN.
  const double q2 = clampDouble(-std::atan2(u[2], std::hypot(u[0], u[1])), -2.3, 0.55);

  // 3. Elbow pitch (joint_a3): world pitch of forearm is (q2 + q3), so q3 = pitch_forearm - q2.
  const double pitch_f = -std::atan2(f[2], std::hypot(f[0], f[1]));
  const double q3 = clampDouble(pitch_f - q2, -2.1, 2.4);

  // 4. Spherical wrist (a4, a5, a6): keep tool pointing smoothly forward and away from q5 = 0 singularity.
  const double q4 = 0.0;
  const double q5 = clampDouble(-(q2 + q3) + config_.wrist_pitch_offset_rad, -2.1, 2.1);
  const double q6 = 0.0;

  det.joints = {q1, q2, q3, q4, q5, q6};

  if (config_.clutch_mode == "other_hand_up") {
    // Raise opposite hand above its shoulder to freeze/clutch; lower it to track
    const bool other_hand_raised =
      screen_landmarks_norm[idx_other_wrist].y < (screen_landmarks_norm[idx_other_shoulder].y - 0.05f);
    det.clutch_active = !other_hand_raised;
  } else {
    det.clutch_active = true;
  }

  return det;
}

ConditionedArmOutput ArmPoseEstimator::processFrame(const cv::Mat &bgr_frame,
                                                    double timestamp_sec)
{
  ConditionedArmOutput out;
  const double timeout_sec = std::max(0.05, config_.tracking_timeout_ms * 1e-3);

  RawArmDetection raw;
  if (net_loaded_ && !bgr_frame.empty()) {
    // Letterbox-pad frame to square 256x256 for BlazePose
    const int w = bgr_frame.cols;
    const int h = bgr_frame.rows;
    const int max_dim = std::max(w, h);
    const int pad_x = (max_dim - w) / 2;
    const int pad_y = (max_dim - h) / 2;

    cv::Mat padded;
    cv::copyMakeBorder(
      bgr_frame, padded, pad_y, max_dim - h - pad_y, pad_x, max_dim - w - pad_x,
      cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));

    if (is_movenet_) {
      constexpr int kMnSize = 192;
      constexpr int kGrid = 48;
      cv::Mat blob = cv::dnn::blobFromImage(
        padded, 1.0 / 127.5, cv::Size(kMnSize, kMnSize),
        cv::Scalar(127.5, 127.5, 127.5), true, false);
      std::vector<cv::Mat> outputs;
      const std::vector<std::string> out_names = pose_net_.getUnconnectedOutLayersNames();
      try {
        pose_net_.setInput(blob);
        pose_net_.forward(outputs, out_names);
      } catch (const cv::Exception &e) {
        std::cerr << "[ArmPoseEstimator] MoveNet forward failed: " << e.what() << std::endl;
        outputs.clear();
      }

      const cv::Mat *heatmap = nullptr;
      const cv::Mat *offsets = nullptr;
      for (size_t i = 0; i < outputs.size(); ++i) {
        const std::string name = (i < out_names.size()) ? out_names[i] : "";
        if (outputs[i].total() == 17 * kGrid * kGrid) {
          heatmap = &outputs[i];
        } else if (name.find("kpt_offset") != std::string::npos) {
          offsets = &outputs[i];
        }
      }

      if (heatmap != nullptr) {
        const float *hm = heatmap->ptr<float>();
        const float *off = (offsets != nullptr) ? offsets->ptr<float>() : nullptr;
        std::array<cv::Point2f, 17> kpts{};
        std::array<float, 17> kscores{};

        for (int k = 0; k < 17; ++k) {
          int best_gy = 0, best_gx = 0;
          float best_val = -1.0f;
          const float *hm_k = hm + k * kGrid * kGrid;
          for (int gy = 0; gy < kGrid; ++gy) {
            for (int gx = 0; gx < kGrid; ++gx) {
              const float v = hm_k[gy * kGrid + gx];
              if (v > best_val) {
                best_val = v;
                best_gy = gy;
                best_gx = gx;
              }
            }
          }
          float dy = 0.0f, dx = 0.0f;
          if (off != nullptr) {
            const int o_idx = (best_gy * kGrid + best_gx) * 34 + 2 * k;
            dy = clampDouble(off[o_idx], -1.5, 1.5);
            dx = clampDouble(off[o_idx + 1], -1.5, 1.5);
          }
          const double x_sq = (static_cast<double>(best_gx) + 0.5 + dx) / kGrid * max_dim;
          const double y_sq = (static_cast<double>(best_gy) + 0.5 + dy) / kGrid * max_dim;
          kpts[k] = cv::Point2f(
            static_cast<float>((x_sq - pad_x) / std::max(1, w)),
            static_cast<float>((y_sq - pad_y) / std::max(1, h)));
          kscores[k] = best_val;
        }
        raw = computeFromMoveNetKeypoints(kpts, kscores);
      }
    } else {
      constexpr int kInputSize = 256;
      cv::Mat blob = makeBlazePoseTensor(padded, kInputSize);
    std::vector<cv::Mat> outputs;
    const std::vector<std::string> out_names = pose_net_.getUnconnectedOutLayersNames();

    try {
      pose_net_.setInput(blob);
      pose_net_.forward(outputs, out_names);
    } catch (const cv::Exception &e) {
      std::cerr << "[ArmPoseEstimator] BlazePose forward failed: " << e.what() << std::endl;
      outputs.clear();
    }

    const cv::Mat *lm_screen = nullptr;
    const cv::Mat *lm_world = nullptr;
    double conf = 0.0;

    for (size_t i = 0; i < outputs.size(); ++i) {
      const std::string name = (i < out_names.size()) ? out_names[i] : "";
      if (name == "Identity" || (outputs[i].total() == 195 && lm_screen == nullptr)) {
        lm_screen = &outputs[i];
      } else if (name == "Identity_4" || (outputs[i].total() == 117 && lm_world == nullptr)) {
        lm_world = &outputs[i];
      } else if (name == "Identity_1" || outputs[i].total() == 1) {
        conf = static_cast<double>(outputs[i].ptr<float>()[0]);
      }
    }

    if (lm_screen != nullptr && lm_world != nullptr && conf >= config_.conf_threshold) {
      const float *s_ptr = lm_screen->ptr<float>();
      const float *w_ptr = lm_world->ptr<float>();

      std::array<cv::Point2f, 33> screen_norm{};
      std::array<float, 33> vis{};
      std::array<cv::Point3f, 33> world{};

      for (int i = 0; i < 33; ++i) {
        const double px_sq = static_cast<double>(s_ptr[5 * i + 0]) / kInputSize * max_dim;
        const double py_sq = static_cast<double>(s_ptr[5 * i + 1]) / kInputSize * max_dim;
        screen_norm[i] = cv::Point2f(
          static_cast<float>((px_sq - pad_x) / std::max(1, w)),
          static_cast<float>((py_sq - pad_y) / std::max(1, h)));
        const double v_logit = static_cast<double>(s_ptr[5 * i + 3]);
        vis[i] = static_cast<float>(1.0 / (1.0 + std::exp(-clampDouble(v_logit, -20.0, 20.0))));

        world[i] = cv::Point3f(w_ptr[3 * i + 0], w_ptr[3 * i + 1], w_ptr[3 * i + 2]);
      }

      raw = computeFromPoseLandmarks(world, screen_norm, vis, conf);
    }
    }
  }

  return updateConditioning(raw, timestamp_sec);
}

ConditionedArmOutput ArmPoseEstimator::updateConditioning(const RawArmDetection &raw,
                                                          double timestamp_sec)
{
  ConditionedArmOutput out;
  const double timeout_sec = std::max(0.05, config_.tracking_timeout_ms * 1e-3);
  out.detection = raw;

  if (raw.detected) {
    last_detection_time_sec_ = timestamp_sec;
    has_ever_detected_ = true;
    out.person_detected = true;
    out.valid = true;
    out.raw_joints = raw.joints;
    out.tracking_timed_out = false;

    if (!initialized_) {
      filter_x_ = raw.joints;
      filter_dx_.fill(0.0);
      output_joints_ = raw.joints;
      last_filter_time_sec_ = timestamp_sec;
      pending_jump_count_ = 0;
      initialized_ = true;
    } else {
      const double jump_dist = maxAbsJointDiff(raw.joints, output_joints_);
      const int req_frames = std::max(1, config_.jump_confirm_frames);

      if (jump_dist > config_.jump_threshold_rad && req_frames > 1) {
        // Big jump detected: wait for jump_confirm_frames consistent detections
        if (pending_jump_count_ == 0 ||
            maxAbsJointDiff(raw.joints, pending_jump_joints_) > config_.jump_consistency_rad) {
          pending_jump_joints_ = raw.joints;
          pending_jump_count_ = 1;
        } else {
          pending_jump_joints_ = raw.joints;
          pending_jump_count_++;
        }

        if (pending_jump_count_ >= req_frames) {
          // Confirmed real movement: accept new target and reset One-Euro state
          filter_x_ = raw.joints;
          filter_dx_.fill(0.0);
          output_joints_ = raw.joints;
          last_filter_time_sec_ = timestamp_sec;
          pending_jump_count_ = 0;
          out.jump_confirmed = true;
        } else {
          // Still waiting to confirm: hold previous joints steady
          out.jump_pending = true;
          out.pending_jump_count = pending_jump_count_;
        }
      } else {
        // Normal motion (or jump resolved back to normal): cancel any pending spike
        pending_jump_count_ = 0;

        const double dt = (last_filter_time_sec_ >= 0.0)
                            ? clampDouble(timestamp_sec - last_filter_time_sec_, 0.005, 0.5)
                            : 0.033;
        last_filter_time_sec_ = timestamp_sec;

        const double alpha_d = oneEuroAlpha(config_.one_euro_d_cutoff, dt);
        for (size_t i = 0; i < 6; ++i) {
          const double dx_raw = (raw.joints[i] - filter_x_[i]) / dt;
          filter_dx_[i] = alpha_d * dx_raw + (1.0 - alpha_d) * filter_dx_[i];
          const double cutoff =
            config_.one_euro_min_cutoff + config_.one_euro_beta * std::abs(filter_dx_[i]);
          const double alpha_x = oneEuroAlpha(cutoff, dt);
          filter_x_[i] = alpha_x * raw.joints[i] + (1.0 - alpha_x) * filter_x_[i];

          if (std::abs(filter_x_[i] - output_joints_[i]) > config_.deadzone_rad) {
            output_joints_[i] = filter_x_[i];
          }
        }
      }
    }

    out.filtered_joints = output_joints_;
    out.clutch_active = raw.clutch_active;
    return out;
  }

  pending_jump_count_ = 0;
  out.person_detected = false;
  out.valid = has_ever_detected_;
  out.raw_joints = output_joints_;
  out.filtered_joints = output_joints_;

  const bool timed_out = (!has_ever_detected_) ||
    (last_detection_time_sec_ < 0.0) ||
    ((timestamp_sec - last_detection_time_sec_) > timeout_sec);

  out.tracking_timed_out = timed_out;
  out.clutch_active = false;
  if (timed_out) {
    initialized_ = false;
  }
  return out;
}

void ArmPoseEstimator::drawOverlay(cv::Mat &bgr_frame,
                                   const ConditionedArmOutput &output,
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
    output.clutch_active ? color_active : (output.person_detected ? color_hold : color_lost);

  const bool use_right = (config_.arm_side != "left");
  const int s_idx = use_right ? 12 : 11;
  const int e_idx = use_right ? 14 : 13;
  const int w_idx = use_right ? 16 : 15;

  if (det.detected) {
    for (const auto &[a, b] : kPoseConnections) {
      const cv::Point pa(
        static_cast<int>(det.landmarks_norm[a].x * bgr_frame.cols),
        static_cast<int>(det.landmarks_norm[a].y * bgr_frame.rows));
      const cv::Point pb(
        static_cast<int>(det.landmarks_norm[b].x * bgr_frame.cols),
        static_cast<int>(det.landmarks_norm[b].y * bgr_frame.rows));
      const bool is_active_arm =
        (a == s_idx && b == e_idx) || (a == e_idx && b == w_idx);
      cv::line(
        bgr_frame, pa, pb,
        is_active_arm ? status_color : cv::Scalar(180, 180, 180),
        is_active_arm ? 4 : 2, cv::LINE_AA);
    }

    for (int idx : {s_idx, e_idx, w_idx}) {
      const cv::Point pt(
        static_cast<int>(det.landmarks_norm[idx].x * bgr_frame.cols),
        static_cast<int>(det.landmarks_norm[idx].y * bgr_frame.rows));
      cv::circle(bgr_frame, pt, 7, status_color, cv::FILLED);
      cv::circle(bgr_frame, pt, 9, cv::Scalar(255, 255, 255), 2);
    }
  }

  // Semi-transparent HUD banner
  cv::Mat overlay = bgr_frame.clone();
  cv::rectangle(overlay, cv::Rect(0, 0, bgr_frame.cols, 76), cv::Scalar(20, 20, 20), cv::FILLED);
  cv::addWeighted(overlay, 0.65, bgr_frame, 0.35, 0.0, bgr_frame);

  std::string status = "NO PERSON (FROZEN)";
  if (output.jump_pending) {
    status = "VERIFYING JUMP (" + std::to_string(output.pending_jump_count) + "/" +
             std::to_string(config_.jump_confirm_frames) + ")";
  } else if (output.clutch_active) {
    status = "ARM MIRROR: ACTIVE";
  } else if (output.person_detected) {
    status = "ARM MIRROR: HOLD";
  }

  std::ostringstream l1, l2;
  l1 << status << " (" << config_.arm_side << " arm) | "
     << (is_movenet_ ? "MoveNet" : "BlazePose") << " | FPS: "
     << std::fixed << std::setprecision(1) << fps;
  l2 << "KR16 q [deg]: a1=" << std::setprecision(1) << (output.filtered_joints[0] * 180.0 / kPi)
     << "  a2=" << (output.filtered_joints[1] * 180.0 / kPi)
     << "  a3=" << (output.filtered_joints[2] * 180.0 / kPi)
     << "  a5=" << (output.filtered_joints[4] * 180.0 / kPi);

  cv::putText(bgr_frame, l1.str(), cv::Point(12, 26), cv::FONT_HERSHEY_SIMPLEX, 0.56, status_color, 2);
  cv::putText(bgr_frame, l2.str(), cv::Point(12, 56), cv::FONT_HERSHEY_SIMPLEX, 0.50, cv::Scalar(240, 240, 240), 1);
}

}  // namespace ecn
