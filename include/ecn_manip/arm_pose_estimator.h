#ifndef ECN_MANIP_ARM_POSE_ESTIMATOR_H
#define ECN_MANIP_ARM_POSE_ESTIMATOR_H

#include <array>
#include <string>

#include <opencv2/core.hpp>
#include <opencv2/dnn.hpp>

namespace ecn
{

struct ArmEstimatorConfig
{
  std::string pose_model_path;
  std::string arm_side = "right";          // "right" or "left"
  std::string clutch_mode = "always";      // "always" or "other_hand_up"
  double conf_threshold = 0.50;

  // One-Euro jitter filter + deadzone
  double one_euro_min_cutoff = 1.0;        // Low-speed cutoff [Hz] (kills static jitter)
  double one_euro_beta = 0.35;             // Speed-adaptive cutoff slope (reduces lag)
  double one_euro_d_cutoff = 1.0;          // Derivative low-pass cutoff [Hz]
  double deadzone_rad = 0.025;             // Joint-angle deadzone [rad]

  // Multi-frame confirmation for big jumps (outlier rejection)
  double jump_threshold_rad = 0.35;        // Max per-joint delta before requiring confirmation
  double jump_consistency_rad = 0.30;      // Tolerance between consecutive jump frames
  int jump_confirm_frames = 3;             // Consecutive frames required to accept a big jump

  double tracking_timeout_ms = 500.0;
  double wrist_pitch_offset_rad = 0.45;
};

struct RawArmDetection
{
  bool detected = false;
  bool clutch_active = false;
  double confidence = 0.0;

  // Target KR16 joint angles [a1..a6] in radians
  std::array<double, 6> joints{0.0, -0.7, 0.7, 0.0, 0.45, 0.0};

  // Screen-space landmarks [0..32] normalized [0, 1] for visualization
  std::array<cv::Point2f, 33> landmarks_norm{};
  std::array<float, 33> landmark_vis{};
};

struct ConditionedArmOutput
{
  bool valid = false;
  bool person_detected = false;
  bool clutch_active = false;
  bool tracking_timed_out = false;
  bool jump_pending = false;
  bool jump_confirmed = false;
  int pending_jump_count = 0;
  std::array<double, 6> raw_joints{0.0, -0.7, 0.7, 0.0, 0.45, 0.0};
  std::array<double, 6> filtered_joints{0.0, -0.7, 0.7, 0.0, 0.45, 0.0};
  RawArmDetection detection{};
};

class ArmPoseEstimator
{
public:
  explicit ArmPoseEstimator(const ArmEstimatorConfig &config = {});

  bool configure(const ArmEstimatorConfig &config);
  const ArmEstimatorConfig &config() const { return config_; }
  bool isModelLoaded() const { return net_loaded_; }

  ConditionedArmOutput processFrame(const cv::Mat &bgr_frame, double timestamp_sec);

  // Apply One-Euro filter, deadzone, multi-frame jump confirmation, and timeout failsafe
  ConditionedArmOutput updateConditioning(const RawArmDetection &raw, double timestamp_sec);

  // Pure 3D world-landmark -> KR16 joint-angle retargeting (public for unit tests)
  RawArmDetection computeFromPoseLandmarks(
    const std::array<cv::Point3f, 33> &world_landmarks,
    const std::array<cv::Point2f, 33> &screen_landmarks_norm,
    const std::array<float, 33> &visibility,
    double confidence) const;

  // MoveNet 17-keypoint 2D -> KR16 joint-angle retargeting
  RawArmDetection computeFromMoveNetKeypoints(
    const std::array<cv::Point2f, 17> &kpts_norm,
    const std::array<float, 17> &scores) const;

  void drawOverlay(cv::Mat &bgr_frame,
                   const ConditionedArmOutput &output,
                   double fps) const;

private:
  bool tryLoadModel();

  ArmEstimatorConfig config_;
  mutable cv::dnn::Net pose_net_;
  bool net_loaded_ = false;
  bool is_movenet_ = false;

  bool initialized_ = false;
  bool has_ever_detected_ = false;
  double last_detection_time_sec_ = -1.0;
  double last_filter_time_sec_ = -1.0;
  std::array<double, 6> filter_x_{0.0, -0.7, 0.7, 0.0, 0.45, 0.0};
  std::array<double, 6> filter_dx_{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  std::array<double, 6> output_joints_{0.0, -0.7, 0.7, 0.0, 0.45, 0.0};

  int pending_jump_count_ = 0;
  std::array<double, 6> pending_jump_joints_{0.0, -0.7, 0.7, 0.0, 0.45, 0.0};
};

}  // namespace ecn

#endif  // ECN_MANIP_ARM_POSE_ESTIMATOR_H
