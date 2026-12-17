#ifndef ECN_MANIP_HAND_POSE_ESTIMATOR_H
#define ECN_MANIP_HAND_POSE_ESTIMATOR_H

#include <array>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/dnn.hpp>

namespace ecn
{

struct WorkspaceBounds
{
  double x_min = 0.8;
  double x_max = 1.4;
  double y_min = -0.5;
  double y_max = 0.5;
  double z_min = 0.6;
  double z_max = 1.4;

  cv::Vec3d clamp(const cv::Vec3d &p) const;
};

struct Quaterniond
{
  double x = 0.0;
  double y = 0.0;
  double z = 0.0;
  double w = 1.0;

  void normalize();
  cv::Matx33d toRotationMatrix() const;
  static Quaterniond fromRotationMatrix(const cv::Matx33d &R);
  static Quaterniond fromAxisAngle(const cv::Vec3d &axis, double angle_rad);
  static Quaterniond slerp(const Quaterniond &a, const Quaterniond &b, double t);
  static double angularDistance(const Quaterniond &a, const Quaterniond &b);
};

struct TargetPose
{
  cv::Vec3d position{1.1, 0.0, 1.0};
  Quaterniond orientation{};
};

struct HandEstimatorConfig
{
  // Detection backend: "auto", "onnx", or "skin"
  std::string backend = "auto";
  std::string palm_model_path;
  std::string landmark_model_path;

  // Clutch gesture mode: "open_hand", "pinch", "fist", "always", "auto"
  std::string clutch_gesture = "open_hand";
  double pinch_threshold = 0.45;
  double open_hand_ratio = 1.40;
  double fist_ratio = 1.15;

  // Detection thresholds
  double palm_score_threshold = 0.50;
  double landmark_score_threshold = 0.50;
  double min_skin_area_ratio = 0.015;
  double max_skin_area_ratio = 0.65;

  // Apparent hand scale mapping to normalized depth [0, 1]
  double scale_min = 0.08;
  double scale_max = 0.42;

  // Clutch-relative ("mouse-indexing") control
  bool relative_mode = true;
  double relative_pos_gain = 1.8;

  // Orientation control
  bool enable_orientation = true;
  double neutral_pitch_offset_rad = 0.45;  // Avoids KR16 wrist singularity (q5 = 0) at neutral pose

  // Coordinate mapping & filtering
  WorkspaceBounds workspace{};
  double ema_alpha = 0.25;
  double deadzone_pos = 0.005;       // meters
  double deadzone_rot = 0.02;        // radians
  double tracking_timeout_ms = 500.0;
};

struct RawHandDetection
{
  bool detected = false;
  bool has_landmarks = false;
  bool clutch_active = false;
  double confidence = 0.0;

  // Normalized image coordinates [0, 1] and apparent scale [0, 1]
  double u_norm = 0.5;
  double v_norm = 0.5;
  double depth_norm = 0.5;

  // Target orientation in robot base_link frame
  Quaterniond orientation{};

  // Diagnostic features
  double pinch_ratio = 1.0;
  double openness_ratio = 0.0;
  int finger_count = 0;
  double solidity = 1.0;
  std::string active_backend = "skin";

  // Visualization metadata in pixel coordinates
  cv::Point2f palm_px{0.0f, 0.0f};
  cv::Rect bounding_box{};
  std::array<cv::Point3f, 21> landmarks_norm{};
  std::vector<cv::Point> contour_px;
};

struct ConditionedHandOutput
{
  bool valid_pose = false;
  bool hand_detected = false;
  bool clutch_active = false;
  bool tracking_timed_out = false;
  TargetPose raw_pose{};
  TargetPose filtered_pose{};
  RawHandDetection detection{};
};

class PoseConditioner
{
public:
  explicit PoseConditioner(const HandEstimatorConfig &config = {});

  void setConfig(const HandEstimatorConfig &config);
  const HandEstimatorConfig &config() const { return config_; }

  void reset();

  TargetPose mapToWorkspace(double u_norm, double v_norm, double depth_norm,
                            const Quaterniond &orientation) const;

  ConditionedHandOutput update(const RawHandDetection &detection, double timestamp_sec);

  Quaterniond neutralOrientation() const;

private:
  HandEstimatorConfig config_;
  bool initialized_ = false;
  bool has_ever_detected_ = false;
  bool prev_clutch_active_ = false;
  double last_detection_time_sec_ = -1.0;
  TargetPose ema_pose_{};
  TargetPose smoothed_hand_{};
  TargetPose hand_anchor_{};
  TargetPose robot_anchor_{};
  TargetPose output_pose_{};
};

class HandPoseEstimator
{
public:
  explicit HandPoseEstimator(const HandEstimatorConfig &config = {});

  bool configure(const HandEstimatorConfig &config);
  const HandEstimatorConfig &config() const { return config_; }
  std::string activeBackend() const { return active_backend_; }
  bool isOnnxActive() const { return active_backend_ == "onnx_two_stage" || active_backend_ == "onnx_landmarks"; }

  // Full frame processing + conditioning + timeout failsafe
  ConditionedHandOutput processFrame(const cv::Mat &bgr_frame, double timestamp_sec);

  // Pure 21-landmark 6-DOF pose & gesture extraction (public for direct testing)
  RawHandDetection computeFromLandmarks(const std::array<cv::Point3f, 21> &landmarks_norm,
                                        double confidence,
                                        const cv::Size &frame_size) const;

  // Lightweight skin segmentation + contour + convexity defects detector
  RawHandDetection detectSkinFallback(const cv::Mat &bgr_frame) const;

  // Draw detection overlays, HUD, and pose status on a frame copy
  void drawOverlay(cv::Mat &bgr_frame,
                   const ConditionedHandOutput &output,
                   double fps) const;

  // Utility: build neutral KR16 tool orientation in base_link
  static Quaterniond neutralKr16Orientation(double pitch_offset_rad = 0.45);

private:
  struct PalmDetection
  {
    cv::Rect2f box;
    std::array<cv::Point2f, 7> keypoints;
    float score = 0.0f;
  };

  void initPalmAnchors();
  bool tryLoadOnnxModels();
  RawHandDetection detectOnnxTwoStage(const cv::Mat &bgr_frame) const;
  RawHandDetection detectOnnxSingleStage(const cv::Mat &bgr_frame) const;
  bool runLandmarkModel(const cv::Mat &crop_bgr,
                        const cv::Mat &inv_affine_2x3,
                        const cv::Size &frame_size,
                        std::array<cv::Point3f, 21> &landmarks_out,
                        double &score_out) const;
  bool evaluateClutch(bool has_landmarks,
                      double pinch_ratio,
                      double openness_ratio,
                      int finger_count,
                      double solidity) const;

  HandEstimatorConfig config_;
  PoseConditioner conditioner_;
  std::string active_backend_ = "skin";

  mutable cv::dnn::Net palm_net_;
  mutable cv::dnn::Net landmark_net_;
  bool palm_net_loaded_ = false;
  bool landmark_net_loaded_ = false;
  std::vector<cv::Point2f> palm_anchors_;
};

}  // namespace ecn

#endif  // ECN_MANIP_HAND_POSE_ESTIMATOR_H
