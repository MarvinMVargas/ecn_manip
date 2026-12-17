#include <ecn_manip/hand_pose_estimator.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include <geometry_msgs/msg/pose_stamped.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/bool.hpp>

namespace
{

constexpr double kPi = 3.14159265358979323846;

// Renders a realistic skin-colored synthetic hand frame for headless testing
// without a physical webcam. The frame still runs through the full OpenCV
// HandPoseEstimator pipeline.
cv::Mat renderSyntheticHandFrame(int width,
                                 int height,
                                 double t_sec,
                                 const std::string &pattern)
{
  cv::Mat frame(height, width, CV_8UC3, cv::Scalar(28, 32, 38));

  double u = 0.5;
  double v = 0.5;
  double scale = 1.0;
  double roll_rad = 0.0;
  bool open_hand = true;
  bool visible = true;

  if (pattern == "static") {
    u = 0.5;
    v = 0.5;
    scale = 1.0;
    roll_rad = 0.0;
    open_hand = true;
  } else if (pattern == "step") {
    // Alternates every 3.5 seconds between two fixed positions
    const bool phase = (static_cast<int>(t_sec / 3.5) % 2) == 1;
    u = phase ? 0.72 : 0.28;
    v = phase ? 0.35 : 0.65;
    scale = phase ? 1.15 : 0.85;
    roll_rad = phase ? 0.25 : -0.25;
  } else if (pattern == "circle") {
    const double omega = 0.7;
    u = 0.5 + 0.22 * std::cos(omega * t_sec);
    v = 0.5 + 0.22 * std::sin(omega * t_sec);
    scale = 1.0 + 0.12 * std::sin(0.5 * omega * t_sec);
    roll_rad = 0.25 * std::sin(omega * t_sec);
  } else if (pattern == "figure8") {
    const double omega = 0.65;
    u = 0.5 + 0.24 * std::sin(omega * t_sec);
    v = 0.5 + 0.20 * std::sin(2.0 * omega * t_sec);
    scale = 1.0 + 0.12 * std::cos(omega * t_sec);
    roll_rad = 0.20 * std::cos(omega * t_sec);
  } else if (pattern == "occlusion") {
    // Visible 0..3s, occluded 3..5s, fist hold 5..7s, visible again 7..10s (periodic)
    const double phase = std::fmod(t_sec, 10.0);
    if (phase >= 3.0 && phase < 5.0) {
      visible = false;
    } else if (phase >= 5.0 && phase < 7.0) {
      open_hand = false;
    }
    u = 0.5 + 0.18 * std::sin(0.9 * t_sec);
    v = 0.5;
  } else if (pattern == "limits") {
    // Drives toward image corners & large/small scales to test clamping
    const double omega = 0.8;
    u = 0.5 + 0.42 * std::cos(omega * t_sec);
    v = 0.5 + 0.42 * std::sin(omega * t_sec);
    scale = 1.0 + 0.45 * std::sin(0.5 * omega * t_sec);
  }

  if (!visible) {
    return frame;
  }

  // Skin-tone BGR color inside both YCrCb and HSV skin thresholds
  // BGR(115, 155, 215) -> RGB(215, 155, 115) -> H~12, S~119, V~215, Y~165, Cr~158, Cb~100
  const cv::Scalar skin_bgr(115, 155, 215);

  const cv::Point2f center(static_cast<float>(u * width), static_cast<float>(v * height));
  const float palm_r = static_cast<float>(std::clamp(44.0 * scale, 22.0, 82.0));

  // Draw palm
  cv::circle(frame, center, static_cast<int>(palm_r), skin_bgr, cv::FILLED);

  if (open_hand) {
    // Draw 5 fanned fingers around the upper half of the palm
    const std::array<double, 5> angles = {-1.15, -0.52, -0.05, 0.42, 0.90};
    const std::array<double, 5> lengths = {1.55, 2.05, 2.25, 2.00, 1.65};
    const int finger_thickness = std::max(8, static_cast<int>(palm_r * 0.30f));

    for (size_t i = 0; i < angles.size(); ++i) {
      const double a = angles[i] + roll_rad;
      const cv::Point2f tip(
        center.x + static_cast<float>(palm_r * lengths[i] * std::sin(a)),
        center.y - static_cast<float>(palm_r * lengths[i] * std::cos(a)));
      cv::line(frame, center, tip, skin_bgr, finger_thickness, cv::LINE_AA);
      cv::circle(frame, tip, finger_thickness / 2, skin_bgr, cv::FILLED);
    }
  } else {
    // Closed fist: compact rounded palm with high solidity
    cv::ellipse(
      frame, center,
      cv::Size(static_cast<int>(palm_r * 1.08f), static_cast<int>(palm_r * 0.96f)),
      roll_rad * 180.0 / kPi, 0.0, 360.0, skin_bgr, cv::FILLED);
  }

  return frame;
}

}  // namespace

class HandPoseNode : public rclcpp::Node
{
public:
  HandPoseNode()
  : rclcpp::Node("hand_pose_node")
  {
    // Capture parameters
    camera_index_ = declare_parameter<int>("camera_index", 0);
    video_source_ = declare_parameter<std::string>("video_source", "");
    synthetic_pattern_ = declare_parameter<std::string>("synthetic_pattern", "circle");
    frame_width_ = declare_parameter<int>("frame_width", 640);
    frame_height_ = declare_parameter<int>("frame_height", 480);
    target_fps_ = declare_parameter<double>("fps", 30.0);
    mirror_image_ = declare_parameter<bool>("mirror_image", true);
    frame_id_ = declare_parameter<std::string>("frame_id", "base_link");

    const bool req_gui = declare_parameter<bool>("show_gui", true);
    const char *display_env = std::getenv("DISPLAY");
    show_gui_ = req_gui && (display_env != nullptr) && (display_env[0] != '\0');
    if (req_gui && !show_gui_) {
      RCLCPP_INFO(get_logger(), "DISPLAY is not set; disabling OpenCV debug window.");
    }

    // Vision & conditioning parameters
    ecn::HandEstimatorConfig cfg;
    cfg.backend = declare_parameter<std::string>("backend", "auto");
    cfg.palm_model_path = declare_parameter<std::string>("palm_model_path", "");
    cfg.landmark_model_path = declare_parameter<std::string>("landmark_model_path", "");
    cfg.clutch_gesture = declare_parameter<std::string>("clutch_gesture", "open_hand");
    cfg.pinch_threshold = declare_parameter<double>("pinch_threshold", 0.45);
    cfg.open_hand_ratio = declare_parameter<double>("open_hand_ratio", 1.40);
    cfg.fist_ratio = declare_parameter<double>("fist_ratio", 1.15);
    cfg.palm_score_threshold = declare_parameter<double>("palm_score_threshold", 0.50);
    cfg.landmark_score_threshold = declare_parameter<double>("landmark_score_threshold", 0.50);
    cfg.scale_min = declare_parameter<double>("scale_min", 0.08);
    cfg.scale_max = declare_parameter<double>("scale_max", 0.42);
    cfg.relative_mode = declare_parameter<bool>("relative_mode", true);
    cfg.relative_pos_gain = declare_parameter<double>("relative_pos_gain", 1.8);
    cfg.enable_orientation = declare_parameter<bool>("enable_orientation", true);
    cfg.neutral_pitch_offset_rad = declare_parameter<double>("neutral_pitch_offset_rad", 0.45);
    cfg.workspace.x_min = declare_parameter<double>("x_min", 0.8);
    cfg.workspace.x_max = declare_parameter<double>("x_max", 1.4);
    cfg.workspace.y_min = declare_parameter<double>("y_min", -0.5);
    cfg.workspace.y_max = declare_parameter<double>("y_max", 0.5);
    cfg.workspace.z_min = declare_parameter<double>("z_min", 0.6);
    cfg.workspace.z_max = declare_parameter<double>("z_max", 1.4);
    cfg.ema_alpha = declare_parameter<double>("ema_alpha", 0.25);
    cfg.deadzone_pos = declare_parameter<double>("deadzone_pos", 0.005);
    cfg.deadzone_rot = declare_parameter<double>("deadzone_rot", 0.02);
    cfg.tracking_timeout_ms = declare_parameter<double>("tracking_timeout_ms", 500.0);

    estimator_.configure(cfg);

    target_pub_ = create_publisher<geometry_msgs::msg::PoseStamped>("/hand_target", 10);
    clutch_pub_ = create_publisher<std_msgs::msg::Bool>("/hand_clutch", 10);

    openVideoSource();

    start_time_ = steady_clock_.now();
    last_frame_time_ = start_time_;

    const double clamped_fps = std::clamp(target_fps_, 1.0, 60.0);
    const auto period = std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::duration<double>(1.0 / clamped_fps));
    timer_ = create_wall_timer(period, std::bind(&HandPoseNode::onTimer, this));

    RCLCPP_INFO(
      get_logger(),
      "hand_pose_node started | backend=%s | source=%s | %.1f FPS | workspace=[%.2f..%.2f, %.2f..%.2f, %.2f..%.2f]",
      estimator_.activeBackend().c_str(),
      use_synthetic_ ? ("synthetic:" + synthetic_pattern_).c_str()
                     : (video_source_.empty() ? ("/dev/video" + std::to_string(camera_index_)).c_str()
                                              : video_source_.c_str()),
      clamped_fps,
      cfg.workspace.x_min, cfg.workspace.x_max,
      cfg.workspace.y_min, cfg.workspace.y_max,
      cfg.workspace.z_min, cfg.workspace.z_max);
  }

  ~HandPoseNode() override
  {
    capture_running_.store(false);
    if (capture_thread_.joinable()) {
      capture_thread_.join();
    }
    if (cap_.isOpened()) {
      cap_.release();
    }
    if (show_gui_) {
      cv::destroyAllWindows();
    }
  }

private:
  void captureLoop()
  {
    cv::Mat raw;
    while (capture_running_.load() && rclcpp::ok()) {
      if (!cap_.isOpened()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        continue;
      }

      if (!cap_.read(raw) || raw.empty()) {
        // Loop video files if EOF reached
        if (!video_source_.empty() && video_source_.rfind("/dev/", 0) != 0) {
          cap_.set(cv::CAP_PROP_POS_FRAMES, 0);
          cap_.read(raw);
        } else {
          std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        continue;
      }

      if (raw.cols > frame_width_) {
        const int scaled_h = std::max(1, static_cast<int>(
          std::round(static_cast<double>(raw.rows) * frame_width_ / raw.cols)));
        cv::resize(raw, raw, cv::Size(frame_width_, scaled_h), 0.0, 0.0, cv::INTER_AREA);
      }

      if (mirror_image_) {
        cv::flip(raw, raw, 1);
      }

      {
        std::lock_guard<std::mutex> lock(frame_mutex_);
        latest_frame_ = raw.clone();
        last_capture_time_ = steady_clock_.now();
        has_captured_frame_ = true;
      }
    }
  }

  void openVideoSource()
  {
    if (video_source_ == "synthetic") {
      use_synthetic_ = true;
      return;
    }

    bool opened = false;
    if (!video_source_.empty()) {
      opened = cap_.open(video_source_);
    } else {
      opened = cap_.open(camera_index_, cv::CAP_V4L2);
      if (!opened) {
        opened = cap_.open(camera_index_);
      }
    }

    if (opened) {
      cap_.set(cv::CAP_PROP_BUFFERSIZE, 1);
      cap_.set(cv::CAP_PROP_FRAME_WIDTH, frame_width_);
      cap_.set(cv::CAP_PROP_FRAME_HEIGHT, frame_height_);
      cap_.set(cv::CAP_PROP_FPS, target_fps_);
      RCLCPP_INFO(
        get_logger(),
        "Opened video capture: %.0fx%.0f @ %.1f FPS (threaded capture)",
        cap_.get(cv::CAP_PROP_FRAME_WIDTH),
        cap_.get(cv::CAP_PROP_FRAME_HEIGHT),
        cap_.get(cv::CAP_PROP_FPS));

      capture_running_.store(true);
      capture_thread_ = std::thread(&HandPoseNode::captureLoop, this);
    } else {
      RCLCPP_WARN(
        get_logger(),
        "Could not open camera/video source '%s' (index %d). Publishing clutch=false safely; "
        "set video_source:=synthetic for headless testing without a webcam.",
        video_source_.c_str(), camera_index_);
    }
  }

  void onTimer()
  {
    const auto now_steady = steady_clock_.now();
    const double t_sec = std::chrono::duration<double>(now_steady - start_time_).count();

    cv::Mat frame;
    if (use_synthetic_) {
      frame = renderSyntheticHandFrame(frame_width_, frame_height_, t_sec, synthetic_pattern_);
    } else {
      std::lock_guard<std::mutex> lock(frame_mutex_);
      if (has_captured_frame_) {
        const double frame_age_ms = std::chrono::duration<double, std::milli>(
          now_steady - last_capture_time_).count();
        if (frame_age_ms < 500.0 && !latest_frame_.empty()) {
          frame = latest_frame_.clone();
        }
      }
    }

    // Measure actual capture/processing FPS when a frame is available
    const double dt = std::chrono::duration<double>(now_steady - last_frame_time_).count();
    last_frame_time_ = now_steady;
    if (dt > 1e-4) {
      const double inst_fps = 1.0 / dt;
      fps_ema_ = (fps_ema_ <= 0.0) ? inst_fps : (0.15 * inst_fps + 0.85 * fps_ema_);
    }

    const ecn::ConditionedHandOutput out = estimator_.processFrame(frame, t_sec);

    const rclcpp::Time ros_now = get_clock()->now();

    std_msgs::msg::Bool clutch_msg;
    clutch_msg.data = out.clutch_active;
    clutch_pub_->publish(clutch_msg);

    if (out.valid_pose) {
      geometry_msgs::msg::PoseStamped pose_msg;
      pose_msg.header.stamp = ros_now;
      pose_msg.header.frame_id = frame_id_;
      pose_msg.pose.position.x = out.filtered_pose.position[0];
      pose_msg.pose.position.y = out.filtered_pose.position[1];
      pose_msg.pose.position.z = out.filtered_pose.position[2];
      pose_msg.pose.orientation.x = out.filtered_pose.orientation.x;
      pose_msg.pose.orientation.y = out.filtered_pose.orientation.y;
      pose_msg.pose.orientation.z = out.filtered_pose.orientation.z;
      pose_msg.pose.orientation.w = out.filtered_pose.orientation.w;
      target_pub_->publish(pose_msg);
    }

    if (show_gui_ && !frame.empty()) {
      estimator_.drawOverlay(frame, out, fps_ema_);
      cv::imshow("KR16 Hand Pose Control", frame);
      const int key = cv::waitKey(1) & 0xFF;
      if (key == 27 || key == 'q') {
        RCLCPP_INFO(get_logger(), "Quit key pressed in OpenCV window; shutting down.");
        rclcpp::shutdown();
      }
    }
  }

  int camera_index_ = 0;
  std::string video_source_;
  std::string synthetic_pattern_;
  int frame_width_ = 640;
  int frame_height_ = 480;
  double target_fps_ = 30.0;
  bool mirror_image_ = true;
  bool show_gui_ = false;
  bool use_synthetic_ = false;
  std::string frame_id_;

  cv::VideoCapture cap_;
  std::atomic<bool> capture_running_{false};
  std::thread capture_thread_;
  std::mutex frame_mutex_;
  cv::Mat latest_frame_;
  std::chrono::steady_clock::time_point last_capture_time_;
  bool has_captured_frame_ = false;
  ecn::HandPoseEstimator estimator_;

  rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr target_pub_;
  rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr clutch_pub_;
  rclcpp::TimerBase::SharedPtr timer_;

  std::chrono::steady_clock steady_clock_;
  std::chrono::steady_clock::time_point start_time_;
  std::chrono::steady_clock::time_point last_frame_time_;
  double fps_ema_ = 0.0;
};

int main(int argc, char **argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<HandPoseNode>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
