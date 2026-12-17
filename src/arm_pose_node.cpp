#include <ecn_manip/arm_pose_estimator.h>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/bool.hpp>

class ArmPoseNode : public rclcpp::Node
{
public:
  ArmPoseNode()
  : rclcpp::Node("arm_pose_node")
  {
    camera_index_ = declare_parameter<int>("camera_index", 0);
    video_source_ = declare_parameter<std::string>("video_source", "");
    frame_width_ = declare_parameter<int>("frame_width", 640);
    frame_height_ = declare_parameter<int>("frame_height", 480);
    target_fps_ = declare_parameter<double>("fps", 30.0);
    mirror_image_ = declare_parameter<bool>("mirror_image", true);

    const bool req_gui = declare_parameter<bool>("show_gui", true);
    const char *display_env = std::getenv("DISPLAY");
    show_gui_ = req_gui && (display_env != nullptr) && (display_env[0] != '\0');

    ecn::ArmEstimatorConfig cfg;
    cfg.pose_model_path = declare_parameter<std::string>("pose_model_path", "");
    cfg.arm_side = declare_parameter<std::string>("arm_side", "right");
    cfg.clutch_mode = declare_parameter<std::string>("clutch_mode", "always");
    cfg.conf_threshold = declare_parameter<double>("conf_threshold", 0.50);
    cfg.one_euro_min_cutoff = declare_parameter<double>("one_euro_min_cutoff", 1.0);
    cfg.one_euro_beta = declare_parameter<double>("one_euro_beta", 0.35);
    cfg.one_euro_d_cutoff = declare_parameter<double>("one_euro_d_cutoff", 1.0);
    cfg.deadzone_rad = declare_parameter<double>("deadzone_rad", 0.025);
    cfg.jump_threshold_rad = declare_parameter<double>("jump_threshold_rad", 0.35);
    cfg.jump_consistency_rad = declare_parameter<double>("jump_consistency_rad", 0.30);
    cfg.jump_confirm_frames = declare_parameter<int>("jump_confirm_frames", 3);
    cfg.tracking_timeout_ms = declare_parameter<double>("tracking_timeout_ms", 500.0);
    cfg.wrist_pitch_offset_rad = declare_parameter<double>("wrist_pitch_offset_rad", 0.45);

    estimator_.configure(cfg);

    joints_pub_ = create_publisher<sensor_msgs::msg::JointState>("/arm_target_joints", 10);
    clutch_pub_ = create_publisher<std_msgs::msg::Bool>("/arm_clutch", 10);

    openVideoSource();

    start_time_ = steady_clock_.now();
    last_frame_time_ = start_time_;

    const double clamped_fps = std::clamp(target_fps_, 1.0, 60.0);
    const auto period = std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::duration<double>(1.0 / clamped_fps));
    timer_ = create_wall_timer(period, std::bind(&ArmPoseNode::onTimer, this));

    RCLCPP_INFO(
      get_logger(),
      "arm_pose_node started | model_loaded=%s | arm_side=%s | clutch=%s | %.1f FPS",
      estimator_.isModelLoaded() ? "true" : "false",
      cfg.arm_side.c_str(), cfg.clutch_mode.c_str(), clamped_fps);
  }

  ~ArmPoseNode() override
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
      capture_thread_ = std::thread(&ArmPoseNode::captureLoop, this);
    } else {
      RCLCPP_WARN(
        get_logger(),
        "Could not open camera/video source '%s' (index %d).",
        video_source_.c_str(), camera_index_);
    }
  }

  void onTimer()
  {
    const auto now_steady = steady_clock_.now();
    const double t_sec = std::chrono::duration<double>(now_steady - start_time_).count();

    cv::Mat frame;
    {
      std::lock_guard<std::mutex> lock(frame_mutex_);
      if (has_captured_frame_) {
        const double frame_age_ms = std::chrono::duration<double, std::milli>(
          now_steady - last_capture_time_).count();
        if (frame_age_ms < 500.0 && !latest_frame_.empty()) {
          frame = latest_frame_.clone();
        }
      }
    }

    const double dt = std::chrono::duration<double>(now_steady - last_frame_time_).count();
    last_frame_time_ = now_steady;
    if (dt > 1e-4) {
      const double inst_fps = 1.0 / dt;
      fps_ema_ = (fps_ema_ <= 0.0) ? inst_fps : (0.15 * inst_fps + 0.85 * fps_ema_);
    }

    const ecn::ConditionedArmOutput out = estimator_.processFrame(frame, t_sec);

    std_msgs::msg::Bool clutch_msg;
    clutch_msg.data = out.clutch_active;
    clutch_pub_->publish(clutch_msg);

    if (out.valid) {
      sensor_msgs::msg::JointState js;
      js.header.stamp = get_clock()->now();
      js.name = {"joint_a1", "joint_a2", "joint_a3", "joint_a4", "joint_a5", "joint_a6"};
      js.position.assign(out.filtered_joints.begin(), out.filtered_joints.end());
      joints_pub_->publish(js);
    }

    if (show_gui_ && !frame.empty()) {
      estimator_.drawOverlay(frame, out, fps_ema_);
      cv::imshow("KR16 Whole-Arm Pose Control", frame);
      const int key = cv::waitKey(1) & 0xFF;
      if (key == 27 || key == 'q') {
        RCLCPP_INFO(get_logger(), "Quit key pressed in OpenCV window; shutting down.");
        rclcpp::shutdown();
      }
    }
  }

  int camera_index_ = 0;
  std::string video_source_;
  int frame_width_ = 640;
  int frame_height_ = 480;
  double target_fps_ = 30.0;
  bool mirror_image_ = true;
  bool show_gui_ = false;

  cv::VideoCapture cap_;
  std::atomic<bool> capture_running_{false};
  std::thread capture_thread_;
  std::mutex frame_mutex_;
  cv::Mat latest_frame_;
  std::chrono::steady_clock::time_point last_capture_time_;
  bool has_captured_frame_ = false;

  ecn::ArmPoseEstimator estimator_;
  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr joints_pub_;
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
  auto node = std::make_shared<ArmPoseNode>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
