#include <ecn_manip/hand_pose_estimator.h>
#include <ecn_manip/kr16_dls_controller.h>
#include <ecn_manip/robot_kr16.h>

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

#include <opencv2/imgproc.hpp>

namespace
{

int g_failures = 0;

void expect(bool cond, const std::string &msg)
{
  if (!cond) {
    std::cerr << "[FAIL] " << msg << std::endl;
    ++g_failures;
  } else {
    std::cout << "[PASS] " << msg << std::endl;
  }
}

void testKr16JacobianAndDls()
{
  ecn::RobotKr16 kr16;
  vpColVector q({0.25, -0.7, 0.55, 0.3, 0.6, -0.4});
  const vpMatrix J_analytic = kr16.fJe(q);
  const vpHomogeneousMatrix M0 = kr16.fMe(q);

  // Finite-difference check on fJe
  const double eps = 1e-6;
  double max_err = 0.0;
  for (unsigned int j = 0; j < 6; ++j) {
    vpColVector qp = q;
    vpColVector qm = q;
    qp[j] += eps;
    qm[j] -= eps;
    const vpHomogeneousMatrix Mp = kr16.fMe(qp);
    const vpHomogeneousMatrix Mm = kr16.fMe(qm);

    const vpTranslationVector dp = (Mp.getTranslationVector() - Mm.getTranslationVector()) / (2.0 * eps);
    const vpMatrix dR = (vpMatrix(Mp.getRotationMatrix()) - vpMatrix(Mm.getRotationMatrix())) * vpMatrix(M0.getRotationMatrix().t()) * (1.0 / (2.0 * eps));
    const double wx = dR[2][1];
    const double wy = dR[0][2];
    const double wz = dR[1][0];

    max_err = std::max(max_err, std::abs(J_analytic[0][j] - dp[0]));
    max_err = std::max(max_err, std::abs(J_analytic[1][j] - dp[1]));
    max_err = std::max(max_err, std::abs(J_analytic[2][j] - dp[2]));
    max_err = std::max(max_err, std::abs(J_analytic[3][j] - wx));
    max_err = std::max(max_err, std::abs(J_analytic[4][j] - wy));
    max_err = std::max(max_err, std::abs(J_analytic[5][j] - wz));
  }
  expect(max_err < 1e-4, "KR16 analytic Jacobian fJe matches finite differences (max_err=" + std::to_string(max_err) + ")");

  // Test DLS controller right AT spherical wrist singularity (q5 = 0)
  ecn::Kr16DlsController ctrl;
  vpColVector q_sing({0.1, -0.8, 0.8, 0.2, 0.0, -0.2});
  const vpHomogeneousMatrix M_sing = kr16.fMe(q_sing);
  const vpMatrix J_sing = kr16.fJe(q_sing);

  // Command a target shifted in position and rotated around an axis aligned with singularity
  vpHomogeneousMatrix M_target = M_sing;
  M_target[0][3] = 1.1;
  M_target[1][3] = 0.25;
  M_target[2][3] = 1.05;
  vpRotationMatrix R_delta(vpThetaUVector(0.0, 0.3, 0.3));
  M_target.insert(R_delta * M_sing.getRotationMatrix());

  ecn::Kr16ControlDiagnostics diag;
  const vpColVector qdot = ctrl.computeJointVelocity(
    M_sing, M_target, J_sing, q_sing, kr16.jointMin(), kr16.jointMax(), kr16.vMax(), &diag);

  bool finite_and_bounded = true;
  for (unsigned int i = 0; i < 6; ++i) {
    if (!std::isfinite(qdot[i]) || std::abs(qdot[i]) > kr16.vMax()[i] * 0.85 + 1e-6) {
      finite_and_bounded = false;
    }
  }
  expect(finite_and_bounded, "DLS joint velocities remain finite and within safe vMax at wrist singularity (q5=0)");
  expect(diag.damping_used >= ctrl.config().dls_lambda_max - 1e-6,
         "Adaptive damping ramps to dls_lambda_max at q5=0 (lambda_d=" + std::to_string(diag.damping_used) + ")");

  // Closed-loop convergence test from initial pose to workspace target
  vpColVector q_sim({0.0, -0.9, 0.9, 0.0, 0.5, 0.0});
  vpHomogeneousMatrix M_goal(
    vpTranslationVector(1.15, -0.20, 1.05),
    vpRotationMatrix(vpThetaUVector(0.0, M_PI / 2.0 + 0.45, 0.0)));
  const double dt = 0.01;
  for (int step = 0; step < 300; ++step) {
    const vpHomogeneousMatrix M_c = kr16.fMe(q_sim);
    const vpMatrix J_c = kr16.fJe(q_sim);
    const vpColVector qd = ctrl.computeJointVelocity(
      M_c, M_goal, J_c, q_sim, kr16.jointMin(), kr16.jointMax(), kr16.vMax());
    q_sim += qd * dt;
  }
  const vpHomogeneousMatrix M_final = kr16.fMe(q_sim);
  const double final_pos_err = (M_final.getTranslationVector() - M_goal.getTranslationVector()).frobeniusNorm();
  const double final_rot_err = std::abs(vpPoseVector(M_goal.inverse() * M_final).getThetaUVector().getTheta());
  expect(final_pos_err < 0.005, "Closed-loop DLS controller converges in position (<5mm, err=" + std::to_string(final_pos_err) + "m)");
  expect(final_rot_err < 0.02, "Closed-loop DLS controller converges in orientation (<0.02rad, err=" + std::to_string(final_rot_err) + "rad)");

  // Workspace clamping test
  vpHomogeneousMatrix M_oob(vpTranslationVector(3.5, -2.0, -0.5), vpRotationMatrix());
  const vpHomogeneousMatrix M_clamped = ctrl.clampTargetPose(M_oob);
  expect(std::abs(M_clamped[0][3] - 1.4) < 1e-9 &&
         std::abs(M_clamped[1][3] - (-0.5)) < 1e-9 &&
         std::abs(M_clamped[2][3] - 0.6) < 1e-9,
         "Workspace bounding box clamps out-of-bounds targets cleanly");
}

void testHandLandmarksAndConditioner()
{
  ecn::HandEstimatorConfig cfg;
  cfg.backend = "skin";
  cfg.clutch_gesture = "pinch";
  cfg.relative_mode = false;
  cfg.ema_alpha = 0.25;
  cfg.deadzone_pos = 0.005;
  cfg.tracking_timeout_ms = 250.0;

  ecn::HandPoseEstimator est(cfg);

  // Build synthetic 21 landmarks for an upright hand facing the camera
  std::array<cv::Point3f, 21> lm{};
  lm[0]  = {0.50f, 0.70f, 0.0f};  // wrist
  lm[5]  = {0.42f, 0.50f, 0.0f};  // index MCP
  lm[9]  = {0.50f, 0.50f, 0.0f};  // middle MCP (scale = 0.20)
  lm[13] = {0.56f, 0.52f, 0.0f};  // ring MCP
  lm[17] = {0.62f, 0.55f, 0.0f};  // pinky MCP
  lm[3]  = {0.36f, 0.56f, 0.0f};
  lm[4]  = {0.42f, 0.36f, 0.0f};  // thumb tip
  lm[6]  = {0.42f, 0.42f, 0.0f};
  lm[8]  = {0.43f, 0.35f, 0.0f};  // index tip very close to thumb tip -> pinch!
  lm[10] = {0.50f, 0.40f, 0.0f};
  lm[12] = {0.50f, 0.30f, 0.0f};
  lm[14] = {0.56f, 0.42f, 0.0f};
  lm[16] = {0.56f, 0.33f, 0.0f};
  lm[18] = {0.62f, 0.46f, 0.0f};
  lm[20] = {0.62f, 0.38f, 0.0f};

  const ecn::RawHandDetection det_pinch = est.computeFromLandmarks(lm, 0.95, cv::Size(640, 480));
  expect(det_pinch.detected && det_pinch.has_landmarks, "21-landmark pose extraction reports valid detection");
  expect(det_pinch.clutch_active, "Pinch gesture activates clutch (pinch_ratio=" + std::to_string(det_pinch.pinch_ratio) + ")");

  const cv::Matx33d R = det_pinch.orientation.toRotationMatrix();
  const cv::Matx33d I_err = R.t() * R - cv::Matx33d::eye();
  expect(cv::norm(I_err) < 1e-6 && std::abs(cv::determinant(R) - 1.0) < 1e-6,
         "Hand orientation forms a valid right-handed orthonormal SO(3) matrix");

  // Spread thumb and index apart -> pinch releases
  lm[4] = {0.28f, 0.52f, 0.0f};
  const ecn::RawHandDetection det_open = est.computeFromLandmarks(lm, 0.95, cv::Size(640, 480));
  expect(!det_open.clutch_active, "Releasing pinch deactivates clutch (pinch_ratio=" + std::to_string(det_open.pinch_ratio) + ")");

  // Test EMA smoothing, deadzone, and timeout failsafe
  ecn::PoseConditioner cond(cfg);
  const auto o1 = cond.update(det_pinch, 1.00);
  expect(o1.clutch_active && o1.valid_pose, "Conditioner passes active clutch on fresh detection");

  // Tiny jitter below deadzone should NOT move output_pose
  ecn::RawHandDetection det_jitter = det_pinch;
  det_jitter.u_norm += 0.001;
  const auto o2 = cond.update(det_jitter, 1.03);
  expect(cv::norm(o2.filtered_pose.position - o1.filtered_pose.position) < 1e-9,
         "Deadzone suppresses micro-jitter during static hold");

  // Large step should be smoothed by EMA (not jump instantaneously to raw target)
  ecn::RawHandDetection det_step = det_pinch;
  det_step.u_norm = 0.85;
  const auto o3 = cond.update(det_step, 1.06);
  const double dist_raw = cv::norm(o3.raw_pose.position - o1.filtered_pose.position);
  const double dist_filt = cv::norm(o3.filtered_pose.position - o1.filtered_pose.position);
  expect(dist_filt > 0.0 && dist_filt < 0.5 * dist_raw,
         "EMA filter smoothly attenuates step jumps");

  // Loss of tracking for > 250 ms triggers failsafe timeout & clutch=false
  ecn::RawHandDetection det_empty;
  det_empty.detected = false;
  const auto o_lost = cond.update(det_empty, 1.40);
  expect(!o_lost.clutch_active && o_lost.tracking_timed_out,
         "Timeout failsafe forces clutch=false after >250ms loss of tracking");

  // Test clutch-relative ("mouse-indexing") mode
  ecn::HandEstimatorConfig rel_cfg = cfg;
  rel_cfg.relative_mode = true;
  rel_cfg.relative_pos_gain = 2.0;
  rel_cfg.ema_alpha = 1.0;
  rel_cfg.deadzone_pos = 0.0;
  ecn::PoseConditioner rel_cond(rel_cfg);

  ecn::RawHandDetection rel_det = det_pinch;
  rel_det.u_norm = 0.5;
  rel_det.v_norm = 0.5;
  rel_det.depth_norm = 0.5;
  rel_det.clutch_active = true;
  const auto r1 = rel_cond.update(rel_det, 2.00);
  expect(std::abs(r1.filtered_pose.position[1] - 0.0) < 1e-6,
         "Relative mode anchors at current robot pose with zero jump on engage");

  // Move hand right (u: 0.5 -> 0.6 => raw dy = -0.1m), expect 2.0x gain => -0.2m
  rel_det.u_norm = 0.6;
  const auto r2 = rel_cond.update(rel_det, 2.05);
  expect(std::abs(r2.filtered_pose.position[1] - (-0.2)) < 1e-6,
         "Relative mode scales displacement by relative_pos_gain");

  // Disengage clutch and recenter hand -> robot pose holds at -0.2m
  rel_det.clutch_active = false;
  rel_det.u_norm = 0.4;
  const auto r3 = rel_cond.update(rel_det, 2.10);
  expect(std::abs(r3.filtered_pose.position[1] - (-0.2)) < 1e-6,
         "Relative mode holds robot pose while hand recenters with clutch off");

  // Re-engage clutch and move right again (0.4 -> 0.5 => raw dy = -0.1m * 2.0 = -0.2m -> total -0.4m)
  rel_det.clutch_active = true;
  rel_cond.update(rel_det, 2.15);
  rel_det.u_norm = 0.5;
  const auto r4 = rel_cond.update(rel_det, 2.20);
  expect(std::abs(r4.filtered_pose.position[1] - (-0.4)) < 1e-6,
         "Relative mode indexes cumulatively from held pose on re-engage");
}

void testSkinFallbackDetection()
{
  ecn::HandEstimatorConfig cfg;
  cfg.backend = "skin";
  cfg.clutch_gesture = "open_hand";
  ecn::HandPoseEstimator est(cfg);

  // Render an open hand in skin color on a dark background
  cv::Mat frame(480, 640, CV_8UC3, cv::Scalar(25, 30, 35));
  const cv::Scalar skin(115, 155, 215);
  const cv::Point center(320, 260);
  cv::circle(frame, center, 44, skin, cv::FILLED);
  const std::array<double, 5> angles = {-1.15, -0.52, -0.05, 0.42, 0.90};
  const std::array<double, 5> lengths = {1.55, 2.05, 2.25, 2.00, 1.65};
  for (size_t i = 0; i < angles.size(); ++i) {
    cv::Point tip(
      center.x + static_cast<int>(44.0 * lengths[i] * std::sin(angles[i])),
      center.y - static_cast<int>(44.0 * lengths[i] * std::cos(angles[i])));
    cv::line(frame, center, tip, skin, 13, cv::LINE_AA);
    cv::circle(frame, tip, 7, skin, cv::FILLED);
  }

  const auto out_open = est.processFrame(frame, 0.1);
  expect(out_open.hand_detected, "Skin fallback detects synthetic open hand");
  expect(out_open.clutch_active, "Skin fallback recognizes open hand clutch (fingers=" +
         std::to_string(out_open.detection.finger_count) + ", solidity=" +
         std::to_string(out_open.detection.solidity) + ")");
  expect(std::abs(out_open.detection.u_norm - 0.5) < 0.08,
         "Skin fallback localizes palm center accurately (u=" + std::to_string(out_open.detection.u_norm) + ")");

  // Render a closed fist (compact circle)
  cv::Mat fist_frame(480, 640, CV_8UC3, cv::Scalar(25, 30, 35));
  cv::circle(fist_frame, center, 50, skin, cv::FILLED);
  const auto out_fist = est.processFrame(fist_frame, 0.2);
  expect(out_fist.hand_detected && !out_fist.clutch_active,
         "Skin fallback disengages clutch on closed fist (fingers=" +
         std::to_string(out_fist.detection.finger_count) + ", solidity=" +
         std::to_string(out_fist.detection.solidity) + ")");

  // Blank frame after >500ms triggers failsafe freeze
  cv::Mat blank(480, 640, CV_8UC3, cv::Scalar(25, 30, 35));
  const auto out_blank = est.processFrame(blank, 0.8);
  expect(!out_blank.hand_detected && !out_blank.clutch_active && out_blank.tracking_timed_out,
         "Skin fallback triggers timeout failsafe on occluded/blank frame");
}

}  // namespace

int main()
{
  testKr16JacobianAndDls();
  testHandLandmarksAndConditioner();
  testSkinFallbackDetection();

  if (g_failures == 0) {
    std::cout << "\nALL HAND-CONTROL UNIT TESTS PASSED!" << std::endl;
    return 0;
  }
  std::cerr << "\nUNIT TESTS FAILED: " << g_failures << " failure(s)." << std::endl;
  return 1;
}
