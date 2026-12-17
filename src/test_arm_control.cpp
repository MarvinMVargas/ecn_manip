#include <ecn_manip/arm_pose_estimator.h>
#include <ecn_manip/quintic_trajectory.h>

#include <cmath>
#include <iostream>
#include <string>

namespace
{

constexpr double kPi = 3.14159265358979323846;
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

void testArmJointMirroring()
{
  ecn::ArmEstimatorConfig cfg;
  cfg.arm_side = "right";
  cfg.clutch_mode = "other_hand_up";
  ecn::ArmPoseEstimator est(cfg);

  std::array<cv::Point3f, 33> world{};
  std::array<cv::Point2f, 33> screen{};
  std::array<float, 33> vis{};
  vis.fill(0.99f);

  // Other hand lowered -> active
  screen[11] = {0.35f, 0.45f};
  screen[15] = {0.30f, 0.75f};

  // Case 1: Arm pointing straight horizontally forward toward camera (-z_cam)
  // BlazePose world: x right, y down, z away from camera
  world[12] = {0.20f, 0.0f, 0.0f};   // right shoulder
  world[14] = {0.20f, 0.0f, -0.30f}; // right elbow forward
  world[16] = {0.20f, 0.0f, -0.60f}; // right wrist forward
  const auto d1 = est.computeFromPoseLandmarks(world, screen, vis, 0.95);
  expect(d1.detected && d1.clutch_active, "Detects pose and activates when other hand is down");
  expect(std::abs(d1.joints[0]) < 1e-3 && std::abs(d1.joints[1]) < 1e-3 && std::abs(d1.joints[2]) < 1e-3,
         "Straight forward horizontal arm maps to a1=0, a2=0, a3=0");

  // Case 2: Upper arm raised 45 deg up, forearm bent 90 deg up (straight up)
  world[14] = {0.20f, -0.212f, -0.212f}; // 45 deg up
  world[16] = {0.20f, -0.512f, -0.212f}; // forearm straight up (+90 deg relative to horizontal)
  const auto d2 = est.computeFromPoseLandmarks(world, screen, vis, 0.95);
  expect(std::abs(d2.joints[1] - (-kPi / 4.0)) < 0.05 &&
         std::abs(d2.joints[2] - (-kPi / 4.0)) < 0.05,
         "Raised upper arm + vertical forearm maps to a2=-45deg, a3=-45deg");

  // Case 3: Arm pointing 45 deg to the right (+x_cam)
  world[14] = {0.412f, 0.0f, -0.212f};
  world[16] = {0.624f, 0.0f, -0.424f};
  const auto d3 = est.computeFromPoseLandmarks(world, screen, vis, 0.95);
  expect(std::abs(d3.joints[0] - (kPi / 4.0)) < 0.05,
         "Arm pointing 45deg right maps to a1=+45deg");

  // Case 4: Raise other hand -> clutch holds (clutch_active == false)
  screen[15] = {0.30f, 0.25f};
  const auto d4 = est.computeFromPoseLandmarks(world, screen, vis, 0.95);
  expect(!d4.clutch_active, "Raising opposite hand disengages arm mirror (clutch hold)");
}

void testFilterJumpGateAndQuintic()
{
  ecn::ArmEstimatorConfig cfg;
  cfg.one_euro_min_cutoff = 1.0;
  cfg.one_euro_beta = 0.35;
  cfg.deadzone_rad = 0.025;
  cfg.jump_threshold_rad = 0.35;
  cfg.jump_confirm_frames = 3;
  ecn::ArmPoseEstimator est(cfg);

  ecn::RawArmDetection base;
  base.detected = true;
  base.clutch_active = true;
  base.joints = {0.0, -0.5, 0.5, 0.0, 0.45, 0.0};

  // Initialize
  const auto o0 = est.updateConditioning(base, 0.0);
  expect(o0.valid && std::abs(o0.filtered_joints[0]) < 1e-6, "Conditioner initializes cleanly");

  // 1. Minor jitter (< deadzone) is suppressed by One-Euro + deadzone
  ecn::RawArmDetection jitter = base;
  jitter.joints[0] = 0.015;
  const auto o1 = est.updateConditioning(jitter, 0.05);
  expect(std::abs(o1.filtered_joints[0]) < 1e-6, "One-Euro + deadzone suppresses minor pose jitter");

  // 2. Single-frame big spike (e.g. 0.9 rad glitch) is rejected after snapping back
  ecn::RawArmDetection spike = base;
  spike.joints[0] = 0.90;
  const auto o_sp1 = est.updateConditioning(spike, 0.10);
  expect(o_sp1.jump_pending && std::abs(o_sp1.filtered_joints[0]) < 1e-6,
         "Single-frame big jump is held as pending (not applied immediately)");

  const auto o_back = est.updateConditioning(base, 0.15);
  expect(!o_back.jump_pending && std::abs(o_back.filtered_joints[0]) < 1e-6,
         "Glitch spike returning to normal is discarded with zero twitch");

  // 3. Sustained 3-frame big jump is confirmed on the 3rd consecutive consistent frame
  const auto j1 = est.updateConditioning(spike, 0.20);
  const auto j2 = est.updateConditioning(spike, 0.25);
  const auto j3 = est.updateConditioning(spike, 0.30);
  expect(j1.jump_pending && j2.jump_pending && j3.jump_confirmed &&
         std::abs(j3.filtered_joints[0] - 0.90) < 1e-6,
         "Big jump is confirmed only after 3 consecutive consistent frames");

  // 4. 5th-degree (quintic) polynomial trajectory boundary & smoothness check
  ecn::QuinticJointTrajectory traj;
  vpColVector q0({0.0, -0.5, 0.5, 0.0, 0.45, 0.0});
  vpColVector qf({0.9, -0.9, 0.9, 0.0, 0.45, 0.0});
  vpColVector vmax({2.0, 2.0, 2.0, 4.0, 4.0, 6.0});
  vpColVector amax({1.0, 1.0, 1.0, 2.0, 2.0, 3.0});
  traj.start(q0, qf, vmax, amax, 1.0, 0.4, 3.0);

  vpColVector qd_start, q_start, q_mid, qd_mid, q_end, qd_end;
  traj.sample(1.0, q_start, qd_start);
  traj.sample(1.0 + 0.5 * traj.duration(), q_mid, qd_mid);
  traj.sample(1.0 + traj.duration(), q_end, qd_end);

  expect(qd_start.frobeniusNorm() < 1e-9 && (q_start - q0).frobeniusNorm() < 1e-9,
         "Quintic trajectory starts at q0 with zero velocity");
  expect((q_mid - 0.5 * (q0 + qf)).frobeniusNorm() < 1e-6 && qd_mid[0] > 0.0,
         "Quintic trajectory passes smoothly through midpoint at peak speed");
  expect(qd_end.frobeniusNorm() < 1e-9 && (q_end - qf).frobeniusNorm() < 1e-9,
         "Quintic trajectory reaches qf with zero velocity");
}

}  // namespace

int main()
{
  testArmJointMirroring();
  testFilterJumpGateAndQuintic();
  if (g_failures == 0) {
    std::cout << "\nALL ARM-CONTROL UNIT TESTS PASSED!" << std::endl;
    return 0;
  }
  std::cerr << "\nARM-CONTROL TESTS FAILED: " << g_failures << std::endl;
  return 1;
}
