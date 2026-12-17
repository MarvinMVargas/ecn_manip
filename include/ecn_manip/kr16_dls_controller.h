#ifndef ECN_MANIP_KR16_DLS_CONTROLLER_H
#define ECN_MANIP_KR16_DLS_CONTROLLER_H

#include <algorithm>
#include <cmath>
#include <limits>

#include <visp/vpColVector.h>
#include <visp/vpHomogeneousMatrix.h>
#include <visp/vpMatrix.h>
#include <visp/vpPoseVector.h>
#include <visp/vpQuaternionVector.h>
#include <visp/vpRotationMatrix.h>
#include <visp/vpTranslationVector.h>

namespace ecn
{

struct Kr16WorkspaceBox
{
  double x_min = 0.8;
  double x_max = 1.4;
  double y_min = -0.5;
  double y_max = 0.5;
  double z_min = 0.6;
  double z_max = 1.4;
};

struct Kr16ControlConfig
{
  Kr16WorkspaceBox workspace{};
  double lambda_lin = 2.5;
  double lambda_rot = 2.0;
  double max_linear_vel = 0.65;        // m/s
  double max_angular_vel = 1.5;        // rad/s
  double dls_lambda_min = 0.02;        // baseline Levenberg-Marquardt damping
  double dls_lambda_max = 0.20;        // peak damping near singularities
  double manipulability_thresh = 0.08; // sigma_min threshold to ramp up damping
  double wrist_singularity_thresh = 0.18;  // |q5| threshold [rad] around theta_5 = 0
  double joint_limit_margin = 0.08;    // soft braking margin [rad]
  double velocity_scale = 0.85;        // safety scale factor on URDF vMax
  double command_timeout_ms = 500.0;   // freeze robot if vision stream drops
  bool enable_orientation = true;
};

struct Kr16ControlDiagnostics
{
  double pos_error_norm = 0.0;
  double rot_error_rad = 0.0;
  double sigma_min = 0.0;
  double damping_used = 0.0;
  double max_vel_ratio = 0.0;
};

class Kr16DlsController
{
public:
  explicit Kr16DlsController(const Kr16ControlConfig &cfg = {})
  : cfg_(cfg)
  {}

  void setConfig(const Kr16ControlConfig &cfg) { cfg_ = cfg; }
  const Kr16ControlConfig &config() const { return cfg_; }

  vpHomogeneousMatrix clampTargetPose(const vpHomogeneousMatrix &M_raw) const
  {
    vpTranslationVector t = M_raw.getTranslationVector();
    t[0] = std::clamp(t[0], cfg_.workspace.x_min, cfg_.workspace.x_max);
    t[1] = std::clamp(t[1], cfg_.workspace.y_min, cfg_.workspace.y_max);
    t[2] = std::clamp(t[2], cfg_.workspace.z_min, cfg_.workspace.z_max);

    vpQuaternionVector q;
    M_raw.extract(q);
    const double qn = std::sqrt(q.x() * q.x() + q.y() * q.y() + q.z() * q.z() + q.w() * q.w());
    if (qn > 1e-9 && std::isfinite(qn)) {
      q.set(q.x() / qn, q.y() / qn, q.z() / qn, q.w() / qn);
    } else {
      q.set(0.0, 0.0, 0.0, 1.0);
    }

    return vpHomogeneousMatrix(t, q);
  }

  vpColVector computeCartesianVelocity(const vpHomogeneousMatrix &M_curr,
                                       const vpHomogeneousMatrix &M_target,
                                       Kr16ControlDiagnostics *diag = nullptr) const
  {
    const vpHomogeneousMatrix Me = M_target.inverse() * M_curr;
    const vpPoseVector pe(Me);
    const vpTranslationVector te = pe.getTranslationVector();
    const vpThetaUVector tue = pe.getThetaUVector();

    vpColVector v_lin = -cfg_.lambda_lin * vpColVector(M_target.getRotationMatrix() * te);
    vpColVector w(3, 0.0);
    if (cfg_.enable_orientation) {
      w = -cfg_.lambda_rot * (M_curr.getRotationMatrix() * static_cast<vpColVector>(tue));
    }

    // Clamp Cartesian velocity magnitudes smoothly
    const double v_norm = v_lin.frobeniusNorm();
    if (v_norm > cfg_.max_linear_vel && cfg_.max_linear_vel > 0.0) {
      v_lin *= (cfg_.max_linear_vel / v_norm);
    }
    const double w_norm = w.frobeniusNorm();
    if (w_norm > cfg_.max_angular_vel && cfg_.max_angular_vel > 0.0) {
      w *= (cfg_.max_angular_vel / w_norm);
    }

    if (diag != nullptr) {
      diag->pos_error_norm = te.frobeniusNorm();
      diag->rot_error_rad = std::abs(tue.getTheta());
    }

    vpColVector twist(6);
    twist.insert(0, v_lin);
    twist.insert(3, w);
    return twist;
  }

  double computeAdaptiveDamping(const vpMatrix &J,
                                const vpColVector &q,
                                double &sigma_min_out) const
  {
    vpMatrix U = J;
    vpColVector s;
    vpMatrix V;
    U.svd(s, V);

    double sigma_min = std::numeric_limits<double>::max();
    for (unsigned int i = 0; i < s.size(); ++i) {
      sigma_min = std::min(sigma_min, std::abs(s[i]));
    }
    if (!std::isfinite(sigma_min) || sigma_min == std::numeric_limits<double>::max()) {
      sigma_min = 0.0;
    }
    sigma_min_out = sigma_min;

    double lambda_svd = 0.0;
    if (cfg_.manipulability_thresh > 1e-6 && sigma_min < cfg_.manipulability_thresh) {
      const double ratio = sigma_min / cfg_.manipulability_thresh;
      lambda_svd = cfg_.dls_lambda_max * std::sqrt(std::max(0.0, 1.0 - ratio * ratio));
    }

    // Explicit KR16 spherical wrist singularity protection around theta_5 (q[4]) == 0
    double lambda_wrist = 0.0;
    if (q.size() >= 5 && cfg_.wrist_singularity_thresh > 1e-6) {
      const double abs_q5 = std::abs(q[4]);
      if (abs_q5 < cfg_.wrist_singularity_thresh) {
        const double ratio = abs_q5 / cfg_.wrist_singularity_thresh;
        lambda_wrist = cfg_.dls_lambda_max * std::sqrt(std::max(0.0, 1.0 - ratio * ratio));
      }
    }

    return std::max(cfg_.dls_lambda_min, std::max(lambda_svd, lambda_wrist));
  }

  vpColVector computeJointVelocity(const vpHomogeneousMatrix &M_curr,
                                   const vpHomogeneousMatrix &M_target_raw,
                                   const vpMatrix &J,
                                   const vpColVector &q,
                                   const vpColVector &q_min,
                                   const vpColVector &q_max,
                                   const vpColVector &v_max,
                                   Kr16ControlDiagnostics *diag = nullptr) const
  {
    const unsigned int n = q.size();
    vpColVector qdot(n, 0.0);
    if (J.getRows() != 6 || J.getCols() != n || n == 0) {
      return qdot;
    }

    const vpHomogeneousMatrix M_target = clampTargetPose(M_target_raw);
    const vpColVector v_cart = computeCartesianVelocity(M_curr, M_target, diag);

    double sigma_min = 0.0;
    const double lambda_d = computeAdaptiveDamping(J, q, sigma_min);

    // Damped Least Squares (Levenberg-Marquardt):
    //   qdot = J^T * (J * J^T + lambda_d^2 * I_6)^(-1) * v_cart
    vpMatrix Jt = J.t();
    vpMatrix A = J * Jt;
    const double lambda_sq = lambda_d * lambda_d;
    for (unsigned int i = 0; i < 6; ++i) {
      A[i][i] += lambda_sq;
    }

    qdot = Jt * (A.inverseByLU() * v_cart);

    // Guard against non-finite numerical output
    for (unsigned int i = 0; i < n; ++i) {
      if (!std::isfinite(qdot[i])) {
        return vpColVector(n, 0.0);
      }
    }

    // Soft joint-limit braking near q_min / q_max
    if (q_min.size() == n && q_max.size() == n && cfg_.joint_limit_margin > 1e-6) {
      for (unsigned int i = 0; i < n; ++i) {
        if (qdot[i] < 0.0) {
          const double dist_low = q[i] - q_min[i];
          if (dist_low <= 0.0) {
            qdot[i] = 0.0;
          } else if (dist_low < cfg_.joint_limit_margin) {
            qdot[i] *= (dist_low / cfg_.joint_limit_margin);
          }
        } else if (qdot[i] > 0.0) {
          const double dist_high = q_max[i] - q[i];
          if (dist_high <= 0.0) {
            qdot[i] = 0.0;
          } else if (dist_high < cfg_.joint_limit_margin) {
            qdot[i] *= (dist_high / cfg_.joint_limit_margin);
          }
        }
      }
    }

    // Uniform scaling against safe joint velocity limits
    double max_ratio = 0.0;
    if (v_max.size() == n) {
      const double safety = std::clamp(cfg_.velocity_scale, 0.05, 1.0);
      for (unsigned int i = 0; i < n; ++i) {
        const double limit = std::max(1e-4, safety * v_max[i]);
        max_ratio = std::max(max_ratio, std::abs(qdot[i]) / limit);
      }
      if (max_ratio > 1.0) {
        qdot *= (1.0 / max_ratio);
      }
    }

    if (diag != nullptr) {
      diag->sigma_min = sigma_min;
      diag->damping_used = lambda_d;
      diag->max_vel_ratio = std::min(1.0, max_ratio);
    }

    return qdot;
  }

private:
  Kr16ControlConfig cfg_;
};

}  // namespace ecn

#endif  // ECN_MANIP_KR16_DLS_CONTROLLER_H
