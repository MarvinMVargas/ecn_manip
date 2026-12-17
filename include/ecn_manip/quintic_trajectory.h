#ifndef ECN_MANIP_QUINTIC_TRAJECTORY_H
#define ECN_MANIP_QUINTIC_TRAJECTORY_H

#include <algorithm>
#include <cmath>
#include <vector>

#include <visp/vpColVector.h>

namespace ecn
{

/**
 * 5th-degree (quintic) polynomial joint-space trajectory:
 *   s(tau)  = 10*tau^3 - 15*tau^4 + 6*tau^5
 *   s'(tau) = (30*tau^2 - 60*tau^3 + 30*tau^4) / T
 * Guarantees C2 continuity (zero velocity and zero acceleration at start and end).
 */
class QuinticJointTrajectory
{
public:
  void start(const vpColVector &q_start,
             const vpColVector &q_end,
             const vpColVector &v_max,
             const vpColVector &a_max,
             double t_now,
             double min_duration = 0.35,
             double max_duration = 3.0)
  {
    q0_ = q_start;
    qf_ = q_end;
    t0_ = t_now;

    const unsigned int n = q_start.size();
    double tf = min_duration;
    constexpr double kAccelFactor = 10.0 / 1.7320508075688772;  // 10 / sqrt(3)

    for (unsigned int i = 0; i < n; ++i) {
      const double dq = std::abs(qf_[i] - q0_[i]);
      if (dq < 1e-6) {
        continue;
      }
      const double vm = (i < v_max.size() && v_max[i] > 1e-4) ? v_max[i] : 1.0;
      const double am = (i < a_max.size() && a_max[i] > 1e-4) ? a_max[i] : 1.0;
      const double tf_v = 1.875 * dq / vm;
      const double tf_a = std::sqrt(kAccelFactor * dq / am);
      tf = std::max(tf, std::max(tf_v, tf_a));
    }

    duration_ = std::clamp(tf, min_duration, max_duration);
    active_ = true;
  }

  void cancel()
  {
    active_ = false;
  }

  bool isActive(double t_now) const
  {
    return active_ && (t_now - t0_) < duration_;
  }

  const vpColVector &goal() const { return qf_; }
  double duration() const { return duration_; }

  void sample(double t_now, vpColVector &q_des, vpColVector &qd_des)
  {
    const unsigned int n = q0_.size();
    if (!active_ || duration_ <= 1e-6) {
      q_des = qf_;
      qd_des = vpColVector(n, 0.0);
      active_ = false;
      return;
    }

    const double dt = t_now - t0_;
    if (dt >= duration_) {
      q_des = qf_;
      qd_des = vpColVector(n, 0.0);
      active_ = false;
      return;
    }

    const double tau = std::clamp(dt / duration_, 0.0, 1.0);
    const double tau2 = tau * tau;
    const double tau3 = tau2 * tau;
    const double tau4 = tau3 * tau;
    const double tau5 = tau4 * tau;

    const double s = 10.0 * tau3 - 15.0 * tau4 + 6.0 * tau5;
    const double ds_dt = (30.0 * tau2 - 60.0 * tau3 + 30.0 * tau4) / duration_;

    const vpColVector dq = qf_ - q0_;
    q_des = q0_ + s * dq;
    qd_des = ds_dt * dq;
  }

private:
  bool active_ = false;
  double t0_ = 0.0;
  double duration_ = 0.5;
  vpColVector q0_;
  vpColVector qf_;
};

}  // namespace ecn

#endif  // ECN_MANIP_QUINTIC_TRAJECTORY_H
