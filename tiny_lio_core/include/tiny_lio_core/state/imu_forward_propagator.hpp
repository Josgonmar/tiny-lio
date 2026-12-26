#pragma once

#include <cstddef>
#include <deque>

#include <Eigen/Dense>

#include "tiny_lio_core/state/imu.hpp"
#include "tiny_lio_core/state/state.hpp"

namespace tiny_lio_core::state {

// High-rate prediction of the filter between two LiDAR updates: the state (mean and covariance) propagated with every
// IMU sample from the LAST POSTERIOR. It never feeds the filter: it is a read-only extrapolation for an IMU-rate
// odometry output. The pipeline keeps doing its own propagation (prior + pose buffer for deskewing), from its own
// posterior, so the two never disagree on what the filter is.
//
// Why it cannot simply reuse its own poses for the next deskewing: while scan k is being processed, this object is
// still extrapolating from x_{k-1}⁺. When x_k⁺ arrives (`reset`), everything after t_k must be recomputed from it.
// `reset` does that: it restarts from (x_k⁺, P_k⁺, t_k) and REPLAYS the buffered samples newer than t_k.
//
// Same discretization as propagate_to_time: each step uses the average of the readings over it, interpolated between the
// samples i−1 and i; the first step after t_k starts at t_k and ends at the first sample with t_i > t_k. After the same samples, the state of this
// object equals propagate_to_time(x_k⁺, P_k⁺, t_k, samples, t_i) exactly.
//
// Not thread-safe: one owner (the IMU callback); the posterior is handed over by the caller.
class ImuForwardPropagator
{
  public:
    // noise_density_cov : Q_c, as LioParams::noise_density_cov
    // history_secs      : how much IMU history to keep for the replay [s]. It must exceed the latency between the end of
    //                     a scan and the moment its posterior is passed to `reset` (processing time + transport).
    ImuForwardPropagator(const NoiseCov& noise_density_cov, double history_secs);

    // New posterior (state and covariance at time_sec): restart from it and replay the buffered samples with
    // t_i > time_sec. Samples older than time_sec are dropped (later posteriors are later), except the last
    // one stamped at or before it: the first step interpolates from it.
    void reset(const State& state, const State::Cov& covariance, double time_sec);

    // Adds one IMU sample and, if a posterior was given, propagates to its timestamp. Returns false (and ignores the
    // sample) if it is not finite or not strictly newer than the previous one. Returns true otherwise; `advanced()` then
    // says whether the state moved to the sample time.
    bool add(const ImuSample& sample);

    bool               initialized() const noexcept { return initialized_; }
    // True if the last `add` moved the state to that sample's time (false before the first posterior, or for a sample
    // that is not newer than the posterior).
    bool               advanced() const noexcept { return advanced_; }
    const State&       state() const noexcept { return state_; }
    const State::Cov&  covariance() const noexcept { return covariance_; }
    double             time_sec() const noexcept { return time_sec_; }

    // Angular velocity of the IMU in the IMU frame [rad/s]: the last sample used, minus the gyro bias. Zero before the
    // first step.
    Eigen::Vector3d    angular_velocity() const noexcept { return angular_velocity_; }

  private:
    // One step from time_sec_ to the timestamp of history_[index], with the average of the readings over it (interpolated
    // from history_[index − 1]; if there is none, history_[index] is held constant).
    void step(std::size_t index);
    void trim_history();

    NoiseCov   noise_density_cov_;
    double     history_secs_;

    bool            initialized_ = false;
    bool            advanced_    = false;
    State           state_;
    State::Cov      covariance_       = State::Cov::Zero();
    double          time_sec_         = 0.0;
    Eigen::Vector3d angular_velocity_ = Eigen::Vector3d::Zero();

    std::deque<ImuSample> history_; // timestamps strictly increasing
};

} // namespace tiny_lio_core::state
