#include "tiny_lio_core/state/imu_forward_propagator.hpp"

#include <cmath>

namespace tiny_lio_core::state {

ImuForwardPropagator::ImuForwardPropagator(const NoiseCov& noise_density_cov, double history_secs)
    : noise_density_cov_(noise_density_cov), history_secs_(history_secs)
{
}

void ImuForwardPropagator::reset(const State& state, const State::Cov& covariance, double time_sec)
{
    state_            = state;
    covariance_       = covariance;
    time_sec_         = time_sec;
    initialized_      = true;
    angular_velocity_ = Eigen::Vector3d::Zero();

    // Drop what no later posterior can need. The last sample stamped at or before time_sec stays: the first step after
    // time_sec interpolates from it.
    while (history_.size() > 1 && history_[1].timestamp_sec <= time_sec) {
        history_.pop_front();
    }

    for (std::size_t i = 0; i < history_.size(); ++i) {
        if (history_[i].timestamp_sec > time_sec_) {
            step(i);
        }
    }
}

bool ImuForwardPropagator::add(const ImuSample& sample)
{
    advanced_ = false;
    const bool finite = std::isfinite(sample.timestamp_sec) && sample.accel.allFinite() && sample.gyro.allFinite();
    if (!finite || (!history_.empty() && sample.timestamp_sec <= history_.back().timestamp_sec)) {
        return false;
    }
    history_.push_back(sample);
    trim_history();

    if (initialized_ && sample.timestamp_sec > time_sec_) {
        step(history_.size() - 1);
        advanced_ = true;
    }
    return true;
}

void ImuForwardPropagator::step(std::size_t index)
{
    const ImuSample& sample = history_[index];
    const double     dt     = sample.timestamp_sec - time_sec_;

    // Same measurement as propagate_to_time: the reading at the middle of the step.
    const double    t_middle_sec = 0.5 * (time_sec_ + sample.timestamp_sec);
    const ImuSample measurement  = (index > 0) ? interpolate(history_[index - 1], sample, t_middle_sec) : sample;

    // Same order as propagate_to_time: F_d and G use the state at the START of the step.
    covariance_       = propagate_covariance(state_, measurement, covariance_, noise_density_cov_, dt);
    state_            = propagate(state_, measurement, dt);
    time_sec_         = sample.timestamp_sec;
    angular_velocity_ = sample.gyro - state_.bg; // at the sample time, so NOT the average
}

void ImuForwardPropagator::trim_history()
{
    const double oldest_kept = history_.back().timestamp_sec - history_secs_;
    // At least two samples stay: the last step interpolates between them.
    while (history_.size() > 2 && history_.front().timestamp_sec < oldest_kept) {
        history_.pop_front();
    }
}

} // namespace tiny_lio_core::state
