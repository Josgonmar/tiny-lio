#include "tiny_lio_core/state/propagate_to_time.hpp"

#include <algorithm>

namespace tiny_lio_core::state {

namespace {

Pose pose_of(const State& state, double time_sec)
{
    Pose pose;
    pose.p        = state.p;
    pose.R        = state.R;
    pose.time_sec = time_sec;
    return pose;
}

} // namespace

PropagationResult propagate_to_time(
        const State&                 state0,
        const State::Cov&            covariance0,
        double                       t0_sec,
        const std::deque<ImuSample>& samples,
        double                       t_end_sec,
        const NoiseCov&              noise_density_cov,
        std::deque<Pose>&            pose_buffer)
{
    // Failure result: the inputs unchanged, a buffer with only the pose at t0, and nothing for the caller to drop
    // (it will retry with more data).
    PropagationResult result;
    result.state       = state0;
    result.covariance  = covariance0;
    result.first_needed = 0;
    result.ok          = false;

    pose_buffer.clear();
    pose_buffer.push_back(pose_of(state0, t0_sec));

    // No going back in time, and the samples must reach t_end: the measurement of the step that ends at t_end
    // is interpolated up to the first sample stamped at or after t_end. The timestamps are increasing, so checking the last one is enough.
    if (t_end_sec < t0_sec || samples.empty() || samples.back().timestamp_sec < t_end_sec) {
        return result;
    }

    State      x = state0;
    State::Cov P = covariance0;

    // Start of the current step. It begins at t0 (not at the previous sample) and then follows the end of each step,
    // so it is always max(t_{i-1}, t0): samples that end before t0 give dt <= 0 and are skipped by the check below.
    double t_step_start_sec = t0_sec;

    for (std::size_t i = 0; i < samples.size(); ++i) {
        const ImuSample& sample = samples[i];

        const double t_step_end_sec = std::min(sample.timestamp_sec, t_end_sec);
        const double dt_secs        = t_step_end_sec - t_step_start_sec;

        if (dt_secs > 0.0) {
            // Average measurement over the step: the readings are linear between two samples, so it is the one at the
            // middle of the step. Without an earlier sample there is nothing to interpolate: hold this one.
            const double    t_middle_sec = 0.5 * (t_step_start_sec + t_step_end_sec);
            const ImuSample measurement  = (i > 0) ? interpolate(samples[i - 1], sample, t_middle_sec) : sample;

            // The covariance first: F_d and G are linearized at the state at the START of the step.
            P = propagate_covariance(x, measurement, P, noise_density_cov, dt_secs);
            x = propagate(x, measurement, dt_secs);
            pose_buffer.push_back(pose_of(x, t_step_end_sec));
            t_step_start_sec = t_step_end_sec;
        }

        // This sample reaches t_end: the last step was cut here. The next call starts at t_end, and its first step
        // interpolates between the last sample stamped at or before t_end and the one after it: both are still needed.
        if (sample.timestamp_sec >= t_end_sec) {
            const bool ends_at_sample = (sample.timestamp_sec == t_end_sec);
            result.first_needed       = (ends_at_sample || i == 0) ? i : i - 1;
            break;
        }
    }

    result.state      = x;
    result.covariance = P;
    result.ok         = true;
    return result;
}

} // namespace tiny_lio_core::state
