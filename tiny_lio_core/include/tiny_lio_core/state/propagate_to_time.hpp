#pragma once

#include <cstddef>
#include <deque>

#include "tiny_lio_core/state/imu.hpp"
#include "tiny_lio_core/state/pose.hpp"
#include "tiny_lio_core/state/state.hpp"

namespace tiny_lio_core::state {

// Propagates the filter (mean AND covariance) from the state time t0 to t_end with the IMU samples in between, and
// records the trajectory it follows in a pose buffer (what deskew_pointcloud needs).
//
// Which measurement each step uses (AVERAGE OF LINEAR READINGS): sample i is the value of ω and a at t_i, and the
// readings are taken as linear between two samples. `propagate` needs one constant measurement per step: the average over
// the step, which is the interpolated reading at its midpoint. Step k of this call is
//
//   [ t_a, t_b ] = [ max(t_{i-1}, t0),  min(t_i, t_end) ],   dt = t_b − t_a
//   measurement  = interpolate(sample i−1, sample i, (t_a + t_b) / 2)        (whole interval: the mean of both samples)
//
// for every sample whose interval overlaps (t0, t_end). The first step starts at t0 (the state time), not at the
// previous sample, and the last one is CUT at t_end. The two samples around t_end are therefore used by this call and by
// the next one; the caller must keep both (see `first_needed`). If there is no sample before the first step (the queue
// starts after t0), that step holds its only sample constant.
//
// For every step, in this order (F_d and G depend on the state at the START of the step):
//   1. P ← propagate_covariance(x, measurement, P, noise_density_cov, dt)
//   2. x ← propagate(x, measurement, dt)
//   3. pose_buffer.push_back({x.p, x.R, t_b})
//
// Steps of zero (or negative) length are skipped, so the timestamps of the buffer are strictly increasing, as
// deskew_pointcloud requires.
//
// state0, covariance0 : state and covariance AT t0 (the filter after its last update)
// t0_sec              : time of state0 [s]
// samples             : IMU samples, timestamps strictly increasing [s]. NOT modified: this function has no side effects
//                       on the queue.
// t_end_sec           : time to propagate to [s], t_end >= t0. Normally the end of the LiDAR scan.
// noise_density_cov   : Q_c, 12×12, see propagate_covariance
// pose_buffer         : CLEARED, then filled with the pose at t0 followed by one pose per step, the last one at t_end.
//                       Reuse it between scans to avoid allocations.
//
// ok = false (state and covariance are then a copy of the inputs and the buffer holds only the pose at t0) when
//   - t_end < t0, or
//   - the samples do not cover (t0, t_end]: there is none with t_i >= t_end (the caller should wait for more IMU data).
//
// first_needed : index of the first sample that the NEXT call can still need, i.e. the last one with t_i <= t_end (its
//                first step starts at t_end and interpolates from there). 0 if there is none. The caller can drop the
//                samples [0, first_needed). It is 0 when ok is false: the call will be retried with the same samples plus new ones, so nothing can be dropped.
struct PropagationResult
{
    State       state;
    State::Cov  covariance = State::Cov::Zero();
    std::size_t first_needed = 0;
    bool        ok           = false;
};

PropagationResult propagate_to_time(
        const State&                  state0,
        const State::Cov&             covariance0,
        double                        t0_sec,
        const std::deque<ImuSample>&  samples,
        double                        t_end_sec,
        const NoiseCov&               noise_density_cov,
        std::deque<Pose>&             pose_buffer);

} // namespace tiny_lio_core::state
