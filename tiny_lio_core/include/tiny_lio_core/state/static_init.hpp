#pragma once

#include <deque>

#include "tiny_lio_core/state/imu.hpp"
#include "tiny_lio_core/state/state.hpp"

namespace tiny_lio_core::state {

struct StaticInitParams
{
    double window_secs             = 0.5;  // length of the static window that ends at t_end [s]
    int    min_samples             = 10;   // fewer samples in the window: the means are not trustworthy [-]
    double nominal_gravity_m_s2    = 9.81; // only used to sanity-check the measured |ā| [m/s²]
    double gravity_tolerance_m_s2  = 1.0;  // the window is rejected if | |ā| − nominal | exceeds this [m/s²]
};

enum class StaticInitStatus
{
    Ok,
    NotEnoughData,   // the samples do not reach back `window_secs` before t_end, or fewer than min_samples inside it
    GravityMismatch  // | |ā| − nominal gravity | > tolerance: the IMU is not at rest, or it is not in m/s²
};

struct StaticInitResult
{
    StaticInitStatus status      = StaticInitStatus::NotEnoughData;
    State            state;                // the initial state; meaningful only when status == Ok
    int              num_samples = 0;      // samples found in the window (0 if the queue does not reach back far enough)
};

// Initial state of the filter from the IMU samples of a window in which the robot is ASSUMED to be at rest (this is not
// checked: no motion test beyond the gravity magnitude).
//
// Window: the samples with t_end − window_secs <= t <= t_end. The queue must reach back that far
// (samples.front().timestamp_sec <= t_end − window_secs) and the window must hold at least min_samples samples.
//
//   ā = mean(a_m),   ω̄ = mean(ω_m)                 over the window, both in the IMU frame
//
// At rest the true acceleration is 0, so a_m = Rᵀ(a_w − g) + b_a = −Rᵀ g + b_a. With b_a = 0 and g = (0, 0, −|ā|):
//
//   R ā = (0, 0, +|ā|)           the specific force (the reaction to gravity) points UP in the world frame
//
//   R₀ : the rotation with that property and yaw = 0, in ZYX order: R₀ = Ry(pitch) Rx(roll)
//        (the heading of the IMU x axis defines the world x axis: yaw is a free gauge, gravity does not fix it)
//   p = 0, v = 0, b_g = ω̄ (a gyro at rest reads its bias), b_a = 0 (not separable from gravity), g = (0, 0, −|ā|)
//
// g uses the MEASURED magnitude |ā| and not the nominal 9.81: then a_m = −R₀ᵀ g exactly, the filter sees zero acceleration
// at rest, and a small accelerometer bias or scale error does not turn into a drift. The nominal value is only used to reject
// windows where something is clearly wrong.
//
// samples : IMU samples, timestamps strictly increasing, in m/s² and rad/s. Not modified.
// t_end   : end of the window [s], normally the end time of the first LiDAR scan.
StaticInitResult initialize_from_static_imu(
        const std::deque<ImuSample>& samples,
        double                       t_end_sec,
        const StaticInitParams&      params);

} // namespace tiny_lio_core::state
