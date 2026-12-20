#include "tiny_lio_core/state/static_init.hpp"

#include <algorithm>
#include <cmath>

namespace tiny_lio_core::state {

StaticInitResult initialize_from_static_imu(
        const std::deque<ImuSample>& samples,
        double                       t_end_sec,
        const StaticInitParams&      params)
{
    StaticInitResult result;  // status NotEnoughData until proven otherwise

    // The queue must reach back to the start of the window; otherwise the window is incomplete, however many samples fall
    // in it (the timestamps are increasing, so the first sample is the oldest).
    const double t_start_sec = t_end_sec - params.window_secs;
    if (samples.empty() || samples.front().timestamp_sec > t_start_sec) {
        return result;
    }

    // Sum over the window t_start <= t <= t_end (both ends included). Samples before it are older than the static
    // window and the ones after t_end belong to the next scan.
    Eigen::Vector3d accel_sum = Eigen::Vector3d::Zero();
    Eigen::Vector3d gyro_sum  = Eigen::Vector3d::Zero();
    int             count     = 0;
    for (const ImuSample& sample : samples) {
        if (sample.timestamp_sec < t_start_sec) {
            continue;
        }
        if (sample.timestamp_sec > t_end_sec) {
            break;
        }
        accel_sum += sample.accel;
        gyro_sum  += sample.gyro;
        ++count;
    }
    result.num_samples = count;

    if (count < std::max(params.min_samples, 1)) {  // at least one sample: the mean divides by count
        return result;
    }

    const Eigen::Vector3d mean_accel = accel_sum / count;  // ā [m/s²], IMU frame
    const Eigen::Vector3d mean_gyro  = gyro_sum / count;   // ω̄ [rad/s], IMU frame
    const double          gravity_m_s2 = mean_accel.norm();

    // Written so that a NaN (which fails every comparison) is rejected too.
    if (!(std::abs(gravity_m_s2 - params.nominal_gravity_m_s2) <= params.gravity_tolerance_m_s2)) {
        result.status = StaticInitStatus::GravityMismatch;
        return result;
    }

    // R₀ = Ry(pitch) Rx(roll), chosen so that R₀ ā = (0, 0, |ā|):
    //   Rx(roll) turns ā about x until its y component vanishes:   roll  = atan2(ā_y, ā_z)
    //                                                              -> (ā_x, 0, ρ),  ρ = sqrt(ā_y² + ā_z²)
    //   Ry(pitch) turns that about y until its x component vanishes: pitch = atan2(−ā_x, ρ)
    //                                                              -> (0, 0, |ā|)
    // atan2 keeps the sign of ā_z (an upside-down IMU has roll near ±π) and needs no special case when ā is vertical.
    const double roll_rad  = std::atan2(mean_accel.y(), mean_accel.z());
    const double pitch_rad = std::atan2(-mean_accel.x(), std::hypot(mean_accel.y(), mean_accel.z()));

    State state;  // p = 0, v = 0, b_a = 0
    state.R  = manif::SO3d(Eigen::Quaterniond(
            Eigen::AngleAxisd(pitch_rad, Eigen::Vector3d::UnitY()) * Eigen::AngleAxisd(roll_rad, Eigen::Vector3d::UnitX())));
    state.bg = mean_gyro;
    state.g  = Eigen::Vector3d(0.0, 0.0, -gravity_m_s2);

    result.state  = state;
    result.status = StaticInitStatus::Ok;
    return result;
}

} // namespace tiny_lio_core::state
