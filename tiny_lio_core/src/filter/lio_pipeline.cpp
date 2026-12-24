#include "tiny_lio_core/filter/lio_pipeline.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include "tiny_lio_core/filter/scan_to_map_points.hpp"
#include "tiny_lio_core/lidar/deskew.hpp"
#include "tiny_lio_core/state/propagate_to_time.hpp"

namespace tiny_lio_core::filter {

namespace {

constexpr double kPi       = 3.14159265358979323846;
constexpr double kDegToRad = kPi / 180.0;

// Preprocessing, for an outdoor spinning LiDAR.
constexpr double kMinRangeM        = 1.5;
constexpr double kMaxRangeM        = 60.0;
constexpr int    kKeepEveryN       = 1;
constexpr double kDownsampleVoxelM = 0.4; // down_sample_size

constexpr double kRangeSigmaM       = 0.04;    // ranging_cov: σ_r [m]
constexpr double kBearingSigmaDeg   = 0.1;     // angle_cov: σ_θ [deg]
constexpr double kMinBeamAngleDeg   = 2.0;     // ours: planes that contain their own beams are rejected [deg]
constexpr double kGyroNoiseVar      = 0.05;    // gyr_cov [(rad/s)²], variance PER SAMPLE
constexpr double kAccelNoiseVar     = 0.2;     // acc_cov [(m/s²)²]
constexpr double kGyroBiasNoiseVar  = 2.66e-4; // b_gyr_cov
constexpr double kAccelBiasNoiseVar = 4.3e-3;  // b_acc_cov

// IMU_Processing.hpp (init_P). The pose block is ours, see default_lio_params.
constexpr double kInitPoseVar      = 1e-6; // rotation [rad²] and position [m²]
constexpr double kInitVelocityVar  = 1.0;  // [(m/s)²]
constexpr double kInitGyroBiasVar  = 1e-4; // [(rad/s)²]
constexpr double kInitAccelBiasVar = 1e-3; // [(m/s²)²]
constexpr double kInitGravityVar   = 1e-5; // [(m/s²)²]

// End time of the scan = the latest point time = the reference time of deskew_pointcloud. NaN for a scan that cannot be
// used: no points, or a time that is not finite (a NaN offset would silently lose the comparison of a maximum).
double scan_end_time_sec(const lidar::PointCloud& scan)
{
    if (scan.points.empty() || !std::isfinite(scan.start_time_sec)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    double max_offset_sec = scan.points.front().offset_time_sec;
    for (const lidar::Point3D& point : scan.points) {
        if (!std::isfinite(point.offset_time_sec)) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        max_offset_sec = std::max(max_offset_sec, point.offset_time_sec);
    }
    return scan.start_time_sec + max_offset_sec;
}

// The parameters of the map, with the range noise of the sensor model: one value, given once.
map::OctoTreeParams map_params(const LioParams& params)
{
    map::OctoTreeParams map_params = params.map;
    map_params.range_sigma_m       = params.iekf.linearization.sigmas.range_m;
    return map_params;
}

} // namespace

LioParams default_lio_params(const Eigen::Isometry3d& I_T_L, double imu_period_secs)
{
    LioParams params;
    params.I_T_L = I_T_L;

    params.scan_filter.min_range_m  = kMinRangeM;
    params.scan_filter.max_range_m  = kMaxRangeM;
    params.scan_filter.keep_every_n = kKeepEveryN;
    params.downsample_voxel_size_m  = kDownsampleVoxelM;

    // Gates, minimum range, iterations and tolerances keep the defaults of their structs.
    params.iekf.linearization.sigmas.range_m     = kRangeSigmaM;
    params.iekf.linearization.sigmas.bearing_rad = kBearingSigmaDeg * kDegToRad;

    params.map.min_beam_angle_rad = kMinBeamAngleDeg * kDegToRad;

    // Q_c = Q_PV · Δt: PV-LIO adds dt² Q, we add Δt Q_c.
    params.noise_density_cov = state::NoiseCov::Zero();
    params.noise_density_cov.block<3, 3>(state::NoiseIdx::NG, state::NoiseIdx::NG)
            .diagonal()
            .setConstant(kGyroNoiseVar * imu_period_secs);
    params.noise_density_cov.block<3, 3>(state::NoiseIdx::NA, state::NoiseIdx::NA)
            .diagonal()
            .setConstant(kAccelNoiseVar * imu_period_secs);
    params.noise_density_cov.block<3, 3>(state::NoiseIdx::NBG, state::NoiseIdx::NBG)
            .diagonal()
            .setConstant(kGyroBiasNoiseVar * imu_period_secs);
    params.noise_density_cov.block<3, 3>(state::NoiseIdx::NBA, state::NoiseIdx::NBA)
            .diagonal()
            .setConstant(kAccelBiasNoiseVar * imu_period_secs);

    using Idx                 = state::State::Idx;
    params.initial_covariance = state::State::Cov::Zero();
    params.initial_covariance.block<3, 3>(Idx::R, Idx::R).diagonal().setConstant(kInitPoseVar);
    params.initial_covariance.block<3, 3>(Idx::P, Idx::P).diagonal().setConstant(kInitPoseVar);
    params.initial_covariance.block<3, 3>(Idx::V, Idx::V).diagonal().setConstant(kInitVelocityVar);
    params.initial_covariance.block<3, 3>(Idx::BG, Idx::BG).diagonal().setConstant(kInitGyroBiasVar);
    params.initial_covariance.block<3, 3>(Idx::BA, Idx::BA).diagonal().setConstant(kInitAccelBiasVar);
    params.initial_covariance.block<3, 3>(Idx::G, Idx::G).diagonal().setConstant(kInitGravityVar);
    return params;
}

LioPipeline::LioPipeline(const LioParams& params) : params_(params), L_T_I_(params.I_T_L.inverse()), map_(map_params(params)), arena_(std::max(params.num_threads, 1)) {}

bool LioPipeline::add_imu(const state::ImuSample& sample)
{
    const bool finite = std::isfinite(sample.timestamp_sec) && sample.accel.allFinite() && sample.gyro.allFinite();
    if (!finite) {
        return false;
    }
    if (!imu_queue_.empty() && sample.timestamp_sec <= imu_queue_.back().timestamp_sec) {
        return false;
    }
    imu_queue_.push_back(sample);
    return true;
}

ScanResult LioPipeline::process_scan(const lidar::PointCloud& scan)
{
    ScanResult invalid;
    invalid.status     = ScanStatus::InvalidScan;
    invalid.points_raw = scan.points.size();

    // A non-finite time anywhere means the timing of the whole scan cannot be trusted: reject it before filtering (the
    // filter would silently drop just those points).
    if (!std::isfinite(scan_end_time_sec(scan))) {
        return invalid;
    }

    // Range filter + decimation of the raw scan. t_end comes from what is LEFT: it is the reference time that
    // deskew_pointcloud will use for this very cloud.
    lidar::filter_scan(scan, params_.scan_filter, filtered_);
    invalid.points_filtered = filtered_.points.size();
    const double t_end_sec  = scan_end_time_sec(filtered_);
    if (!std::isfinite(t_end_sec)) {
        return invalid; // nothing survived the filter
    }

    ScanResult result      = initialized_ ? update_with(filtered_, t_end_sec) : initialize_with(filtered_, t_end_sec);
    result.points_raw      = scan.points.size();
    result.points_filtered = filtered_.points.size();
    return result;
}

ScanResult LioPipeline::initialize_with(const lidar::PointCloud& scan, double t_end_sec)
{
    ScanResult result;
    result.time_sec = t_end_sec;

    const state::StaticInitResult init = state::initialize_from_static_imu(imu_queue_, t_end_sec, params_.static_init);
    if (init.status != state::StaticInitStatus::Ok) {
        // Samples older than this window cannot belong to any later window (later scans end later): drop them, so the
        // queue does not grow while we wait. Nothing else changes, and the same scan can be offered again.
        drop_imu_before(t_end_sec - params_.static_init.window_secs);
        result.status = (init.status == state::StaticInitStatus::GravityMismatch) ? ScanStatus::InitRejected
                                                                                  : ScanStatus::WaitingForImu;
        return result;
    }

    state_          = init.state;
    covariance_     = params_.initial_covariance;
    state_time_sec_ = t_end_sec;
    initialized_    = true;
    drop_imu_before(t_end_sec);

    // The robot is at rest: the scan needs no deskewing and the world frame is this pose. It is stored as if it had
    // been deskewed (every point at t_end), then downsampled as any other scan.
    deskewed_                = scan;
    deskewed_.start_time_sec = t_end_sec;
    for (lidar::Point3D& point : deskewed_.points) {
        point.offset_time_sec = 0.0;
    }
    lidar::voxel_downsample(deskewed_, params_.downsample_voxel_size_m, downsampled_, downsample_scratch_);
    result.points_downsampled = downsampled_.points.size();
    result.points_inserted    = insert_scan_in_map(downsampled_);
    result.status             = ScanStatus::Initialized;
    result.state              = state_;
    return result;
}

ScanResult LioPipeline::update_with(const lidar::PointCloud& scan, double t_end_sec)
{
    ScanResult result;
    result.time_sec = t_end_sec;

    if (t_end_sec < state_time_sec_) {
        result.status = ScanStatus::InvalidScan; // older than the state: the filter does not go back
        return result;
    }

    // 2. Prior at t_end and the trajectory that leads to it. Writes only the scratch pose buffer: if the IMU does not
    //    reach t_end yet, the filter is untouched and the caller retries.
    const state::PropagationResult prior = state::propagate_to_time(
            state_, covariance_, state_time_sec_, imu_queue_, t_end_sec, params_.noise_density_cov, pose_buffer_);
    if (!prior.ok) {
        result.status = ScanStatus::WaitingForImu;
        return result;
    }

    // 3. Deskew to t_end. With a single pose in the buffer (t_end == state time) there is no motion to undo, and the
    //    scan comes back as it is.
    //    Then downsample: AFTER deskewing, so the points merged into one voxel are compared at the same instant.
    const lidar::DeskewResult deskew = lidar::deskew_pointcloud(scan, pose_buffer_, L_T_I_, deskewed_);
    lidar::voxel_downsample(deskewed_, params_.downsample_voxel_size_m, downsampled_, downsample_scratch_);

    // 4. Update.
    const IekfResult update = arena_.execute([&] {
        return iekf_update(prior.state, prior.covariance, params_.I_T_L, downsampled_, map_, params_.iekf);
    });

    // 5. Commit. From here on the filter is at t_end. (If the update failed numerically, `update` holds the last good
    //    iterate, which is the prior if the first step failed, and the prior covariance.)
    state_          = update.state;
    covariance_     = update.covariance;
    state_time_sec_ = t_end_sec;
    imu_queue_.erase(imu_queue_.begin(), imu_queue_.begin() + static_cast<std::ptrdiff_t>(prior.first_needed));

    // 6. Grow the map with the updated pose.
    result.points_inserted = insert_scan_in_map(downsampled_);

    result.status             = ScanStatus::Updated;
    result.points_downsampled = downsampled_.points.size();
    result.state              = state_;
    result.iterations         = update.iterations;
    result.matches            = update.matches;
    result.converged          = update.converged;
    result.update_ok          = update.ok;
    result.deskew_ok          = deskew.success;
    result.clamped_points     = deskew.num_clamped_points;
    return result;
}

std::size_t LioPipeline::insert_scan_in_map(const lidar::PointCloud& scan)
{
    const Eigen::Matrix<double, 6, 6> pose_covariance = covariance_.topLeftCorner<6, 6>();
    scan_to_map_points(state_, pose_covariance, params_.I_T_L, scan, params_.iekf.linearization, map_points_);
    arena_.execute([&] { map_.insert_batch(map_points_); });
    return map_points_.size();
}

void LioPipeline::drop_imu_before(double time_sec)
{
    while (!imu_queue_.empty() && imu_queue_.front().timestamp_sec < time_sec) {
        imu_queue_.pop_front();
    }
}

} // namespace tiny_lio_core::filter
