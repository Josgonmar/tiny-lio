#pragma once

#include <tbb/task_arena.h>

#include <Eigen/Dense>
#include <cstddef>
#include <deque>
#include <vector>

#include "tiny_lio_core/filter/iekf_update.hpp"
#include "tiny_lio_core/lidar/point_cloud.hpp"
#include "tiny_lio_core/lidar/preprocess.hpp"
#include "tiny_lio_core/map/map_point.hpp"
#include "tiny_lio_core/map/octree.hpp"
#include "tiny_lio_core/map/voxel_map.hpp"
#include "tiny_lio_core/state/imu.hpp"
#include "tiny_lio_core/state/pose.hpp"
#include "tiny_lio_core/state/state.hpp"
#include "tiny_lio_core/state/static_init.hpp"

namespace tiny_lio_core::filter {

// Everything the pipeline needs to be configured. `default_lio_params` is the ONE place where the default values are
// written in code: the ROS node uses them as the fallback of its parameters (config/default.yaml lists the same
// values).
struct LioParams
{
    Eigen::Isometry3d I_T_L = Eigen::Isometry3d::Identity();       // LiDAR -> IMU extrinsics (NOT deskew's L_T_I)
    IekfParams        iekf;                                        // sensor model, gates, iterations, tolerances
    state::NoiseCov   noise_density_cov = state::NoiseCov::Zero(); // Q_c: noise DENSITIES of the IMU, see imu.hpp
    state::State::Cov initial_covariance
            = state::State::Cov::Identity(); // P_0 of the first scan; must be positive definite
    state::StaticInitParams static_init;     // window and thresholds of the static initialization
    map::OctoTreeParams     map; // voxel map. Its range_sigma_m is ignored: the pipeline uses the one of `iekf`

    // Preprocessing. Both depend on the sensor. A default-constructed LioParams leaves them disabled (no range limits,
    // keep every point, no downsampling); default_lio_params enables them.
    lidar::ScanFilterParams scan_filter;                   // range filter + 1-of-N of the RAW scan (before deskew)
    double                  downsample_voxel_size_m = 0.0; // voxel downsampling of the DESKEWED scan [m]; <= 0: off

    // Threads for the plane search and the refit of the map (>= 1; 1: everything in the calling thread). It changes the
    // speed only, never the result.
    int num_threads = 4;
};

// Starting point to be tuned. PV-LIO's values (config/velodyne.yaml and IMU_Processing.hpp) in our conventions, except
// where noted:
//   - preprocessing: keep the points in [1.5, 60] m (ours), all of them, and downsample to 0.4 m;
//   - sensor: σ_r = 0.04 m, σ_θ = 0.1° (converted to rad);
//   - IMU noise: PV-LIO's Q is a per-sample variance added as dt² G Q Gᵀ; ours is a density added as Δt G Q_c Gᵀ, so
//     Q_c = Q_PV · imu_period_secs (gyro 0.05, accel 0.2, gyro bias 2.66e-4, accel bias 4.3e-3);
//   - P_0: velocity 1 (m/s)², gyro bias 1e-4, accel bias 1e-3, gravity 1e-5 as in PV-LIO; the POSE block is 1e-6 (rad²,
//     m²)
//     and not PV-LIO's 1: our first pose defines the world, so its uncertainty is that of the gravity alignment
//     (~1 mrad), and the first map must not be built with a pose covariance of 1 rad².
// imu_period_secs : nominal period of the IMU [s] (1 / rate), used only to convert Q.
LioParams default_lio_params(const Eigen::Isometry3d& I_T_L, double imu_period_secs);

enum class ScanStatus {
    Initialized,   // first scan: the state came from the static IMU window and the map was seeded with the scan
    Updated,       // normal scan: propagated, deskewed, updated, and its points inserted in the map
    WaitingForImu, // not enough IMU yet (to initialize, or to reach the end of the scan). The filter did NOT change:
                   // call again with the same scan after more IMU samples have been added
    InitRejected,  // the static window was rejected (gravity magnitude implausible: the robot moves, or wrong units).
                  // The filter did not change: try again with a later scan. (Both initialization failures only drop the
                  // IMU samples older than the window, which no later scan can need.)
    InvalidScan // empty scan, non-finite times, or a scan that ends before the current state time. Do not retry it
};

struct ScanResult
{
    ScanStatus   status = ScanStatus::InvalidScan;
    state::State state;          // state at the end time of the scan (Initialized / Updated only)
    double       time_sec = 0.0; // that end time: start_time_sec + the largest point offset [s]

    // Diagnostics of the update (Updated only; zero / false otherwise).
    int         iterations = 0; // Gauss-Newton steps taken
    int         matches    = 0; // point-plane matches of the last linearization
    bool        converged  = false;
    bool        update_ok  = false; // false: the update failed numerically. The state is the last good iterate (the
                                    // propagated prior if the first step failed), with the prior covariance
    bool        deskew_ok  = false; // false: the scan could not be deskewed (buffer with < 2 poses) and was used as is
    std::size_t clamped_points = 0; // points whose time was outside the pose buffer (see DeskewResult)

    std::size_t points_inserted = 0; // map points added by this scan (Initialized and Updated)

    // Size of the scan along the preprocessing (every status but InvalidScan with a non-finite time).
    std::size_t points_raw         = 0; // as given to process_scan
    std::size_t points_filtered    = 0; // after the range filter and the 1-of-N decimation (the points deskewed)
    std::size_t points_downsampled = 0; // after the voxel downsampling (the points used by the update and the map)
};

// LiDAR-inertial odometry for one robot: the whole chain of the filter in one object, with no ROS types. Not
// thread-safe: the caller serializes add_imu and process_scan (which uses params.num_threads threads inside).
//
//   IMU samples ──► propagate_to_time ──► prior (x⁻, P⁻) + pose buffer
//   scan ─────────► deskew_pointcloud (pose buffer) ──► iekf_update (x⁻, P⁻, map) ──► (x⁺, P⁺)
//   (x⁺, P⁺_pose, scan) ──► scan_to_map_points ──► VoxelMap::insert_batch
//
// FIRST scan: the robot is assumed to be at rest. The state comes from initialize_from_static_imu (gravity-aligned
// world, yaw 0, p = 0), the covariance is params.initial_covariance, and the filtered and downsampled scan (not
// deskewed: there is no motion) seeds the map directly with the pose block of P_0. No propagation and no update.
//
// EVERY scan is first preprocessed: a scan with a non-finite time is rejected, then the range filter and the 1-of-N
// decimation are applied (params.scan_filter), and t_end is the latest time of the points that are LEFT (it is the
// reference time of the deskewing, so it must be computed on its input).
//
// LATER scans, in this order, and the filter is modified only at step 5, so a failure before it leaves everything
// intact:
//   1. t_end = start_time_sec + max(offset_time_sec) of the filtered scan; reject invalid scans.
//   2. propagate from the state time to t_end (needs IMU samples up to t_end, otherwise WaitingForImu).
//   3. deskew ALL the filtered points to t_end with the poses of step 2, THEN voxel-downsample them (after deskewing,
//      so that the points merged into one voxel are compared at the same instant).
//   4. iekf_update with the downsampled scan.
//   5. commit: state, covariance, state time, and drop the IMU samples that are no longer needed.
//   6. insert the scan in the map with the UPDATED state and its pose uncertainty (always, even with zero matches: that
//   is how the map grows into unexplored space).
//
// Known limitations: the map never shrinks (VoxelMap has no removal), and the IMU queue is not bounded between scans.
class LioPipeline
{
  public:
    explicit LioPipeline(const LioParams& params);

    // Queues one IMU sample. Returns false (and drops it) if its timestamp is not strictly greater than the previous
    // one or if any value is not finite: one bad sample would poison the filter for good.
    bool add_imu(const state::ImuSample& sample);

    // Processes one scan (raw points in the LiDAR frame, each with its time offset). See the class comment.
    ScanResult process_scan(const lidar::PointCloud& scan);

    bool                     initialized() const noexcept { return initialized_; }
    const state::State&      state() const noexcept { return state_; }
    const state::State::Cov& covariance() const noexcept { return covariance_; }
    double                   state_time_sec() const noexcept { return state_time_sec_; }
    const map::VoxelMap&     map() const noexcept { return map_; }

    // The last scan that was Initialized or Updated, in the LiDAR frame at state_time_sec(): every filtered point,
    // deskewed (for the first scan: filtered only), and the downsampled subset that the update and the map used. Meant
    // for visualization; overwritten by the next process_scan.
    const lidar::PointCloud& deskewed_scan() const noexcept { return deskewed_; }
    const lidar::PointCloud& downsampled_scan() const noexcept { return downsampled_; }

  private:
    ScanResult initialize_with(const lidar::PointCloud& scan, double t_end_sec);
    ScanResult update_with(const lidar::PointCloud& scan, double t_end_sec);

    // Inserts `scan` (LiDAR frame, at the state time) in the map with the current state and the pose block of the
    // current covariance. Returns the number of points inserted.
    std::size_t insert_scan_in_map(const lidar::PointCloud& scan);

    // Drops the queued IMU samples stamped before `time_sec`, except the last one at or before it: a propagation that
    // starts at `time_sec` interpolates from it.
    void drop_imu_before(double time_sec);

    LioParams         params_;
    Eigen::Isometry3d L_T_I_; // IMU -> LiDAR, the inverse of params_.I_T_L, computed once (deskew's convention)

    bool              initialized_ = false;
    state::State      state_; // at state_time_sec_
    state::State::Cov covariance_     = state::State::Cov::Zero();
    double            state_time_sec_ = 0.0;

    std::deque<state::ImuSample> imu_queue_;
    map::VoxelMap                map_;
    tbb::task_arena              arena_; // limits the parallel loops to params_.num_threads

    // Scratch buffers, reused between scans (no allocation after the first scans).
    std::deque<state::Pose>       pose_buffer_;
    lidar::PointCloud             filtered_;
    lidar::PointCloud             deskewed_;
    lidar::PointCloud             downsampled_;
    lidar::VoxelDownsampleScratch downsample_scratch_;
    std::vector<map::MapPoint>    map_points_;
};

} // namespace tiny_lio_core::filter
