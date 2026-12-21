#pragma once

#include <cstddef>
#include <deque>
#include <limits>
#include <mutex>
#include <string>

#include <Eigen/Dense>

#include "tiny_lio_core/filter/lio_pipeline.hpp"
#include "tiny_lio_core/state/state.hpp"

// Terminal dashboard of the node: it only collects numbers and formats them as text. No ROS node, timers or clocks in
// here (the caller passes the times).
namespace tiny_lio_ros {

// Last, mean and maximum of a stream of values.
struct RunningStats
{
    double      last  = 0.0;
    double      max   = 0.0;
    double      sum   = 0.0;
    std::size_t count = 0;

    void   add(double value) noexcept;
    double mean() const noexcept { return count == 0 ? 0.0 : sum / static_cast<double>(count); }
};

// Frequency of a sensor, from the STAMPS of its recent messages (so it does not depend on the playback speed of a bag).
class RateMeter
{
  public:
    void add(double stamp_sec, double wall_sec);

    // [Hz]. 0 with fewer than 2 messages, or when nothing has arrived for a while (wall time).
    double rate_hz(double wall_sec) const noexcept;
    bool   received_any() const noexcept { return !stamps_.empty(); }
    bool   stale(double wall_sec) const noexcept;

  private:
    std::deque<double> stamps_;             // within the last window of sensor time [s]
    double             last_wall_sec_ = 0.0;
};

// CPU time of this process [s], all threads added.
double process_cpu_seconds() noexcept;

// Resident memory of this process [MB]; 0 if it cannot be read.
double process_memory_mb() noexcept;

// Everything the dashboard shows. Thread-safe: the callbacks of the node feed it, a timer renders it.
class Dashboard
{
  public:
    // Messages. wall_sec is a monotonic clock [s], the same one in every call.
    void add_imu(double stamp_sec, double wall_sec);
    void add_lidar(double stamp_sec, double wall_sec);

    // One scan that was Initialized or Updated. angular_velocity: ω_I = ω_m − b_g at the end of the scan [rad/s].
    void add_scan(const tiny_lio_core::filter::ScanResult& result,
                  const tiny_lio_core::state::State::Cov& covariance,
                  const Eigen::Vector3d&                  angular_velocity,
                  double                                  filter_ms,
                  std::size_t                             map_voxels);

    // Wall time of one LiDAR callback that processed a scan, without the wait for the IMU [ms].
    void add_callback_time(double callback_ms);

    void count_dropped_imu();
    void count_dropped_scan();
    void add_warning(const std::string& text, double wall_sec);

    // Cumulative CPU time of the process and its memory, to be called periodically. CPU usage is computed over
    // intervals of at least 1 s; calls in between only update the memory.
    void add_process_sample(double wall_sec, double cpu_sec, double memory_mb);

    // The whole frame as text with ANSI escapes: it starts at the top-left corner of the terminal and overwrites the
    // previous frame.
    std::string render(double wall_sec) const;

  private:
    struct Data
    {
        RateMeter imu;
        RateMeter lidar;

        bool                             initialized = false;
        tiny_lio_core::filter::ScanResult scan;       // the last one
        tiny_lio_core::state::State::Cov covariance = tiny_lio_core::state::State::Cov::Zero();
        Eigen::Vector3d                  angular_velocity = Eigen::Vector3d::Zero();
        double                           path_length_m    = 0.0;
        std::size_t                      map_voxels       = 0;

        RunningStats filter_ms;   // process_scan, updates only
        RunningStats callback_ms; // conversion + filter + publishing

        std::size_t updates         = 0;
        std::size_t not_converged   = 0;
        std::size_t update_failures = 0;
        std::size_t dropped_imu     = 0;
        std::size_t dropped_scans   = 0;
        std::string warning;
        double      warning_wall_sec = 0.0;

        double       start_wall_sec = std::numeric_limits<double>::quiet_NaN(); // of the first process sample
        double       start_cpu_sec  = 0.0;
        double       last_wall_sec  = 0.0;
        double       last_cpu_sec   = 0.0;
        RunningStats cpu_percent;   // of one core
        double       cpu_mean_percent = 0.0; // total CPU time / total wall time
        RunningStats memory_mb;
    };

    mutable std::mutex mutex_;
    Data               data_;
};

} // namespace tiny_lio_ros
