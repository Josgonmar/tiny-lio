#include "tiny_lio_ros/dashboard.hpp"

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <ctime>
#include <thread>

#include "tiny_lio_ros/msg_conversion.hpp"

namespace tiny_lio_ros {

namespace {

using tiny_lio_core::state::State;

constexpr double kRateWindowSecs = 2.0; // sensor time used to average a frequency [s]
constexpr double kStaleSecs      = 2.0; // wall time without messages after which a sensor is reported as silent [s]
constexpr double kCpuPeriodSecs  = 1.0; // interval of one CPU usage sample [s]
constexpr double kRadToDeg       = 180.0 / 3.14159265358979323846;

// ANSI escape sequences
constexpr const char* kHome      = "\x1b[H"; // cursor to the top-left corner
constexpr const char* kClearLine = "\x1b[K"; // erase the rest of the line
constexpr const char* kClearDown = "\x1b[J"; // erase the rest of the screen
constexpr const char* kReset     = "\x1b[0m";
constexpr const char* kBold      = "\x1b[1m";
constexpr const char* kDim       = "\x1b[2m";
constexpr const char* kRed       = "\x1b[31m";
constexpr const char* kGreen     = "\x1b[32m";
constexpr const char* kYellow    = "\x1b[33m";
constexpr const char* kCyan      = "\x1b[36m";

constexpr const char* kRule = "──────────────────────────────────────────────────────────────────────────────";

// printf into a new line of the frame.
[[gnu::format(printf, 2, 3)]] void line(std::string& out, const char* format, ...)
{
    char    buffer[512];
    va_list args;
    va_start(args, format);
    std::vsnprintf(buffer, sizeof(buffer), format, args);
    va_end(args);
    out += buffer;
    out += kClearLine;
    out += '\n';
}

void section(std::string& out, const char* title, const char* note)
{
    line(out, "%s%s%s", kDim, kRule, kReset);
    line(out, " %s%s%s  %s%s%s", kBold, title, kReset, kDim, note, kReset);
}

// One row of the state table: a 3-vector with its standard deviations.
void vector_row(
        std::string&           out,
        const char*            name,
        const char*            unit,
        const Eigen::Vector3d& value,
        const Eigen::Vector3d& sigma)
{
    line(out,
         " %-14s %-7s %+9.4f %+9.4f %+9.4f   %s%.1e %.1e %.1e%s",
         name,
         unit,
         value.x(),
         value.y(),
         value.z(),
         kDim,
         sigma.x(),
         sigma.y(),
         sigma.z(),
         kReset);
}

Eigen::Vector3d sigmas(const State::Cov& P, int index)
{
    return P.diagonal().segment<3>(index).cwiseMax(0.0).cwiseSqrt();
}

} // namespace

// ------------------------------------------------------------------------------------------------ measurements

void RunningStats::add(double value) noexcept
{
    last = value;
    max  = count == 0 ? value : std::max(max, value);
    sum += value;
    ++count;
}

void RateMeter::add(double stamp_sec, double wall_sec)
{
    if (!stamps_.empty() && stamp_sec <= stamps_.back()) {
        stamps_.clear(); // time went back (a bag played in a loop): start again
    }
    stamps_.push_back(stamp_sec);
    while (stamps_.size() > 2 && stamp_sec - stamps_.front() > kRateWindowSecs) {
        stamps_.pop_front();
    }
    last_wall_sec_ = wall_sec;
}

bool RateMeter::stale(double wall_sec) const noexcept
{
    return !received_any() || wall_sec - last_wall_sec_ > kStaleSecs;
}

double RateMeter::rate_hz(double wall_sec) const noexcept
{
    if (stamps_.size() < 2 || stale(wall_sec)) {
        return 0.0;
    }
    return static_cast<double>(stamps_.size() - 1) / (stamps_.back() - stamps_.front());
}

double process_cpu_seconds() noexcept
{
    timespec time{};
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &time);
    return static_cast<double>(time.tv_sec) + 1e-9 * static_cast<double>(time.tv_nsec);
}

double process_memory_mb() noexcept
{
    std::FILE* file = std::fopen("/proc/self/statm", "r"); // Linux: sizes in pages
    if (file == nullptr) {
        return 0.0;
    }
    long      total    = 0;
    long      resident = 0;
    const int read     = std::fscanf(file, "%ld %ld", &total, &resident);
    std::fclose(file);
    return read == 2 ? static_cast<double>(resident) * static_cast<double>(sysconf(_SC_PAGESIZE)) / (1024.0 * 1024.0)
                     : 0.0;
}

// ------------------------------------------------------------------------------------------------ input

void Dashboard::add_imu(double stamp_sec, double wall_sec)
{
    const std::lock_guard<std::mutex> lock(mutex_);
    data_.imu.add(stamp_sec, wall_sec);
}

void Dashboard::add_lidar(double stamp_sec, double wall_sec)
{
    const std::lock_guard<std::mutex> lock(mutex_);
    data_.lidar.add(stamp_sec, wall_sec);
}

void Dashboard::add_scan(
        const tiny_lio_core::filter::ScanResult& result,
        const State::Cov&                        covariance,
        const Eigen::Vector3d&                   angular_velocity,
        double                                   filter_ms,
        std::size_t                              map_voxels)
{
    const std::lock_guard<std::mutex> lock(mutex_);
    if (result.status == tiny_lio_core::filter::ScanStatus::Updated) {
        data_.path_length_m += (result.state.p - data_.scan.state.p).norm();
        data_.filter_ms.add(filter_ms);
        ++data_.updates;
        data_.not_converged += result.converged ? 0 : 1;
        data_.update_failures += result.update_ok ? 0 : 1;
    }
    data_.initialized      = true;
    data_.scan             = result;
    data_.covariance       = covariance;
    data_.angular_velocity = angular_velocity;
    data_.map_voxels       = map_voxels;
}

void Dashboard::add_callback_time(double callback_ms)
{
    const std::lock_guard<std::mutex> lock(mutex_);
    data_.callback_ms.add(callback_ms);
}

void Dashboard::count_dropped_imu()
{
    const std::lock_guard<std::mutex> lock(mutex_);
    ++data_.dropped_imu;
}

void Dashboard::count_dropped_scan()
{
    const std::lock_guard<std::mutex> lock(mutex_);
    ++data_.dropped_scans;
}

void Dashboard::add_warning(const std::string& text, double wall_sec)
{
    const std::lock_guard<std::mutex> lock(mutex_);
    data_.warning          = text;
    data_.warning_wall_sec = wall_sec;
}

void Dashboard::add_process_sample(double wall_sec, double cpu_sec, double memory_mb)
{
    const std::lock_guard<std::mutex> lock(mutex_);
    data_.memory_mb.add(memory_mb);
    if (std::isnan(data_.start_wall_sec)) {
        data_.start_wall_sec = data_.last_wall_sec = wall_sec;
        data_.start_cpu_sec = data_.last_cpu_sec = cpu_sec;
        return;
    }
    const double elapsed = wall_sec - data_.last_wall_sec;
    if (elapsed < kCpuPeriodSecs) {
        return;
    }
    data_.cpu_percent.add(100.0 * (cpu_sec - data_.last_cpu_sec) / elapsed);
    data_.cpu_mean_percent = 100.0 * (cpu_sec - data_.start_cpu_sec) / (wall_sec - data_.start_wall_sec);
    data_.last_wall_sec    = wall_sec;
    data_.last_cpu_sec     = cpu_sec;
}

// ------------------------------------------------------------------------------------------------ output

std::string Dashboard::render(double wall_sec) const
{
    Data d;
    {
        const std::lock_guard<std::mutex> lock(mutex_);
        d = data_;
    }

    const char* status = "RUNNING";
    const char* color  = kGreen;
    if (!d.imu.received_any() || !d.lidar.received_any()) {
        status = !d.imu.received_any() && !d.lidar.received_any() ? "WAITING FOR IMU AND LIDAR"
               : !d.imu.received_any()                            ? "WAITING FOR IMU"
                                                                  : "WAITING FOR LIDAR";
        color  = kYellow;
    } else if (d.imu.stale(wall_sec) || d.lidar.stale(wall_sec)) {
        status = d.imu.stale(wall_sec) && d.lidar.stale(wall_sec) ? "NO DATA"
               : d.imu.stale(wall_sec)                            ? "IMU SILENT"
                                                                  : "LIDAR SILENT";
        color  = kRed;
    } else if (!d.initialized) {
        status = "INITIALIZING (keep the sensor still)";
        color  = kYellow;
    }

    std::string  out    = kHome;
    const double uptime = std::isnan(d.start_wall_sec) ? 0.0 : wall_sec - d.start_wall_sec;
    line(out, "%s%s tiny-LIO%s  LiDAR-inertial odometry (IEKF on manifolds)", kBold, kCyan, kReset);
    line(out, " status %s%s%s%s    uptime %.0f s", kBold, color, status, kReset, uptime);
    line(out, " IMU   %7.1f Hz      LiDAR %6.1f Hz", d.imu.rate_hz(wall_sec), d.lidar.rate_hz(wall_sec));

    if (!d.initialized) {
        section(out, "STATE", "not initialized yet");
    } else {
        const State&                      x           = d.scan.state;
        const Eigen::Matrix3d             R           = x.R.rotation();
        const Eigen::Quaterniond          q           = x.R.quat();
        const Eigen::Vector3d             v_imu       = R.transpose() * x.v;
        // ZYX Euler angles: R = Rz(yaw) Ry(pitch) Rx(roll)
        const double                      roll        = std::atan2(R(2, 1), R(2, 2));
        const double                      pitch       = -std::asin(std::clamp(R(2, 0), -1.0, 1.0));
        const double                      yaw         = std::atan2(R(1, 0), R(0, 0));
        // σ of p along the WORLD axes: the filter's δp is in the IMU frame. The same Jacobian as the published pose.
        const RosJacobian                 J_pose      = pose_jacobian_ros(x);
        const Eigen::Matrix<double, 6, 6> P_pose      = J_pose * d.covariance * J_pose.transpose();
        const Eigen::Vector3d             sigma_p     = P_pose.diagonal().head<3>().cwiseMax(0.0).cwiseSqrt();
        // σ of v_I = Rᵀ v includes the uncertainty of R: the same Jacobian as the published twist.
        const RosJacobian                 J           = twist_jacobian_ros(x);
        const Eigen::Matrix<double, 6, 6> P_twist     = J * d.covariance * J.transpose();
        const Eigen::Vector3d             sigma_v_imu = P_twist.diagonal().head<3>().cwiseMax(0.0).cwiseSqrt();

        char note[64];
        std::snprintf(note, sizeof(note), "last LiDAR update, t = %.3f s", d.scan.time_sec);
        section(out, "STATE", note);
        line(out,
             " %s%-22s %9s %9s %9s   %s%s",
             kDim,
             "  (W: world, I: IMU)",
             "x",
             "y",
             "z",
             "std dev (x y z)",
             kReset);
        vector_row(out, "position    W", "[m]", x.p, sigma_p);
        vector_row(out, "velocity    I", "[m/s]", v_imu, sigma_v_imu);
        line(out, " %-14s %-7s %+9.4f", "speed", "[m/s]", x.v.norm());
        line(out,
             " %-14s %-7s %+9.4f %+9.4f %+9.4f",
             "angular vel I",
             "[rad/s]",
             d.angular_velocity.x(),
             d.angular_velocity.y(),
             d.angular_velocity.z());
        line(out, " %-22s %+9.5f %+9.5f %+9.5f %+9.5f", "quaternion  W (xyzw)", q.x(), q.y(), q.z(), q.w());
        line(out,
             " %-14s %-7s %+9.3f %+9.3f %+9.3f   %s(roll pitch yaw)%s",
             "attitude    W",
             "[deg]",
             roll * kRadToDeg,
             pitch * kRadToDeg,
             yaw * kRadToDeg,
             kDim,
             kReset);
        const Eigen::Vector3d sigma_theta = kRadToDeg * sigmas(d.covariance, State::Idx::R);
        line(out,
             " %-22s %9.2e %9.2e %9.2e   %s(about the IMU axes)%s",
             "rotation std dev [deg]",
             sigma_theta.x(),
             sigma_theta.y(),
             sigma_theta.z(),
             kDim,
             kReset);
        vector_row(out, "gyro bias   I", "[rad/s]", x.bg, sigmas(d.covariance, State::Idx::BG));
        vector_row(out, "accel bias  I", "[m/s^2]", x.ba, sigmas(d.covariance, State::Idx::BA));
        vector_row(out, "gravity     W", "[m/s^2]", x.g, sigmas(d.covariance, State::Idx::G));
        line(out, " %-14s %-7s %9.2f", "path length", "[m]", d.path_length_m);
    }

    section(out, "SCAN", "");
    line(out,
         " points   raw %zu  ->  filtered %zu  ->  downsampled %zu",
         d.scan.points_raw,
         d.scan.points_filtered,
         d.scan.points_downsampled);
    line(out,
         " update   %d matches, %d iterations%s",
         d.scan.matches,
         d.scan.iterations,
         d.initialized && d.updates > 0 && !d.scan.converged ? " (not converged)" : "");
    line(out, " map      %zu voxels", d.map_voxels);

    section(out, "PERFORMANCE", "");
    line(out, " %s%-18s %9s %9s %9s%s", kDim, "", "now", "avg", "max", kReset);
    line(out, " %-18s %9.1f %9.1f %9.1f", "filter     [ms]", d.filter_ms.last, d.filter_ms.mean(), d.filter_ms.max);
    line(out,
         " %-18s %9.1f %9.1f %9.1f",
         "callback   [ms]",
         d.callback_ms.last,
         d.callback_ms.mean(),
         d.callback_ms.max);
    line(out,
         " %-18s %9.0f %9.0f %9.0f   %s100 = one core, of %u%s",
         "CPU        [%]",
         d.cpu_percent.last,
         d.cpu_mean_percent,
         d.cpu_percent.max,
         kDim,
         std::thread::hardware_concurrency(),
         kReset);
    line(out, " %-18s %9.0f %9.0f %9.0f", "memory     [MB]", d.memory_mb.last, d.memory_mb.mean(), d.memory_mb.max);
    const double lidar_hz = d.lidar.rate_hz(wall_sec);
    if (lidar_hz > 0.0 && d.callback_ms.count > 0) {
        // Share of the time between two scans spent on one of them: above 100 % the node cannot keep up.
        const double average = 0.1 * d.callback_ms.mean() * lidar_hz;
        const double worst   = 0.1 * d.callback_ms.max * lidar_hz;
        line(out,
             " real-time load     %s%.0f %%%s of the scan period on average, %.0f %% at worst",
             worst > 100.0 ? kYellow : kGreen,
             average,
             kReset,
             worst);
    }

    section(out, "HEALTH", "since start");
    line(out,
         " updates %zu   not converged %zu   failed %zu   dropped: %zu scans, %zu IMU samples",
         d.updates,
         d.not_converged,
         d.update_failures,
         d.dropped_scans,
         d.dropped_imu);
    if (d.warning.empty()) {
        line(out, " last warning: none");
    } else {
        line(out,
             " %slast warning (%.0f s ago): %s%s",
             kYellow,
             wall_sec - d.warning_wall_sec,
             d.warning.c_str(),
             kReset);
    }
    line(out, "%s%s%s%s", kDim, kRule, kReset, kClearDown);
    return out;
}

} // namespace tiny_lio_ros
