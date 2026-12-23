#include <memory>
#include <rclcpp/rclcpp.hpp>

#include "tiny_lio_ros/lio_node.hpp"

namespace {
// One thread per callback group (IMU, LiDAR, accumulated map) plus one for the node's default group (parameter
// services, dashboard), so that neither a scan being processed nor a large map being published ever delays an IMU
// sample.
constexpr std::size_t kNumThreads = 4;
} // namespace

int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);
    auto node = std::make_shared<tiny_lio_ros::TinyLioNode>();

    rclcpp::executors::MultiThreadedExecutor executor(rclcpp::ExecutorOptions(), kNumThreads);
    executor.add_node(node);
    executor.spin(); // until Ctrl+C (SIGINT) or SIGTERM; when it returns, no callback is running

    // Before shutdown(), which removes the signal handlers of rclcpp: with ros2 launch a second SIGINT can arrive while
    // the file is being written, and it would kill the process.
    node->save_map();

    rclcpp::shutdown();
    return 0;
}
