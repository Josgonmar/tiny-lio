#include <memory>
#include <rclcpp/rclcpp.hpp>

#include "tiny_lio_ros/lio_node.hpp"

namespace {
// One thread per callback group (IMU, LiDAR) plus one for the node's default group (parameter services), so that a scan
// being processed never delays an IMU sample.
constexpr std::size_t kNumThreads = 3;
} // namespace

int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);
    auto node = std::make_shared<tiny_lio_ros::TinyLioNode>();

    rclcpp::executors::MultiThreadedExecutor executor(rclcpp::ExecutorOptions(), kNumThreads);
    executor.add_node(node);
    executor.spin();

    rclcpp::shutdown();
    return 0;
}
