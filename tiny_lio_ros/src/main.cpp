#include <memory>
#include <rclcpp/rclcpp.hpp>

#include "tiny_lio_ros/lio_node.hpp"

int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<tiny_lio_ros::TinyLioNode>());
    rclcpp::shutdown();
    return 0;
}
