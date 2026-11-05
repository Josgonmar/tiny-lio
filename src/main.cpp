#include <memory>

#include <rclcpp/rclcpp.hpp>

#include "tiny_lio/lio_node.hpp"

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<tiny_lio::LioNode>());
  rclcpp::shutdown();
  return 0;
}
