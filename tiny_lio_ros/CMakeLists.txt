cmake_minimum_required(VERSION 3.8)
project(tiny_lio_ros)

# For clangd
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(tiny_lio_core REQUIRED)
find_package(rclcpp REQUIRED)
find_package(builtin_interfaces REQUIRED)
find_package(std_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(rcl_interfaces REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(Eigen3 REQUIRED NO_MODULE)

# Message <-> core conversions: no node, no executor, so they can be unit tested.
add_library(tiny_lio_ros_conversions STATIC
  src/cloud_conversion.cpp
  src/msg_conversion.cpp
)
target_include_directories(tiny_lio_ros_conversions PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)
target_link_libraries(tiny_lio_ros_conversions PUBLIC
  tiny_lio_core::tiny_lio_core
  Eigen3::Eigen
  ${builtin_interfaces_TARGETS}
  ${std_msgs_TARGETS}
  ${sensor_msgs_TARGETS}
  ${nav_msgs_TARGETS}
  ${geometry_msgs_TARGETS}
)

# Bonxai is vendored as a git submodule. Only its header-only core is used, so it is not built as a project.
set(BONXAI_INCLUDE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../thirdparty/Bonxai/bonxai_core/include)
if(NOT EXISTS ${BONXAI_INCLUDE_DIR}/bonxai/bonxai.hpp)
  message(FATAL_ERROR "Bonxai submodule missing. Run: git submodule update --init --recursive")
endif()

# Accumulated map for visualization, without a node.
add_library(tiny_lio_ros_display_map STATIC
  src/display_map.cpp
)
target_include_directories(tiny_lio_ros_display_map SYSTEM PUBLIC ${BONXAI_INCLUDE_DIR})
target_link_libraries(tiny_lio_ros_display_map PUBLIC
  tiny_lio_ros_conversions
)

# Terminal dashboard: collects numbers and formats text, without a node.
add_library(tiny_lio_ros_dashboard STATIC
  src/dashboard.cpp
)
target_link_libraries(tiny_lio_ros_dashboard PUBLIC
  tiny_lio_ros_conversions
)

add_executable(tiny_lio_node
  src/main.cpp
  src/lio_node.cpp
)
target_link_libraries(tiny_lio_node
  tiny_lio_ros_conversions
  tiny_lio_ros_dashboard
  tiny_lio_ros_display_map
  rclcpp::rclcpp
  tf2_ros::tf2_ros
  ${rcl_interfaces_TARGETS}
)

install(TARGETS tiny_lio_node DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY launch config rviz DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_cloud_conversion test/test_cloud_conversion.cpp)
  target_link_libraries(test_cloud_conversion tiny_lio_ros_conversions)
  ament_add_gtest(test_msg_conversion test/test_msg_conversion.cpp)
  target_link_libraries(test_msg_conversion tiny_lio_ros_conversions)
  ament_add_gtest(test_display_map test/test_display_map.cpp)
  target_link_libraries(test_display_map tiny_lio_ros_display_map)

  find_package(ament_lint_auto REQUIRED)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()
