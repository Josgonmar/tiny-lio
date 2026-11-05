cmake_minimum_required(VERSION 3.8)
project(tiny_lio)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(Eigen3 REQUIRED NO_MODULE)

# manif is vendored as a git submodule (header-only). We deliberately do not
# add_subdirectory() it: that would pull in its tests/install rules. Instead
# we expose its headers (plus the bundled tl-optional) as an interface target.
set(MANIF_DIR ${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/manif)
if(NOT EXISTS ${MANIF_DIR}/include/manif/manif.h)
  message(FATAL_ERROR "manif submodule missing. Run: git submodule update --init --recursive")
endif()
add_library(manif_vendored INTERFACE)
target_include_directories(manif_vendored SYSTEM INTERFACE
  ${MANIF_DIR}/include
  ${MANIF_DIR}/external/tl
)
target_link_libraries(manif_vendored INTERFACE Eigen3::Eigen)

add_executable(lio_node
  src/main.cpp
  src/lio_node.cpp
)
target_include_directories(lio_node PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_link_libraries(lio_node
  Eigen3::Eigen
  manif_vendored
)
ament_target_dependencies(lio_node
  rclcpp sensor_msgs nav_msgs geometry_msgs tf2 tf2_ros
)

install(TARGETS lio_node DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY launch config rviz DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()
