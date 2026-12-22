cmake_minimum_required(VERSION 3.8)
project(tiny_lio_core)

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
find_package(Eigen3 REQUIRED NO_MODULE)
find_package(TBB REQUIRED)

# manif is vendored as a git submodule (header-only). We deliberately do not
# add_subdirectory() it: that would pull in its tests/install rules. Instead
# we expose its headers (plus the bundled tl-optional) as an interface target.
set(MANIF_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../thirdparty/manif)
if(NOT EXISTS ${MANIF_DIR}/include/manif/manif.h)
  message(FATAL_ERROR "manif submodule missing. Run: git submodule update --init --recursive")
endif()
add_library(manif_vendored INTERFACE)
target_include_directories(manif_vendored SYSTEM INTERFACE
  $<BUILD_INTERFACE:${MANIF_DIR}/include>
  $<BUILD_INTERFACE:${MANIF_DIR}/external/tl>
  $<INSTALL_INTERFACE:include/${PROJECT_NAME}/thirdparty>
)
target_link_libraries(manif_vendored INTERFACE Eigen3::Eigen)

add_library(tiny_lio_core
  src/state/state.cpp
  src/state/imu.cpp
  src/state/propagate_to_time.cpp
  src/state/static_init.cpp
  src/lidar/deskew.cpp
  src/lidar/preprocess.cpp
  src/state/imu_forward_propagator.cpp
  src/map/plane.cpp
  src/map/plane_moments.cpp
  src/map/octree.cpp
  src/map/voxel_map.cpp
  src/map/point_plane.cpp
  src/map/correspondence.cpp
  src/lidar/point_covariance.cpp
  src/filter/measurement_model.cpp
  src/filter/measurement_accumulator.cpp
  src/filter/prior_jacobian.cpp
  src/filter/gauss_newton_step.cpp
  src/filter/scan_linearization.cpp
  src/filter/iekf_update.cpp
  src/filter/scan_to_map_points.cpp
  src/filter/lio_pipeline.cpp
)
target_include_directories(tiny_lio_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_link_libraries(tiny_lio_core PUBLIC manif_vendored Eigen3::Eigen TBB::tbb)

install(DIRECTORY include/ DESTINATION include)
install(DIRECTORY ${MANIF_DIR}/include/manif ${MANIF_DIR}/external/tl/tl
  DESTINATION include/${PROJECT_NAME}/thirdparty)
install(TARGETS tiny_lio_core manif_vendored
  EXPORT export_tiny_lio_core
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_state test/state/test_state.cpp)
  target_link_libraries(test_state tiny_lio_core)
  ament_add_gtest(test_imu test/state/test_imu.cpp)
  target_link_libraries(test_imu tiny_lio_core)
  ament_add_gtest(test_jacobians test/state/test_jacobians.cpp)
  target_link_libraries(test_jacobians tiny_lio_core)
  ament_add_gtest(test_covariance test/state/test_covariance.cpp)
  target_link_libraries(test_covariance tiny_lio_core)
  ament_add_gtest(test_imu_simulation test/state/test_imu_simulation.cpp)
  target_link_libraries(test_imu_simulation tiny_lio_core)
  ament_add_gtest(test_pose test/state/test_pose.cpp)
  target_link_libraries(test_pose tiny_lio_core)
  ament_add_gtest(test_propagate_to_time test/state/test_propagate_to_time.cpp)
  target_link_libraries(test_propagate_to_time tiny_lio_core)
  ament_add_gtest(test_static_init test/state/test_static_init.cpp)
  target_link_libraries(test_static_init tiny_lio_core)
  ament_add_gtest(test_imu_forward_propagator test/state/test_imu_forward_propagator.cpp)
  target_link_libraries(test_imu_forward_propagator tiny_lio_core)
  ament_add_gtest(test_preprocess test/lidar/test_preprocess.cpp)
  target_link_libraries(test_preprocess tiny_lio_core)
  ament_add_gtest(test_deskew test/lidar/test_deskew.cpp)
  target_link_libraries(test_deskew tiny_lio_core)
  ament_add_gtest(test_voxel_index test/map/test_voxel_index.cpp)
  target_link_libraries(test_voxel_index tiny_lio_core)
  ament_add_gtest(test_plane test/map/test_plane.cpp)
  target_link_libraries(test_plane tiny_lio_core)
  ament_add_gtest(test_plane_moments test/map/test_plane_moments.cpp)
  target_link_libraries(test_plane_moments tiny_lio_core)
  ament_add_gtest(test_octree test/map/test_octree.cpp)
  target_link_libraries(test_octree tiny_lio_core)
  ament_add_gtest(test_voxel_map test/map/test_voxel_map.cpp)
  target_link_libraries(test_voxel_map tiny_lio_core)
  ament_add_gtest(test_point_plane test/map/test_point_plane.cpp)
  target_link_libraries(test_point_plane tiny_lio_core)
  ament_add_gtest(test_correspondence test/map/test_correspondence.cpp)
  target_link_libraries(test_correspondence tiny_lio_core)
  ament_add_gtest(test_point_covariance test/lidar/test_point_covariance.cpp)
  target_link_libraries(test_point_covariance tiny_lio_core)
  ament_add_gtest(test_measurement_model test/filter/test_measurement_model.cpp)
  target_link_libraries(test_measurement_model tiny_lio_core)
  ament_add_gtest(test_measurement_accumulator test/filter/test_measurement_accumulator.cpp)
  target_link_libraries(test_measurement_accumulator tiny_lio_core)
  ament_add_gtest(test_prior_jacobian test/filter/test_prior_jacobian.cpp)
  target_link_libraries(test_prior_jacobian tiny_lio_core)
  ament_add_gtest(test_gauss_newton_step test/filter/test_gauss_newton_step.cpp)
  target_link_libraries(test_gauss_newton_step tiny_lio_core)
  ament_add_gtest(test_scan_linearization test/filter/test_scan_linearization.cpp)
  target_link_libraries(test_scan_linearization tiny_lio_core)
  ament_add_gtest(test_iekf_update test/filter/test_iekf_update.cpp)
  target_link_libraries(test_iekf_update tiny_lio_core)
  ament_add_gtest(test_scan_to_map_points test/filter/test_scan_to_map_points.cpp)
  target_link_libraries(test_scan_to_map_points tiny_lio_core)
  ament_add_gtest(test_lio_pipeline test/filter/test_lio_pipeline.cpp)
  target_link_libraries(test_lio_pipeline tiny_lio_core)
  ament_add_gtest(test_lio_pipeline_motion test/filter/test_lio_pipeline_motion.cpp)
  target_link_libraries(test_lio_pipeline_motion tiny_lio_core)
endif()

ament_export_targets(export_tiny_lio_core HAS_LIBRARY_TARGET)
ament_export_dependencies(Eigen3 TBB)
ament_package()
