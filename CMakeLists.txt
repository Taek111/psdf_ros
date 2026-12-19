cmake_minimum_required(VERSION 3.0.2)
project(psdf_ros)

find_package(catkin REQUIRED COMPONENTS
  message_generation
  angles costmap_2d geometry_msgs nav_core nav_msgs pluginlib roscpp std_msgs tf2 tf2_geometry_msgs tf2_ros
)
catkin_python_setup()

add_message_files(FILES ControllerTiming.msg EdgeSegment.msg EdgeCluster.msg EdgeClusters.msg)
add_service_files(FILES PsdfMpc.srv)
generate_messages(DEPENDENCIES geometry_msgs nav_msgs std_msgs)

catkin_package(
  INCLUDE_DIRS include
  LIBRARIES psdf_ros_local_planner
  CATKIN_DEPENDS message_runtime
    angles costmap_2d geometry_msgs nav_core nav_msgs pluginlib roscpp std_msgs tf2 tf2_geometry_msgs tf2_ros
)

# Optional native CPU baselines. The default catkin build stays offline and
# Noetic's other packages can keep using GCC 9. Only these modules need C++20.
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 10)
  find_program(PSDF_CPU_CXX NAMES g++-10 g++-11 g++-12 g++-13 g++-14)
else()
  set(PSDF_CPU_CXX "${CMAKE_CXX_COMPILER}" CACHE FILEPATH "C++20 compiler for PSDF CPU backends")
endif()
set(PSDF_MULI_SOURCE_DIR "" CACHE PATH "Use a local Muli checkout instead of downloading it")
set(cpu_build_dir "${CMAKE_CURRENT_BINARY_DIR}/cpu")
set(cpu_module_dir "${CATKIN_DEVEL_PREFIX}/${CATKIN_PACKAGE_PYTHON_DESTINATION}")
add_custom_target(psdf_cpu_backends
  COMMAND "${CMAKE_COMMAND}" -S "${CMAKE_CURRENT_SOURCE_DIR}/src/cpu" -B "${cpu_build_dir}"
          "-DCMAKE_CXX_COMPILER=${PSDF_CPU_CXX}" "-DPython3_EXECUTABLE=${PYTHON_EXECUTABLE}"
          "-DCMAKE_LIBRARY_OUTPUT_DIRECTORY=${cpu_module_dir}" -DCMAKE_BUILD_TYPE=Release
          "-DFETCHCONTENT_SOURCE_DIR_MULI=${PSDF_MULI_SOURCE_DIR}"
  COMMAND "${CMAKE_COMMAND}" --build "${cpu_build_dir}" --parallel 2
  VERBATIM)
install(DIRECTORY "${cpu_module_dir}/" DESTINATION ${CATKIN_PACKAGE_PYTHON_DESTINATION}
        OPTIONAL FILES_MATCHING PATTERN "_psdf_cpu*.so" PATTERN "_gjk_muli32*.so")
install(FILES CPU_BASELINES.md src/cpu/MULI_LICENSE.txt DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION})

add_library(psdf_ros_local_planner SHARED src/psdf_local_planner.cpp src/timed_local_planner.cpp)
target_include_directories(psdf_ros_local_planner PRIVATE include ${catkin_INCLUDE_DIRS})
add_dependencies(psdf_ros_local_planner ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})
target_link_libraries(psdf_ros_local_planner ${catkin_LIBRARIES})

catkin_install_python(PROGRAMS
  src/psdf_ros_node.py
  scripts/scout/line_segments_to_obstacles.py
  scripts/scout/odom_to_tf.py
  scripts/scout/respawn_scout.py
  scripts/scout/experiment_runner.py
  scripts/scout/rda_mpc_service.py
  scripts/carla/carla_obstacle_detector.py
  scripts/carla/carla_localization.py
  scripts/carla/carla_map_generation.py
  scripts/carla/carla_cruise_controller.py
  scripts/carla/twist_to_ackermann.py
  scripts/carla/parking_position.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(TARGETS psdf_ros_local_planner LIBRARY DESTINATION ${CATKIN_PACKAGE_LIB_DESTINATION})
install(DIRECTORY include/${PROJECT_NAME}/ DESTINATION ${CATKIN_PACKAGE_INCLUDE_DESTINATION})
install(FILES psdf_local_planner_plugin.xml DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION})
install(DIRECTORY config launch rviz assets DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION})
