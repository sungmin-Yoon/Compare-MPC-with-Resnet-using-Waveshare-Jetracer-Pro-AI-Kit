cmake_minimum_required(VERSION 3.0.2)
project(mpc_jetracer)

find_package(catkin REQUIRED COMPONENTS
  rospy
  std_msgs
  sensor_msgs
  geometry_msgs
  image_transport
  dynamic_reconfigure
)

# Expose src/mpc_jetracer (lane_utils.py, mpc_solver.py) as a Python pkg
catkin_python_setup()

generate_dynamic_reconfigure_options(
  cfg/HSVParams.cfg
  cfg/MPCParams.cfg
)

catkin_package(
  CATKIN_DEPENDS rospy std_msgs sensor_msgs geometry_msgs
                 image_transport dynamic_reconfigure
)

catkin_install_python(PROGRAMS
  scripts/camera_node.py
  scripts/lane_detection_node.py
  scripts/mpc_control_node.py
  scripts/jetracer_driver.py
  scripts/teleop_node.py
  scripts/hsv_inspector.py
  scripts/metrics_observer_node.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY launch cfg config
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
  OPTIONAL
)
