cmake_minimum_required(VERSION 3.0.2)
project(cnn_lstm_jetracer)

find_package(catkin REQUIRED COMPONENTS
  rospy
  std_msgs
  sensor_msgs
  geometry_msgs
  image_transport
  dynamic_reconfigure
)

# Expose src/cnn_lstm_jetracer (model.py, dataset.py, utils.py, metrics.py)
catkin_python_setup()

generate_dynamic_reconfigure_options(
  cfg/CNNLSTMParams.cfg
)

catkin_package(
  CATKIN_DEPENDS rospy std_msgs sensor_msgs geometry_msgs
                 image_transport dynamic_reconfigure
)

catkin_install_python(PROGRAMS
  scripts/camera_node.py
  scripts/cnnlstm_inference_node.py
  scripts/jetracer_driver.py
  scripts/teleop_node.py
  scripts/data_collect_node.py
  scripts/interactive_label_node.py
  scripts/train_cnn_lstm.py
  scripts/export_tensorrt.py
  scripts/metrics_compare.py
  scripts/metrics_observer_node.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY launch cfg config models
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
  OPTIONAL
)
