# -*- coding: utf-8 -*-
# Exposes src/cnn_lstm_jetracer (model.py / dataset.py / utils.py / metrics.py)
# to ROS. Used by catkin_python_setup() in CMakeLists.txt.
from setuptools import setup
from catkin_pkg.python_setup import generate_distutils_setup

setup_args = generate_distutils_setup(
    packages=['cnn_lstm_jetracer'],
    package_dir={'': 'src'},
)

setup(**setup_args)
