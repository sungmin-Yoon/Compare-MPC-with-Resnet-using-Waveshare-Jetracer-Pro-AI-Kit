# -*- coding: utf-8 -*-
# Exposes src/mpc_jetracer (lane_utils.py / mpc_solver.py) to ROS.
# Used by catkin_python_setup() in CMakeLists.txt.
from setuptools import setup
from catkin_pkg.python_setup import generate_distutils_setup

setup_args = generate_distutils_setup(
    packages=['mpc_jetracer'],
    package_dir={'': 'src'},
)

setup(**setup_args)
