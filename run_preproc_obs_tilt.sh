#!/bin/bash

cd ./python_src
./01_preproc_1file_2scan_freq.py &&
./02_find_obstacles.py &&
./03_derive_angle_and_direction_of_tilt.py &&
./04_scan2raw_freq.py
