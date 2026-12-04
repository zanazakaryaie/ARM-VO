# ROS 2 example

This is an example that shows how to run ARM-VO in ROS 2. The Python node publishes KITTI images on `/camera/image_raw`. The C++ node runs ARM-VO on those images and publishes camera poses on `/armvo/pose`.

## Build

These commands assume ROS 2 Humble on Ubuntu 22.04. Install the ROS dependencies first so ARM-VO and `cv_bridge` use the same OpenCV.

```bash
source /opt/ros/humble/setup.bash
sudo apt install python3-colcon-common-extensions ros-humble-cv-bridge ros-humble-ros2launch
```

Then, [build and install ARM-VO](../../README.md#build-and-install). Finally, build the example from the repository root.

```bash
mkdir -p build/ros2 && cd build/ros2
colcon build --paths ../../examples/ros2
source install/setup.bash
```

## Run on KITTI

Download and unpack the [KITTI color odometry images](https://s3.eu-central-1.amazonaws.com/avg-kitti/data_odometry_color.zip). Pass the sequence folder containing `image_2/` and `times.txt`.

```bash
ros2 launch armvo_example kitti.launch.xml sequence:=/path/to/sequences/00
```

The default calibration covers sequences 00–02. For another sequence, add `config:=/absolute/path/to/config.yaml` with the matching [KITTI config](../../cli/KITTI_configs/rectified). To play more slowly, add `playback_speed:=0.5`.

You can view the published poses in a second terminal:

```bash
source /opt/ros/humble/setup.bash
ros2 topic echo /armvo/pose
```

Each `PoseStamped` carries the image timestamp. Position is in meters relative to the first tracked camera frame, with x pointing right, y down, and z forward.

## Use your own camera

In the terminal where you sourced `install/setup.bash`, run the tracker with your calibration file and image topic.

```bash
ros2 run armvo_example armvo_node --ros-args \
  -p config:=/absolute/path/to/config.yaml -r camera/image_raw:=/my_camera/image_raw
```
