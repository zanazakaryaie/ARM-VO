# C++ example

Read image files in order and print the camera rotation and position for each frame.

First [build and install ARM-VO](../../README.md#build-and-install). Build and run the example from the repository root.

```bash
cmake -S examples/cpp -B build/example-cpp -DCMAKE_BUILD_TYPE=Release
cmake --build build/example-cpp
./build/example-cpp/my_app examples/cpp/config.yaml /path/to/sequences/00/image_2/*.png
```

The [sample config](config.yaml) covers KITTI sequences 00–02. For another sequence, use its [KITTI config](../../cli/KITTI_configs/rectified).

For your own images, set the camera intrinsics, height in meters, and frame rate. Add distortion coefficients for unrectified images. Keep `pixel_format: "bgr"` and pass the files in time order.
