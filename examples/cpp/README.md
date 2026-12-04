# C++ example

The C++ example reads image files from a folder (in order) and prints the 6-DoF camera pose for each frame.

To run it, first [build and install ARM-VO](../../README.md#build-and-install). Then build and run the example from the repository root.

```bash
mkdir -p build/example-cpp && cd build/example-cpp
cmake -DCMAKE_BUILD_TYPE=Release ../../examples/cpp
make -j"$(nproc)"
cd ../..
./build/example-cpp/my_app examples/cpp/config.yaml /path/to/sequences/00/image_2/*.png
```

The [sample config](config.yaml) covers KITTI sequences 00–02. For another sequence, use its [KITTI config](../../cli/KITTI_configs/rectified).

For your own images, set the camera intrinsics, height in meters, and frame rate. Add distortion coefficients for unrectified images. Keep `pixel_format: "bgr"` and pass the files in time order.
