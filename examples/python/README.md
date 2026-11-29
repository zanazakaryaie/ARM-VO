# Python example

Read image files in order and print the camera rotation and position for each frame.

Install the [ARM-VO build dependencies](../../README.md#build-and-install) and the following Python dependencies.

```bash
sudo apt install python3-dev pybind11-dev python3-numpy python3-opencv
```

From the repository root, build the Python bindings and run the example.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_PYTHON_BINDINGS=ON
cmake --build build --parallel
PYTHONPATH="$PWD/build/python" python3 examples/python/example.py \
  examples/python/config.yaml /path/to/sequences/00/image_2/*.png
```

The [sample config](config.yaml) covers KITTI sequences 00–02. For another sequence, use its [KITTI config](../../cli/KITTI_configs/rectified).

For your own images, set the camera intrinsics, height in meters, and frame rate. Add distortion coefficients for unrectified images. Keep `pixel_format: "bgr"` and pass the files in time order.
