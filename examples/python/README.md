# Python example

The python example reads image files from a folder (in order) and prints the 6-DoF camera pose for each frame.

To run it, first install the [ARM-VO build dependencies](../../README.md#build-and-install) and the following Python dependencies.

```bash
sudo apt install python3-dev pybind11-dev python3-numpy python3-opencv
```

Then, from the repository root, build the Python bindings and run the example.

```bash
mkdir -p build && cd build
cmake -DCMAKE_BUILD_TYPE=Release -DBUILD_PYTHON_BINDINGS=ON ..
make -j"$(nproc)"
cd ..
PYTHONPATH="$PWD/build/python${PYTHONPATH:+:$PYTHONPATH}" python3 examples/python/example.py \
  examples/python/config.yaml /path/to/sequences/00/image_2/*.png
```

The [sample config](config.yaml) covers KITTI sequences 00–02. For another sequence, use its [KITTI config](../../cli/KITTI_configs/rectified).

For your own images, set the camera intrinsics, height in meters, and frame rate. Add distortion coefficients for unrectified images. Keep `pixel_format: "bgr"` and pass the files in time order.
