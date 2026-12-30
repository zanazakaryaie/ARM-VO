# ARM-VO

ARM-VO is an efficient monocular visual odometry library for ground vehicles. Scale recovery requires a visible road or terrain and a known, fixed camera height. NEON intrinsics and multithreading accelerate keypoint detection and tracking.

## Results on KITTI dataset

| Sequence 05 | Sequence 07 | Sequence 10 |
|:---:|:---:|:---:|
| <img src="docs/assets/Sequence5.png" width="100%"> | <img src="docs/assets/Sequence7.png" width="100%"> | <img src="docs/assets/Sequence10.png" width="100%"> |

## What's new in v2?
- Results are deterministic
- Scale estimation is more accurate
- Camera pitch angle is no longer required (providing camera height is enough)
- RGB and BGR inputs are supported
- Distorted images are supported
- Keypoint tracking is faster by re-using KLT pyramids
- Motion estimation is more robust in dynamic environments
- Optional loop closure corrects drift when you revisit a place
- The API and the implementation are much cleaner
- Added Python bindings
- Enabled x86 to simplify development
- Added CI
- Updated the ROS 1 node to ROS 2

## Build and install

You'll need a C++17 compiler and CMake 3.20 or newer. ARM-VO uses OpenCV 4.5+ and either ncnn or TensorRT 8.6.x. Only loop closure needs GTSAM 4.3+.

CMake looks for installed libraries first. It can download and build OpenCV, ncnn and GTSAM if needed. On Ubuntu, start with the build dependencies.

```bash
sudo apt install build-essential git cmake pkg-config libprotobuf-dev protobuf-compiler
```

Then build and install ARM-VO:

```bash
git clone https://github.com/zanazakaryaie/ARM-VO.git
cd ARM-VO
mkdir build && cd build
cmake -DCMAKE_BUILD_TYPE=Release ..
make -j$(nproc)
sudo make install
sudo ldconfig
cd ..
```

Keep the build directory so you can [uninstall ARM-VO](#uninstall) later.

#### Build Options

| Option | Default | Purpose | Extra dependencies |
|---|---|---|---|
| `ENABLE_LOOP_CLOSURE` | `ON` | Build loop closure support. Set to `OFF` to skip GTSAM entirely. | GTSAM 4.3+ when enabled |
| `INFERENCE_BACKEND` | `AUTO` | Choose `NCNN` or `TENSORRT`. `AUTO` prefers TensorRT when available. | `TENSORRT` requires an installed TensorRT 8.6.x with `trtexec`, the CUDA toolkit and a compatible GPU at build time. |
| `SEG_WIDTH` | `640` | Segmentation input width in pixels, a positive multiple of 32 | None |
| `SEG_HEIGHT` | `320` | Segmentation input height in pixels, a positive multiple of 32 | None |
| `SEG_PRECISION` | `fp32` | Segmentation model precision, either `fp32` or `fp16` | None |
| `BUILD_TOOLS` | `ON` | Visualization, evaluation, and model conversion utilities | None |
| `BUILD_CLI` | `ON` | Command-line tools; requires `BUILD_TOOLS=ON` | None |
| `BUILD_PYTHON_BINDINGS` | `OFF` | Python API | `python3 -m pip install pybind11 numpy` |
| `BUILD_TESTS` | `OFF` | Unit tests | Catch2 v2.13.10: automatically detected if available, otherwise fetched and built by CMake. |

## Run on KITTI dataset

Download the [color odometry images](https://s3.eu-central-1.amazonaws.com/avg-kitti/data_odometry_color.zip) and pick the matching [configuration](cli/KITTI_configs/rectified). These configs enable loop closure. If you built with `-DENABLE_LOOP_CLOSURE=OFF`, set `enabled: false` under `Loop_Closure` in the YAML file.

For sequence 00, run this from the repository root.

```bash
./build/cli/run_armvo --image_folder=/path/to/sequences/00/image_2 --config=cli/KITTI_configs/rectified/Seq00-02.yaml
```

To evaluate accuracy, download the [ground-truth poses](https://s3.eu-central-1.amazonaws.com/avg-kitti/data_odometry_poses.zip) and add `--gt_poses=path/to/poses/00.txt` to the above command.

The CLI reports FPS and, if you provide ground truth, accuracy. See `--help` for more options or [try these tips to improve FPS](docs/boost-armvo.md).

## Using ARM-VO in your project

Check out the short examples for [C++](examples/cpp), [Python](examples/python) and [ROS 2](examples/ros2).

## Uninstall

If you want to uninstall ARM-VO, run these commands from the build directory you used to install it.

```bash
sudo make uninstall
sudo ldconfig
```

If you also want to remove dependencies that this build installed, use the following commands instead.

```bash
sudo make uninstall-with-dependencies
sudo ldconfig
```

## Limitations
- The fixed camera height requirement makes ARM-VO unsuitable for drones and handheld cameras.
- Large rotations without translation can lose tracking.

## Notes
- ARM-VO uses [semantic segmentation](docs/segmentation.md) to estimate scale and favor keypoints on stationary objects.
- If FPS drops on a single-board computer like a Raspberry Pi, check the power supply and CPU temperature.

## For Developers
#### Repository Layout

```text
.
├── 3rd-party/       Dependency setup for OpenCV, GTSAM, ncnn, and Catch2
├── cli/             Command-line tools for running ARM-VO
├── cmake/           CMake scripts
├── docs/            Documentation and README assets
├── examples/        C++, Python, and ROS 2 examples
├── lib/             Core ARM-VO implementation and Python bindings
├── model/           BiseNetv2 model
├── tools/           Utilities for visualization, evaluation, etc.
└── CMakeLists.txt   Main CMake build file
```

#### Running Tests
If you build ARM-VO with `-DBUILD_TESTS=ON`, you can run tests from the repo root by:
```bash
 ctest --test-dir build --output-on-failure
```

## License and citation

ARM-VO is [MIT licensed](LICENSE). For academic use, please cite:

```bibtex
@article{nejad2019arm,
  title={ARM-VO: an efficient monocular visual odometry for ground vehicles on ARM CPUs},
  author={Nejad, Zana Zakaryaie and Ahmadabadian, Ali Hosseininaveh},
  journal={Machine Vision and Applications},
  volume={30},
  number={6},
  pages={1061--1070},
  year={2019},
  publisher={Springer}
}
```

## TODOs
- Increase test coverage
- Add redundancy for scale estimation (e.g. object priors)
- Support Bazel
