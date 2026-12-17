# CI dependency images

`ci.yaml` uses native x86_64 and ARM64 runners. Each pulls
`ghcr.io/<owner>/<repo>/ci-deps:<arch>-<dependency-hash>`, or builds it when unavailable.
The hash covers the image recipe and dependency CMake files. Only successful
master runs publish images; PRs can build missing images without publishing them.

Both images build ncnn, Catch2, and GTSAM through `3rd-party`. The ARM64 image also
builds OpenCV from source. The x86_64 image uses ROS 2 Humble on Ubuntu 22.04
so ARM-VO and `cv_bridge` link to the same system OpenCV. The x86_64 job
also compiles and links the ROS 2 example with colcon.
