# How to speed up ARM-VO

I'd try these in order, one at a time. Run the same sequence with `--display=false` and compare throughput FPS. If you have ground truth, use `--gt_poses` to see how each change affects accuracy.

## 1. Try FP16

If your hardware supports fast FP16, you can often speed up segmentation with little change in accuracy. Rebuild from the repository root.

```bash
cmake -S . -B build -DSEG_PRECISION=fp16
cmake --build build -j"$(nproc)"
```

## 2. Lower the segmentation resolution

Try 512×256 instead of the default 640×320. You can keep your camera images at full resolution.

```bash
cmake -S . -B build -DSEG_WIDTH=512 -DSEG_HEIGHT=256
cmake --build build -j"$(nproc)"
```

Keep both dimensions divisible by 32. If the model starts missing patches of road, [scale estimation](scale-estimation.md) can suffer.

## 3. Turn off loop closure

If you rarely revisit the same place, try this in your config file. No rebuild is needed.

```yaml
Loop_Closure:
  enabled: false
```

Loop closure runs in the background, so the FPS gain may be small. If you do loop back, ARM-VO won't correct the drift that built up along the way.

## 4. Track fewer keypoints

Try lowering `num_points` under `Keypoint_Detector` from 500 to 400. You may only save a little time. ARM-VO needs at least 200 tracked points, and some get lost between frames. Set the limit too low and tracking can fail.
