# How to speed up ARM-VO?

You could use the following tips to make ARM-VO run faster (try them one at a time). After each change, run the same sequence and compare throughput FPS. If you have ground truth, use `--gt_poses` to see how each change affects accuracy.

## 1. Turn off loop closure detection

If you rarely revisit the same place, try this in your config file. No rebuild is needed.

```yaml
Loop_Closure:
  enabled: false
```

Loop closure runs in the background, so the FPS gain may be small.

## 2. Try FP16

ARM-VO uses fp32 for [segmentation](segmentation.md) by default. If your hardware supports fast FP16, you can often speed up segmentation with little change in accuracy. All you need to do is to rebuild the project by passing `-DSEG_PRECISION=fp16`.

## 3. Lower the segmentation resolution

Try a lower segmentation resolution (e.g. 512×256 instead of the default 640×320). All you need to do is to rebuild the project by passing `-DSEG_WIDTH` and `-DSEG_HEIGHT`. Note that:
- You have to keep both dimensions divisible by 32.
- Very small values can cause failures in scale estimation!

## 4. Track fewer keypoints

If the previous tips don't provide enough gain, try lowering `num_points` from 500 to 400:

```yaml
Keypoint_Detector:
  num_points: 400
  # rest of the config
```

The sppedup may be small, though. Going below 300 keypoints can make ARM-VO more likely to lose tracking.