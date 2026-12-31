# How to speed up ARM-VO?

You could use the following tips to make ARM-VO run faster. To try each one, run the same sequence and compare throughput FPS. If you have ground truth, use `--gt_poses` to see how each change affects accuracy.

## 1. Try FP16

ARM-VO uses fp32 for segmentation by default. If your hardware supports fast FP16, you can often speed up segmentation with little change in accuracy. All you need to do is to rebuild the project by passing ```-DSEG_PRECISION=fp16```.

## 2. Lower the segmentation resolution

If fp16 doesn't provide enough gain, try a lower segmentation resolution (e.g. 512×256 instead of the default 640×320). All you need to do is to rebuild the project by passing ```-DSEG_WIDTH``` and ```-DSEG_HEIGHT```. Note that you have to keep both dimensions divisible by 32. Very small values can cause failures in scale estimation!

## 3. Turn off loop closure

If you rarely revisit the same place, try this in your config file. No rebuild is needed.

```yaml
Loop_Closure:
  enabled: false
```

Loop closure runs in the background, so the FPS gain may be small.

## 4. Track fewer keypoints

Try lowering `num_points` under `Keypoint_Detector` from 500 to 400. You may only save a little time though. Using values less than 300 will make the pipeline very fragile.