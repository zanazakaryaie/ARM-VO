## 1- Why does ARM-VO need semantic segmentation?
ARM-VO benefits from the segmentation network in 3 ways:

### 1.1 Scale Estimation

Scale estimation is done by:

- Fitting a plane to keypoints on visible road or terrain
- Computing the camera height above the fitted plane (let's call it H)
- Dividing the actual camera height above ground (provided by user) to H

Estimating the ground plane is the real challenge here. ARM-VO 1 used some heuristics to find the road plane via the triangulated 3D points. But the relative position of frames in a forward-looking camera is not ideal for triangulation and the ill-posed geometry often induces large errors in the triangulated points. ARM-VO 2 estimates the ground-plane homography directly in image space using keypoints that semantic segmentation identifies as road or terrain.

See [scale estimation](scale-estimation.md) for further details.

### 1.2 Dynamic Scenes
Moving objects can fool the motion estimation algorithm. Even RANSAC can fail if more than half of the keypoints belong to moving objects. ARM-VO uses the segmentation map to favor static keypoints over possibly-dynamic points. Any keypoint detected on road, sidewalks, walls, buildings, etc are considered static. Keypoints detected on cars, bikes, pedestrians, etc are considered possibly-dynamic.

### 1.3 Loop Closure Detection
Although a segmentation mask itself isn't particularly useful for loop detection, intermediate layers of the DNN provide feature maps that can be used to measure similarity between frames.

## 2- What Segmentation algorithm is used?
ARM-VO uses BiSeNetV2 which is a popular model known for its runtime efficiency. Fortunately, I could find pre-trained weights on Cityscapes dataset ([link](https://github.com/CoinCheung/BiSeNet)) and results on KITTI are good enough.