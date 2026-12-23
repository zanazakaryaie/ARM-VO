#pragma once

#include "ARM_VO.hpp"
#include "KeypointDetector.hpp"
#include "LoopPoseEstimator.hpp"

namespace armvo
{

/// @brief Inputs for one output pose. An empty descriptor denotes a skipped frame.
struct BackendFrame
{
    Pose previousFromCurrent{cv::Matx33f::eye(), cv::Matx31f::zeros()};
    cv::Mat descriptor;
    cv::Mat gray;
    std::vector<Keypoint> corners;
    std::vector<LoopTrack> tracks;
};

/// @brief Processes one odometry sequence and publishes corrected camera-to-world poses.
class Backend
{
public:
    /// @brief Starts a sequence with the specified camera calibration.
    explicit Backend(const CameraConfig& camera);

    Backend(const Backend&) = delete;
    Backend& operator=(const Backend&) = delete;

    /// @brief Transfers an observation and returns the current pose including completed corrections.
    /// @pre Submit initialization first, then one frame per successful or skipped update.
    ///      Submitted image and descriptor storage must not be modified afterwards.
    Pose submit(BackendFrame frame);

    /// @brief Registers a correction callback or clears it with an empty function.
    void setTrajectoryUpdateCallback(ArmVo::TrajectoryUpdateCallback callback);

    /// @brief Waits for all submitted frames and callbacks and propagates any worker exception.
    void wait();

private:
    class Impl;
    std::shared_ptr<Impl> mImpl;
};

} // namespace armvo
