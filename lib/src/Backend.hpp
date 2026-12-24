#pragma once

#include "ARM_VO.hpp"
#include "KeypointDetector.hpp"
#include "LoopPoseEstimator.hpp"

#include <optional>

namespace armvo
{

/// @brief One accepted odometry pose. An empty descriptor disables matching for this pose.
struct BackendFrame
{
    Pose previousFromCurrent{cv::Matx33f::eye(), cv::Matx31f::zeros()};
    /// Undistorted pixel pairs and the final odometry inlier mask, independent of loop matching.
    std::vector<cv::Point2f> previousPoints;
    std::vector<cv::Point2f> currentPoints;
    cv::Mat inlierMask;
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
    /// @param frame An accepted observation, or std::nullopt for a skipped output.
    /// @pre Submit initialization first, then one frame per successful or skipped update.
    ///      Submitted image and descriptor storage must not be modified afterwards.
    Pose submit(std::optional<BackendFrame> frame);

    /// @brief Registers a correction callback or clears it with an empty function.
    void setTrajectoryUpdateCallback(ArmVo::TrajectoryUpdateCallback callback);

    /// @brief Waits for all submitted frames and callbacks and propagates any worker exception.
    void wait();

private:
    class Impl;
    std::shared_ptr<Impl> mImpl;
};

} // namespace armvo
