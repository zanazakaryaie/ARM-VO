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
/// @note After a worker failure, submit() and wait() rethrow it. Create a new backend to continue.
class Backend
{
public:
    /// @brief Starts a sequence with the specified camera calibration.
    explicit Backend(const CameraConfig& camera);

    /// @brief Finishes pending work unless destroyed from the callback, which cancels it.
    ~Backend();

    Backend(const Backend&) = delete;
    Backend& operator=(const Backend&) = delete;

    /// @brief Transfers an observation and returns the current pose including completed corrections.
    /// @param frame An accepted observation, or std::nullopt for a skipped output.
    /// @pre Start with identity motion. Keep submitted images, masks and descriptors unchanged.
    /// @note Blocks when the queue is full.
    /// @throws std::logic_error If called from the callback.
    Pose submit(std::optional<BackendFrame> frame);

    /// @brief Registers a correction callback or clears it with an empty function.
    /// @note The worker may still call the old callback. Keep its data alive until wait() returns.
    void setTrajectoryUpdateCallback(ArmVo::TrajectoryUpdateCallback callback);

    /// @brief Waits for all submitted frames and callbacks and propagates any worker exception.
    /// @throws std::logic_error If called from the callback.
    void wait();

private:
    class Impl;
    std::shared_ptr<Impl> mImpl;
};

} // namespace armvo
