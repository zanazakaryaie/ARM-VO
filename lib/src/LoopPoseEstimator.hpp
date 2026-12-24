#pragma once

#include "PoseGraphOptimizer.hpp"

#include <memory>
#include <optional>

namespace armvo
{

/// @brief Pixel locations of a feature tracked between consecutive accepted views.
struct LoopTrack
{
    cv::Point2f previous;
    cv::Point2f current;
};

/// @brief Estimates metric loop constraints from tracked features matched to an earlier view.
class LoopPoseEstimator
{
public:
    /// @brief Uses the same calibration as the odometry frontend.
    explicit LoopPoseEstimator(const CameraConfig& camera);

    /// @brief Estimates the transform from the current camera to the matched camera.
    /// @param previousFromCurrent Metric odometry from the current to the previous camera.
    /// @param tracks Tracked features in original image coordinates.
    /// @param matched Corresponding pixels in the matched frame, in track order.
    /// @return A metric constraint or no value if the geometry is unreliable.
    /// @note Translation inherits the scale of @p previousFromCurrent. The reported standard deviations
    ///       assume two-pixel image noise and exclude uncertainty in the odometry and triangulated depths.
    std::optional<PoseConstraint> estimate(std::size_t matchedIndex, std::size_t currentIndex,
                                           const Pose& previousFromCurrent,
                                           const std::vector<LoopTrack>& tracks,
                                           const std::vector<cv::Point2f>& matched) const;

private:
    class Impl;
    std::shared_ptr<Impl> mImpl;
};

} // namespace armvo
