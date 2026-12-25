#pragma once

#include "KeypointDetector.hpp"
#include "LoopPoseEstimator.hpp"

#include <cstddef>
#include <memory>
#include <optional>
#include <vector>

namespace armvo
{

/// @brief Detects revisits using frame descriptor similarity and geometric verification of BRIEF matches.
class LoopDetector
{
public:
    /// @brief Creates a detector for a single frame sequence.
    /// @param minSimilarity Minimum cosine similarity for geometric verification, in (0, 1].
    /// @param minFrameGap Minimum separation between the two frame indices.
    /// @throws std::invalid_argument If the similarity threshold is outside (0, 1] or the gap is less than one.
    explicit LoopDetector(double minSimilarity = 0.997, int minFrameGap = 100);

    LoopDetector(const LoopDetector&) = delete;
    LoopDetector& operator=(const LoopDetector&) = delete;
    LoopDetector(LoopDetector&&) noexcept = default;
    LoopDetector& operator=(LoopDetector&&) noexcept = default;

    /// @brief Checks the current frame against the eligible past frame with the highest cosine similarity.
    /// @param descriptor Finite, nonzero, fixed-length @c CV_32FC1 row. An empty row skips the frame
    ///                   and advances the observation index.
    /// @param gray Grayscale @c CV_8UC1 image.
    /// @param corners FAST keypoints detected in @p gray.
    /// @param tracks Consecutive-frame tracks ending in this image, empty on initialization.
    /// @param previousFromCurrent Metric transform to the preceding accepted camera.
    /// @param estimator Pose estimator calibrated for this camera.
    /// @return The first reliable loop constraint in a consecutive run of matches, otherwise @c std::nullopt.
    /// @throws std::invalid_argument If a non-skipped observation has an invalid descriptor or image,
    ///                               or if the frame resolution changes.
    std::optional<PoseConstraint> observe(const cv::Mat& descriptor, const cv::Mat& gray,
                                          const std::vector<Keypoint>& corners,
                                          const std::vector<LoopTrack>& tracks, const Pose& previousFromCurrent,
                                          const LoopPoseEstimator& estimator);

    /// @brief Allow the next match to be reported if the last loop was rejected.
    void rejectLoop();

private:
    class Impl;
    std::shared_ptr<Impl> mImpl;
};

}
