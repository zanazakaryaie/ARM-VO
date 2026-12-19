#pragma once

#include "KeypointDetector.hpp"

#include <cstddef>
#include <memory>
#include <optional>
#include <vector>

namespace armvo
{

/// @brief Zero-based observation indices of a geometrically verified loop.
struct LoopMatch
{
    std::size_t frameIndex;        ///< Current frame.
    std::size_t matchedFrameIndex; ///< Earlier frame matched to the current frame.
};

/// @brief Detects revisits using frame descriptor similarity and geometric verification of BRIEF matches.
class LoopDetector
{
public:
    /// @brief Creates a detector for a single frame sequence.
    /// @param minSimilarity Minimum cosine similarity for geometric verification, in (0, 1].
    /// @param minFrameGap Minimum separation between the two frame indices.
    /// @throws std::invalid_argument If the similarity threshold is outside (0, 1] or the gap is less than one.
    explicit LoopDetector(double minSimilarity = 0.997, int minFrameGap = 100);

    /// @brief Checks the current frame against the eligible past frame with the highest cosine similarity.
    /// @param descriptor Finite, nonzero, fixed-length @c CV_32FC1 row. An empty row skips the frame
    ///                   and advances the observation index.
    /// @param gray Grayscale @c CV_8UC1 image. The first non-skipped frame sets the sequence resolution.
    /// @param corners FAST keypoints detected in @p gray.
    /// @return The first verified pair in a consecutive run of matches, otherwise @c std::nullopt.
    /// @throws std::invalid_argument If a non-skipped observation has an invalid descriptor or image,
    ///                               or if the frame resolution changes.
    /// @note History stores descriptors and sampled coordinates. The caller can reuse the image buffer on return.
    std::optional<LoopMatch> observe(const cv::Mat& descriptor, const cv::Mat& gray,
                                     const std::vector<Keypoint>& corners);

private:
    class Impl;
    std::shared_ptr<Impl> mImpl;
};

}
