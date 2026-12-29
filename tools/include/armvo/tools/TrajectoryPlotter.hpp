#pragma once

#include <cstddef>
#include <memory>
#include <vector>

#include <armvo/Types.hpp>

namespace armvo::tools
{

/// @brief Accumulates camera poses and renders a top-down view of the X-Z plane.
/// @note Copies share history. Synchronize concurrent access whenever a caller modifies it.
class TrajectoryPlotter
{
public:
    /// @brief Starts an empty trajectory.
    /// @throws std::bad_alloc If the plotter cannot be allocated.
    TrajectoryPlotter();

    /// @brief Appends an estimated camera pose.
    /// @param pose Estimated pose for the next frame.
    /// @throws std::invalid_argument If the translation contains a non-finite coordinate.
    /// @throws std::bad_alloc If the trajectory cannot be extended.
    void submit(const armvo::Pose& pose);

    /// @brief Appends an estimated camera pose and its ground truth.
    /// @param pose Estimated pose for the next frame.
    /// @param gt Ground-truth pose for the same frame.
    /// @throws std::invalid_argument If either translation contains a non-finite coordinate.
    /// @throws std::bad_alloc If either trajectory cannot be extended.
    void submit(const armvo::Pose& pose, const armvo::Pose& gt);

    /// @brief Replaces a range of estimates while preserving ground truth.
    /// @param poses Corrected poses in frame order. An empty range has no effect.
    /// @param firstFrameIndex Zero-based index of the first submission to replace.
    /// @throws std::out_of_range If the range extends past the submitted poses.
    /// @throws std::invalid_argument If any translation contains a non-finite coordinate. History remains unchanged.
    void updateHistory(const std::vector<armvo::Pose>& poses, std::size_t firstFrameIndex = 0);

    /// @brief Draws the estimate in red, ground truth in green and the latest estimated position in meters.
    /// @return An independent 500 by 500 BGR image, black if no poses have been submitted.
    /// @throws cv::Exception If the image cannot be created or drawn.
    cv::Mat render() const;

private:
    class Impl;
    std::shared_ptr<Impl> mImpl;
};

} // namespace armvo::tools
