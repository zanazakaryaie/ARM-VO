#pragma once

#include <cstddef>
#include <memory>
#include <vector>
#include <armvo/Types.hpp>

namespace armvo::tools
{

/// @brief Window plotter for image frames and estimated trajectory
/// @deprecated Use TrajectoryPlotter and display the rendered image with cv::imshow().
class [[deprecated("Use TrajectoryPlotter instead")]] Plotter
{
public:
    Plotter();

    /// @brief Adds a frame and its estimated pose
    /// @param frame Latest input frame
    /// @param pose Estimated camera pose
    void update(const cv::Mat& frame, const armvo::Pose& pose);

    /// @brief Adds a frame, its estimated pose, and its ground-truth pose
    /// @param frame Latest input frame
    /// @param pose Estimated camera pose
    /// @param gt Ground-truth camera pose
    void update(const cv::Mat& frame, const armvo::Pose& pose, const armvo::Pose& gt);

    /// @brief Replaces a contiguous range of estimated poses, preserving ground truth.
    /// @param poses Corrected poses in frame order.
    /// @param firstFrameIndex Zero-based start index in the sequence of update() calls.
    /// @throws std::out_of_range If the range extends beyond the recorded poses.
    void updateHistory(const std::vector<armvo::Pose>& poses, std::size_t firstFrameIndex = 0);

    /// @brief Plots the latest frame and camera trajectory
    /// @pre update() must have been called at least once
    void plot();

private:
    class Impl;
    std::shared_ptr<Impl> mImpl;
};

} // namespace armvo::tools
