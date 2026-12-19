#pragma once

#include <memory>
#include <vector>

#include <opencv2/core/mat.hpp>

namespace armvo
{

/// @brief Computes fixed-orientation 256-bit BRIEF descriptors.
class BriefDescriptor
{
public:
    /// @brief Creates an extractor that reuses its smoothing buffer across frames.
    BriefDescriptor();

    /// @brief Computes one descriptor per keypoint in input order.
    /// @param gray Grayscale image of type @c CV_8UC1.
    /// @param points Keypoint coordinates in pixels.
    /// @pre Each point must be at least @ref BORDER pixels from every image edge.
    /// @return A @c CV_8UC1 matrix with one 32-byte row per point.
    cv::Mat compute(const cv::Mat& gray, const std::vector<cv::Point2f>& points);

    /// @brief Minimum image margin in pixels for the sampling pattern and smoothing kernel.
    static constexpr int BORDER = 28;

private:
    class Impl;
    std::shared_ptr<Impl> mImpl;
};

} // namespace armvo
