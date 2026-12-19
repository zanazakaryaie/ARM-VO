#pragma once

#include <vector>
#include <cstdint>
#include <memory>

#include <opencv2/core/mat.hpp>
#include <opencv2/core/types.hpp>

#include "KeypointDetector.hpp"

namespace armvo
{

/// @brief Partitions an image into non-overlapping cells numbered in row-major order.
class NonOverlappingGrid
{
public:

    /// @brief Creates a grid covering the image.
    /// @param height Grid height in pixels
    /// @param width Grid width in pixels
    /// @param numRows Number of grid rows
    /// @param numCols Number of grid columns
    NonOverlappingGrid(uint32_t height, uint32_t width, uint32_t numRows, uint32_t numCols);

    /// @brief Returns the total number of cells in the grid.
    uint32_t getNumCells() const;

    /// @brief Locates a keypoint in the grid.
    /// @param kpt Keypoint inside the image bounds.
    /// @return Zero-based index of the cell containing @p kpt.
    uint32_t findCellId(const Keypoint& kpt) const;

private:
    class Impl;
    std::shared_ptr<Impl> mImpl;
};

/// @brief Samples detector keypoints by semantic mask, image grid, and spatial diversity
class KeypointSampler
{
public:

    /// @brief Creates a sampler with a deterministic shuffle seed.
    KeypointSampler();

    /// @brief Samples points using a binary mask
    /// @details Points that satisfy the mask are ranked by response before farthest-point sampling is applied
    /// @param keypoints Detected keypoints from KeypointDetector
    /// @param mask Binary mask where accepted pixels are 255 and rejected pixels are 0
    /// @param numPoints Desired number of sampled points
    /// @return Sampled point coordinates
    /// @note The function returns fewer than @a numPoints when too few keypoints fall inside positive mask regions
    std::vector<cv::Point2f> run(const std::vector<Keypoint>& keypoints, const cv::Mat& mask, uint32_t numPoints);

    /// @brief Selects the strongest keypoints in each cell by detector response.
    /// @param keypoints Keypoints inside the grid, with finite response scores.
    /// @param grid Non-overlapping image cells.
    /// @param numPoints Total point budget divided equally among cells, rounding down.
    /// @return Sampled point coordinates. Unused slots in sparse cells remain unfilled.
    std::vector<cv::Point2f> run(const std::vector<Keypoint>& keypoints, const NonOverlappingGrid& grid, uint32_t numPoints);

    /// @brief Samples keypoints uniformly across an image grid
    /// @details Each cell keeps the strongest responses after adding a score bonus to static points.
    /// @param keypoints Detected keypoints from KeypointDetector
    /// @param grid Non-overlapping image cells
    /// @param staticMask Binary mask where static pixels are 255 and dynamic pixels are 0
    /// @param numPoints Desired number of sampled points
    /// @return Sampled point coordinates
    /// @note The function can return fewer than @a numPoints when @a numPoints is not divisible by the number of grid cells
    std::vector<cv::Point2f> run(const std::vector<Keypoint>& keypoints, NonOverlappingGrid& grid, const cv::Mat& staticMask, uint32_t numPoints);

private:
    class Impl;
    std::shared_ptr<Impl> mImpl;
};

} // namespace armvo
