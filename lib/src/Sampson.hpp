#pragma once

#include <array>
#include <optional>
#include <vector>

#include <opencv2/core.hpp>

namespace armvo
{

/// @brief Computes Sampson residuals and their sensitivity to relative camera motion.
class Sampson
{
public:
    Sampson() = delete;

    /// @brief Fundamental matrix and its five motion derivatives for a frame pair.
    struct Model
    {
        cv::Matx33d fundamental;
        std::array<cv::Matx33d, 5> derivatives;
    };

    /// @brief Linearization of one signed residual. Its Jacobian is sqrt(weight) times row.
    struct Linearization
    {
        double squaredError;
        double weight;
        cv::Vec<double, 5> row;
    };

    /// @brief Computes squared Sampson residuals for a fundamental matrix.
    /// @pre Both point vectors have the same size and contain corresponding pixels.
    static std::vector<float> distanceSquaredF(const cv::Matx33f& fundamentalMatrix,
                                               const std::vector<cv::Point2f>& pts0,
                                               const std::vector<cv::Point2f>& pts1);

    /// @brief Computes squared Sampson residuals for a homography.
    /// @pre Both point vectors have the same size and contain corresponding pixels.
    static std::vector<float> distanceSquaredH(const cv::Matx33f& homographyMatrix,
                                               const std::vector<cv::Point2f>& pts0,
                                               const std::vector<cv::Point2f>& pts1);

    /// @brief Creates a model to reuse for all correspondences in a frame pair.
    /// @param rotation Rotation from the source camera to the target camera.
    /// @param direction Unit translation direction in target camera coordinates.
    static Model makeModel(const cv::Matx33d& inverseIntrinsics, const cv::Matx33d& rotation,
                           const cv::Vec3d& direction);

    /// @brief Linearizes one undistorted pixel pair. Returns no value for a degenerate pair.
    static std::optional<Linearization> linearize(const Model& model, const cv::Point2f& source,
                                                  const cv::Point2f& target);
};

} // namespace armvo
