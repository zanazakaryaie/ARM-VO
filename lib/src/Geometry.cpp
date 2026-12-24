#include "Geometry.hpp"
#include "Sampson.hpp"

#include <algorithm>
#include <cmath>
#include <future>
#include <memory>
#include <stdexcept>
#include <tuple>

#include <opencv2/calib3d.hpp>

namespace
{

cv::Matx34f createProjectionMatrix(const cv::Matx33f& rotation, const cv::Matx31f& translation)
{
    cv::Matx34f projectionMatrix;
    for (int i=0; i<3; i++)
    {
        for (int j=0; j<3; j++)
        {
            projectionMatrix(i, j) = rotation(i, j);
        }
    }
    for (int i=0; i<3; i++)
    {
        projectionMatrix(i, 3) = translation(i);
    }
    return projectionMatrix;
}

cv::Matx33f convertMat(cv::Mat src)
{
    cv::Matx33f dst;
    const double* const srcPtr = src.ptr<double>();
    for (uint8_t i=0; i<9; i++)
    {
        dst.val[i] = static_cast<float>(srcPtr[i]);
    }
    return dst;
}

}

namespace armvo
{

MotionUncertainty estimateMotionUncertainty(const cv::Matx33d& inverseIntrinsics, const Pose& targetFromSource,
                                            const std::vector<cv::Point2f>& source,
                                            const std::vector<cv::Point2f>& target, const cv::Mat& mask)
{
    if (source.size() != target.size() || mask.total() != source.size() ||
        (!source.empty() && (mask.type() != CV_8UC1 || !mask.isContinuous())))
    {
        throw std::invalid_argument("Expected paired pixels and a contiguous byte mask");
    }

    constexpr double relativeScaleStdDev = 0.05;
    constexpr double minTranslationStdDev = 0.01; // metres
    constexpr double fallbackRotationStdDev = 0.003; // radians
    const auto& t = targetFromSource.translation;
    const double distance = cv::norm(t);
    if (source.empty() || distance == 0)
    {
        return {std::max(minTranslationStdDev, relativeScaleStdDev * distance), fallbackRotationStdDev};
    }

    const cv::Vec3d direction = cv::Vec3d(t(0), t(1), t(2)) / distance;
    const auto model = Sampson::makeModel(inverseIntrinsics, cv::Matx33d(targetFromSource.rotation), direction);
    auto normalMatrix = cv::Matx<double, 5, 5>::zeros();
    double squaredError = 0;
    int count = 0;
    for (std::size_t i = 0; i < source.size(); ++i)
    {
        if (!mask.data[i])
        {
            continue;
        }
        const auto sample = Sampson::linearize(model, source[i], target[i]);
        if (!sample)
        {
            continue;
        }
        squaredError += sample->squaredError;
        ++count;
        // Accumulate the lower triangle of J^T J in pixels squared per radian squared.
        for (int j = 0; j < 5; ++j)
        {
            const double weighted = sample->weight * sample->row[j];
            for (int k = 0; k <= j; ++k)
            {
                normalMatrix(j, k) += weighted * sample->row[k];
            }
        }
    }

    // Inlier selection truncates the residual distribution. Keep a subpixel noise floor.
    constexpr double minPixelStdDev = 0.25;
    const double pixelVariance = std::max(minPixelStdDev * minPixelStdDev, squaredError / std::max(1, count - 5));

    // Approximate local precision at the recovered motion: J^T J / pixelVariance + priorPrecision * I.
    // The weak angular prior bounds uncertainty in directions the images cannot constrain.
    constexpr double priorStdDev = 1.0; // radians
    constexpr double priorPrecision = 1.0 / (priorStdDev * priorStdDev);
    const double pixelPrecision = 1.0 / pixelVariance;
    cv::Matx<double, 5, 5> information;
    for (int j = 0; j < 5; ++j)
    {
        information(j, j) = normalMatrix(j, j) * pixelPrecision + priorPrecision;
        for (int k = 0; k < j; ++k)
        {
            information(j, k) = information(k, j) = normalMatrix(j, k) * pixelPrecision;
        }
    }
    bool invertible = false;
    const auto covariance = information.inv(cv::DECOMP_CHOLESKY, &invertible);
    const double rotationVariance = (covariance(0, 0) + covariance(1, 1) + covariance(2, 2)) / 3;

    // For t = scale * direction, assume independent scale and direction errors.
    // Average the longitudinal and two transverse variances for isotropic PGO weights.
    const double relativeVariance = (relativeScaleStdDev * relativeScaleStdDev +
                                     covariance(3, 3) + covariance(4, 4)) / 3;
    if (!invertible || !(rotationVariance > 0 && relativeVariance > 0) ||
        !std::isfinite(rotationVariance) || !std::isfinite(relativeVariance))
    {
        // A failed solve must not turn into a zero-variance constraint.
        return {std::max(minTranslationStdDev, distance), priorStdDev};
    }
    return {std::max(minTranslationStdDev, distance * std::sqrt(relativeVariance)), std::sqrt(rotationVariance)};
}

cv::Matx33f estimateHomographyMatrixWithInliers(const std::vector<cv::Point2f>& points1, const std::vector<cv::Point2f>& points2, std::vector<uchar>& mask, bool accurate)
{
    cv::Mat homographyMatrixDouble;
    if (accurate)
    {
        homographyMatrixDouble = cv::findHomography(points1, points2, mask, cv::USAC_MAGSAC);
    }
    else
    {
        homographyMatrixDouble = cv::findHomography(points1, points2, cv::USAC_FAST, 10, mask, 1500);
    }

    if (homographyMatrixDouble.empty())
    {
        throw std::runtime_error("Failed to compute homography matrix");
    }
    return convertMat(homographyMatrixDouble);
}

cv::Matx33f estimateFundamentalMatrix(const std::vector<cv::Point2f>& points1, const std::vector<cv::Point2f>& points2, float reprojectionError, cv::Mat& mask)
{
    constexpr int METHOD = cv::FM_RANSAC;
    constexpr double CONFIDENCE = 0.99;
    cv::Mat fundamentalMatrixDouble = cv::findFundamentalMat(points1, points2, mask, METHOD, reprojectionError, CONFIDENCE);
    if (fundamentalMatrixDouble.empty())
    {
        throw std::runtime_error("Failed to compute fundamental matrix");
    }
    return convertMat(fundamentalMatrixDouble);
}

cv::Matx33f estimateHomographyMatrix(const std::vector<cv::Point2f>& points1, const std::vector<cv::Point2f>& points2)
{
    std::vector<uchar> mask;
    static const bool accurate = false;
    return estimateHomographyMatrixWithInliers(points1, points2, mask, accurate);
}

std::vector<cv::Point2f> undistortPoints(const std::vector<cv::Point2f>& points, const cv::Matx33f& intrinsics, const cv::Mat& distortions)
{
    if (points.empty())
    {
        return {};
    }
    std::vector<cv::Point2f> undistortedPoints;
    cv::undistortPoints(points, undistortedPoints, intrinsics, distortions, cv::noArray(), intrinsics);
    return undistortedPoints;
}

class GRIC::Impl
{
public:
    Impl() = default;

    float calculateFcost(const std::vector<cv::Point2f>& points0,
                          const std::vector<cv::Point2f>& points1,
                          const cv::Matx33f& fundamentalMatrix,
                          float sigma)
    {
        const std::vector<float> residuals = Sampson::distanceSquaredF(fundamentalMatrix, points0, points1);
        return calculateCost(residuals, sigma, false);
    }

    float calculateHcost(const std::vector<cv::Point2f>& points0,
                          const std::vector<cv::Point2f>& points1,
                          const cv::Matx33f& homographyMatrix,
                          float sigma)
    {
        const std::vector<float> residuals = Sampson::distanceSquaredH(homographyMatrix, points0, points1);
        return calculateCost(residuals, sigma, true);
    }

private:

    float calculateCost(const std::vector<float>& residuals, float sigma, bool isHomography)
    {
        const int R = 4; // data dimension (image point pairs)
        const float invSigmaSquared = 1.0/(sigma*sigma);

        int K = 7; // number of parameters
        int D = 3; // dimension of the manifold
        if (isHomography)
        {
            K = 8;
            D = 2;
        }

        const float lam3RD = 2.0*(R-D);

        float sum = 0.0f;
        for (const float res : residuals)
        {
            sum += std::min(res*invSigmaSquared, lam3RD);
        }

        const int n = residuals.size();
        sum += n*D*log((float)R) + K*log((float)(R*n));

        return sum;
    }
};

class MotionEstimator::Impl
{
    const cv::Matx33f mCameraMatrix;
    const cv::Matx33f mCameraMatrixTransposed;

public:
    Impl(const cv::Matx33f& cameraMatrix) : mCameraMatrix(cameraMatrix), mCameraMatrixTransposed(cameraMatrix.t()) {}

    Pose estimate(const cv::Matx33f& fundamentalMatrix, const std::vector<cv::Point2f>& points1, const std::vector<cv::Point2f>& points2, const cv::Mat &mask)
    {
        const cv::Matx33f essentialMatrix = mCameraMatrixTransposed * fundamentalMatrix * mCameraMatrix;
        const auto [R1, R2, t] = decomposeEssentialMatrix(essentialMatrix);

        const auto normalizedPoints1 = normalizePoints(points1);
        const auto normalizedPoints2 = normalizePoints(points2);

        std::future<uint32_t> cheiralCheck1 = std::async(std::launch::async, &Impl::cheiralCheck, R1, t, std::cref(normalizedPoints1), std::cref(normalizedPoints2), std::cref(mask));
        std::future<uint32_t> cheiralCheck2 = std::async(std::launch::async, &Impl::cheiralCheck, R2, t, std::cref(normalizedPoints1), std::cref(normalizedPoints2), std::cref(mask));
        std::future<uint32_t> cheiralCheck3 = std::async(std::launch::async, &Impl::cheiralCheck, R1, -t, std::cref(normalizedPoints1), std::cref(normalizedPoints2), std::cref(mask));
        const auto goodness4 = cheiralCheck(R2, -t, normalizedPoints1, normalizedPoints2, mask);

        const uint32_t goodness1 = cheiralCheck1.get();
        const uint32_t goodness2 = cheiralCheck2.get();
        const uint32_t goodness3 = cheiralCheck3.get();

        if (goodness1 >= goodness2 && goodness1 >= goodness3 && goodness1 >= goodness4)
        {
            return {R1, t};
        }
        else if (goodness2 >= goodness1 && goodness2 >= goodness3 && goodness2 >= goodness4)
        {
            return {R2, t};
        }
        else if (goodness3 >= goodness1 && goodness3 >= goodness2 && goodness3 >= goodness4)
        {
            return {R1, -t};
        }
        else
        {
            return {R2, -t};
        }
    }

    std::vector<cv::Point2f> normalizePoints(const std::vector<cv::Point2f>& points) const
    {
        const float& fx = mCameraMatrix(0,0);
        const float& cx = mCameraMatrix(0,2);
        const float& fy = mCameraMatrix(1,1);
        const float& cy = mCameraMatrix(1,2);

        std::vector<cv::Point2f> normalizedPoints;
        normalizedPoints.reserve(points.size());
        for (const auto& point : points)
        {
            normalizedPoints.emplace_back((point.x - cx)/fx, (point.y - cy)/fy);
        }
        return normalizedPoints;
    }

    static std::tuple<cv::Matx33f, cv::Matx33f, cv::Matx31f> decomposeEssentialMatrix(const cv::Matx33f& essentialMatrix)
    {
        cv::Matx33f U, Vt;
        cv::Vec3f D;
        cv::SVD::compute(essentialMatrix, D, U, Vt, cv::SVD::MODIFY_A | cv::SVD::FULL_UV);

        if (cv::determinant(U) < 0)
        {
            U *= -1.;
        }

        if (cv::determinant(Vt) < 0)
        {
            Vt *= -1.;
        }

        static const cv::Matx33f W(0, 1, 0, -1, 0, 0, 0, 0, 1);
        static const cv::Matx33f WTransposed = W.t();

        cv::Matx33f R1 = U * W * Vt;
        cv::Matx33f R2 = U * WTransposed * Vt;
        cv::Matx31f t = U.col(2) * 1.0;
        return {R1, R2, t / cv::norm(t)};
    }


    static uint32_t cheiralCheck(const cv::Matx33f& rotation,
                                 const cv::Matx31f& translation,
                                 const std::vector<cv::Point2f>& points1,
                                 const std::vector<cv::Point2f>& points2,
                                 const cv::Mat& mask)
    {
        static const cv::Matx34f projectionMatrix0 = cv::Matx34f::eye();
        const cv::Matx34f projectionMatrix1 = createProjectionMatrix(rotation, translation);
        cv::Mat Q;
        cv::triangulatePoints(projectionMatrix0, projectionMatrix1, points1, points2, Q);

        cv::Mat mask1 = Q.row(2).mul(Q.row(3)) >= 0;
        Q.row(0) /= Q.row(3);
        Q.row(1) /= Q.row(3);
        Q.row(2) /= Q.row(3);
        Q.row(3) /= Q.row(3);

        // Filter distant points because their depth may flip sign near infinity.
        constexpr float DIST = 50.0;
        mask1 = (Q.row(2) <= DIST) & mask1;
        Q = projectionMatrix1 * Q;
        mask1 = (Q.row(2) >= 0) & mask1;
        mask1 = (Q.row(2) <= DIST) & mask1;

        mask1 = mask1.t();

        cv::bitwise_and(mask, mask1, mask1);

        return cv::countNonZero(mask1);
    }
};


GRIC::GRIC()
{
    mImpl = std::make_shared<Impl>();
}

float GRIC::calculateFcost(const std::vector<cv::Point2f>& points0,
                            const std::vector<cv::Point2f>& points1,
                            const cv::Matx33f& fundamentalMatrix,
                            float sigma)
{
    return mImpl->calculateFcost(points0, points1, fundamentalMatrix, sigma);
}

float GRIC::calculateHcost(const std::vector<cv::Point2f>& points0,
                            const std::vector<cv::Point2f>& points1,
                            const cv::Matx33f& homographyMatrix,
                            float sigma)
{
    return mImpl->calculateHcost(points0, points1, homographyMatrix, sigma);
}

MotionEstimator::MotionEstimator(const cv::Matx33f& cameraMatrix)
{
    mImpl = std::make_shared<Impl>(cameraMatrix);
}

Pose MotionEstimator::estimate(const cv::Matx33f& fundamentalMatrix, const std::vector<cv::Point2f>& points1, const std::vector<cv::Point2f>& points2, const cv::Mat &mask)
{
    return mImpl->estimate(fundamentalMatrix, points1, points2, mask);
}

} // namespace armvo
