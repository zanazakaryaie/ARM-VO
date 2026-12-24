#include "LoopPoseEstimator.hpp"

#include <algorithm>
#include <cmath>
#include <opencv2/calib3d.hpp>

namespace armvo
{

namespace
{
constexpr std::size_t minInliers = 12;
constexpr float minParallaxSquared = 3.0f * 3.0f;
constexpr float maxTriangulationErrorSquared = 1.5f * 1.5f;
constexpr float maxReprojectionError = 3.0f;

cv::Matx34f projection(const Pose& pose)
{
    cv::Matx34f result;
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 3; ++j)
        {
            result(i, j) = pose.rotation(i, j);
        }
        result(i, 3) = pose.translation(i);
    }
    return result;
}
} // namespace

class LoopPoseEstimator::Impl
{
    cv::Matx33f mK;
    cv::Mat mDistortion;

    float pixelDistanceSquared(const cv::Point2f& normalizedDelta) const
    {
        const cv::Point2f pixels(mK(0, 0) * normalizedDelta.x, mK(1, 1) * normalizedDelta.y);
        return pixels.dot(pixels);
    }

public:
    explicit Impl(const CameraConfig& camera) : mK(camera.intrinsics)
    {
        if (camera.distortions)
        {
            mDistortion = camera.distortions->clone();
        }
    }

    std::optional<PoseConstraint> estimate(std::size_t matchedIndex, std::size_t currentIndex,
                                           const Pose& motion, const std::vector<LoopTrack>& tracks,
                                           const std::vector<cv::Point2f>& matched) const
    {
        if (tracks.size() < minInliers || tracks.size() != matched.size() || cv::norm(motion.translation) < 1e-4)
        {
            return std::nullopt;
        }

        std::vector<cv::Point2f> previous, current;
        previous.reserve(tracks.size());
        current.reserve(tracks.size());
        for (const auto& track : tracks)
        {
            previous.push_back(track.previous);
            current.push_back(track.current);
        }
        cv::undistortPoints(previous, previous, mK, mDistortion);
        cv::undistortPoints(current, current, mK, mDistortion);

        // Use the current camera as the 3D origin. PnP then returns matchedFromCurrent directly.
        cv::Mat homogeneous;
        cv::triangulatePoints(cv::Matx34f::eye(), projection(motion), current, previous, homogeneous);
        std::vector<cv::Point3f> objects;
        std::vector<cv::Point2f> pixels;
        for (int i = 0; i < homogeneous.cols; ++i)
        {
            const float w = homogeneous.at<float>(3, i);
            if (std::abs(w) < 1e-7f)
            {
                continue;
            }
            const cv::Matx31f x(homogeneous.at<float>(0, i) / w, homogeneous.at<float>(1, i) / w,
                                homogeneous.at<float>(2, i) / w);
            const auto rotated = motion.rotation * x;
            const auto y = rotated + motion.translation;
            if (!(x(2) > 0 && y(2) > 0 && rotated(2) > 0))
            {
                continue;
            }
            const cv::Point2f first(x(0) / x(2), x(1) / x(2));
            const cv::Point2f second(y(0) / y(2), y(1) / y(2));
            const cv::Point2f rotationOnly(rotated(0) / rotated(2), rotated(1) / rotated(2));
            // Very small parallax makes depth too sensitive to subpixel tracking noise.
            if (pixelDistanceSquared(second - rotationOnly) < minParallaxSquared ||
                pixelDistanceSquared(first - current[i]) > maxTriangulationErrorSquared ||
                pixelDistanceSquared(second - previous[i]) > maxTriangulationErrorSquared)
            {
                continue;
            }
            objects.emplace_back(x(0), x(1), x(2));
            pixels.push_back(matched[i]);
        }
        if (objects.size() < minInliers)
        {
            return std::nullopt;
        }

        cv::Mat rvec, tvec;
        std::vector<int> inliers;
        if (!cv::solvePnPRansac(objects, pixels, mK, mDistortion, rvec, tvec, false, 100,
                                maxReprojectionError, 0.99, inliers, cv::SOLVEPNP_EPNP) ||
            inliers.size() < minInliers || inliers.size() * 2 < objects.size() ||
            !cv::checkRange(rvec) || !cv::checkRange(tvec))
        {
            return std::nullopt;
        }

        const auto correspondenceCount = objects.size();
        if (inliers.size() < correspondenceCount)
        {
            // Compact in place without overwriting a correspondence still needed by LM.
            std::sort(inliers.begin(), inliers.end());
            for (std::size_t i = 0; i < inliers.size(); ++i)
            {
                objects[i] = objects[inliers[i]];
                pixels[i] = pixels[inliers[i]];
            }
            objects.resize(inliers.size());
            pixels.resize(inliers.size());
        }
        cv::solvePnPRefineLM(objects, pixels, mK, mDistortion, rvec, tvec);
        if (!cv::checkRange(rvec) || !cv::checkRange(tvec))
        {
            return std::nullopt;
        }

        Pose pose;
        cv::Mat rotation;
        cv::Rodrigues(rvec, rotation);
        rotation.convertTo(pose.rotation, CV_32F);
        tvec.convertTo(pose.translation, CV_32F);
        std::vector<cv::Point2f> projected;
        cv::Mat jacobian;
        cv::projectPoints(objects, rvec, tvec, mK, mDistortion, projected, jacobian);
        cv::Mat information = cv::Mat::zeros(6, 6, CV_64F);
        std::size_t valid = 0;
        for (int i = 0; i < static_cast<int>(objects.size()); ++i)
        {
            const auto& point = objects[i];
            const auto transformed = pose.rotation * cv::Matx31f(point.x, point.y, point.z) + pose.translation;
            const auto error = pixels[i] - projected[i];
            if (transformed(2) <= 0 || error.dot(error) > maxReprojectionError * maxReprojectionError)
            {
                continue;
            }
            const auto block = jacobian(cv::Rect(0, 2 * i, 6, 2));
            information += block.t() * block;
            ++valid;
        }
        cv::Mat covariance;
        if (valid < minInliers || valid * 2 < correspondenceCount ||
            cv::invert(information, covariance, cv::DECOMP_SVD) < 1e-10)
        {
            return std::nullopt;
        }
        // PnP treats triangulated points as fixed. The floors below limit overconfidence.
        // TODO: Propagate odometry and tracking uncertainty through triangulation into the loop constraint.
        constexpr double pixelStdDev = 2.0;
        const double rotationSigma = pixelStdDev * std::sqrt(cv::trace(covariance(cv::Rect(0, 0, 3, 3)))[0] / 3.0);
        const double translationSigma = pixelStdDev * std::sqrt(cv::trace(covariance(cv::Rect(3, 3, 3, 3)))[0] / 3.0);
        if (!(rotationSigma < 0.1 && translationSigma < 1.0))
        {
            return std::nullopt;
        }
        return PoseConstraint(matchedIndex, currentIndex, pose, std::max(0.15, translationSigma),
                              std::max(0.01, rotationSigma), PoseConstraint::Type::LoopClosure);
    }
};

LoopPoseEstimator::LoopPoseEstimator(const CameraConfig& camera) : mImpl(std::make_shared<Impl>(camera))
{
}

std::optional<PoseConstraint> LoopPoseEstimator::estimate(std::size_t matchedIndex, std::size_t currentIndex,
                                                          const Pose& previousFromCurrent,
                                                          const std::vector<LoopTrack>& tracks,
                                                          const std::vector<cv::Point2f>& matched) const
{
    return mImpl->estimate(matchedIndex, currentIndex, previousFromCurrent, tracks, matched);
}

} // namespace armvo
