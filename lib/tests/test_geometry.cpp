#include <catch2/catch.hpp>

#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "Geometry.hpp"
#include "Sampson.hpp"

namespace
{

constexpr float kTightEps = 1e-4f;
constexpr float kEps = 1e-3f;

cv::Matx33f makeIntrinsics()
{
    return cv::Matx33f(700.0f, 0.0f, 320.0f,
                       0.0f, 710.0f, 240.0f,
                       0.0f, 0.0f, 1.0f);
}

cv::Matx33f rodrigues(const cv::Vec3f& rotationVector)
{
    cv::Matx33f rotation;
    cv::Rodrigues(rotationVector, rotation);
    return rotation;
}

cv::Matx33f skew(const cv::Vec3f& translation)
{
    return cv::Matx33f(0.0f, -translation[2], translation[1],
                       translation[2], 0.0f, -translation[0],
                       -translation[1], translation[0], 0.0f);
}

std::vector<cv::Point3f> makeNonPlanarScenePoints()
{
    std::vector<cv::Point3f> points;
    points.reserve(108);

    for (int y = 0; y < 9; y++)
    {
        for (int x = 0; x < 12; x++)
        {
            const float worldX = (static_cast<float>(x) - 5.5f) * 0.35f;
            const float worldY = (static_cast<float>(y) - 4.0f) * 0.25f;
            const float worldZ = 4.0f + 0.08f * static_cast<float>(x) +
                                 0.11f * static_cast<float>(y) +
                                 0.07f * static_cast<float>((x + y) % 3);
            points.emplace_back(worldX, worldY, worldZ);
        }
    }

    return points;
}

cv::Point2f projectPoint(const cv::Matx33f& intrinsics,
                         const cv::Point3f& point,
                         const cv::Matx33f& rotation = cv::Matx33f::eye(),
                         const cv::Vec3f& translation = cv::Vec3f(0.0f, 0.0f, 0.0f))
{
    const cv::Vec3f cameraPoint = rotation * cv::Vec3f(point.x, point.y, point.z) + translation;
    const cv::Vec3f pixel = intrinsics * cameraPoint;
    return cv::Point2f(pixel[0] / pixel[2], pixel[1] / pixel[2]);
}

std::vector<cv::Point2f> projectPoints(const cv::Matx33f& intrinsics,
                                       const std::vector<cv::Point3f>& points,
                                       const cv::Matx33f& rotation = cv::Matx33f::eye(),
                                       const cv::Vec3f& translation = cv::Vec3f(0.0f, 0.0f, 0.0f))
{
    std::vector<cv::Point2f> projected;
    projected.reserve(points.size());

    for (const auto& point : points)
    {
        projected.push_back(projectPoint(intrinsics, point, rotation, translation));
    }

    return projected;
}

cv::Matx33f makeFundamentalMatrix(const cv::Matx33f& intrinsics,
                                  const cv::Matx33f& rotation,
                                  const cv::Vec3f& translation)
{
    return intrinsics.inv().t() * skew(translation) * rotation * intrinsics.inv();
}

float dotMat(const cv::Matx33f& lhs, const cv::Matx33f& rhs)
{
    float sum = 0.0f;
    for (uint8_t i = 0; i < 9; i++)
    {
        sum += lhs.val[i] * rhs.val[i];
    }
    return sum;
}

bool sameProjectiveMatrix(cv::Matx33f lhs, cv::Matx33f rhs, float tolerance)
{
    lhs /= cv::norm(lhs);
    rhs /= cv::norm(rhs);

    if (dotMat(lhs, rhs) < 0.0f)
    {
        rhs *= -1.0f;
    }

    return cv::norm(lhs - rhs) < tolerance;
}

cv::Point2f applyHomography(const cv::Matx33f& homography, const cv::Point2f& point)
{
    const cv::Vec3f warped = homography * cv::Vec3f(point.x, point.y, 1.0f);
    return cv::Point2f(warped[0] / warped[2], warped[1] / warped[2]);
}

std::vector<cv::Point2f> makeImageGridPoints()
{
    std::vector<cv::Point2f> points;
    points.reserve(48);

    for (int y = 0; y < 6; y++)
    {
        for (int x = 0; x < 8; x++)
        {
            points.emplace_back(60.0f + 30.0f * static_cast<float>(x),
                                50.0f + 25.0f * static_cast<float>(y));
        }
    }

    return points;
}

float maxHomographyReprojectionError(const cv::Matx33f& homography,
                                     const std::vector<cv::Point2f>& source,
                                     const std::vector<cv::Point2f>& expected)
{
    float maxError = 0.0f;
    for (size_t i = 0; i < source.size(); i++)
    {
        const float error = static_cast<float>(cv::norm(applyHomography(homography, source[i]) - expected[i]));
        maxError = std::max(maxError, error);
    }
    return maxError;
}

float maxPointDistance(const std::vector<cv::Point2f>& points0, const std::vector<cv::Point2f>& points1)
{
    REQUIRE(points0.size() == points1.size());

    float maxDistance = 0.0f;
    for (size_t i = 0; i < points0.size(); i++)
    {
        const float distance = static_cast<float>(cv::norm(points0[i] - points1[i]));
        maxDistance = std::max(maxDistance, distance);
    }
    return maxDistance;
}

float dotVec(const cv::Matx31f& lhs, const cv::Matx31f& rhs)
{
    return lhs(0) * rhs(0) + lhs(1) * rhs(1) + lhs(2) * rhs(2);
}

armvo::CameraConfig makeCameraConfig()
{
    armvo::CameraConfig config;
    config.intrinsics = makeIntrinsics();
    config.fps = 10.0f;
    config.height = 1.6f;
    return config;
}

cv::Matx33f outerProduct(const cv::Matx31f& lhs, const cv::Matx31f& rhs)
{
    cv::Matx33f output;
    for (int r = 0; r < 3; r++)
    {
        for (int c = 0; c < 3; c++)
        {
            output(r, c) = lhs(r) * rhs(c);
        }
    }
    return output;
}

cv::Matx33f makePlanarPixelHomography(const armvo::CameraConfig& cameraConfig,
                                      const cv::Matx33f& rotation,
                                      const cv::Matx31f& unitTranslation,
                                      const cv::Matx31f& planeNormal,
                                      float scale)
{
    const cv::Matx33f normalizedHomography =
        rotation - (scale / cameraConfig.height) * outerProduct(unitTranslation, planeNormal);
    return cameraConfig.intrinsics * normalizedHomography * cameraConfig.intrinsics.inv();
}

std::vector<cv::Point2f> makeRoadFeaturePoints()
{
    std::vector<cv::Point2f> points;
    points.reserve(48);

    for (int y = 0; y < 6; y++)
    {
        for (int x = 0; x < 8; x++)
        {
            points.emplace_back(110.0f + 55.0f * static_cast<float>(x),
                                120.0f + 42.0f * static_cast<float>(y));
        }
    }

    return points;
}

std::vector<cv::Point2f> warpPoints(const cv::Matx33f& homography, const std::vector<cv::Point2f>& points)
{
    std::vector<cv::Point2f> warped;
    warped.reserve(points.size());

    for (const auto& point : points)
    {
        warped.push_back(applyHomography(homography, point));
    }

    return warped;
}

} // namespace

TEST_CASE("estimateFundamentalMatrix recovers epipolar geometry for a non-planar scene")
{
    const cv::Matx33f intrinsics = makeIntrinsics();
    const cv::Matx33f rotation = rodrigues(cv::Vec3f(0.02f, -0.03f, 0.05f));
    const cv::Vec3f translation(0.45f, -0.02f, 0.12f);

    const auto scenePoints = makeNonPlanarScenePoints();
    const auto points0 = projectPoints(intrinsics, scenePoints);
    const auto points1 = projectPoints(intrinsics, scenePoints, rotation, translation);

    cv::Mat mask;
    const cv::Matx33f estimated = armvo::estimateFundamentalMatrix(points0, points1, 0.5f, mask);
    const cv::Matx33f expected = makeFundamentalMatrix(intrinsics, rotation, translation);

    CHECK(mask.rows == static_cast<int>(points0.size()));
    CHECK(cv::countNonZero(mask) == static_cast<int>(points0.size()));
    CHECK(sameProjectiveMatrix(estimated, expected, 5e-3f));
}

TEST_CASE("estimateFundamentalMatrix throws when correspondence counts differ")
{
    const std::vector<cv::Point2f> points0 =
    {
        {10.0f, 10.0f}, {20.0f, 12.0f}, {30.0f, 14.0f}, {40.0f, 18.0f},
        {50.0f, 22.0f}, {60.0f, 26.0f}, {70.0f, 30.0f}, {80.0f, 34.0f}
    };
    const std::vector<cv::Point2f> points1 =
    {
        {10.0f, 10.0f}, {20.0f, 12.0f}, {30.0f, 14.0f}, {40.0f, 18.0f},
        {50.0f, 22.0f}, {60.0f, 26.0f}, {70.0f, 30.0f}
    };

    cv::Mat mask;
    CHECK_THROWS(armvo::estimateFundamentalMatrix(points0, points1, 1.0f, mask));
}

TEST_CASE("estimateHomographyMatrix recovers a projective image transform")
{
    const cv::Matx33f expected(1.02f, -0.08f, 24.0f,
                               0.05f, 0.98f, -12.0f,
                               0.00015f, -0.00009f, 1.0f);

    const auto points0 = makeImageGridPoints();
    std::vector<cv::Point2f> points1;
    points1.reserve(points0.size());

    for (const auto& point : points0)
    {
        points1.push_back(applyHomography(expected, point));
    }

    const cv::Matx33f estimated = armvo::estimateHomographyMatrix(points0, points1);

    CHECK(maxHomographyReprojectionError(estimated, points0, points1) < 1e-2f);
}

TEST_CASE("estimateHomographyMatrix throws when there are too few correspondences")
{
    const std::vector<cv::Point2f> points0 = {{0.0f, 0.0f}, {10.0f, 0.0f}, {0.0f, 10.0f}};
    const auto points1 = points0;

    CHECK_THROWS(armvo::estimateHomographyMatrix(points0, points1));
}

TEST_CASE("undistortPoints returns an empty vector for empty input")
{
    const cv::Mat distortions = cv::Mat::zeros(1, 5, CV_64F);
    CHECK(armvo::undistortPoints({}, makeIntrinsics(), distortions).empty());
}

TEST_CASE("undistortPoints matches OpenCV's camera-space correction")
{
    const cv::Matx33f intrinsics = makeIntrinsics();
    const cv::Mat distortions = (cv::Mat_<double>(1, 5) << 0.08, -0.03, 0.001, -0.002, 0.01);
    const std::vector<cv::Point2f> points =
    {
        {120.0f, 90.0f},
        {320.0f, 240.0f},
        {520.0f, 380.0f},
        {610.0f, 130.0f}
    };

    std::vector<cv::Point2f> expected;
    cv::undistortPoints(points, expected, intrinsics, distortions, cv::noArray(), intrinsics);

    const auto actual = armvo::undistortPoints(points, intrinsics, distortions);

    CHECK(maxPointDistance(actual, expected) < kTightEps);
}

TEST_CASE("GRIC switches models near the frame skipping threshold")
{
    // Horizontal epipolar lines give dy^2 / 2. The identity homography gives
    // (dx^2 + dy^2) / 2. Keep all residuals below GRIC's truncation limits.
    const cv::Matx33f F(0, 0, 0, 0, 0, -1, 0, 1, 0);
    const auto H = cv::Matx33f::eye();
    const std::vector<cv::Point2f> source{{10, 20}, {30, 15}, {20, 60}, {40, 50}, {60, 30}};
    armvo::GRIC gric;
    for (const float dx : {1.98f, 2.0f})
    {
        CAPTURE(dx);
        auto target = source;
        target[0] += cv::Point2f(dx, 1);
        target[1] += cv::Point2f(dx, 1);

        const auto f = armvo::Sampson::distanceSquaredF(F, source, target);
        const auto h = armvo::Sampson::distanceSquaredH(H, source, target);
        REQUIRE(f.size() == source.size());
        REQUIRE(h.size() == source.size());
        CHECK(f[0] == Approx(0.5f).margin(1e-5));
        CHECK(h[0] == Approx((dx * dx + 1) / 2).margin(1e-5));

        const float fCost = gric.calculateFcost(source, target, F, 1.0f);
        const float hCost = gric.calculateHcost(source, target, H, 1.0f);
        // With five pairs the penalty difference is 5 log(4) - log(20).
        CHECK(fCost - hCost == Approx(5 * std::log(4.0) - std::log(20.0) - dx * dx).margin(1e-4));
        CHECK((hCost < fCost) == (dx < 2.0f));
    }
}

TEST_CASE("GRIC assigns lower cost to the correct model than to a wrong model")
{
    armvo::GRIC gric;

    SECTION("fundamental matrix")
    {
        const cv::Matx33f intrinsics = makeIntrinsics();
        const cv::Matx33f rotation = rodrigues(cv::Vec3f(0.01f, 0.02f, -0.04f));
        const cv::Vec3f translation(0.3f, 0.04f, 0.1f);

        const auto scenePoints = makeNonPlanarScenePoints();
        const auto points0 = projectPoints(intrinsics, scenePoints);
        const auto points1 = projectPoints(intrinsics, scenePoints, rotation, translation);

        const cv::Matx33f correctFundamental = makeFundamentalMatrix(intrinsics, rotation, translation);
        const cv::Matx33f wrongFundamental = cv::Matx33f::eye();

        CHECK(gric.calculateFcost(points0, points1, correctFundamental, 1.0f) <
              gric.calculateFcost(points0, points1, wrongFundamental, 1.0f));
    }

    SECTION("homography")
    {
        const cv::Matx33f correctHomography(1.02f, -0.08f, 24.0f,
                                            0.05f, 0.98f, -12.0f,
                                            0.00015f, -0.00009f, 1.0f);
        const auto points0 = makeImageGridPoints();

        std::vector<cv::Point2f> points1;
        points1.reserve(points0.size());
        for (const auto& point : points0)
        {
            points1.push_back(applyHomography(correctHomography, point));
        }

        CHECK(gric.calculateHcost(points0, points1, correctHomography, 1.0f) <
              gric.calculateHcost(points0, points1, cv::Matx33f::eye(), 1.0f));
    }

    SECTION("homography is preferred for planar correspondences")
    {
        const armvo::CameraConfig cameraConfig = makeCameraConfig();
        const cv::Matx33f rotation = rodrigues(cv::Vec3f(0.0f, 0.01f, 0.0f));
        const cv::Matx31f unitTranslation(1.0f, 0.0f, 0.0f);
        const cv::Matx31f planeNormal(0.0f, 1.0f, 0.0f);
        const float scale = 0.2f;

        const cv::Matx33f correctHomography =
            makePlanarPixelHomography(cameraConfig, rotation, unitTranslation, planeNormal, scale);
        const cv::Vec3f translation(scale * unitTranslation(0),
                                    scale * unitTranslation(1),
                                    scale * unitTranslation(2));
        const cv::Matx33f fundamental =
            makeFundamentalMatrix(cameraConfig.intrinsics, rotation, translation);

        const auto points0 = makeRoadFeaturePoints();
        const auto points1 = warpPoints(correctHomography, points0);

        const float hCost = gric.calculateHcost(points0, points1, correctHomography, 1.0f);
        const float fCost = gric.calculateFcost(points0, points1, fundamental, 1.0f);

        CHECK(hCost < fCost);
    }

    SECTION("fundamental matrix is preferred for non-planar correspondences")
    {
        const cv::Matx33f intrinsics = makeIntrinsics();
        const cv::Matx33f rotation = rodrigues(cv::Vec3f(0.02f, -0.04f, 0.03f));
        const cv::Vec3f translation(1.6f, -0.08f, 0.35f);

        auto scenePoints = makeNonPlanarScenePoints();
        for (size_t i = 0; i < scenePoints.size(); i++)
        {
            scenePoints[i].z += (i % 2 == 0) ? -1.0f : 1.5f;
        }
        const auto points0 = projectPoints(intrinsics, scenePoints);
        const auto points1 = projectPoints(intrinsics, scenePoints, rotation, translation);

        const cv::Matx33f correctFundamental = makeFundamentalMatrix(intrinsics, rotation, translation);
        const cv::Matx33f fittedHomography = armvo::estimateHomographyMatrix(points0, points1);

        const float fCost = gric.calculateFcost(points0, points1, correctFundamental, 1.0f);
        const float hCost = gric.calculateHcost(points0, points1, fittedHomography, 1.0f);

        CHECK(fCost < hCost);
    }
}

TEST_CASE("MotionEstimator recovers rotation and unit translation direction from known epipolar geometry")
{
    const cv::Matx33f intrinsics = makeIntrinsics();
    const cv::Matx33f rotation = rodrigues(cv::Vec3f(0.015f, -0.025f, 0.04f));
    const cv::Vec3f translation(0.35f, -0.03f, 0.08f);

    const auto scenePoints = makeNonPlanarScenePoints();
    const auto points0 = projectPoints(intrinsics, scenePoints);
    const auto points1 = projectPoints(intrinsics, scenePoints, rotation, translation);
    const cv::Mat mask(static_cast<int>(points0.size()), 1, CV_8U, cv::Scalar(255));

    const cv::Matx33f fundamental = makeFundamentalMatrix(intrinsics, rotation, translation);
    armvo::MotionEstimator estimator(intrinsics);

    const armvo::Pose pose = estimator.estimate(fundamental, points0, points1, mask);

    cv::Matx31f expectedTranslation(translation[0], translation[1], translation[2]);
    expectedTranslation /= cv::norm(expectedTranslation);

    CHECK(cv::norm(pose.rotation - rotation) < kEps);
    CHECK(std::abs(cv::norm(pose.translation) - 1.0f) < kTightEps);
    CHECK(dotVec(pose.translation, expectedTranslation) > 0.99f);
}

TEST_CASE("Signed Sampson Jacobian agrees with central differences in all five motion coordinates")
{
    const auto inverseK = cv::Matx33d(makeIntrinsics()).inv();
    cv::Matx33d rotation;
    cv::Rodrigues(cv::Vec3d(0.12, -0.07, 0.04), rotation);
    // Use known orthonormal tangent bases for both choices of reference axis.
    cv::Vec3d direction, first, second;
    SECTION("mostly forward motion")
    {
        direction = {0, 0.6, 0.8};
        first = {0, 0.8, -0.6};
        second = {-1, 0, 0};
    }
    SECTION("mostly lateral motion")
    {
        direction = {0.96, 0, 0.28};
        first = {-0.28, 0, 0.96};
        second = {0, -1, 0};
    }

    // An off-epipolar correspondence exercises the denominator derivative.
    const cv::Point2f source(123.5f, 311.25f);
    const cv::Point2f target(207.75f, 184.5f);
    const auto model = armvo::Sampson::makeModel(inverseK, rotation, direction);
    const auto sample = armvo::Sampson::linearize(model, source, target);
    REQUIRE(sample.has_value());

    // Evaluate the signed residual independently using rays and epipolar lines.
    const auto a = inverseK * cv::Vec3d(source.x, source.y, 1);
    const auto b = inverseK * cv::Vec3d(target.x, target.y, 1);
    const auto residual = [&](const cv::Matx33d& R, const cv::Vec3d& u) {
        const auto normal = u.cross(R * a);
        const auto lineB = inverseK.t() * normal;
        const auto lineA = inverseK.t() * R.t() * b.cross(u);
        return b.dot(normal) / std::sqrt(lineA[0] * lineA[0] + lineA[1] * lineA[1] +
                                         lineB[0] * lineB[0] + lineB[1] * lineB[1]);
    };
    const double r = residual(rotation, direction);
    REQUIRE(std::abs(r) > 1e-3);
    CHECK(sample->squaredError == Approx(r * r).epsilon(1e-9));
    for (int j = 0; j < 5; ++j)
    {
        CAPTURE(j);
        const auto perturbed = [&](double angle) {
            if (j < 3)
            {
                cv::Vec3d delta(0, 0, 0);
                delta[j] = angle;
                cv::Matx33d increment;
                cv::Rodrigues(delta, increment);
                return residual(increment * rotation, direction);
            }
            const auto& tangent = j == 3 ? first : second;
            return residual(rotation, std::cos(angle) * direction + std::sin(angle) * tangent);
        };
        constexpr double h = 1e-6;
        const double numerical = (perturbed(h) - perturbed(-h)) / (2 * h);
        const double analytical = std::sqrt(sample->weight) * sample->row[j];
        CHECK(analytical == Approx(numerical).epsilon(1e-7).margin(1e-6));
    }
}

TEST_CASE("Motion uncertainty responds to Sampson residuals, parallax and metric scale")
{
    const auto K = makeIntrinsics();
    const auto inverseK = cv::Matx33d(K).inv();
    const auto scene = makeNonPlanarScenePoints();
    const auto source = projectPoints(K, scene);
    const auto rotation = rodrigues({0.015f, -0.025f, 0.04f});
    const armvo::Pose motion{rotation, {0.5f, 0, 0}};
    auto target = projectPoints(K, scene, rotation, {0.5f, 0, 0});
    cv::Mat mask(static_cast<int>(source.size()), 1, CV_8U, cv::Scalar(1));
    const auto clean = armvo::estimateMotionUncertainty(inverseK, motion, source, target, mask);
    REQUIRE(clean.rotationStdDev > 0);
    REQUIRE(clean.translationStdDev > 0);

    SECTION("larger image residuals reduce confidence in the same motion")
    {
        for (std::size_t i = 0; i < target.size(); ++i)
        {
            target[i].y += i % 2 == 0 ? 1.0f : -1.0f;
        }
        const auto noisy = armvo::estimateMotionUncertainty(inverseK, motion, source, target, mask);
        CHECK(noisy.rotationStdDev > clean.rotationStdDev);
        CHECK(noisy.translationStdDev > clean.translationStdDev);

        // Above the noise floor, changing pixel units must leave the angular prior
        // and measurement precision in the same proportion.
        auto scaledSource = source;
        for (std::size_t i = 0; i < target.size(); ++i)
        {
            scaledSource[i] *= 2.0f;
            target[i] *= 2.0f;
        }
        const auto scaledInverseK = inverseK * cv::Matx33d::diag({0.5, 0.5, 1});
        const auto scaled = armvo::estimateMotionUncertainty(scaledInverseK, motion, scaledSource, target, mask);
        CHECK(scaled.rotationStdDev == Approx(noisy.rotationStdDev).epsilon(1e-8));
        CHECK(scaled.translationStdDev == Approx(noisy.translationStdDev).epsilon(1e-8));
    }

    SECTION("zero parallax leaves the direction unobservable even with perfect residuals")
    {
        target = projectPoints(K, scene, rotation);
        const auto distant = armvo::estimateMotionUncertainty(inverseK, motion, source, target, mask);
        CHECK(std::isfinite(distant.translationStdDev));
        CHECK(distant.translationStdDev > clean.translationStdDev);
    }

    SECTION("changing scale alone preserves angular uncertainty")
    {
        const armvo::Pose longer{rotation, {1, 0, 0}};
        const auto scaled = armvo::estimateMotionUncertainty(inverseK, longer, source, target, mask);
        CHECK(scaled.translationStdDev == Approx(2 * clean.translationStdDev));
        CHECK(scaled.rotationStdDev == Approx(clean.rotationStdDev));
    }

    SECTION("outliers rejected by the refined mask have no influence")
    {
        mask.data[0] = 0;
        const auto masked = armvo::estimateMotionUncertainty(inverseK, motion, source, target, mask);
        target.front() = {2000, 2000};
        const auto outlier = armvo::estimateMotionUncertainty(inverseK, motion, source, target, mask);
        CHECK(outlier.translationStdDev == masked.translationStdDev);
        CHECK(outlier.rotationStdDev == masked.rotationStdDev);
    }

    SECTION("with no usable inliers only the angular prior and assumed scale uncertainty remain")
    {
        mask.setTo(0);
        const auto weak = armvo::estimateMotionUncertainty(inverseK, motion, source, target, mask);
        CHECK(weak.rotationStdDev == Approx(1.0));
        CHECK(weak.translationStdDev == Approx(0.5 * std::sqrt((2.0 + 0.05 * 0.05) / 3.0)));
    }
}
