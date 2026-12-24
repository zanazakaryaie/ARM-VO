#include "LoopPoseEstimator.hpp"

#include <catch2/catch.hpp>
#include <opencv2/calib3d.hpp>

#include <algorithm>
#include <random>

TEST_CASE("LoopPoseEstimator recovers metric motion in the graph convention")
{
    armvo::CameraConfig camera;
    camera.intrinsics = {530, 0, 320, 0, 510, 240, 0, 0, 1};
    camera.distortions = (cv::Mat_<float>(1, 5) << -0.12f, 0.02f, 0.001f, 0, 0);
    armvo::LoopPoseEstimator estimator(camera);

    std::vector<cv::Point3f> points;
    cv::RNG rng(21);
    for (int i = 0; i < 80; ++i)
    {
        points.emplace_back(rng.uniform(-2.f, 2.f), rng.uniform(-1.f, 1.f), rng.uniform(5.f, 16.f));
    }
    const cv::Vec3f previousRotation(0.01f, -0.04f, 0.02f);
    const cv::Vec3f matchedRotation(-0.02f, 0.075f, 0.01f);
    armvo::Pose previous, matched;
    cv::Rodrigues(previousRotation, previous.rotation);
    cv::Rodrigues(matchedRotation, matched.rotation);
    previous.translation = {0.4f, 0.05f, 0.8f};
    matched.translation = {-0.6f, 0.1f, -0.3f};

    std::vector<cv::Point2f> before, now, earlier;
    cv::projectPoints(points, previousRotation, previous.translation, camera.intrinsics, *camera.distortions, before);
    cv::projectPoints(points, cv::Vec3f::zeros(), cv::Vec3f::zeros(), camera.intrinsics, *camera.distortions, now);
    cv::projectPoints(points, matchedRotation, matched.translation, camera.intrinsics, *camera.distortions, earlier);
    std::vector<armvo::LoopTrack> tracks;
    for (std::size_t i = 0; i < now.size(); ++i)
    {
        tracks.push_back({before[i], now[i]});
    }

    SECTION("correct direction, rotation and scale despite outliers")
    {
        std::reverse(earlier.begin(), earlier.begin() + 15);
        const auto result = estimator.estimate(5, 143, previous, tracks, earlier);
        REQUIRE(result);
        CHECK(result->type == armvo::PoseConstraint::Type::LoopClosure);
        CHECK(result->from == 5);
        CHECK(result->to == 143);
        CHECK(cv::norm(result->relativePose.translation - matched.translation) < 0.001);
        CHECK(cv::norm(result->relativePose.rotation - matched.rotation) < 0.001);
        CHECK(result->translationStdDev > 0);
        CHECK(result->rotationStdDev > 0);
    }

    SECTION("noisy inliers and gross outliers yield a consistent refined pose")
    {
        for (auto& pixel : earlier)
        {
            pixel.x += static_cast<float>(rng.gaussian(0.4));
            pixel.y += static_cast<float>(rng.gaussian(0.4));
        }
        std::reverse(earlier.begin(), earlier.begin() + 15);
        const auto result = estimator.estimate(5, 143, previous, tracks, earlier);
        REQUIRE(result);
        CHECK(cv::norm(result->relativePose.translation - matched.translation) < 0.05);
        CHECK(cv::norm(result->relativePose.rotation - matched.rotation) < 0.01);
        CHECK(std::isfinite(result->translationStdDev));
        CHECK(std::isfinite(result->rotationStdDev));
    }

    SECTION("insufficient baseline and inconsistent tracks")
    {
        auto stationary = previous;
        stationary.translation = cv::Matx31f::zeros();
        CHECK_FALSE(estimator.estimate(5, 143, stationary, tracks, earlier));
        std::shuffle(earlier.begin(), earlier.end(), std::mt19937(13));
        CHECK_FALSE(estimator.estimate(5, 143, previous, tracks, earlier));
        tracks.pop_back();
        CHECK_FALSE(estimator.estimate(5, 143, previous, tracks, earlier));
    }

    SECTION("no reliable parallax")
    {
        for (auto& track : tracks)
        {
            track.previous = track.current + cv::Point2f(0.4f, 0);
        }
        previous.rotation = cv::Matx33f::eye();
        previous.translation = {1, 0, 0};
        CHECK_FALSE(estimator.estimate(5, 143, previous, tracks, earlier));
    }
}
