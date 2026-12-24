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

    SECTION("small odometry errors still yield a usable loop pose")
    {
        // Keep the image observations fixed and perturb only the motion used for triangulation.
        cv::Matx33f perturbation;
        SECTION("rotation error")
        {
            cv::Rodrigues(cv::Vec3f(0.001f, 0, 0), perturbation);
            previous.rotation = perturbation * previous.rotation;
        }
        SECTION("translation direction error at fixed scale")
        {
            cv::Rodrigues(cv::Vec3f(0.01f, 0, 0), perturbation);
            previous.translation = perturbation * previous.translation;
        }
        const auto result = estimator.estimate(5, 143, previous, tracks, earlier);
        REQUIRE(result);
        CHECK(cv::norm(result->relativePose.translation - matched.translation) < 0.05);
        CHECK(cv::norm(result->relativePose.rotation - matched.rotation) < 0.01);
    }

    SECTION("loop translation inherits odometry scale bias while rotation stays unchanged")
    {
        constexpr float scale = 1.1f;
        previous.translation *= scale;
        const auto result = estimator.estimate(5, 143, previous, tracks, earlier);
        REQUIRE(result);
        CHECK(cv::norm(result->relativePose.translation - scale * matched.translation) < 0.001);
        CHECK(cv::norm(result->relativePose.rotation - matched.rotation) < 0.001);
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

TEST_CASE("LoopPoseEstimator measures parallax in pixels along each camera axis")
{
    armvo::CameraConfig camera;
    camera.intrinsics = {600, 0, 320, 0, 300, 240, 0, 0, 1};
    armvo::LoopPoseEstimator estimator(camera);
    const armvo::Pose horizontal{cv::Matx33f::eye(), {0.1f, 0, 0}};
    const armvo::Pose vertical{cv::Matx33f::eye(), {0, 0.1f, 0}};

    // The same baseline and depths give 4–5.6 pixels horizontally and 2–2.8 vertically.
    std::vector<armvo::LoopTrack> horizontalTracks, verticalTracks;
    std::vector<cv::Point2f> matched;
    for (int i = 0; i < 35; ++i)
    {
        const cv::Point2f current(80 + 80 * (i % 7), 80 + 80 * (i / 7));
        const float disparity = 2.0f + 0.2f * (i % 5);
        horizontalTracks.push_back({current + cv::Point2f(2 * disparity, 0), current});
        verticalTracks.push_back({current + cv::Point2f(0, disparity), current});
        matched.push_back(current);
    }
    REQUIRE(estimator.estimate(5, 143, horizontal, horizontalTracks, matched));
    CHECK_FALSE(estimator.estimate(5, 143, vertical, verticalTracks, matched));
}
