#include "BriefDescriptor.hpp"
#include "LoopDetector.hpp"

#include <catch2/catch.hpp>
#include <opencv2/core.hpp>

#include <algorithm>
#include <array>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace
{
const cv::Mat appearance = (cv::Mat_<float>(1, 2) << 3, 4);

armvo::CameraConfig makeCamera()
{
    armvo::CameraConfig camera;
    camera.intrinsics = {400, 0, 280, 0, 400, 200, 0, 0, 1};
    return camera;
}

const armvo::LoopPoseEstimator estimator(makeCamera());
const armvo::Pose previousFromCurrent{cv::Matx33f::eye(), {0.5f, 0, 0}};

struct Scene
{
    cv::Mat image = cv::Mat::zeros(400, 560, CV_8U);
    std::vector<armvo::Keypoint> corners;
    std::vector<armvo::LoopTrack> tracks;

    std::optional<armvo::PoseConstraint> observe(armvo::LoopDetector& detector,
                                                 const cv::Mat& descriptor = appearance) const
    {
        return detector.observe(descriptor, image, corners, tracks, previousFromCurrent, estimator);
    }
};

// Give each location a repeatable, distinct patch. A permutation keeps all
// descriptors matchable while destroying the geometry of the scene.
Scene makeScene(float cameraX = 0, bool permute = false)
{
    Scene scene;
    std::array<int, 35> positions;
    std::iota(positions.begin(), positions.end(), 0);
    if (permute)
    {
        std::shuffle(positions.begin(), positions.end(), std::mt19937(7));
    }
    cv::RNG rng(51);
    for (int i : positions)
    {
        // Choose depths that give integer pixel shifts for both camera baselines.
        const int pixelsPerMetre = 8 * (3 + i % 6);
        const int x = 55 + 72 * (i % 7) - static_cast<int>(cameraX * pixelsPerMetre);
        const int y = 55 + 72 * (i / 7);
        cv::Mat patch = scene.image(cv::Rect(x - 30, y - 30, 61, 61));
        rng.fill(patch, cv::RNG::UNIFORM, 0, 256);
        scene.corners.emplace_back(x, y, 1);
        const cv::Point2f current(x, y);
        const cv::Point2f previous(x + previousFromCurrent.translation(0) * pixelsPerMetre, y);
        scene.tracks.push_back({previous, current});
    }
    return scene;
}
}

TEST_CASE("LoopDetector transfers its frame history on move")
{
    static_assert(!std::is_copy_constructible_v<armvo::LoopDetector>);
    static_assert(!std::is_copy_assignable_v<armvo::LoopDetector>);

    const Scene scene = makeScene();
    armvo::LoopDetector original(0.99, 1);
    REQUIRE_FALSE(scene.observe(original));

    armvo::LoopDetector moved(std::move(original));
    armvo::LoopDetector detector;
    detector = std::move(moved);
    const auto match = scene.observe(detector);
    REQUIRE(match);
    CHECK(match->to == 1);
    CHECK(match->from == 0);
}

TEST_CASE("LoopDetector applies cosine and temporal gates before reporting a revisit")
{
    const Scene first = makeScene();
    const Scene revisit = makeScene(0.125f);
    armvo::LoopDetector detector(0.99, 2);
    cv::Mat input = appearance.clone();
    REQUIRE_FALSE(detector.observe(input, first.image, first.corners, {}, {}, estimator));
    input.setTo(0); // The history owns its frame descriptors.
    CHECK_FALSE(revisit.observe(detector));
    const cv::Mat different = (cv::Mat_<float>(1, 2) << -4, 3);
    CHECK_FALSE(revisit.observe(detector, different));
    const auto match = revisit.observe(detector, 2 * appearance);
    REQUIRE(match);
    CHECK(match->from == 0);
    CHECK(match->to == 3);
    CHECK(match->type == armvo::PoseConstraint::Type::LoopClosure);
    CHECK(cv::norm(match->relativePose.translation - cv::Matx31f(0.125f, 0, 0)) < 0.001);
    CHECK(cv::norm(match->relativePose.rotation - cv::Matx33f::eye()) < 0.001);
    CHECK_FALSE(revisit.observe(detector));
}

TEST_CASE("LoopDetector retries a rejected loop without losing the frame history")
{
    armvo::LoopDetector detector(0.99, 1);
    const Scene scene = makeScene();
    REQUIRE_FALSE(scene.observe(detector));
    REQUIRE(scene.observe(detector));
    detector.rejectLoop();
    const auto retry = scene.observe(detector);
    REQUIRE(retry);
    CHECK(retry->from == 0);
    CHECK(retry->to == 2);
    CHECK_FALSE(scene.observe(detector));
}

TEST_CASE("LoopDetector rejects ambiguous, concentrated, and geometrically inconsistent matches")
{
    Scene first = makeScene();
    armvo::LoopDetector detector(0.9, 1);
    SECTION("spatially shuffled distinctive patches")
    {
        const Scene revisit = makeScene(0, true);
        REQUIRE_FALSE(first.observe(detector));
        CHECK_FALSE(revisit.observe(detector));
    }
    SECTION("identical BRIEF descriptors have no distinctive nearest neighbor")
    {
        first.image.setTo(127);
        REQUIRE_FALSE(first.observe(detector));
        CHECK_FALSE(first.observe(detector));
    }
    SECTION("three occupied cells supply at most nine matches")
    {
        // All 35 points fall in the first three 200 x 360 cells of the top row.
        cv::Mat large = cv::Mat::zeros(2160, 2400, CV_8U);
        first.image.copyTo(large(cv::Rect(0, 0, first.image.cols, first.image.rows)));
        first.image = large;
        REQUIRE_FALSE(first.observe(detector));
        CHECK_FALSE(first.observe(detector));
    }
    SECTION("too few usable points including points at the border")
    {
        REQUIRE_FALSE(first.observe(detector));
        first.corners.erase(first.corners.begin() + 8, first.corners.end());
        for (int i = 0; i < 30; ++i)
        {
            first.corners.emplace_back(0, i, 10);
        }
        CHECK_FALSE(first.observe(detector));
    }
}

TEST_CASE("LoopDetector requires usable tracks for a metric revisit but can store frames without them")
{
    armvo::LoopDetector detector(0.99, 1);
    const Scene first = makeScene();
    Scene revisit = makeScene(0.125f);
    REQUIRE_FALSE(detector.observe(appearance, first.image, first.corners, {}, {}, estimator));

    SECTION("insufficient tracks")
    {
        revisit.tracks.resize(11);
    }
    SECTION("tracked pixels outside the BRIEF border")
    {
        for (auto& track : revisit.tracks)
        {
            track.current.x = 0;
        }
    }
    SECTION("no parallax despite matching appearance")
    {
        for (auto& track : revisit.tracks)
        {
            track.previous = track.current;
        }
    }
    CHECK_FALSE(revisit.observe(detector));
    const auto match = first.observe(detector);
    REQUIRE(match);
    CHECK(match->from == 0);
    CHECK(match->to == 2);
}

TEST_CASE("LoopDetector rejects malformed descriptors without consuming frame indices")
{
    const Scene scene = makeScene();
    CHECK_THROWS_AS(armvo::LoopDetector(1.1, 10), std::invalid_argument);
    CHECK_THROWS_AS(armvo::LoopDetector(0.9, 0), std::invalid_argument);
    CHECK_THROWS_AS(armvo::LoopDetector(0.9, -1), std::invalid_argument);
    armvo::LoopDetector detector(0.9, 1);
    REQUIRE_FALSE(scene.observe(detector));
    for (cv::Mat invalid : std::vector<cv::Mat>{cv::Mat::ones(2, 1, CV_32F), cv::Mat::ones(1, 3, CV_32F),
                                                cv::Mat::zeros(1, 2, CV_32F), cv::Mat::ones(1, 2, CV_8U),
                                                cv::Mat(1, 2, CV_32F, cv::Scalar(std::numeric_limits<float>::quiet_NaN()))})
    {
        CHECK_THROWS_AS(scene.observe(detector, invalid), std::invalid_argument);
    }
    CHECK_THROWS_AS(detector.observe(appearance, {}, scene.corners, {}, {}, estimator), std::invalid_argument);
    const auto match = scene.observe(detector);
    REQUIRE(match);
    CHECK(match->to == 1);
}

TEST_CASE("LoopDetector fixes descriptor length even when the first frame has too few corners")
{
    const Scene scene = makeScene();
    armvo::LoopDetector detector(0.99, 1);
    const cv::Mat invalid = cv::Mat::zeros(1, 3, CV_32F);
    REQUIRE_THROWS_AS(detector.observe(invalid, scene.image, {}, {}, {}, estimator), std::invalid_argument);
    REQUIRE_FALSE(detector.observe(appearance, scene.image, {}, {}, {}, estimator));

    const cv::Mat wider = cv::Mat::ones(1, 3, CV_32F);
    REQUIRE_THROWS_AS(scene.observe(detector, wider), std::invalid_argument);
    REQUIRE_FALSE(scene.observe(detector));
    const auto match = scene.observe(detector);
    REQUIRE(match);
    CHECK(match->to == 2);
    CHECK(match->from == 1);
}

TEST_CASE("LoopDetector distinguishes an exact match from a nearly parallel descriptor")
{
    const Scene scene = makeScene();
    const cv::Mat exact = (cv::Mat_<float>(1, 2) << 1, 0);
    const cv::Mat near = (cv::Mat_<float>(1, 2) << 1, 0.00048828125f);

    SECTION("the upper threshold rejects a near match even when geometry agrees")
    {
        armvo::LoopDetector detector(1.0, 1);
        REQUIRE_FALSE(scene.observe(detector, near));
        CHECK_FALSE(scene.observe(detector, exact));
    }

    SECTION("the default threshold selects the closer of two eligible candidates")
    {
        armvo::LoopDetector detector;
        REQUIRE_FALSE(scene.observe(detector, near));
        REQUIRE_FALSE(scene.observe(detector, exact));
        for (int i = 2; i <= 100; ++i)
        {
            detector.observe({}, {}, {}, {}, {}, estimator);
        }
        const auto match = scene.observe(detector, exact);
        REQUIRE(match);
        CHECK(match->from == 1);
    }
}

TEST_CASE("LoopDetector accepts identical descriptors at the upper cosine threshold")
{
    const Scene scene = makeScene();
    armvo::LoopDetector detector(1.0, 1);
    const cv::Mat embedding = cv::Mat::ones(1, 3, CV_32F);
    CHECK_FALSE(scene.observe(detector, embedding));
    // Even a very small positive scale preserves the cosine.
    const cv::Mat scaled(1, 3, CV_32F, cv::Scalar(1.e-30));
    REQUIRE(scene.observe(detector, scaled));
}

TEST_CASE("LoopDetector can verify the first stored frame after a skipped observation")
{
    const Scene scene = makeScene();
    armvo::LoopDetector detector(0.99, 2);
    REQUIRE_FALSE(scene.observe(detector));
    CHECK_FALSE(detector.observe({}, {}, {}, {}, {}, estimator));
    const auto match = scene.observe(detector);
    REQUIRE(match);
    CHECK(match->to == 2);
    CHECK(match->from == 0);
}

TEST_CASE("LoopDetector initializes on the first non-skipped frame and requires a fixed resolution")
{
    armvo::LoopDetector detector(0.99, 1);
    const Scene scene = makeScene();
    REQUIRE_FALSE(detector.observe({}, {}, {}, {}, {}, estimator));
    REQUIRE_FALSE(scene.observe(detector));
    const cv::Mat resized = cv::Mat::zeros(480, 640, CV_8U);
    CHECK_THROWS_AS(detector.observe(appearance, resized, scene.corners, {}, {}, estimator), std::invalid_argument);
    const auto match = scene.observe(detector);
    REQUIRE(match);
    CHECK(match->to == 2);
    CHECK(match->from == 1);
}

TEST_CASE("LoopDetector verifies a revisit after the camera buffer is overwritten")
{
    armvo::LoopDetector detector;
    Scene first = makeScene();
    REQUIRE_FALSE(first.observe(detector));
    first.image.setTo(0);
    first.corners.clear();
    for (int i = 1; i < 100; ++i)
    {
        CHECK_FALSE(detector.observe({}, {}, {}, {}, {}, estimator));
    }
    Scene revisit = makeScene(0.125f);
    // Fresh corners can differ from the tracked pixels used for matching.
    for (auto& corner : revisit.corners)
    {
        corner.x += 16;
    }
    const auto match = revisit.observe(detector);
    REQUIRE(match);
    CHECK(match->to == 100);
    CHECK(match->from == 0);
}

TEST_CASE("Fixed-orientation BRIEF matches the OpenCV 32-byte pattern on a strided image")
{
    cv::Mat backing(98, 106, CV_8U);
    cv::Mat image = backing(cv::Rect(3, 1, 96, 96));
    for (int y = 0; y < image.rows; ++y)
    {
        for (int x = 0; x < image.cols; ++x)
        {
            image.at<uchar>(y, x) = ((x * 37 + y * 53 + x * y * 13) ^ (x * x + 3 * y * y)) & 255;
        }
    }
    const std::array<uchar, 32> expected = {
        0x49, 0x94, 0x46, 0x36, 0x63, 0x3e, 0x22, 0x60, 0x59, 0x56, 0xa3, 0x80, 0xa2, 0xcb, 0x03, 0x2e,
        0x52, 0x9a, 0x50, 0x3e, 0x56, 0x1f, 0xea, 0x02, 0xac, 0xb1, 0xac, 0x3d, 0x2a, 0x2e, 0xc6, 0xd5};
    armvo::BriefDescriptor brief;
    const cv::Mat descriptor = brief.compute(image, {{48, 48}});
    REQUIRE(descriptor.size() == cv::Size(32, 1));
    CHECK(std::equal(expected.begin(), expected.end(), descriptor.ptr<uchar>()));
}
