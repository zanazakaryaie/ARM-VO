#include "BriefDescriptor.hpp"
#include "LoopDetector.hpp"

#include <catch2/catch.hpp>
#include <opencv2/core.hpp>

#include <algorithm>
#include <array>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace
{
const cv::Mat appearance = (cv::Mat_<float>(1, 2) << 3, 4);

struct Scene
{
    cv::Mat image = cv::Mat::zeros(400, 560, CV_8U);
    std::vector<armvo::Keypoint> corners;
};

// Give each location a repeatable, distinct patch. A permutation keeps all
// descriptors matchable while destroying the geometry of the scene.
Scene makeScene(bool permute = false, cv::Point shift = {})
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
        const int x = 55 + 72 * (i % 7) + shift.x;
        const int y = 55 + 72 * (i / 7) + shift.y;
        cv::Mat patch = scene.image(cv::Rect(x - 30, y - 30, 61, 61));
        rng.fill(patch, cv::RNG::UNIFORM, 0, 256);
        scene.corners.emplace_back(x, y, 1);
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
    REQUIRE_FALSE(original.observe(appearance, scene.image, scene.corners));

    armvo::LoopDetector moved(std::move(original));
    armvo::LoopDetector detector;
    detector = std::move(moved);
    const auto match = detector.observe(appearance, scene.image, scene.corners);
    REQUIRE(match);
    CHECK(match->frameIndex == 1);
    CHECK(match->matchedFrameIndex == 0);
}

TEST_CASE("LoopDetector applies cosine and temporal gates before reporting a revisit")
{
    const Scene first = makeScene();
    const Scene revisit = makeScene(false, {5, -4});
    armvo::LoopDetector detector(0.99, 2);
    cv::Mat input = appearance.clone();
    REQUIRE_FALSE(detector.observe(input, first.image, first.corners));
    input.setTo(0); // The history owns its frame descriptors.
    CHECK_FALSE(detector.observe(appearance, revisit.image, revisit.corners));
    const cv::Mat different = (cv::Mat_<float>(1, 2) << -4, 3);
    CHECK_FALSE(detector.observe(different, revisit.image, revisit.corners));
    const auto match = detector.observe(2 * appearance, revisit.image, revisit.corners);
    REQUIRE(match);
    CHECK(match->frameIndex == 3);
    CHECK(match->matchedFrameIndex == 0);
    CHECK_FALSE(detector.observe(appearance, revisit.image, revisit.corners));
}

TEST_CASE("LoopDetector rejects ambiguous, concentrated, and geometrically inconsistent matches")
{
    Scene first = makeScene();
    Scene revisit = makeScene(true);
    armvo::LoopDetector detector(0.9, 1);
    SECTION("spatially shuffled distinctive patches")
    {
        REQUIRE_FALSE(detector.observe(appearance, first.image, first.corners));
        CHECK_FALSE(detector.observe(appearance, revisit.image, revisit.corners));
    }
    SECTION("identical BRIEF descriptors have no distinctive nearest neighbor")
    {
        first.image.setTo(127);
        REQUIRE_FALSE(detector.observe(appearance, first.image, first.corners));
        CHECK_FALSE(detector.observe(appearance, first.image, first.corners));
    }
    SECTION("three occupied cells supply at most nine matches")
    {
        // All 35 points fall in the first three 200 x 360 cells of the top row.
        cv::Mat large = cv::Mat::zeros(2160, 2400, CV_8U);
        first.image.copyTo(large(cv::Rect(0, 0, first.image.cols, first.image.rows)));
        REQUIRE_FALSE(detector.observe(appearance, large, first.corners));
        CHECK_FALSE(detector.observe(appearance, large, first.corners));
    }
    SECTION("too few usable points including points at the border")
    {
        REQUIRE_FALSE(detector.observe(appearance, first.image, first.corners));
        first.corners.erase(first.corners.begin() + 8, first.corners.end());
        for (int i = 0; i < 30; ++i)
        {
            first.corners.emplace_back(0, i, 10);
        }
        CHECK_FALSE(detector.observe(appearance, first.image, first.corners));
    }
}

TEST_CASE("LoopDetector rejects malformed descriptors without consuming frame indices")
{
    const Scene scene = makeScene();
    CHECK_THROWS_AS(armvo::LoopDetector(1.1, 10), std::invalid_argument);
    CHECK_THROWS_AS(armvo::LoopDetector(0.9, 0), std::invalid_argument);
    CHECK_THROWS_AS(armvo::LoopDetector(0.9, -1), std::invalid_argument);
    armvo::LoopDetector detector(0.9, 1);
    REQUIRE_FALSE(detector.observe(appearance, scene.image, scene.corners));
    for (cv::Mat invalid : std::vector<cv::Mat>{cv::Mat::ones(2, 1, CV_32F), cv::Mat::ones(1, 3, CV_32F),
                                                cv::Mat::zeros(1, 2, CV_32F), cv::Mat::ones(1, 2, CV_8U),
                                                cv::Mat(1, 2, CV_32F, cv::Scalar(std::numeric_limits<float>::quiet_NaN()))})
    {
        CHECK_THROWS_AS(detector.observe(invalid, scene.image, scene.corners), std::invalid_argument);
    }
    CHECK_THROWS_AS(detector.observe(appearance, {}, scene.corners), std::invalid_argument);
    const auto match = detector.observe(appearance, scene.image, scene.corners);
    REQUIRE(match);
    CHECK(match->frameIndex == 1);
}

TEST_CASE("LoopDetector fixes descriptor length even when the first frame has too few corners")
{
    const Scene scene = makeScene();
    armvo::LoopDetector detector(0.99, 1);
    const cv::Mat invalid = cv::Mat::zeros(1, 3, CV_32F);
    REQUIRE_THROWS_AS(detector.observe(invalid, scene.image, {}), std::invalid_argument);
    REQUIRE_FALSE(detector.observe(appearance, scene.image, {}));

    const cv::Mat wider = cv::Mat::ones(1, 3, CV_32F);
    REQUIRE_THROWS_AS(detector.observe(wider, scene.image, scene.corners), std::invalid_argument);
    REQUIRE_FALSE(detector.observe(appearance, scene.image, scene.corners));
    const auto match = detector.observe(appearance, scene.image, scene.corners);
    REQUIRE(match);
    CHECK(match->frameIndex == 2);
    CHECK(match->matchedFrameIndex == 1);
}

TEST_CASE("LoopDetector distinguishes an exact match from a nearly parallel descriptor")
{
    const Scene scene = makeScene();
    const cv::Mat exact = (cv::Mat_<float>(1, 2) << 1, 0);
    const cv::Mat near = (cv::Mat_<float>(1, 2) << 1, 0.00048828125f);

    SECTION("the upper threshold rejects a near match even when geometry agrees")
    {
        armvo::LoopDetector detector(1.0, 1);
        REQUIRE_FALSE(detector.observe(near, scene.image, scene.corners));
        CHECK_FALSE(detector.observe(exact, scene.image, scene.corners));
    }

    SECTION("the default threshold selects the closer of two eligible candidates")
    {
        armvo::LoopDetector detector;
        REQUIRE_FALSE(detector.observe(near, scene.image, scene.corners));
        REQUIRE_FALSE(detector.observe(exact, scene.image, scene.corners));
        for (int i = 2; i <= 100; ++i)
        {
            detector.observe({}, {}, {});
        }
        const auto match = detector.observe(exact, scene.image, scene.corners);
        REQUIRE(match);
        CHECK(match->matchedFrameIndex == 1);
    }
}

TEST_CASE("LoopDetector accepts identical descriptors at the upper cosine threshold")
{
    const Scene scene = makeScene();
    armvo::LoopDetector detector(1.0, 1);
    const cv::Mat embedding = cv::Mat::ones(1, 3, CV_32F);
    CHECK_FALSE(detector.observe(embedding, scene.image, scene.corners));
    // Even a very small positive scale preserves the cosine.
    const cv::Mat scaled(1, 3, CV_32F, cv::Scalar(1.e-30));
    REQUIRE(detector.observe(scaled, scene.image, scene.corners));
}

TEST_CASE("LoopDetector can verify the first stored frame after a skipped observation")
{
    const Scene scene = makeScene();
    armvo::LoopDetector detector(0.99, 2);
    REQUIRE_FALSE(detector.observe(appearance, scene.image, scene.corners));
    CHECK_FALSE(detector.observe({}, {}, {}));
    const auto match = detector.observe(appearance, scene.image, scene.corners);
    REQUIRE(match);
    CHECK(match->frameIndex == 2);
    CHECK(match->matchedFrameIndex == 0);
}

TEST_CASE("LoopDetector initializes on the first non-skipped frame and requires a fixed resolution")
{
    armvo::LoopDetector detector(0.99, 1);
    const Scene scene = makeScene();
    REQUIRE_FALSE(detector.observe({}, {}, {}));
    REQUIRE_FALSE(detector.observe(appearance, scene.image, scene.corners));
    const cv::Mat resized = cv::Mat::zeros(480, 640, CV_8U);
    CHECK_THROWS_AS(detector.observe(appearance, resized, scene.corners), std::invalid_argument);
    const auto match = detector.observe(appearance, scene.image, scene.corners);
    REQUIRE(match);
    CHECK(match->frameIndex == 2);
    CHECK(match->matchedFrameIndex == 1);
}

TEST_CASE("LoopDetector verifies a revisit after the camera buffer is overwritten")
{
    armvo::LoopDetector detector;
    Scene first = makeScene();
    REQUIRE_FALSE(detector.observe(appearance, first.image, first.corners));
    first.image.setTo(0);
    first.corners.clear();
    for (int i = 1; i < 100; ++i)
    {
        CHECK_FALSE(detector.observe({}, {}, {}));
    }
    const Scene revisit = makeScene(false, {5, -4});
    const auto match = detector.observe(appearance, revisit.image, revisit.corners);
    REQUIRE(match);
    CHECK(match->frameIndex == 100);
    CHECK(match->matchedFrameIndex == 0);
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
