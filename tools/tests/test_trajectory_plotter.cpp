#include <catch2/catch.hpp>

#include <limits>
#include <stdexcept>

#include <opencv2/core.hpp>

#include "TrajectoryPlotter.hpp"

namespace
{

armvo::Pose pose(float x, float z)
{
    return {cv::Matx33f::eye(), cv::Matx31f(x, 0.0f, z)};
}

int pixelsOfColor(const cv::Mat& image, const cv::Scalar& color)
{
    cv::Mat mask;
    cv::inRange(image, color, color, mask);
    return cv::countNonZero(mask);
}

} // namespace

TEST_CASE("TrajectoryPlotter renders independent images without a display")
{
    armvo::tools::TrajectoryPlotter plotter;
    const cv::Mat empty = plotter.render();
    REQUIRE(empty.type() == CV_8UC3);
    REQUIRE(empty.size() == cv::Size(500, 500));
    CHECK(cv::norm(empty, cv::NORM_INF) == 0);

    plotter.submit(pose(0, 0));
    const cv::Mat first = plotter.render();
    const cv::Mat original = first.clone();
    const cv::Scalar red(0, 0, 255);
    const cv::Scalar green(0, 255, 0);
    CHECK(pixelsOfColor(first, red) > 0);
    CHECK(pixelsOfColor(first, green) == 0);

    plotter.submit(pose(10, 0));
    const cv::Mat next = plotter.render();
    CHECK(pixelsOfColor(next, red) > pixelsOfColor(original, red));
    CHECK(cv::norm(first, original, cv::NORM_INF) == 0);
}

TEST_CASE("TrajectoryPlotter rescales corrected estimates and preserves ground truth")
{
    armvo::tools::TrajectoryPlotter plotter, expected;
    const auto submitPath = [](armvo::tools::TrajectoryPlotter& target, float middleX) {
        target.submit(pose(0, 0), pose(0, 0));
        target.submit(pose(middleX, 0), pose(0, 10));
        target.submit(pose(20, 0), pose(0, 20));
    };
    submitPath(plotter, 1000);
    submitPath(expected, 10);

    plotter.updateHistory({pose(10, 0)}, 1);
    const cv::Mat corrected = plotter.render();
    CHECK(pixelsOfColor(corrected, cv::Scalar(0, 0, 255)) > 0);
    CHECK(pixelsOfColor(corrected, cv::Scalar(0, 255, 0)) > 0);
    CHECK(cv::norm(corrected, expected.render(), cv::NORM_INF) == 0);
}

TEST_CASE("TrajectoryPlotter rejects non-finite submissions without appending either pose")
{
    armvo::tools::TrajectoryPlotter plotter;
    const auto valid = pose(1, 2);
    auto invalid = valid;
    invalid.translation(0) = std::numeric_limits<float>::quiet_NaN();
    CHECK_THROWS_AS(plotter.submit(invalid), std::invalid_argument);
    CHECK_THROWS_AS(plotter.submit(invalid, valid), std::invalid_argument);

    invalid = valid;
    invalid.translation(1) = std::numeric_limits<float>::infinity();
    CHECK_THROWS_AS(plotter.submit(valid, invalid), std::invalid_argument);
    CHECK_THROWS_AS(plotter.updateHistory({valid}), std::out_of_range);
    CHECK(cv::norm(plotter.render(), cv::NORM_INF) == 0);
}

TEST_CASE("TrajectoryPlotter rejects a non-finite correction without applying earlier poses")
{
    armvo::tools::TrajectoryPlotter plotter;
    plotter.submit(pose(0, 0));
    plotter.submit(pose(1, 2));
    const cv::Mat before = plotter.render();

    const auto invalid = pose(0, -std::numeric_limits<float>::infinity());
    REQUIRE_THROWS_AS(plotter.updateHistory({pose(100, 0), invalid}), std::invalid_argument);
    CHECK(cv::norm(before, plotter.render(), cv::NORM_INF) == 0);
}

TEST_CASE("TrajectoryPlotter rejects invalid corrections without changing the plot")
{
    armvo::tools::TrajectoryPlotter plotter;
    plotter.submit(pose(5, 0));
    const cv::Mat before = plotter.render();
    REQUIRE_NOTHROW(plotter.updateHistory({}, 2));
    CHECK_THROWS_AS(plotter.updateHistory({pose(0, 0), pose(2, 0)}), std::out_of_range);
    CHECK_THROWS_AS(plotter.updateHistory({pose(0, 0)}, std::numeric_limits<std::size_t>::max()), std::out_of_range);
    CHECK(cv::norm(before, plotter.render(), cv::NORM_INF) == 0);
}

TEST_CASE("TrajectoryPlotter corrections start at the first submission by default")
{
    armvo::tools::TrajectoryPlotter plotter, expected;
    CHECK_THROWS_AS(plotter.updateHistory({pose(0, 0)}), std::out_of_range);

    plotter.submit(pose(0, 0));
    plotter.updateHistory({pose(1, 2)});
    expected.submit(pose(1, 2));
    CHECK(cv::norm(plotter.render(), expected.render(), cv::NORM_INF) == 0);
}
