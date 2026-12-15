#include "PoseGraphOptimizer.hpp"

#include <catch2/catch.hpp>
#include <opencv2/core/affine.hpp>
#include <opencv2/core/persistence.hpp>
#include <limits>

namespace
{
armvo::Pose pose(const cv::Affine3d& transform)
{
    return {cv::Matx33f(transform.rotation()), cv::Matx31f(transform.translation())};
}

armvo::Pose at(double x)
{
    return pose(cv::Affine3d(cv::Matx33d::eye(), {x, 0, 0}));
}
}

TEST_CASE("Pose graph distributes a metric loop correction according to measurement weights")
{
    const std::vector<armvo::Pose> initial{at(10), at(11), at(12)};
    // Equal odometry variances and four times as much information on the loop.
    const auto result = armvo::PoseGraphOptimizer::run(initial, {
        {0, 1, at(1)}, {1, 2, at(1)}, {0, 2, at(1.1), 0.5, 1}});
    REQUIRE(result.size() == 3);
    CHECK(result[0].translation == initial[0].translation);
    CHECK(result[1].translation(0) == Approx(10.6).margin(1e-4));
    CHECK(result[2].translation(0) == Approx(11.2).margin(1e-4));
}

TEST_CASE("Pose graph recovers camera-to-world rotations and translations with reversed edges")
{
    const cv::Affine3d a(cv::Vec3d(0.3, 0.2, -0.4), {3, -2, 4});
    const cv::Affine3d b = a * cv::Affine3d(cv::Vec3d(-0.2, 0, 0.4), {1, 2, 3});
    const cv::Affine3d c = b * cv::Affine3d(cv::Vec3d(0.1, 0.5, 0), {2, -1, 1});
    const std::vector<armvo::PoseConstraint> edges{
        {1, 0, pose(b.inv()*a)}, {1, 2, pose(b.inv()*c)}, {0, 2, pose(a.inv()*c)}};
    const auto result = armvo::PoseGraphOptimizer::run({pose(a), pose(a), pose(b)}, edges);
    REQUIRE(result.size() == 3);
    CHECK(result[0].rotation == pose(a).rotation);
    CHECK(cv::norm(result[1].rotation - pose(b).rotation) < 1e-4);
    CHECK(cv::norm(result[1].translation - pose(b).translation) < 1e-4);
    CHECK(cv::norm(result[2].rotation - pose(c).rotation) < 1e-4);
    CHECK(cv::norm(result[2].translation - pose(c).translation) < 1e-4);
}

TEST_CASE("Pose graph handles trivial graphs and rejects invalid measurements")
{
    CHECK(armvo::PoseGraphOptimizer::run({}, {}).empty());
    REQUIRE(armvo::PoseGraphOptimizer::run({at(4)}, {}).front().translation == at(4).translation);
    CHECK_THROWS_AS(armvo::PoseGraphOptimizer::run({at(0), at(1)}, {}), std::invalid_argument);
    CHECK_THROWS_AS(armvo::PoseGraphOptimizer::run({at(0)}, {{0, 1, at(1)}}), std::invalid_argument);
    CHECK_THROWS_AS(armvo::PoseGraphOptimizer::run({at(0)}, {{0, 0, at(1)}}), std::invalid_argument);
    CHECK_THROWS_AS(armvo::PoseGraphOptimizer::run({at(0), at(1)}, {{0, 1, at(1), 0, 1}}), std::invalid_argument);
    CHECK_THROWS_AS(armvo::PoseGraphOptimizer::run({at(std::numeric_limits<double>::quiet_NaN())}, {}), std::invalid_argument);
    auto invalid = at(0);
    invalid.rotation(0,0) = -1;
    CHECK_THROWS_AS(armvo::PoseGraphOptimizer::run({invalid}, {}), std::invalid_argument);
}

TEST_CASE("Adding a loop corrects the interior of a drifting odometry chain")
{
    constexpr size_t last = 50;
    std::vector<armvo::Pose> initial;
    std::vector<armvo::PoseConstraint> edges;
    for (size_t i = 0; i <= last; ++i)
    {
        initial.push_back(at(i));
        if (i > 0)
        {
            edges.push_back({i - 1, i, at(1)});
        }
    }
    const auto odometry = armvo::PoseGraphOptimizer::run(initial, edges);
    CHECK(odometry.back().translation == initial.back().translation);
    edges.push_back({0, last, at(40), 0.1, 1});
    const auto corrected = armvo::PoseGraphOptimizer::run(initial, edges);
    CHECK(corrected.front().translation == initial.front().translation);
    CHECK(corrected[last / 2].translation(0) == Approx(20).margin(0.01));
    CHECK(corrected.back().translation(0) == Approx(40).margin(0.01));
}

TEST_CASE("PoseConstraint rejects invalid values at construction")
{
    using armvo::PoseConstraint;
    CHECK_THROWS_AS(PoseConstraint(3, 3, at(0)), std::invalid_argument);
    for (double sigma : {0.0, -1.0, std::numeric_limits<double>::infinity(),
                         std::numeric_limits<double>::quiet_NaN()})
    {
        CHECK_THROWS_AS(PoseConstraint(0, 1, at(0), sigma, 1), std::invalid_argument);
        CHECK_THROWS_AS(PoseConstraint(0, 1, at(0), 1, sigma), std::invalid_argument);
    }
    auto bad = at(0);
    bad.rotation(0,0) = 2;
    CHECK_THROWS_AS(PoseConstraint(0, 1, bad), std::invalid_argument);
}

TEST_CASE("Pose graph agrees with GTSAM on a noisy 3D trajectory with weighted loops")
{
    cv::FileStorage fixture(POSE_GRAPH_REFERENCE, cv::FileStorage::READ);
    REQUIRE(fixture.isOpened());
    const auto readPose = [](const cv::FileNode& row) {
        REQUIRE(row.size() == 12);
        armvo::Pose p;
        for (int r = 0; r < 3; ++r)
        {
            for (int c = 0; c < 3; ++c)
            {
                p.rotation(r,c) = float(row[4*r+c]);
            }
            p.translation(r) = float(row[4*r+3]);
        }
        return p;
    };

    std::vector<armvo::Pose> initial;
    for (const auto& node : fixture["initial"]) initial.push_back(readPose(node));
    std::vector<armvo::PoseConstraint> edges;
    for (const auto& e : fixture["edges"])
    {
        edges.emplace_back(int(e["a"]), int(e["b"]), readPose(e["measurement"]),
                           double(e["ts"]), double(e["rs"]));
    }
    const auto optimized = armvo::PoseGraphOptimizer::run(initial, edges);
    REQUIRE(optimized.size() == 10);
    REQUIRE(optimized.size() == fixture["expected"].size());
    double maxMeters = 0, maxRadians = 0;
    for (size_t i = 0; i < optimized.size(); ++i)
    {
        const auto reference = readPose(fixture["expected"][int(i)]);
        REQUIRE(cv::checkRange(optimized[i].rotation));
        REQUIRE(cv::checkRange(optimized[i].translation));
        maxMeters = std::max(maxMeters, cv::norm(optimized[i].translation - reference.translation));
        const cv::Matx33d delta = cv::Matx33d(reference.rotation).t() * cv::Matx33d(optimized[i].rotation);
        maxRadians = std::max(maxRadians, cv::norm(cv::Affine3d(delta).rvec()));
    }
    CHECK(maxMeters < 0.005);
    CHECK(maxRadians < 0.002);
}
