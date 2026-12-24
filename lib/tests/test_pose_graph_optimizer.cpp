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
    std::vector<armvo::Pose> result{at(10), at(11), at(12)};
    // Equal odometry variances and four times as much information on the loop.
    const std::vector<armvo::PoseConstraint> edges{
        {0, 1, at(1)}, {1, 2, at(1)}, {0, 2, at(1.1), 0.5, 1}};
    REQUIRE(armvo::PoseGraphOptimizer::run(result, edges, true) == 0);
    REQUIRE(result.size() == 3);
    CHECK(result[0].translation == at(10).translation);
    CHECK(result[1].translation(0) == Approx(10.6).margin(1e-4));
    CHECK(result[2].translation(0) == Approx(11.2).margin(1e-4));
}

TEST_CASE("Pose graph recovers camera-to-world rotations and translations with reversed edges")
{
    const cv::Affine3d a(cv::Vec3d(0.3, 0.2, -0.4), {3, -2, 4});
    const cv::Affine3d b = a * cv::Affine3d(cv::Vec3d(-0.2, 0, 0.4), {1, 2, 3});
    const cv::Affine3d c = b * cv::Affine3d(cv::Vec3d(0.1, 0.5, 0), {2, -1, 1});
    const std::vector<armvo::PoseConstraint> edges{
        {1, 2, pose(b.inv()*c)}, {1, 0, pose(b.inv()*a)}, {0, 2, pose(a.inv()*c)}};
    std::vector<armvo::Pose> result{pose(a), pose(a), pose(b)};
    REQUIRE(armvo::PoseGraphOptimizer::run(result, edges, true) == 0);
    REQUIRE(result.size() == 3);
    CHECK(result[0].rotation == pose(a).rotation);
    CHECK(cv::norm(result[1].rotation - pose(b).rotation) < 1e-4);
    CHECK(cv::norm(result[1].translation - pose(b).translation) < 1e-4);
    CHECK(cv::norm(result[2].rotation - pose(c).rotation) < 1e-4);
    CHECK(cv::norm(result[2].translation - pose(c).translation) < 1e-4);
}

TEST_CASE("Pose graph handles trivial graphs and rejects invalid measurements")
{
    using armvo::PoseGraphOptimizer;
    std::vector<armvo::Pose> poses;
    CHECK(PoseGraphOptimizer::run(poses, {}, true) == 0);
    CHECK(poses.empty());
    poses.push_back(at(4));
    CHECK(PoseGraphOptimizer::run(poses, {}, true) == 0);
    REQUIRE(poses.size() == 1);
    CHECK(poses.front().translation == at(4).translation);
    CHECK_THROWS_AS(PoseGraphOptimizer::run(poses, {{0, 1, at(1)}}, true), std::invalid_argument);
    CHECK_THROWS_AS(PoseGraphOptimizer::run(poses, {{0, 0, at(1)}}, true), std::invalid_argument);
    poses.front() = at(std::numeric_limits<double>::quiet_NaN());
    CHECK_THROWS_AS(PoseGraphOptimizer::run(poses, {}, true), std::invalid_argument);
    poses.front() = at(0);
    poses.front().rotation(0,0) = -1;
    CHECK_THROWS_AS(PoseGraphOptimizer::run(poses, {}, true), std::invalid_argument);

    poses = {at(0), at(1)};
    CHECK_THROWS_AS(PoseGraphOptimizer::run(poses, {}, true), std::invalid_argument);
    CHECK_THROWS_AS(PoseGraphOptimizer::run(poses, {{0, 1, at(1), 0, 1}}, true), std::invalid_argument);
    CHECK_THROWS_AS(PoseGraphOptimizer::run(poses, {{0, 1, at(2), 1e-200, 1}}, true), std::domain_error);
    REQUIRE(poses.size() == 2);
    CHECK(poses.back().translation == at(1).translation);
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
    auto corrected = initial;
    armvo::PoseGraphOptimizer::run(corrected, edges, true);
    CHECK(corrected.back().translation == initial.back().translation);
    edges.push_back({0, last, at(40), 0.1, 1});
    armvo::PoseGraphOptimizer::run(corrected, edges, true);
    CHECK(corrected.front().translation == initial.front().translation);
    CHECK(corrected[last / 2].translation(0) == Approx(20).margin(0.01));
    CHECK(corrected.back().translation(0) == Approx(40).margin(0.01));
}

TEST_CASE("Partial loop optimization agrees with a full solve and leaves the prefix untouched")
{
    using armvo::PoseConstraint;
    using armvo::PoseGraphOptimizer;
    const cv::Affine3d step(cv::Vec3d(0, 0.04, 0), {0.2, 0, 1});
    const auto odometry = pose(cv::Affine3d(cv::Vec3d(0, 0.043, 0), {0.2, 0, 1.02}));
    std::vector<armvo::Pose> poses{at(3)};
    std::vector<PoseConstraint> edges;
    auto closeLoop = [&](std::size_t from, std::size_t to, std::size_t expectedAnchor) {
        CAPTURE(from, to, expectedAnchor);
        for (std::size_t i = poses.size(); i <= to; ++i)
        {
            edges.emplace_back(i - 1, i, odometry, 0.05, 0.003);
            const auto& prev = poses.back();
            poses.push_back({prev.rotation * odometry.rotation,
                             prev.translation + prev.rotation * odometry.translation});
        }
        cv::Affine3d measurement = cv::Affine3d::Identity();
        for (std::size_t i = from; i < to; ++i)
        {
            measurement = measurement * step;
        }
        edges.emplace_back(from, to, pose(measurement), 0.08, 0.005, PoseConstraint::Type::LoopClosure);

        const auto before = poses;
        auto reference = poses;
        REQUIRE(PoseGraphOptimizer::run(reference, edges, true) == 0);
        REQUIRE(PoseGraphOptimizer::run(poses, edges) == expectedAnchor);
        REQUIRE(poses.size() == before.size());
        CHECK(cv::norm(poses.back().translation - before.back().translation) > 1e-3);
        for (std::size_t i = 0; i < poses.size(); ++i)
        {
            CAPTURE(i);
            if (i <= expectedAnchor)
            {
                CHECK(poses[i].rotation == before[i].rotation);
                CHECK(poses[i].translation == before[i].translation);
            }
            CHECK(cv::norm(poses[i].rotation - reference[i].rotation) < 1e-5);
            CHECK(cv::norm(poses[i].translation - reference[i].translation) < 1e-4);
        }
    };

    SECTION("separate loops and loops touching at a single pose")
    {
        closeLoop(2, 7, 2);
        closeLoop(9, 14, 9);
        closeLoop(14, 19, 14);
    }
    SECTION("a later loop reconnects two previously independent regions")
    {
        closeLoop(2, 7, 2);
        closeLoop(9, 14, 9);
        closeLoop(5, 17, 2);
    }
    SECTION("a chain of overlapping loops reaches back through two earlier closures")
    {
        closeLoop(2, 7, 2);
        closeLoop(5, 10, 2);
        closeLoop(8, 12, 2);
    }
    SECTION("the new loop encloses a previous one")
    {
        closeLoop(5, 9, 5);
        closeLoop(2, 12, 2);
    }
    SECTION("a crossing loop reaches the origin")
    {
        closeLoop(0, 7, 0);
        closeLoop(3, 11, 0);
    }
}

TEST_CASE("A failed partial solve preserves the trajectory")
{
    using armvo::PoseGraphOptimizer;
    std::vector<armvo::Pose> poses{at(0), at(1), at(2)};
    std::vector<armvo::PoseConstraint> edges{{0, 1, at(1)}, {1, 2, at(1)}};
    CHECK_THROWS_AS(PoseGraphOptimizer::run(poses, edges), std::invalid_argument);

    // The loop reaches the latest pose but leaves pose 1 disconnected.
    const std::vector<armvo::PoseConstraint> disconnected{
        {0, 2, at(2), 1, 1, armvo::PoseConstraint::Type::LoopClosure}};
    CHECK_THROWS_AS(PoseGraphOptimizer::run(poses, disconnected), std::invalid_argument);

    edges.emplace_back(1, 2, at(2), 1e-200, 1, armvo::PoseConstraint::Type::LoopClosure);
    CHECK_THROWS_AS(PoseGraphOptimizer::run(poses, edges), std::domain_error);
    for (std::size_t i = 0; i < poses.size(); ++i)
    {
        CHECK(poses[i].translation == at(i).translation);
        CHECK(poses[i].rotation == at(i).rotation);
    }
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

    std::vector<armvo::Pose> optimized;
    for (const auto& node : fixture["initial"])
    {
        optimized.push_back(readPose(node));
    }
    std::vector<armvo::PoseConstraint> edges;
    for (const auto& e : fixture["edges"])
    {
        edges.emplace_back(int(e["a"]), int(e["b"]), readPose(e["measurement"]),
                           double(e["ts"]), double(e["rs"]));
    }
    armvo::PoseGraphOptimizer::run(optimized, edges, true);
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
    CHECK(maxMeters < 1e-5);
    CHECK(maxRadians < 1e-5);
}

TEST_CASE("Robust loop edges limit false corrections while allowing genuine drift correction")
{
    using Type = armvo::PoseConstraint::Type;
    constexpr std::size_t last = 100;
    std::vector<armvo::Pose> initial{at(0)};
    std::vector<armvo::PoseConstraint> edges;
    for (std::size_t i = 1; i <= last; ++i)
    {
        initial.push_back(at(i));
        edges.emplace_back(i - 1, i, at(1), 0.05, 0.003);
    }

    SECTION("a plausible two-metre drift is corrected despite a large initial normalized error")
    {
        edges.emplace_back(0, last, at(98), 0.15, 0.01, Type::LoopClosure);
        armvo::PoseGraphOptimizer::run(initial, edges);
        CHECK(initial.back().translation(0) == Approx(98).margin(0.25));
    }

    SECTION("one grossly inconsistent loop has much less influence than a Gaussian measurement")
    {
        edges.emplace_back(0, last, at(10), 0.15, 0.01, Type::LoopClosure);
        auto robust = initial;
        armvo::PoseGraphOptimizer::run(robust, edges);
        edges.pop_back();
        edges.emplace_back(0, last, at(10), 0.15, 0.01, Type::Odometry);
        auto gaussian = initial;
        armvo::PoseGraphOptimizer::run(gaussian, edges, true);
        const double robustError = cv::norm(robust.back().translation - initial.back().translation);
        const double gaussianError = cv::norm(gaussian.back().translation - initial.back().translation);
        CHECK(robustError < 0.1 * gaussianError);
    }
}
