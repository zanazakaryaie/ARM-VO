#include "Backend.hpp"

#include <catch2/catch.hpp>
#include <opencv2/core.hpp>

#include <chrono>
#include <cmath>
#include <future>
#include <stdexcept>
#include <thread>
#include <utility>

namespace
{
armvo::CameraConfig calibration()
{
    armvo::CameraConfig camera;
    camera.intrinsics = {400, 0, 280, 0, 400, 200, 0, 0, 1};
    return camera;
}

armvo::BackendFrame observation(float step, bool revisit)
{
    armvo::BackendFrame frame;
    frame.previousFromCurrent.translation = {step, 0, 0};
    frame.descriptor = (cv::Mat_<float>(1, 2) << (revisit ? 1.f : 0.f), (revisit ? 0.f : 1.f));
    frame.gray = cv::Mat(400, 560, CV_8U);
    cv::RNG rng(17);
    rng.fill(frame.gray, cv::RNG::UNIFORM, 0, 256);
    for (int row = 0; row < 5; ++row)
    {
        for (int col = 0; col < 7; ++col)
        {
            const cv::Point2f pixel(60 + 70 * col, 60 + 70 * row);
            frame.corners.emplace_back(pixel.x, pixel.y, 1);
            const float depth = rng.uniform(9.f, 20.f);
            frame.tracks.push_back({pixel + cv::Point2f(400 * step / depth, 0), pixel});
        }
    }
    return frame;
}

constexpr std::size_t minAcceptedGap = 100;
constexpr std::size_t revisitIndex = minAcceptedGap + 1; // One skipped output in submitLoop.

void advanceToRevisit(armvo::Backend& backend, std::size_t nextIndex)
{
    for (std::size_t i = nextIndex; i < minAcceptedGap; ++i)
    {
        // Accepted odometry without appearance features still advances the graph.
        backend.submit(armvo::BackendFrame{});
    }
}

void submitLoop(armvo::Backend& backend)
{
    backend.submit(observation(0, true));
    backend.submit(observation(-0.7f, false));
    backend.submit(std::nullopt);
    advanceToRevisit(backend, 2);
    backend.submit(observation(1, true));
}
} // namespace

TEST_CASE("Backend closes a metric loop and propagates the correction through subsequent motion")
{
    std::thread::id worker;
    std::vector<armvo::Pose> corrected;
    std::size_t start = 42;
    int count = 0;
    armvo::Backend backend(calibration());
    backend.setTrajectoryUpdateCallback([&](const std::vector<armvo::Pose>& poses, std::size_t first) {
        ++count;
        start = first;
        corrected = poses;
        worker = std::this_thread::get_id();
    });

    submitLoop(backend);
    backend.submit(observation(0.8f, false));
    backend.wait();
    REQUIRE(count == 1);
    CHECK(worker != std::this_thread::get_id());
    REQUIRE(start == 1);
    const auto revisit = revisitIndex - start;
    REQUIRE(corrected.size() > revisit);
    CHECK(corrected[0].translation == corrected[1].translation);
    CHECK(cv::norm(corrected[revisit].translation) < 0.299);
    // Collinear steps share the correction in proportion to their variances.
    const double firstCorrection = -0.7 - corrected.front().translation(0);
    const double lastCorrection = 1.0 - (corrected[revisit].translation(0) - corrected[revisit - 1].translation(0));
    CHECK(firstCorrection == Approx(0.7 * 0.7 * lastCorrection).margin(1e-5));
    const auto expected = corrected[revisit].translation + corrected[revisit].rotation * cv::Matx31f(0.8f, 0, 0);
    if (corrected.size() == revisit + 2)
    {
        CHECK(cv::norm(corrected.back().translation - expected) < 1e-5);
    }
    CHECK(cv::norm(backend.submit(std::nullopt).translation - expected) < 1e-5);
    backend.wait();
}

TEST_CASE("Backend assigns more of a loop correction to the step with weak parallax")
{
    std::vector<armvo::Pose> corrected;
    armvo::Backend backend(calibration());
    backend.setTrajectoryUpdateCallback([&](const std::vector<armvo::Pose>& poses, std::size_t) {
        corrected = poses;
    });
    backend.submit(observation(0, true));
    const auto features = observation(-0.4f, false);
    for (int i = 0; i < 2; ++i)
    {
        // Both steps have the same length. Only the second has measurable parallax.
        armvo::BackendFrame motion;
        motion.previousFromCurrent.translation = {-0.4f, 0, 0};
        for (const auto& track : features.tracks)
        {
            motion.currentPoints.push_back(track.current);
            motion.previousPoints.push_back(i == 0 ? track.current : track.previous);
        }
        motion.inlierMask = cv::Mat::ones(static_cast<int>(features.tracks.size()), 1, CV_8U);
        backend.submit(std::move(motion));
    }
    advanceToRevisit(backend, 3);
    backend.submit(observation(1, true));
    backend.wait();

    REQUIRE(corrected.size() == minAcceptedGap);
    const double firstStep = corrected[0].translation(0);
    const double secondStep = corrected[1].translation(0) - firstStep;
    CHECK(std::abs(firstStep + 0.4) > 2 * std::abs(secondStep + 0.4));
}

TEST_CASE("Backend applies corrections without a subscriber and drains on destruction")
{
    int calls = 0;
    {
        armvo::Backend backend(calibration());
        backend.setTrajectoryUpdateCallback([&](const std::vector<armvo::Pose>&, std::size_t) { ++calls; });
        backend.setTrajectoryUpdateCallback({});
        submitLoop(backend);
        backend.wait();
        CHECK(cv::norm(backend.submit(std::nullopt).translation) < 0.299);
    }
    CHECK(calls == 0);
    {
        armvo::Backend backend(calibration());
        backend.setTrajectoryUpdateCallback([&](const std::vector<armvo::Pose>&, std::size_t) { ++calls; });
        submitLoop(backend);
    }
    CHECK(calls == 1);
}

TEST_CASE("Backend rejects weak geometry and retries on a subsequent observation")
{
    int calls = 0;
    armvo::Backend backend(calibration());
    backend.setTrajectoryUpdateCallback([&](const std::vector<armvo::Pose>&, std::size_t) { ++calls; });
    backend.submit(observation(0, true));
    backend.submit(observation(-1, false));
    advanceToRevisit(backend, 2);
    backend.submit(observation(0, true));
    backend.wait();
    CHECK(calls == 0);
    backend.submit(observation(1, true));
    backend.wait();
    CHECK(calls == 1);
}

TEST_CASE("Backend propagates worker errors to the caller")
{
    armvo::Backend backend(calibration());
    backend.setTrajectoryUpdateCallback([](const std::vector<armvo::Pose>&, std::size_t) {
        throw std::runtime_error("callback failure");
    });
    submitLoop(backend);
    CHECK_THROWS_WITH(backend.wait(), "callback failure");
    CHECK_THROWS_WITH(backend.submit(std::nullopt), "callback failure");
}

TEST_CASE("Overlapping loops replay queued motion and skipped outputs after the second correction")
{
    std::promise<float> entered;
    std::promise<void> resume;
    auto ready = entered.get_future();
    auto release = resume.get_future();
    std::size_t start = 0;
    std::vector<armvo::Pose> corrected;
    armvo::Backend backend(calibration());
    backend.setTrajectoryUpdateCallback([&](const std::vector<armvo::Pose>& poses, std::size_t) {
        entered.set_value(poses.back().translation(0));
        if (release.wait_for(std::chrono::seconds(5)) != std::future_status::ready)
        {
            throw std::runtime_error("Frontend blocked by callback");
        }
    });
    submitLoop(backend);
    REQUIRE(ready.wait_for(std::chrono::seconds(5)) == std::future_status::ready);
    const float firstTip = ready.get();
    backend.setTrajectoryUpdateCallback([&](const std::vector<armvo::Pose>& poses, std::size_t first) {
        start = first;
        corrected = poses;
    });

    // Hold the worker in the first callback until the entire tail is queued.
    armvo::BackendFrame motion;
    motion.previousFromCurrent.translation = {0.5f, 0, 0};
    const auto next = backend.submit(motion);
    backend.submit(observation(-1, false)); // Matches vertex 1 inside the previous loop.
    backend.submit(motion);
    backend.submit(std::nullopt);
    resume.set_value();
    backend.wait();
    CHECK(next.translation(0) == Approx(firstTip + 0.5f).margin(1e-5));
    REQUIRE(start == 1);
    REQUIRE(corrected.size() == revisitIndex + 4);
    const auto& tip = corrected[revisitIndex + 2 - start];
    const auto expected = tip.translation + tip.rotation * motion.previousFromCurrent.translation;
    CHECK(cv::norm(corrected[corrected.size() - 2].translation - expected) < 1e-5);
    CHECK(corrected.back().translation == corrected[corrected.size() - 2].translation);
    CHECK(cv::norm(backend.submit(std::nullopt).translation - expected) < 1e-5);
    backend.wait();
}

TEST_CASE("Backend requires the appearance gate even for identical local features")
{
    int calls = 0;
    armvo::Backend backend(calibration());
    backend.setTrajectoryUpdateCallback([&](const std::vector<armvo::Pose>&, std::size_t) { ++calls; });
    backend.submit(observation(0, true));
    advanceToRevisit(backend, 1);
    backend.submit(observation(1, false));
    backend.wait();
    CHECK(calls == 0);
}

TEST_CASE("Backend excludes stopped frames from the loop gap and preserves output indices")
{
    std::vector<armvo::Pose> corrected;
    std::size_t start = 0;
    armvo::Backend backend(calibration());
    backend.setTrajectoryUpdateCallback([&](const std::vector<armvo::Pose>& poses, std::size_t first) {
        start = first;
        corrected = poses;
    });
    backend.submit(observation(0, true));
    for (std::size_t i = 0; i < minAcceptedGap; ++i)
    {
        backend.submit(std::nullopt);
    }
    backend.submit(observation(1, true));
    backend.wait();
    REQUIRE(corrected.empty());

    advanceToRevisit(backend, 2);
    backend.submit(observation(-1, true));
    backend.wait();
    CHECK(start == minAcceptedGap + 1);
    REQUIRE(corrected.size() == minAcceptedGap);
    CHECK(corrected.front().translation(0) == Approx(1.0f));
}

TEST_CASE("A second independent loop updates only frames after its matched pose and repeated outputs")
{
    std::vector<armvo::Pose> corrected;
    std::vector<std::size_t> starts;
    armvo::Backend backend(calibration());
    backend.setTrajectoryUpdateCallback([&](const std::vector<armvo::Pose>& poses, std::size_t first) {
        starts.push_back(first);
        corrected = poses;
    });
    submitLoop(backend);
    backend.wait();

    auto match = observation(3, true);
    match.descriptor *= -1;
    const auto anchor = backend.submit(std::move(match));
    backend.submit(std::nullopt);
    armvo::BackendFrame motion;
    motion.previousFromCurrent.translation = {-0.7f, 0, 0};
    backend.submit(motion);
    advanceToRevisit(backend, 2);
    auto revisit = observation(1, true);
    revisit.descriptor *= -1;
    backend.submit(std::move(revisit));
    backend.wait();

    REQUIRE(starts.size() == 2);
    CHECK(starts.front() == 1);
    CHECK(starts.back() == revisitIndex + 3);
    REQUIRE(corrected.size() == minAcceptedGap);
    CHECK(cv::norm(corrected.back().translation - anchor.translation) < 0.299);
}

TEST_CASE("Backend integrates motion without a descriptor even when the first descriptor is unavailable")
{
    armvo::Backend backend(calibration());
    backend.submit(armvo::BackendFrame{});
    armvo::BackendFrame motion;
    motion.previousFromCurrent.translation = {1.5f, 0, 0};
    CHECK(backend.submit(motion).translation(0) == Approx(1.5));
    CHECK(backend.submit(std::nullopt).translation(0) == Approx(1.5));
    CHECK(backend.submit(observation(0.5f, true)).translation(0) == Approx(2.0));
    backend.wait();
}
