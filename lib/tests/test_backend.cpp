#include "Backend.hpp"

#include <catch2/catch.hpp>
#include <opencv2/core.hpp>

#include <chrono>
#include <future>
#include <stdexcept>
#include <thread>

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

constexpr std::size_t revisitIndex = 100;

void advanceToRevisit(armvo::Backend& backend, std::size_t nextIndex)
{
    for (std::size_t i = nextIndex; i < revisitIndex; ++i)
    {
        backend.submit({});
    }
}

void submitLoop(armvo::Backend& backend)
{
    backend.submit(observation(0, true));
    backend.submit(observation(-0.7f, false));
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
    CHECK(start == 0);
    REQUIRE(corrected.size() > revisitIndex);
    CHECK(cv::norm(corrected.front().translation) == 0);
    CHECK(cv::norm(corrected[1].translation - corrected[2].translation) == 0);
    CHECK(cv::norm(corrected[revisitIndex].translation) < 0.299);
    const auto expected = corrected[revisitIndex].translation + corrected[revisitIndex].rotation * cv::Matx31f(0.8f, 0, 0);
    if (corrected.size() == revisitIndex + 2)
    {
        CHECK(cv::norm(corrected[revisitIndex + 1].translation - expected) < 1e-5);
    }
    CHECK(cv::norm(backend.submit({}).translation - expected) < 1e-5);
    backend.wait();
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
        CHECK(cv::norm(backend.submit({}).translation) < 0.299);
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
    CHECK_THROWS_WITH(backend.submit({}), "callback failure");
}

TEST_CASE("Backend accepts new odometry while the previous correction callback is running")
{
    std::promise<float> entered;
    std::promise<void> resume;
    auto ready = entered.get_future();
    auto release = resume.get_future();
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
    const float corrected = ready.get();
    backend.setTrajectoryUpdateCallback({});
    const auto next = backend.submit(observation(0.5f, false));
    resume.set_value();
    backend.wait();
    CHECK(next.translation(0) == Approx(corrected + 0.5f).margin(1e-5));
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
