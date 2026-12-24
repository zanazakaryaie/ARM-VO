#include "Backend.hpp"

#include "Geometry.hpp"
#include "LoopDetector.hpp"

#include <algorithm>
#include <array>
#include <condition_variable>
#include <deque>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

#include <opencv2/core.hpp>

namespace armvo
{

namespace
{
constexpr std::size_t queueCapacity = 4;
constexpr std::size_t rotationNormalizationInterval = 128;

Pose compose(const Pose& worldFromPrevious, const Pose& previousFromCurrent, std::size_t vertex)
{
    auto rotation = worldFromPrevious.rotation * previousFromCurrent.rotation;
    // Keep the axes orthonormal on long drives.
    if (vertex % rotationNormalizationInterval == 0)
    {
        const auto x = cv::normalize(cv::Vec3f(rotation.val));
        const auto z = cv::normalize(x.cross(cv::Vec3f(rotation.val + 3)));
        const auto y = z.cross(x);
        rotation = {x[0], x[1], x[2], y[0], y[1], y[2], z[0], z[1], z[2]};
    }
    return {rotation, worldFromPrevious.translation + worldFromPrevious.rotation * previousFromCurrent.translation};
}
} // namespace

class Backend::Impl
{
    LoopDetector mDetector;
    LoopPoseEstimator mEstimator;
    const cv::Matx33d mInverseIntrinsics;
    std::vector<Pose> mPoses;
    std::vector<PoseConstraint> mConstraints;
    std::vector<std::size_t> mFrameToVertex;

    std::mutex mMutex;
    std::condition_variable mChanged;
    std::deque<std::optional<BackendFrame>> mQueue;
    std::size_t mSubmittedPoses = 0;
    Pose mLatest{cv::Matx33f::eye(), cv::Matx31f::zeros()};
    std::shared_ptr<ArmVo::TrajectoryUpdateCallback> mCallback;
    std::exception_ptr mFailure;
    bool mBusy = false;
    bool mStopping = false;
    std::thread mWorker;

public:
    explicit Impl(const CameraConfig& camera)
        : mEstimator(camera), mInverseIntrinsics(cv::Matx33d(camera.intrinsics).inv())
    {
    }

    static std::shared_ptr<Impl> create(const CameraConfig& camera)
    {
        auto impl = std::make_shared<Impl>(camera);
        impl->mWorker = std::thread(&Impl::run, impl);
        return impl;
    }

    void shutdown()
    {
        const bool onWorker = mWorker.get_id() == std::this_thread::get_id();
        {
            std::scoped_lock lock(mMutex);
            mStopping = true;
            if (onWorker)
            {
                mQueue.clear();
            }
        }
        mChanged.notify_all();
        if (onWorker)
        {
            // The thread owns Impl until run() returns.
            mWorker.detach();
            return;
        }
        mWorker.join();
    }

    Pose submit(std::optional<BackendFrame> frame)
    {
        std::unique_lock lock(mMutex);
        checkCaller();
        mChanged.wait(lock, [this] { return mQueue.size() < queueCapacity || mFailure; });
        checkFailure();
        mQueue.push_back(std::move(frame));
        if (mQueue.back())
        {
            if (mSubmittedPoses > 0)
            {
                mLatest = compose(mLatest, mQueue.back()->previousFromCurrent, mSubmittedPoses);
            }
            ++mSubmittedPoses;
        }
        mChanged.notify_all();
        return mLatest;
    }

    void setTrajectoryUpdateCallback(ArmVo::TrajectoryUpdateCallback callback)
    {
        std::shared_ptr<ArmVo::TrajectoryUpdateCallback> next;
        if (callback)
        {
            next = std::make_shared<ArmVo::TrajectoryUpdateCallback>(std::move(callback));
        }
        std::scoped_lock lock(mMutex);
        mCallback.swap(next);
    }

    void wait()
    {
        std::unique_lock lock(mMutex);
        checkCaller();
        mChanged.wait(lock, [this] { return (mQueue.empty() && !mBusy) || mFailure; });
        checkFailure();
    }

private:
    void checkCaller() const
    {
        if (mStopping || mWorker.get_id() == std::this_thread::get_id())
        {
            throw std::logic_error("Cannot submit or wait from the backend callback");
        }
    }

    void checkFailure() const
    {
        if (mFailure)
        {
            std::rethrow_exception(mFailure);
        }
    }

    void run()
    {
        try
        {
            for (;;)
            {
                std::optional<BackendFrame> frame;
                {
                    std::unique_lock lock(mMutex);
                    mBusy = false;
                    mChanged.notify_all();
                    mChanged.wait(lock, [this] { return !mQueue.empty() || mStopping; });
                    if (mQueue.empty())
                    {
                        return;
                    }
                    frame = std::move(mQueue.front());
                    mQueue.pop_front();
                    mBusy = true;
                }
                mChanged.notify_all();
                process(frame);
            }
        }
        catch (...)
        {
            std::scoped_lock lock(mMutex);
            mFailure = std::current_exception();
            mChanged.notify_all();
        }
    }

    void process(const std::optional<BackendFrame>& observation)
    {
        if (!observation)
        {
            if (mPoses.empty())
            {
                throw std::invalid_argument("The initial frame cannot be skipped");
            }
            // A skipped output repeats the preceding pose, even after optimization.
            mFrameToVertex.push_back(mPoses.size() - 1);
            return;
        }

        // The detector and graph both count accepted poses, including motion-only
        // observations. Only mFrameToVertex also counts skipped outputs.
        const auto& frame = *observation;
        const auto vertex = mPoses.size();
        mFrameToVertex.push_back(vertex);
        if (vertex == 0)
        {
            mPoses.push_back({cv::Matx33f::eye(), cv::Matx31f::zeros()});
        }
        else
        {
            // The graph stores the inverse of the frontend motion, so swap the pixel pairs too.
            const auto noise = estimateMotionUncertainty(mInverseIntrinsics, frame.previousFromCurrent,
                                                         frame.currentPoints, frame.previousPoints, frame.inlierMask);
            mConstraints.emplace_back(vertex - 1, vertex, frame.previousFromCurrent,
                                      noise.translationStdDev, noise.rotationStdDev);
            mPoses.push_back(compose(mPoses.back(), frame.previousFromCurrent, vertex));
        }

        const auto loop = mDetector.observe(frame.descriptor, frame.gray, frame.corners, frame.tracks,
                                            frame.previousFromCurrent, mEstimator);
        if (!loop)
        {
            return;
        }
        mConstraints.push_back(*loop);
        std::size_t anchor;
        try
        {
            anchor = PoseGraphOptimizer::run(mPoses, mConstraints);
        }
        catch (const std::domain_error&)
        {
            // Keep the odometry chain and discard just the failed loop measurement.
            mConstraints.pop_back();
            mDetector.rejectLoop();
            return;
        }
        publish(anchor);
    }

    void publish(std::size_t anchor)
    {
        std::shared_ptr<ArmVo::TrajectoryUpdateCallback> callback;
        std::array<Pose, queueCapacity> tail;
        std::size_t count = 0;
        {
            std::scoped_lock lock(mMutex);
            callback = mCallback;
            // Replay the unoptimized tail under the same lock as submit(). New odometry
            // starts at the corrected tip even when the frontend is several frames ahead.
            mLatest = mPoses.back();
            auto vertex = mPoses.size();
            for (const auto& pending : mQueue)
            {
                if (pending)
                {
                    mLatest = compose(mLatest, pending->previousFromCurrent, vertex);
                    ++vertex;
                }
                tail[count++] = mLatest;
            }
        }
        if (callback)
        {
            // Skipped outputs sharing the fixed anchor are unchanged too.
            const auto first = std::upper_bound(mFrameToVertex.begin(), mFrameToVertex.end(), anchor);
            const auto start = static_cast<std::size_t>(first - mFrameToVertex.begin());
            std::vector<Pose> trajectory;
            trajectory.reserve(mFrameToVertex.size() - start + count);
            for (auto it = first; it != mFrameToVertex.end(); ++it)
            {
                trajectory.push_back(mPoses[*it]);
            }
            trajectory.insert(trajectory.end(), tail.begin(), tail.begin() + count);
            (*callback)(trajectory, start);
        }
    }
};

Backend::Backend(const CameraConfig& camera)
    : mImpl(Impl::create(camera))
{
}

Backend::~Backend()
{
    mImpl->shutdown();
}

Pose Backend::submit(std::optional<BackendFrame> frame)
{
    return mImpl->submit(std::move(frame));
}

void Backend::setTrajectoryUpdateCallback(ArmVo::TrajectoryUpdateCallback callback)
{
    mImpl->setTrajectoryUpdateCallback(std::move(callback));
}

void Backend::wait()
{
    mImpl->wait();
}

} // namespace armvo
