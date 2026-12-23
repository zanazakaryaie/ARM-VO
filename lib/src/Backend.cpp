#include "Backend.hpp"

#include "LoopDetector.hpp"

#include <array>
#include <condition_variable>
#include <deque>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

namespace armvo
{

namespace
{
constexpr std::size_t queueCapacity = 4;
// Per-step odometry noise in metres and radians.
constexpr double translationStdDev = 0.05;
constexpr double rotationStdDev = 0.003;

Pose compose(const Pose& worldFromPrevious, const Pose& previousFromCurrent)
{
    return {worldFromPrevious.rotation * previousFromCurrent.rotation,
            worldFromPrevious.translation + worldFromPrevious.rotation * previousFromCurrent.translation};
}
} // namespace

class Backend::Impl
{
    LoopDetector mDetector;
    LoopPoseEstimator mEstimator;
    std::vector<Pose> mPoses;
    std::vector<PoseConstraint> mConstraints;
    std::vector<std::size_t> mFrameToVertex;

    std::mutex mMutex;
    std::condition_variable mChanged;
    std::deque<BackendFrame> mQueue;
    Pose mLatest{cv::Matx33f::eye(), cv::Matx31f::zeros()};
    std::shared_ptr<ArmVo::TrajectoryUpdateCallback> mCallback;
    std::exception_ptr mFailure;
    bool mBusy = false;
    bool mStopping = false;
    std::thread mWorker;

public:
    explicit Impl(const CameraConfig& camera)
        : mEstimator(camera), mWorker(&Impl::run, this)
    {
    }

    ~Impl()
    {
        {
            std::scoped_lock lock(mMutex);
            mStopping = true;
        }
        mChanged.notify_all();
        mWorker.join();
    }

    Pose submit(BackendFrame frame)
    {
        std::unique_lock lock(mMutex);
        mChanged.wait(lock, [this] { return mQueue.size() < queueCapacity || mFailure; });
        checkFailure();
        mQueue.push_back(std::move(frame));
        if (!mQueue.back().descriptor.empty())
        {
            mLatest = compose(mLatest, mQueue.back().previousFromCurrent);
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
        mChanged.wait(lock, [this] { return (mQueue.empty() && !mBusy) || mFailure; });
        checkFailure();
    }

private:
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
                BackendFrame frame;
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

    void process(const BackendFrame& frame)
    {
        if (frame.descriptor.empty())
        {
            if (mPoses.empty())
            {
                throw std::invalid_argument("The initial frame cannot be skipped");
            }
            // A skipped output repeats the preceding pose, even after optimization.
            mFrameToVertex.push_back(mPoses.size() - 1);
            mDetector.observe({}, {}, {});
            return;
        }

        const auto vertex = mPoses.size();
        mFrameToVertex.push_back(vertex);
        if (vertex == 0)
        {
            mPoses.push_back({cv::Matx33f::eye(), cv::Matx31f::zeros()});
        }
        else
        {
            mConstraints.emplace_back(vertex - 1, vertex, frame.previousFromCurrent,
                                      translationStdDev, rotationStdDev);
            mPoses.push_back(compose(mPoses.back(), frame.previousFromCurrent));
        }

        const auto loop = mDetector.observe(frame.descriptor, frame.gray, frame.corners, frame.tracks,
                                            frame.previousFromCurrent, mEstimator);
        if (!loop)
        {
            return;
        }
        mConstraints.emplace_back(mFrameToVertex[loop->from], vertex, loop->relativePose,
                                  loop->translationStdDev, loop->rotationStdDev);
        mPoses = PoseGraphOptimizer::run(mPoses, mConstraints);
        publish();
    }

    void publish()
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
            for (const auto& pending : mQueue)
            {
                if (!pending.descriptor.empty())
                {
                    mLatest = compose(mLatest, pending.previousFromCurrent);
                }
                tail[count++] = mLatest;
            }
        }
        if (callback)
        {
            std::vector<Pose> trajectory;
            trajectory.reserve(mFrameToVertex.size() + count);
            for (auto vertex : mFrameToVertex)
            {
                trajectory.push_back(mPoses[vertex]);
            }
            trajectory.insert(trajectory.end(), tail.begin(), tail.begin() + count);
            (*callback)(trajectory, 0);
        }
    }
};

Backend::Backend(const CameraConfig& camera)
    : mImpl(std::make_shared<Impl>(camera))
{
}

Pose Backend::submit(BackendFrame frame)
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
