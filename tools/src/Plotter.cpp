#include "Plotter.hpp"
#include "TrajectoryPlotter.hpp"

#include <mutex>
#include <utility>

#include <opencv2/highgui.hpp>

namespace armvo::tools
{

class Plotter::Impl
{
    std::mutex mMutex;
    cv::Mat mFrame;
    TrajectoryPlotter mTrajectory;
    bool mWindowsAreOpen = false;

public:
    void update(const cv::Mat& frame, const armvo::Pose& pose, const armvo::Pose* gt = nullptr)
    {
        cv::Mat nextFrame = frame.clone();
        std::scoped_lock lock(mMutex);
        if (gt)
        {
            mTrajectory.submit(pose, *gt);
        }
        else
        {
            mTrajectory.submit(pose);
        }
        mFrame = std::move(nextFrame);
    }

    void updateHistory(const std::vector<armvo::Pose>& poses, std::size_t firstFrameIndex)
    {
        std::scoped_lock lock(mMutex);
        mTrajectory.updateHistory(poses, firstFrameIndex);
    }

    void plot()
    {
        cv::Mat frame, trajectory;
        {
            std::scoped_lock lock(mMutex);
            frame = mFrame;
            trajectory = mTrajectory.render();
        }

        cv::imshow("Frame", frame);
        cv::imshow("Trajectory", trajectory);
        cv::waitKey(1);
        mWindowsAreOpen = true;
    }

    ~Impl()
    {
        if (mWindowsAreOpen)
        {
            try
            {
                cv::destroyWindow("Frame");
                cv::destroyWindow("Trajectory");
            }
            catch (...)
            {
            }
        }
    }
};

Plotter::Plotter()
{
    mImpl = std::make_shared<Impl>();
}

void Plotter::update(const cv::Mat& frame, const armvo::Pose& pose)
{
    mImpl->update(frame, pose);
}

void Plotter::update(const cv::Mat& frame, const armvo::Pose& pose, const armvo::Pose& gt)
{
    mImpl->update(frame, pose, &gt);
}

void Plotter::updateHistory(const std::vector<armvo::Pose>& poses, std::size_t firstFrameIndex)
{
    mImpl->updateHistory(poses, firstFrameIndex);
}

void Plotter::plot()
{
    mImpl->plot();
}

}
