#include "TrajectoryPlotter.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

#include <opencv2/imgproc.hpp>

namespace armvo::tools
{

class TrajectoryPlotter::Impl
{
    static constexpr int IMAGE_SIZE = 500;
    static constexpr float BORDER = 5.0f;
    static constexpr int LINE_THICKNESS = 2;

    struct Bounds
    {
        float minX = -0.5f;
        float minZ = -0.5f;
        float maxX = 0.5f;
        float maxZ = 0.5f;

        void include(const cv::Matx31f& position)
        {
            minX = std::min(minX, position(0) - BORDER);
            minZ = std::min(minZ, position(2) - BORDER);
            maxX = std::max(maxX, position(0) + BORDER);
            maxZ = std::max(maxZ, position(2) + BORDER);
        }
    };

    std::vector<cv::Matx31f> mEstimated;
    std::vector<cv::Matx31f> mGroundTruth;
    Bounds mBounds;

public:
    void submit(const armvo::Pose& pose, const armvo::Pose* gt = nullptr)
    {
        validateTranslation(pose.translation);
        if (gt)
        {
            validateTranslation(gt->translation);
        }

        mEstimated.push_back(pose.translation);
        mBounds.include(pose.translation);
        if (gt)
        {
            mGroundTruth.push_back(gt->translation);
            mBounds.include(gt->translation);
        }
    }

    void updateHistory(const std::vector<armvo::Pose>& poses, std::size_t firstFrameIndex)
    {
        if (poses.empty())
        {
            return;
        }
        const std::size_t count = mEstimated.size();
        if (firstFrameIndex > count || poses.size() > count - firstFrameIndex)
        {
            throw std::out_of_range("Pose correction exceeds the estimated trajectory");
        }
        for (const auto& pose : poses)
        {
            validateTranslation(pose.translation);
        }
        for (std::size_t i = 0; i < poses.size(); ++i)
        {
            mEstimated[firstFrameIndex + i] = poses[i].translation;
        }

        // Corrections can move an extreme point inward.
        mBounds = {};
        for (const auto& position : mEstimated)
        {
            mBounds.include(position);
        }
        for (const auto& position : mGroundTruth)
        {
            mBounds.include(position);
        }
    }

    cv::Mat render() const
    {
        cv::Mat image(IMAGE_SIZE, IMAGE_SIZE, CV_8UC3, cv::Scalar(0));
        const float scale = IMAGE_SIZE / std::max(mBounds.maxX - mBounds.minX, mBounds.maxZ - mBounds.minZ);
        drawTrajectory(image, mEstimated, scale, cv::Scalar(0, 0, 255));
        drawTrajectory(image, mGroundTruth, scale, cv::Scalar(0, 255, 0));
        drawLegend(image);
        return image;
    }

private:
    static void validateTranslation(const cv::Matx31f& translation)
    {
        if (!std::isfinite(translation(0)) || !std::isfinite(translation(1)) || !std::isfinite(translation(2)))
        {
            throw std::invalid_argument("Pose translation must contain only finite coordinates");
        }
    }

    void drawTrajectory(cv::Mat& image, const std::vector<cv::Matx31f>& trajectory,
                        float scale, cv::Scalar color) const
    {
        if (trajectory.empty())
        {
            return;
        }
        const auto project = [&](const cv::Matx31f& position) {
            const int x = (position(0) - mBounds.minX) * scale;
            const int y = IMAGE_SIZE - (position(2) - mBounds.minZ) * scale;
            return cv::Point(x, y);
        };
        auto last = project(trajectory.front());
        for (std::size_t i = 1; i < trajectory.size(); ++i)
        {
            const auto next = project(trajectory[i]);
            cv::line(image, last, next, color, LINE_THICKNESS);
            last = next;
        }
        cv::circle(image, last, 6, color);
    }

    void drawLegend(cv::Mat& image) const
    {
        if (mEstimated.empty())
        {
            return;
        }

        constexpr int FONT = cv::FONT_HERSHEY_SIMPLEX;
        constexpr double FONT_SCALE = 0.6;
        constexpr int MARGIN = 5;
        constexpr int LINE_SPACE = 10;
        const auto& position = mEstimated.back();
        const std::array<cv::String, 3> labels = {
            cv::format("X(m): %.2f", position(0)),
            cv::format("Y(m): %.2f", position(1)),
            cv::format("Z(m): %.2f", position(2))
        };

        int baseline = 0;
        int width = 0;
        int height = 0;
        for (const auto& label : labels)
        {
            const auto size = cv::getTextSize(label, FONT, FONT_SCALE, LINE_THICKNESS, &baseline);
            width = std::max(width, size.width);
            height = std::max(height, size.height);
        }

        const int legendHeight = 2 * MARGIN + 3 * height + 2 * LINE_SPACE + baseline;
        width = std::min(width, image.cols);
        cv::Mat legend = image(cv::Rect(image.cols - width, 0, width, legendHeight));
        legend.setTo(cv::Scalar::all(255));
        int y = MARGIN + height;
        for (const auto& label : labels)
        {
            cv::putText(legend, label, cv::Point(0, y), FONT, FONT_SCALE, cv::Scalar(0), LINE_THICKNESS);
            y += height + LINE_SPACE;
        }
    }
};

TrajectoryPlotter::TrajectoryPlotter()
{
    mImpl = std::make_shared<Impl>();
}

void TrajectoryPlotter::submit(const armvo::Pose& pose)
{
    mImpl->submit(pose);
}

void TrajectoryPlotter::submit(const armvo::Pose& pose, const armvo::Pose& gt)
{
    mImpl->submit(pose, &gt);
}

void TrajectoryPlotter::updateHistory(const std::vector<armvo::Pose>& poses, std::size_t firstFrameIndex)
{
    mImpl->updateHistory(poses, firstFrameIndex);
}

cv::Mat TrajectoryPlotter::render() const
{
    return mImpl->render();
}

} // namespace armvo::tools
