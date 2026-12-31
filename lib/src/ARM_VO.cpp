#include <future>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "ARM_VO.hpp"
#if ARMVO_ENABLE_LOOP_CLOSURE
#include "Backend.hpp"
#endif
#include "KeypointDetector.hpp"
#include "KeypointTracker.hpp"
#include "Geometry.hpp"
#include "KeypointSampler.hpp"
#include "SemanticSegmentorFactory.hpp"
#include "RoadPlaneScaleEstimator.hpp"
#include "TemporalScaleFilter.hpp"

#include <opencv2/imgproc.hpp>

namespace armvo
{

class ArmVo::Impl
{
    const ArmVoConfig mConfig;
    std::unique_ptr<KeypointDetector> mKeypointDetector;
    std::unique_ptr<KeypointSampler> mKeypointSampler;
    std::unique_ptr<KeypointTracker> mKeypointTracker;
    std::unique_ptr<GRIC> mGRIC;
    std::unique_ptr<MotionEstimator> mMotionEstimator;
    std::unique_ptr<ISemanticSegmentor> mSemanticSegmentor;
    std::unique_ptr<IScaleEstimator> mScaleEstimator;
    std::unique_ptr<TemporalScaleFilter> mTemporalScaleFilter;
    cv::Size mCameraResolution;
    std::unique_ptr<NonOverlappingGrid> mImageCells;
    std::vector<cv::Point2f> mPreviousKeypoints;
    Pose mCurrentPose;
#if ARMVO_ENABLE_LOOP_CLOSURE
    TrajectoryUpdateCallback mCallback;
    std::unique_ptr<Backend> mBackend;
#endif
    static const uint32_t kMinRequiredKeypoints = 200;

public:

    bool isInitialized = false;

    Impl(const ArmVoConfig& config) : mConfig(config)
    {
        if (config.keypointDetector.numberOfImageGridCols == 0 || config.keypointDetector.numberOfImageGridRows == 0)
        {
            throw std::logic_error("number of grid rows or cols cannot be zero");
        }

        mKeypointDetector = std::make_unique<KeypointDetector>(config.keypointDetector.responseThreshold);
        mKeypointSampler = std::make_unique<KeypointSampler>();
        mKeypointTracker = std::make_unique<KeypointTracker>(config.keypointTracker);
        mGRIC = std::make_unique<GRIC>();
        mMotionEstimator = std::make_unique<MotionEstimator>(config.camera.intrinsics);
        mSemanticSegmentor = SemanticSegmentorFactory::create();
        mScaleEstimator = std::make_unique<RoadPlaneScaleEstimator>(config.camera, *mKeypointTracker);
        mTemporalScaleFilter = std::make_unique<TemporalScaleFilter>(config.camera.fps, config.maxVehicleSpeed);
    }

    void setTrajectoryUpdateCallback([[maybe_unused]] TrajectoryUpdateCallback callback)
    {
#if ARMVO_ENABLE_LOOP_CLOSURE
        mCallback = std::move(callback);
        if (mBackend)
        {
            mBackend->setTrajectoryUpdateCallback(mCallback);
        }
#endif
    }

    void waitForBackend()
    {
#if ARMVO_ENABLE_LOOP_CLOSURE
        if (!mBackend)
        {
            return;
        }
        try
        {
            mBackend->wait();
        }
        catch (...)
        {
            isInitialized = false;
            mBackend.reset();
            throw;
        }
#endif
    }

#if ARMVO_ENABLE_LOOP_CLOSURE
    Pose submit(std::optional<BackendFrame> frame)
    {
        try
        {
            return mBackend->submit(std::move(frame));
        }
        catch (...)
        {
            isInitialized = false;
            mBackend.reset();
            throw;
        }
    }
#endif

    cv::Mat segment(const cv::Mat& frame, cv::Mat& descriptor)
    {
        if (ARMVO_ENABLE_LOOP_CLOSURE && mConfig.loopClosureEnabled)
        {
            return mSemanticSegmentor->segment(frame, mConfig.camera.pixelFormat, descriptor);
        }
        return mSemanticSegmentor->segment(frame, mConfig.camera.pixelFormat);
    }

    std::future<cv::Mat> startSegmentation(const cv::Mat& frame, cv::Mat& descriptor)
    {
        if (!mSemanticSegmentor->runsOnCoProcessor())
        {
            return {};
        }
        return std::async(std::launch::async, &Impl::segment, this, std::cref(frame), std::ref(descriptor));
    }

    Status initialize(const cv::Mat& frame, Pose& pose)
    {
#if ARMVO_ENABLE_LOOP_CLOSURE
        waitForBackend();
        mBackend.reset();
#endif
        this->isInitialized = false; // so that update won't work if re-initializing fails

        if (!isFrameValid(frame))
        {
            return Status::INVALID_FRAME;
        }

        cv::Mat descriptor;
        auto segmentationHandle = startSegmentation(frame, descriptor);

        cv::Mat src = convertToGray(frame);
        mCameraResolution = src.size();

        auto keypoints = mKeypointDetector->detect(src);
        if (keypoints.size() < kMinRequiredKeypoints)
        {
            return Status::NOT_ENOUGH_KEYPOINTS;
        }

        mKeypointTracker->setPreviousFrame(src);
        mImageCells = std::make_unique<NonOverlappingGrid>(src.rows, src.cols, mConfig.keypointDetector.numberOfImageGridRows, mConfig.keypointDetector.numberOfImageGridCols);

        cv::Mat segmentationMap = segmentationHandle.valid() ? segmentationHandle.get() : segment(frame, descriptor);

        if (segmentationMap.empty())
        {
            return Status::NOT_INITIALIZED;
        }

        cv::Mat staticMask = mSemanticSegmentor->getStaticMask(segmentationMap);
        mPreviousKeypoints = mKeypointSampler->run(keypoints, *mImageCells, staticMask, mConfig.keypointDetector.maxNumberOfPoints);

        mScaleEstimator->initialize({keypoints, segmentationMap});

        mCurrentPose.rotation = cv::Matx33f::eye();
        mCurrentPose.translation = cv::Matx31f::zeros();
#if ARMVO_ENABLE_LOOP_CLOSURE
        if (mConfig.loopClosureEnabled)
        {
            mBackend = std::make_unique<Backend>(mConfig.camera);
            mBackend->setTrajectoryUpdateCallback(mCallback);
            BackendFrame observation;
            if (!descriptor.empty())
            {
                observation.descriptor = std::move(descriptor);
                observation.gray = ownedGray(src);
                observation.corners = std::move(keypoints);
            }
            submit(std::move(observation));
        }
#endif
        pose = mCurrentPose;

        this->isInitialized = true;

        return Status::SUCCESS;
    }

    Status update(const cv::Mat& frame, Pose& pose)
    {
        if (!this->isInitialized)
        {
            return Status::NOT_INITIALIZED;
        }

        if (mPreviousKeypoints.size() < kMinRequiredKeypoints)
        {
            return Status::NOT_ENOUGH_KEYPOINTS;
        }

        if (!isFrameValid(frame))
        {
            return Status::INVALID_FRAME;
        }

        cv::Mat descriptor;
        auto segmentationHandle = startSegmentation(frame, descriptor);

        cv::Mat currentFrame = convertToGray(frame);

        mKeypointTracker->setCurrentFrame(currentFrame);
        std::vector<cv::Point2f> currentKeypoints = mKeypointTracker->trackForward(mPreviousKeypoints);
        if (currentKeypoints.size() < kMinRequiredKeypoints)
        {
            return Status::TRACK_LOST;
        }

        // Handle distorted frames
        std::vector<cv::Point2f> undistortedCurrentKeypoints;
        std::vector<cv::Point2f> undistortedPreviousKeypoints;
        if (mConfig.camera.distortions.has_value())
        {
            const cv::Mat distortions = mConfig.camera.distortions.value();
            undistortedCurrentKeypoints = undistortPoints(currentKeypoints, mConfig.camera.intrinsics, distortions);
            undistortedPreviousKeypoints = undistortPoints(mPreviousKeypoints,  mConfig.camera.intrinsics, distortions);
        }
        else
        {
            undistortedCurrentKeypoints = std::move(currentKeypoints);
            undistortedPreviousKeypoints = mPreviousKeypoints;
        }

        cv::Mat mask;
        std::future<cv::Matx33f> homographyMatrix = std::async(std::launch::async, &estimateHomographyMatrix, std::cref(undistortedPreviousKeypoints), std::cref(undistortedCurrentKeypoints));
        const cv::Matx33f fundamentalMatrix = estimateFundamentalMatrix(undistortedPreviousKeypoints, undistortedCurrentKeypoints, 1, mask);

        constexpr float SIGMA = 1.0f;
        auto HomographyMatrix = homographyMatrix.get();
        const float fCost = mGRIC->calculateFcost(undistortedPreviousKeypoints, undistortedCurrentKeypoints, fundamentalMatrix, SIGMA);
        const float hCost = mGRIC->calculateHcost(undistortedPreviousKeypoints, undistortedCurrentKeypoints, HomographyMatrix, SIGMA);

        if (hCost < fCost)
        {
            // Very small translation. We output the last estimated pose
#if ARMVO_ENABLE_LOOP_CLOSURE
            if (mBackend)
            {
                mCurrentPose = submit(std::nullopt);
            }
#endif
            pose = mCurrentPose;
            return Status::FRAME_SKIPPED;
        }

        // Refine Fundamental Matrix

        std::vector<cv::Point2f> previousInliers;
        std::vector<cv::Point2f> currentInliers;
        const uint32_t numInliers = cv::countNonZero(mask);
        previousInliers.reserve(numInliers);
        currentInliers.reserve(numInliers);

        for (size_t i=0; i < undistortedPreviousKeypoints.size(); i++)
        {
            if (mask.data[i])
            {
                previousInliers.push_back(undistortedPreviousKeypoints[i]);
                currentInliers.push_back(undistortedCurrentKeypoints[i]);
            }
        }
        cv::Mat refinedMask;
        const cv::Matx33f moreAccurateFundamentalMatrix = estimateFundamentalMatrix(previousInliers, currentInliers, 0.5, refinedMask);
        const auto estimatedMotion = mMotionEstimator->estimate(moreAccurateFundamentalMatrix, previousInliers, currentInliers, refinedMask);
        auto keypoints = mKeypointDetector->detect(currentFrame);
        if (keypoints.size() < kMinRequiredKeypoints)
        {
            return Status::NOT_ENOUGH_KEYPOINTS;
        }

        cv::Mat segmentationMap = segmentationHandle.valid() ? segmentationHandle.get() : segment(frame, descriptor);

        if (segmentationMap.empty())
        {
            return Status::SCALE_ESTIMATION_FAILURE;
        }

        mScaleEstimator->setCurrentFrameData({keypoints, segmentationMap});
        const auto scaleMeasurements = mScaleEstimator->estimate(estimatedMotion.rotation, estimatedMotion.translation);
        const std::optional<float> scaleFactor = mTemporalScaleFilter->update(scaleMeasurements);

        if (!scaleFactor.has_value())
        {
            return Status::SCALE_ESTIMATION_FAILURE;
        }

        const auto rotation = estimatedMotion.rotation.t();
        const auto translation = -rotation * estimatedMotion.translation;
        const cv::Mat staticMask = mSemanticSegmentor->getStaticMask(segmentationMap);
        auto nextKeypoints = mKeypointSampler->run(keypoints, *mImageCells, staticMask, mConfig.keypointDetector.maxNumberOfPoints);
#if ARMVO_ENABLE_LOOP_CLOSURE
        if (mBackend)
        {
            BackendFrame observation;
            observation.previousFromCurrent = {rotation, scaleFactor.value() * translation};
            if (!descriptor.empty())
            {
                const auto& rawCurrent = mConfig.camera.distortions ? currentKeypoints : undistortedCurrentKeypoints;
                observation.tracks = loopTracks(rawCurrent, mask, refinedMask, staticMask);
                observation.descriptor = std::move(descriptor);
                observation.gray = ownedGray(currentFrame);
                observation.corners = std::move(keypoints);
            }
            observation.previousPoints = std::move(previousInliers);
            observation.currentPoints = std::move(currentInliers);
            observation.inlierMask = std::move(refinedMask);
            mCurrentPose = submit(std::move(observation));
        }
        else
#endif
        {
            mCurrentPose.translation += scaleFactor.value() * (mCurrentPose.rotation * translation);
            mCurrentPose.rotation = mCurrentPose.rotation * rotation;
        }

        mPreviousKeypoints = std::move(nextKeypoints);
        mKeypointTracker->step();
        mScaleEstimator->step();

        pose = mCurrentPose;

        return Status::SUCCESS;
    }

    bool isFrameValid(const cv::Mat& frame) const
    {
        if (frame.empty())
        {
            return false;
        }

        if (this->isInitialized)
        {
            if (frame.rows != mCameraResolution.height || frame.cols != mCameraResolution.width)
            {
                return false;
            }
        }

        switch (mConfig.camera.pixelFormat)
        {
            case PixelFormat::Gray:
                return frame.type() == CV_8UC1;
            case PixelFormat::RGB:
            case PixelFormat::BGR:
                return frame.type() == CV_8UC3;
            default:
                return false;
        }
    }

#if ARMVO_ENABLE_LOOP_CLOSURE
    std::vector<LoopTrack> loopTracks(const std::vector<cv::Point2f>& current, const cv::Mat& mask,
                                      const cv::Mat& refinedMask, const cv::Mat& staticMask) const
    {
        std::vector<LoopTrack> tracks;
        tracks.reserve(refinedMask.total());
        std::size_t inlier = 0;
        for (std::size_t i = 0; i < current.size(); ++i)
        {
            if (!mask.data[i])
            {
                continue;
            }
            // The second mask indexes only the first-pass inliers.
            const auto& pixel = current[i];
            if (refinedMask.data[inlier] && staticMask.at<uchar>(static_cast<int>(pixel.y), static_cast<int>(pixel.x)))
            {
                tracks.push_back({mPreviousKeypoints[i], pixel});
            }
            ++inlier;
        }
        return tracks;
    }

    cv::Mat ownedGray(const cv::Mat& gray) const
    {
        // Gray input aliases the caller's camera buffer. Converted images already own their pixels.
        return mConfig.camera.pixelFormat == PixelFormat::Gray ? gray.clone() : gray;
    }
#endif

    cv::Mat convertToGray(const cv::Mat& frame) const
    {
        cv::Mat src;
        switch (mConfig.camera.pixelFormat)
        {
            case PixelFormat::Gray:
                src = frame;
                break;
            case PixelFormat::BGR:
                cv::cvtColor(frame, src, cv::COLOR_BGR2GRAY);
                break;
            case PixelFormat::RGB:
                cv::cvtColor(frame, src, cv::COLOR_RGB2GRAY);
                break;
        }
        return src;
    }
};


ArmVo::ArmVo(const ArmVoConfig& config)
{
    mImpl = std::make_shared<Impl>(config);
}

bool ArmVo::isLoopClosureAvailable() noexcept
{
    return ARMVO_ENABLE_LOOP_CLOSURE;
}

void ArmVo::setTrajectoryUpdateCallback(TrajectoryUpdateCallback callback)
{
    mImpl->setTrajectoryUpdateCallback(std::move(callback));
}

Status ArmVo::initialize(const cv::Mat& frame, Pose& pose)
{
    return mImpl->initialize(frame, pose);
}

bool ArmVo::isInitialized() const noexcept
{
    return mImpl->isInitialized;
}

Status ArmVo::update(const cv::Mat& frame, Pose& pose)
{
    return mImpl->update(frame, pose);
}

void ArmVo::waitForBackend()
{
    mImpl->waitForBackend();
}

} // namespace armvo
