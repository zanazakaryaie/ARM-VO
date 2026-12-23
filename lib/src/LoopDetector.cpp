#include "LoopDetector.hpp"
#include "BriefDescriptor.hpp"
#include "KeypointSampler.hpp"

#include <opencv2/calib3d.hpp>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace armvo
{

namespace
{

constexpr int gridRows = 6;
constexpr int gridCols = 12;
constexpr int pointsPerCell = 3;
// With unique matches, 12 inliers must span at least four cells in each image.
constexpr int minInliers = 12;

struct Frame
{
    std::size_t index;
    cv::Mat descriptor;
    std::vector<cv::Point2f> points;
    cv::Mat brief;
};

struct Matches
{
    std::size_t candidate = 0;
    std::vector<cv::Point2f> matched;
    std::vector<cv::Point2f> current;
    std::vector<LoopTrack> tracks;
};

} // namespace

class LoopDetector::Impl
{
    double mMinSimilarity;
    std::size_t mMinFrameGap;
    std::size_t mNextFrame = 0;
    bool mWasMatching = false;
    std::vector<Frame> mHistory;
    std::optional<NonOverlappingGrid> mGrid;
    cv::Size mFrameSize;
    int mDescriptorLength = 0;
    double mRansacTolerance = 0;
    KeypointSampler mSampler;
    BriefDescriptor mBriefDescriptor;
    std::vector<Keypoint> mUsableCorners;
    std::vector<LoopTrack> mUsableTracks;
    std::vector<cv::Point2f> mBriefPoints;

public:

    Impl(double minSimilarity, int minFrameGap)
    {
        if (!(minSimilarity > 0 && minSimilarity <= 1) || minFrameGap < 1)
        {
            throw std::invalid_argument("Loop detection requires similarity in (0,1] and a positive frame gap");
        }
        mMinSimilarity = minSimilarity;
        mMinFrameGap = minFrameGap;
    }

    std::optional<LoopMatch> observe(const cv::Mat& descriptor, const cv::Mat& gray, const std::vector<Keypoint>& corners)
    {
        const auto matches = findMatches(descriptor, gray, corners, nullptr);
        const bool wasMatching = mWasMatching;
        mWasMatching = false;
        if (matches.matched.size() >= minInliers)
        {
            cv::Mat mask;
            if (!cv::estimateAffinePartial2D(matches.matched, matches.current, mask, cv::RANSAC,
                                              mRansacTolerance, 64, 0.99, 0).empty())
            {
                const int inliers = cv::countNonZero(mask);
                mWasMatching = inliers >= minInliers && inliers >= 0.4 * matches.matched.size();
            }
        }
        if (mWasMatching && !wasMatching)
        {
            return LoopMatch{mNextFrame - 1, matches.candidate};
        }
        return std::nullopt;
    }

    std::optional<PoseConstraint> observe(const cv::Mat& descriptor, const cv::Mat& gray,
                                          const std::vector<Keypoint>& corners, const std::vector<LoopTrack>& tracks,
                                          const Pose& motion, const LoopPoseEstimator& estimator)
    {
        const auto matches = findMatches(descriptor, gray, corners, &tracks);
        const bool wasMatching = mWasMatching;
        mWasMatching = false;
        if (matches.matched.size() >= minInliers)
        {
            auto constraint = estimator.estimate(matches.candidate, mNextFrame - 1, motion,
                                                 matches.tracks, matches.matched);
            mWasMatching = constraint.has_value();
            if (!wasMatching)
            {
                return constraint;
            }
        }
        return std::nullopt;
    }

private:
    Matches findMatches(const cv::Mat& descriptor, const cv::Mat& gray,
                        const std::vector<Keypoint>& corners, const std::vector<LoopTrack>* tracks)
    {
        Matches matches;
        if (!descriptor.empty())
        {
            if (descriptor.rows != 1 || descriptor.type() != CV_32FC1 ||
                (mDescriptorLength != 0 && descriptor.cols != mDescriptorLength) ||
                gray.dims != 2 || gray.type() != CV_8UC1 || gray.empty())
            {
                throw std::invalid_argument("Expected a fixed-length float descriptor row and a grayscale frame");
            }
            const double norm = cv::norm(descriptor);
            if (!(norm > 0 && std::isfinite(norm)))
            {
                throw std::invalid_argument("Expected a finite nonzero frame descriptor");
            }

            if (!mGrid)
            {
                mFrameSize = gray.size();
                mGrid.emplace(gray.rows, gray.cols, gridRows, gridCols);
                mDescriptorLength = descriptor.cols;
                mRansacTolerance = std::max(3.0, 0.01 * gray.cols);
            }
            else if (gray.size() != mFrameSize)
            {
                throw std::invalid_argument("Loop detection requires a fixed frame resolution");
            }

            auto points = sampleBriefPoints(corners);
            if (points.size() >= minInliers)
            {
                Frame frame{mNextFrame, cv::Mat(1, descriptor.cols, CV_32F), std::move(points), {}};
                const float* values = descriptor.ptr<float>();
                std::transform(values, values + descriptor.cols, frame.descriptor.ptr<float>(),
                               [inverseNorm = 1.0 / norm](float value) { return static_cast<float>(value * inverseNorm); });
                const Frame* best = findCandidate(frame.descriptor);
                if (best && tracks && tracks->size() >= minInliers)
                {
                    matches = matchTracks(frame, *best, gray, *tracks);
                }
                else
                {
                    frame.brief = mBriefDescriptor.compute(gray, frame.points);
                    if (best && !tracks)
                    {
                        matches = match(frame.brief, *best, frame.points, nullptr);
                    }
                }
                mHistory.push_back(std::move(frame));
            }
        }
        ++mNextFrame;
        return matches;
    }

    const Frame* findCandidate(const cv::Mat& descriptor) const
    {
        const Frame* best = nullptr;
        constexpr double nearOne = 1.0 - std::numeric_limits<float>::epsilon();
        const double minDot = std::min(mMinSimilarity, nearOne);
        const double maxDistance = 1.0 - mMinSimilarity;
        double bestDistance = maxDistance;
        for (const auto& past : mHistory)
        {
            if (mNextFrame - past.index < mMinFrameGap)
            {
                break;
            }
            const double dot = descriptor.dot(past.descriptor);
            if (dot < minDot)
            {
                continue;
            }
            // For unit vectors, half the squared distance equals 1 - cosine.
            // Subtracting the vectors first preserves small differences near a perfect match.
            double distance = 1.0 - dot;
            if (dot >= nearOne)
            {
                distance = 0.5 * cv::norm(descriptor, past.descriptor, cv::NORM_L2SQR);
            }
            if (distance <= maxDistance && (!best || distance < bestDistance))
            {
                best = &past;
                bestDistance = distance;
                if (bestDistance == 0.0)
                {
                    break;
                }
            }
        }
        return best;
    }

    Matches matchTracks(Frame& frame, const Frame& candidate, const cv::Mat& gray,
                        const std::vector<LoopTrack>& tracks)
    {
        // Tracked pixels may differ from freshly detected corners. Smooth the image
        // once for both sets, keeping only the sampled corner descriptors in history.
        mBriefPoints = frame.points;
        mUsableTracks.clear();
        for (const auto& track : tracks)
        {
            if (insideBorder(track.current.x, track.current.y))
            {
                mUsableTracks.push_back(track);
                mBriefPoints.push_back(track.current);
            }
        }
        const auto brief = mBriefDescriptor.compute(gray, mBriefPoints);
        const int count = static_cast<int>(frame.points.size());
        frame.brief = brief.rowRange(0, count).clone();
        if (mUsableTracks.size() < minInliers)
        {
            return {};
        }
        return match(brief.rowRange(count, brief.rows), candidate, {}, &mUsableTracks);
    }

    bool insideBorder(float x, float y) const
    {
        return x >= BriefDescriptor::BORDER && x < mFrameSize.width - BriefDescriptor::BORDER &&
               y >= BriefDescriptor::BORDER && y < mFrameSize.height - BriefDescriptor::BORDER;
    }

    std::vector<cv::Point2f> sampleBriefPoints(const std::vector<Keypoint>& corners)
    {
        if (corners.size() < minInliers)
        {
            return {};
        }

        mUsableCorners.clear();
        mUsableCorners.reserve(corners.size());
        for (const auto& point : corners)
        {
            if (insideBorder(point.x, point.y) && std::isfinite(point.score))
            {
                mUsableCorners.push_back(point);
            }
        }

        if (mUsableCorners.size() < minInliers)
        {
            return {};
        }

        return mSampler.run(mUsableCorners, *mGrid, gridRows * gridCols * pointsPerCell);
    }

    Matches match(const cv::Mat& query, const Frame& candidate, const std::vector<cv::Point2f>& points,
                  const std::vector<LoopTrack>* tracks) const
    {
        cv::Mat distances, indices;
        cv::batchDistance(query, candidate.brief, distances, CV_32S, indices, cv::NORM_HAMMING, 2);

        // Keep distinctive matches, with at most one vote per candidate corner.
        std::vector<int> bestQuery(candidate.points.size(), -1);
        for (int i = 0; i < distances.rows; ++i)
        {
            const int* d = distances.ptr<int>(i);
            if (d[0] > 64 || 5 * d[0] >= 4 * d[1])
            {
                continue;
            }
            int& best = bestQuery[indices.at<int>(i, 0)];
            if (best < 0 || d[0] < distances.at<int>(best, 0))
            {
                best = i;
            }
        }
        Matches matches;
        matches.candidate = candidate.index;
        for (std::size_t i = 0; i < bestQuery.size(); ++i)
        {
            if (bestQuery[i] < 0)
            {
                continue;
            }
            matches.matched.push_back(candidate.points[i]);
            if (tracks)
            {
                matches.tracks.push_back((*tracks)[bestQuery[i]]);
            }
            else
            {
                matches.current.push_back(points[bestQuery[i]]);
            }
        }
        return matches;
    }
};

LoopDetector::LoopDetector(double minSimilarity, int minFrameGap)
{
    mImpl = std::make_shared<Impl>(minSimilarity, minFrameGap);
}

std::optional<LoopMatch> LoopDetector::observe(const cv::Mat& descriptor, const cv::Mat& gray,
                                               const std::vector<Keypoint>& corners)
{
    return mImpl->observe(descriptor, gray, corners);
}

std::optional<PoseConstraint> LoopDetector::observe(const cv::Mat& descriptor, const cv::Mat& gray,
                                                    const std::vector<Keypoint>& corners,
                                                    const std::vector<LoopTrack>& tracks, const Pose& motion,
                                                    const LoopPoseEstimator& estimator)
{
    return mImpl->observe(descriptor, gray, corners, tracks, motion, estimator);
}

} // namespace armvo
