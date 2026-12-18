#include "LoopDetector.hpp"
#include "BriefDescriptor.hpp"

#include <opencv2/calib3d.hpp>
#include <algorithm>
#include <array>
#include <bitset>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace armvo
{
namespace
{
constexpr int gridWidth = 4;
constexpr int gridCells = gridWidth * gridWidth;
constexpr int pointsPerCell = 16;
constexpr int minInliers = 12;
constexpr unsigned minOccupiedCells = 4;

int cellId(cv::Point2f point, cv::Size size)
{
    return static_cast<int>(point.y * gridWidth / size.height) * gridWidth
         + static_cast<int>(point.x * gridWidth / size.width);
}

std::vector<cv::Point2f> selectPoints(const std::vector<Keypoint>& corners, cv::Size size)
{
    std::array<std::vector<Keypoint>, gridCells> cells;
    for (const auto& p : corners)
    {
        if (p.x >= BriefDescriptor::BORDER && p.x < size.width - BriefDescriptor::BORDER &&
            p.y >= BriefDescriptor::BORDER && p.y < size.height - BriefDescriptor::BORDER && std::isfinite(p.score))
        {
            cells[cellId({p.x, p.y}, size)].push_back(p);
        }
    }

    if (std::count_if(cells.begin(), cells.end(), [](const auto& cell) { return !cell.empty(); })
        < minOccupiedCells)
        return {};

    std::vector<cv::Point2f> points;
    points.reserve(gridCells * pointsPerCell);
    for (auto& cell : cells)
    {
        if (cell.size() > pointsPerCell)
        {
            auto end = cell.begin() + pointsPerCell;
            std::nth_element(cell.begin(), end, cell.end(), [](const Keypoint& a, const Keypoint& b) {
                if (a.score != b.score) return a.score > b.score;
                if (a.y != b.y) return a.y < b.y;
                return a.x < b.x;
            });
            cell.erase(end, cell.end());
        }
        for (const auto& p : cell) points.emplace_back(p.x, p.y);
    }
    return points;
}
}

LoopDetector::LoopDetector(double minSimilarity, int minFrameGap)
    : mMinSimilarity(minSimilarity), mMinFrameGap(minFrameGap)
{
    if (!(minSimilarity > 0 && minSimilarity <= 1) || minFrameGap < 1)
        throw std::invalid_argument("Loop detection requires similarity in (0,1] and a positive frame gap");
}

int LoopDetector::verify(const Frame& query, const Frame& candidate)
{
    cv::Mat distances, indices;
    cv::batchDistance(query.brief, candidate.brief, distances, CV_32S, indices, cv::NORM_HAMMING, 2);

    // Keep distinctive matches, with at most one vote per candidate corner.
    std::vector<int> bestQuery(candidate.points.size(), -1);
    for (int i = 0; i < distances.rows; ++i)
    {
        const int* d = distances.ptr<int>(i);
        if (d[0] > 64 || 5 * d[0] >= 4 * d[1]) continue;
        int& best = bestQuery[indices.at<int>(i, 0)];
        if (best < 0 || d[0] < distances.at<int>(best, 0)) best = i;
    }
    std::vector<cv::Point2f> a, b;
    for (std::size_t i = 0; i < bestQuery.size(); ++i)
    {
        if (bestQuery[i] < 0) continue;
        a.push_back(candidate.points[i]);
        b.push_back(query.points[bestQuery[i]]);
    }
    if (a.size() < minInliers) return 0;

    // Two correspondences determine an image similarity. Allow some parallax.
    cv::Mat mask;
    const double tolerance = std::max(3.0, 0.01 * query.size.width);
    if (cv::estimateAffinePartial2D(a, b, mask, cv::RANSAC, tolerance, 64, 0.99, 0).empty())
        return 0;
    const int inliers = cv::countNonZero(mask);
    if (inliers < minInliers || inliers < 0.4 * a.size()) return 0;

    std::bitset<gridCells> srcCells, dstCells;
    for (std::size_t i = 0; i < a.size(); ++i)
    {
        if (!mask.ptr<uchar>()[i]) continue;
        srcCells.set(cellId(a[i], candidate.size));
        dstCells.set(cellId(b[i], query.size));
    }
    return srcCells.count() >= minOccupiedCells && dstCells.count() >= minOccupiedCells ? inliers : 0;
}

std::optional<LoopMatch> LoopDetector::observe(const cv::Mat& descriptor, const cv::Mat& gray,
                                              const std::vector<Keypoint>& corners)
{
    std::optional<LoopMatch> match;
    if (!descriptor.empty())
    {
        if (descriptor.rows != 1 || descriptor.type() != CV_32FC1 ||
            (!mHistory.empty() && descriptor.cols != mHistory.front().descriptor.cols) ||
            gray.dims != 2 || gray.type() != CV_8UC1 || gray.empty())
            throw std::invalid_argument("Expected a fixed-length float descriptor row and a grayscale frame");
        const double norm = cv::norm(descriptor);
        if (!(norm > 0 && std::isfinite(norm)))
            throw std::invalid_argument("Expected a finite nonzero frame descriptor");

        auto points = selectPoints(corners, gray.size());
        if (points.size() >= minInliers)
        {
            Frame frame{mNextFrame, gray.size(), cv::Mat(1, descriptor.cols, CV_32F), std::move(points), {}};
            const float* values = descriptor.ptr<float>();
            std::transform(values, values + descriptor.cols, frame.descriptor.ptr<float>(),
                           [inverseNorm = 1.0 / norm](float value) { return static_cast<float>(value * inverseNorm); });
            frame.brief = BriefDescriptor::compute(gray, frame.points);
            const Frame* best = nullptr;
            double bestScore = mMinSimilarity;
            for (const auto& past : mHistory)
            {
                if (mNextFrame - past.index < mMinFrameGap) break;
                double score = frame.descriptor.dot(past.descriptor);
                // Float normalization can put the dot product of identical vectors just below one.
                if (score >= 1.0 - std::numeric_limits<float>::epsilon()) score = 1.0;
                if (score >= mMinSimilarity && (!best || score > bestScore))
                {
                    best = &past;
                    bestScore = score;
                }
            }
            if (best)
            {
                const int inliers = verify(frame, *best);
                if (inliers) match = LoopMatch{mNextFrame, best->index, bestScore, inliers};
            }
            mHistory.push_back(std::move(frame));
        }
    }
    ++mNextFrame;
    const bool previousMatch = mWasMatching;
    mWasMatching = match.has_value();
    return previousMatch ? std::nullopt : match;
}

void LoopDetector::reset()
{
    mHistory.clear();
    mNextFrame = 0;
    mWasMatching = false;
}
}
