#pragma once

#include "KeypointDetector.hpp"

#include <cstddef>
#include <optional>
#include <vector>

namespace armvo
{

struct LoopMatch
{
    std::size_t frameIndex;
    std::size_t matchedFrameIndex;
    double similarity;
    int inliers;
};

class LoopDetector
{
public:
    explicit LoopDetector(double minSimilarity = 0.997, int minFrameGap = 100);

    /// Provide a finite nonzero CV_32F descriptor row, a CV_8UC1 frame, and its FAST corners.
    /// An empty descriptor skips this frame but still advances the zero-based frame index.
    /// Verifies the highest-cosine eligible frame and reports the first match in a consecutive run.
    /// History lasts until reset(). The detector retains descriptors and points, never raw images.
    std::optional<LoopMatch> observe(const cv::Mat& descriptor, const cv::Mat& gray,
                                     const std::vector<Keypoint>& corners);
    void reset();

private:
    struct Frame
    {
        std::size_t index;
        cv::Size size;
        cv::Mat descriptor;
        std::vector<cv::Point2f> points;
        cv::Mat brief;
    };

    static int verify(const Frame& query, const Frame& candidate);

    double mMinSimilarity;
    std::size_t mMinFrameGap;
    std::size_t mNextFrame = 0;
    bool mWasMatching = false;
    std::vector<Frame> mHistory;
};

}
