#pragma once

#include <opencv2/core/mat.hpp>
#include <vector>

namespace armvo
{

class BriefDescriptor
{
public:
    
    // Grayscale CV_8UC1 image. Points must be at least 'border' pixels inside it.
    // uses a 48-pixel patch and a 9-pixel smoothing kernel.
    static cv::Mat compute(const cv::Mat& gray, const std::vector<cv::Point2f>& points);

    static constexpr int BORDER = 28;
};

}
