#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

#include <opencv2/core.hpp>

#include "ISemanticSegmentor.hpp"

namespace armvo
{

/// @brief Common segmentation and frame descriptor interface.
class SemanticSegmentorBase : public ISemanticSegmentor
{
protected:
    static constexpr const char* kDescriptorName = "frame_descriptor";
    static constexpr int kDescriptorSize = 64;

    /// @brief Returns labels and optionally the unnormalized frame descriptor.
    virtual cv::Mat segmentImpl(const cv::Mat& frame, PixelFormat format, cv::Mat* descriptor) = 0;

public:
    /// @copydoc ISemanticSegmentor::segment
    cv::Mat segment(const cv::Mat& frame, PixelFormat format) final
    {
        return segmentImpl(frame, format, nullptr);
    }

    /// @copydoc ISemanticSegmentor::segment
    cv::Mat segment(const cv::Mat& frame, PixelFormat format, cv::Mat& frameDescriptor) final
    {
        cv::Mat raw;
        cv::Mat labels = segmentImpl(frame, format, &raw);
        frameDescriptor.release();
        if (!labels.empty() && raw.type() == CV_32FC1 && raw.rows == 1 && raw.cols == kDescriptorSize)
        {
            const double norm = cv::norm(raw);
            if (std::isfinite(norm) && norm > 0.0)
            {
                raw /= norm;
                frameDescriptor = raw;
            }
        }
        return labels;
    }

    /// @copydoc ISemanticSegmentor::getRoadMask()
    cv::Mat getRoadMask(const cv::Mat& segmentationMap) override
    {
        constexpr int ROAD_LABEL = 0;
        return segmentationMap == ROAD_LABEL;
    }

    /// @copydoc ISemanticSegmentor::getStaticMask()
    cv::Mat getStaticMask(const cv::Mat& segmentationMap) override
    {
        cv::Mat mask(segmentationMap.size(), CV_8UC1);
        const uint8_t* const src = segmentationMap.ptr<uint8_t>();
        uint8_t* dst = mask.ptr<uint8_t>();
        for (size_t i = 0; i < mask.total(); i++)
        {
            dst[i] = (src[i] <= 10 ? 255 : 0);
        }
        return mask;
    }
};

} // namespace armvo
