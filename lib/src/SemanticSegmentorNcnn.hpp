#pragma once

#include <memory>
#include "SemanticSegmentorBase.hpp"
#include "Types.hpp"

namespace armvo
{

/// @brief NCNN-backed semantic segmentor
class SemanticSegmentorNcnn final : public SemanticSegmentorBase
{
public:

    /// @brief Loads the staged NCNN model files
    /// @throws Throws exception if the model shape, param, or bin files cannot be loaded
    SemanticSegmentorNcnn();

    /// @copydoc ISemanticSegmentor::runsOnCoProcessor()
    bool runsOnCoProcessor() override;

private:
    cv::Mat segmentImpl(const cv::Mat& frame, PixelFormat pixelFormat, cv::Mat* descriptor) override;

    class Impl;
    std::shared_ptr<Impl> mImpl;
};

} // namespace armvo
