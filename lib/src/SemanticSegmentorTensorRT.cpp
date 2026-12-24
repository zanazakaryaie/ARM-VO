#include "SemanticSegmentorTensorRT.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <opencv2/imgproc.hpp>

namespace fs = std::filesystem;

namespace armvo
{
namespace
{

class Logger : public nvinfer1::ILogger
{
public:
    void log(Severity severity, const char* msg) noexcept override
    {
        if (severity <= Severity::kWARNING)
        {
            std::cerr << "[TensorRT] " << msg << std::endl;
        }
    }
};

struct CudaDeleter
{
    void operator()(void* ptr) const noexcept
    {
        if (ptr != nullptr)
        {
            cudaFree(ptr);
        }
    }
};

struct CudaStreamDeleter
{
    void operator()(cudaStream_t stream) const noexcept
    {
        if (stream != nullptr)
        {
            cudaStreamDestroy(stream);
        }
    }
};

using RuntimePtr = std::unique_ptr<nvinfer1::IRuntime>;
using EnginePtr = std::unique_ptr<nvinfer1::ICudaEngine>;
using ContextPtr = std::unique_ptr<nvinfer1::IExecutionContext>;
using DevicePtr = std::unique_ptr<void, CudaDeleter>;
using StreamPtr = std::unique_ptr<std::remove_pointer<cudaStream_t>::type, CudaStreamDeleter>;

constexpr std::array<float, 3> kMean{0.3257f * 255.f,
                                     0.3690f * 255.f,
                                     0.3223f * 255.f};

constexpr std::array<float, 3> kNorm{1.f / (0.2112f * 255.f),
                                     1.f / (0.2148f * 255.f),
                                     1.f / (0.2115f * 255.f)};

constexpr const char* kModelInputName = "input_image";
constexpr const char* kModelOutputName = "preds";
constexpr int kModelOutputChannels = 19;

bool hasDynamicDim(const nvinfer1::Dims& dims)
{
    for (int i = 0; i < dims.nbDims; i++)
    {
        if (dims.d[i] < 0)
        {
            return true;
        }
    }
    return false;
}

cv::Size imageSize(const nvinfer1::Dims& dims, int channels)
{
    if ((dims.nbDims != 3 && dims.nbDims != 4) ||
        (dims.nbDims == 4 && dims.d[0] != 1) ||
        dims.d[dims.nbDims - 3] != channels)
    {
        throw std::runtime_error("Unexpected TensorRT segmentation tensor layout");
    }

    const cv::Size size(dims.d[dims.nbDims - 1], dims.d[dims.nbDims - 2]);
    if (size.width <= 0 || size.height <= 0)
    {
        throw std::runtime_error("Invalid TensorRT segmentation tensor dimensions");
    }
    return size;
}

void checkCuda(cudaError_t status, const char* message)
{
    if (status != cudaSuccess)
    {
        throw std::runtime_error(std::string(message) + ": " + cudaGetErrorString(status));
    }
}

} // namespace

class SemanticSegmentorTensorRT::Impl
{
    Logger mLogger;
    RuntimePtr mRuntime;
    EnginePtr mEngine;
    ContextPtr mContext;
    DevicePtr mDeviceInput;
    DevicePtr mDeviceOutput;
    DevicePtr mDeviceDescriptor;
    StreamPtr mStream;
    std::vector<float> mInput;
    std::vector<float> mOutput;
    cv::Mat mSegmentationMap;

    cv::Size mModelSize;

public:

    Impl()
    {
        initLibNvInferPlugins(&mLogger, "");

        mRuntime.reset(nvinfer1::createInferRuntime(mLogger));
        if (mRuntime == nullptr)
        {
            throw std::runtime_error("Failed to create TensorRT runtime");
        }

        const std::vector<char> engineData = readFile(modelDir() / "model.engine");
        mEngine.reset(mRuntime->deserializeCudaEngine(engineData.data(), engineData.size()));
        if (mEngine == nullptr)
        {
            throw std::runtime_error("Failed to deserialize TensorRT engine");
        }

        mContext.reset(mEngine->createExecutionContext());
        if (mContext == nullptr)
        {
            throw std::runtime_error("Failed to create TensorRT execution context");
        }

        const bool hasDescriptor = validateTensorMetadata();

        nvinfer1::Dims inputDims = mEngine->getTensorShape(kModelInputName);
        if (hasDynamicDim(inputDims))
        {
            inputDims = mEngine->getProfileShape(kModelInputName, 0, nvinfer1::OptProfileSelector::kOPT);
            if (inputDims.nbDims < 0 || !mContext->setInputShape(kModelInputName, inputDims))
            {
                throw std::runtime_error("Failed to set TensorRT input dimensions");
            }
        }

        mModelSize = imageSize(inputDims, 3);
        if (imageSize(mContext->getTensorShape(kModelOutputName), kModelOutputChannels) != mModelSize)
        {
            throw std::runtime_error("TensorRT segmentation input and output sizes differ");
        }

        const size_t pixels = static_cast<size_t>(mModelSize.width) * mModelSize.height;
        mInput.resize(3 * pixels);
        mOutput.resize(kModelOutputChannels * pixels);
        mSegmentationMap.create(mModelSize, CV_8UC1);

        void* deviceInput = nullptr;
        void* deviceOutput = nullptr;
        checkCuda(cudaMalloc(&deviceInput, mInput.size() * sizeof(float)), "Failed to allocate TensorRT input buffer");
        mDeviceInput.reset(deviceInput);
        checkCuda(cudaMalloc(&deviceOutput, mOutput.size() * sizeof(float)), "Failed to allocate TensorRT output buffer");
        mDeviceOutput.reset(deviceOutput);

        if (hasDescriptor)
        {
            const auto dims = mContext->getTensorShape(kDescriptorName);
            if (dims.nbDims != 2 || dims.d[0] != 1 || dims.d[1] != kDescriptorSize)
            {
                throw std::runtime_error("Unexpected TensorRT frame descriptor shape");
            }
            void* deviceDescriptor = nullptr;
            checkCuda(cudaMalloc(&deviceDescriptor, kDescriptorSize * sizeof(float)), "Failed to allocate descriptor buffer");
            mDeviceDescriptor.reset(deviceDescriptor);
            if (!mContext->setTensorAddress(kDescriptorName, deviceDescriptor))
            {
                throw std::runtime_error("Failed to bind TensorRT descriptor buffer");
            }
        }

        cudaStream_t rawStream = nullptr;
        checkCuda(cudaStreamCreate(&rawStream), "Failed to create TensorRT CUDA stream");
        mStream.reset(rawStream);

        if (!mContext->setTensorAddress(kModelInputName, mDeviceInput.get()) ||
            !mContext->setTensorAddress(kModelOutputName, mDeviceOutput.get()))
        {
            throw std::runtime_error("Failed to bind TensorRT device buffers");
        }
    }

    bool runsOnCoProcessor() const noexcept
    {
        return true;
    }

    cv::Mat segment(const cv::Mat& frame, PixelFormat pixelFormat, cv::Mat* descriptor)
    {
        if (frame.empty() || !frame.isContinuous())
        {
            return cv::Mat();
        }

        preprocess(frame, pixelFormat);

        if (cudaMemcpyAsync(mDeviceInput.get(), mInput.data(), mInput.size() * sizeof(float),
                            cudaMemcpyHostToDevice, mStream.get()) != cudaSuccess)
        {
            return cv::Mat();
        }

        if (!mContext->enqueueV3(mStream.get()))
        {
            return cv::Mat();
        }

        if (cudaMemcpyAsync(mOutput.data(), mDeviceOutput.get(), mOutput.size() * sizeof(float),
                            cudaMemcpyDeviceToHost, mStream.get()) != cudaSuccess)
        {
            return cv::Mat();
        }

        // Confirm inference and the label copy before treating a failure of the
        // optional descriptor transfer as recoverable.
        if (cudaStreamSynchronize(mStream.get()) != cudaSuccess)
        {
            return cv::Mat();
        }

        if (descriptor && mDeviceDescriptor)
        {
            descriptor->create(1, kDescriptorSize, CV_32F);
            if (cudaMemcpy(descriptor->data, mDeviceDescriptor.get(), kDescriptorSize * sizeof(float),
                           cudaMemcpyDeviceToHost) != cudaSuccess)
            {
                descriptor->release();
            }
        }

        argmax();

        cv::Mat output;
        cv::resize(mSegmentationMap, output, frame.size(), 0, 0, cv::INTER_NEAREST);
        return output;
    }

private:

    static fs::path modelDir()
    {
        Dl_info info{};
        if (dladdr(reinterpret_cast<void*>(&modelDir), &info) == 0)
        {
            throw std::runtime_error("dladdr failed: cannot locate shared object");
        }

        const fs::path libPath = fs::canonical(info.dli_fname);
        return libPath.parent_path() / "armvo" / "model";
    }

    static std::vector<char> readFile(const fs::path& filepath)
    {
        std::ifstream file(filepath, std::ios::binary | std::ios::ate);
        if (!file)
        {
            throw std::runtime_error("Failed to load TensorRT engine");
        }

        const std::streamsize size = file.tellg();
        file.seekg(0, std::ios::beg);

        std::vector<char> data(static_cast<size_t>(size));
        if (!file.read(data.data(), size))
        {
            throw std::runtime_error("Failed to read TensorRT engine");
        }
        return data;
    }

    bool validateTensorMetadata() const
    {
        bool foundInput = false;
        bool foundOutput = false;
        bool foundDescriptor = false;

        for (int32_t i = 0; i < mEngine->getNbIOTensors(); i++)
        {
            const char* name = mEngine->getIOTensorName(i);
            if (name == nullptr)
            {
                continue;
            }

            const std::string tensorName(name);
            if (tensorName == kModelInputName)
            {
                foundInput = true;
                if (mEngine->getTensorIOMode(name) != nvinfer1::TensorIOMode::kINPUT)
                {
                    throw std::runtime_error("TensorRT input tensor has unexpected IO mode");
                }
            }
            else if (tensorName == kDescriptorName)
            {
                foundDescriptor = true;
                if (mEngine->getTensorIOMode(name) != nvinfer1::TensorIOMode::kOUTPUT ||
                    mEngine->getTensorDataType(name) != nvinfer1::DataType::kFLOAT)
                {
                    throw std::runtime_error("Expected an FP32 TensorRT frame descriptor output");
                }
            }
            else if (tensorName == kModelOutputName)
            {
                foundOutput = true;
                if (mEngine->getTensorIOMode(name) != nvinfer1::TensorIOMode::kOUTPUT)
                {
                    throw std::runtime_error("TensorRT output tensor has unexpected IO mode");
                }
            }
        }

        if (!foundInput || !foundOutput)
        {
            throw std::runtime_error("TensorRT engine does not contain expected input/output tensors");
        }

        if (mEngine->getTensorDataType(kModelInputName) != nvinfer1::DataType::kFLOAT ||
            mEngine->getTensorDataType(kModelOutputName) != nvinfer1::DataType::kFLOAT)
        {
            throw std::runtime_error("TensorRT segmentor currently expects FP32 input and output tensors");
        }
        return foundDescriptor;
    }

    void preprocess(const cv::Mat& frame, PixelFormat pixelFormat)
    {
        cv::Mat resized;
        cv::resize(frame, resized, mModelSize, 0, 0, cv::INTER_LINEAR);

        float* rPlane = mInput.data();
        const size_t pixels = mInput.size() / 3;
        float* gPlane = rPlane + pixels;
        float* bPlane = gPlane + pixels;

        for (int y = 0; y < mModelSize.height; y++)
        {
            const uint8_t* row = resized.ptr<uint8_t>(y);
            for (int x = 0; x < mModelSize.width; x++)
            {
                const size_t index = static_cast<size_t>(y) * mModelSize.width + x;

                uint8_t r = 0;
                uint8_t g = 0;
                uint8_t b = 0;
                switch (pixelFormat)
                {
                    case PixelFormat::Gray:
                    {
                        r = g = b = row[x];
                        break;
                    }
                    case PixelFormat::BGR:
                    {
                        const cv::Vec3b pixel = resized.at<cv::Vec3b>(y, x);
                        b = pixel[0];
                        g = pixel[1];
                        r = pixel[2];
                        break;
                    }
                    case PixelFormat::RGB:
                    {
                        const cv::Vec3b pixel = resized.at<cv::Vec3b>(y, x);
                        r = pixel[0];
                        g = pixel[1];
                        b = pixel[2];
                        break;
                    }
                }

                rPlane[index] = (static_cast<float>(r) - kMean[0]) * kNorm[0];
                gPlane[index] = (static_cast<float>(g) - kMean[1]) * kNorm[1];
                bPlane[index] = (static_cast<float>(b) - kMean[2]) * kNorm[2];
            }
        }
    }

    void argmax()
    {
        const size_t channelStride = mOutput.size() / kModelOutputChannels;
        for (int y = 0; y < mModelSize.height; y++)
        {
            uint8_t* map = mSegmentationMap.ptr<uint8_t>(y);
            for (int x = 0; x < mModelSize.width; x++)
            {
                const size_t pixelIndex = static_cast<size_t>(y) * mModelSize.width + x;
                int bestClass = 0;
                float bestProb = mOutput[pixelIndex];
                for (int c = 1; c < kModelOutputChannels; c++)
                {
                    const float prob = mOutput[static_cast<size_t>(c) * channelStride + pixelIndex];
                    if (prob > bestProb)
                    {
                        bestProb = prob;
                        bestClass = c;
                    }
                }
                map[x] = static_cast<uint8_t>(bestClass);
            }
        }
    }
};

SemanticSegmentorTensorRT::SemanticSegmentorTensorRT()
{
    mImpl = std::make_shared<Impl>();
}

bool SemanticSegmentorTensorRT::runsOnCoProcessor()
{
    return mImpl->runsOnCoProcessor();
}

cv::Mat SemanticSegmentorTensorRT::segmentImpl(const cv::Mat& frame, PixelFormat pixelFormat, cv::Mat* descriptor)
{
    return mImpl->segment(frame, pixelFormat, descriptor);
}

} // namespace armvo
