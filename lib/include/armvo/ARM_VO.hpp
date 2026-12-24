#pragma once

#include <cstddef>
#include <functional>
#include <memory>
#include <vector>

#include <armvo/Types.hpp>

namespace armvo
{

/// @brief Monocular visual odometry pipeline optimized for ARM processors
class ArmVo
{
public:
    /// @brief Creates an ARM-VO pipeline from a config
    /// @param config Runtime configuration. This can be created manually or loaded with ArmVoConfig::load()
    /// @throws Throws exceptions if the configuration is invalid
    explicit ArmVo(const ArmVoConfig& config);

    ArmVo(const ArmVo&) = delete;
    ArmVo& operator=(const ArmVo&) = delete;

    /// @brief Corrected poses in frame order and their zero-based start index.
    /// @note Replace only the supplied range. Earlier poses remain unchanged.
    /// @note Initialization is frame zero. Skipped frames count, failed calls do not.
    using TrajectoryUpdateCallback = std::function<void(const std::vector<Pose>&, std::size_t)>;

    /// @brief Replaces the trajectory callback. Pass an empty function to unregister.
    /// @note Called on the backend thread, possibly before update() returns. The pose
    ///       range is valid during the call. Do not re-enter ArmVo from the callback.
    ///       A callback already in progress may finish after replacement. Keep captured
    ///       resources alive until waitForBackend() returns or destruction completes.
    void setTrajectoryUpdateCallback(TrajectoryUpdateCallback callback);

    /// @brief Waits for pending optimizations and callbacks before consuming final results.
    /// @throws Rethrows a pending backend or callback exception. Reinitialize before continuing.
    void waitForBackend();

    /// @brief Initializes tracking from the first frame and sets pose to identity
    /// @param frame Input image. Expected type is CV_8UC1 for Gray and CV_8UC3 for RGB/BGR
    /// @param pose Initial pose, valid only when Status::SUCCESS is returned
    /// @return Initialization status
    /// @throws Reports any pending failure from the previous sequence. The next call can start fresh.
    [[nodiscard]] Status initialize(const cv::Mat& frame, Pose& pose);

    /// @brief Returns whether initialization has completed successfully
    /// @return True after initialize() returns Status::SUCCESS, otherwise false
    [[nodiscard]] bool isInitialized() const noexcept;

    /// @brief Updates the camera pose with a new frame
    /// @param frame Input image. Expected type is CV_8UC1 for Gray and CV_8UC3 for RGB/BGR
    /// @param pose Estimated pose, valid only when Status::SUCCESS or Status::FRAME_SKIPPED is returned
    /// @return Update status
    /// @throws Reports a backend or callback failure on submission. Reinitialize before continuing.
    /// @pre initialize() must have returned Status::SUCCESS before calling this function
    [[nodiscard]] Status update(const cv::Mat& frame, Pose& pose);

private:
    class Impl;
    std::shared_ptr<Impl> mImpl;
};

} // namespace armvo
