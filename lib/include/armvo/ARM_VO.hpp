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

    /// @brief Returns whether this build of ARM-VO supports loop closure.
    [[nodiscard]] static bool isLoopClosureAvailable() noexcept;

    using TrajectoryUpdateCallback = std::function<void(const std::vector<Pose>&, std::size_t)>;

    /// @brief Sets the callback to run after successful pose graph optimization.
    /// @param callback Receives the corrected poses in frame order and the index of the
    ///        first corrected frame. Pass an empty function to unregister.
    /// @note Does nothing if loop closure is unavailable.
    /// @note Replace only the supplied range. The initial frame is frame zero.
    ///       Skipped frames count, but failed calls don't.
    /// @note Don't call ArmVo methods from within the callback.
    /// @note The poses are valid only during the callback. A previous callback may
    ///       still be running after replacement. Keep captured resources alive until
    ///       waitForBackend() returns or ArmVo is destroyed.
    void setTrajectoryUpdateCallback(TrajectoryUpdateCallback callback);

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

    /// @brief Waits for pending optimizations and callbacks to finish.
    /// @note Returns immediately if loop closure is unavailable.
    /// @note Call this before using the final trajectory.
    /// @throws Rethrows any pending backend or callback exception.
    ///         Call initialize() again before continuing.
    void waitForBackend();

private:
    class Impl;
    std::shared_ptr<Impl> mImpl;
};

} // namespace armvo
