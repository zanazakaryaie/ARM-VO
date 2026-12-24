#pragma once

#include <cstddef>
#include <vector>

#include "Types.hpp"

namespace armvo
{

/// Metric rigid transform mapping points in camera 'to' into camera 'from'.
/// For camera-to-world poses the prediction is inverse(worldFrom) * worldTo.
struct PoseConstraint
{
    /// @brief Loop closures use a robust loss to limit the effect of inconsistent revisits.
    enum class Type { Odometry, LoopClosure };

    /// @brief Creates an odometry or loop measurement with positive per-axis uncertainties.
    PoseConstraint(std::size_t from, std::size_t to, const Pose& relativePose,
                   double translationStdDev = 1.0, double rotationStdDev = 1.0,
                   Type type = Type::Odometry);

    const std::size_t from;
    const std::size_t to;
    const Pose relativePose;
    const double translationStdDev; // metres per axis
    const double rotationStdDev;    // radians per axis
    const Type type;
};

/// @brief Optimizes a connected graph of camera poses.
class PoseGraphOptimizer
{
public:
    /// Refines camera-to-world poses using relative odometry and loop measurements.
    /// The first pose is fixed. All vertices must be connected to it.
    /// Throws std::invalid_argument for malformed graphs or non-rigid poses.
    /// @throws std::domain_error If the optimizer cannot produce a finite solution.
    static std::vector<Pose> run(const std::vector<Pose>& initial,
                                 const std::vector<PoseConstraint>& constraints);

    /// @brief Applies the newest loop and any overlapping loops to an odometry trajectory.
    /// @pre Append forward constraints in order of destination, ending with a loop to
    ///      the latest pose. Earlier loops must already have been applied.
    /// @return Index of the fixed anchor. Only poses after it may change.
    static std::size_t optimizeLoop(std::vector<Pose>& poses,
                                    const std::vector<PoseConstraint>& constraints);
};

} // namespace armvo
