#pragma once

#include <cstddef>
#include <vector>

#include "Types.hpp"

namespace armvo
{

// TODO: investigate float for stddevs and uint8_t for Type.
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
    /// @brief Refines camera-to-world poses in place, leaving them unchanged on failure.
    /// @param fullGraph Optimize the entire connected graph with pose zero fixed.
    ///        By default, optimize only the newest loop and overlapping loops.
    /// @pre Partial optimization requires forward constraints in nondecreasing destination
    ///      order, ending with a loop to the latest pose. Apply earlier loops first.
    /// @return Index of the fixed anchor, or zero for a full solve. Only later poses may change.
    /// @throws std::invalid_argument If the selected graph or its poses are invalid.
    /// @throws std::domain_error If the optimizer cannot produce a finite solution.
    static std::size_t run(std::vector<Pose>& poses, const std::vector<PoseConstraint>& constraints,
                           bool fullGraph = false);
};

} // namespace armvo
