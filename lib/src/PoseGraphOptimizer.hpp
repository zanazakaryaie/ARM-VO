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
    PoseConstraint(std::size_t from, std::size_t to, const Pose& relativePose,
                   double translationStdDev = 1.0, double rotationStdDev = 1.0);

    const std::size_t from;
    const std::size_t to;
    const Pose relativePose;
    const double translationStdDev; // metres per axis
    const double rotationStdDev;    // radians per axis
};

class PoseGraphOptimizer
{
public:
    /// Refines camera-to-world poses using relative odometry and loop measurements.
    /// The first pose is fixed. All vertices must be connected to it.
    /// Throws std::invalid_argument for malformed graphs or non-rigid poses.
    static std::vector<Pose> run(const std::vector<Pose>& initial,
                                 const std::vector<PoseConstraint>& constraints);
};

} // namespace armvo
