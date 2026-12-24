#include "PoseGraphOptimizer.hpp"

#include <gtsam/base/DSFVector.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/linear/linearExceptions.h>
#include <gtsam/nonlinear/LevenbergMarquardtOptimizer.h>
#include <gtsam/nonlinear/NonlinearEquality.h>
#include <gtsam/slam/BetweenFactor.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <stdexcept>

namespace armvo
{

namespace
{

using RowMajorRotation = Eigen::Matrix<float, 3, 3, Eigen::RowMajor>;

void validatePose(const Pose& pose)
{
    const Eigen::Matrix3d rotation = Eigen::Map<const RowMajorRotation>(pose.rotation.val).cast<double>();
    const Eigen::Map<const Eigen::Vector3f> translation(pose.translation.val);
    if (!rotation.allFinite() || !translation.allFinite() ||
        (rotation.transpose() * rotation - Eigen::Matrix3d::Identity()).norm() > 1e-3 ||
        rotation.determinant() <= 0)
    {
        throw std::invalid_argument("Invalid rigid pose");
    }
}

gtsam::Pose3 toGtsam(const Pose& pose)
{
    const Eigen::Map<const RowMajorRotation> rotation(pose.rotation.val);
    const Eigen::Map<const Eigen::Vector3f> translation(pose.translation.val);
    return {gtsam::Rot3(rotation.cast<double>()), translation.cast<double>()};
}

Pose fromGtsam(const gtsam::Pose3& pose)
{
    Pose result;
    Eigen::Map<RowMajorRotation> rotation(result.rotation.val);
    Eigen::Map<Eigen::Vector3f> translation(result.translation.val);
    rotation = pose.rotation().matrix().cast<float>();
    translation = pose.translation().cast<float>();
    if (!rotation.allFinite() || !translation.allFinite())
    {
        throw std::domain_error("Non-finite optimized pose");
    }
    return result;
}

std::vector<Pose> optimize(const std::vector<Pose>& initial, const std::vector<PoseConstraint>& constraints,
                           std::size_t anchor, std::size_t firstConstraint)
{
    const auto poseCount = initial.size() - anchor;
    gtsam::Values values;
    for (std::size_t i = anchor; i < initial.size(); ++i)
    {
        validatePose(initial[i]);
        values.insert(i, toGtsam(initial[i]));
    }

    gtsam::NonlinearFactorGraph graph;
    gtsam::DSFBase components(poseCount);
    for (std::size_t i = firstConstraint; i < constraints.size(); ++i)
    {
        const auto& edge = constraints[i];
        if (edge.from < anchor || edge.to < anchor || edge.from >= initial.size() || edge.to >= initial.size())
        {
            throw std::invalid_argument("Pose constraint index out of range");
        }
        components.merge(edge.from - anchor, edge.to - anchor);

        // Pose3 tangent coordinates are rotation (radians), then translation (metres).
        gtsam::Vector6 sigmas;
        sigmas.head<3>().setConstant(edge.rotationStdDev);
        sigmas.tail<3>().setConstant(edge.translationStdDev);
        gtsam::SharedNoiseModel noise = gtsam::noiseModel::Diagonal::Sigmas(sigmas, false);
        if (edge.type == PoseConstraint::Type::LoopClosure)
        {
            // Apply Huber to the norm of the six whitened residuals as one block.
            constexpr double huberThreshold = 3.5;
            noise = gtsam::noiseModel::Robust::Create(
                gtsam::noiseModel::mEstimator::Huber::Create(huberThreshold), noise);
        }
        graph.emplace_shared<gtsam::BetweenFactor<gtsam::Pose3>>(
            edge.from, edge.to, toGtsam(edge.relativePose), noise);
    }
    if (poseCount < 2)
    {
        return {initial.begin() + anchor, initial.end()};
    }
    const auto anchorComponent = components.find(0);
    for (std::size_t i = 1; i < poseCount; ++i)
    {
        if (components.find(i) != anchorComponent)
        {
            throw std::invalid_argument("Disconnected pose graph");
        }
    }

    graph.emplace_shared<gtsam::NonlinearEquality<gtsam::Pose3>>(anchor, values.at<gtsam::Pose3>(anchor));
    if (!std::isfinite(graph.error(values)))
    {
        throw std::domain_error("Non-finite weighted pose graph error");
    }
    try
    {
        gtsam::LevenbergMarquardtOptimizer optimizer(graph, values);
        const auto& optimized = optimizer.optimize();
        if (!std::isfinite(optimizer.error()))
        {
            throw std::domain_error("Non-finite optimized graph error");
        }
        std::vector<Pose> result;
        result.reserve(poseCount);
        result.push_back(initial[anchor]);
        for (std::size_t i = anchor + 1; i < initial.size(); ++i)
        {
            result.push_back(fromGtsam(optimized.at<gtsam::Pose3>(i)));
        }
        return result;
    }
    catch (const gtsam::IndeterminateSystemException&)
    {
        throw std::domain_error("Indeterminate pose graph");
    }
}
} // namespace

PoseConstraint::PoseConstraint(std::size_t from, std::size_t to, const Pose& relativePose,
                               double translationStdDev, double rotationStdDev, Type type)
    : from(from), to(to), relativePose(relativePose), translationStdDev(translationStdDev),
      rotationStdDev(rotationStdDev), type(type)
{
    if (from == to || !(translationStdDev > 0 && std::isfinite(translationStdDev)) ||
        !(rotationStdDev > 0 && std::isfinite(rotationStdDev)))
    {
        throw std::invalid_argument("Constraint requires distinct vertices and positive finite standard deviations");
    }
    validatePose(relativePose);
}

std::size_t PoseGraphOptimizer::run(std::vector<Pose>& poses, const std::vector<PoseConstraint>& constraints,
                                    bool fullGraph)
{
    if (fullGraph)
    {
        poses = optimize(poses, constraints, 0, 0);
        return 0;
    }

    if (poses.empty() || constraints.empty() || constraints.back().type != PoseConstraint::Type::LoopClosure ||
        constraints.back().to != poses.size() - 1 || constraints.back().from >= constraints.back().to)
    {
        throw std::invalid_argument("Expected a forward loop to the latest pose");
    }

#ifndef NDEBUG
    for (std::size_t i = 0; i < constraints.size(); ++i)
    {
        assert(constraints[i].from < constraints[i].to);
        assert(i == 0 || constraints[i - 1].to <= constraints[i].to);
    }
#endif

    // A crossing loop couples the two sides of the anchor. Moving the anchor back
    // can expose another crossing, so scan in descending destination order.
    auto anchor = constraints.back().from;
    auto first = constraints.size();
    while (first > 0 && constraints[first - 1].to > anchor)
    {
        --first;
        anchor = std::min(anchor, constraints[first].from);
    }

    const auto corrected = optimize(poses, constraints, anchor, first);
    std::copy(corrected.begin() + 1, corrected.end(), poses.begin() + anchor + 1);
    return anchor;
}

} // namespace armvo
