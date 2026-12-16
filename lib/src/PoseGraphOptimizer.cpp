#include "PoseGraphOptimizer.hpp"

#include <gtsam/base/DSFVector.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/nonlinear/LevenbergMarquardtOptimizer.h>
#include <gtsam/nonlinear/NonlinearEquality.h>
#include <gtsam/slam/BetweenFactor.h>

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
    return result;
}

} // namespace

PoseConstraint::PoseConstraint(std::size_t from, std::size_t to, const Pose& relativePose,
                               double translationStdDev, double rotationStdDev)
    : from(from), to(to), relativePose(relativePose), translationStdDev(translationStdDev),
      rotationStdDev(rotationStdDev)
{
    if (from == to || !(translationStdDev > 0 && std::isfinite(translationStdDev)) ||
        !(rotationStdDev > 0 && std::isfinite(rotationStdDev)))
    {
        throw std::invalid_argument("Constraint requires distinct vertices and positive finite standard deviations");
    }
    validatePose(relativePose);
}

std::vector<Pose> PoseGraphOptimizer::run(const std::vector<Pose>& initial,
                                          const std::vector<PoseConstraint>& constraints)
{
    gtsam::Values values;
    for (std::size_t i = 0; i < initial.size(); ++i)
    {
        validatePose(initial[i]);
        values.insert(i, toGtsam(initial[i]));
    }

    gtsam::NonlinearFactorGraph graph;
    gtsam::DSFBase components(initial.size());
    for (const auto& edge : constraints)
    {
        if (edge.from >= initial.size() || edge.to >= initial.size())
        {
            throw std::invalid_argument("Pose constraint index out of range");
        }
        components.merge(edge.from, edge.to);

        // Pose3 tangent coordinates are rotation (radians), then translation (metres).
        gtsam::Vector6 sigmas;
        sigmas.head<3>().setConstant(edge.rotationStdDev);
        sigmas.tail<3>().setConstant(edge.translationStdDev);
        graph.emplace_shared<gtsam::BetweenFactor<gtsam::Pose3>>(
            edge.from, edge.to, toGtsam(edge.relativePose), gtsam::noiseModel::Diagonal::Sigmas(sigmas, false));
    }
    if (initial.size() < 2)
    {
        return initial;
    }
    const auto anchorComponent = components.find(0);
    for (std::size_t i = 1; i < initial.size(); ++i)
    {
        if (components.find(i) != anchorComponent)
        {
            throw std::invalid_argument("Disconnected pose graph");
        }
    }

    graph.emplace_shared<gtsam::NonlinearEquality<gtsam::Pose3>>(0, values.at<gtsam::Pose3>(0));
    if (!std::isfinite(graph.error(values)))
    {
        throw std::invalid_argument("Non-finite weighted pose graph error");
    }
    const auto optimized = gtsam::LevenbergMarquardtOptimizer(graph, values).optimize();
    auto result = initial;
    for (std::size_t i = 1; i < result.size(); ++i)
    {
        result[i] = fromGtsam(optimized.at<gtsam::Pose3>(i));
    }
    return result;
}

} // namespace armvo
