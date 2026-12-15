#include "PoseGraphOptimizer.hpp"

#include <opencv2/core/affine.hpp>

#include <cmath>
#include <stdexcept>

namespace armvo
{

namespace
{

using Transform = cv::Affine3d;
using Vector = cv::Vec<double, 6>;
using Block = cv::Matx<double, 6, 6>;

void validatePose(const Pose& pose)
{
    const cv::Matx33d rotation(pose.rotation);
    const cv::Vec3d position(pose.translation(0), pose.translation(1), pose.translation(2));
    if (!cv::checkRange(rotation) || !cv::checkRange(position) ||
        cv::norm(rotation.t() * rotation - cv::Matx33d::eye()) > 1e-3 ||
        cv::determinant(rotation) <= 0)
    {
        throw std::invalid_argument("Invalid rigid pose");
    }
}

Transform getPoseAsTransform(const Pose& pose)
{
    return Transform(cv::Matx33d(pose.rotation), cv::Vec3d(pose.translation(0), pose.translation(1), pose.translation(2)));
}

struct Edge
{
    size_t from, to;
    Transform inverseMeasurement;
    double translationWeight, rotationWeight;
};

Vector residual(const Edge& edge, const Transform& a, const Transform& b)
{
    const Transform error = edge.inverseMeasurement * a.inv() * b;
    const auto t = error.translation() * edge.translationWeight;
    const auto r = error.rvec() * edge.rotationWeight;
    return {t[0], t[1], t[2], r[0], r[1], r[2]};
}

Transform increment(const Vector& step)
{
    return Transform(cv::Vec3d(step[3], step[4], step[5]), cv::Vec3d(step[0], step[1], step[2]));
}

double computeCost(const std::vector<Transform>& poses, const std::vector<Edge>& edges)
{
    double sum = 0;
    for (const auto& e : edges)
    {
        const auto res = residual(e, poses[e.from], poses[e.to]);
        sum += res.dot(res);
    }
    return sum;
}

struct Coupling
{
    size_t i, j;
    Block value;
};

// The normal matrix has one diagonal block per free pose and one off-diagonal
// block per constraint between free poses. Storage is linear in graph size.
struct NormalSystem
{
    std::vector<Block> diagonal;
    std::vector<Vector> rhs;
    std::vector<Coupling> offDiagonal;
};

NormalSystem linearize(const std::vector<Transform>& poses, const std::vector<Edge>& edges)
{
    NormalSystem system{std::vector<Block>(poses.size() - 1), std::vector<Vector>(poses.size() - 1), {}};
    constexpr double epsilon = 1e-4;
    for (const auto& e : edges)
    {
        const auto& a = poses[e.from];
        const auto& b = poses[e.to];
        const auto r = residual(e, a, b);
        Block jac[2];
        const size_t vertices[] = {e.from, e.to};
        for (int side = 0; side < 2; ++side)
        {
            if (vertices[side] == 0)
            {
                continue;
            }
            for (int col = 0; col < 6; ++col)
            {
                Vector delta{};
                delta[col] = epsilon;
                const auto positive = increment(delta);
                const auto negative = increment(-delta);
                const Vector upper = side == 0 ? residual(e, a * positive, b) : residual(e, a, b * positive);
                const Vector lower = side == 0 ? residual(e, a * negative, b) : residual(e, a, b * negative);
                for (int row = 0; row < 6; ++row)
                {
                    jac[side](row, col) = (upper[row] - lower[row]) / (2 * epsilon);
                }
            }
            const size_t i = vertices[side] - 1;
            system.diagonal[i] += jac[side].t() * jac[side];
            system.rhs[i] -= jac[side].t() * r;
        }
        if (e.from && e.to)
        {
            system.offDiagonal.push_back({e.from - 1, e.to - 1, jac[0].t() * jac[1]});
        }
    }
    return system;
}

// Block-Jacobi preconditioned conjugate gradients on the damped normal equations.
std::vector<Vector> solve(const NormalSystem& system, double damping)
{
    const size_t n = system.rhs.size();
    std::vector<Vector> x(n), r = system.rhs, p(n), product(n);
    auto diagonal = system.diagonal;
    std::vector<Block> inverse(n);
    double rz = 0;
    for (size_t i = 0; i < n; ++i)
    {
        for (int k = 0; k < 6; ++k)
        {
            diagonal[i](k, k) += damping * std::max(1.0, diagonal[i](k, k));
        }
        inverse[i] = diagonal[i].inv(cv::DECOMP_CHOLESKY);
        p[i] = inverse[i] * r[i];
        rz += r[i].dot(p[i]);
    }
    const double tolerance = rz * 1e-12;
    for (size_t iter = 0; iter < 6 * n && rz > tolerance; ++iter)
    {
        for (size_t i = 0; i < n; ++i)
        {
            product[i] = diagonal[i] * p[i];
        }
        for (const auto& c : system.offDiagonal)
        {
            product[c.i] += c.value * p[c.j];
            product[c.j] += c.value.t() * p[c.i];
        }
        double curvature = 0;
        for (size_t i = 0; i < n; ++i)
        {
            curvature += p[i].dot(product[i]);
        }
        if (!(curvature > 0))
        {
            break;
        }
        const double alpha = rz / curvature;
        double next = 0;
        for (size_t i = 0; i < n; ++i)
        {
            x[i] += alpha * p[i];
            r[i] -= alpha * product[i];
            product[i] = inverse[i] * r[i];
            next += r[i].dot(product[i]);
        }
        for (size_t i = 0; i < n; ++i)
        {
            p[i] = product[i] + (next / rz) * p[i];
        }
        rz = next;
    }
    return x;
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
    std::vector<Transform> poses;
    poses.reserve(initial.size());
    for (const auto& p : initial)
    {
        validatePose(p);
        poses.push_back(getPoseAsTransform(p));
    }
    std::vector<Edge> edges;
    edges.reserve(constraints.size());
    std::vector<std::vector<size_t>> neighbors(poses.size());
    for (const auto& c : constraints)
    {
        if (c.from >= poses.size() || c.to >= poses.size())
        {
            throw std::invalid_argument("Invalid pose graph constraint");
        }
        edges.push_back({c.from, c.to, getPoseAsTransform(c.relativePose).inv(),
                         1 / c.translationStdDev, 1 / c.rotationStdDev});
        neighbors[c.from].push_back(c.to);
        neighbors[c.to].push_back(c.from);
    }
    if (initial.size() < 2)
    {
        return initial;
    }
    std::vector<size_t> queue{0};
    queue.reserve(poses.size());
    std::vector<bool> seen(poses.size());
    seen[0] = true;
    for (size_t i = 0; i < queue.size(); ++i)
    {
        for (auto neighbor : neighbors[queue[i]])
        {
            if (!seen[neighbor])
            {
                seen[neighbor] = true;
                queue.push_back(neighbor);
            }
        }
    }
            
    if (queue.size() != poses.size())
    {
        throw std::invalid_argument("Disconnected pose graph");
    }

    double current = computeCost(poses, edges);
    if (!std::isfinite(current))
    {
        throw std::invalid_argument("Non-finite weighted pose graph computeCost");
    }

    double damping = 1e-5;
    for (int iteration = 0; iteration < 30 && current > 1e-16; ++iteration)
    {
        const auto system = linearize(poses, edges);
        auto trial = poses;
        const auto step = solve(system, damping);
        for (size_t i = 1; i < poses.size(); ++i)
        {
            trial[i] = poses[i] * increment(step[i - 1]);
        }
        const double candidate = computeCost(trial, edges);
        if (candidate < current)
        {
            poses.swap(trial);
            if (current - candidate < 1e-10 * std::max(1.0, current))
            {
                break;
            }
            current = candidate;
            damping = std::max(1e-12, damping * 0.25);
        }
        else
        {
            damping *= 10;
        }
    }
    auto result = initial;
    for (size_t i = 1; i < poses.size(); ++i)
    {
        result[i].rotation = cv::Matx33f(poses[i].rotation());
        result[i].translation = cv::Matx31f(poses[i].translation());
    }
    return result;
}

} // namespace armvo
