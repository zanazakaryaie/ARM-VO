#include "Sampson.hpp"

#include <cmath>

namespace armvo
{

namespace
{
template<typename T>
struct SampsonTerms
{
    T numerator;
    cv::Vec<T, 4> gradient;
};

template<typename T>
SampsonTerms<T> sampsonTerms(const cv::Matx<T, 3, 3>& F, const cv::Point2f& a, const cv::Point2f& b)
{
    const T x = F(0, 0) * a.x + F(0, 1) * a.y + F(0, 2);
    const T y = F(1, 0) * a.x + F(1, 1) * a.y + F(1, 2);
    const T z = F(2, 0) * a.x + F(2, 1) * a.y + F(2, 2);
    const T u = F(0, 0) * b.x + F(1, 0) * b.y + F(2, 0);
    const T v = F(0, 1) * b.x + F(1, 1) * b.y + F(2, 1);
    return {x * b.x + y * b.y + z, {x, y, u, v}};
}

} // namespace

std::vector<float> Sampson::distanceSquaredF(const cv::Matx33f& fundamentalMatrix,
                                             const std::vector<cv::Point2f>& pts0,
                                             const std::vector<cv::Point2f>& pts1)
{
    std::vector<float> residuals(pts0.size());
    for (std::size_t i = 0; i < pts0.size(); ++i)
    {
        const auto terms = sampsonTerms(fundamentalMatrix, pts0[i], pts1[i]);
        residuals[i] = terms.numerator * terms.numerator / terms.gradient.dot(terms.gradient);
    }

    return residuals;
}

std::vector<float> Sampson::distanceSquaredH(const cv::Matx33f& homographyMatrix,
                                             const std::vector<cv::Point2f>& pts0,
                                             const std::vector<cv::Point2f>& pts1)
{
    float G0[3], G1[3], alg[2];
    const float* const H = homographyMatrix.val;
    const uint32_t npts = pts0.size();
    std::vector<float> residuals(npts);

    for(uint32_t i=0; i<npts; ++i)
    {
        const float m0_x = pts0[i].x;
        const float m0_y = pts0[i].y;

        const float m1_x = pts1[i].x;
        const float m1_y = pts1[i].y;

        G0[0]= H[0] - m1_x * H[6];
        G0[1]= H[1] - m1_x * H[7];
        G0[2]=-m0_x * H[6] - m0_y * H[7] - H[8];

        G1[0]= H[3] - m1_y * H[6];
        G1[1]= H[4] - m1_y * H[7];
        G1[2]=-m0_x * H[6] - m0_y * H[7] - H[8];

        const float magG0 = sqrt(G0[0]*G0[0] + G0[1]*G0[1] + G0[2]*G0[2]);
        const float magG1 = sqrt(G1[0]*G1[0] + G1[1]*G1[1] + G1[2]*G1[2]);
        const float magG0G1 = G0[0]*G1[0] + G0[1]*G1[1];

        const float alpha = acos(magG0G1 /(magG0*magG1));

        /* algebraic distance */
        alg[0] = m0_x*H[0] + m0_y*H[1] + H[2] -
                    m1_x*(m0_x*H[6] + m0_y*H[7] + H[8]);

        alg[1] = m0_x*H[3] + m0_y*H[4] + H[5] -
                    m1_y*(m0_x*H[6] + m0_y*H[7] + H[8]);

        const float D1 = alg[0]/magG0;
        const float D2 = alg[1]/magG1;

        residuals[i] = (D1*D1 + D2*D2 - 2.0*D1*D2*cosf(alpha))/sinf(alpha);
    }

    return residuals;
}

Sampson::Model Sampson::makeModel(const cv::Matx33d& inverseIntrinsics, const cv::Matx33d& rotation,
                                  const cv::Vec3d& direction)
{
    const auto skew = [](const cv::Vec3d& v) {
        return cv::Matx33d(0, -v[2], v[1], v[2], 0, -v[0], -v[1], v[0], 0);
    };
    const cv::Vec3d axis = std::abs(direction[0]) < 0.9 ? cv::Vec3d(1, 0, 0) : cv::Vec3d(0, 1, 0);
    const cv::Vec3d tangent = cv::normalize(direction.cross(axis));
    // F = K^-T [u]x R K^-1. The rotation increment multiplies R on the left.
    const auto left = inverseIntrinsics.t() * skew(direction);
    const auto right = rotation * inverseIntrinsics;
    return {left * right, {
        left * skew({1, 0, 0}) * right,
        left * skew({0, 1, 0}) * right,
        left * skew({0, 0, 1}) * right,
        inverseIntrinsics.t() * skew(tangent) * right,
        inverseIntrinsics.t() * skew(direction.cross(tangent)) * right}};
}

std::optional<Sampson::Linearization> Sampson::linearize(const Model& model,
                                                         const cv::Point2f& source, const cv::Point2f& target)
{
    const auto terms = sampsonTerms(model.fundamental, source, target);
    const double denominator = terms.gradient.dot(terms.gradient);
    if (!(denominator > 1e-24) || !std::isfinite(denominator) || !std::isfinite(terms.numerator))
    {
        return std::nullopt;
    }

    // For r = n / sqrt(g.g), dr = (dn - n * (g.dg) / (g.g)) / sqrt(g.g).
    // Keep 1 / (g.g) as a weight for the outer product to avoid a square root.
    const double weight = 1.0 / denominator;
    const double ratio = terms.numerator * weight;
    Linearization result{terms.numerator * ratio, weight, {}};
    for (int j = 0; j < 5; ++j)
    {
        const auto d = sampsonTerms(model.derivatives[j], source, target);
        result.row[j] = d.numerator - ratio * terms.gradient.dot(d.gradient);
    }
    return result;
}

} // namespace armvo
