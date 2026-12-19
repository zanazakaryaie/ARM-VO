#include "BriefDescriptor.hpp"

#include <cstddef>
#include <opencv2/imgproc.hpp>

namespace armvo
{

class BriefDescriptor::Impl
{
    cv::Mat mSums; // Resolution won't change so we keep this to avoid unnecessary alloc/dealloc

public:

    cv::Mat compute(const cv::Mat& gray, const std::vector<cv::Point2f>& points)
    {
        // A 9x9 sum of 8-bit pixels fits in 16 bits. Each comparison then needs two loads.
        cv::boxFilter(gray, mSums, CV_16U, {9, 9}, {-1, -1}, false);
        const auto stride = static_cast<std::ptrdiff_t>(mSums.step1());
        cv::Mat descriptors(static_cast<int>(points.size()), 32, CV_8U);
        for (int i = 0; i < descriptors.rows; ++i)
        {
            const auto& p = points[i];
            const auto* center = mSums.ptr<unsigned short>(static_cast<int>(p.y + 0.5f)) + static_cast<int>(p.x + 0.5f);
            auto* desc = descriptors.ptr<uchar>(i);

            const auto less = [center, stride](int y1, int x1, int y2, int x2) {
                return center[y1 * stride + x1] < center[y2 * stride + x2];
            };

            desc[0] = static_cast<uchar>(
                (less(-2, -1, 7, -1) << 7) | (less(-14, -1, -3, 3) << 6) |
                (less(1, -2, 11, 2) << 5) | (less(1, 6, -10, -7) << 4) |
                (less(13, 2, -1, 0) << 3) | (less(-14, 5, 5, -3) << 2) |
                (less(-2, 8, 2, 4) << 1) | (less(-11, 8, -15, 5) << 0));
            desc[1] = static_cast<uchar>(
                (less(-6, -23, 8, -9) << 7) | (less(-12, 6, -10, 8) << 6) |
                (less(-3, -1, 8, 1) << 5) | (less(3, 6, 5, 6) << 4) |
                (less(-7, -6, 5, -5) << 3) | (less(22, -2, -11, -8) << 2) |
                (less(14, 7, 8, 5) << 1) | (less(-1, 14, -5, -14) << 0));
            desc[2] = static_cast<uchar>(
                (less(-14, 9, 2, 0) << 7) | (less(7, -3, 22, 6) << 6) |
                (less(-6, 6, -8, -5) << 5) | (less(-5, 9, 7, -1) << 4) |
                (less(-3, -7, -10, -18) << 3) | (less(4, -5, 0, 11) << 2) |
                (less(2, 3, 9, 10) << 1) | (less(-10, 3, 4, 9) << 0));
            desc[3] = static_cast<uchar>(
                (less(0, 12, -3, 19) << 7) | (less(1, 15, -11, -5) << 6) |
                (less(14, -1, 7, 8) << 5) | (less(7, -23, -5, 5) << 4) |
                (less(0, -6, -10, 17) << 3) | (less(13, -4, -3, -4) << 2) |
                (less(-12, 1, -12, 2) << 1) | (less(0, 8, 3, 22) << 0));
            desc[4] = static_cast<uchar>(
                (less(-13, 13, 3, -1) << 7) | (less(-16, 17, 6, 10) << 6) |
                (less(7, 15, -5, 0) << 5) | (less(2, -12, 19, -2) << 4) |
                (less(3, -6, -4, -15) << 3) | (less(8, 3, 0, 14) << 2) |
                (less(4, -11, 5, 5) << 1) | (less(11, -7, 7, 1) << 0));
            desc[5] = static_cast<uchar>(
                (less(6, 12, 21, 3) << 7) | (less(-3, 2, 14, 1) << 6) |
                (less(5, 1, -5, 11) << 5) | (less(3, -17, -6, 2) << 4) |
                (less(6, 8, 5, -10) << 3) | (less(-14, -2, 0, 4) << 2) |
                (less(5, -7, -6, 5) << 1) | (less(10, 4, 4, -7) << 0));
            desc[6] = static_cast<uchar>(
                (less(22, 0, 7, -18) << 7) | (less(-1, -3, 0, 18) << 6) |
                (less(-4, 22, -5, 3) << 5) | (less(1, -7, 2, -3) << 4) |
                (less(19, -20, 17, -2) << 3) | (less(3, -10, -8, 24) << 2) |
                (less(-5, -14, 7, 5) << 1) | (less(-2, 12, -4, -15) << 0));
            desc[7] = static_cast<uchar>(
                (less(4, 12, 0, -19) << 7) | (less(20, 13, 3, 5) << 6) |
                (less(-8, -12, 5, 0) << 5) | (less(-5, 6, -7, -11) << 4) |
                (less(6, -11, -3, -22) << 3) | (less(15, 4, 10, 1) << 2) |
                (less(-7, -4, 15, -6) << 1) | (less(5, 10, 0, 24) << 0));
            desc[8] = static_cast<uchar>(
                (less(3, 6, 22, -2) << 7) | (less(-13, 14, 4, -4) << 6) |
                (less(-13, 8, -18, -22) << 5) | (less(-1, -1, -7, 3) << 4) |
                (less(-19, -12, 4, 3) << 3) | (less(8, 10, 13, -2) << 2) |
                (less(-6, -1, -6, -5) << 1) | (less(2, -21, -3, 2) << 0));
            desc[9] = static_cast<uchar>(
                (less(4, -7, 0, 16) << 7) | (less(-6, -5, -12, -1) << 6) |
                (less(1, -1, 9, 18) << 5) | (less(-7, 10, -11, 6) << 4) |
                (less(4, 3, 19, -7) << 3) | (less(-18, 5, -4, 5) << 2) |
                (less(4, 0, -20, 4) << 1) | (less(7, -11, 18, 12) << 0));
            desc[10] = static_cast<uchar>(
                (less(-20, 17, -18, 7) << 7) | (less(2, 15, 19, -11) << 6) |
                (less(-18, 6, -7, 3) << 5) | (less(-4, 1, -14, 13) << 4) |
                (less(17, 3, 2, -8) << 3) | (less(-7, 2, 1, 6) << 2) |
                (less(17, -9, -2, 8) << 1) | (less(-8, -6, -1, 12) << 0));
            desc[11] = static_cast<uchar>(
                (less(-2, 4, -1, 6) << 7) | (less(-2, 7, 6, 8) << 6) |
                (less(-8, -1, -7, -9) << 5) | (less(8, -9, 15, 0) << 4) |
                (less(0, 22, -4, -15) << 3) | (less(-14, -1, 3, -2) << 2) |
                (less(-7, -4, 17, -7) << 1) | (less(-8, -2, 9, -4) << 0));
            desc[12] = static_cast<uchar>(
                (less(5, -7, 7, 7) << 7) | (less(-5, 13, -8, 11) << 6) |
                (less(11, -4, 0, 8) << 5) | (less(5, -11, -9, -6) << 4) |
                (less(2, -6, 3, -20) << 3) | (less(-6, 2, 6, 10) << 2) |
                (less(-6, -6, -15, 7) << 1) | (less(-6, -3, 2, 1) << 0));
            desc[13] = static_cast<uchar>(
                (less(11, 0, -3, 2) << 7) | (less(7, -12, 14, 5) << 6) |
                (less(0, -7, -1, -1) << 5) | (less(-16, 0, 6, 8) << 4) |
                (less(22, 11, 0, -3) << 3) | (less(19, 0, 5, -17) << 2) |
                (less(-23, -14, -13, -19) << 1) | (less(-8, 10, -11, -2) << 0));
            desc[14] = static_cast<uchar>(
                (less(-11, 6, -10, 13) << 7) | (less(1, -7, 14, 0) << 6) |
                (less(-12, 1, -5, -5) << 5) | (less(4, 7, 8, -1) << 4) |
                (less(-1, -5, 15, 2) << 3) | (less(-3, -1, 7, -10) << 2) |
                (less(3, -6, 10, -18) << 1) | (less(-7, -13, -13, 10) << 0));
            desc[15] = static_cast<uchar>(
                (less(1, -1, 13, -10) << 7) | (less(-19, 14, 8, -14) << 6) |
                (less(-4, -13, 7, 1) << 5) | (less(1, -2, 12, -7) << 4) |
                (less(3, -5, 1, -5) << 3) | (less(-2, -2, 8, -10) << 2) |
                (less(2, 14, 8, 7) << 1) | (less(3, 9, 8, 2) << 0));
            desc[16] = static_cast<uchar>(
                (less(-9, 1, -18, 0) << 7) | (less(4, 0, 1, 12) << 6) |
                (less(0, 9, -14, -10) << 5) | (less(-13, -9, -2, 6) << 4) |
                (less(1, 5, 10, 10) << 3) | (less(-3, -6, -16, -5) << 2) |
                (less(11, 6, -5, 0) << 1) | (less(-23, 10, 1, 2) << 0));
            desc[17] = static_cast<uchar>(
                (less(13, -5, -3, 9) << 7) | (less(-4, -1, -13, -5) << 6) |
                (less(10, 13, -11, 8) << 5) | (less(19, 20, -9, 2) << 4) |
                (less(4, -8, 0, -9) << 3) | (less(-14, 10, 15, 19) << 2) |
                (less(-14, -12, -10, -3) << 1) | (less(-23, -3, 17, -2) << 0));
            desc[18] = static_cast<uchar>(
                (less(-3, -11, 6, -14) << 7) | (less(19, -2, -4, 2) << 6) |
                (less(-5, 5, 3, -13) << 5) | (less(2, -2, -5, 4) << 4) |
                (less(17, 4, 17, -11) << 3) | (less(-7, -2, 1, 23) << 2) |
                (less(8, 13, 1, -16) << 1) | (less(-13, -5, 1, -17) << 0));
            desc[19] = static_cast<uchar>(
                (less(4, 6, -8, -3) << 7) | (less(-5, -9, -2, -10) << 6) |
                (less(-9, 0, -7, -2) << 5) | (less(5, 0, 5, 2) << 4) |
                (less(-4, -16, 6, 3) << 3) | (less(2, -15, -2, 12) << 2) |
                (less(4, -1, 6, 2) << 1) | (less(1, 1, -2, -8) << 0));
            desc[20] = static_cast<uchar>(
                (less(-2, 12, -5, -2) << 7) | (less(-8, 8, -9, 9) << 6) |
                (less(2, -10, 3, 1) << 5) | (less(-4, 10, -9, 4) << 4) |
                (less(6, 12, 2, 5) << 3) | (less(-3, -8, 0, 5) << 2) |
                (less(-13, 1, -7, 2) << 1) | (less(-1, -10, 7, -18) << 0));
            desc[21] = static_cast<uchar>(
                (less(-1, 8, -9, -10) << 7) | (less(-23, -1, 6, 2) << 6) |
                (less(-5, -3, 3, 2) << 5) | (less(0, 11, -4, -7) << 4) |
                (less(15, 2, -10, -3) << 3) | (less(-20, -8, -13, 3) << 2) |
                (less(-19, -12, 5, -11) << 1) | (less(-17, -13, -3, 2) << 0));
            desc[22] = static_cast<uchar>(
                (less(7, 4, -12, 0) << 7) | (less(5, -1, -14, -6) << 6) |
                (less(-4, 11, 0, -4) << 5) | (less(3, 10, 7, -3) << 4) |
                (less(13, 21, -11, 6) << 3) | (less(-12, 24, -7, -4) << 2) |
                (less(4, 16, 3, -14) << 1) | (less(-3, 5, -7, -12) << 0));
            desc[23] = static_cast<uchar>(
                (less(0, -4, 7, -5) << 7) | (less(-17, -9, 13, -7) << 6) |
                (less(22, -6, -11, 5) << 5) | (less(2, -8, 23, -11) << 4) |
                (less(7, -10, -1, 14) << 3) | (less(-3, -10, 8, 3) << 2) |
                (less(-13, 1, -6, 0) << 1) | (less(-7, -21, 6, -14) << 0));
            desc[24] = static_cast<uchar>(
                (less(18, 19, -4, -6) << 7) | (less(10, 7, -1, -4) << 6) |
                (less(-1, 21, 1, -5) << 5) | (less(-10, 6, -11, -2) << 4) |
                (less(18, -3, -1, 7) << 3) | (less(-3, -9, -5, 10) << 2) |
                (less(-13, 14, 17, -3) << 1) | (less(11, -19, -1, -18) << 0));
            desc[25] = static_cast<uchar>(
                (less(8, -2, -18, -23) << 7) | (less(0, -5, -2, -9) << 6) |
                (less(-4, -11, 2, -8) << 5) | (less(14, 6, -3, -6) << 4) |
                (less(-3, 0, -15, 0) << 3) | (less(-9, 4, -15, -9) << 2) |
                (less(-1, 11, 3, 11) << 1) | (less(-10, -16, -7, 7) << 0));
            desc[26] = static_cast<uchar>(
                (less(-2, -10, -10, -2) << 7) | (less(-5, -3, 5, -23) << 6) |
                (less(13, -8, -15, -11) << 5) | (less(-15, 11, 6, -6) << 4) |
                (less(-16, -3, -2, 2) << 3) | (less(6, 12, -16, 24) << 2) |
                (less(-10, 0, 8, 11) << 1) | (less(-7, 7, -19, -7) << 0));
            desc[27] = static_cast<uchar>(
                (less(5, 16, 9, -3) << 7) | (less(9, 7, -7, -16) << 6) |
                (less(3, 2, -10, 9) << 5) | (less(21, 1, 8, 7) << 4) |
                (less(7, 0, 1, 17) << 3) | (less(-8, 12, 9, 6) << 2) |
                (less(11, -7, -8, -6) << 1) | (less(19, 0, 9, 3) << 0));
            desc[28] = static_cast<uchar>(
                (less(1, -7, -5, -11) << 7) | (less(0, 8, -2, 14) << 6) |
                (less(12, -2, -15, -6) << 5) | (less(4, 12, 0, -21) << 4) |
                (less(17, -4, -6, -7) << 3) | (less(-10, -9, -14, -7) << 2) |
                (less(-15, -10, -15, -14) << 1) | (less(-7, -5, 5, -12) << 0));
            desc[29] = static_cast<uchar>(
                (less(-4, 0, 15, -4) << 7) | (less(5, 2, -6, -23) << 6) |
                (less(-4, -21, -6, 4) << 5) | (less(-10, 5, -15, 6) << 4) |
                (less(4, -3, -1, 5) << 3) | (less(-4, 19, -23, -4) << 2) |
                (less(-4, 17, 13, -11) << 1) | (less(1, 12, 4, -14) << 0));
            desc[30] = static_cast<uchar>(
                (less(-11, -6, -20, 10) << 7) | (less(4, 5, 3, 20) << 6) |
                (less(-8, -20, 3, 1) << 5) | (less(-19, 9, 9, -3) << 4) |
                (less(18, 15, 11, -4) << 3) | (less(12, 16, 8, 7) << 2) |
                (less(-14, -8, -3, 9) << 1) | (less(-6, 0, 2, -4) << 0));
            desc[31] = static_cast<uchar>(
                (less(1, -10, -1, 2) << 7) | (less(8, -7, -6, 18) << 6) |
                (less(9, 12, -7, -23) << 5) | (less(8, -6, 5, 2) << 4) |
                (less(-9, 6, -12, -7) << 3) | (less(-1, -2, -7, 2) << 2) |
                (less(9, 9, 7, 15) << 1) | (less(6, 2, -6, 6) << 0));
        }
        return descriptors;
    }
};

BriefDescriptor::BriefDescriptor()
{
    mImpl = std::make_shared<Impl>();
}

cv::Mat BriefDescriptor::compute(const cv::Mat& gray, const std::vector<cv::Point2f>& points)
{
    return mImpl->compute(gray, points);
}

} // namespace armvo
