#include "targetlessMethod.h"

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

namespace
{
using CalibrationClock = std::chrono::steady_clock;
using CalibrationDuration = std::chrono::duration<double>;

constexpr int kOrbFeatures = 8000;
constexpr float kRatioThreshold = 0.78f;
constexpr float kRelaxedRatioThreshold = 0.92f;
constexpr int kMinSymmetricMatches = 12;
constexpr int kMinCorrespondences = 12;
constexpr int kMinPnpInliers = 8;
constexpr int kDepthSampleRadius = 2;
constexpr int kGridCols = 8;
constexpr int kGridRows = 6;
constexpr int kMaxMatchesPerGridCell = 35;
constexpr int kFallbackMatchLimit = 800;
constexpr double kEpipolarThresholdPx = 2.5;
constexpr double kPnpThresholdPx = 4.0;
constexpr double kPnpFallbackThresholdPx = 7.0;
constexpr double kMaxMedianReprojectionPx = 5.0;
constexpr double kMaxRmsReprojectionPx = 10.0;
constexpr int kMinSelfCalibrationInliers = kMinPnpInliers;
constexpr double kMinTargetlessFocalScale = 0.35;
constexpr double kMaxTargetlessFocalScale = 1.35;

struct Correspondence
{
    cv::Point3f object_point;
    cv::Point2f rgb_point;
    cv::Point2f sensor_point;
    cv::DMatch match;
};

struct ReprojectionStats
{
    double median = std::numeric_limits<double>::infinity();
    double rms = std::numeric_limits<double>::infinity();
    double max = std::numeric_limits<double>::infinity();
};

struct CalibrationTiming
{
    explicit CalibrationTiming(bool estimate_intrinsics)
        : estimate_intrinsics(estimate_intrinsics),
          total_start(CalibrationClock::now())
    {
    }

    ~CalibrationTiming()
    {
        const CalibrationDuration total = CalibrationClock::now() - total_start;
        const CalibrationDuration other = std::max(
            CalibrationDuration::zero(),
            total - intrinsic_estimation - extrinsic_estimation);

        std::cout << "Targetless calibration timing:" << std::endl;
        std::cout << "  Feature preparation, matching, and filtering: "
                  << other.count() << " s" << std::endl;
        if (estimate_intrinsics)
        {
            std::cout << "  Intrinsic focal estimation: "
                      << intrinsic_estimation.count() << " s" << std::endl;
        }
        else
        {
            std::cout << "  Intrinsic estimation: not requested (known intrinsics)"
                      << std::endl;
        }
        std::cout << (estimate_intrinsics
                          ? "  Temporary pose estimation for intrinsic solve: "
                          : "  Extrinsic PnP estimation and refinement: ")
                  << extrinsic_estimation.count() << " s" << std::endl;
        std::cout << "  Total calibration calculation: "
                  << total.count() << " s" << std::endl;
    }

    bool estimate_intrinsics = false;
    CalibrationClock::time_point total_start;
    CalibrationDuration intrinsic_estimation = CalibrationDuration::zero();
    CalibrationDuration extrinsic_estimation = CalibrationDuration::zero();
};

template <typename Callable>
bool MeasureCalibrationStep(CalibrationDuration& elapsed, Callable callable)
{
    const CalibrationClock::time_point start = CalibrationClock::now();
    try
    {
        const bool result = callable();
        elapsed += CalibrationClock::now() - start;
        return result;
    }
    catch (...)
    {
        elapsed += CalibrationClock::now() - start;
        throw;
    }
}

bool IsFinitePositiveXyz(const cv::Vec3f& xyz)
{
    return std::isfinite(xyz[0]) &&
           std::isfinite(xyz[1]) &&
           std::isfinite(xyz[2]) &&
           xyz[2] > 0.0f;
}

double Median(std::vector<double> values)
{
    if (values.empty())
    {
        return std::numeric_limits<double>::infinity();
    }

    const std::size_t middle = values.size() / 2;
    std::nth_element(values.begin(), values.begin() + middle, values.end());
    const double upper = values[middle];

    if (values.size() % 2 != 0)
    {
        return upper;
    }

    std::nth_element(values.begin(), values.begin() + middle - 1, values.end());
    return 0.5 * (values[middle - 1] + upper);
}

float MedianFloat(std::vector<float> values)
{
    if (values.empty())
    {
        return std::numeric_limits<float>::quiet_NaN();
    }

    const std::size_t middle = values.size() / 2;
    std::nth_element(values.begin(), values.begin() + middle, values.end());
    const float upper = values[middle];

    if (values.size() % 2 != 0)
    {
        return upper;
    }

    std::nth_element(values.begin(), values.begin() + middle - 1, values.end());
    return 0.5f * (values[middle - 1] + upper);
}

cv::Mat NormalizeCameraMatrix(const cv::Mat& camera_matrix)
{
    if (camera_matrix.empty() || camera_matrix.rows != 3 || camera_matrix.cols != 3)
    {
        return cv::Mat();
    }

    cv::Mat normalized;
    camera_matrix.convertTo(normalized, CV_64F);
    return normalized;
}

cv::Mat NormalizeDistCoeffs(const cv::Mat& dist_coeffs)
{
    if (dist_coeffs.empty())
    {
        return cv::Mat::zeros(1, 5, CV_64F);
    }

    cv::Mat one_channel = dist_coeffs;
    if (one_channel.channels() != 1)
    {
        one_channel = one_channel.reshape(1);
    }

    cv::Mat reshaped = one_channel.reshape(1, 1);
    cv::Mat normalized;
    reshaped.convertTo(normalized, CV_64F);
    return normalized;
}

cv::Mat MakeInitialCameraMatrix(const cv::Size& image_size, double focal_scale)
{
    const double long_edge = static_cast<double>(
        std::max(1, std::max(image_size.width, image_size.height)));
    const double focal = std::max(1.0, focal_scale * long_edge);

    return (cv::Mat_<double>(3, 3) <<
        focal, 0.0, 0.5 * static_cast<double>(image_size.width - 1),
        0.0, focal, 0.5 * static_cast<double>(image_size.height - 1),
        0.0, 0.0, 1.0);
}

bool IsPlausibleCameraMatrix(const cv::Mat& camera_matrix,
                             const cv::Size& image_size)
{
    const cv::Mat normalized = NormalizeCameraMatrix(camera_matrix);
    if (normalized.empty() || image_size.width <= 0 || image_size.height <= 0)
    {
        return false;
    }

    const double fx = normalized.at<double>(0, 0);
    const double fy = normalized.at<double>(1, 1);
    const double cx = normalized.at<double>(0, 2);
    const double cy = normalized.at<double>(1, 2);
    const double long_edge = static_cast<double>(
        std::max(image_size.width, image_size.height));

    if (!std::isfinite(fx) || !std::isfinite(fy) ||
        !std::isfinite(cx) || !std::isfinite(cy) ||
        fx <= 0.0 || fy <= 0.0)
    {
        return false;
    }

    if (fx < kMinTargetlessFocalScale * long_edge ||
        fy < kMinTargetlessFocalScale * long_edge ||
        fx > kMaxTargetlessFocalScale * long_edge ||
        fy > kMaxTargetlessFocalScale * long_edge)
    {
        return false;
    }

    const double aspect = fx / fy;
    if (aspect < 0.75 || aspect > 1.33)
    {
        return false;
    }

    const double min_cx = 0.2 * static_cast<double>(image_size.width);
    const double max_cx = 0.8 * static_cast<double>(image_size.width);
    const double min_cy = 0.2 * static_cast<double>(image_size.height);
    const double max_cy = 0.8 * static_cast<double>(image_size.height);

    return cx >= min_cx && cx <= max_cx &&
           cy >= min_cy && cy <= max_cy;
}

cv::Mat ToGray(const cv::Mat& image)
{
    if (image.channels() == 1)
    {
        return image.clone();
    }

    cv::Mat gray;
    if (image.channels() == 3)
    {
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    }
    else if (image.channels() == 4)
    {
        cv::cvtColor(image, gray, cv::COLOR_BGRA2GRAY);
    }

    return gray;
}

cv::Mat RobustNormalizeTo8U(const cv::Mat& gray, bool ignore_non_positive)
{
    if (gray.empty())
    {
        return cv::Mat();
    }

    if (gray.depth() == CV_8U)
    {
        return gray.clone();
    }

    cv::Mat gray32;
    gray.convertTo(gray32, CV_32F);

    std::vector<float> samples;
    samples.reserve(static_cast<std::size_t>(gray32.total()));

    const int step_y = std::max(1, gray32.rows / 720);
    const int step_x = std::max(1, gray32.cols / 1280);

    for (int y = 0; y < gray32.rows; y += step_y)
    {
        const float* row = gray32.ptr<float>(y);
        for (int x = 0; x < gray32.cols; x += step_x)
        {
            const float value = row[x];
            if (!std::isfinite(value))
            {
                continue;
            }

            if (ignore_non_positive && value <= 0.0f)
            {
                continue;
            }

            samples.push_back(value);
        }
    }

    if (samples.size() < 32)
    {
        cv::Mat normalized;
        cv::normalize(gray, normalized, 0, 255, cv::NORM_MINMAX, CV_8U);
        return normalized;
    }

    const auto percentile = [&samples](double p) {
        const std::size_t index = static_cast<std::size_t>(
            std::clamp(p, 0.0, 1.0) * static_cast<double>(samples.size() - 1));
        std::nth_element(samples.begin(), samples.begin() + index, samples.end());
        return samples[index];
    };

    const float low = percentile(0.01);
    const float high = percentile(0.99);

    if (!std::isfinite(low) || !std::isfinite(high) || high <= low)
    {
        cv::Mat normalized;
        cv::normalize(gray, normalized, 0, 255, cv::NORM_MINMAX, CV_8U);
        return normalized;
    }

    cv::Mat normalized;
    gray32.convertTo(normalized, CV_8U, 255.0 / (high - low), -255.0 * low / (high - low));
    return normalized;
}

cv::Mat PrepareFeatureImage(const cv::Mat& image, bool sensor_like)
{
    cv::Mat gray = ToGray(image);
    if (gray.empty())
    {
        return cv::Mat();
    }

    cv::Mat image8 = RobustNormalizeTo8U(gray, sensor_like);

    cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(3.0, cv::Size(8, 8));
    cv::Mat enhanced;
    clahe->apply(image8, enhanced);

    cv::GaussianBlur(enhanced, enhanced, cv::Size(3, 3), 0.0);
    return enhanced;
}

cv::Mat ResizeRgbForMatching(const cv::Mat& rgb_features,
                             const cv::Size& sensor_size,
                             double& match_to_original_x,
                             double& match_to_original_y)
{
    match_to_original_x = 1.0;
    match_to_original_y = 1.0;

    if (rgb_features.empty())
    {
        return cv::Mat();
    }

    const int sensor_long_edge = std::max(sensor_size.width, sensor_size.height);
    const int target_long_edge = std::clamp(
        static_cast<int>(std::lround(1.5 * static_cast<double>(sensor_long_edge))),
        640,
        1800);
    const int rgb_long_edge = std::max(rgb_features.cols, rgb_features.rows);

    if (rgb_long_edge <= target_long_edge)
    {
        return rgb_features.clone();
    }

    const double scale =
        static_cast<double>(target_long_edge) / static_cast<double>(rgb_long_edge);
    const cv::Size match_size(
        std::max(1, static_cast<int>(std::lround(scale * rgb_features.cols))),
        std::max(1, static_cast<int>(std::lround(scale * rgb_features.rows))));

    cv::Mat resized;
    cv::resize(rgb_features, resized, match_size, 0.0, 0.0, cv::INTER_AREA);

    match_to_original_x =
        static_cast<double>(rgb_features.cols) / static_cast<double>(resized.cols);
    match_to_original_y =
        static_cast<double>(rgb_features.rows) / static_cast<double>(resized.rows);
    return resized;
}

std::vector<cv::KeyPoint> ScaleKeypointsToOriginal(
    const std::vector<cv::KeyPoint>& keypoints,
    double match_to_original_x,
    double match_to_original_y)
{
    std::vector<cv::KeyPoint> scaled = keypoints;
    const float size_scale = static_cast<float>(
        0.5 * (match_to_original_x + match_to_original_y));

    for (cv::KeyPoint& keypoint : scaled)
    {
        keypoint.pt.x *= static_cast<float>(match_to_original_x);
        keypoint.pt.y *= static_cast<float>(match_to_original_y);
        keypoint.size *= size_scale;
    }

    return scaled;
}

cv::Mat BuildValidXyzMask(const cv::Mat& xyz32)
{
    cv::Mat mask(xyz32.size(), CV_8U, cv::Scalar(0));

    for (int y = 0; y < xyz32.rows; ++y)
    {
        const cv::Vec3f* xyz_row = xyz32.ptr<cv::Vec3f>(y);
        uchar* mask_row = mask.ptr<uchar>(y);

        for (int x = 0; x < xyz32.cols; ++x)
        {
            if (IsFinitePositiveXyz(xyz_row[x]))
            {
                mask_row[x] = 255;
            }
        }
    }

    cv::erode(mask, mask, cv::Mat(), cv::Point(-1, -1), 1);
    return mask;
}

cv::Mat BuildLongLineSupportMask(const cv::Mat& feature_image)
{
    cv::Mat edges;
    cv::Canny(feature_image, edges, 60, 180);

    std::vector<cv::Vec4i> lines;
    const int min_line_length = std::max(35, std::min(feature_image.cols, feature_image.rows) / 10);
    cv::HoughLinesP(edges, lines, 1.0, CV_PI / 180.0, 45, min_line_length, 12);

    cv::Mat line_mask(feature_image.size(), CV_8U, cv::Scalar(0));
    const int thickness = std::max(7, std::min(feature_image.cols, feature_image.rows) / 90);

    for (const cv::Vec4i& line : lines)
    {
        const cv::Point p0(line[0], line[1]);
        const cv::Point p1(line[2], line[3]);
        const double length = cv::norm(p0 - p1);

        if (length >= static_cast<double>(min_line_length))
        {
            cv::line(line_mask, p0, p1, cv::Scalar(255), thickness, cv::LINE_AA);
        }
    }

    return line_mask;
}

bool PointInsideMask(const cv::Mat& mask, const cv::Point2f& point)
{
    if (mask.empty())
    {
        return false;
    }

    const int x = static_cast<int>(std::lround(point.x));
    const int y = static_cast<int>(std::lround(point.y));

    return x >= 0 && x < mask.cols &&
           y >= 0 && y < mask.rows &&
           mask.at<uchar>(y, x) != 0;
}

std::vector<cv::DMatch> RatioMatches(const cv::Mat& query_descriptors,
                                     const cv::Mat& train_descriptors,
                                     float ratio_threshold,
                                     int norm_type)
{
    cv::BFMatcher matcher(norm_type, false);
    std::vector<std::vector<cv::DMatch>> knn_matches;
    matcher.knnMatch(query_descriptors, train_descriptors, knn_matches, 2);

    std::vector<cv::DMatch> ratio_matches;
    ratio_matches.reserve(knn_matches.size());

    for (const std::vector<cv::DMatch>& pair : knn_matches)
    {
        if (pair.size() < 2)
        {
            continue;
        }

        if (pair[0].distance < ratio_threshold * pair[1].distance)
        {
            ratio_matches.push_back(pair[0]);
        }
    }

    return ratio_matches;
}

std::vector<cv::DMatch> SymmetricRatioMatches(const cv::Mat& descriptors_sensor,
                                              const cv::Mat& descriptors_rgb,
                                              float ratio_threshold,
                                              int norm_type)
{
    const std::vector<cv::DMatch> sensor_to_rgb =
        RatioMatches(descriptors_sensor, descriptors_rgb, ratio_threshold, norm_type);
    const std::vector<cv::DMatch> rgb_to_sensor =
        RatioMatches(descriptors_rgb, descriptors_sensor, ratio_threshold, norm_type);

    std::vector<int> reverse_best(descriptors_rgb.rows, -1);
    std::vector<float> reverse_distance(descriptors_rgb.rows,
                                        std::numeric_limits<float>::infinity());

    for (const cv::DMatch& match : rgb_to_sensor)
    {
        if (match.distance < reverse_distance[match.queryIdx])
        {
            reverse_distance[match.queryIdx] = match.distance;
            reverse_best[match.queryIdx] = match.trainIdx;
        }
    }

    std::vector<cv::DMatch> symmetric;
    symmetric.reserve(sensor_to_rgb.size());

    for (const cv::DMatch& match : sensor_to_rgb)
    {
        if (match.trainIdx >= 0 &&
            match.trainIdx < static_cast<int>(reverse_best.size()) &&
            reverse_best[match.trainIdx] == match.queryIdx)
        {
            symmetric.push_back(match);
        }
    }

    return symmetric;
}

std::vector<cv::DMatch> MutualBestMatches(const cv::Mat& query_descriptors,
                                          const cv::Mat& train_descriptors,
                                          int norm_type,
                                          int max_matches)
{
    cv::BFMatcher matcher(norm_type, false);

    std::vector<cv::DMatch> query_to_train;
    std::vector<cv::DMatch> train_to_query;
    matcher.match(query_descriptors, train_descriptors, query_to_train);
    matcher.match(train_descriptors, query_descriptors, train_to_query);

    std::vector<int> reverse_best(train_descriptors.rows, -1);
    std::vector<float> reverse_distance(train_descriptors.rows,
                                        std::numeric_limits<float>::infinity());

    for (const cv::DMatch& match : train_to_query)
    {
        if (match.queryIdx >= 0 &&
            match.queryIdx < static_cast<int>(reverse_best.size()) &&
            match.distance < reverse_distance[match.queryIdx])
        {
            reverse_distance[match.queryIdx] = match.distance;
            reverse_best[match.queryIdx] = match.trainIdx;
        }
    }

    std::vector<cv::DMatch> mutual;
    mutual.reserve(query_to_train.size());

    for (const cv::DMatch& match : query_to_train)
    {
        if (match.trainIdx >= 0 &&
            match.trainIdx < static_cast<int>(reverse_best.size()) &&
            reverse_best[match.trainIdx] == match.queryIdx)
        {
            mutual.push_back(match);
        }
    }

    std::sort(mutual.begin(), mutual.end(), [](const cv::DMatch& lhs,
                                               const cv::DMatch& rhs) {
        return lhs.distance < rhs.distance;
    });

    if (max_matches > 0 && static_cast<int>(mutual.size()) > max_matches)
    {
        mutual.resize(static_cast<std::size_t>(max_matches));
    }

    return mutual;
}

std::vector<cv::DMatch> PreferLongLineSupportedMatches(
    const std::vector<cv::DMatch>& matches,
    const std::vector<cv::KeyPoint>& keypoints_sensor,
    const std::vector<cv::KeyPoint>& keypoints_rgb,
    const cv::Mat& sensor_line_mask,
    const cv::Mat& rgb_line_mask)
{
    const int sensor_line_pixels = cv::countNonZero(sensor_line_mask);
    const int rgb_line_pixels = cv::countNonZero(rgb_line_mask);
    const int min_line_pixels = std::max(150, sensor_line_mask.rows * sensor_line_mask.cols / 200);

    if (sensor_line_pixels < min_line_pixels || rgb_line_pixels < min_line_pixels)
    {
        return matches;
    }

    std::vector<cv::DMatch> line_supported;
    line_supported.reserve(matches.size());

    for (const cv::DMatch& match : matches)
    {
        const cv::Point2f sensor_point = keypoints_sensor[match.queryIdx].pt;
        const cv::Point2f rgb_point = keypoints_rgb[match.trainIdx].pt;

        if (PointInsideMask(sensor_line_mask, sensor_point) &&
            PointInsideMask(rgb_line_mask, rgb_point))
        {
            line_supported.push_back(match);
        }
    }

    if (line_supported.size() >= static_cast<std::size_t>(kMinSymmetricMatches))
    {
        std::cout << "Using long-line-supported matches: "
                  << line_supported.size() << " / " << matches.size() << std::endl;
        return line_supported;
    }

    std::cout << "Long-line support was too sparse; using all symmetric matches." << std::endl;
    return matches;
}

std::vector<cv::DMatch> FilterMatchesByEpipolarRansac(
    const std::vector<cv::DMatch>& matches,
    const std::vector<cv::KeyPoint>& keypoints_sensor,
    const std::vector<cv::KeyPoint>& keypoints_rgb)
{
    if (matches.size() < 16)
    {
        return matches;
    }

    std::vector<cv::Point2f> sensor_points;
    std::vector<cv::Point2f> rgb_points;
    sensor_points.reserve(matches.size());
    rgb_points.reserve(matches.size());

    for (const cv::DMatch& match : matches)
    {
        sensor_points.push_back(keypoints_sensor[match.queryIdx].pt);
        rgb_points.push_back(keypoints_rgb[match.trainIdx].pt);
    }

    std::vector<uchar> inlier_mask;
    const cv::Mat fundamental = cv::findFundamentalMat(
        sensor_points,
        rgb_points,
        cv::FM_RANSAC,
        kEpipolarThresholdPx,
        0.995,
        inlier_mask);

    if (fundamental.empty() || inlier_mask.size() != matches.size())
    {
        return matches;
    }

    std::vector<cv::DMatch> filtered;
    filtered.reserve(matches.size());

    for (std::size_t i = 0; i < matches.size(); ++i)
    {
        if (inlier_mask[i])
        {
            filtered.push_back(matches[i]);
        }
    }

    if (filtered.size() >= static_cast<std::size_t>(kMinSymmetricMatches))
    {
        return filtered;
    }

    std::cout << "Epipolar RANSAC left only " << filtered.size()
              << " matches; keeping symmetric matches for PnP RANSAC." << std::endl;
    return matches;
}

bool SampleStableXyz(const cv::Mat& xyz32,
                     const cv::Point2f& sensor_point,
                     cv::Point3f& object_point)
{
    const int cx = static_cast<int>(std::lround(sensor_point.x));
    const int cy = static_cast<int>(std::lround(sensor_point.y));

    if (cx < 0 || cx >= xyz32.cols || cy < 0 || cy >= xyz32.rows)
    {
        return false;
    }

    std::vector<float> xs;
    std::vector<float> ys;
    std::vector<float> zs;
    xs.reserve((2 * kDepthSampleRadius + 1) * (2 * kDepthSampleRadius + 1));
    ys.reserve(xs.capacity());
    zs.reserve(xs.capacity());

    for (int dy = -kDepthSampleRadius; dy <= kDepthSampleRadius; ++dy)
    {
        const int y = cy + dy;
        if (y < 0 || y >= xyz32.rows)
        {
            continue;
        }

        const cv::Vec3f* row = xyz32.ptr<cv::Vec3f>(y);

        for (int dx = -kDepthSampleRadius; dx <= kDepthSampleRadius; ++dx)
        {
            const int x = cx + dx;
            if (x < 0 || x >= xyz32.cols)
            {
                continue;
            }

            const cv::Vec3f& xyz = row[x];
            if (IsFinitePositiveXyz(xyz))
            {
                xs.push_back(xyz[0]);
                ys.push_back(xyz[1]);
                zs.push_back(xyz[2]);
            }
        }
    }

    if (zs.size() < 8)
    {
        return false;
    }

    std::vector<float> sorted_zs = zs;
    std::sort(sorted_zs.begin(), sorted_zs.end());

    const float z_median = MedianFloat(sorted_zs);
    const float z_p10 = sorted_zs[sorted_zs.size() / 10];
    const float z_p90 = sorted_zs[(sorted_zs.size() * 9) / 10];
    const float allowed_depth_span = std::max(30.0f, 0.025f * z_median);

    if (!std::isfinite(z_median) || (z_p90 - z_p10) > allowed_depth_span)
    {
        return false;
    }

    std::vector<float> stable_xs;
    std::vector<float> stable_ys;
    std::vector<float> stable_zs;
    stable_xs.reserve(xs.size());
    stable_ys.reserve(ys.size());
    stable_zs.reserve(zs.size());

    const float allowed_median_deviation = 0.5f * allowed_depth_span;
    for (std::size_t i = 0; i < zs.size(); ++i)
    {
        if (std::abs(zs[i] - z_median) <= allowed_median_deviation)
        {
            stable_xs.push_back(xs[i]);
            stable_ys.push_back(ys[i]);
            stable_zs.push_back(zs[i]);
        }
    }

    if (stable_zs.size() < 6)
    {
        return false;
    }

    object_point = cv::Point3f(
        MedianFloat(stable_xs),
        MedianFloat(stable_ys),
        MedianFloat(stable_zs));

    return std::isfinite(object_point.x) &&
           std::isfinite(object_point.y) &&
           std::isfinite(object_point.z) &&
           object_point.z > 0.0f;
}

std::vector<Correspondence> BuildCorrespondences(
    const std::vector<cv::DMatch>& matches,
    const std::vector<cv::KeyPoint>& keypoints_sensor,
    const std::vector<cv::KeyPoint>& keypoints_rgb,
    const cv::Mat& xyz32)
{
    std::vector<Correspondence> correspondences;
    correspondences.reserve(matches.size());

    for (const cv::DMatch& match : matches)
    {
        const cv::Point2f sensor_point = keypoints_sensor[match.queryIdx].pt;
        const cv::Point2f rgb_point = keypoints_rgb[match.trainIdx].pt;

        cv::Point3f object_point;
        if (!SampleStableXyz(xyz32, sensor_point, object_point))
        {
            continue;
        }

        correspondences.push_back({object_point, rgb_point, sensor_point, match});
    }

    return correspondences;
}

std::vector<Correspondence> SpatiallyBalanceCorrespondences(
    const std::vector<Correspondence>& correspondences,
    const cv::Size& sensor_size)
{
    std::vector<std::vector<int>> buckets(kGridCols * kGridRows);

    for (int i = 0; i < static_cast<int>(correspondences.size()); ++i)
    {
        const cv::Point2f& point = correspondences[i].sensor_point;
        const int gx = std::clamp(
            static_cast<int>(point.x * kGridCols / std::max(1, sensor_size.width)),
            0,
            kGridCols - 1);
        const int gy = std::clamp(
            static_cast<int>(point.y * kGridRows / std::max(1, sensor_size.height)),
            0,
            kGridRows - 1);

        buckets[gy * kGridCols + gx].push_back(i);
    }

    std::vector<int> selected_indices;
    selected_indices.reserve(correspondences.size());

    for (std::vector<int>& bucket : buckets)
    {
        std::sort(bucket.begin(), bucket.end(), [&correspondences](int lhs, int rhs) {
            return correspondences[lhs].match.distance < correspondences[rhs].match.distance;
        });

        const int keep_count = std::min(static_cast<int>(bucket.size()), kMaxMatchesPerGridCell);
        selected_indices.insert(selected_indices.end(), bucket.begin(), bucket.begin() + keep_count);
    }

    std::sort(selected_indices.begin(), selected_indices.end());

    std::vector<Correspondence> balanced;
    balanced.reserve(selected_indices.size());

    for (int index : selected_indices)
    {
        balanced.push_back(correspondences[index]);
    }

    return balanced;
}

bool HasUsefulSpatialCoverage(const std::vector<Correspondence>& correspondences,
                              const cv::Size& sensor_size)
{
    if (correspondences.empty())
    {
        return false;
    }

    cv::Rect2f bbox(correspondences.front().sensor_point, cv::Size2f(1.0f, 1.0f));
    std::vector<int> occupied(kGridCols * kGridRows, 0);
    float median_z_sum = 0.0f;

    cv::Point3f min_object = correspondences.front().object_point;
    cv::Point3f max_object = correspondences.front().object_point;

    for (const Correspondence& correspondence : correspondences)
    {
        bbox |= cv::Rect2f(correspondence.sensor_point, cv::Size2f(1.0f, 1.0f));

        const int gx = std::clamp(
            static_cast<int>(correspondence.sensor_point.x * kGridCols / std::max(1, sensor_size.width)),
            0,
            kGridCols - 1);
        const int gy = std::clamp(
            static_cast<int>(correspondence.sensor_point.y * kGridRows / std::max(1, sensor_size.height)),
            0,
            kGridRows - 1);
        occupied[gy * kGridCols + gx] = 1;

        const cv::Point3f& point = correspondence.object_point;
        min_object.x = std::min(min_object.x, point.x);
        min_object.y = std::min(min_object.y, point.y);
        min_object.z = std::min(min_object.z, point.z);
        max_object.x = std::max(max_object.x, point.x);
        max_object.y = std::max(max_object.y, point.y);
        max_object.z = std::max(max_object.z, point.z);
        median_z_sum += point.z;
    }

    const double image_area = static_cast<double>(std::max(1, sensor_size.width)) *
                              static_cast<double>(std::max(1, sensor_size.height));
    const double coverage_ratio = bbox.area() / image_area;
    const int occupied_cells = std::accumulate(occupied.begin(), occupied.end(), 0);

    const cv::Point3f object_span = max_object - min_object;
    const double span_norm = cv::norm(object_span);
    const double mean_z = median_z_sum / static_cast<double>(correspondences.size());

    if (coverage_ratio < 0.005 || occupied_cells < 4)
    {
        std::cerr << "Targetless matches are too concentrated in the sensor image." << std::endl;
        return false;
    }

    if (span_norm < 0.03 * std::max(1.0, mean_z))
    {
        std::cerr << "3D points have too little spatial extent for stable calibration." << std::endl;
        return false;
    }

    if (coverage_ratio < 0.03)
    {
        std::cout << "Warning: targetless matches cover only "
                  << 100.0 * coverage_ratio << "% of the sensor image." << std::endl;
    }

    return true;
}

void SplitCorrespondences(const std::vector<Correspondence>& correspondences,
                          std::vector<cv::Point3f>& object_points,
                          std::vector<cv::Point2f>& rgb_points)
{
    object_points.clear();
    rgb_points.clear();
    object_points.reserve(correspondences.size());
    rgb_points.reserve(correspondences.size());

    for (const Correspondence& correspondence : correspondences)
    {
        object_points.push_back(correspondence.object_point);
        rgb_points.push_back(correspondence.rgb_point);
    }
}

ReprojectionStats ComputeReprojectionStats(const std::vector<cv::Point3f>& object_points,
                                           const std::vector<cv::Point2f>& image_points,
                                           const cv::Mat& camera_matrix,
                                           const cv::Mat& dist_coeffs,
                                           const cv::Mat& rvec,
                                           const cv::Mat& tvec,
                                           std::vector<double>* errors_out)
{
    std::vector<cv::Point2f> projected_points;
    cv::projectPoints(object_points, rvec, tvec, camera_matrix, dist_coeffs, projected_points);

    std::vector<double> errors;
    errors.reserve(projected_points.size());

    double squared_sum = 0.0;
    double max_error = 0.0;

    for (std::size_t i = 0; i < projected_points.size(); ++i)
    {
        const double error = cv::norm(projected_points[i] - image_points[i]);
        errors.push_back(error);
        squared_sum += error * error;
        max_error = std::max(max_error, error);
    }

    if (errors_out != nullptr)
    {
        *errors_out = errors;
    }

    ReprojectionStats stats;
    stats.median = Median(errors);
    stats.rms = std::sqrt(squared_sum / std::max<std::size_t>(1, errors.size()));
    stats.max = max_error;
    return stats;
}

bool RefineTargetlessIntrinsicsNoDistortion(
    const std::vector<cv::Point3f>& object_points,
    const std::vector<cv::Point2f>& image_points,
    const cv::Size& image_size,
    cv::Mat& camera_matrix,
    cv::Mat& dist_coeffs,
    cv::Mat& rvec,
    cv::Mat& tvec,
    ReprojectionStats& stats)
{
    if (object_points.size() < static_cast<std::size_t>(kMinSelfCalibrationInliers) ||
        object_points.size() != image_points.size())
    {
        return false;
    }

    struct FocalAttempt
    {
        double scale = 0.0;
        cv::Mat camera_matrix;
        cv::Mat dist_coeffs;
        cv::Mat rvec;
        cv::Mat tvec;
        ReprojectionStats stats;
        bool ok = false;
    };

    const cv::Mat input_camera_matrix = NormalizeCameraMatrix(camera_matrix);
    const double long_edge = static_cast<double>(
        std::max(1, std::max(image_size.width, image_size.height)));

    std::vector<double> focal_scales = {
        0.45, 0.50, 0.55, 0.60, 0.67, 0.75, 0.85,
        0.95, 1.05, 1.15, 1.25, 1.35
    };

    if (IsPlausibleCameraMatrix(input_camera_matrix, image_size))
    {
        const double input_scale = input_camera_matrix.at<double>(0, 0) / long_edge;
        focal_scales.push_back(input_scale);
        focal_scales.push_back(std::max(kMinTargetlessFocalScale, input_scale - 0.10));
        focal_scales.push_back(std::min(kMaxTargetlessFocalScale, input_scale + 0.10));
    }

    std::sort(focal_scales.begin(), focal_scales.end());
    focal_scales.erase(
        std::unique(focal_scales.begin(), focal_scales.end(),
                    [](double lhs, double rhs) {
                        return std::abs(lhs - rhs) < 1e-6;
                    }),
        focal_scales.end());

    const auto evaluate_scale = [&](double focal_scale, FocalAttempt& best) {
        cv::Mat attempt_camera_matrix = MakeInitialCameraMatrix(image_size, focal_scale);
        cv::Mat attempt_dist_coeffs = cv::Mat::zeros(1, 5, CV_64F);
        cv::Mat attempt_rvec = rvec.clone();
        cv::Mat attempt_tvec = tvec.clone();
        bool attempt_ok = false;

        try
        {
            const bool have_pose_guess = !attempt_rvec.empty() && !attempt_tvec.empty();
            if (have_pose_guess)
            {
                attempt_ok = cv::solvePnP(
                    object_points,
                    image_points,
                    attempt_camera_matrix,
                    attempt_dist_coeffs,
                    attempt_rvec,
                    attempt_tvec,
                    true,
                    cv::SOLVEPNP_ITERATIVE);
            }

            if (!attempt_ok)
            {
                attempt_ok = cv::solvePnP(
                    object_points,
                    image_points,
                    attempt_camera_matrix,
                    attempt_dist_coeffs,
                    attempt_rvec,
                    attempt_tvec,
                    false,
                    cv::SOLVEPNP_EPNP);
            }

            if (attempt_ok)
            {
                attempt_ok = cv::solvePnP(
                    object_points,
                    image_points,
                    attempt_camera_matrix,
                    attempt_dist_coeffs,
                    attempt_rvec,
                    attempt_tvec,
                    true,
                    cv::SOLVEPNP_ITERATIVE);
            }

#if CV_VERSION_MAJOR >= 4
            if (attempt_ok)
            {
                cv::solvePnPRefineLM(
                    object_points,
                    image_points,
                    attempt_camera_matrix,
                    attempt_dist_coeffs,
                    attempt_rvec,
                    attempt_tvec);
            }
#endif
        }
        catch (const cv::Exception& error)
        {
            std::cerr << "Targetless bounded focal solve failed with OpenCV exception: "
                      << error.what() << std::endl;
            return;
        }

        if (!attempt_ok ||
            !IsPlausibleCameraMatrix(attempt_camera_matrix, image_size))
        {
            return;
        }

        const ReprojectionStats attempt_stats = ComputeReprojectionStats(
            object_points,
            image_points,
            attempt_camera_matrix,
            attempt_dist_coeffs,
            attempt_rvec,
            attempt_tvec,
            nullptr);

        if (!std::isfinite(attempt_stats.rms))
        {
            return;
        }

        if (!best.ok || attempt_stats.rms < best.stats.rms)
        {
            best.scale = focal_scale;
            best.camera_matrix = attempt_camera_matrix;
            best.dist_coeffs = attempt_dist_coeffs;
            best.rvec = attempt_rvec;
            best.tvec = attempt_tvec;
            best.stats = attempt_stats;
            best.ok = true;
        }
    };

    FocalAttempt best;
    for (double focal_scale : focal_scales)
    {
        evaluate_scale(focal_scale, best);
    }

    if (best.ok)
    {
        const double min_refined_scale = std::max(kMinTargetlessFocalScale, best.scale - 0.15);
        const double max_refined_scale = std::min(kMaxTargetlessFocalScale, best.scale + 0.15);
        constexpr int kRefineSteps = 12;
        for (int i = 0; i <= kRefineSteps; ++i)
        {
            const double alpha = static_cast<double>(i) /
                                 static_cast<double>(kRefineSteps);
            const double focal_scale = min_refined_scale +
                alpha * (max_refined_scale - min_refined_scale);
            evaluate_scale(focal_scale, best);
        }
    }

    if (!best.ok)
    {
        std::cerr << "Targetless bounded focal search failed." << std::endl;
        return false;
    }

    camera_matrix = best.camera_matrix;
    dist_coeffs = best.dist_coeffs;
    rvec = best.rvec;
    tvec = best.tvec;
    stats = best.stats;

    std::cout << "Targetless bounded focal scale: " << best.scale
              << ", f=" << camera_matrix.at<double>(0, 0)
              << ", RMS=" << stats.rms << " px" << std::endl;

    return true;
}

bool SolvePnPRobust(const std::vector<Correspondence>& correspondences,
                    const cv::Mat& camera_matrix,
                    const cv::Mat& dist_coeffs,
                    double pnp_threshold_px,
                    double pnp_fallback_threshold_px,
                    cv::Mat& rvec,
                    cv::Mat& tvec,
                    std::vector<int>& final_inlier_indices,
                    ReprojectionStats& final_stats)
{
    std::vector<cv::Point3f> object_points;
    std::vector<cv::Point2f> rgb_points;
    SplitCorrespondences(correspondences, object_points, rgb_points);

    std::vector<int> inliers;
    bool ok = false;

    const auto run_ransac =
        [&](double reprojection_threshold, int method, int iterations) {
            std::vector<int> attempt_inliers;
            cv::Mat attempt_rvec;
            cv::Mat attempt_tvec;
            bool attempt_ok = false;

            try
            {
                attempt_ok = cv::solvePnPRansac(
                    object_points,
                    rgb_points,
                    camera_matrix,
                    dist_coeffs,
                    attempt_rvec,
                    attempt_tvec,
                    false,
                    iterations,
                    reprojection_threshold,
                    0.995,
                    attempt_inliers,
                    method);
            }
            catch (const cv::Exception& error)
            {
                std::cerr << "solvePnPRansac failed with OpenCV exception: "
                          << error.what() << std::endl;
                attempt_ok = false;
            }

            if (attempt_ok &&
                attempt_inliers.size() > inliers.size())
            {
                inliers = std::move(attempt_inliers);
                rvec = attempt_rvec;
                tvec = attempt_tvec;
                ok = true;
            }
        };

    run_ransac(pnp_threshold_px, cv::SOLVEPNP_AP3P, 3000);
    run_ransac(pnp_fallback_threshold_px, cv::SOLVEPNP_AP3P, 5000);
    run_ransac(1.5 * pnp_fallback_threshold_px, cv::SOLVEPNP_EPNP, 5000);

    std::cout << "Best PnP RANSAC inliers before refinement: "
              << inliers.size() << " / " << correspondences.size()
              << " using thresholds " << pnp_threshold_px
              << " / " << pnp_fallback_threshold_px << " px" << std::endl;

    if (!ok || static_cast<int>(inliers.size()) < kMinPnpInliers)
    {
        return false;
    }

    std::vector<cv::Point3f> inlier_object_points;
    std::vector<cv::Point2f> inlier_rgb_points;
    inlier_object_points.reserve(inliers.size());
    inlier_rgb_points.reserve(inliers.size());

    for (int index : inliers)
    {
        inlier_object_points.push_back(object_points[index]);
        inlier_rgb_points.push_back(rgb_points[index]);
    }

    try
    {
        if (!cv::solvePnP(
                inlier_object_points,
                inlier_rgb_points,
                camera_matrix,
                dist_coeffs,
                rvec,
                tvec,
                true,
                cv::SOLVEPNP_ITERATIVE))
        {
            return false;
        }

#if CV_VERSION_MAJOR >= 4
        cv::solvePnPRefineLM(
            inlier_object_points,
            inlier_rgb_points,
            camera_matrix,
            dist_coeffs,
            rvec,
            tvec);
#endif
    }
    catch (const cv::Exception& error)
    {
        std::cerr << "solvePnP refinement failed with OpenCV exception: "
                  << error.what() << std::endl;
        return false;
    }

    std::vector<double> errors;
    ReprojectionStats stats = ComputeReprojectionStats(
        object_points,
        rgb_points,
        camera_matrix,
        dist_coeffs,
        rvec,
        tvec,
        &errors);

    const double final_threshold = std::max(
        pnp_threshold_px,
        std::min(1.5 * pnp_fallback_threshold_px,
                 std::max(2.5 * stats.median, pnp_threshold_px)));
    final_inlier_indices.clear();

    for (std::size_t i = 0; i < errors.size(); ++i)
    {
        if (errors[i] <= final_threshold)
        {
            final_inlier_indices.push_back(static_cast<int>(i));
        }
    }

    if (static_cast<int>(final_inlier_indices.size()) < kMinPnpInliers)
    {
        final_inlier_indices = inliers;
    }

    inlier_object_points.clear();
    inlier_rgb_points.clear();

    for (int index : final_inlier_indices)
    {
        inlier_object_points.push_back(object_points[index]);
        inlier_rgb_points.push_back(rgb_points[index]);
    }

    try
    {
        if (!cv::solvePnP(
                inlier_object_points,
                inlier_rgb_points,
                camera_matrix,
                dist_coeffs,
                rvec,
                tvec,
                true,
                cv::SOLVEPNP_ITERATIVE))
        {
            return false;
        }

#if CV_VERSION_MAJOR >= 4
        cv::solvePnPRefineLM(
            inlier_object_points,
            inlier_rgb_points,
            camera_matrix,
            dist_coeffs,
            rvec,
            tvec);
#endif
    }
    catch (const cv::Exception& error)
    {
        std::cerr << "Final solvePnP refinement failed with OpenCV exception: "
                  << error.what() << std::endl;
        return false;
    }

    final_stats = ComputeReprojectionStats(
        inlier_object_points,
        inlier_rgb_points,
        camera_matrix,
        dist_coeffs,
        rvec,
        tvec,
        nullptr);

    return static_cast<int>(final_inlier_indices.size()) >= kMinPnpInliers;
}

bool SolveSelfCalibratedPnPRobust(
    const std::vector<Correspondence>& correspondences,
    const cv::Size& rgb_image_size,
    double pnp_threshold_px,
    double pnp_fallback_threshold_px,
    cv::Mat& camera_matrix,
    cv::Mat& dist_coeffs,
    cv::Mat& rvec,
    cv::Mat& tvec,
    std::vector<int>& final_inlier_indices,
    ReprojectionStats& final_stats,
    CalibrationTiming& timing)
{
    if (correspondences.size() < static_cast<std::size_t>(kMinSelfCalibrationInliers))
    {
        std::cerr << "Need at least " << kMinSelfCalibrationInliers
                  << " inlier-quality correspondences to estimate targetless intrinsics."
                  << std::endl;
        return false;
    }

    struct SeedAttempt
    {
        cv::Mat camera_matrix;
        cv::Mat dist_coeffs;
        cv::Mat rvec;
        cv::Mat tvec;
        std::vector<int> inlier_indices;
        ReprojectionStats stats;
    };

    const std::vector<double> focal_scales = {0.55, 0.75, 0.95, 1.20, 1.60};
    SeedAttempt best_seed;
    bool have_seed = false;

    for (double focal_scale : focal_scales)
    {
        cv::Mat seed_camera_matrix = MakeInitialCameraMatrix(rgb_image_size, focal_scale);
        cv::Mat seed_dist_coeffs = cv::Mat::zeros(1, 5, CV_64F);
        cv::Mat seed_rvec;
        cv::Mat seed_tvec;
        std::vector<int> seed_inlier_indices;
        ReprojectionStats seed_stats;

        std::cout << "Trying targetless focal seed scale "
                  << focal_scale << std::endl;

        const bool seed_ok = MeasureCalibrationStep(
            timing.extrinsic_estimation,
            [&]() {
                return SolvePnPRobust(
                    correspondences,
                    seed_camera_matrix,
                    seed_dist_coeffs,
                    pnp_threshold_px,
                    pnp_fallback_threshold_px,
                    seed_rvec,
                    seed_tvec,
                    seed_inlier_indices,
                    seed_stats);
            });
        if (!seed_ok)
        {
            continue;
        }

        if (seed_inlier_indices.size() <
            static_cast<std::size_t>(kMinSelfCalibrationInliers))
        {
            continue;
        }

        const bool better_seed =
            !have_seed ||
            seed_inlier_indices.size() > best_seed.inlier_indices.size() ||
            (seed_inlier_indices.size() == best_seed.inlier_indices.size() &&
             seed_stats.rms < best_seed.stats.rms);

        if (better_seed)
        {
            best_seed.camera_matrix = seed_camera_matrix;
            best_seed.dist_coeffs = seed_dist_coeffs;
            best_seed.rvec = seed_rvec;
            best_seed.tvec = seed_tvec;
            best_seed.inlier_indices = seed_inlier_indices;
            best_seed.stats = seed_stats;
            have_seed = true;
        }
    }

    if (!have_seed)
    {
        std::cerr << "Could not find a stable targetless PnP seed for intrinsic estimation."
                  << std::endl;
        return false;
    }

    std::vector<cv::Point3f> inlier_object_points;
    std::vector<cv::Point2f> inlier_rgb_points;
    inlier_object_points.reserve(best_seed.inlier_indices.size());
    inlier_rgb_points.reserve(best_seed.inlier_indices.size());

    for (int index : best_seed.inlier_indices)
    {
        inlier_object_points.push_back(correspondences[index].object_point);
        inlier_rgb_points.push_back(correspondences[index].rgb_point);
    }

    camera_matrix = best_seed.camera_matrix.clone();
    dist_coeffs = best_seed.dist_coeffs.clone();
    rvec = best_seed.rvec.clone();
    tvec = best_seed.tvec.clone();

    ReprojectionStats calibration_stats;
    const bool initial_intrinsics_ok = MeasureCalibrationStep(
        timing.intrinsic_estimation,
        [&]() {
            return RefineTargetlessIntrinsicsNoDistortion(
                inlier_object_points,
                inlier_rgb_points,
                rgb_image_size,
                camera_matrix,
                dist_coeffs,
                rvec,
                tvec,
                calibration_stats);
        });
    if (!initial_intrinsics_ok)
    {
        return false;
    }

    const bool final_extrinsics_ok = MeasureCalibrationStep(
        timing.extrinsic_estimation,
        [&]() {
            return SolvePnPRobust(
                correspondences,
                camera_matrix,
                dist_coeffs,
                pnp_threshold_px,
                pnp_fallback_threshold_px,
                rvec,
                tvec,
                final_inlier_indices,
                final_stats);
        });
    if (!final_extrinsics_ok)
    {
        return false;
    }

    if (final_inlier_indices.size() <
        static_cast<std::size_t>(kMinSelfCalibrationInliers))
    {
        std::cerr << "Targetless self-calibration kept only "
                  << final_inlier_indices.size() << " inliers; need at least "
                  << kMinSelfCalibrationInliers << "." << std::endl;
        return false;
    }

    inlier_object_points.clear();
    inlier_rgb_points.clear();
    inlier_object_points.reserve(final_inlier_indices.size());
    inlier_rgb_points.reserve(final_inlier_indices.size());

    for (int index : final_inlier_indices)
    {
        inlier_object_points.push_back(correspondences[index].object_point);
        inlier_rgb_points.push_back(correspondences[index].rgb_point);
    }

    const bool final_intrinsics_ok = MeasureCalibrationStep(
        timing.intrinsic_estimation,
        [&]() {
            return RefineTargetlessIntrinsicsNoDistortion(
                inlier_object_points,
                inlier_rgb_points,
                rgb_image_size,
                camera_matrix,
                dist_coeffs,
                rvec,
                tvec,
                final_stats);
        });
    if (!final_intrinsics_ok)
    {
        return false;
    }

    std::cout << "Targetless estimated RGB camera matrix:\n"
              << camera_matrix << std::endl;
    std::cout << "Targetless RGB distortion coefficients fixed to zero:\n"
              << dist_coeffs << std::endl;

    return true;
}

} // namespace

static bool EstimateTargetlessORBImpl(
    const cv::Mat& rgb_image_bgr,
    const cv::Mat& sensor_image,
    const cv::Mat& xyz_mm,
    bool estimate_rgb_intrinsics,
    const cv::Mat& rgb_camera_matrix,
    const cv::Mat& rgb_dist_coeffs,
    cv::Mat* rgb_camera_matrix_out,
    cv::Mat* rgb_dist_coeffs_out,
    cv::Mat& rvec_depth_to_rgb,
    cv::Mat& tvec_depth_to_rgb,
    std::vector<cv::DMatch>& good_matches_out,
    std::vector<cv::Point2f>& rgb_points_out,
    std::vector<cv::Point3f>& object_points_out)
{
    CalibrationTiming timing(estimate_rgb_intrinsics);

    good_matches_out.clear();
    rgb_points_out.clear();
    object_points_out.clear();

    if (rgb_image_bgr.empty())
    {
        std::cerr << "RGB image is empty." << std::endl;
        return false;
    }

    if (sensor_image.empty())
    {
        std::cerr << "Sensor image is empty." << std::endl;
        return false;
    }

    if (xyz_mm.empty() || xyz_mm.channels() != 3)
    {
        std::cerr << "XYZ matrix must be non-empty and have 3 channels." << std::endl;
        return false;
    }

    if (sensor_image.size() != xyz_mm.size())
    {
        std::cerr << "Sensor image and XYZ matrix must have the same size." << std::endl;
        return false;
    }

    cv::Mat camera_matrix = NormalizeCameraMatrix(rgb_camera_matrix);
    cv::Mat dist_coeffs = NormalizeDistCoeffs(rgb_dist_coeffs);
    if (estimate_rgb_intrinsics)
    {
        camera_matrix.release();
        dist_coeffs = cv::Mat::zeros(1, 5, CV_64F);
    }
    else if (camera_matrix.empty())
    {
        std::cerr << "RGB camera matrix must be a non-empty 3x3 matrix." << std::endl;
        return false;
    }

    cv::Mat xyz32;
    xyz_mm.convertTo(xyz32, CV_32FC3);

    const cv::Mat valid_xyz_mask = BuildValidXyzMask(xyz32);
    if (cv::countNonZero(valid_xyz_mask) < 100)
    {
        std::cerr << "XYZ matrix has too few valid depth samples." << std::endl;
        return false;
    }

    const cv::Mat rgb_features = PrepareFeatureImage(rgb_image_bgr, false);
    const cv::Mat sensor_features = PrepareFeatureImage(sensor_image, true);
    if (rgb_features.empty() || sensor_features.empty())
    {
        std::cerr << "Could not prepare feature images." << std::endl;
        return false;
    }

    double match_to_original_x = 1.0;
    double match_to_original_y = 1.0;
    const cv::Mat rgb_match_features = ResizeRgbForMatching(
        rgb_features,
        sensor_features.size(),
        match_to_original_x,
        match_to_original_y);

    std::cout << "RGB match image: " << rgb_match_features.cols << "x"
              << rgb_match_features.rows;
    if (rgb_match_features.size() != rgb_features.size())
    {
        std::cout << " from " << rgb_features.cols << "x" << rgb_features.rows;
    }
    std::cout << std::endl;

    const double rgb_match_scale =
        std::max(match_to_original_x, match_to_original_y);
    const double pnp_threshold_px =
        std::max(kPnpThresholdPx, 2.5 * rgb_match_scale);
    const double pnp_fallback_threshold_px =
        std::max(kPnpFallbackThresholdPx, 6.0 * rgb_match_scale);
    const double max_median_reprojection_px =
        std::max(kMaxMedianReprojectionPx, 3.0 * rgb_match_scale);
    const double max_rms_reprojection_px =
        std::max(kMaxRmsReprojectionPx, 7.0 * rgb_match_scale);

    std::cout << "Adaptive PnP thresholds: primary="
              << pnp_threshold_px << " px, fallback="
              << pnp_fallback_threshold_px << " px" << std::endl;

    cv::Ptr<cv::ORB> orb = cv::ORB::create(
        kOrbFeatures,
        1.2f,
        8,
        31,
        0,
        2,
        cv::ORB::HARRIS_SCORE,
        31,
        7);

    std::vector<cv::KeyPoint> keypoints_rgb_match;
    std::vector<cv::KeyPoint> keypoints_sensor;
    cv::Mat descriptors_rgb;
    cv::Mat descriptors_sensor;

    orb->detectAndCompute(rgb_match_features, cv::noArray(), keypoints_rgb_match, descriptors_rgb);
    orb->detectAndCompute(sensor_features, valid_xyz_mask, keypoints_sensor, descriptors_sensor);
    const std::vector<cv::KeyPoint> keypoints_rgb = ScaleKeypointsToOriginal(
        keypoints_rgb_match,
        match_to_original_x,
        match_to_original_y);

    std::cout << "ORB keypoints: sensor=" << keypoints_sensor.size()
              << ", rgb=" << keypoints_rgb_match.size() << std::endl;

    if (descriptors_rgb.empty() || descriptors_sensor.empty())
    {
        std::cerr << "Could not compute ORB descriptors." << std::endl;
        return false;
    }

    const cv::Mat sensor_line_mask = BuildLongLineSupportMask(sensor_features);
    const cv::Mat rgb_line_mask = BuildLongLineSupportMask(rgb_match_features);

    auto try_estimate_from_matches =
        [&](const std::string& label,
            std::vector<cv::DMatch> matches_in,
            const std::vector<cv::KeyPoint>& sensor_keypoints,
            const std::vector<cv::KeyPoint>& rgb_match_keypoints,
            const std::vector<cv::KeyPoint>& rgb_original_keypoints) {
            std::cout << label << " candidate matches: "
                      << matches_in.size() << std::endl;

            if (matches_in.size() < static_cast<std::size_t>(kMinSymmetricMatches))
            {
                return false;
            }

            matches_in = PreferLongLineSupportedMatches(
                matches_in,
                sensor_keypoints,
                rgb_match_keypoints,
                sensor_line_mask,
                rgb_line_mask);

            matches_in = FilterMatchesByEpipolarRansac(
                matches_in,
                sensor_keypoints,
                rgb_match_keypoints);

            std::cout << label << " matches after epipolar filtering: "
                      << matches_in.size() << std::endl;

            if (matches_in.size() < static_cast<std::size_t>(kMinSymmetricMatches))
            {
                return false;
            }

            std::vector<Correspondence> correspondences =
                BuildCorrespondences(
                    matches_in,
                    sensor_keypoints,
                    rgb_original_keypoints,
                    xyz32);

            std::cout << label << " stable 3D-2D correspondences: "
                      << correspondences.size() << std::endl;

            if (correspondences.size() < static_cast<std::size_t>(kMinCorrespondences))
            {
                return false;
            }

            correspondences =
                SpatiallyBalanceCorrespondences(correspondences, sensor_image.size());

            std::cout << label << " spatially balanced correspondences: "
                      << correspondences.size() << std::endl;

            if (correspondences.size() < static_cast<std::size_t>(kMinCorrespondences) ||
                !HasUsefulSpatialCoverage(correspondences, sensor_image.size()))
            {
                return false;
            }

            std::vector<int> final_inlier_indices;
            ReprojectionStats stats;

            cv::Mat attempt_camera_matrix = camera_matrix.clone();
            cv::Mat attempt_dist_coeffs = dist_coeffs.clone();

            bool ok = false;
            if (estimate_rgb_intrinsics)
            {
                ok = SolveSelfCalibratedPnPRobust(
                    correspondences,
                    rgb_image_bgr.size(),
                    pnp_threshold_px,
                    pnp_fallback_threshold_px,
                    attempt_camera_matrix,
                    attempt_dist_coeffs,
                    rvec_depth_to_rgb,
                    tvec_depth_to_rgb,
                    final_inlier_indices,
                    stats,
                    timing);
            }
            else
            {
                ok = MeasureCalibrationStep(
                    timing.extrinsic_estimation,
                    [&]() {
                        return SolvePnPRobust(
                            correspondences,
                            attempt_camera_matrix,
                            attempt_dist_coeffs,
                            pnp_threshold_px,
                            pnp_fallback_threshold_px,
                            rvec_depth_to_rgb,
                            tvec_depth_to_rgb,
                            final_inlier_indices,
                            stats);
                    });
            }

            if (!ok)
            {
                std::cerr << label << " robust solvePnPRansac failed." << std::endl;
                return false;
            }

            std::cout << label << " final PnP inliers: "
                      << final_inlier_indices.size() << " / "
                      << correspondences.size() << std::endl;
            std::cout << label << " final reprojection error: median="
                      << stats.median << " px, rms="
                      << stats.rms << " px, max="
                      << stats.max << " px" << std::endl;

            const double allowed_median_reprojection_px = estimate_rgb_intrinsics
                ? std::max(max_median_reprojection_px, 0.75 * max_rms_reprojection_px)
                : max_median_reprojection_px;

            if (stats.median > allowed_median_reprojection_px ||
                stats.rms > max_rms_reprojection_px)
            {
                std::cerr << label
                          << " rejected because reprojection error is too high."
                          << std::endl;
                std::cerr << "Allowed reprojection error: median <= "
                          << allowed_median_reprojection_px << " px, rms <= "
                          << max_rms_reprojection_px << " px" << std::endl;
                return false;
            }

            if (rgb_camera_matrix_out != nullptr)
            {
                *rgb_camera_matrix_out = attempt_camera_matrix.clone();
            }
            if (rgb_dist_coeffs_out != nullptr)
            {
                *rgb_dist_coeffs_out = attempt_dist_coeffs.clone();
            }

            good_matches_out.clear();
            rgb_points_out.clear();
            object_points_out.clear();
            good_matches_out.reserve(final_inlier_indices.size());
            rgb_points_out.reserve(final_inlier_indices.size());
            object_points_out.reserve(final_inlier_indices.size());

            for (int index : final_inlier_indices)
            {
                const Correspondence& correspondence = correspondences[index];
                good_matches_out.push_back(correspondence.match);
                rgb_points_out.push_back(correspondence.rgb_point);
                object_points_out.push_back(correspondence.object_point);
            }

            return true;
        };

    const std::vector<cv::DMatch> orb_strict_matches = SymmetricRatioMatches(
        descriptors_sensor,
        descriptors_rgb,
        kRatioThreshold,
        cv::NORM_HAMMING);
    std::cout << "Symmetric ratio ORB matches: "
              << orb_strict_matches.size() << std::endl;

    if (try_estimate_from_matches(
            "ORB strict",
            orb_strict_matches,
            keypoints_sensor,
            keypoints_rgb_match,
            keypoints_rgb))
    {
        return true;
    }

    const std::vector<cv::DMatch> orb_relaxed_matches = SymmetricRatioMatches(
        descriptors_sensor,
        descriptors_rgb,
        kRelaxedRatioThreshold,
        cv::NORM_HAMMING);
    std::cout << "Relaxed symmetric ORB matches: "
              << orb_relaxed_matches.size() << std::endl;

    if (try_estimate_from_matches(
            "ORB relaxed",
            orb_relaxed_matches,
            keypoints_sensor,
            keypoints_rgb_match,
            keypoints_rgb))
    {
        return true;
    }

    const std::vector<cv::DMatch> orb_mutual_matches = MutualBestMatches(
        descriptors_sensor,
        descriptors_rgb,
        cv::NORM_HAMMING,
        kFallbackMatchLimit);
    std::cout << "Mutual-nearest ORB matches: "
              << orb_mutual_matches.size() << std::endl;

    if (try_estimate_from_matches(
            "ORB mutual",
            orb_mutual_matches,
            keypoints_sensor,
            keypoints_rgb_match,
            keypoints_rgb))
    {
        return true;
    }

    cv::Ptr<cv::SIFT> sift = cv::SIFT::create(kOrbFeatures);
    std::vector<cv::KeyPoint> sift_keypoints_rgb_match;
    std::vector<cv::KeyPoint> sift_keypoints_sensor;
    cv::Mat sift_descriptors_rgb;
    cv::Mat sift_descriptors_sensor;

    sift->detectAndCompute(
        rgb_match_features,
        cv::noArray(),
        sift_keypoints_rgb_match,
        sift_descriptors_rgb);
    sift->detectAndCompute(
        sensor_features,
        valid_xyz_mask,
        sift_keypoints_sensor,
        sift_descriptors_sensor);

    const std::vector<cv::KeyPoint> sift_keypoints_rgb =
        ScaleKeypointsToOriginal(
            sift_keypoints_rgb_match,
            match_to_original_x,
            match_to_original_y);

    std::cout << "SIFT keypoints: sensor=" << sift_keypoints_sensor.size()
              << ", rgb=" << sift_keypoints_rgb_match.size() << std::endl;

    if (!sift_descriptors_rgb.empty() && !sift_descriptors_sensor.empty())
    {
        const std::vector<cv::DMatch> sift_strict_matches = SymmetricRatioMatches(
            sift_descriptors_sensor,
            sift_descriptors_rgb,
            0.78f,
            cv::NORM_L2);
        std::cout << "Symmetric ratio SIFT matches: "
                  << sift_strict_matches.size() << std::endl;

        if (try_estimate_from_matches(
                "SIFT strict",
                sift_strict_matches,
                sift_keypoints_sensor,
                sift_keypoints_rgb_match,
                sift_keypoints_rgb))
        {
            return true;
        }

        const std::vector<cv::DMatch> sift_relaxed_matches = SymmetricRatioMatches(
            sift_descriptors_sensor,
            sift_descriptors_rgb,
            0.90f,
            cv::NORM_L2);
        std::cout << "Relaxed symmetric SIFT matches: "
                  << sift_relaxed_matches.size() << std::endl;

        if (try_estimate_from_matches(
                "SIFT relaxed",
                sift_relaxed_matches,
                sift_keypoints_sensor,
                sift_keypoints_rgb_match,
                sift_keypoints_rgb))
        {
            return true;
        }

        const std::vector<cv::DMatch> sift_mutual_matches = MutualBestMatches(
            sift_descriptors_sensor,
            sift_descriptors_rgb,
            cv::NORM_L2,
            kFallbackMatchLimit);
        std::cout << "Mutual-nearest SIFT matches: "
                  << sift_mutual_matches.size() << std::endl;

        if (try_estimate_from_matches(
                "SIFT mutual",
                sift_mutual_matches,
                sift_keypoints_sensor,
                sift_keypoints_rgb_match,
                sift_keypoints_rgb))
        {
            return true;
        }
    }

    std::cerr << "Targetless matching found no geometrically valid calibration." << std::endl;
    return false;
}

bool EstimateTargetlessExtrinsicsORB(
    const cv::Mat& rgb_image_bgr,
    const cv::Mat& sensor_image,
    const cv::Mat& xyz_mm,
    const cv::Mat& rgb_camera_matrix,
    const cv::Mat& rgb_dist_coeffs,
    cv::Mat& rvec_depth_to_rgb,
    cv::Mat& tvec_depth_to_rgb,
    std::vector<cv::DMatch>& good_matches_out,
    std::vector<cv::Point2f>& rgb_points_out,
    std::vector<cv::Point3f>& object_points_out)
{
    cv::Mat solved_camera_matrix;
    cv::Mat solved_dist_coeffs;
    return EstimateTargetlessORBImpl(
        rgb_image_bgr,
        sensor_image,
        xyz_mm,
        false,
        rgb_camera_matrix,
        rgb_dist_coeffs,
        &solved_camera_matrix,
        &solved_dist_coeffs,
        rvec_depth_to_rgb,
        tvec_depth_to_rgb,
        good_matches_out,
        rgb_points_out,
        object_points_out);
}

bool EstimateTargetlessIntrinsicsAndExtrinsicsORB(
    const cv::Mat& rgb_image_bgr,
    const cv::Mat& sensor_image,
    const cv::Mat& xyz_mm,
    cv::Mat& rgb_camera_matrix,
    cv::Mat& rgb_dist_coeffs,
    cv::Mat& rvec_depth_to_rgb,
    cv::Mat& tvec_depth_to_rgb,
    std::vector<cv::DMatch>& good_matches_out,
    std::vector<cv::Point2f>& rgb_points_out,
    std::vector<cv::Point3f>& object_points_out)
{
    rgb_camera_matrix.release();
    rgb_dist_coeffs.release();

    return EstimateTargetlessORBImpl(
        rgb_image_bgr,
        sensor_image,
        xyz_mm,
        true,
        cv::Mat(),
        cv::Mat(),
        &rgb_camera_matrix,
        &rgb_dist_coeffs,
        rvec_depth_to_rgb,
        tvec_depth_to_rgb,
        good_matches_out,
        rgb_points_out,
        object_points_out);
}
