#include <iostream>
#include <sstream>
#include <filesystem>
#include <algorithm>
#include <cmath>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/calib3d/calib3d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/core.hpp>

namespace fs = std::filesystem;

struct BoardSpec
{
    cv::Size size = {4, 5};
    float spacing = 50.0f;
};

struct ColoredPoint
{
    float x_mm = 0.0f;
    float y_mm = 0.0f;
    float z_mm = 0.0f;
    std::uint8_t r = 0;
    std::uint8_t g = 0;
    std::uint8_t b = 0;
};

struct Options
{
    std::string image_path;
    std::string intrinsics_path = "out_camera_data.xml";
    std::string intrinsics_section;
    std::string xyz_path;
    std::string depth_path;
    std::string depth_intrinsics_path = "out_ir_camera_data.xml";
    std::string extrinsics_path = "captures/depth_to_rgb_04_direct.xml";
    std::string rgb_board_extrinsics_path;
    std::string depth_board_extrinsics_path;
    fs::path save_depth_to_rgb_path;
    fs::path extrinsics_output_path;
    fs::path colored_ply_path;
    std::string bayer_pattern;
    cv::Scalar white_balance = cv::Scalar(1.0, 1.0, 1.0);
    float visibility_tolerance_mm = 10.0f;
    int visibility_radius_px = 10;
    bool white_balance_set = false;
    bool extrinsics_path_set = false;
    bool visibility_filter = true;
};

struct PlyProperty
{
    std::string type;
    std::string name;
    std::size_t offset = 0;
    std::size_t size = 0;
};

cv::Mat NormalizeCameraMatrix(const cv::Mat& camera_matrix)
{
    if (camera_matrix.empty() || camera_matrix.rows != 3 || camera_matrix.cols != 3)
    {
        throw std::runtime_error("Invalid camera matrix");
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

cv::Mat NormalizeImageTo8U(const cv::Mat& image)
{
    if (image.empty())
    {
        return image;
    }

    if (image.depth() == CV_8U)
    {
        return image.clone();
    }

    cv::Mat one_channel = image.reshape(1);
    double min_value = 0.0;
    double max_value = 0.0;
    cv::minMaxIdx(one_channel, &min_value, &max_value);

    if (max_value <= min_value)
    {
        return cv::Mat::zeros(image.size(), CV_MAKETYPE(CV_8U, image.channels()));
    }

    cv::Mat normalized;
    image.convertTo(normalized,
                    CV_MAKETYPE(CV_8U, image.channels()),
                    255.0 / (max_value - min_value),
                    -255.0 * min_value / (max_value - min_value));
    return normalized;
}

std::string ToLower(std::string value)
{
    for (char& ch : value)
    {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }

    return value;
}

int BayerPatternToOpenCvCode(const std::string& pattern)
{
    const std::string normalized = ToLower(pattern);

    if (normalized == "rggb" || normalized == "rg")
    {
        return cv::COLOR_BayerRG2BGR;
    }

    if (normalized == "bggr" || normalized == "bg")
    {
        return cv::COLOR_BayerBG2BGR;
    }

    if (normalized == "grbg" || normalized == "gr")
    {
        return cv::COLOR_BayerGR2BGR;
    }

    if (normalized == "gbrg" || normalized == "gb")
    {
        return cv::COLOR_BayerGB2BGR;
    }

    throw std::runtime_error(
        "Unsupported Bayer pattern '" + pattern +
        "'. Use RGGB, BGGR, GRBG, or GBRG."
    );
}

cv::Mat ApplyWhiteBalance(const cv::Mat& bgr_image,
                          const cv::Scalar& white_balance)
{
    cv::Mat balanced_float;
    bgr_image.convertTo(balanced_float, CV_32FC3);
    cv::multiply(balanced_float, white_balance, balanced_float);

    cv::Mat balanced;
    balanced_float.convertTo(balanced, CV_8UC3);
    return balanced;
}

cv::Mat LoadRgbImageForColor(const std::string& path,
                             const std::string& bayer_pattern,
                             const cv::Scalar& white_balance,
                             bool white_balance_set)
{
    cv::Mat raw = cv::imread(path, cv::IMREAD_UNCHANGED);
    if (raw.empty())
    {
        return raw;
    }

    cv::Mat color_source = raw;

    if (!bayer_pattern.empty())
    {
        if (raw.channels() != 1)
        {
            throw std::runtime_error("Bayer demosaicing expects a single-channel raw image");
        }

        cv::Mat demosaiced;
        cv::demosaicing(raw, demosaiced, BayerPatternToOpenCvCode(bayer_pattern));
        color_source = demosaiced;
    }

    cv::Mat image8 = NormalizeImageTo8U(color_source);
    cv::Mat bgr;

    if (image8.channels() == 1)
    {
        cv::cvtColor(image8, bgr, cv::COLOR_GRAY2BGR);
    }
    else if (image8.channels() == 3)
    {
        bgr = image8;
    }
    else if (image8.channels() == 4)
    {
        cv::cvtColor(image8, bgr, cv::COLOR_BGRA2BGR);
    }
    else
    {
        throw std::runtime_error("Unsupported RGB image channel count");
    }

    if (white_balance_set)
    {
        bgr = ApplyWhiteBalance(bgr, white_balance);
    }

    return bgr;
}

cv::Mat NormalizeVector3(const cv::Mat& vector)
{
    if (vector.empty())
    {
        throw std::runtime_error("Expected a 3-value vector, got empty matrix");
    }

    cv::Mat one_channel = vector;
    if (one_channel.channels() != 1)
    {
        one_channel = one_channel.reshape(1);
    }

    if (one_channel.total() != 3)
    {
        throw std::runtime_error("Expected a 3-value vector");
    }

    cv::Mat reshaped = one_channel.reshape(1, 3);
    cv::Mat normalized;
    reshaped.convertTo(normalized, CV_64F);
    return normalized;
}

cv::Mat NormalizeRotationMatrix(const cv::Mat& rotation_matrix)
{
    if (rotation_matrix.empty() ||
        rotation_matrix.rows != 3 ||
        rotation_matrix.cols != 3)
    {
        throw std::runtime_error("Expected a 3x3 rotation matrix");
    }

    cv::Mat normalized;
    rotation_matrix.convertTo(normalized, CV_64F);
    return normalized;
}

bool TryReadIntrinsicsNode(const cv::FileNode& root,
                           cv::Mat& camera_matrix,
                           cv::Mat& dist_coeffs)
{
    root["camera_matrix"] >> camera_matrix;
    if (camera_matrix.empty())
    {
        root["cameraMatrix"] >> camera_matrix;
    }
    if (camera_matrix.empty())
    {
        root["K"] >> camera_matrix;
    }
    if (camera_matrix.empty())
    {
        root["rgb_camera_matrix"] >> camera_matrix;
    }

    root["dist_coeffs"] >> dist_coeffs;
    if (dist_coeffs.empty())
    {
        root["distCoeffs"] >> dist_coeffs;
    }
    if (dist_coeffs.empty())
    {
        root["distortion_coefficients"] >> dist_coeffs;
    }
    if (dist_coeffs.empty())
    {
        root["rgb_distortion_coefficients"] >> dist_coeffs;
    }
    if (dist_coeffs.empty())
    {
        root["D"] >> dist_coeffs;
    }

    return !camera_matrix.empty();
}

bool LoadIntrinsicsFile(const std::string& path,
                        const std::string& section,
                        cv::Mat& camera_matrix,
                        cv::Mat& dist_coeffs)
{
    cv::FileStorage fs(path, cv::FileStorage::READ);
    if (!fs.isOpened())
    {
        return false;
    }

    cv::FileNode root = section.empty() ? fs.root() : fs[section];
    if (root.empty())
    {
        return false;
    }

    if (!TryReadIntrinsicsNode(root, camera_matrix, dist_coeffs))
    {
        return false;
    }

    camera_matrix = NormalizeCameraMatrix(camera_matrix);
    dist_coeffs = NormalizeDistCoeffs(dist_coeffs);

    return true;
}

bool LoadBoardSpec(const std::string& path, BoardSpec& board_spec)
{
    cv::FileStorage fs(path, cv::FileStorage::READ);
    if (!fs.isOpened())
    {
        return false;
    }

    int board_width = 0;
    int board_height = 0;
    float square_size = 0.0f;

    fs["board_width"] >> board_width;
    fs["board_height"] >> board_height;
    fs["square_size"] >> square_size;

    if (board_width <= 0 || board_height <= 0 || square_size <= 0.0f)
    {
        return false;
    }

    board_spec.size = cv::Size(board_width, board_height);
    board_spec.spacing = square_size;

    return true;
}

void GenerateCircleGridObjectPoints(const BoardSpec& board_spec,
                                    bool asymmetric,
                                    std::vector<cv::Point3f>& object_points)
{
    object_points.clear();
    object_points.reserve(board_spec.size.area());

    for (int row = 0; row < board_spec.size.height; ++row)
    {
        for (int col = 0; col < board_spec.size.width; ++col)
        {
            float x;

            if (asymmetric)
            {
                x = static_cast<float>((2 * col + row % 2) * board_spec.spacing);
            }
            else
            {
                x = static_cast<float>(col * board_spec.spacing);
            }

            float y = static_cast<float>(row * board_spec.spacing);

            object_points.emplace_back(x, y, 0.0f);
        }
    }
}

bool DetectCircleGrid(const cv::Mat& image,
                      const BoardSpec& board_spec,
                      bool asymmetric,
                      std::vector<cv::Point2f>& image_points)
{
    cv::Mat gray;

    if (image.channels() == 1)
    {
        gray = image;
    }
    else
    {
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    }

    int flags = asymmetric
        ? cv::CALIB_CB_ASYMMETRIC_GRID
        : cv::CALIB_CB_SYMMETRIC_GRID;

    if (cv::findCirclesGrid(gray, board_spec.size, image_points, flags))
    {
        return true;
    }

    cv::Mat inverted = 255 - gray;

    return cv::findCirclesGrid(inverted, board_spec.size, image_points, flags);
}

bool AutoDetectCircleGrid(const cv::Mat& image,
                          const BoardSpec& board_spec,
                          std::vector<cv::Point2f>& image_points,
                          bool& asymmetric)
{
    if (DetectCircleGrid(image, board_spec, false, image_points))
    {
        asymmetric = false;
        return true;
    }

    if (DetectCircleGrid(image, board_spec, true, image_points))
    {
        asymmetric = true;
        return true;
    }

    return false;
}

fs::path DefaultExtrinsicsPath(const std::string& image_path)
{
    fs::path input_path(image_path);
    fs::path parent = input_path.has_parent_path()
        ? input_path.parent_path()
        : fs::path(".");

    return parent / (input_path.stem().string() + "_extrinsics.xml");
}

fs::path DefaultColoredPointCloudPath(const std::string& image_path)
{
    fs::path input_path(image_path);
    fs::path parent = input_path.has_parent_path()
        ? input_path.parent_path()
        : fs::path(".");

    return parent / (input_path.stem().string() + "_colored_points.ply");
}

std::string NormalizeCaptureId(const std::string& capture_id)
{
    if (capture_id.empty())
    {
        return capture_id;
    }

    const bool numeric =
        capture_id.find_first_not_of("0123456789") == std::string::npos;

    if (numeric && capture_id.size() < 2)
    {
        return std::string(2 - capture_id.size(), '0') + capture_id;
    }

    return capture_id;
}

void ApplyCapturePaths(Options& options, const std::string& capture_id)
{
    const std::string id = NormalizeCaptureId(capture_id);

    options.image_path = "captures/rgb_" + id + ".png";
    options.depth_path = "captures/depth_" + id + ".tiff";
    options.intrinsics_path = "kinect_rgb_intrinsics.xml";
    options.depth_intrinsics_path = "kinect_ir_intrinsics.xml";
    options.extrinsics_path = "captures/targetless_depth_to_rgb_" + id + ".xml";
    options.extrinsics_path_set = true;
    options.colored_ply_path = fs::path("captures") / ("rgb_" + id + "_colored.ply");
}

std::size_t PlyPropertyTypeSize(const std::string& type)
{
    if (type == "char" || type == "uchar" ||
        type == "int8" || type == "uint8")
    {
        return 1;
    }

    if (type == "short" || type == "ushort" ||
        type == "int16" || type == "uint16")
    {
        return 2;
    }

    if (type == "int" || type == "uint" ||
        type == "float" || type == "float32" ||
        type == "int32" || type == "uint32")
    {
        return 4;
    }

    if (type == "double" || type == "float64")
    {
        return 8;
    }

    return 0;
}

bool TryReadIntAfterLabel(const std::string& line,
                          const std::string& label,
                          int& value)
{
    std::size_t pos = line.find(label);
    if (pos == std::string::npos)
    {
        return false;
    }

    pos += label.size();
    char* end = nullptr;
    const long parsed = std::strtol(line.c_str() + pos, &end, 10);
    if (end == line.c_str() + pos || parsed <= 0)
    {
        return false;
    }

    value = static_cast<int>(parsed);
    return true;
}

float ReadPlyScalarAsFloat(const unsigned char* record,
                           const PlyProperty& property)
{
    const unsigned char* ptr = record + property.offset;

    if (property.type == "float" || property.type == "float32")
    {
        float value = 0.0f;
        std::memcpy(&value, ptr, sizeof(value));
        return value;
    }

    if (property.type == "double" || property.type == "float64")
    {
        double value = 0.0;
        std::memcpy(&value, ptr, sizeof(value));
        return static_cast<float>(value);
    }

    if (property.type == "uchar" || property.type == "uint8")
    {
        return static_cast<float>(*ptr);
    }

    if (property.type == "char" || property.type == "int8")
    {
        std::int8_t value = 0;
        std::memcpy(&value, ptr, sizeof(value));
        return static_cast<float>(value);
    }

    if (property.type == "ushort" || property.type == "uint16")
    {
        std::uint16_t value = 0;
        std::memcpy(&value, ptr, sizeof(value));
        return static_cast<float>(value);
    }

    if (property.type == "short" || property.type == "int16")
    {
        std::int16_t value = 0;
        std::memcpy(&value, ptr, sizeof(value));
        return static_cast<float>(value);
    }

    if (property.type == "uint" || property.type == "uint32")
    {
        std::uint32_t value = 0;
        std::memcpy(&value, ptr, sizeof(value));
        return static_cast<float>(value);
    }

    if (property.type == "int" || property.type == "int32")
    {
        std::int32_t value = 0;
        std::memcpy(&value, ptr, sizeof(value));
        return static_cast<float>(value);
    }

    return 0.0f;
}

float ReadPlyScalarAsFloat(const std::vector<unsigned char>& record,
                           const PlyProperty& property)
{
    return ReadPlyScalarAsFloat(record.data(), property);
}

const PlyProperty* FindPlyProperty(const std::vector<PlyProperty>& properties,
                                   const std::string& name)
{
    for (const PlyProperty& property : properties)
    {
        if (property.name == name)
        {
            return &property;
        }
    }

    return nullptr;
}

cv::Mat LoadOrderedBinaryPlyXyzMat(const std::string& path)
{
    std::ifstream input(path, std::ios::binary);
    if (!input)
    {
        return cv::Mat();
    }

    std::string line;
    if (!std::getline(input, line) || line != "ply")
    {
        return cv::Mat();
    }

    bool binary_little_endian = false;
    bool saw_end_header = false;
    bool in_vertex_element = false;
    bool in_camera_element = false;
    int width = 0;
    int height = 0;
    std::size_t vertex_count = 0;
    std::size_t vertex_stride = 0;
    std::size_t camera_count = 0;
    std::size_t camera_stride = 0;
    std::vector<PlyProperty> vertex_properties;
    std::vector<PlyProperty> camera_properties;

    while (std::getline(input, line))
    {
        if (!line.empty() && line.back() == '\r')
        {
            line.pop_back();
        }

        if (line == "end_header")
        {
            saw_end_header = true;
            break;
        }

        if (line.rfind("format ", 0) == 0)
        {
            binary_little_endian = line.find("binary_little_endian") != std::string::npos;
            continue;
        }

        if (line.rfind("obj_info ", 0) == 0)
        {
            TryReadIntAfterLabel(line, "Width = ", width);
            TryReadIntAfterLabel(line, "Height = ", height);
            continue;
        }

        if (line.rfind("element ", 0) == 0)
        {
            std::istringstream stream(line);
            std::string element_keyword;
            std::string element_name;
            std::size_t element_count = 0;
            stream >> element_keyword >> element_name >> element_count;

            in_vertex_element = element_name == "vertex";
            in_camera_element = element_name == "camera";
            if (in_vertex_element)
            {
                vertex_count = element_count;
            }
            if (in_camera_element)
            {
                camera_count = element_count;
            }
            continue;
        }

        if ((in_vertex_element || in_camera_element) && line.rfind("property ", 0) == 0)
        {
            std::istringstream stream(line);
            std::string property_keyword;
            PlyProperty property;
            stream >> property_keyword >> property.type >> property.name;
            property.size = PlyPropertyTypeSize(property.type);

            if (property.size == 0)
            {
                return cv::Mat();
            }

            if (in_vertex_element)
            {
                property.offset = vertex_stride;
                vertex_stride += property.size;
                vertex_properties.push_back(property);
            }
            else
            {
                property.offset = camera_stride;
                camera_stride += property.size;
                camera_properties.push_back(property);
            }
        }
    }

    if (!saw_end_header || !binary_little_endian ||
        vertex_count == 0 || vertex_stride == 0)
    {
        return cv::Mat();
    }

    std::vector<unsigned char> vertex_data(vertex_count * vertex_stride);
    if (!input.read(reinterpret_cast<char*>(vertex_data.data()),
                    static_cast<std::streamsize>(vertex_data.size())))
    {
        return cv::Mat();
    }

    if ((width <= 0 || height <= 0) && camera_count > 0 && camera_stride > 0)
    {
        std::vector<unsigned char> camera_record(camera_stride);
        if (input.read(reinterpret_cast<char*>(camera_record.data()),
                       static_cast<std::streamsize>(camera_record.size())))
        {
            const PlyProperty* viewport_x = FindPlyProperty(camera_properties, "viewportx");
            const PlyProperty* viewport_y = FindPlyProperty(camera_properties, "viewporty");
            if (viewport_x != nullptr && viewport_y != nullptr)
            {
                width = static_cast<int>(
                    std::lround(ReadPlyScalarAsFloat(camera_record, *viewport_x)));
                height = static_cast<int>(
                    std::lround(ReadPlyScalarAsFloat(camera_record, *viewport_y)));
            }
        }
    }

    const PlyProperty* x_property = FindPlyProperty(vertex_properties, "x");
    const PlyProperty* y_property = FindPlyProperty(vertex_properties, "y");
    const PlyProperty* z_property = FindPlyProperty(vertex_properties, "z");

    if (x_property == nullptr || y_property == nullptr || z_property == nullptr)
    {
        return cv::Mat();
    }

    if (width <= 0 || height <= 0)
    {
        if (vertex_count > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        {
            return cv::Mat();
        }

        width = static_cast<int>(vertex_count);
        height = 1;
    }

    if (static_cast<std::size_t>(width) * static_cast<std::size_t>(height) != vertex_count)
    {
        return cv::Mat();
    }

    cv::Mat xyz_mm(height, width, CV_32FC3);

    for (int row = 0; row < height; ++row)
    {
        for (int col = 0; col < width; ++col)
        {
            const std::size_t record_offset =
                (static_cast<std::size_t>(row) * static_cast<std::size_t>(width) +
                 static_cast<std::size_t>(col)) * vertex_stride;
            const unsigned char* record = vertex_data.data() + record_offset;

            xyz_mm.at<cv::Vec3f>(row, col) = cv::Vec3f(
                ReadPlyScalarAsFloat(record, *x_property),
                ReadPlyScalarAsFloat(record, *y_property),
                ReadPlyScalarAsFloat(record, *z_property)
            );
        }
    }

    return xyz_mm;
}

cv::Mat LoadXyzMat(const std::string& path)
{
    const fs::path input_path(path);
    const std::string extension = input_path.extension().string();
    if (extension == ".ply" || extension == ".PLY")
    {
        return LoadOrderedBinaryPlyXyzMat(path);
    }

    cv::Mat xyz_mm = cv::imread(path, cv::IMREAD_UNCHANGED);

    if (!xyz_mm.empty())
    {
        return xyz_mm;
    }

    cv::FileStorage fs(path, cv::FileStorage::READ);
    if (!fs.isOpened())
    {
        return cv::Mat();
    }

    const char* keys[] = {
        "xyz_mm",
        "xyz",
        "XYZ",
        "points",
        "point_cloud"
    };

    for (const char* key : keys)
    {
        fs[key] >> xyz_mm;

        if (!xyz_mm.empty())
        {
            return xyz_mm;
        }
    }

    return cv::Mat();
}

cv::Mat DepthToXyzMm(const cv::Mat& depth_mm,
                     const cv::Mat& depth_camera_matrix)
{
    if (depth_mm.empty() || depth_mm.channels() != 1)
    {
        throw std::runtime_error("Depth image must be a non-empty single-channel image");
    }

    cv::Mat k_depth = NormalizeCameraMatrix(depth_camera_matrix);
    const double fx = k_depth.at<double>(0, 0);
    const double fy = k_depth.at<double>(1, 1);
    const double cx = k_depth.at<double>(0, 2);
    const double cy = k_depth.at<double>(1, 2);

    if (fx == 0.0 || fy == 0.0)
    {
        throw std::runtime_error("Depth camera matrix has zero focal length");
    }

    cv::Mat depth_32f;
    depth_mm.convertTo(depth_32f, CV_32F);

    cv::Mat xyz_mm(depth_32f.rows, depth_32f.cols, CV_32FC3);
    for (int row = 0; row < depth_32f.rows; ++row)
    {
        for (int col = 0; col < depth_32f.cols; ++col)
        {
            const float z = depth_32f.at<float>(row, col);
            cv::Vec3f& xyz = xyz_mm.at<cv::Vec3f>(row, col);

            if (!std::isfinite(z) || z <= 0.0f)
            {
                xyz = cv::Vec3f(0.0f, 0.0f, 0.0f);
                continue;
            }

            const float x = static_cast<float>((static_cast<double>(col) - cx) * z / fx);
            const float y = static_cast<float>((static_cast<double>(row) - cy) * z / fy);
            xyz = cv::Vec3f(x, y, z);
        }
    }

    return xyz_mm;
}

bool LoadDepthToRgbExtrinsics(const std::string& path,
                              cv::Mat& rvec_depth_to_rgb,
                              cv::Mat& tvec_depth_to_rgb)
{
    cv::FileStorage fs(path, cv::FileStorage::READ);
    if (!fs.isOpened())
    {
        return false;
    }

    cv::Mat rotation_matrix;
    fs["rvec_depth_to_rgb"] >> rvec_depth_to_rgb;
    if (rvec_depth_to_rgb.empty())
    {
        fs["rvec_ir_to_rgb"] >> rvec_depth_to_rgb;
    }
    if (rvec_depth_to_rgb.empty())
    {
        fs["rvec"] >> rvec_depth_to_rgb;
    }
    if (rvec_depth_to_rgb.empty())
    {
        fs["R_ir_to_rgb"] >> rotation_matrix;
        if (!rotation_matrix.empty())
        {
            cv::Rodrigues(rotation_matrix, rvec_depth_to_rgb);
        }
    }
    if (rvec_depth_to_rgb.empty())
    {
        fs["rotation_matrix_depth_to_rgb"] >> rotation_matrix;
        if (!rotation_matrix.empty())
        {
            cv::Rodrigues(rotation_matrix, rvec_depth_to_rgb);
        }
    }

    fs["translation_vector_depth_to_rgb"] >> tvec_depth_to_rgb;
    if (tvec_depth_to_rgb.empty())
    {
        fs["T_ir_to_rgb"] >> tvec_depth_to_rgb;
    }
    if (tvec_depth_to_rgb.empty())
    {
        fs["translation_vector"] >> tvec_depth_to_rgb;
    }
    if (tvec_depth_to_rgb.empty())
    {
        fs["tvec"] >> tvec_depth_to_rgb;
    }

    if (rvec_depth_to_rgb.empty() || tvec_depth_to_rgb.empty())
    {
        return false;
    }

    try
    {
        rvec_depth_to_rgb = NormalizeVector3(rvec_depth_to_rgb);
        tvec_depth_to_rgb = NormalizeVector3(tvec_depth_to_rgb);
    }
    catch (const std::exception&)
    {
        return false;
    }

    std::string units;
    fs["units"] >> units;
    if (units == "meters" || (units.empty() && cv::norm(tvec_depth_to_rgb) < 10.0))
    {
        tvec_depth_to_rgb *= 1000.0;
    }

    return true;
}

bool LoadBoardPoseExtrinsics(const std::string& path,
                             cv::Mat& rotation_board_to_camera,
                             cv::Mat& translation_board_to_camera)
{
    cv::FileStorage fs(path, cv::FileStorage::READ);
    if (!fs.isOpened())
    {
        return false;
    }

    cv::Mat rvec;
    fs["rotation_matrix"] >> rotation_board_to_camera;
    if (rotation_board_to_camera.empty())
    {
        fs["rvec"] >> rvec;
        if (!rvec.empty())
        {
            rvec = NormalizeVector3(rvec);
            cv::Rodrigues(rvec, rotation_board_to_camera);
        }
    }

    fs["translation_vector"] >> translation_board_to_camera;

    if (rotation_board_to_camera.empty() ||
        translation_board_to_camera.empty())
    {
        return false;
    }

    try
    {
        rotation_board_to_camera =
            NormalizeRotationMatrix(rotation_board_to_camera);
        translation_board_to_camera =
            NormalizeVector3(translation_board_to_camera);
    }
    catch (const std::exception&)
    {
        return false;
    }

    return true;
}

bool ComposeDepthToRgbExtrinsicsFromBoardPoses(
    const std::string& depth_board_extrinsics_path,
    const std::string& rgb_board_extrinsics_path,
    cv::Mat& rvec_depth_to_rgb,
    cv::Mat& tvec_depth_to_rgb,
    cv::Mat& rotation_depth_to_rgb)
{
    cv::Mat rotation_board_to_depth;
    cv::Mat translation_board_to_depth;
    cv::Mat rotation_board_to_rgb;
    cv::Mat translation_board_to_rgb;

    if (!LoadBoardPoseExtrinsics(depth_board_extrinsics_path,
                                 rotation_board_to_depth,
                                 translation_board_to_depth))
    {
        return false;
    }

    if (!LoadBoardPoseExtrinsics(rgb_board_extrinsics_path,
                                 rotation_board_to_rgb,
                                 translation_board_to_rgb))
    {
        return false;
    }

    rotation_depth_to_rgb =
        rotation_board_to_rgb * rotation_board_to_depth.t();

    tvec_depth_to_rgb =
        translation_board_to_rgb -
        rotation_depth_to_rgb * translation_board_to_depth;

    cv::Rodrigues(rotation_depth_to_rgb, rvec_depth_to_rgb);

    return true;
}

bool SaveDepthToRgbExtrinsics(const fs::path& output_path,
                              const cv::Mat& rvec_depth_to_rgb,
                              const cv::Mat& rotation_depth_to_rgb,
                              const cv::Mat& tvec_depth_to_rgb,
                              const std::string& depth_board_extrinsics_path,
                              const std::string& rgb_board_extrinsics_path)
{
    cv::FileStorage fs(output_path.string(), cv::FileStorage::WRITE);
    if (!fs.isOpened())
    {
        return false;
    }

    fs << "method" << "composed_board_poses";
    fs << "units" << "millimeters";
    fs << "depth_board_extrinsics_path" << depth_board_extrinsics_path;
    fs << "rgb_board_extrinsics_path" << rgb_board_extrinsics_path;
    fs << "rvec_depth_to_rgb" << rvec_depth_to_rgb;
    fs << "rotation_matrix_depth_to_rgb" << rotation_depth_to_rgb;
    fs << "translation_vector_depth_to_rgb" << tvec_depth_to_rgb;

    return true;
}

bool ExtractXyzAtImagePoints(const cv::Mat& xyz_mm,
                             const std::vector<cv::Point2f>& image_points,
                             std::vector<cv::Point3f>& xyz_points)
{
    xyz_points.clear();

    if (xyz_mm.empty())
    {
        std::cerr << "XYZ matrix is empty." << std::endl;
        return false;
    }

    if (xyz_mm.channels() != 3)
    {
        std::cerr << "XYZ matrix must have 3 channels: X, Y, Z." << std::endl;
        return false;
    }

    cv::Mat xyz_32f;
    xyz_mm.convertTo(xyz_32f, CV_32FC3);

    for (const cv::Point2f& pt : image_points)
    {
        int col = static_cast<int>(std::round(pt.x));
        int row = static_cast<int>(std::round(pt.y));

        if (row < 0 || row >= xyz_32f.rows ||
            col < 0 || col >= xyz_32f.cols)
        {
            std::cerr << "Detected circle is outside XYZ image." << std::endl;
            return false;
        }

        cv::Vec3f xyz = xyz_32f.at<cv::Vec3f>(row, col);

        if (!std::isfinite(xyz[0]) ||
            !std::isfinite(xyz[1]) ||
            !std::isfinite(xyz[2]) ||
            xyz[2] <= 0.0f)
        {
            std::cerr
                << "Invalid XYZ value at circle center: row="
                << row << ", col=" << col << ", value="
                << xyz << std::endl;

            return false;
        }

        xyz_points.emplace_back(xyz[0], xyz[1], xyz[2]);
    }

    return true;
}

double ComputeReprojectionError(const std::vector<cv::Point3f>& object_points,
                                const std::vector<cv::Point2f>& image_points,
                                const cv::Mat& rvec,
                                const cv::Mat& tvec,
                                const cv::Mat& camera_matrix,
                                const cv::Mat& dist_coeffs)
{
    std::vector<cv::Point2f> reprojected_points;

    cv::projectPoints(
        object_points,
        rvec,
        tvec,
        camera_matrix,
        dist_coeffs,
        reprojected_points
    );

    double err = cv::norm(image_points, reprojected_points, cv::NORM_L2);

    return std::sqrt((err * err) / static_cast<double>(object_points.size()));
}


/*

std::vector<ColoredPoint> ProjectXyzToRgbColors(const cv::Mat& xyz_mm,
                                                const cv::Mat& rgb_image,
                                                const cv::Mat& rvec_depth_to_rgb,
                                                const cv::Mat& tvec_depth_to_rgb,
                                                const cv::Mat& rgb_camera_matrix,
                                                const cv::Mat& rgb_dist_coeffs,
                                                bool visibility_filter,
                                                float visibility_tolerance_mm,
                                                int visibility_radius_px)
{
    if (xyz_mm.empty())
    {
        throw std::runtime_error("XYZ matrix is empty");
    }

    if (xyz_mm.channels() != 3)
    {
        throw std::runtime_error("XYZ matrix must have 3 channels: X, Y, Z");
    }

    if (rgb_image.empty() || rgb_image.type() != CV_8UC3)
    {
        throw std::runtime_error("RGB image must be a non-empty CV_8UC3 BGR image");
    }

    cv::Mat xyz_32f;
    xyz_mm.convertTo(xyz_32f, CV_32FC3);

    if (!xyz_32f.isContinuous())
    {
        xyz_32f = xyz_32f.clone();
    }

    int n = xyz_32f.rows * xyz_32f.cols;

    cv::Mat xyz_points = xyz_32f.reshape(3, n);

    std::vector<cv::Point3f> valid_3d_points;
    valid_3d_points.reserve(n);

    for (int i = 0; i < n; ++i)
    {
        cv::Vec3f xyz = xyz_points.at<cv::Vec3f>(i, 0);

        if (!std::isfinite(xyz[0]) ||
            !std::isfinite(xyz[1]) ||
            !std::isfinite(xyz[2]) ||
            xyz[2] <= 0.0f)
        {
            continue;
        }

        valid_3d_points.emplace_back(xyz[0], xyz[1], xyz[2]);
    }

    std::vector<cv::Point2f> projected_pixels;

    cv::projectPoints(
        valid_3d_points,
        rvec_depth_to_rgb,
        tvec_depth_to_rgb,
        rgb_camera_matrix,
        rgb_dist_coeffs,
        projected_pixels
    );

    std::vector<ColoredPoint> colored_points;
    colored_points.reserve(valid_3d_points.size());

    for (std::size_t i = 0; i < valid_3d_points.size(); ++i)
    {
        int col = static_cast<int>(std::round(projected_pixels[i].x));
        int row = static_cast<int>(std::round(projected_pixels[i].y));

        if (row >= 0 && row < rgb_image.rows &&
            col >= 0 && col < rgb_image.cols)
        {
            cv::Vec3b bgr = rgb_image.at<cv::Vec3b>(row, col);

            ColoredPoint p;
            p.x_mm = valid_3d_points[i].x;
            p.y_mm = valid_3d_points[i].y;
            p.z_mm = valid_3d_points[i].z;

            // OpenCV stores color as BGR
            p.b = bgr[0];
            p.g = bgr[1];
            p.r = bgr[2];

            colored_points.push_back(p);
        }
    }

    return colored_points;
}

*/


std::vector<ColoredPoint> ProjectXyzToRgbColors(const cv::Mat& xyz_mm,
                                                const cv::Mat& rgb_image,
                                                const cv::Mat& rvec_depth_to_rgb,
                                                const cv::Mat& tvec_depth_to_rgb,
                                                const cv::Mat& rgb_camera_matrix,
                                                const cv::Mat& rgb_dist_coeffs,
                                                bool visibility_filter,
                                                float visibility_tolerance_mm,
                                                int visibility_radius_px)
{
    if (xyz_mm.empty())
    {
        throw std::runtime_error("XYZ matrix is empty");
    }

    if (xyz_mm.channels() != 3)
    {
        throw std::runtime_error("XYZ matrix must have 3 channels: X, Y, Z");
    }

    if (rgb_image.empty() || rgb_image.type() != CV_8UC3)
    {
        throw std::runtime_error("RGB image must be a non-empty CV_8UC3 BGR image");
    }

    cv::Mat xyz_32f;
    xyz_mm.convertTo(xyz_32f, CV_32FC3);

    if (!xyz_32f.isContinuous())
    {
        xyz_32f = xyz_32f.clone();
    }

    int n = xyz_32f.rows * xyz_32f.cols;
    cv::Mat xyz_points = xyz_32f.reshape(3, n);

    std::vector<cv::Point3f> valid_3d_points;
    valid_3d_points.reserve(n);

    for (int i = 0; i < n; ++i)
    {
        cv::Vec3f xyz = xyz_points.at<cv::Vec3f>(i, 0);

        if (!std::isfinite(xyz[0]) ||
            !std::isfinite(xyz[1]) ||
            !std::isfinite(xyz[2]) ||
            xyz[2] <= 0.0f)
        {
            continue;
        }

        valid_3d_points.emplace_back(xyz[0], xyz[1], xyz[2]);
    }

    std::vector<cv::Point2f> projected_pixels;

    cv::projectPoints(
        valid_3d_points,
        rvec_depth_to_rgb,
        tvec_depth_to_rgb,
        rgb_camera_matrix,
        rgb_dist_coeffs,
        projected_pixels
    );

    cv::Mat rvec_64f = NormalizeVector3(rvec_depth_to_rgb);
    cv::Mat tvec_64f = NormalizeVector3(tvec_depth_to_rgb);
    cv::Mat rotation_depth_to_rgb;
    cv::Rodrigues(rvec_64f, rotation_depth_to_rgb);

    std::vector<float> rgb_depths(valid_3d_points.size(), 0.0f);
    for (std::size_t i = 0; i < valid_3d_points.size(); ++i)
    {
        const cv::Point3f& point = valid_3d_points[i];
        const double z_rgb =
            rotation_depth_to_rgb.at<double>(2, 0) * point.x +
            rotation_depth_to_rgb.at<double>(2, 1) * point.y +
            rotation_depth_to_rgb.at<double>(2, 2) * point.z +
            tvec_64f.at<double>(2, 0);
        rgb_depths[i] = static_cast<float>(z_rgb);
    }

    std::vector<ColoredPoint> colored_points;
    colored_points.reserve(valid_3d_points.size());

    int inside_count = 0;
    int outside_count = 0;
    int behind_rgb_count = 0;
    int occluded_count = 0;

    float min_u = 1e9f;
    float max_u = -1e9f;
    float min_v = 1e9f;
    float max_v = -1e9f;

    const std::size_t image_pixel_count =
        static_cast<std::size_t>(rgb_image.rows) *
        static_cast<std::size_t>(rgb_image.cols);
    std::vector<float> nearest_depth;
    std::vector<cv::Point> visibility_offsets;
    if (visibility_filter)
    {
        visibility_radius_px = std::max(0, visibility_radius_px);
        // The RGB image is much denser than the Photoneo cloud, so splat each
        // depth sample over a small footprint before testing visibility.
        for (int dy = -visibility_radius_px; dy <= visibility_radius_px; ++dy)
        {
            for (int dx = -visibility_radius_px; dx <= visibility_radius_px; ++dx)
            {
                if (dx * dx + dy * dy <= visibility_radius_px * visibility_radius_px)
                {
                    visibility_offsets.emplace_back(dx, dy);
                }
            }
        }

        nearest_depth.assign(image_pixel_count, std::numeric_limits<float>::infinity());
    }

    for (std::size_t i = 0; i < valid_3d_points.size(); ++i)
    {
        float u = projected_pixels[i].x;
        float v = projected_pixels[i].y;
        float depth = rgb_depths[i];

        min_u = std::min(min_u, u);
        max_u = std::max(max_u, u);
        min_v = std::min(min_v, v);
        max_v = std::max(max_v, v);

        if (!std::isfinite(u) || !std::isfinite(v) ||
            !std::isfinite(depth) || depth <= 0.0f)
        {
            ++behind_rgb_count;
            continue;
        }

        int col = static_cast<int>(std::round(u));
        int row = static_cast<int>(std::round(v));

        if (row >= 0 && row < rgb_image.rows &&
            col >= 0 && col < rgb_image.cols)
        {
            if (visibility_filter)
            {
                for (const cv::Point& offset : visibility_offsets)
                {
                    const int splat_col = col + offset.x;
                    const int splat_row = row + offset.y;
                    if (splat_row < 0 || splat_row >= rgb_image.rows ||
                        splat_col < 0 || splat_col >= rgb_image.cols)
                    {
                        continue;
                    }

                    const std::size_t pixel_index =
                        static_cast<std::size_t>(splat_row) *
                        static_cast<std::size_t>(rgb_image.cols) +
                        static_cast<std::size_t>(splat_col);
                    nearest_depth[pixel_index] =
                        std::min(nearest_depth[pixel_index], depth);
                }
            }
            inside_count++;
        }
        else
        {
            outside_count++;
        }
    }

    for (std::size_t i = 0; i < valid_3d_points.size(); ++i)
    {
        const float u = projected_pixels[i].x;
        const float v = projected_pixels[i].y;
        const float depth = rgb_depths[i];

        if (!std::isfinite(u) || !std::isfinite(v) ||
            !std::isfinite(depth) || depth <= 0.0f)
        {
            continue;
        }

        const int col = static_cast<int>(std::round(u));
        const int row = static_cast<int>(std::round(v));

        if (row < 0 || row >= rgb_image.rows ||
            col < 0 || col >= rgb_image.cols)
        {
            continue;
        }

        if (visibility_filter)
        {
            const std::size_t pixel_index =
                static_cast<std::size_t>(row) *
                static_cast<std::size_t>(rgb_image.cols) +
                static_cast<std::size_t>(col);
            if (depth > nearest_depth[pixel_index] + visibility_tolerance_mm)
            {
                ++occluded_count;
                continue;
            }
        }

        const cv::Vec3b bgr = rgb_image.at<cv::Vec3b>(row, col);

        ColoredPoint p;
        p.x_mm = valid_3d_points[i].x;
        p.y_mm = valid_3d_points[i].y;
        p.z_mm = valid_3d_points[i].z;

        p.b = bgr[0];
        p.g = bgr[1];
        p.r = bgr[2];

        colored_points.push_back(p);
    }

    std::cout << "Projection debug:\n";
    std::cout << "  RGB image size: " << rgb_image.cols << " x " << rgb_image.rows << "\n";
    std::cout << "  projected u range: " << min_u << " .. " << max_u << "\n";
    std::cout << "  projected v range: " << min_v << " .. " << max_v << "\n";
    std::cout << "  inside RGB image:  " << inside_count << "\n";
    std::cout << "  outside RGB image: " << outside_count << "\n";
    std::cout << "  behind RGB camera: " << behind_rgb_count << "\n";
    if (visibility_filter)
    {
        std::cout << "  z-buffer tolerance: " << visibility_tolerance_mm << " mm\n";
        std::cout << "  z-buffer radius: " << visibility_radius_px << " px\n";
        std::cout << "  occluded by nearer points: " << occluded_count << "\n";
    }

    return colored_points;
}

bool WriteColoredPointCloudPly(const fs::path& output_path,
                               const std::vector<ColoredPoint>& points)
{
    std::ofstream output(output_path);

    if (!output)
    {
        return false;
    }

    output << "ply\n";
    output << "format ascii 1.0\n";
    output << "element vertex " << points.size() << "\n";
    output << "property float x\n";
    output << "property float y\n";
    output << "property float z\n";
    output << "property uchar red\n";
    output << "property uchar green\n";
    output << "property uchar blue\n";
    output << "end_header\n";

    for (const ColoredPoint& point : points)
    {
        output << std::setprecision(7)
               << point.x_mm << ' '
               << point.y_mm << ' '
               << point.z_mm << ' '
               << static_cast<int>(point.r) << ' '
               << static_cast<int>(point.g) << ' '
               << static_cast<int>(point.b) << '\n';
    }

    return true;
}

bool SaveExtrinsics(const fs::path& output_path,
                    const std::string& image_path,
                    const std::string& intrinsics_path,
                    const std::string& intrinsics_section,
                    const std::string& xyz_path,
                    const BoardSpec& board_spec,
                    bool asymmetric,
                    const cv::Mat& camera_matrix,
                    const cv::Mat& dist_coeffs,
                    const cv::Mat& rvec,
                    const cv::Mat& rotation_matrix,
                    const cv::Mat& translation_vector,
                    const cv::Mat& rt_matrix,
                    const cv::Mat& full_projection_matrix,
                    double reprojection_error)
{
    cv::FileStorage fs(output_path.string(), cv::FileStorage::WRITE);

    if (!fs.isOpened())
    {
        return false;
    }

    fs << "image_path" << image_path;
    fs << "intrinsics_path" << intrinsics_path;

    if (!intrinsics_section.empty())
    {
        fs << "intrinsics_section" << intrinsics_section;
    }

    if (!xyz_path.empty())
    {
        fs << "xyz_path" << xyz_path;
    }

    fs << "pattern" << (asymmetric ? "asymmetric_circles_grid" : "circles_grid");
    fs << "board_width" << board_spec.size.width;
    fs << "board_height" << board_spec.size.height;
    fs << "square_size" << board_spec.spacing;

    fs << "camera_matrix" << camera_matrix;
    fs << "distortion_coefficients" << dist_coeffs;

    fs << "rvec_depth_to_rgb" << rvec;
    fs << "rotation_matrix_depth_to_rgb" << rotation_matrix;
    fs << "translation_vector_depth_to_rgb" << translation_vector;

    fs << "rotation_translation_matrix_R_t" << rt_matrix;
    fs << "full_projection_matrix_K_R_t" << full_projection_matrix;

    fs << "rms_reprojection_error" << reprojection_error;

    return true;
}

void PrintUsage(const char* program_name)
{
    std::cerr
        << "Usage:\n"
        << "  " << program_name
        << " --capture 26"
        << " [--extrinsics captures/depth_to_rgb_04_direct.xml]"
        << " [--colored-ply output.ply]\n\n"
        << "  " << program_name
        << " RGB_IMAGE intrinsics_file [section]"
        << " --xyz xyz_mm_image_or_matrix"
        << " --extrinsics depth_to_rgb.xml"
        << " [--bayer RGGB|BGGR|GRBG|GBRG]"
        << " [--wb blue green red]"
        << " [--visibility-tolerance-mm 10]"
        << " [--visibility-radius-px 10]"
        << " [--no-visibility-filter]"
        << " [--colored-ply output.ply]\n\n"
        << "  " << program_name
        << " RGB_IMAGE intrinsics_file [section]"
        << " --depth depth_tiff"
        << " [--depth-intrinsics kinect_ir_intrinsics.xml]"
        << " [--extrinsics stereo_extrinsics.yaml]"
        << " [--depth-board-extrinsics ir_pose.xml --rgb-board-extrinsics rgb_pose.xml]"
        << " [--save-depth-to-rgb output.xml]"
        << " [--bayer RGGB|BGGR|GRBG|GBRG]"
        << " [--wb blue green red]"
        << " [--visibility-tolerance-mm 10]"
        << " [--visibility-radius-px 10]"
        << " [--no-visibility-filter]"
        << " [--colored-ply output.ply]\n\n"

        << "Examples:\n"
        << "  " << program_name
        << " --capture 26\n"
        << "  " << program_name
        << " captures/rgb_01.png out_camera_data.xml"
        << " --xyz captures/xyz_01.tiff"
        << " --colored-ply captures/rgb_01_colored_points.ply\n"
        << "  " << program_name
        << " captures/RGB_snimky/snimka1.tif out_camera_data.xml"
        << " --xyz captures/photoneosnimka1/photoneosnimka1.ply"
        << " --extrinsics captures/photoneo_to_rgb_01.xml"
        << " --bayer RGGB --wb 2.0 1.0 1.3"
        << " --colored-ply captures/photoneosnimka1/photoneosnimka1_colored.ply\n"
        << "  " << program_name
        << " captures/rgb_01.png out_camera_data.xml"
        << " --depth captures/depth_01.tiff"
        << " --colored-ply captures/rgb_01_colored_points.ply\n";
    std::cerr
        << "  " << program_name
        << " captures/rgb_04.png out_camera_data.xml"
        << " --depth captures/depth_04.tiff"
        << " --depth-board-extrinsics captures/ir_04_extrinsics.xml"
        << " --rgb-board-extrinsics captures/rgb_04_extrinsics.xml"
        << " --colored-ply captures/rgb_04_colored_points.ply\n";
}

Options ParseArgs(int argc, char* argv[])
{
    Options options;
    bool intrinsics_path_set = false;
    bool intrinsics_section_set = false;
    int first_option = 1;

    if (argc >= 2)
    {
        const std::string first_arg = argv[1];

        if (first_arg == "--help" || first_arg == "-h")
        {
            PrintUsage(argv[0]);
            std::exit(0);
        }

        if ((first_arg == "--capture" || first_arg == "-c") && argc >= 3)
        {
            ApplyCapturePaths(options, argv[2]);
            first_option = 3;
        }
        else if (!first_arg.empty() && first_arg[0] != '-')
        {
            options.image_path = first_arg;
            first_option = 2;
        }
    }

    for (int i = first_option; i < argc; ++i)
    {
        std::string arg = argv[i];

        if (arg == "--help" || arg == "-h")
        {
            PrintUsage(argv[0]);
            std::exit(0);
        }

        if ((arg == "--capture" || arg == "-c") && i + 1 < argc)
        {
            ApplyCapturePaths(options, argv[++i]);
            continue;
        }

        if (arg == "--xyz" && i + 1 < argc)
        {
            options.xyz_path = argv[++i];
            continue;
        }

        if (arg == "--depth" && i + 1 < argc)
        {
            options.depth_path = argv[++i];
            continue;
        }

        if (arg == "--depth-intrinsics" && i + 1 < argc)
        {
            options.depth_intrinsics_path = argv[++i];
            continue;
        }

        if ((arg == "--extrinsics" || arg == "--depth-to-rgb-extrinsics") && i + 1 < argc)
        {
            options.extrinsics_path = argv[++i];
            options.extrinsics_path_set = true;
            continue;
        }

        if (arg == "--rgb-board-extrinsics" && i + 1 < argc)
        {
            options.rgb_board_extrinsics_path = argv[++i];
            continue;
        }

        if ((arg == "--depth-board-extrinsics" || arg == "--ir-board-extrinsics") && i + 1 < argc)
        {
            options.depth_board_extrinsics_path = argv[++i];
            continue;
        }

        if ((arg == "--save-depth-to-rgb" || arg == "--save-extrinsics") && i + 1 < argc)
        {
            options.save_depth_to_rgb_path = argv[++i];
            continue;
        }

        if ((arg == "--colored-ply" || arg == "--ply") && i + 1 < argc)
        {
            options.colored_ply_path = argv[++i];
            continue;
        }

        if ((arg == "--bayer" || arg == "--bayer-pattern" || arg == "--demosaic") &&
            i + 1 < argc)
        {
            options.bayer_pattern = argv[++i];
            BayerPatternToOpenCvCode(options.bayer_pattern);
            continue;
        }

        if (arg == "--wb" && i + 3 < argc)
        {
            char* blue_end = nullptr;
            char* green_end = nullptr;
            char* red_end = nullptr;
            const double blue = std::strtod(argv[++i], &blue_end);
            const double green = std::strtod(argv[++i], &green_end);
            const double red = std::strtod(argv[++i], &red_end);

            if (*blue_end != '\0' || *green_end != '\0' || *red_end != '\0')
            {
                throw std::runtime_error("Invalid --wb value. Expected: --wb blue green red");
            }

            options.white_balance = cv::Scalar(blue, green, red);
            options.white_balance_set = true;
            continue;
        }

        if (arg == "--visibility-tolerance-mm" && i + 1 < argc)
        {
            char* end = nullptr;
            const double tolerance = std::strtod(argv[++i], &end);
            if (*end != '\0' || tolerance < 0.0)
            {
                throw std::runtime_error(
                    "Invalid --visibility-tolerance-mm value. Expected a non-negative number");
            }

            options.visibility_tolerance_mm = static_cast<float>(tolerance);
            continue;
        }

        if (arg == "--visibility-radius-px" && i + 1 < argc)
        {
            char* end = nullptr;
            const long radius = std::strtol(argv[++i], &end, 10);
            if (*end != '\0' || radius < 0 ||
                radius > std::numeric_limits<int>::max())
            {
                throw std::runtime_error(
                    "Invalid --visibility-radius-px value. Expected a non-negative integer");
            }

            options.visibility_radius_px = static_cast<int>(radius);
            continue;
        }

        if (arg == "--no-visibility-filter")
        {
            options.visibility_filter = false;
            continue;
        }

        if (!arg.empty() && arg[0] == '-')
        {
            throw std::runtime_error("Unknown or incomplete option: " + arg);
        }

        if (!intrinsics_path_set)
        {
            options.intrinsics_path = arg;
            intrinsics_path_set = true;
            continue;
        }

        if (!intrinsics_section_set)
        {
            options.intrinsics_section = arg;
            intrinsics_section_set = true;
            continue;
        }

        throw std::runtime_error("Unexpected extra argument: " + arg);
    }

    if (options.image_path.empty())
    {
        throw std::runtime_error("Missing RGB_IMAGE argument or --capture N");
    }

    if (options.xyz_path.empty() && options.depth_path.empty())
    {
        throw std::runtime_error("You must provide either --xyz or --depth");
    }

    if (!options.xyz_path.empty() && !options.depth_path.empty())
    {
        throw std::runtime_error("Use either --xyz or --depth, not both");
    }

    if (options.rgb_board_extrinsics_path.empty() !=
        options.depth_board_extrinsics_path.empty())
    {
        throw std::runtime_error(
            "Use --rgb-board-extrinsics and --depth-board-extrinsics together"
        );
    }

    options.extrinsics_output_path = DefaultExtrinsicsPath(options.image_path);

    if (options.colored_ply_path.empty())
    {
        options.colored_ply_path = DefaultColoredPointCloudPath(options.image_path);
    }

    return options;
}

int main(int argc, char* argv[])
{
    Options options;

    try
    {
        options = ParseArgs(argc, argv);
    }
    catch (const std::exception& ex)
    {
        std::cerr << ex.what() << std::endl;
        PrintUsage(argv[0]);
        return 1;
    }

    cv::Mat camera_matrix;
    cv::Mat dist_coeffs;

    if (!LoadIntrinsicsFile(options.intrinsics_path,
                            options.intrinsics_section,
                            camera_matrix,
                            dist_coeffs))
    {
        std::cerr
            << "Failed to load RGB camera parameters from '"
            << options.intrinsics_path << "'";

        if (!options.intrinsics_section.empty())
        {
            std::cerr << " section '" << options.intrinsics_section << "'";
        }

        std::cerr << std::endl;
        return 1;
    }

    std::cout << "RGB camera matrix:\n" << camera_matrix << std::endl;
    std::cout << "RGB distortion coefficients:\n" << dist_coeffs << std::endl;

    cv::Mat rgb_image;
    try
    {
        rgb_image = LoadRgbImageForColor(options.image_path,
                                         options.bayer_pattern,
                                         options.white_balance,
                                         options.white_balance_set);
    }
    catch (const std::exception& ex)
    {
        std::cerr
            << "Failed to prepare RGB image '"
            << options.image_path << "': "
            << ex.what() << std::endl;
        return 1;
    }

    if (rgb_image.empty())
    {
        std::cerr
            << "Failed to load RGB image '"
            << options.image_path << "'." << std::endl;
        return 1;
    }

    if (!options.depth_path.empty())
    {
        cv::Mat depth_image = cv::imread(options.depth_path, cv::IMREAD_UNCHANGED);
        if (depth_image.empty())
        {
            std::cerr
                << "Failed to load depth image '"
                << options.depth_path << "'." << std::endl;
            return 1;
        }

        cv::Mat depth_camera_matrix;
        cv::Mat depth_dist_coeffs;
        if (!LoadIntrinsicsFile(options.depth_intrinsics_path,
                                std::string(),
                                depth_camera_matrix,
                                depth_dist_coeffs))
        {
            std::cerr
                << "Failed to load depth camera parameters from '"
                << options.depth_intrinsics_path << "'." << std::endl;
            return 1;
        }

        cv::Mat xyz_mm;
        try
        {
            xyz_mm = DepthToXyzMm(depth_image, depth_camera_matrix);
        }
        catch (const std::exception& ex)
        {
            std::cerr
                << "Failed to convert depth image to XYZ: "
                << ex.what() << std::endl;
            return 1;
        }

        cv::Mat rvec_depth_to_rgb;
        cv::Mat tvec_depth_to_rgb;
        cv::Mat rotation_depth_to_rgb;
        bool loaded_extrinsics = false;

        if (!options.rgb_board_extrinsics_path.empty())
        {
            loaded_extrinsics = ComposeDepthToRgbExtrinsicsFromBoardPoses(
                options.depth_board_extrinsics_path,
                options.rgb_board_extrinsics_path,
                rvec_depth_to_rgb,
                tvec_depth_to_rgb,
                rotation_depth_to_rgb
            );

            if (!loaded_extrinsics)
            {
                std::cerr
                    << "Failed to compose depth-to-RGB extrinsics from '"
                    << options.depth_board_extrinsics_path << "' and '"
                    << options.rgb_board_extrinsics_path << "'." << std::endl;
                return 1;
            }
        }
        else
        {
            loaded_extrinsics = LoadDepthToRgbExtrinsics(options.extrinsics_path,
                                                        rvec_depth_to_rgb,
                                                        tvec_depth_to_rgb);
            if (loaded_extrinsics)
            {
                cv::Rodrigues(rvec_depth_to_rgb, rotation_depth_to_rgb);
            }
        }

        if (!loaded_extrinsics)
        {
            std::cerr
                << "Failed to load depth-to-RGB extrinsics from '"
                << options.extrinsics_path << "'." << std::endl;
            return 1;
        }

        std::cout
            << "Loaded RGB image: "
            << rgb_image.cols << "x" << rgb_image.rows << std::endl;
        std::cout
            << "Loaded depth image: "
            << depth_image.cols << "x" << depth_image.rows << std::endl;
        std::cout
            << "Using depth intrinsics: "
            << options.depth_intrinsics_path << std::endl;
        if (!options.rgb_board_extrinsics_path.empty())
        {
            std::cout
                << "Using composed depth-to-RGB extrinsics from:\n"
                << "  depth/IR pose: " << options.depth_board_extrinsics_path << "\n"
                << "  RGB pose:      " << options.rgb_board_extrinsics_path << std::endl;
        }
        else
        {
            std::cout
                << "Using depth-to-RGB extrinsics: "
                << options.extrinsics_path << std::endl;
        }

        std::cout << "Depth-to-RGB rvec:\n"
                  << rvec_depth_to_rgb << std::endl;
        std::cout << "Depth-to-RGB rotation:\n"
                  << rotation_depth_to_rgb << std::endl;
        std::cout << "Depth-to-RGB translation:\n"
                  << tvec_depth_to_rgb << std::endl;

        if (!options.save_depth_to_rgb_path.empty())
        {
            if (!SaveDepthToRgbExtrinsics(options.save_depth_to_rgb_path,
                                          rvec_depth_to_rgb,
                                          rotation_depth_to_rgb,
                                          tvec_depth_to_rgb,
                                          options.depth_board_extrinsics_path,
                                          options.rgb_board_extrinsics_path))
            {
                std::cerr
                    << "Failed to save depth-to-RGB extrinsics to '"
                    << options.save_depth_to_rgb_path.string()
                    << "'." << std::endl;
                return 1;
            }

            std::cout
                << "Saved depth-to-RGB extrinsics to: "
                << options.save_depth_to_rgb_path.string() << std::endl;
        }

        std::vector<ColoredPoint> colored_points;
        try
        {
            colored_points = ProjectXyzToRgbColors(
                xyz_mm,
                rgb_image,
                rvec_depth_to_rgb,
                tvec_depth_to_rgb,
                camera_matrix,
                dist_coeffs,
                options.visibility_filter,
                options.visibility_tolerance_mm,
                options.visibility_radius_px
            );
        }
        catch (const std::exception& ex)
        {
            std::cerr
                << "Failed to project depth XYZ points to RGB image: "
                << ex.what() << std::endl;
            return 1;
        }

        if (!WriteColoredPointCloudPly(options.colored_ply_path,
                                       colored_points))
        {
            std::cerr
                << "Failed to write colored point cloud to '"
                << options.colored_ply_path.string()
                << "'." << std::endl;
            return 1;
        }

        std::cout
            << "Saved colored point cloud to: "
            << options.colored_ply_path.string() << std::endl;
        std::cout
            << "Colored points: "
            << colored_points.size() << std::endl;

        return 0;
    }

    cv::Mat xyz_mm = LoadXyzMat(options.xyz_path);

    if (xyz_mm.empty())
    {
        std::cerr
            << "Failed to load XYZ matrix from '"
            << options.xyz_path << "'." << std::endl;
        return 1;
    }

    if (xyz_mm.channels() != 3)
    {
        std::cerr
            << "XYZ matrix must have 3 channels: X, Y, Z." << std::endl;
        return 1;
    }

    std::cout
        << "Loaded RGB image: "
        << rgb_image.cols << "x" << rgb_image.rows << std::endl;

    std::cout
        << "Loaded XYZ matrix: "
        << xyz_mm.cols << "x" << xyz_mm.rows
        << ", channels=" << xyz_mm.channels() << std::endl;

    if (options.extrinsics_path_set)
    {
        cv::Mat rvec_depth_to_rgb;
        cv::Mat tvec_depth_to_rgb;

        if (!LoadDepthToRgbExtrinsics(options.extrinsics_path,
                                      rvec_depth_to_rgb,
                                      tvec_depth_to_rgb))
        {
            std::cerr
                << "Failed to load depth-to-RGB extrinsics from '"
                << options.extrinsics_path << "'." << std::endl;
            return 1;
        }

        cv::Mat rotation_depth_to_rgb;
        cv::Rodrigues(rvec_depth_to_rgb, rotation_depth_to_rgb);

        std::cout
            << "Using depth-to-RGB extrinsics: "
            << options.extrinsics_path << std::endl;
        std::cout << "Depth-to-RGB rvec:\n"
                  << rvec_depth_to_rgb << std::endl;
        std::cout << "Depth-to-RGB rotation:\n"
                  << rotation_depth_to_rgb << std::endl;
        std::cout << "Depth-to-RGB translation:\n"
                  << tvec_depth_to_rgb << std::endl;

        std::vector<ColoredPoint> colored_points;
        try
        {
            colored_points = ProjectXyzToRgbColors(
                xyz_mm,
                rgb_image,
                rvec_depth_to_rgb,
                tvec_depth_to_rgb,
                camera_matrix,
                dist_coeffs,
                options.visibility_filter,
                options.visibility_tolerance_mm,
                options.visibility_radius_px
            );
        }
        catch (const std::exception& ex)
        {
            std::cerr
                << "Failed to project XYZ points to RGB image: "
                << ex.what() << std::endl;
            return 1;
        }

        if (!WriteColoredPointCloudPly(options.colored_ply_path,
                                       colored_points))
        {
            std::cerr
                << "Failed to write colored point cloud to '"
                << options.colored_ply_path.string()
                << "'." << std::endl;
            return 1;
        }

        std::cout
            << "Saved colored point cloud to: "
            << options.colored_ply_path.string() << std::endl;
        std::cout
            << "Colored points: "
            << colored_points.size() << std::endl;

        return 0;
    }

    BoardSpec board_spec;

    if (LoadBoardSpec(options.intrinsics_path, board_spec))
    {
        std::cout
            << "Loaded board settings from '"
            << options.intrinsics_path << "': "
            << board_spec.size.width << "x"
            << board_spec.size.height
            << ", spacing=" << board_spec.spacing << std::endl;
    }
    else
    {
        std::cout
            << "Board settings not found, using defaults: "
            << board_spec.size.width << "x"
            << board_spec.size.height
            << ", spacing=" << board_spec.spacing << std::endl;
    }

    std::vector<cv::Point2f> image_points;
    bool asymmetric = false;

    if (!AutoDetectCircleGrid(rgb_image, board_spec, image_points, asymmetric))
    {
        std::cerr
            << "Could not detect circles grid in RGB image with board size "
            << board_spec.size.width << "x"
            << board_spec.size.height << "." << std::endl;

        return 1;
    }

    std::cout
        << "Detected "
        << (asymmetric ? "asymmetric" : "symmetric")
        << " circles grid with "
        << image_points.size()
        << " points." << std::endl;

    /*
        This is the important change.

        For depth -> RGB calibration, object_points must be real 3D points
        from the Kinect coordinate system, not ideal board coordinates.

        This assumes xyz_mm is aligned with the RGB image, so RGB circle
        pixel coordinates can be used to sample XYZ values.
    */
    std::vector<cv::Point3f> kinect_circle_3d_points;

    if (!ExtractXyzAtImagePoints(xyz_mm,
                                 image_points,
                                 kinect_circle_3d_points))
    {
        std::cerr
            << "Failed to extract Kinect XYZ points for detected circle centers."
            << std::endl;

        return 1;
    }

    if (kinect_circle_3d_points.size() != image_points.size())
    {
        std::cerr
            << "Number of 3D points does not match number of 2D image points."
            << std::endl;

        return 1;
    }

    /*
        solvePnP now estimates:

            Kinect depth 3D coordinates -> RGB camera coordinates

        OpenCV model:

            P_rgb = R * P_depth + t
    */
    cv::Mat rvec = cv::Mat::zeros(3, 1, CV_64F);
    cv::Mat tvec = cv::Mat::zeros(3, 1, CV_64F);

    bool ok = cv::solvePnP(
        kinect_circle_3d_points,
        image_points,
        camera_matrix,
        dist_coeffs,
        rvec,
        tvec,
        false,
        cv::SOLVEPNP_ITERATIVE
    );

    if (!ok)
    {
        std::cerr << "solvePnP failed." << std::endl;
        return 1;
    }

    cv::Mat R;
    cv::Rodrigues(rvec, R);

    cv::Mat Rt = cv::Mat::zeros(3, 4, CV_64F);
    R.copyTo(Rt(cv::Rect(0, 0, 3, 3)));
    tvec.copyTo(Rt(cv::Rect(3, 0, 1, 3)));

    cv::Mat full_projection = camera_matrix * Rt;

    double reprojection_error = ComputeReprojectionError(
        kinect_circle_3d_points,
        image_points,
        rvec,
        tvec,
        camera_matrix,
        dist_coeffs
    );

    std::cout << "Rodrigues rotation vector depth -> RGB:\n"
              << rvec << std::endl;

    std::cout << "Rotation matrix depth -> RGB:\n"
              << R << std::endl;

    std::cout << "Translation vector depth -> RGB:\n"
              << tvec << std::endl;

    std::cout << "Rotation-translation matrix [R | t]:\n"
              << Rt << std::endl;

    std::cout << "Full projection matrix K * [R | t]:\n"
              << full_projection << std::endl;

    std::cout << "RMS reprojection error: "
              << reprojection_error
              << " px" << std::endl;

    if (!SaveExtrinsics(options.extrinsics_output_path,
                        options.image_path,
                        options.intrinsics_path,
                        options.intrinsics_section,
                        options.xyz_path,
                        board_spec,
                        asymmetric,
                        camera_matrix,
                        dist_coeffs,
                        rvec,
                        R,
                        tvec,
                        Rt,
                        full_projection,
                        reprojection_error))
    {
        std::cerr
            << "Failed to save extrinsics to '"
            << options.extrinsics_output_path.string()
            << "'." << std::endl;

        return 1;
    }

    std::cout
        << "Saved extrinsics to: "
        << options.extrinsics_output_path.string()
        << std::endl;

    std::vector<ColoredPoint> colored_points;

    try
    {
        colored_points = ProjectXyzToRgbColors(
            xyz_mm,
            rgb_image,
            rvec,
            tvec,
            camera_matrix,
            dist_coeffs,
            options.visibility_filter,
            options.visibility_tolerance_mm,
            options.visibility_radius_px
        );
    }
    catch (const std::exception& ex)
    {
        std::cerr
            << "Failed to project XYZ points to RGB image: "
            << ex.what() << std::endl;

        return 1;
    }

    if (!WriteColoredPointCloudPly(options.colored_ply_path,
                                   colored_points))
    {
        std::cerr
            << "Failed to write colored point cloud to '"
            << options.colored_ply_path.string()
            << "'." << std::endl;

        return 1;
    }

    std::cout
        << "Saved colored point cloud to: "
        << options.colored_ply_path.string()
        << std::endl;

    std::cout
        << "Colored points: "
        << colored_points.size()
        << std::endl;

    return 0;
}
