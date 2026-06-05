#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

struct Options
{
    std::string rgb_path = "captures/rgb_04.png";
    std::string ir_path = "captures/ir_04.tiff";
    std::string depth_path = "captures/depth_04.tiff";
    std::string photoneo_ply_path;
    std::string rgb_intrinsics_path = "out_camera_data.xml";
    std::string ir_intrinsics_path = "out_ir_camera_data.xml";
    std::string output_path = "captures/depth_to_rgb_04.xml";
    std::string debug_prefix;

    int board_cols = 5;
    int board_rows = 4;
    int sample_radius = 2;

    bool depth_is_meters = false;
    bool show = false;
};

struct PlyProperty
{
    std::string type;
    std::string name;
    std::size_t offset = 0;
    std::size_t size = 0;
};

struct PhotoneoFrame
{
    cv::Mat xyz_mm;
    cv::Mat texture_image;
};

std::string CvTypeToString(int type)
{
    const int depth = type & CV_MAT_DEPTH_MASK;
    const int channels = 1 + (type >> CV_CN_SHIFT);

    std::string result;
    switch (depth)
    {
    case CV_8U: result = "CV_8U"; break;
    case CV_8S: result = "CV_8S"; break;
    case CV_16U: result = "CV_16U"; break;
    case CV_16S: result = "CV_16S"; break;
    case CV_32S: result = "CV_32S"; break;
    case CV_32F: result = "CV_32F"; break;
    case CV_64F: result = "CV_64F"; break;
    default: result = "UNKNOWN"; break;
    }

    result += "C";
    result += std::to_string(channels);
    return result;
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

    options.rgb_path = "captures/rgb_" + id + ".png";
    options.ir_path = "captures/ir_" + id + ".tiff";
    options.depth_path = "captures/depth_" + id + ".tiff";
    options.output_path = "captures/depth_to_rgb_" + id + "_direct.xml";
    options.debug_prefix = "captures/depth_to_rgb_" + id + "_direct";
}

void PrintUsage(const char* argv0)
{
    std::cout
        << "Usage:\n"
        << "  " << argv0 << " --capture 04\n\n"
        << "  " << argv0
        << " --rgb captures/rgb_04.png"
        << " --ir captures/ir_04.tiff"
        << " --depth captures/depth_04.tiff"
        << " --rgb-intrinsics out_camera_data.xml"
        << " --ir-intrinsics out_ir_camera_data.xml"
        << " --out captures/depth_to_rgb_04.xml\n\n"
        << "  " << argv0
        << " --rgb captures/RGB_snimky/snimka1.tif"
        << " --ply captures/photoneosnimka1/photoneosnimka1.ply"
        << " --rgb-intrinsics out_camera_data.xml"
        << " --out captures/photoneo_to_rgb_01.xml\n\n"
        << "Options:\n"
        << "  --capture N           Use captures/rgb_N.png, ir_N.tiff, depth_N.tiff.\n"
        << "  --ply FILE            Use an ordered Photoneo PLY as XYZ + texture source.\n"
        << "  --cols N              Circle-grid columns. Default: 5\n"
        << "  --rows N              Circle-grid rows. Default: 4\n"
        << "  --sample-radius N     XYZ averaging radius around each IR dot. Default: 2\n"
        << "  --meters              Depth image stores meters.\n"
        << "  --millimeters         Depth image stores millimeters. Default.\n"
        << "  --debug-prefix PREFIX Save detected circle overlays.\n"
        << "  --show                Show detected circle windows.\n";
}

bool ParseOptions(int argc, char* argv[], Options& options)
{
    for (int i = 1; i < argc; ++i)
    {
        const std::string arg = argv[i];

        if (arg == "--rgb" && i + 1 < argc)
        {
            options.rgb_path = argv[++i];
        }
        else if ((arg == "--capture" || arg == "-c") && i + 1 < argc)
        {
            ApplyCapturePaths(options, argv[++i]);
        }
        else if (arg == "--ir" && i + 1 < argc)
        {
            options.ir_path = argv[++i];
        }
        else if (arg == "--depth" && i + 1 < argc)
        {
            options.depth_path = argv[++i];
        }
        else if ((arg == "--ply" || arg == "--photoneo-ply") && i + 1 < argc)
        {
            options.photoneo_ply_path = argv[++i];
        }
        else if (arg == "--rgb-intrinsics" && i + 1 < argc)
        {
            options.rgb_intrinsics_path = argv[++i];
        }
        else if (arg == "--ir-intrinsics" && i + 1 < argc)
        {
            options.ir_intrinsics_path = argv[++i];
        }
        else if ((arg == "--out" || arg == "-o") && i + 1 < argc)
        {
            options.output_path = argv[++i];
        }
        else if (arg == "--cols" && i + 1 < argc)
        {
            options.board_cols = std::stoi(argv[++i]);
        }
        else if (arg == "--rows" && i + 1 < argc)
        {
            options.board_rows = std::stoi(argv[++i]);
        }
        else if (arg == "--sample-radius" && i + 1 < argc)
        {
            options.sample_radius = std::stoi(argv[++i]);
        }
        else if (arg == "--meters")
        {
            options.depth_is_meters = true;
        }
        else if (arg == "--millimeters")
        {
            options.depth_is_meters = false;
        }
        else if (arg == "--debug-prefix" && i + 1 < argc)
        {
            options.debug_prefix = argv[++i];
        }
        else if (arg == "--show")
        {
            options.show = true;
        }
        else if (arg == "--help" || arg == "-h")
        {
            PrintUsage(argv[0]);
            return false;
        }
        else
        {
            std::cerr << "Unknown or incomplete option: " << arg << std::endl;
            PrintUsage(argv[0]);
            return false;
        }
    }

    if (options.board_cols <= 0 || options.board_rows <= 0)
    {
        std::cerr << "Board rows and columns must be positive." << std::endl;
        return false;
    }

    if (options.sample_radius < 0)
    {
        std::cerr << "Sample radius cannot be negative." << std::endl;
        return false;
    }

    return true;
}

cv::Mat NormalizeCameraMatrix(const cv::Mat& camera_matrix)
{
    if (camera_matrix.empty() || camera_matrix.rows != 3 || camera_matrix.cols != 3)
    {
        throw std::runtime_error("camera_matrix must be a non-empty 3x3 matrix");
    }

    cv::Mat normalized;
    camera_matrix.convertTo(normalized, CV_64F);
    return normalized;
}

cv::Mat NormalizeDistCoeffs(const cv::Mat& dist_coeffs)
{
    if (dist_coeffs.empty())
    {
        return cv::Mat::zeros(5, 1, CV_64F);
    }

    cv::Mat normalized;
    dist_coeffs.convertTo(normalized, CV_64F);
    return normalized.reshape(1, 1);
}

bool LoadIntrinsics(const std::string& path, cv::Mat& camera_matrix, cv::Mat& dist_coeffs)
{
    cv::FileStorage fs(path, cv::FileStorage::READ);
    if (!fs.isOpened())
    {
        std::cerr << "Failed to open intrinsics file: " << path << std::endl;
        return false;
    }

    fs["camera_matrix"] >> camera_matrix;
    if (camera_matrix.empty())
    {
        fs["cameraMatrix"] >> camera_matrix;
    }
    if (camera_matrix.empty())
    {
        fs["K"] >> camera_matrix;
    }

    fs["distortion_coefficients"] >> dist_coeffs;
    if (dist_coeffs.empty())
    {
        fs["distCoeffs"] >> dist_coeffs;
    }

    if (camera_matrix.empty())
    {
        std::cerr << "No camera matrix found in: " << path << std::endl;
        return false;
    }

    camera_matrix = NormalizeCameraMatrix(camera_matrix);
    dist_coeffs = NormalizeDistCoeffs(dist_coeffs);
    return true;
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

bool LoadPhotoneoPlyFrame(const std::string& path, PhotoneoFrame& frame)
{
    std::ifstream input(path, std::ios::binary);
    if (!input)
    {
        std::cerr << "Failed to open Photoneo PLY: " << path << std::endl;
        return false;
    }

    std::string line;
    if (!std::getline(input, line) || line != "ply")
    {
        std::cerr << "Not a PLY file: " << path << std::endl;
        return false;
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
                std::cerr << "Unsupported PLY property type: "
                          << property.type << std::endl;
                return false;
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
        std::cerr << "Photoneo PLY must be ordered binary_little_endian with vertex data." << std::endl;
        return false;
    }

    std::vector<unsigned char> vertex_data(vertex_count * vertex_stride);
    if (!input.read(reinterpret_cast<char*>(vertex_data.data()),
                    static_cast<std::streamsize>(vertex_data.size())))
    {
        std::cerr << "Unexpected end of PLY vertex data." << std::endl;
        return false;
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
                width = static_cast<int>(std::lround(ReadPlyScalarAsFloat(camera_record, *viewport_x)));
                height = static_cast<int>(std::lround(ReadPlyScalarAsFloat(camera_record, *viewport_y)));
            }
        }
    }

    if (width <= 0 || height <= 0)
    {
        std::cerr << "Photoneo PLY is missing ordered width/height metadata." << std::endl;
        return false;
    }

    if (static_cast<std::size_t>(width) * static_cast<std::size_t>(height) != vertex_count)
    {
        std::cerr << "Photoneo PLY width*height does not match vertex count." << std::endl;
        return false;
    }

    const PlyProperty* x_property = FindPlyProperty(vertex_properties, "x");
    const PlyProperty* y_property = FindPlyProperty(vertex_properties, "y");
    const PlyProperty* z_property = FindPlyProperty(vertex_properties, "z");
    const PlyProperty* tex_r_property = FindPlyProperty(vertex_properties, "Texture32Red");
    const PlyProperty* tex_g_property = FindPlyProperty(vertex_properties, "Texture32Green");
    const PlyProperty* tex_b_property = FindPlyProperty(vertex_properties, "Texture32Blue");
    const PlyProperty* red_property = FindPlyProperty(vertex_properties, "red");
    const PlyProperty* green_property = FindPlyProperty(vertex_properties, "green");
    const PlyProperty* blue_property = FindPlyProperty(vertex_properties, "blue");

    if (x_property == nullptr || y_property == nullptr || z_property == nullptr)
    {
        std::cerr << "Photoneo PLY is missing x/y/z vertex properties." << std::endl;
        return false;
    }

    const bool has_texture =
        tex_r_property != nullptr && tex_g_property != nullptr && tex_b_property != nullptr;
    const bool has_color =
        red_property != nullptr && green_property != nullptr && blue_property != nullptr;

    if (!has_texture && !has_color)
    {
        std::cerr << "Photoneo PLY needs Texture32* or red/green/blue properties for circle detection." << std::endl;
        return false;
    }

    frame.xyz_mm = cv::Mat(height, width, CV_32FC3);
    frame.texture_image = cv::Mat(height, width, CV_32FC1);

    for (int row = 0; row < height; ++row)
    {
        for (int col = 0; col < width; ++col)
        {
            const std::size_t record_offset =
                (static_cast<std::size_t>(row) * static_cast<std::size_t>(width) +
                 static_cast<std::size_t>(col)) * vertex_stride;
            const unsigned char* record = vertex_data.data() + record_offset;

            cv::Vec3f& xyz = frame.xyz_mm.at<cv::Vec3f>(row, col);
            xyz = cv::Vec3f(
                ReadPlyScalarAsFloat(record, *x_property),
                ReadPlyScalarAsFloat(record, *y_property),
                ReadPlyScalarAsFloat(record, *z_property)
            );

            if (!std::isfinite(xyz[0]) || !std::isfinite(xyz[1]) ||
                !std::isfinite(xyz[2]) || xyz[2] <= 0.0f)
            {
                xyz = cv::Vec3f(
                    std::numeric_limits<float>::quiet_NaN(),
                    std::numeric_limits<float>::quiet_NaN(),
                    std::numeric_limits<float>::quiet_NaN()
                );
            }

            float intensity = 0.0f;
            if (has_texture)
            {
                intensity =
                    0.299f * ReadPlyScalarAsFloat(record, *tex_r_property) +
                    0.587f * ReadPlyScalarAsFloat(record, *tex_g_property) +
                    0.114f * ReadPlyScalarAsFloat(record, *tex_b_property);
            }
            else
            {
                intensity =
                    0.299f * ReadPlyScalarAsFloat(record, *red_property) +
                    0.587f * ReadPlyScalarAsFloat(record, *green_property) +
                    0.114f * ReadPlyScalarAsFloat(record, *blue_property);
            }

            frame.texture_image.at<float>(row, col) = intensity;
        }
    }

    return true;
}

cv::Mat MakeDetectorImage(const cv::Mat& image_in)
{
    cv::Mat gray;
    if (image_in.channels() == 1)
    {
        gray = image_in;
    }
    else if (image_in.channels() == 4)
    {
        cv::cvtColor(image_in, gray, cv::COLOR_BGRA2GRAY);
    }
    else
    {
        cv::cvtColor(image_in, gray, cv::COLOR_BGR2GRAY);
    }

    if (gray.depth() == CV_8U)
    {
        return gray;
    }

    double min_value = 0.0;
    double max_value = 0.0;
    cv::minMaxIdx(gray, &min_value, &max_value);

    if (max_value <= min_value)
    {
        return cv::Mat();
    }

    cv::Mat image_8bit;
    gray.convertTo(
        image_8bit,
        CV_8U,
        255.0 / (max_value - min_value),
        -255.0 * min_value / (max_value - min_value)
    );

    return image_8bit;
}

cv::Ptr<cv::SimpleBlobDetector> CreateCircleGridBlobDetector(uchar blob_color)
{
    cv::SimpleBlobDetector::Params params;
    params.filterByColor = true;
    params.blobColor = blob_color;
    params.thresholdStep = 5;
    params.minThreshold = 5;
    params.maxThreshold = 255;
    params.filterByArea = true;
    params.minArea = 10.0f;
    params.maxArea = 200000.0f;
    params.filterByCircularity = true;
    params.minCircularity = 0.45f;
    params.filterByConvexity = false;
    params.filterByInertia = false;
    params.minDistBetweenBlobs = 5.0f;
    return cv::SimpleBlobDetector::create(params);
}

double EstimateNearestPointDistance(const std::vector<cv::Point2f>& points)
{
    if (points.size() < 2)
    {
        return 40.0;
    }

    double nearest_squared = std::numeric_limits<double>::max();
    for (std::size_t i = 0; i < points.size(); ++i)
    {
        for (std::size_t j = i + 1; j < points.size(); ++j)
        {
            const double dx = points[i].x - points[j].x;
            const double dy = points[i].y - points[j].y;
            nearest_squared = std::min(nearest_squared, dx * dx + dy * dy);
        }
    }

    return std::sqrt(nearest_squared);
}

bool FindClosestComponentCentroid(const cv::Mat& binary,
                                  cv::Point2f expected,
                                  cv::Point2f& centroid)
{
    cv::Mat labels;
    cv::Mat stats;
    cv::Mat centroids;
    const int count = cv::connectedComponentsWithStats(binary, labels, stats, centroids, 8);

    double best_distance_squared = std::numeric_limits<double>::max();
    int best_label = -1;
    const int max_area = binary.rows * binary.cols * 8 / 10;

    for (int label = 1; label < count; ++label)
    {
        const int area = stats.at<int>(label, cv::CC_STAT_AREA);
        if (area < 8 || area > max_area)
        {
            continue;
        }

        const double dx = centroids.at<double>(label, 0) - expected.x;
        const double dy = centroids.at<double>(label, 1) - expected.y;
        const double distance_squared = dx * dx + dy * dy;
        if (distance_squared < best_distance_squared)
        {
            best_distance_squared = distance_squared;
            best_label = label;
        }
    }

    if (best_label < 0)
    {
        return false;
    }

    centroid = cv::Point2f(
        static_cast<float>(centroids.at<double>(best_label, 0)),
        static_cast<float>(centroids.at<double>(best_label, 1))
    );
    return true;
}

bool RefineCircleCenter(const cv::Mat& image_8bit,
                        cv::Point2f approximate,
                        int radius,
                        cv::Point2f& refined)
{
    const int center_x = cvRound(approximate.x);
    const int center_y = cvRound(approximate.y);
    const cv::Rect image_rect(0, 0, image_8bit.cols, image_8bit.rows);
    const cv::Rect roi_rect =
        cv::Rect(center_x - radius, center_y - radius,
                 2 * radius + 1, 2 * radius + 1) & image_rect;

    if (roi_rect.width < 5 || roi_rect.height < 5)
    {
        return false;
    }

    cv::Mat blurred;
    cv::GaussianBlur(image_8bit(roi_rect), blurred, cv::Size(5, 5), 0.0);

    cv::Mat binary;
    cv::threshold(blurred, binary, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);

    const cv::Point2f local_expected(
        approximate.x - static_cast<float>(roi_rect.x),
        approximate.y - static_cast<float>(roi_rect.y)
    );

    cv::Point2f local_centroid;
    if (!FindClosestComponentCentroid(binary, local_expected, local_centroid))
    {
        cv::threshold(blurred, binary, 0, 255, cv::THRESH_BINARY_INV | cv::THRESH_OTSU);
        if (!FindClosestComponentCentroid(binary, local_expected, local_centroid))
        {
            return false;
        }
    }

    refined = cv::Point2f(
        local_centroid.x + static_cast<float>(roi_rect.x),
        local_centroid.y + static_cast<float>(roi_rect.y)
    );
    return true;
}

void RefineCircleCentersFullResolution(const cv::Mat& image_8bit,
                                       std::vector<cv::Point2f>& centers)
{
    if (image_8bit.empty() || centers.empty())
    {
        return;
    }

    const double nearest_distance = EstimateNearestPointDistance(centers);
    const int radius = static_cast<int>(
        std::clamp(nearest_distance * 0.35, 8.0, 260.0)
    );

    for (cv::Point2f& center : centers)
    {
        cv::Point2f refined;
        if (RefineCircleCenter(image_8bit, center, radius, refined))
        {
            center = refined;
        }
    }
}

bool IndexCalibrationCircles(
    const cv::Mat& image_in,
    cv::Size pattern_size,
    std::vector<cv::Point2f>& grid_centers,
    cv::Mat* debug_image = nullptr)
{
    const cv::Mat image_8bit = MakeDetectorImage(image_in);
    if (image_8bit.empty())
    {
        return false;
    }

    const int max_dimension = std::max(image_8bit.cols, image_8bit.rows);
    const double scale = max_dimension > 1000 ? 1000.0 / max_dimension : 1.0;

    cv::Mat detect_image;
    if (scale < 1.0)
    {
        cv::resize(image_8bit, detect_image, cv::Size(), scale, scale, cv::INTER_AREA);
    }
    else
    {
        detect_image = image_8bit;
    }

    cv::Mat inverted = 255 - detect_image;

    std::vector<int> flag_variants = {
        cv::CALIB_CB_SYMMETRIC_GRID
    };
    if (max_dimension <= 1200)
    {
        flag_variants.push_back(cv::CALIB_CB_SYMMETRIC_GRID | cv::CALIB_CB_CLUSTERING);
    }

    bool found = false;
    for (const int flags : flag_variants)
    {
        for (uchar blob_color : { static_cast<uchar>(255), static_cast<uchar>(0) })
        {
            const cv::Ptr<cv::SimpleBlobDetector> detector =
                CreateCircleGridBlobDetector(blob_color);

            if (cv::findCirclesGrid(detect_image, pattern_size, grid_centers, flags, detector))
            {
                found = true;
                break;
            }
        }

        if (found)
        {
            break;
        }

        for (uchar blob_color : { static_cast<uchar>(255), static_cast<uchar>(0) })
        {
            const cv::Ptr<cv::SimpleBlobDetector> detector =
                CreateCircleGridBlobDetector(blob_color);

            if (cv::findCirclesGrid(inverted, pattern_size, grid_centers, flags, detector))
            {
                found = true;
                break;
            }
        }

        if (found)
        {
            break;
        }
    }

    if (found)
    {
        if (scale < 1.0)
        {
            for (cv::Point2f& center : grid_centers)
            {
                center *= static_cast<float>(1.0 / scale);
            }
        }

        RefineCircleCentersFullResolution(image_8bit, grid_centers);
    }

    if (debug_image != nullptr)
    {
        cv::cvtColor(image_8bit, *debug_image, cv::COLOR_GRAY2BGR);
        cv::drawChessboardCorners(*debug_image, pattern_size, cv::Mat(grid_centers), found);
    }

    return found;
}

bool ConvertDepthToXyzMm(
    const cv::Mat& depth_image,
    const cv::Mat& ir_camera_matrix,
    bool depth_is_meters,
    cv::Mat& xyz_mm)
{
    if (depth_image.type() != CV_32FC1)
    {
        std::cerr
            << "Depth image must be CV_32FC1, got "
            << CvTypeToString(depth_image.type()) << std::endl;
        return false;
    }

    const double fx = ir_camera_matrix.at<double>(0, 0);
    const double fy = ir_camera_matrix.at<double>(1, 1);
    const double cx = ir_camera_matrix.at<double>(0, 2);
    const double cy = ir_camera_matrix.at<double>(1, 2);

    xyz_mm = cv::Mat(depth_image.rows, depth_image.cols, CV_32FC3);

    for (int v = 0; v < depth_image.rows; ++v)
    {
        for (int u = 0; u < depth_image.cols; ++u)
        {
            const float z_raw = depth_image.at<float>(v, u);

            if (!std::isfinite(z_raw) || z_raw <= 0.0f)
            {
                xyz_mm.at<cv::Vec3f>(v, u) = cv::Vec3f(
                    std::numeric_limits<float>::quiet_NaN(),
                    std::numeric_limits<float>::quiet_NaN(),
                    std::numeric_limits<float>::quiet_NaN()
                );
                continue;
            }

            const float z_mm = depth_is_meters ? z_raw * 1000.0f : z_raw;

            if (z_mm < 500.0f || z_mm > 4000.0f)
            {
                xyz_mm.at<cv::Vec3f>(v, u) = cv::Vec3f(
                    std::numeric_limits<float>::quiet_NaN(),
                    std::numeric_limits<float>::quiet_NaN(),
                    std::numeric_limits<float>::quiet_NaN()
                );
                continue;
            }

            const float x_mm = static_cast<float>((u - cx) * z_mm / fx);
            const float y_mm = static_cast<float>((v - cy) * z_mm / fy);

            xyz_mm.at<cv::Vec3f>(v, u) = cv::Vec3f(x_mm, y_mm, z_mm);
        }
    }

    return true;
}

bool SampleXyzAroundPoint(
    const cv::Mat& xyz_mm,
    const cv::Point2f& center,
    int radius,
    cv::Point3f& xyz)
{
    cv::Vec3d sum(0.0, 0.0, 0.0);
    int samples = 0;

    const int center_x = static_cast<int>(std::round(center.x));
    const int center_y = static_cast<int>(std::round(center.y));

    for (int y = center_y - radius; y <= center_y + radius; ++y)
    {
        if (y < 0 || y >= xyz_mm.rows)
        {
            continue;
        }

        for (int x = center_x - radius; x <= center_x + radius; ++x)
        {
            if (x < 0 || x >= xyz_mm.cols)
            {
                continue;
            }

            const cv::Vec3f p = xyz_mm.at<cv::Vec3f>(y, x);
            if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2]))
            {
                continue;
            }

            if (p[2] <= 0.0f)
            {
                continue;
            }

            sum += cv::Vec3d(p[0], p[1], p[2]);
            ++samples;
        }
    }

    if (samples == 0)
    {
        return false;
    }

    sum *= 1.0 / static_cast<double>(samples);
    xyz = cv::Point3f(
        static_cast<float>(sum[0]),
        static_cast<float>(sum[1]),
        static_cast<float>(sum[2])
    );

    return true;
}

double ComputeReprojectionError(
    const std::vector<cv::Point3f>& object_points,
    const std::vector<cv::Point2f>& image_points,
    const cv::Mat& camera_matrix,
    const cv::Mat& dist_coeffs,
    const cv::Mat& rvec,
    const cv::Mat& tvec)
{
    std::vector<cv::Point2f> projected;
    cv::projectPoints(object_points, rvec, tvec, camera_matrix, dist_coeffs, projected);

    double total_squared_error = 0.0;
    for (std::size_t i = 0; i < image_points.size(); ++i)
    {
        const cv::Point2f delta = projected[i] - image_points[i];
        total_squared_error += delta.dot(delta);
    }

    return std::sqrt(total_squared_error / static_cast<double>(image_points.size()));
}

bool SaveExtrinsics(
    const std::string& path,
    const Options& options,
    const cv::Mat& rgb_camera_matrix,
    const cv::Mat& rgb_dist_coeffs,
    const cv::Mat& ir_camera_matrix,
    const cv::Mat& ir_dist_coeffs,
    const cv::Mat& rvec,
    const cv::Mat& tvec,
    double reprojection_error,
    const std::vector<cv::Point3f>& object_points,
    const std::vector<cv::Point2f>& rgb_points,
    const std::vector<cv::Point2f>& ir_points)
{
    cv::Mat rotation_matrix;
    cv::Rodrigues(rvec, rotation_matrix);

    cv::FileStorage fs(path, cv::FileStorage::WRITE);
    if (!fs.isOpened())
    {
        std::cerr << "Failed to open output file: " << path << std::endl;
        return false;
    }

    fs << "description"
       << (options.photoneo_ply_path.empty()
            ? "Kinect depth/IR camera to RGB camera extrinsics"
            : "Photoneo depth camera to RGB camera extrinsics");
    fs << "rgb_image" << options.rgb_path;
    if (!options.photoneo_ply_path.empty())
    {
        fs << "photoneo_ply" << options.photoneo_ply_path;
    }
    else
    {
        fs << "ir_image" << options.ir_path;
        fs << "depth_image" << options.depth_path;
    }
    fs << "depth_units" << (options.depth_is_meters ? "meters" : "millimeters");
    fs << "units" << "millimeters";
    fs << "board_cols" << options.board_cols;
    fs << "board_rows" << options.board_rows;
    fs << "rgb_camera_matrix" << rgb_camera_matrix;
    fs << "rgb_distortion_coefficients" << rgb_dist_coeffs;
    if (!ir_camera_matrix.empty())
    {
        fs << "ir_camera_matrix" << ir_camera_matrix;
        fs << "ir_distortion_coefficients" << ir_dist_coeffs;
    }
    fs << "rotation_vector" << rvec;
    fs << "rotation_matrix" << rotation_matrix;
    fs << "translation_vector" << tvec;
    fs << "rvec_depth_to_rgb" << rvec;
    fs << "rotation_matrix_depth_to_rgb" << rotation_matrix;
    fs << "translation_vector_depth_to_rgb" << tvec;
    fs << "reprojection_error_pixels" << reprojection_error;
    fs << "object_points_depth_mm" << object_points;
    fs << "rgb_image_points" << rgb_points;
    fs << "ir_image_points" << ir_points;

    return true;
}

int main(int argc, char* argv[])
{
    const auto program_start = std::chrono::steady_clock::now();

    Options options;
    if (!ParseOptions(argc, argv, options))
    {
        return 1;
    }

    const bool use_photoneo_ply = !options.photoneo_ply_path.empty();

    cv::Mat rgb_camera_matrix;
    cv::Mat rgb_dist_coeffs;
    cv::Mat ir_camera_matrix;
    cv::Mat ir_dist_coeffs;

    if (!LoadIntrinsics(options.rgb_intrinsics_path, rgb_camera_matrix, rgb_dist_coeffs))
    {
        return 1;
    }

    if (!use_photoneo_ply &&
        !LoadIntrinsics(options.ir_intrinsics_path, ir_camera_matrix, ir_dist_coeffs))
    {
        return 1;
    }

    cv::Mat rgb_image = cv::imread(options.rgb_path, cv::IMREAD_UNCHANGED);

    if (rgb_image.empty())
    {
        std::cerr << "Failed to load RGB image: " << options.rgb_path << std::endl;
        return 1;
    }

    cv::Mat sensor_image;
    cv::Mat xyz_mm;

    std::cout << "RGB image: " << rgb_image.cols << " x " << rgb_image.rows
              << " " << CvTypeToString(rgb_image.type()) << std::endl;

    if (use_photoneo_ply)
    {
        PhotoneoFrame photoneo_frame;
        if (!LoadPhotoneoPlyFrame(options.photoneo_ply_path, photoneo_frame))
        {
            return 1;
        }

        sensor_image = photoneo_frame.texture_image;
        xyz_mm = photoneo_frame.xyz_mm;

        std::cout << "Photoneo PLY: " << options.photoneo_ply_path << std::endl;
        std::cout << "Photoneo texture image: " << sensor_image.cols << " x "
                  << sensor_image.rows << " " << CvTypeToString(sensor_image.type()) << std::endl;
        std::cout << "Photoneo XYZ image: " << xyz_mm.cols << " x "
                  << xyz_mm.rows << " " << CvTypeToString(xyz_mm.type()) << std::endl;
    }
    else
    {
        cv::Mat ir_image = cv::imread(options.ir_path, cv::IMREAD_UNCHANGED);
        cv::Mat depth_image = cv::imread(options.depth_path, cv::IMREAD_UNCHANGED);

        if (ir_image.empty())
        {
            std::cerr << "Failed to load IR image: " << options.ir_path << std::endl;
            return 1;
        }

        if (depth_image.empty())
        {
            std::cerr << "Failed to load depth image: " << options.depth_path << std::endl;
            return 1;
        }

        if (ir_image.size() != depth_image.size())
        {
            std::cerr << "IR and depth image sizes must match." << std::endl;
            return 1;
        }

        sensor_image = ir_image;

        std::cout << "IR image: " << sensor_image.cols << " x " << sensor_image.rows
                  << " " << CvTypeToString(sensor_image.type()) << std::endl;
        std::cout << "Depth image: " << depth_image.cols << " x " << depth_image.rows
                  << " " << CvTypeToString(depth_image.type()) << std::endl;
        std::cout << "Depth units: "
                  << (options.depth_is_meters ? "meters" : "millimeters")
                  << std::endl;

        if (!ConvertDepthToXyzMm(depth_image, ir_camera_matrix, options.depth_is_meters, xyz_mm))
        {
            return 1;
        }
    }

    const cv::Size pattern_size(options.board_cols, options.board_rows);

    std::vector<cv::Point2f> sensor_centers;
    std::vector<cv::Point2f> rgb_centers;
    cv::Mat sensor_debug;
    cv::Mat rgb_debug;

    const auto detection_start = std::chrono::steady_clock::now();
    const bool found_sensor = IndexCalibrationCircles(sensor_image, pattern_size, sensor_centers, &sensor_debug);
    const bool found_rgb = IndexCalibrationCircles(rgb_image, pattern_size, rgb_centers, &rgb_debug);
    const std::chrono::duration<double> detection_time =
        std::chrono::steady_clock::now() - detection_start;

    std::cout << (use_photoneo_ply ? "Photoneo" : "IR")
              << " circles found: " << (found_sensor ? "yes" : "no")
              << " (" << sensor_centers.size() << ")" << std::endl;
    std::cout << "RGB circles found: " << (found_rgb ? "yes" : "no")
              << " (" << rgb_centers.size() << ")" << std::endl;
    std::cout << "Target detection time: "
              << detection_time.count() << " s" << std::endl;

    if (!options.debug_prefix.empty())
    {
        cv::imwrite(options.debug_prefix + (use_photoneo_ply ? "_photoneo.png" : "_ir.png"), sensor_debug);
        cv::imwrite(options.debug_prefix + "_rgb.png", rgb_debug);
    }

    if (options.show)
    {
        cv::namedWindow(use_photoneo_ply ? "Photoneo detected circles" : "IR detected circles",
                        cv::WINDOW_NORMAL);
        cv::namedWindow("RGB detected circles", cv::WINDOW_NORMAL);
        cv::imshow(use_photoneo_ply ? "Photoneo detected circles" : "IR detected circles",
                   sensor_debug);
        cv::imshow("RGB detected circles", rgb_debug);
        cv::waitKey(0);
    }

    const std::size_t expected_count =
        static_cast<std::size_t>(options.board_cols * options.board_rows);

    if (!found_sensor || !found_rgb)
    {
        std::cerr << "Could not detect the circle grid in both images." << std::endl;
        return 1;
    }

    if (sensor_centers.size() != expected_count || rgb_centers.size() != expected_count)
    {
        std::cerr
            << "Wrong number of circles. Expected " << expected_count
            << ", got " << (use_photoneo_ply ? "Photoneo=" : "IR=") << sensor_centers.size()
            << " RGB=" << rgb_centers.size() << std::endl;
        return 1;
    }

    if (sensor_centers.size() != rgb_centers.size())
    {
        std::cerr << "Sensor and RGB circle counts do not match." << std::endl;
        return 1;
    }

    std::vector<cv::Point3f> object_points_depth_mm;
    std::vector<cv::Point2f> rgb_image_points;
    std::vector<cv::Point2f> used_ir_points;

    object_points_depth_mm.reserve(sensor_centers.size());
    rgb_image_points.reserve(rgb_centers.size());
    used_ir_points.reserve(sensor_centers.size());

    for (std::size_t i = 0; i < sensor_centers.size(); ++i)
    {
        cv::Point3f xyz;
        if (!SampleXyzAroundPoint(xyz_mm, sensor_centers[i], options.sample_radius, xyz))
        {
            std::cerr
                << "Skipping circle " << i
                << " because no valid depth exists near sensor pixel "
                << sensor_centers[i] << std::endl;
            continue;
        }

        object_points_depth_mm.push_back(xyz);
        rgb_image_points.push_back(rgb_centers[i]);
        used_ir_points.push_back(sensor_centers[i]);

        std::cout
            << i << (use_photoneo_ply ? " Photoneo " : " IR ") << sensor_centers[i]
            << " XYZ(mm) " << xyz
            << " RGB " << rgb_centers[i] << std::endl;
    }

    if (object_points_depth_mm.size() < 6)
    {
        std::cerr
            << "Need at least 6 valid 3D/2D correspondences, got "
            << object_points_depth_mm.size() << std::endl;
        return 1;
    }

    cv::Mat rotation_vector;
    cv::Mat translation_vector;

    const auto extrinsic_start = std::chrono::steady_clock::now();
    const bool success = cv::solvePnP(
        object_points_depth_mm,
        rgb_image_points,
        rgb_camera_matrix,
        rgb_dist_coeffs,
        rotation_vector,
        translation_vector,
        false,
        cv::SOLVEPNP_ITERATIVE
    );
    const std::chrono::duration<double> extrinsic_time =
        std::chrono::steady_clock::now() - extrinsic_start;

    std::cout << "Target-based extrinsic parameter estimation time: "
              << extrinsic_time.count() << " s" << std::endl;

    if (!success)
    {
        std::cerr << "solvePnP failed." << std::endl;
        return 1;
    }

    const double reprojection_error = ComputeReprojectionError(
        object_points_depth_mm,
        rgb_image_points,
        rgb_camera_matrix,
        rgb_dist_coeffs,
        rotation_vector,
        translation_vector
    );

    cv::Mat rotation_matrix;
    cv::Rodrigues(rotation_vector, rotation_matrix);

    std::cout << "rotation_vector:\n" << rotation_vector << std::endl;
    std::cout << "translation_vector mm:\n" << translation_vector << std::endl;
    std::cout << "rotation_matrix:\n" << rotation_matrix << std::endl;
    std::cout << "RMS reprojection error px: "
              << reprojection_error << std::endl;

    if (!SaveExtrinsics(
            options.output_path,
            options,
            rgb_camera_matrix,
            rgb_dist_coeffs,
            ir_camera_matrix,
            ir_dist_coeffs,
            rotation_vector,
            translation_vector,
            reprojection_error,
            object_points_depth_mm,
            rgb_image_points,
            used_ir_points))
    {
        return 1;
    }

    std::cout << "Saved extrinsics: " << options.output_path << std::endl;
    const std::chrono::duration<double> total_program_time =
        std::chrono::steady_clock::now() - program_start;
    std::cout << "Total target-based extrinsic calibration program time: "
              << total_program_time.count() << " s" << std::endl;
    return 0;
}
