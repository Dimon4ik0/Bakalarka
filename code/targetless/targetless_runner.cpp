#include "targetlessMethod.h"

#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

struct Options
{
    std::string rgb_path = "captures/rgb_04.png";
    std::string sensor_path = "captures/registered_rgb_04.png";
    std::string depth_path = "captures/depth_04.tiff";
    std::string xyz_path;
    std::string ply_path;
    std::string saved_data_dir;
    std::string saved_data_prefix;
    std::string saved_data_index;
    std::string bayer_pattern;
    std::string rgb_intrinsics_path = "out_camera_data.xml";
    std::string depth_intrinsics_path = "out_ir_camera_data.xml";
    std::string output_path = "captures/targetless_depth_to_rgb_04.xml";
    bool depth_is_meters = false;
    bool capture_mode = false;
    bool sensor_path_set = false;
    bool output_path_set = false;
    bool rgb_intrinsics_path_set = false;
    bool estimate_rgb_intrinsics = false;
    bool show_help = false;
};

struct PlyProperty
{
    std::string type;
    std::string name;
    std::size_t offset = 0;
    std::size_t size = 0;
};

struct OrderedPlyFrame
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
        "'. Use RGGB, BGGR, GRBG, or GBRG.");
}

cv::Mat LoadRgbImageForTargetless(const std::string& path,
                                  const std::string& bayer_pattern)
{
    cv::Mat raw = cv::imread(path, cv::IMREAD_UNCHANGED);
    if (raw.empty())
    {
        return raw;
    }

    if (bayer_pattern.empty())
    {
        return raw;
    }

    if (raw.channels() != 1)
    {
        std::cerr << "Ignoring --bayer because RGB image already has "
                  << raw.channels() << " channels." << std::endl;
        return raw;
    }

    cv::Mat demosaiced;
    cv::demosaicing(raw, demosaiced, BayerPatternToOpenCvCode(bayer_pattern));
    return demosaiced;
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
    options.sensor_path = "captures/registered_rgb_" + id + ".png";
    options.depth_path = "captures/depth_" + id + ".tiff";
    if (!options.estimate_rgb_intrinsics && !options.rgb_intrinsics_path_set)
    {
        options.rgb_intrinsics_path = "kinect_rgb_intrinsics.xml";
    }
    options.depth_intrinsics_path = "kinect_ir_intrinsics.xml";
    options.xyz_path.clear();
    options.ply_path.clear();
    options.output_path = "captures/targetless_depth_to_rgb_" + id + ".xml";
    options.capture_mode = true;
    options.sensor_path_set = true;
}

void ApplySavedDataPaths(Options& options)
{
    if (options.saved_data_dir.empty())
    {
        return;
    }

    fs::path dir(options.saved_data_dir);
    if (!fs::exists(dir))
    {
        const fs::path captures_relative = fs::path("captures") / dir;
        if (fs::exists(captures_relative))
        {
            dir = captures_relative;
        }
    }

    if (options.saved_data_prefix.empty() && !options.saved_data_index.empty())
    {
        const std::string snimka_prefix = "snimka-0-" + options.saved_data_index;
        const std::string capture_prefix = "capture-0-" + options.saved_data_index;

        if (fs::exists(dir / (snimka_prefix + "-PHOTONEO-POINTCLOUD.ply")))
        {
            options.saved_data_prefix = snimka_prefix;
        }
        else
        {
            options.saved_data_prefix = capture_prefix;
        }
    }

    if (options.saved_data_prefix.empty())
    {
        if (fs::exists(dir / "snimka-0-0-PHOTONEO-POINTCLOUD.ply"))
        {
            options.saved_data_prefix = "snimka-0-0";
        }
        else
        {
            options.saved_data_prefix = "capture-0-0";
        }
    }

    const std::string& prefix = options.saved_data_prefix;
    options.saved_data_dir = dir.string();

    const fs::path corrected_rgb = dir / (prefix + "-RGB-RAW_corrected.tif");
    const fs::path raw_rgb = dir / (prefix + "-RGB-RAW.tif");

    options.rgb_path = fs::exists(corrected_rgb)
        ? corrected_rgb.string()
        : raw_rgb.string();
    options.sensor_path = (dir / (prefix + "-PHOTONEO-TEXTURE.tif")).string();
    options.ply_path = (dir / (prefix + "-PHOTONEO-POINTCLOUD.ply")).string();
    options.depth_path.clear();
    options.xyz_path.clear();
    if (!options.output_path_set)
    {
        options.output_path = (dir / (prefix + "_targetless_depth_to_rgb.xml")).string();
    }
    options.sensor_path_set = true;
    if (options.bayer_pattern.empty())
    {
        options.bayer_pattern = "RGGB";
    }
}

void PrintUsage(const char* argv0)
{
    std::cout
        << "Usage:\n"
        << "  " << argv0 << " --capture 04\n\n"
        << "  " << argv0
        << " --rgb captures/rgb_04.png"
        << " --sensor captures/registered_rgb_04.png"
        << " --depth captures/depth_04.tiff"
        << " --depth-intrinsics kinect_ir_intrinsics.xml"
        << " --out captures/targetless_depth_to_rgb_04.xml\n\n"
        << "  " << argv0
        << " --rgb captures/RGB_snimky/snimka1.tif"
        << " --ply captures/photoneosnimka1/photoneosnimka1.ply"
        << " --out captures/photoneo_targetless_to_rgb_01.xml\n\n"
        << "  " << argv0
        << " --saved-data captures/saved_data --saved-index 5"
        << " --bayer RGGB\n\n"
        << "  " << argv0
        << " --rgb rgb.png --sensor texture_or_ir.tiff --xyz organized_xyz.yml\n\n"
        << "Options:\n"
        << "  --capture N              Use captures/rgb_N.png, registered_rgb_N.png, depth_N.tiff.\n"
        << "  --rgb FILE               RGB image.\n"
        << "  --sensor FILE            IR/texture image aligned with XYZ.\n"
        << "  --depth FILE             Single-channel depth image used to compute XYZ.\n"
        << "  --xyz FILE               Organized XYZ image/matrix aligned with --sensor.\n"
        << "  --ply FILE               Ordered binary PLY with width/height and texture/color.\n"
        << "  --saved-data DIR         Use DIR/snimka-0-N or DIR/capture-0-N files.\n"
        << "  --saved-index N          Select snimka-0-N when present, else capture-0-N. Default: 0\n"
        << "  --saved-prefix PREFIX    Select explicit saved_data prefix, e.g. snimka-0-5.\n"
        << "  --bayer PATTERN          Demosaic single-channel RGB RAW as RGGB/BGGR/GRBG/GBRG.\n"
        << "                           --saved-data defaults to RGGB.\n"
        << "  --rgb-intrinsics FILE    RGB intrinsics XML/YAML. Default: out_camera_data.xml\n"
        << "                           Use auto to search files, estimate/targetless to self-calibrate.\n"
        << "  --depth-intrinsics FILE  Depth/IR intrinsics for --depth. Default: out_ir_camera_data.xml\n"
        << "  --out FILE               Output extrinsics XML/YAML.\n"
        << "  --meters                 Depth image stores meters.\n"
        << "  --millimeters            Depth image stores millimeters. Default.\n";
}

bool ParseOptions(int argc, char* argv[], Options& options)
{
    for (int i = 1; i < argc; ++i)
    {
        const std::string arg = argv[i];

        if ((arg == "--capture" || arg == "-c") && i + 1 < argc)
        {
            ApplyCapturePaths(options, argv[++i]);
        }
        else if (arg == "--rgb" && i + 1 < argc)
        {
            options.rgb_path = argv[++i];
        }
        else if (arg == "--sensor" && i + 1 < argc)
        {
            options.sensor_path = argv[++i];
            options.sensor_path_set = true;
        }
        else if (arg == "--depth" && i + 1 < argc)
        {
            options.depth_path = argv[++i];
            options.xyz_path.clear();
            options.ply_path.clear();
        }
        else if (arg == "--xyz" && i + 1 < argc)
        {
            options.xyz_path = argv[++i];
            options.depth_path.clear();
            options.ply_path.clear();
        }
        else if ((arg == "--ply" || arg == "--photoneo-ply") && i + 1 < argc)
        {
            options.ply_path = argv[++i];
            options.depth_path.clear();
            options.xyz_path.clear();
        }
        else if (arg == "--saved-data" && i + 1 < argc)
        {
            options.saved_data_dir = argv[++i];
        }
        else if (arg == "--saved-index" && i + 1 < argc)
        {
            options.saved_data_index = argv[++i];
            options.saved_data_prefix.clear();
        }
        else if (arg == "--saved-prefix" && i + 1 < argc)
        {
            options.saved_data_prefix = argv[++i];
        }
        else if ((arg == "--bayer" || arg == "--bayer-pattern" || arg == "--demosaic") &&
                 i + 1 < argc)
        {
            options.bayer_pattern = argv[++i];
        }
        else if (arg == "--rgb-intrinsics" && i + 1 < argc)
        {
            options.rgb_intrinsics_path = argv[++i];
            const std::string mode = ToLower(options.rgb_intrinsics_path);
            if (mode == "estimate" || mode == "targetless" ||
                mode == "self" || mode == "none")
            {
                options.estimate_rgb_intrinsics = true;
                options.rgb_intrinsics_path.clear();
                options.rgb_intrinsics_path_set = false;
            }
            else
            {
                options.estimate_rgb_intrinsics = false;
                options.rgb_intrinsics_path_set = true;
            }
        }
        else if (arg == "--estimate-rgb-intrinsics")
        {
            options.estimate_rgb_intrinsics = true;
            options.rgb_intrinsics_path.clear();
            options.rgb_intrinsics_path_set = false;
        }
        else if (arg == "--depth-intrinsics" && i + 1 < argc)
        {
            options.depth_intrinsics_path = argv[++i];
        }
        else if ((arg == "--out" || arg == "-o") && i + 1 < argc)
        {
            options.output_path = argv[++i];
            options.output_path_set = true;
        }
        else if (arg == "--meters")
        {
            options.depth_is_meters = true;
        }
        else if (arg == "--millimeters")
        {
            options.depth_is_meters = false;
        }
        else if (arg == "--help" || arg == "-h")
        {
            options.show_help = true;
            return true;
        }
        else
        {
            std::cerr << "Unknown or incomplete option: " << arg << std::endl;
            PrintUsage(argv[0]);
            return false;
        }
    }

    ApplySavedDataPaths(options);

    if (options.rgb_path.empty())
    {
        std::cerr << "Missing --rgb path." << std::endl;
        return false;
    }

    if (options.ply_path.empty() && options.sensor_path.empty())
    {
        std::cerr << "Missing --sensor path." << std::endl;
        return false;
    }

    if (options.ply_path.empty() && options.xyz_path.empty() && options.depth_path.empty())
    {
        std::cerr << "Provide one of --depth, --xyz, or --ply." << std::endl;
        return false;
    }

    return true;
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

bool LoadIntrinsics(const std::string& path,
                    cv::Mat& camera_matrix,
                    cv::Mat& dist_coeffs,
                    cv::Size* image_size = nullptr)
{
    cv::FileStorage fs(path, cv::FileStorage::READ);
    if (!fs.isOpened())
    {
        std::cerr << "Failed to open intrinsics file: " << path << std::endl;
        return false;
    }

    int image_width = 0;
    int image_height = 0;
    fs["image_width"] >> image_width;
    fs["image_height"] >> image_height;
    if (image_size != nullptr)
    {
        *image_size = cv::Size(image_width, image_height);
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
        fs["dist_coeffs"] >> dist_coeffs;
    }
    if (dist_coeffs.empty())
    {
        fs["distCoeffs"] >> dist_coeffs;
    }
    if (dist_coeffs.empty())
    {
        fs["D"] >> dist_coeffs;
    }

    camera_matrix = NormalizeCameraMatrix(camera_matrix);
    dist_coeffs = NormalizeDistCoeffs(dist_coeffs);

    if (camera_matrix.empty())
    {
        std::cerr << "No valid camera matrix found in: " << path << std::endl;
        return false;
    }

    return true;
}

bool ValidateIntrinsicsImageSize(const std::string& label,
                                 const std::string& path,
                                 const cv::Size& intrinsics_size,
                                 const cv::Size& image_size)
{
    if (intrinsics_size.width <= 0 || intrinsics_size.height <= 0)
    {
        return true;
    }

    if (intrinsics_size == image_size)
    {
        return true;
    }

    std::cerr << label << " intrinsics/image size mismatch:\n"
              << "  intrinsics file: " << path << "\n"
              << "  intrinsics size: " << intrinsics_size.width << "x"
              << intrinsics_size.height << "\n"
              << "  image size:      " << image_size.width << "x"
              << image_size.height << "\n"
              << "Use intrinsics calibrated for this exact image stream."
              << std::endl;
    return false;
}

void AddUniquePath(std::vector<std::string>& paths, const fs::path& path)
{
    if (path.empty())
    {
        return;
    }

    const std::string value = path.lexically_normal().string();
    if (value.empty())
    {
        return;
    }

    if (std::find(paths.begin(), paths.end(), value) == paths.end())
    {
        paths.push_back(value);
    }
}

std::vector<std::string> BuildRgbIntrinsicsCandidates(const Options& options)
{
    std::vector<std::string> candidates;

    if (!options.rgb_intrinsics_path.empty() &&
        ToLower(options.rgb_intrinsics_path) != "auto")
    {
        AddUniquePath(candidates, options.rgb_intrinsics_path);
    }

    const std::vector<std::string> common_names = {
        "out_camera_data.xml",
        "rgb_intrinsics.xml",
        "camera_intrinsics.xml",
        "kinect_rgb_intrinsics.xml"
    };

    for (const std::string& name : common_names)
    {
        AddUniquePath(candidates, name);
    }

    fs::path root = fs::path(options.rgb_path).parent_path();
    for (int depth = 0; depth < 4 && !root.empty(); ++depth)
    {
        for (const std::string& name : common_names)
        {
            AddUniquePath(candidates, root / name);
        }
        root = root.parent_path();
    }

    return candidates;
}

bool LoadRgbIntrinsicsForImage(Options& options,
                               const cv::Size& rgb_image_size,
                               cv::Mat& camera_matrix,
                               cv::Mat& dist_coeffs,
                               cv::Size& intrinsics_size)
{
    const bool explicit_path = options.rgb_intrinsics_path_set &&
        ToLower(options.rgb_intrinsics_path) != "auto";

    if (explicit_path)
    {
        if (!LoadIntrinsics(options.rgb_intrinsics_path,
                            camera_matrix,
                            dist_coeffs,
                            &intrinsics_size))
        {
            return false;
        }

        return ValidateIntrinsicsImageSize("RGB",
                                           options.rgb_intrinsics_path,
                                           intrinsics_size,
                                           rgb_image_size);
    }

    std::vector<std::string> tried;
    for (const std::string& candidate : BuildRgbIntrinsicsCandidates(options))
    {
        if (!fs::exists(candidate))
        {
            continue;
        }

        tried.push_back(candidate);
        cv::Mat candidate_camera_matrix;
        cv::Mat candidate_dist_coeffs;
        cv::Size candidate_image_size;
        if (!LoadIntrinsics(candidate,
                            candidate_camera_matrix,
                            candidate_dist_coeffs,
                            &candidate_image_size))
        {
            continue;
        }

        if (candidate_image_size.width > 0 &&
            candidate_image_size.height > 0 &&
            candidate_image_size != rgb_image_size)
        {
            std::cout << "Skipping RGB intrinsics candidate with different image size: "
                      << candidate << " (" << candidate_image_size.width << "x"
                      << candidate_image_size.height << ")" << std::endl;
            continue;
        }

        camera_matrix = candidate_camera_matrix;
        dist_coeffs = candidate_dist_coeffs;
        intrinsics_size = candidate_image_size;
        options.rgb_intrinsics_path = candidate;
        std::cout << "Auto-selected RGB intrinsics: " << candidate << std::endl;
        return true;
    }

    std::cerr << "Could not auto-find RGB intrinsics for image size "
              << rgb_image_size.width << "x" << rgb_image_size.height << "." << std::endl;
    if (!tried.empty())
    {
        std::cerr << "Tried readable intrinsics files:" << std::endl;
        for (const std::string& candidate : tried)
        {
            std::cerr << "  " << candidate << std::endl;
        }
    }
    else
    {
        std::cerr << "No candidate intrinsics XML/YAML files were found." << std::endl;
    }
    std::cerr << "Run find_intrinsics_rgb first, or pass --rgb-intrinsics FILE." << std::endl;
    return false;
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
    const std::size_t pos = line.find(label);
    if (pos == std::string::npos)
    {
        return false;
    }

    char* end = nullptr;
    const long parsed = std::strtol(line.c_str() + pos + label.size(), &end, 10);
    if (end == line.c_str() + pos + label.size() || parsed <= 0)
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

bool LoadOrderedBinaryPly(const std::string& path, OrderedPlyFrame& frame)
{
    std::ifstream input(path, std::ios::binary);
    if (!input)
    {
        std::cerr << "Failed to open PLY: " << path << std::endl;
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
        std::cerr << "PLY must be ordered binary_little_endian with vertex data." << std::endl;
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
        std::cerr << "PLY is missing ordered Width/Height metadata." << std::endl;
        return false;
    }

    if (static_cast<std::size_t>(width) * static_cast<std::size_t>(height) != vertex_count)
    {
        std::cerr << "PLY width*height does not match vertex count." << std::endl;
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
        std::cerr << "PLY is missing x/y/z vertex properties." << std::endl;
        return false;
    }

    const bool has_texture =
        tex_r_property != nullptr && tex_g_property != nullptr && tex_b_property != nullptr;
    const bool has_color =
        red_property != nullptr && green_property != nullptr && blue_property != nullptr;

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
                ReadPlyScalarAsFloat(record, *z_property));

            if (!std::isfinite(xyz[0]) || !std::isfinite(xyz[1]) ||
                !std::isfinite(xyz[2]) || xyz[2] <= 0.0f)
            {
                xyz = cv::Vec3f(
                    std::numeric_limits<float>::quiet_NaN(),
                    std::numeric_limits<float>::quiet_NaN(),
                    std::numeric_limits<float>::quiet_NaN());
            }

            float intensity = 0.0f;
            if (has_texture)
            {
                intensity =
                    0.299f * ReadPlyScalarAsFloat(record, *tex_r_property) +
                    0.587f * ReadPlyScalarAsFloat(record, *tex_g_property) +
                    0.114f * ReadPlyScalarAsFloat(record, *tex_b_property);
            }
            else if (has_color)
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

cv::Mat LoadXyzMat(const std::string& path)
{
    const fs::path input_path(path);
    const std::string extension = input_path.extension().string();

    if (extension == ".ply" || extension == ".PLY")
    {
        OrderedPlyFrame frame;
        if (LoadOrderedBinaryPly(path, frame))
        {
            return frame.xyz_mm;
        }

        return cv::Mat();
    }

    cv::Mat xyz = cv::imread(path, cv::IMREAD_UNCHANGED);
    if (!xyz.empty())
    {
        cv::Mat xyz32;
        xyz.convertTo(xyz32, CV_32FC3);
        return xyz32;
    }

    cv::FileStorage fs(path, cv::FileStorage::READ);
    if (!fs.isOpened())
    {
        return cv::Mat();
    }

    const char* keys[] = {"xyz_mm", "xyz", "XYZ", "points", "point_cloud"};
    for (const char* key : keys)
    {
        fs[key] >> xyz;
        if (!xyz.empty())
        {
            cv::Mat xyz32;
            xyz.convertTo(xyz32, CV_32FC3);
            return xyz32;
        }
    }

    return cv::Mat();
}

bool DepthToXyzMm(const cv::Mat& depth_image_in,
                  const cv::Mat& depth_camera_matrix,
                  bool depth_is_meters,
                  cv::Mat& xyz_mm)
{
    if (depth_image_in.empty() || depth_image_in.channels() != 1)
    {
        std::cerr << "Depth image must be non-empty and single-channel." << std::endl;
        return false;
    }

    const double fx = depth_camera_matrix.at<double>(0, 0);
    const double fy = depth_camera_matrix.at<double>(1, 1);
    const double cx = depth_camera_matrix.at<double>(0, 2);
    const double cy = depth_camera_matrix.at<double>(1, 2);

    if (std::abs(fx) < 1e-9 || std::abs(fy) < 1e-9)
    {
        std::cerr << "Depth camera matrix has zero focal length." << std::endl;
        return false;
    }

    cv::Mat depth_image;
    depth_image_in.convertTo(depth_image, CV_32F);

    xyz_mm = cv::Mat(depth_image.rows, depth_image.cols, CV_32FC3);

    for (int row = 0; row < depth_image.rows; ++row)
    {
        const float* depth_row = depth_image.ptr<float>(row);
        cv::Vec3f* xyz_row = xyz_mm.ptr<cv::Vec3f>(row);

        for (int col = 0; col < depth_image.cols; ++col)
        {
            const float z_raw = depth_row[col];
            const float z_mm = depth_is_meters ? z_raw * 1000.0f : z_raw;

            if (!std::isfinite(z_mm) || z_mm <= 0.0f ||
                z_mm < 300.0f || z_mm > 8000.0f)
            {
                xyz_row[col] = cv::Vec3f(
                    std::numeric_limits<float>::quiet_NaN(),
                    std::numeric_limits<float>::quiet_NaN(),
                    std::numeric_limits<float>::quiet_NaN());
                continue;
            }

            const float x_mm = static_cast<float>((col - cx) * z_mm / fx);
            const float y_mm = static_cast<float>((row - cy) * z_mm / fy);
            xyz_row[col] = cv::Vec3f(x_mm, y_mm, z_mm);
        }
    }

    return true;
}

double ComputeRmsReprojectionError(const std::vector<cv::Point3f>& object_points,
                                   const std::vector<cv::Point2f>& image_points,
                                   const cv::Mat& camera_matrix,
                                   const cv::Mat& dist_coeffs,
                                   const cv::Mat& rvec,
                                   const cv::Mat& tvec)
{
    if (object_points.empty() || object_points.size() != image_points.size())
    {
        return std::numeric_limits<double>::infinity();
    }

    std::vector<cv::Point2f> projected;
    cv::projectPoints(object_points, rvec, tvec, camera_matrix, dist_coeffs, projected);

    double squared_sum = 0.0;
    for (std::size_t i = 0; i < projected.size(); ++i)
    {
        const cv::Point2f delta = projected[i] - image_points[i];
        squared_sum += delta.dot(delta);
    }

    return std::sqrt(squared_sum / static_cast<double>(projected.size()));
}

bool SaveExtrinsics(const Options& options,
                    const cv::Mat& rgb_camera_matrix,
                    const cv::Mat& rgb_dist_coeffs,
                    const cv::Mat& depth_camera_matrix,
                    const cv::Mat& depth_dist_coeffs,
                    const cv::Mat& rvec,
                    const cv::Mat& tvec,
                    double rms_reprojection_error,
                    const std::vector<cv::Point2f>& rgb_points,
                    const std::vector<cv::Point3f>& object_points)
{
    cv::Mat rotation_matrix;
    cv::Rodrigues(rvec, rotation_matrix);

    cv::FileStorage fs(options.output_path, cv::FileStorage::WRITE);
    if (!fs.isOpened())
    {
        std::cerr << "Failed to open output file: " << options.output_path << std::endl;
        return false;
    }

    fs << "description" << "Targetless depth/XYZ-to-RGB intrinsics and extrinsics";
    fs << "rgb_image" << options.rgb_path;
    if (!options.ply_path.empty())
    {
        fs << "ply_path" << options.ply_path;
    }
    if (options.sensor_path_set && !options.sensor_path.empty())
    {
        fs << "sensor_image" << options.sensor_path;
    }
    if (!options.depth_path.empty())
    {
        fs << "depth_image" << options.depth_path;
        fs << "depth_units" << (options.depth_is_meters ? "meters" : "millimeters");
        fs << "depth_intrinsics_path" << options.depth_intrinsics_path;
    }
    if (!options.xyz_path.empty())
    {
        fs << "xyz_path" << options.xyz_path;
    }

    fs << "units" << "millimeters";
    fs << "rgb_intrinsics_path"
       << (options.estimate_rgb_intrinsics ? "estimated_targetless"
                                           : options.rgb_intrinsics_path);
    fs << "rgb_intrinsics_estimated_targetless"
       << static_cast<int>(options.estimate_rgb_intrinsics);
    fs << "rgb_camera_matrix" << rgb_camera_matrix;
    fs << "rgb_distortion_coefficients" << rgb_dist_coeffs;

    if (!depth_camera_matrix.empty())
    {
        fs << "depth_camera_matrix" << depth_camera_matrix;
        fs << "depth_distortion_coefficients" << depth_dist_coeffs;
    }

    fs << "rvec_depth_to_rgb" << rvec;
    fs << "rotation_vector" << rvec;
    fs << "rotation_matrix_depth_to_rgb" << rotation_matrix;
    fs << "rotation_matrix" << rotation_matrix;
    fs << "translation_vector_depth_to_rgb" << tvec;
    fs << "translation_vector" << tvec;
    fs << "rms_reprojection_error_pixels" << rms_reprojection_error;
    fs << "targetless_inlier_count" << static_cast<int>(object_points.size());
    fs << "object_points_depth_mm" << object_points;
    fs << "rgb_image_points" << rgb_points;

    return true;
}

int main(int argc, char* argv[])
{
    Options options;
    if (!ParseOptions(argc, argv, options))
    {
        return 1;
    }
    if (options.show_help)
    {
        PrintUsage(argv[0]);
        return 0;
    }

    cv::Mat rgb_image;
    try
    {
        rgb_image = LoadRgbImageForTargetless(options.rgb_path, options.bayer_pattern);
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << std::endl;
        return 1;
    }
    if (rgb_image.empty())
    {
        std::cerr << "Failed to load RGB image: " << options.rgb_path << std::endl;
        return 1;
    }

    cv::Mat rgb_camera_matrix;
    cv::Mat rgb_dist_coeffs;
    if (!options.estimate_rgb_intrinsics)
    {
        cv::Size rgb_intrinsics_size;
        if (!LoadRgbIntrinsicsForImage(options,
                                       rgb_image.size(),
                                       rgb_camera_matrix,
                                       rgb_dist_coeffs,
                                       rgb_intrinsics_size))
        {
            return 1;
        }
    }

    cv::Mat sensor_image;
    cv::Mat xyz_mm;
    cv::Mat depth_camera_matrix;
    cv::Mat depth_dist_coeffs;

    if (!options.ply_path.empty())
    {
        OrderedPlyFrame frame;
        if (!LoadOrderedBinaryPly(options.ply_path, frame))
        {
            return 1;
        }

        xyz_mm = frame.xyz_mm;

        if (options.sensor_path_set)
        {
            sensor_image = cv::imread(options.sensor_path, cv::IMREAD_UNCHANGED);
            if (sensor_image.empty())
            {
                std::cerr << "Failed to load sensor image: "
                          << options.sensor_path << std::endl;
                return 1;
            }
        }
        else
        {
            sensor_image = frame.texture_image;
        }
    }
    else
    {
        sensor_image = cv::imread(options.sensor_path, cv::IMREAD_UNCHANGED);
        if (sensor_image.empty())
        {
            std::cerr << "Failed to load sensor image: " << options.sensor_path << std::endl;
            return 1;
        }

        if (!options.xyz_path.empty())
        {
            xyz_mm = LoadXyzMat(options.xyz_path);
            if (xyz_mm.empty())
            {
                std::cerr << "Failed to load organized XYZ: " << options.xyz_path << std::endl;
                return 1;
            }
        }
        else
        {
            cv::Size depth_intrinsics_size;
            if (!LoadIntrinsics(options.depth_intrinsics_path,
                                depth_camera_matrix,
                                depth_dist_coeffs,
                                &depth_intrinsics_size))
            {
                return 1;
            }

            const cv::Mat depth_image = cv::imread(options.depth_path, cv::IMREAD_UNCHANGED);
            if (depth_image.empty())
            {
                std::cerr << "Failed to load depth image: " << options.depth_path << std::endl;
                return 1;
            }
            if (!ValidateIntrinsicsImageSize("Depth",
                                             options.depth_intrinsics_path,
                                             depth_intrinsics_size,
                                             depth_image.size()))
            {
                return 1;
            }

            if (sensor_image.size() != depth_image.size())
            {
                std::cerr << "Sensor image and depth image sizes must match." << std::endl;
                return 1;
            }

            if (!DepthToXyzMm(depth_image,
                              depth_camera_matrix,
                              options.depth_is_meters,
                              xyz_mm))
            {
                return 1;
            }
        }
    }

    std::cout << "RGB image: " << rgb_image.cols << "x" << rgb_image.rows
              << " " << CvTypeToString(rgb_image.type()) << std::endl;
    if (!options.bayer_pattern.empty())
    {
        std::cout << "RGB Bayer demosaic pattern: "
                  << options.bayer_pattern << std::endl;
    }
    std::cout << "Sensor image: " << sensor_image.cols << "x" << sensor_image.rows
              << " " << CvTypeToString(sensor_image.type()) << std::endl;
    std::cout << "XYZ image: " << xyz_mm.cols << "x" << xyz_mm.rows
              << " " << CvTypeToString(xyz_mm.type()) << std::endl;

    if (sensor_image.size() != xyz_mm.size())
    {
        std::cerr << "Sensor image and XYZ image sizes must match." << std::endl;
        return 1;
    }

    cv::Mat rvec_depth_to_rgb;
    cv::Mat tvec_depth_to_rgb;
    std::vector<cv::DMatch> inlier_matches;
    std::vector<cv::Point2f> inlier_rgb_points;
    std::vector<cv::Point3f> inlier_object_points;

    bool ok = false;
    if (options.estimate_rgb_intrinsics)
    {
        std::cout << "Estimating RGB intrinsics from targetless 3D-2D correspondences."
                  << std::endl;
        ok = EstimateTargetlessIntrinsicsAndExtrinsicsORB(
            rgb_image,
            sensor_image,
            xyz_mm,
            rgb_camera_matrix,
            rgb_dist_coeffs,
            rvec_depth_to_rgb,
            tvec_depth_to_rgb,
            inlier_matches,
            inlier_rgb_points,
            inlier_object_points);
    }
    else
    {
        ok = EstimateTargetlessExtrinsicsORB(
            rgb_image,
            sensor_image,
            xyz_mm,
            rgb_camera_matrix,
            rgb_dist_coeffs,
            rvec_depth_to_rgb,
            tvec_depth_to_rgb,
            inlier_matches,
            inlier_rgb_points,
            inlier_object_points);
    }

    if (!ok)
    {
        std::cerr << "Targetless calibration failed." << std::endl;
        return 1;
    }

    const double rms_error = ComputeRmsReprojectionError(
        inlier_object_points,
        inlier_rgb_points,
        rgb_camera_matrix,
        rgb_dist_coeffs,
        rvec_depth_to_rgb,
        tvec_depth_to_rgb);

    std::cout << "Depth/XYZ-to-RGB rvec:\n" << rvec_depth_to_rgb << std::endl;
    std::cout << "Depth/XYZ-to-RGB tvec mm:\n" << tvec_depth_to_rgb << std::endl;
    std::cout << "Runner RMS reprojection error: " << rms_error << " px" << std::endl;

    if (!SaveExtrinsics(options,
                        rgb_camera_matrix,
                        rgb_dist_coeffs,
                        depth_camera_matrix,
                        depth_dist_coeffs,
                        rvec_depth_to_rgb,
                        tvec_depth_to_rgb,
                        rms_error,
                        inlier_rgb_points,
                        inlier_object_points))
    {
        return 1;
    }

    std::cout << "Saved targetless extrinsics: " << options.output_path << std::endl;
    return 0;
}
