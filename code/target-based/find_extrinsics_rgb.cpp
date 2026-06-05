#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace {

namespace fs = std::filesystem;

struct BoardSpec
{
    cv::Size size = {5, 4};
    float spacing = 50.0f;
};

struct Options
{
    std::string image_path;
    std::string intrinsics_path = "out_camera_data.xml";
    std::string intrinsics_section;
    BoardSpec board_spec;
    bool board_override = false;
    fs::path output_path;
};

cv::Mat NormalizeCameraMatrix(const cv::Mat& camera_matrix)
{
    if (camera_matrix.empty() || camera_matrix.rows != 3 || camera_matrix.cols != 3) {
        throw std::runtime_error("camera_matrix must be a non-empty 3x3 matrix");
    }

    cv::Mat normalized;
    camera_matrix.convertTo(normalized, CV_64F);
    return normalized;
}

cv::Mat NormalizeDistCoeffs(const cv::Mat& dist_coeffs)
{
    if (dist_coeffs.empty()) {
        return cv::Mat::zeros(1, 5, CV_64F);
    }

    cv::Mat one_channel = dist_coeffs;
    if (one_channel.channels() != 1) {
        one_channel = one_channel.reshape(1);
    }

    cv::Mat reshaped = one_channel.reshape(1, 1);
    cv::Mat normalized;
    reshaped.convertTo(normalized, CV_64F);
    return normalized;
}

bool TryReadIntrinsicsNode(const cv::FileNode& root,
                           cv::Mat& camera_matrix,
                           cv::Mat& dist_coeffs)
{
    root["camera_matrix"] >> camera_matrix;
    if (camera_matrix.empty()) {
        root["cameraMatrix"] >> camera_matrix;
    }
    if (camera_matrix.empty()) {
        root["K"] >> camera_matrix;
    }

    root["distortion_coefficients"] >> dist_coeffs;
    if (dist_coeffs.empty()) {
        root["dist_coeffs"] >> dist_coeffs;
    }
    if (dist_coeffs.empty()) {
        root["distCoeffs"] >> dist_coeffs;
    }
    if (dist_coeffs.empty()) {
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
    if (!fs.isOpened()) {
        return false;
    }

    const cv::FileNode root = section.empty() ? fs.root() : fs[section];
    if (root.empty()) {
        return false;
    }

    if (!TryReadIntrinsicsNode(root, camera_matrix, dist_coeffs)) {
        return false;
    }

    camera_matrix = NormalizeCameraMatrix(camera_matrix);
    dist_coeffs = NormalizeDistCoeffs(dist_coeffs);
    return true;
}

bool TryReadBoardSpecNode(const cv::FileNode& root, BoardSpec& board_spec)
{
    int board_width = 0;
    int board_height = 0;
    float square_size = 0.0f;

    root["board_width"] >> board_width;
    root["board_height"] >> board_height;
    root["square_size"] >> square_size;

    if (board_width <= 0 || board_height <= 0 || square_size <= 0.0f) {
        root["BoardSize_Width"] >> board_width;
        root["BoardSize_Height"] >> board_height;
        root["Square_Size"] >> square_size;
    }

    if (board_width <= 0 || board_height <= 0 || square_size <= 0.0f) {
        return false;
    }

    board_spec.size = cv::Size(board_width, board_height);
    board_spec.spacing = square_size;
    return true;
}

bool LoadBoardSpec(const std::string& path,
                   const std::string& section,
                   BoardSpec& board_spec)
{
    cv::FileStorage fs(path, cv::FileStorage::READ);
    if (!fs.isOpened()) {
        return false;
    }

    if (TryReadBoardSpecNode(fs.root(), board_spec)) {
        return true;
    }

    if (!section.empty()) {
        const cv::FileNode section_node = fs[section];
        if (!section_node.empty() && TryReadBoardSpecNode(section_node, board_spec)) {
            return true;
        }
    }

    const cv::FileNode settings_node = fs["Settings"];
    return !settings_node.empty() && TryReadBoardSpecNode(settings_node, board_spec);
}

void GenerateCircleGridObjectPoints(const BoardSpec& board_spec,
                                    bool asymmetric,
                                    std::vector<cv::Point3f>& object_points)
{
    object_points.clear();
    object_points.reserve(board_spec.size.area());

    for (int row = 0; row < board_spec.size.height; ++row) {
        for (int col = 0; col < board_spec.size.width; ++col) {
            const float x = asymmetric
                ? static_cast<float>((2 * col + row % 2) * board_spec.spacing)
                : static_cast<float>(col * board_spec.spacing);
            const float y = static_cast<float>(row * board_spec.spacing);
            object_points.emplace_back(x, y, 0.0f);
        }
    }
}

bool DetectCircleGridWithFlags(const cv::Mat& gray,
                               const BoardSpec& board_spec,
                               int flags,
                               std::vector<cv::Point2f>& image_points)
{
    if (cv::findCirclesGrid(gray, board_spec.size, image_points, flags)) {
        return true;
    }

    cv::Mat inverted = 255 - gray;
    return cv::findCirclesGrid(inverted, board_spec.size, image_points, flags);
}

bool DetectCircleGrid(const cv::Mat& image,
                      const BoardSpec& board_spec,
                      std::vector<cv::Point2f>& image_points,
                      bool& asymmetric)
{
    cv::Mat gray;
    if (image.channels() == 1) {
        gray = image;
    } else {
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    }

    if (DetectCircleGridWithFlags(gray, board_spec, cv::CALIB_CB_SYMMETRIC_GRID, image_points)) {
        asymmetric = false;
        return true;
    }

    if (DetectCircleGridWithFlags(gray, board_spec, cv::CALIB_CB_ASYMMETRIC_GRID, image_points)) {
        asymmetric = true;
        return true;
    }

    return false;
}

fs::path DefaultOutputPath(const std::string& image_path)
{
    const fs::path input_path(image_path);
    const fs::path parent = input_path.has_parent_path() ? input_path.parent_path() : fs::path(".");
    return parent / (input_path.stem().string() + "_extrinsics.xml");
}

bool SaveExtrinsics(const fs::path& output_path,
                    const std::string& image_path,
                    const std::string& intrinsics_path,
                    const std::string& intrinsics_section,
                    const BoardSpec& board_spec,
                    bool asymmetric,
                    const cv::Mat& camera_matrix,
                    const cv::Mat& dist_coeffs,
                    const cv::Mat& rvec,
                    const cv::Mat& rotation_matrix,
                    const cv::Mat& translation_vector)
{
    cv::FileStorage fs(output_path.string(), cv::FileStorage::WRITE);
    if (!fs.isOpened()) {
        return false;
    }

    fs << "image_path" << image_path;
    fs << "intrinsics_path" << intrinsics_path;
    if (!intrinsics_section.empty()) {
        fs << "intrinsics_section" << intrinsics_section;
    }

    fs << "pattern" << (asymmetric ? "asymmetric_circles_grid" : "circles_grid");
    fs << "board_width" << board_spec.size.width;
    fs << "board_height" << board_spec.size.height;
    fs << "square_size" << board_spec.spacing;
    fs << "camera_matrix" << camera_matrix;
    fs << "distortion_coefficients" << dist_coeffs;
    fs << "rvec" << rvec;
    fs << "rotation_matrix" << rotation_matrix;
    fs << "translation_vector" << translation_vector;

    return true;
}

void PrintUsage(const char* program_name)
{
    std::cerr
        << "Usage:\n"
        << "  " << program_name << " RGB_IMAGE [intrinsics_file] [section]\n"
        << "      [--board width height spacing] [--output output.xml]\n\n"
        << "Examples:\n"
        << "  " << program_name << " captures/rgb_04.png out_camera_data.xml\n"
        << "  " << program_name << " captures/rgb_04.png out_camera_data.xml --board 5 4 50\n"
        << "  " << program_name << " captures/rgb_04.png my_intrinsics.yaml rgb --output rgb_04_extrinsics.xml\n";
}

Options ParseArgs(int argc, char* argv[])
{
    if (argc < 2) {
        throw std::runtime_error("Missing RGB_IMAGE argument");
    }

    if (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h") {
        PrintUsage(argv[0]);
        std::exit(0);
    }

    Options options;
    options.image_path = argv[1];

    bool intrinsics_path_set = false;
    bool intrinsics_section_set = false;

    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];

        if (arg == "--help" || arg == "-h") {
            PrintUsage(argv[0]);
            std::exit(0);
        }

        if ((arg == "--output" || arg == "-o") && i + 1 < argc) {
            options.output_path = argv[++i];
            continue;
        }

        if (arg == "--board" && i + 3 < argc) {
            try {
                options.board_spec.size = cv::Size(std::stoi(argv[++i]), std::stoi(argv[++i]));
                options.board_spec.spacing = std::stof(argv[++i]);
            } catch (const std::exception&) {
                throw std::runtime_error("--board expects numeric width height spacing");
            }

            if (options.board_spec.size.width <= 0 ||
                options.board_spec.size.height <= 0 ||
                options.board_spec.spacing <= 0.0f) {
                throw std::runtime_error("--board values must be positive");
            }

            options.board_override = true;
            continue;
        }

        if (!arg.empty() && arg[0] == '-') {
            throw std::runtime_error("Unknown or incomplete option: " + arg);
        }

        if (!intrinsics_path_set) {
            options.intrinsics_path = arg;
            intrinsics_path_set = true;
            continue;
        }

        if (!intrinsics_section_set) {
            options.intrinsics_section = arg;
            intrinsics_section_set = true;
            continue;
        }

        throw std::runtime_error("Unexpected extra argument: " + arg);
    }

    if (options.output_path.empty()) {
        options.output_path = DefaultOutputPath(options.image_path);
    }

    return options;
}

} // namespace

int main(int argc, char* argv[])
{
    Options options;
    try {
        options = ParseArgs(argc, argv);
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << std::endl;
        PrintUsage(argv[0]);
        return 1;
    }

    cv::Mat camera_matrix;
    cv::Mat dist_coeffs;
    if (!LoadIntrinsicsFile(options.intrinsics_path,
                            options.intrinsics_section,
                            camera_matrix,
                            dist_coeffs)) {
        std::cerr << "Failed to load RGB intrinsics from '"
                  << options.intrinsics_path << "'";
        if (!options.intrinsics_section.empty()) {
            std::cerr << " section '" << options.intrinsics_section << "'";
        }
        std::cerr << "." << std::endl;
        return 1;
    }

    BoardSpec board_spec = options.board_spec;
    if (!options.board_override &&
        LoadBoardSpec(options.intrinsics_path, options.intrinsics_section, board_spec)) {
        std::cout << "Loaded board settings from '" << options.intrinsics_path << "': "
                  << board_spec.size.width << "x" << board_spec.size.height
                  << ", spacing=" << board_spec.spacing << std::endl;
    } else if (options.board_override) {
        std::cout << "Using board settings from command line: "
                  << board_spec.size.width << "x" << board_spec.size.height
                  << ", spacing=" << board_spec.spacing << std::endl;
    } else {
        std::cout << "Board settings not found, using defaults: "
                  << board_spec.size.width << "x" << board_spec.size.height
                  << ", spacing=" << board_spec.spacing << std::endl;
    }

    const cv::Mat image = cv::imread(options.image_path, cv::IMREAD_COLOR);
    if (image.empty()) {
        std::cerr << "Failed to load RGB image '" << options.image_path << "'." << std::endl;
        return 1;
    }

    std::vector<cv::Point2f> image_points;
    bool asymmetric = false;
    if (!DetectCircleGrid(image, board_spec, image_points, asymmetric)) {
        std::cerr << "Could not detect a circles grid in '" << options.image_path
                  << "' with board size " << board_spec.size.width
                  << "x" << board_spec.size.height << "." << std::endl;
        return 1;
    }

    std::vector<cv::Point3f> object_points;
    GenerateCircleGridObjectPoints(board_spec, asymmetric, object_points);

    cv::Mat rvec;
    cv::Mat tvec;
    const bool ok = cv::solvePnP(object_points,
                                 image_points,
                                 camera_matrix,
                                 dist_coeffs,
                                 rvec,
                                 tvec,
                                 false,
                                 cv::SOLVEPNP_ITERATIVE);
    if (!ok) {
        std::cerr << "solvePnP failed." << std::endl;
        return 1;
    }

    cv::Mat rotation_matrix;
    cv::Rodrigues(rvec, rotation_matrix);

    std::cout << "RGB camera matrix:\n" << camera_matrix << std::endl;
    std::cout << "RGB distortion coefficients:\n" << dist_coeffs << std::endl;
    std::cout << "Detected "
              << (asymmetric ? "asymmetric" : "symmetric")
              << " circles grid with " << image_points.size() << " points." << std::endl;
    std::cout << "Rodrigues rotation vector (rvec):\n" << rvec << std::endl;
    std::cout << "Rotation matrix:\n" << rotation_matrix << std::endl;
    std::cout << "Translation vector:\n" << tvec << std::endl;

    if (!SaveExtrinsics(options.output_path,
                        options.image_path,
                        options.intrinsics_path,
                        options.intrinsics_section,
                        board_spec,
                        asymmetric,
                        camera_matrix,
                        dist_coeffs,
                        rvec,
                        rotation_matrix,
                        tvec)) {
        std::cerr << "Failed to save extrinsics to '"
                  << options.output_path.string() << "'." << std::endl;
        return 1;
    }

    std::cout << "Saved extrinsics to: " << options.output_path.string() << std::endl;
    return 0;
}
