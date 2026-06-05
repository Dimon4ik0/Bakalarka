# Technical Documentation: Target-Based and Targetless Calibration

This document explains the two calibration pipelines used in this project:

- target-based calibration, which uses a known circle-grid calibration target;
- targetless calibration, which uses natural image features and the Photoneo
  point cloud without a physical calibration target.

The goal of both methods is to obtain camera calibration parameters for an RGB
camera and a Photoneo 3D camera so RGB colors can be projected onto a 3D point
cloud.

## Folder Layout

Main code folders:

```text
/home/dimon/code/target-based
/home/dimon/code/targetless
/home/dimon/code/colorize_pointcloud.cpp
```

Main build and data folder:

```text
/home/dimon/kinect_calib
```

Important executables are built in:

```text
/home/dimon/kinect_calib/build
```

Important data folders:

```text
/home/dimon/kinect_calib/captures/saved_data
/home/dimon/kinect_calib/captures/saved_data2
```

## Build

Build from the main project folder:

```bash
cd /home/dimon/kinect_calib
cmake -S . -B build
cmake --build build --target find_intrinsics_rgb compute_extrinsics targetless_intrinsics_method targetless_runner colorize_point_cloud
```

Important executables:

```text
build/find_intrinsics_rgb
build/compute_extrinsics
build/targetless_intrinsics_method
build/targetless_runner
build/colorize_point_cloud
```

## Calibration Parameters

The intrinsic matrix is:

```text
K =
[ fx   0  cx
   0  fy  cy
   0   0   1 ]
```

where:

- `fx`, `fy` are focal lengths in pixels;
- `cx`, `cy` are the principal point coordinates;
- `K` converts 3D camera coordinates into normalized image projection.

The distortion vector is:

```text
D = [ k1, k2, p1, p2, k3 ]
```

where:

- `k1`, `k2`, `k3` are radial distortion coefficients;
- `p1`, `p2` are tangential distortion coefficients.

The extrinsic parameters are:

```text
R = 3x3 rotation matrix
t = 3x1 translation vector
```

For this project, the most important extrinsic transformation is:

```text
P_rgb = R * P_photoneo + t
```

This means a 3D point in the Photoneo coordinate system is transformed into the
RGB camera coordinate system.

The combined extrinsic matrix is:

```text
[R | t] =
[ r11 r12 r13 tx
  r21 r22 r23 ty
  r31 r32 r33 tz ]
```

## Target-Based Method

### Purpose

The target-based method estimates calibration parameters using a known physical
calibration target. In this project the target is a `5 x 4` circle grid with
`50 mm` spacing.

This method is usually more stable than the targetless method because the 2D and
3D correspondences are known and structured.

### Important Files

```text
/home/dimon/code/target-based/computeExtrinsics.cpp
/home/dimon/code/target-based/find_extrinsics_rgb.cpp
/home/dimon/code/target-based/in_PARAMETERS.xml
/home/dimon/code/target-based/out_camera_data.xml
/home/dimon/code/target-based/photoneo_to_rgb_17_target.xml
```

Also important in the main project:

```text
/home/dimon/kinect_calib/find_intrinsics_rgb.cpp
```

### Target-Based Intrinsic Calibration

The RGB intrinsic calibration estimates:

```text
K, D
```

It uses many RGB images of the circle-grid target. The program detects circle
centers in each image and uses the known target geometry to estimate the RGB
camera matrix and distortion coefficients.

Start it with:

```bash
cd /home/dimon/code/target-based
/home/dimon/kinect_calib/build/find_intrinsics_rgb --headless in_PARAMETERS.xml
```

The configuration file is:

```text
/home/dimon/code/target-based/in_PARAMETERS.xml
```

Important settings in this file:

```text
BoardSize_Width  = 5
BoardSize_Height = 4
Square_Size      = 50
Calibrate_Pattern = CIRCLES_GRID
Write_outputFileName = out_camera_data.xml
```

Output:

```text
/home/dimon/code/target-based/out_camera_data.xml
```

This file contains:

- `camera_matrix`;
- `distortion_coefficients`;
- `avg_reprojection_error`;
- used calibration images;
- per-view reprojection errors;
- per-view target poses.

The current saved target-based RGB intrinsic matrix is:

```text
K =
[ 7420.6782     0.0000  3926.0894
     0.0000  7415.0753  3011.9704
     0.0000     0.0000     1.0000 ]
```

Distortion:

```text
D = [ 0.0129876, -0.5828717, 0.0010062, -0.0028000, 1.5204647 ]
```

Current average reprojection error:

```text
2.4327 px
```

Timing output to look for in the terminal:

```text
Total target-based intrinsic parameter estimation time: ... s
Total target-based intrinsic calibration program time: ... s
```

### Target-Based Extrinsic Calibration

The target-based extrinsic program estimates the transformation:

```text
Photoneo 3D coordinates -> RGB camera coordinates
```

It uses:

- the RGB image of the target;
- the Photoneo point cloud of the same target;
- the previously estimated RGB intrinsics;
- detected circle centers in both sensors.

Start it with:

```bash
cd /home/dimon/code/target-based
/home/dimon/kinect_calib/build/compute_extrinsics \
  --rgb /home/dimon/kinect_calib/captures/saved_data2/capture-0-17-RGB-RAW_corrected.tif \
  --ply /home/dimon/kinect_calib/captures/saved_data2/capture-0-17-PHOTONEO-POINTCLOUD.ply \
  --rgb-intrinsics out_camera_data.xml \
  --cols 5 \
  --rows 4 \
  --out photoneo_to_rgb_17_target.xml
```

Optional debug overlays:

```bash
/home/dimon/kinect_calib/build/compute_extrinsics \
  --rgb /home/dimon/kinect_calib/captures/saved_data2/capture-0-17-RGB-RAW_corrected.tif \
  --ply /home/dimon/kinect_calib/captures/saved_data2/capture-0-17-PHOTONEO-POINTCLOUD.ply \
  --rgb-intrinsics out_camera_data.xml \
  --cols 5 \
  --rows 4 \
  --debug-prefix debug_capture17_target \
  --out photoneo_to_rgb_17_target.xml
```

Output:

```text
/home/dimon/code/target-based/photoneo_to_rgb_17_target.xml
```

This file contains:

- `rgb_camera_matrix`;
- `rgb_distortion_coefficients`;
- `rotation_vector`;
- `rotation_matrix`;
- `translation_vector`;
- `rotation_matrix_depth_to_rgb`;
- `translation_vector_depth_to_rgb`;
- `reprojection_error_pixels`;
- 3D Photoneo target points;
- matching 2D RGB image points.

Current saved target-based extrinsics:

```text
R =
[  0.9999825   0.0053189   0.0025937
  -0.0057737   0.9730292   0.2306097
  -0.0012972  -0.2306207   0.9730429 ]

t =
[  88.2031
  -93.4259
  -98.2507 ] mm
```

Combined:

```text
[R | t] =
[  0.9999825   0.0053189   0.0025937    88.2031
  -0.0057737   0.9730292   0.2306097   -93.4259
  -0.0012972  -0.2306207   0.9730429   -98.2507 ]
```

Current RMS reprojection error:

```text
4.6326 px
```

Timing output to look for in the terminal:

```text
Target detection time: ... s
Target-based extrinsic parameter estimation time: ... s
Total target-based extrinsic calibration program time: ... s
```

### Target-Based Algorithm

The target-based extrinsic method works like this:

1. Load RGB image and Photoneo PLY.
2. Read RGB intrinsics from `out_camera_data.xml`.
3. Detect the circle-grid target in the RGB image.
4. Detect the same circle-grid target in the Photoneo texture image.
5. For each Photoneo circle center, sample its 3D point from the organized PLY.
6. Pair each 3D Photoneo point with the matching 2D RGB circle center.
7. Run OpenCV `solvePnP`.
8. Convert the Rodrigues rotation vector to a rotation matrix.
9. Save `R`, `t`, reprojection error, and used correspondences.

The optimization is:

```text
min over R,t sum_i || p_i - project(K, D, R * X_i + t) ||^2
```

where:

- `X_i` is a 3D point from the Photoneo point cloud;
- `p_i` is the matching RGB image point;
- `K` and `D` are known RGB intrinsics and distortion;
- `R` and `t` are the unknown extrinsic parameters.

## Targetless Method

### Purpose

The targetless method estimates calibration parameters without a physical
calibration target. It uses natural image features visible in both the RGB image
and the Photoneo texture image.

The method is more difficult and less stable than the target-based method
because the correspondences are not known in advance. They must be found from
image appearance.

### Important Files

```text
/home/dimon/code/targetless/targetlessMethod.cpp
/home/dimon/code/targetless/targetless_intrinsics_method.cpp
/home/dimon/code/targetless/targetless_runner.cpp
/home/dimon/kinect_calib/targetlessMethod.h
```

Saved targetless results:

```text
/home/dimon/kinect_calib/captures/targetless_rgb_intrinsics.xml
/home/dimon/kinect_calib/captures/targetless_photoneo_to_rgb.xml
```

### Targetless Intrinsic Calibration

The targetless intrinsic program estimates the RGB intrinsic matrix from natural
3D-to-2D correspondences.

Start it with:

```bash
cd /home/dimon/kinect_calib
./build/targetless_intrinsics_method \
  --saved-data captures/saved_data \
  --saved-prefix capture-0-17 \
  --bayer BGGR \
  --out captures/targetless_rgb_intrinsics.xml
```

Equivalent explicit form:

```bash
cd /home/dimon/kinect_calib
./build/targetless_intrinsics_method \
  --rgb captures/saved_data/capture-0-17-RGB-RAW_corrected.tif \
  --ply captures/saved_data/capture-0-17-PHOTONEO-POINTCLOUD.ply \
  --bayer BGGR \
  --out captures/targetless_rgb_intrinsics.xml
```

Output:

```text
/home/dimon/kinect_calib/captures/targetless_rgb_intrinsics.xml
```

This file contains:

- `camera_matrix`;
- `distortion_coefficients`;
- `rgb_camera_matrix`;
- `rgb_distortion_coefficients`;
- `rms_reprojection_error_pixels`;
- `targetless_inlier_count`;
- model constraints.

Current saved targetless intrinsic matrix:

```text
K =
[ 7722.0000     0.0000  3959.5000
     0.0000  7722.0000  3001.5000
     0.0000     0.0000     1.0000 ]
```

Current saved distortion:

```text
D = [ 0, 0, 0, 0, 0 ]
```

Current model constraints:

```text
fx equals fy
principal point fixed at image center
distortion fixed to zero
```

Current RMS reprojection error:

```text
6.4118 px
```

### Targetless Extrinsic Calibration

The targetless extrinsic program estimates the Photoneo-to-RGB transformation
using the targetless or known RGB intrinsics.

Recommended command using the separately saved targetless intrinsics:

```bash
cd /home/dimon/kinect_calib
./build/targetless_runner \
  --saved-data captures/saved_data \
  --saved-prefix capture-0-17 \
  --bayer BGGR \
  --rgb-intrinsics captures/targetless_rgb_intrinsics.xml \
  --out captures/targetless_photoneo_to_rgb.xml
```

Equivalent explicit form:

```bash
cd /home/dimon/kinect_calib
./build/targetless_runner \
  --rgb captures/saved_data/capture-0-17-RGB-RAW_corrected.tif \
  --ply captures/saved_data/capture-0-17-PHOTONEO-POINTCLOUD.ply \
  --bayer BGGR \
  --rgb-intrinsics captures/targetless_rgb_intrinsics.xml \
  --out captures/targetless_photoneo_to_rgb.xml
```

Output:

```text
/home/dimon/kinect_calib/captures/targetless_photoneo_to_rgb.xml
```

This file contains:

- `rgb_camera_matrix`;
- `rgb_distortion_coefficients`;
- `rotation_vector`;
- `rotation_matrix`;
- `translation_vector`;
- `rotation_matrix_depth_to_rgb`;
- `translation_vector_depth_to_rgb`;
- `rms_reprojection_error_pixels`;
- `targetless_inlier_count`;
- 3D Photoneo points used as inliers;
- matching 2D RGB image points.

Current saved targetless extrinsics:

```text
R =
[  0.9999716  -0.0067771   0.0033087
   0.0057201   0.9674786   0.2528884
  -0.0049149  -0.2528622   0.9674898 ]

t =
[   85.9071
  -106.1422
   -76.2257 ] mm
```

Combined:

```text
[R | t] =
[  0.9999716  -0.0067771   0.0033087    85.9071
   0.0057201   0.9674786   0.2528884  -106.1422
  -0.0049149  -0.2528622   0.9674898   -76.2257 ]
```

Current RMS reprojection error:

```text
6.4118 px
```

Timing output to look for in the terminal:

```text
Targetless calibration timing:
  Feature preparation, matching, and filtering: ... s
  Intrinsic focal estimation: ... s
  Extrinsic PnP estimation and refinement: ... s
  Total calibration calculation: ... s
```

If targetless extrinsics are run with known intrinsics, the timing block says:

```text
Intrinsic estimation: not requested (known intrinsics)
```

### Targetless Algorithm

The targetless method works like this:

1. Load the RGB image.
2. Load the Photoneo PLY file.
3. Extract the Photoneo texture image and organized XYZ point cloud.
4. Demosaic the RGB image if the input is a raw Bayer TIFF.
5. Detect SIFT keypoints in the RGB image and Photoneo texture image.
6. Compute SIFT descriptors.
7. Match descriptors using ratio tests and mutual consistency checks.
8. Convert matched Photoneo texture pixels into 3D points using the organized
   Photoneo PLY.
9. Use the RGB keypoint positions as 2D image points.
10. Estimate calibration parameters from these 3D-to-2D correspondences.
11. Reject outliers using robust PnP/RANSAC logic.
12. Refine the final pose and compute reprojection error.
13. Save the calibration result.

The same projection model is used:

```text
min over R,t sum_i || p_i - project(K, D, R * X_i + t) ||^2
```

For targetless intrinsic estimation, the code additionally estimates the focal
length under constraints, because the number and quality of natural
correspondences is limited.

### Why Targetless Is Less Stable

The targetless method is unstable mainly because:

- SIFT matches can be wrong or duplicated;
- flat surfaces do not provide many distinctive features;
- repeated texture can create false matches;
- only a small number of inlier correspondences may remain;
- correspondences may cover only a small part of the image;
- Photoneo depth noise affects the 3D points;
- estimating intrinsics from few natural matches is ill-conditioned.

For this reason, target-based calibration should usually be treated as the more
reliable reference result.

## Bayer Patterns

For raw RGB TIFF files, the programs support:

```text
BGGR
RGGB
GBRG
GRBG
```

Use the `--bayer` option:

```bash
--bayer BGGR
```

Wrong Bayer pattern causes wrong colors and may also reduce targetless matching
quality.

## Colorizing a Point Cloud

After either calibration method, use `colorize_pointcloud.cpp` through the
compiled executable:

```text
/home/dimon/kinect_calib/build/colorize_point_cloud
```

### Colorize With Targetless Results

```bash
cd /home/dimon/kinect_calib
./build/colorize_point_cloud \
  captures/saved_data/capture-0-17-RGB-RAW_corrected.tif \
  captures/targetless_rgb_intrinsics.xml \
  --xyz captures/saved_data/capture-0-17-PHOTONEO-POINTCLOUD.ply \
  --extrinsics captures/targetless_photoneo_to_rgb.xml \
  --bayer BGGR \
  --colored-ply colored_pointclouds/capture-0-17_colored_targetless.ply
```

### Colorize With Target-Based Results

```bash
cd /home/dimon/kinect_calib
./build/colorize_point_cloud \
  captures/saved_data2/capture-0-17-RGB-RAW_corrected.tif \
  /home/dimon/code/target-based/out_camera_data.xml \
  --xyz captures/saved_data2/capture-0-17-PHOTONEO-POINTCLOUD.ply \
  --extrinsics /home/dimon/code/target-based/photoneo_to_rgb_17_target.xml \
  --bayer BGGR \
  --colored-ply colored_pointclouds/capture-0-17_colored_target_based.ply
```

The colorizer projects every valid Photoneo 3D point into the RGB image using:

```text
u,v = project(K, D, R * X + t)
```

If the projected point lands inside the RGB image and passes the visibility
filter, the RGB pixel color is assigned to the 3D point.

## Which Files To Cite or Discuss In The Thesis

Target-based:

```text
find_intrinsics_rgb.cpp
computeExtrinsics.cpp
out_camera_data.xml
photoneo_to_rgb_17_target.xml
```

Targetless:

```text
targetlessMethod.cpp
targetless_intrinsics_method.cpp
targetless_runner.cpp
targetless_rgb_intrinsics.xml
targetless_photoneo_to_rgb.xml
```

Point cloud output:

```text
colorize_pointcloud.cpp
```

## Practical Order Of Use

Recommended target-based order:

```text
1. Run RGB intrinsic calibration.
2. Run target-based Photoneo-to-RGB extrinsic calibration.
3. Inspect reprojection error.
4. Colorize point cloud using target-based K, D, R, t.
```

Recommended targetless order:

```text
1. Run targetless intrinsic estimation.
2. Run targetless extrinsic estimation using the saved targetless intrinsics.
3. Inspect inlier count and reprojection error.
4. Colorize point cloud using targetless K, D, R, t.
```

## Output Quality Checks

Check these values after every run:

```text
intrinsic reprojection error
extrinsic reprojection error
targetless inlier count
detected circle count for target-based method
visual alignment of the colorized point cloud
```

Target-based results are expected to be more stable. Targetless results are
acceptable only if reprojection error is reasonable and the colorized point
cloud visually aligns with the RGB image.
