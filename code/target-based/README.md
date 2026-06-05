# Target-Based RGB and Photoneo Calibration

This folder contains the target-based calibration code and the saved calibration
results used for the RGB camera and the Photoneo-to-RGB transformation.

The method uses a known circle-grid calibration target. First, the RGB camera
intrinsic parameters are estimated from several RGB images of the target. Then
the same target is detected in the RGB image and in the Photoneo data, producing
matching 2D image points and 3D Photoneo points. These correspondences are used
with `solvePnP` to estimate the rigid transformation from the Photoneo coordinate
system into the RGB camera coordinate system.

## Important Files

### `computeExtrinsics.cpp`

Main target-based Photoneo-to-RGB extrinsic calibration program.

It:

- loads the RGB image;
- loads the RGB intrinsic matrix and distortion coefficients;
- loads either an ordered Photoneo PLY point cloud or an IR/depth image pair;
- detects the circle-grid calibration target in both sensor views;
- samples the 3D coordinates of the detected Photoneo/IR circle centers;
- pairs those 3D points with the corresponding 2D RGB image points;
- runs OpenCV `solvePnP`;
- saves the rotation vector, rotation matrix, translation vector, and
  reprojection error.

For the Photoneo case, the important relation is:

```text
P_rgb = R * P_photoneo + t
```

where `R` and `t` transform a 3D point from the Photoneo frame into the RGB
camera frame.

### `find_extrinsics_rgb.cpp`

Small helper program for estimating the pose of the calibration target relative
to the RGB camera.

It:

- loads one RGB image;
- loads known RGB intrinsics;
- detects the circle-grid target;
- creates ideal 3D target points using the known target spacing;
- runs `solvePnP`;
- saves the target pose as `rvec`, `rotation_matrix`, and `translation_vector`.

This is useful for checking the target pose in the RGB camera, but the main
Photoneo-to-RGB result comes from `computeExtrinsics.cpp`.

### `in_PARAMETERS.xml`

Input settings for the RGB intrinsic calibration.

Important values:

- board size: `5 x 4`;
- target spacing: `50 mm`;
- calibration pattern: `CIRCLES_GRID`;
- image list: `/home/dimon/kinect_calib/RGB_SNIMKY.xml`;
- output file: `out_camera_data.xml`.

### `out_camera_data.xml`

Saved target-based RGB intrinsic calibration result.

It contains:

- RGB camera matrix `K`;
- distortion coefficients `D`;
- used calibration images;
- per-view reprojection errors;
- average reprojection error;
- target pose for each calibration view.

The main intrinsic matrix from this file is:

```text
K =
[ 7420.6782      0.0000   3926.0894
     0.0000   7415.0753   3011.9704
     0.0000      0.0000      1.0000 ]
```

Distortion coefficients:

```text
D = [ 0.0129876, -0.5828717, 0.0010062, -0.0028000, 1.5204647 ]
```

Average reprojection error:

```text
2.4327 px
```

### `photoneo_to_rgb_17_target.xml`

Saved target-based Photoneo-to-RGB extrinsic calibration result for capture 17.

It contains:

- the RGB image path;
- the Photoneo PLY path;
- RGB intrinsics used for the solve;
- rotation vector;
- rotation matrix;
- translation vector;
- RMS reprojection error;
- the 3D Photoneo points and matching 2D RGB image points.

The saved transformation is:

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

Combined matrix:

```text
[R | t] =
[  0.9999825   0.0053189   0.0025937    88.2031
  -0.0057737   0.9730292   0.2306097   -93.4259
  -0.0012972  -0.2306207   0.9730429   -98.2507 ]
```

RMS reprojection error:

```text
4.6326 px
```

## Build

This folder does not include its own `CMakeLists.txt`. The same source files are
normally built from the main project folder:

```bash
cd /home/dimon/kinect_calib
cmake --build build --target compute_extrinsics
```

The executable is then available as:

```text
/home/dimon/kinect_calib/build/compute_extrinsics
```

If compiling this folder manually, OpenCV 4 is required:

```bash
g++ -std=c++17 computeExtrinsics.cpp -o compute_extrinsics \
  $(pkg-config --cflags --libs opencv4)
```

## Run Photoneo-to-RGB Extrinsic Calibration

Example command for capture 17:

```bash
/home/dimon/kinect_calib/build/compute_extrinsics \
  --rgb /home/dimon/kinect_calib/captures/saved_data2/capture-0-17-RGB-RAW_corrected.tif \
  --ply /home/dimon/kinect_calib/captures/saved_data2/capture-0-17-PHOTONEO-POINTCLOUD.ply \
  --rgb-intrinsics /home/dimon/code/target-based/out_camera_data.xml \
  --cols 5 \
  --rows 4 \
  --out /home/dimon/code/target-based/photoneo_to_rgb_17_target.xml
```

Optional debug overlays:

```bash
  --debug-prefix /home/dimon/code/target-based/debug_capture17
```

This produces detected-circle images such as:

```text
debug_capture17_photoneo.png
debug_capture17_rgb.png
```

## Output Parameters

The final target-based extrinsics are stored in:

```text
photoneo_to_rgb_17_target.xml
```

Use:

- `rgb_camera_matrix` for intrinsic matrix `K`;
- `rgb_distortion_coefficients` for distortion coefficients;
- `rotation_matrix_depth_to_rgb` or `rotation_matrix` for `R`;
- `translation_vector_depth_to_rgb` or `translation_vector` for `t`;
- `reprojection_error_pixels` to report the extrinsic calibration error.

## Method Summary

The target-based pipeline is:

1. Capture the circle-grid target with the RGB camera and Photoneo sensor.
2. Estimate RGB intrinsics from many RGB target images.
3. Detect the circle-grid points in the RGB image.
4. Detect the same circle-grid points in the Photoneo texture image.
5. Read the corresponding 3D points from the Photoneo point cloud.
6. Use 3D Photoneo points and 2D RGB points in `solvePnP`.
7. Save the Photoneo-to-RGB rotation and translation.
8. Check quality using RMS reprojection error.

Mathematically, the extrinsic calibration minimizes:

```text
sum_i || p_i - project(K, D, R * X_i + t) ||^2
```

where:

- `X_i` is a 3D target point measured by the Photoneo sensor;
- `p_i` is the matching 2D point in the RGB image;
- `K` and `D` are the already known RGB intrinsics and distortion;
- `R` and `t` are the unknown extrinsic parameters.

## Notes

- Units are millimeters.
- The target board used here is a `5 x 4` circles grid with `50 mm` spacing.
- The saved extrinsic result transforms Photoneo/depth coordinates into the RGB
  camera coordinate frame.
- The RGB intrinsic source program is not included in this folder, but its input
  settings and output result are included as `in_PARAMETERS.xml` and
  `out_camera_data.xml`.
