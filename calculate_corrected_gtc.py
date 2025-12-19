#!/usr/bin/env python3

import os
import sys
import argparse
import numpy as np
import torch
import open3d as o3d
from copy import deepcopy
from scipy.spatial.transform import Rotation as R

# Set system paths
sys.path.append("feature-splatting-inria")
sys.path.append(".")

# --- Gaussian Splatting Imports ---
try:
    from scene import GaussianModel
except ImportError as e:
    print(f"Could not import Gaussian Splatting modules. Error: {e}")
    sys.exit(1)

# --- Configuration: This is your initial estimate that we will correct ---
GRIPPER_T_CAMERA = np.array([
    [ 0.43598022, -0.89978389, -0.01761255,  0.04382005],
    [ 0.88727399,  0.43302795, -0.15884475,  0.07439883],
    [ 0.15055268,  0.05362601,  0.98714646, -0.02637252],
    [ 0.0,          0.0,          0.0,          1.0]
])

# --- Helper Functions ---

def create_point_cloud_from_rgbd(rgb_image, depth_image, intrinsics, depth_scale, depth_trunc):
    """Creates an Open3D PointCloud object from RGB, depth, and intrinsics."""
    if depth_image.dtype == np.float64:
        depth_image = depth_image.astype(np.float32)

    rgb_o3d = o3d.geometry.Image(cv2.cvtColor(rgb_image, cv2.COLOR_BGR2RGB))
    depth_o3d = o3d.geometry.Image(depth_image)

    rgbd_image = o3d.geometry.RGBDImage.create_from_color_and_depth(
        rgb_o3d, depth_o3d, depth_scale=depth_scale, depth_trunc=depth_trunc, convert_rgb_to_intensity=False
    )
    pcd = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd_image, intrinsics)
    return pcd

def preprocess_point_cloud(pcd, voxel_size):
    """Downsamples and computes normals for a point cloud."""
    pcd_down = pcd.voxel_down_sample(voxel_size)
    pcd_down.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 2, max_nn=30))
    return pcd_down

def parse_args():
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser(description="Align table planes from Gaussians and RGB-D frames to average a corrected camera matrix.")
    
    parser.add_argument("--model_path", "-m", type=str, help="Path to the trained Gaussian Splatting model directory.")
    parser.add_argument("--source_path", "-s", type=str, help="Path to the original dataset directory for intrinsics.")
    parser.set_defaults(model_path="./objects_data_large_org_out", source_path="./objects_data_large_org")
    parser.add_argument("--data_folder", type=str, default="./objects_data_large_org", help="Path to the root folder with image data.")
    parser.add_argument("--rgb_folder_name", type=str, default="images", help="Name of the RGB image subfolder.")
    parser.add_argument("--depth_folder_name", type=str, default="depth", help="Name of the depth map subfolder.")
    parser.add_argument("--pose_folder_name", type=str, default="poses", help="Name of the pose file subfolder.")
    parser.add_argument("--intrinsics_file", type=str, default="rgb_intrinsics.npz", help="Name of the camera intrinsics file.")
    parser.add_argument("--depth_scale", type=float, default=1.0, help="Use 1.0 if depth is in meters.")
    parser.add_argument("--depth_trunc", type=float, default=5.0, help="Max depth distance in meters.")
    parser.add_argument("--correction_angle_deg", type=float, default=14.0, help="Coarse manual rotation correction around the camera's Z-axis (in degrees).")
    parser.add_argument("--plane_threshold", type=float, default=0.025, help="RANSAC distance threshold for plane segmentation.")
    parser.add_argument("--min_icp_fitness", type=float, default=0.8, help="Minimum ICP fitness score to include a frame in the average.")
    parser.add_argument("--max_frames", type=int, default=None, help="Process at most this many frames (for quick testing).")

    return parser.parse_args()

def main():
    args = parse_args()

    # --- 1. Apply Coarse Manual Correction ---
    print(f"[INFO] Applying a coarse manual rotation of {args.correction_angle_deg} degrees to the initial estimate.")
    r_correction = R.from_euler('z', args.correction_angle_deg, degrees=True)
    R_correction_4x4 = np.eye(4)
    R_correction_4x4[:3, :3] = r_correction.as_matrix()
    GRIPPER_T_CAMERA_coarse = GRIPPER_T_CAMERA @ R_correction_4x4

    # --- 2. Load Gaussian Model ---
    print(f"\n[INFO] Loading Gaussian model from: {args.model_path}")
    gaussians = GaussianModel(sh_degree=3, distill_feature_dim=128)
    try:
        point_cloud_path = os.path.join(args.model_path, "point_cloud")
        iterations = [d for d in os.listdir(point_cloud_path) if d.startswith("iteration_")]
        latest_iteration = sorted(iterations, key=lambda x: int(x.split('_')[1]))[-1]
        load_iter_path = os.path.join(point_cloud_path, latest_iteration)
    except (FileNotFoundError, IndexError):
        print(f"[ERROR] Could not find a valid iteration in '{point_cloud_path}/'"); sys.exit(1)
    gaussians.load_ply(os.path.join(load_iter_path, "point_cloud.ply"))
    xyz_base_frame = gaussians.get_xyz.detach().cpu().numpy()
    pcd_gs_full = o3d.geometry.PointCloud()
    pcd_gs_full.points = o3d.utility.Vector3dVector(xyz_base_frame)

    # --- 3. Find All Frame Files ---
    pose_dir = os.path.join(args.data_folder, args.pose_folder_name)
    if not os.path.isdir(pose_dir):
        print(f"[ERROR] Pose directory not found at: {pose_dir}"); sys.exit(1)
    
    pose_files = sorted([f for f in os.listdir(pose_dir) if f.endswith('.npy')])
    if args.max_frames is not None:
        pose_files = pose_files[:args.max_frames]

    print(f"\n[INFO] Found {len(pose_files)} frames to process.")
    
    # --- 4. Loop Through Frames and Collect Results ---
    collected_gTc_matrices = []
    
    for pose_file in pose_files:
        frame_id = os.path.splitext(pose_file)[0]
        print(f"\n--- Processing Frame: {frame_id} ---")

        rgb_path = os.path.join(args.data_folder, args.rgb_folder_name, f"{frame_id}.png")
        if not os.path.exists(rgb_path):
            rgb_path = os.path.join(args.data_folder, args.rgb_folder_name, f"{frame_id}.jpg")
        depth_path = os.path.join(args.data_folder, args.depth_folder_name, f"{frame_id}.npy")
        pose_path = os.path.join(pose_dir, pose_file)

        if not all(os.path.exists(p) for p in [rgb_path, depth_path]):
            print(f"[WARN] Skipping frame {frame_id}, missing corresponding RGB or Depth file.")
            continue
            
        bgr_image_raw = cv2.imread(rgb_path)
        depth_map_raw = np.load(depth_path)
        pose_data = np.load(pose_path)

        H_depth, W_depth = depth_map_raw.shape
        bgr_image_resized = cv2.resize(bgr_image_raw, (W_depth, H_depth), interpolation=cv2.INTER_AREA)

        intrinsics_path = os.path.join(args.source_path, args.intrinsics_file)
        d_intr = np.load(intrinsics_path)
        W_orig, H_orig = d_intr.get("width", W_depth), d_intr.get("height", H_depth)
        fx_orig, fy_orig, cx_orig, cy_orig = float(d_intr["fx"]), float(d_intr["fy"]), float(d_intr["ppx"]), float(d_intr["ppy"])
        scale_x, scale_y = W_depth / W_orig, H_depth / H_orig
        fx, fy, cx, cy = fx_orig * scale_x, fy_orig * scale_y, cx_orig * scale_x, cy_orig * scale_y
        o3d_intrinsics = o3d.camera.PinholeCameraIntrinsic(W_depth, H_depth, fx, fy, cx, cy)

        pcd_rgbd_cam = create_point_cloud_from_rgbd(bgr_image_resized, depth_map_raw, o3d_intrinsics, args.depth_scale, args.depth_trunc)
        pcd_rgbd_cam_filtered, _ = pcd_rgbd_cam.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)

        if pose_data.shape == (4, 4): base_T_gripper = pose_data
        else: print(f"[WARN] Invalid pose shape {pose_data.shape} for frame {frame_id}. Skipping."); continue

        base_T_camera = base_T_gripper @ GRIPPER_T_CAMERA_coarse
        pcd_rgbd_full_base = o3d.geometry.PointCloud(pcd_rgbd_cam_filtered).transform(base_T_camera)

        plane_dist_thresh = args.plane_threshold
        _, gs_inlier_indices = pcd_gs_full.segment_plane(plane_dist_thresh, ransac_n=5, num_iterations=1000)
        pcd_gs_table = pcd_gs_full.select_by_index(gs_inlier_indices)
        
        _, rgbd_inlier_indices = pcd_rgbd_full_base.segment_plane(plane_dist_thresh, ransac_n=5, num_iterations=1000)
        pcd_rgbd_table = pcd_rgbd_full_base.select_by_index(rgbd_inlier_indices)

        if not pcd_gs_table.has_points() or not pcd_rgbd_table.has_points():
            print(f"[WARN] Could not find plane for frame {frame_id}. Skipping."); continue

        voxel_size = 0.01
        source_down = preprocess_point_cloud(pcd_rgbd_table, voxel_size)
        target_down = preprocess_point_cloud(pcd_gs_table, voxel_size)

        icp_threshold = voxel_size * 2
        reg_p2l = o3d.pipelines.registration.registration_icp(
            source_down, target_down, icp_threshold, np.identity(4),
            o3d.pipelines.registration.TransformationEstimationPointToPlane())

        if reg_p2l.fitness < args.min_icp_fitness:
            print(f"[WARN] Low ICP fitness ({reg_p2l.fitness:.3f}) for frame {frame_id}. Discarding result."); continue

        T_fine_correction = reg_p2l.transformation
        base_T_camera_final = T_fine_correction @ base_T_camera
        gTc_final = np.linalg.inv(base_T_gripper) @ base_T_camera_final
        collected_gTc_matrices.append(gTc_final)
        print(f"-> Success! Fitness: {reg_p2l.fitness:.3f}. Added result to average pool.")

    # --- 5. Average the Collected Matrices ---
    if not collected_gTc_matrices:
        print("\n[ERROR] No valid frames were processed. Could not compute an average matrix.")
        sys.exit(1)

    print(f"\n[INFO] Averaging results from {len(collected_gTc_matrices)} successful frames...")

    # **FIXED**: Use a more stable method for averaging rotations to prevent segfaults.
    
    # Average translations by taking the simple mean
    translations = np.array([mat[:3, 3] for mat in collected_gTc_matrices])
    avg_translation = np.mean(translations, axis=0)

    # Average rotations via quaternions
    # 1. Convert all rotation matrices to quaternions
    quaternions = np.array([R.from_matrix(mat[:3, :3]).as_quat() for mat in collected_gTc_matrices])

    # 2. Align quaternions to the first one to ensure they are in the same hemisphere.
    # This prevents them from canceling each other out during averaging.
    for i in range(1, len(quaternions)):
        if np.dot(quaternions[0], quaternions[i]) < 0:
            quaternions[i] *= -1
    
    # 3. Average the aligned quaternions component-wise
    avg_quat = np.mean(quaternions, axis=0)
    
    # 4. Re-normalize the result to ensure it's a valid unit quaternion
    avg_quat /= np.linalg.norm(avg_quat)

    # 5. Convert the averaged quaternion back to a rotation matrix
    avg_rotation = R.from_quat(avg_quat)
    avg_rotation_matrix = avg_rotation.as_matrix()

    # Recombine into a final 4x4 matrix
    gTc_averaged = np.identity(4)
    gTc_averaged[:3, :3] = avg_rotation_matrix
    gTc_averaged[:3, 3] = avg_translation

    print("\n--- Final Averaged Gripper-to-Camera Matrix ---")
    np.set_printoptions(suppress=True, precision=8)
    print(gTc_averaged)
    print("\nThis is your most accurate calibration matrix. You can copy it back into your main code.")
    print("\nProcess finished. ✅")


if __name__ == "__main__":
    import cv2
    main()