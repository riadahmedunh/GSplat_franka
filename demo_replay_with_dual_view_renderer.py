#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Demo Replay with Improved Dual View RGBD Rendering
===============================================

This script replays demonstrations following the structure of 
value_function/check_robot_rollout_action_hand_agent_final.py
but uses our improved dual view rendering with:
1. Side-by-side RGB images plot (agent + hand-eye view)
2. Side-by-side RGBD plots (agent + hand-eye view)
3. Advanced depth filtering and robot integration

🌟 DEMO-SPECIFIC ENVIRONMENT SWITCHING:
This script supports demo-specific environments following the pattern from
create_zarr_with_demo_switching_working.py:
- For each demo, it looks for a pre-updated environment in ./output_updated_scene/demo_N/
- If found, it uses that demo-specific environment
- If not found, it falls back to the default environment
- This allows different object arrangements for different demos

The environment update is done separately (not in this script).
This script only loads and uses the pre-updated environments.
"""

import os
import sys
import json
import glob
import argparse
import numpy as np
import torch
import torch.nn as nn
import cv2
import open3d as o3d
from PIL import Image
import copy as pycopy
import matplotlib.pyplot as plt
import h5py
import time
from tqdm import tqdm
import shutil
import warnings
warnings.filterwarnings("ignore", message=".*torch.nn.utils.weight_norm is deprecated.*")
from copy import deepcopy
import torchvision.transforms as T

# 3DGS imports
sys.path.append(".")
# sys.path.append("/home/carl_lab/Riad/graspbility/GraspSplats/")  # Add parent directory for gaussian_edit
sys.path.append("feature-splatting-inria")
from gaussian_renderer import render, GaussianModel as GR_GaussianModel
from utils.graphics_utils import getWorld2View2, getProjectionMatrix
from arguments import ModelParams, PipelineParams
from scipy.spatial.transform import Rotation as R_scipy

# Advanced imports for environment updating (conditional)
ENV_UPDATE_AVAILABLE = True
try:
    from arguments import OptimizationParams, get_combined_args
    from scene import Scene, GaussianModel, skip_feat_decoder
    import featsplat_editor
    from gaussian_edit import edit_utils
    import maskclip_onnx
except ImportError as e:
    ENV_UPDATE_AVAILABLE = False
    print(f"⚠️  Environment updating dependencies not available: {e}")
    print("   Demo replay will work, but --create_demo_env will be disabled")

# Robotics imports
from spatialmath import SE3, SO3
import roboticstoolbox as rtb
from roboticstoolbox.robot.ERobot import ERobot

# Configuration
ORIGINAL_PLY_PATH = "./objects_data_large_org_out/point_cloud/iteration_15000/point_cloud.ply"
ENV_ROOT = "./objects_data_large_org_out"

# Robot configuration
ROBOT_LINKS_DIR = "./robot"  # Path to robot link Gaussian models
ROBOT_URDF_PATH = os.path.expanduser('~/Riad/graspbility/GraspSplats/urdf/panda.urdf')

# Default robot joint positions (EXACT from dual_view_renderer.py)
INIT_QPOS = [0.0, 0.1, 0.0, -2.15, 0.0, 2.25, 0.78, 0.04, 0.04]

# Camera parameters
IMG_WIDTH = 320
IMG_HEIGHT = 240
FOV_Y_DEG = 55.0
CAMERA_OFFSET = 1.0
FRONT_MARKER_HEIGHT = 1.2
CAMERA_TILT_DEGREES = -30.0

# Z filtering settings
Z_CENTER_MODE = "median"
Z_BAND_ABS = 0.010
Z_BAND_MAD_K = 3.0
Z_BAND_MAX = 0.050

# Static hand->camera transform (EXACT from create_zarr_with_demo_switching_working.py)
gTc = np.array([
    [ 0.21166931, -0.9773153,  -0.00713539,  0.04742457],
    [ 0.97400948,  0.21154441, -0.08095982,  0.02245319],
    [ 0.08063272,  0.01018677,  0.99669183, -0.0504773 ],
    [ 0.0,         0.0,         0.0,         1.0]
], dtype=np.float64)

# Target objects & colors for segmentation
OBJECTS_TO_SEGMENT = {
    "blue_bottle":  {"query": "a blue candy", "color": [0.1, 0.3, 0.9], "neg_query": "red candy, brach's candy"},
    "red_candy":    {"query": "a red candy bar",  "color": [0.9, 0.2, 0.2], "neg_query": "blue candy, brach's candy"},
    "brachs_candy": {"query": "a Brach's candy in a green and yellow wrapper","color": [0.2, 0.9, 0.2], "neg_query": "blue candy, red candy"},
}

class AgentDummyCamera:
    """Agent view camera class"""
    def __init__(self, R, T, FoVx, FoVy, W, H):
        self.projection_matrix = getProjectionMatrix(0.01, 100.0, FoVx, FoVy).transpose(0,1).cuda()
        self.world_view_transform = torch.tensor(getWorld2View2(R, T), dtype=torch.float32).transpose(0,1).cuda()
        self.full_proj_transform = (self.world_view_transform.unsqueeze(0).bmm(self.projection_matrix.unsqueeze(0))).squeeze(0)
        self.camera_center = self.world_view_transform.inverse()[3,:3]
        self.image_width, self.image_height = W, H
        self.FoVx, self.FoVy = FoVx, FoVy

class HandEyeDummyCamera:
    """Hand-eye camera class (EXACT from dual_view_renderer.py)"""
    def __init__(self, R, T, FoVx, FoVy, W, H):
        self.projection_matrix = getProjectionMatrix(0.01, 100.0, FoVx, FoVy).T.cuda()
        self.world_view_transform = torch.tensor(getWorld2View2(R, T, np.zeros(3), 1.0)).T.cuda()
        self.full_proj_transform = (self.world_view_transform.unsqueeze(0).bmm(self.projection_matrix.unsqueeze(0))).squeeze(0)
        self.camera_center = self.world_view_transform.inverse()[3,:3]
        self.image_width, self.image_height = W, H
        self.FoVx, self.FoVy = FoVx, FoVy

def load_npz_intrinsics(npz_file):
    """Load camera intrinsics from NPZ file with exact parameters"""
    if not os.path.exists(npz_file):
        print(f"⚠️  Warning: Intrinsics file not found: {npz_file}")
        print("   Using default intrinsics")
        # Default intrinsics
        W, H = 1244, 697  # From cameras.json
        fx, fy = 890.7, 889.4  # From cameras.json
        FoVx = 2 * np.arctan(W / (2 * fx))
        FoVy = 2 * np.arctan(H / (2 * fy))
        return W, H, FoVx, FoVy
    
    data = np.load(npz_file)
    
    # Use the exact intrinsics from the file
    if 'fx' in data and 'fy' in data:
        fx, fy = float(data['fx']), float(data['fy'])
        # Use dimensions from cameras.json (more reliable)
        W, H = 1244, 697
    elif 'intrinsic' in data:
        K = data['intrinsic']
        fx, fy = K[0,0], K[1,1]
        W, H = int(data.get('width', 1244)), int(data.get('height', 697))
    else:
        # Fallback to cameras.json values
        W, H = 1244, 697
        fx, fy = 890.7, 889.4
    
    FoVx = 2 * np.arctan(W / (2 * fx))
    FoVy = 2 * np.arctan(H / (2 * fy))
    
    print(f"📷 Loaded camera intrinsics: {W}x{H}, fx={fx:.1f}, fy={fy:.1f}")
    print(f"📷 Computed FOV: FoVx={np.degrees(FoVx):.1f}°, FoVy={np.degrees(FoVy):.1f}°")
    
    return W, H, FoVx, FoVy

class GaussianSplatRenderer:
    """Hand-eye renderer (EXACT from dual_view_renderer.py)"""
    def __init__(self, model_path, source_path, invert=False):
        # Static hand->camera transform (EXACT)
        self.gTc = np.array([
            [ 0.20244997, -0.97927665, -0.00559113,  0.04252482],
            [ 0.97634716,  0.20228024, -0.07634745,  0.01758171],
            [ 0.07589625,  0.00999765,  0.9970656 , -0.05012457],
            [ 0.        ,  0.        ,  0.        ,  1.        ]
        ], dtype=np.float32)

        if invert:
            self.gTc = np.linalg.inv(self.gTc)
        
        p = argparse.ArgumentParser(add_help=False)
        mp = ModelParams(p, sentinel=True) 
        pp = PipelineParams(p)
        a, _ = p.parse_known_args(['--model_path', model_path, '--source_path', model_path])
        self.pipeline = pp.extract(a)
        ds = mp.extract(a)
        bg = [1, 1, 1] if ds.white_background else [0, 0, 0]
        self.background = torch.tensor(bg, dtype=torch.float32, device="cuda")
        
        # Load intrinsics with exact values from the dataset
        intr = os.path.join(source_path, "rgb_intrinsics.npz")
        self.W, self.H, self.FoVx, self.FoVy = load_npz_intrinsics(intr)

    def render(self, bTg, scene):
        """Render from hand-eye camera (EXACT from dual_view_renderer.py)"""
        cTb = np.linalg.inv(bTg @ self.gTc)
        Rcw = cTb[:3, :3].T
        tcw = cTb[:3, 3]
        cam = HandEyeDummyCamera(Rcw, tcw, self.FoVx, self.FoVy, self.W, self.H)
        with torch.no_grad():
            return render(cam, scene, self.pipeline, self.background)["render"]

    def render_with_depth(self, bTg, scene):
        """Render both RGB and depth images (EXACT from dual_view_renderer_depth.py)"""
        cTb = np.linalg.inv(bTg @ self.gTc)
        Rcw = cTb[:3, :3].T
        tcw = cTb[:3, 3]
        cam = HandEyeDummyCamera(Rcw, tcw, self.FoVx, self.FoVy, self.W, self.H)
        with torch.no_grad():
            out = render(cam, scene, self.pipeline, self.background)
            return out["render"], out.get("render_depth", None), cam

class FrankaEmikaPanda(ERobot):
    """Franka Emika Panda robot class (EXACT from dual_view_renderer.py)"""
    def __init__(self):
        urdf = ROBOT_URDF_PATH
        links, name, _, _ = self.URDF_read(urdf)
        super().__init__(links, name=name)
        self.default_joint_pos = np.array(INIT_QPOS)
        self.addconfiguration('qr', self.default_joint_pos)

def transform_gaussians(g, M):
    """Transform Gaussian model by transformation matrix M (EXACT from dual_view_renderer.py)"""
    dev = g._xyz.device
    out = pycopy.deepcopy(g)
    T = torch.tensor(M, dtype=torch.float32, device=dev)
    ph = torch.cat([g._xyz, torch.ones(g._xyz.shape[0], 1, device=dev)], 1)
    pos = (T @ ph.T).T[:, :3]
    Rm = T[:3, :3].cpu().numpy()
    quat = R_scipy.from_matrix(Rm).as_quat()  # xyzw
    qt = torch.tensor([quat[3], quat[0], quat[1], quat[2]], device=dev)  # wxyz
    w0, x0, y0, z0 = qt / qt.norm()
    w1, x1, y1, z1 = g._rotation.T
    nw = w0*w1 - x0*x1 - y0*y1 - z0*z1
    nx = w0*x1 + x0*w1 + y0*z1 - z0*y1
    ny = w0*y1 - x0*z1 + y0*w1 + z0*x1
    nz = w0*z1 + x0*y1 - y0*x1 + z0*w1
    rot = torch.stack([nw, nx, ny, nz], 1)
    out._xyz = torch.nn.Parameter(pos)
    out._rotation = torch.nn.Parameter(rot)
    return out

def compose_gaussians(mlist):
    """Compose multiple Gaussian models into one (EXACT from dual_view_renderer.py)"""
    if not mlist:
        return GR_GaussianModel(0, 0)
    valid = [m for m in mlist if hasattr(m, '_xyz') and m._xyz.shape[0] > 0]
    if not valid:
        return GR_GaussianModel(0, 0)
    base = pycopy.deepcopy(valid[0])
    for a in ['_xyz', '_features_dc', '_features_rest', '_scaling', '_rotation', '_opacity']:
        if hasattr(base, a):
            data = [getattr(m, a).data for m in valid if hasattr(m, a)]
            if data:
                setattr(base, a, torch.nn.Parameter(torch.cat(data, 0)))
    return base

def load_gaussian_model_from_ply(ply_path: str) -> GR_GaussianModel:
    """Load 3D Gaussian model from PLY file"""
    p = argparse.ArgumentParser(add_help=False)
    ModelParams(p)
    args, _ = p.parse_known_args(['--source_path', 'dummy', '--distill_feature_dim', '0'])
    gm = GR_GaussianModel(args.sh_degree, args.distill_feature_dim)
    gm.load_ply(ply_path)
    return gm

def load_robot_models(robot_links_dir: str):
    """Load robot link Gaussian models (EXACT from dual_view_renderer.py)"""
    link_models = {}
    for i in range(10):
        f = os.path.join(robot_links_dir, f"link{i}_default.ply")
        if os.path.exists(f):
            link_models[f"link{i}"] = load_gaussian_model_from_ply(f)
            print(f"📎 Loaded robot link: {f}")
    return link_models

def pose16_to_T_transposed(pose_flat16):
    """Convert 16-element pose to transformation matrix"""
    T = np.asarray(pose_flat16, dtype=np.float64).reshape(4,4).T
    T[3,:] = [0,0,0,1]
    R = T[:3,:3]
    U, S, Vt = np.linalg.svd(R)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:,-1] *= -1
        R = U @ Vt
    T[:3,:3] = R
    return T

# ROI and camera setup functions (from our improved renderer)
def find_latest_roi_json(base_dir: str) -> str | None:
    patterns = [
        os.path.join(base_dir, "*_table_roi_rot_*.json"),
        os.path.join(base_dir, "*_table_roi_*.json"),
    ]
    cands = []
    for pat in patterns:
        cands.extend(glob.glob(pat))
    if not cands:
        return None
    cands.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return cands[0]

def parse_roi(roi_path: str):
    with open(roi_path, "r") as f:
        data = json.load(f)
    
    if "rotated_rect" in data:
        rr = data["rotated_rect"]
        z = float(rr.get("z_level", 0.0))
        corners_xy = np.asarray(rr["corners_xy"], dtype=np.float32)
        corners3d = np.c_[corners_xy, np.full((4,), z, np.float32)]
        result_dict = dict(
            kind="rot",
            center_xy=np.asarray(rr["center_xy"], dtype=np.float32),
            size_wh=np.asarray(rr["size_wh"], dtype=np.float32),
            angle_rad=float(rr["angle_rad"]),
            z_level=z,
            corners3d=corners3d.astype(np.float32)
        )
    else:
        raise ValueError(f"Unrecognized ROI JSON schema in {roi_path}")
    
    C_xy = corners3d[:, :2].mean(axis=0)
    ang = np.arctan2(corners3d[:, 1] - C_xy[1], corners3d[:, 0] - C_xy[0])
    sorted_corners = corners3d[np.argsort(ang)]
    result_dict["corners3d"] = sorted_corners
    result_dict['center3d'] = sorted_corners.mean(axis=0).astype(np.float32)
    
    return result_dict

def mask_points_in_rotated_rect_xy(xy: np.ndarray, center_xy: np.ndarray, size_wh: np.ndarray, angle_rad: float) -> np.ndarray:
    """Boolean mask for (x,y) inside rotated rectangle."""
    cx, cy = center_xy
    w, h = size_wh
    xy0 = xy - np.array([cx, cy], dtype=np.float32)[None, :]
    ca, sa = np.cos(-angle_rad), np.sin(-angle_rad)  # rotate by -angle
    R2 = np.array([[ca, -sa], [sa, ca]], dtype=np.float32)
    uv = xy0 @ R2.T
    return (np.abs(uv[:,0]) <= w*0.5) & (np.abs(uv[:,1]) <= h*0.5)

def robust_z_band(z_vals: np.ndarray, z_center_mode: str, roi_z: float) -> tuple[float, float]:
    """Compute (z_center, half_band) using MAD with a minimum absolute band."""
    z_vals = np.asarray(z_vals, dtype=np.float32)
    if z_vals.size == 0:
        return float(roi_z), float(Z_BAND_ABS)
    
    z_med = float(np.median(z_vals))
    mad = float(np.median(np.abs(z_vals - z_med)))
    sigma_hat = 1.4826 * mad
    
    half_band = max(Z_BAND_ABS, Z_BAND_MAD_K * sigma_hat)
    if Z_BAND_MAX is not None:
        half_band = min(half_band, Z_BAND_MAX)
    
    z_center = float(roi_z) if z_center_mode == "roi" else z_med
    return z_center, half_band

def ordered_edges(corners3d: np.ndarray):
    return [(corners3d[0], corners3d[1]), (corners3d[1], corners3d[2]), (corners3d[2], corners3d[3]), (corners3d[3], corners3d[0])]

def table_normal_from_roi(env_pts: np.ndarray, corners3d: np.ndarray, z_level: float, z_band=0.03):
    x, y = corners3d[:, 0], corners3d[:, 1]
    xmin, xmax, ymin, ymax = x.min(), x.max(), y.min(), y.max()
    m_xy = (env_pts[:, 0] >= xmin) & (env_pts[:, 0] <= xmax) & (env_pts[:, 1] >= ymin) & (env_pts[:, 1] <= ymax)
    m_z = np.abs(env_pts[:, 2] - z_level) <= z_band
    P = env_pts[m_xy & m_z]
    
    if P.shape[0] < 200:
        n = np.array([0, 0, 1], np.float32)
    else:
        c = P.mean(axis=0)
        X = P - c
        _, _, vh = np.linalg.svd(X, full_matrices=False)
        n = vh[-1]
        n = n / (np.linalg.norm(n) + 1e-12)
    
    if n[2] < 0:
        n = -n
    return n

def pose_vec_to_4x4_matrix(pose_vec):
    """Convert pose vector to 4x4 transformation matrix"""
    if pose_vec.shape[0] != 16: 
        raise ValueError(f"Pose vector must have 16 elements, got {pose_vec.shape[0]}")
    return pose_vec.reshape((4, 4)).T

def project_graphics(p, fx, fy, cx, cy):
    """Project 3D points to 2D image coordinates"""
    z = p[:, 2]
    z[z==0] = 1e-6
    u = fx * (p[:, 0] / z) + cx
    v = -fy * (p[:, 1] / z) + cy
    return u, v, z

def in_img(u, v, z, W, H):
    """Check if projected points are within image bounds"""
    return (z > 1e-6) & (u >= 0) & (u < W) & (v >= 0) & (v < H)

def create_point_cloud_from_rgbd(rgb_image, depth_image, intrinsics):
    """Create point cloud from RGB-D images"""
    rgb_o3d = o3d.geometry.Image(cv2.cvtColor(rgb_image, cv2.COLOR_BGR2RGB))
    depth_o3d = o3d.geometry.Image(depth_image)
    rgbd_image = o3d.geometry.RGBDImage.create_from_color_and_depth(
        rgb_o3d, depth_o3d, depth_scale=1000.0, depth_trunc=10.0, convert_rgb_to_intensity=False
    )
    pcd = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd_image, intrinsics)
    return pcd

def estimate_pose_from_points(points_np):
    """Estimate pose from point cloud using PCA"""
    if points_np.shape[0] < 3: 
        return np.identity(4)
    centroid = np.mean(points_np, axis=0)
    points_centered = points_np - centroid
    covariance_matrix = np.cov(points_centered, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance_matrix)
    sort_order = np.argsort(eigenvalues)[::-1]
    rot_matrix = eigenvectors[:, sort_order]
    if np.linalg.det(rot_matrix) < 0: 
        rot_matrix[:, -1] *= -1
    pose = np.identity(4)
    pose[:3, :3] = rot_matrix
    pose[:3, 3] = centroid
    return pose

def compose_quaternions(T_move, quats_original_torch):
    """Compose quaternions for rotation transformation"""
    rot_mat_move = T_move[:3, :3]
    quat_move_xyzw = R_scipy.from_matrix(rot_mat_move).as_quat()
    quats_original_np_xyzw = quats_original_torch.detach().cpu().numpy()[:, [1, 2, 3, 0]]
    r_move = R_scipy.from_quat(quat_move_xyzw)
    r_original = R_scipy.from_quat(quats_original_np_xyzw)
    r_new = r_move * r_original
    quats_new_xyzw = r_new.as_quat()
    quats_new_wxyz = torch.from_numpy(quats_new_xyzw[:, [3, 0, 1, 2]]).float().to(quats_original_torch.device)
    return quats_new_wxyz

def save_updated_model_both_iters(gaussians_updated, out_dir, iteration_name_fallback="iteration_30000"):
    """Save updated PLY model to both iteration directories"""
    # Primary save
    src_dir = os.path.join(out_dir, "point_cloud", iteration_name_fallback)
    os.makedirs(src_dir, exist_ok=True)
    src_ply = os.path.join(src_dir, "point_cloud.ply")
    gaussians_updated.save_ply(src_ply)

    # Mirror to iteration_15000 for rollout loader
    dst_dir = os.path.join(out_dir, "point_cloud", "iteration_15000")
    os.makedirs(dst_dir, exist_ok=True)
    dst_ply = os.path.join(dst_dir, "point_cloud.ply")

    # Skip copy if same file (prevents shutil.SameFileError)
    same = False
    try:
        same = os.path.exists(src_ply) and os.path.exists(dst_ply) and os.path.samefile(src_ply, dst_ply)
    except (FileNotFoundError, OSError):
        same = (os.path.realpath(src_ply) == os.path.realpath(dst_ply)) if os.path.exists(src_ply) and os.path.exists(dst_ply) else False

    if same:
        print("  -> Source and destination are the same; skipping mirror copy to iteration_15000.")
    else:
        shutil.copyfile(src_ply, dst_ply)

class MaskCLIPFeaturizer(nn.Module):
    """MaskCLIP featurizer for object segmentation"""
    def __init__(self, device='cuda'):
        super().__init__()
        self.device = device
        if not ENV_UPDATE_AVAILABLE:
            raise ImportError("MaskCLIP not available")
        self.model, _ = maskclip_onnx.clip.load(
            "ViT-L/14@336px",
            download_root=os.path.join(os.path.expanduser('~'), '.cache', 'torch')
        )
        self.model.to(self.device).eval()
        self.patch_size = self.model.visual.patch_size
        self.text_tokenizer = maskclip_onnx.clip.tokenize

    def forward(self, img_tensor):
        b, _, input_size_h, input_size_w = img_tensor.shape
        with torch.no_grad():
            features = self.model.get_patch_encodings(img_tensor).to(torch.float32)
        patch_h = input_size_h // self.patch_size
        patch_w = input_size_w // self.patch_size
        return features.reshape(b, patch_h, patch_w, -1).permute(0, 3, 1, 2)

    def get_text_features(self, text_queries: list):
        tokens = self.text_tokenizer(text_queries).to(self.device)
        with torch.no_grad():
            text_feat = self.model.encode_text(tokens)
        text_feat = text_feat / text_feat.norm(dim=-1, keepdim=True)
        return text_feat.to(torch.float32)

def get_camera_matrices(position: np.ndarray, target: np.ndarray, world_up: np.ndarray, tilt_degrees: float = 0.0):
    forward_parallel = target - position
    forward_parallel -= np.dot(forward_parallel, world_up) * world_up
    z_axis_level = forward_parallel / (np.linalg.norm(forward_parallel) + 1e-12)
    x_axis_level = np.cross(z_axis_level, world_up)
    x_axis_level /= (np.linalg.norm(x_axis_level) + 1e-12)
    y_axis_level = np.cross(z_axis_level, x_axis_level)
    R_level = np.column_stack([x_axis_level, y_axis_level, z_axis_level])
    
    tilt_rad = np.deg2rad(tilt_degrees)
    tilt_rotation = R_scipy.from_rotvec(tilt_rad * x_axis_level).as_matrix()
    R_final_pose = tilt_rotation @ R_level
    
    C_pose = np.eye(4)
    C_pose[:3, :3] = R_final_pose
    C_pose[:3, 3] = position
    V_view = np.linalg.inv(C_pose)
    
    return C_pose, V_view

def setup_agent_camera(gaussians: GR_GaussianModel, roi: dict, img_w: int, img_h: int, fov_y_deg: float, camera_offset: float, front_marker_height: float, camera_tilt: float):
    """Set up agent view camera"""
    env_pts = gaussians._xyz.detach().cpu().numpy()
    up_world = table_normal_from_roi(env_pts, roi["corners3d"], roi["z_level"])
    
    edges = ordered_edges(roi["corners3d"])
    candidates = []
    
    for (a, b) in edges:
        edge_vec = (b - a)
        t_edge = edge_vec / (np.linalg.norm(edge_vec) + 1e-12)
        mid = (a + b) * 0.5
        s_normal = np.cross(up_world, t_edge)
        s_normal /= (np.linalg.norm(s_normal) + 1e-12)
        
        if np.dot(mid - roi["center3d"], s_normal) < 0:
            t_edge *= -1
            s_normal *= -1
        
        candidates.append(dict(mid=mid, s_normal=s_normal))
    
    robot_base_pos = np.zeros(3)
    c2r = robot_base_pos - roi["center3d"]
    c2r -= np.dot(c2r, up_world) * up_world
    v_robot_plane = c2r / (np.linalg.norm(c2r) + 1e-12)
    
    front_wall = max(candidates, key=lambda c: np.dot(c["s_normal"], -v_robot_plane))
    
    front_point = front_wall["mid"] + front_marker_height * up_world
    render_camera_pos = front_point + front_wall["s_normal"] * camera_offset
    
    C_agent, V_agent = get_camera_matrices(render_camera_pos, roi["center3d"], up_world, tilt_degrees=camera_tilt)
    
    FoVy = np.deg2rad(fov_y_deg)
    FoVx = 2 * np.arctan(np.tan(FoVy / 2) * (img_w / img_h))
    
    agent_cam = AgentDummyCamera(R=V_agent[:3, :3].T, T=V_agent[:3, 3], FoVx=FoVx, FoVy=FoVy, W=img_w, H=img_h)
    
    return agent_cam, C_agent

def list_demos(f):
    """List available demos in HDF5 file"""
    return sorted(int(k.split("_")[-1]) for k in f["data"].keys() if k.startswith("demo_"))

def load_demo_delta_actions(path, demo_index):
    """Load demo actions and initialization from HDF5 file"""
    with h5py.File(path, "r") as f:
        demos = list_demos(f)
        if demo_index not in demos:
            raise ValueError(f"demo_{demo_index} not found; available={demos}")
        
        g = f[f"data/demo_{demo_index}"]
        deltas = g["actions"][:].astype(np.float64)
        init = {}
        obs = g["obs"]
        
        if "joint_states" in obs:
            q7 = obs["joint_states"][0]
            q9 = np.zeros(9)
            q9[:7] = q7
            init["q0"] = q9
        
        if "ee_states" in obs:
            init["A0"] = pose16_to_T_transposed(obs["ee_states"][0])
        
        if "gripper_states" in obs:
            init["grip0"] = float(obs["gripper_states"][0][0])
        
        return deltas, init

def render_agent_rgb_depth(camera: AgentDummyCamera, scene: GR_GaussianModel):
    """Render RGB and depth from agent view camera"""
    class SimplePipeline:
        def __init__(self):
            self.convert_SHs_python = False
            self.compute_cov3D_python = False
            self.debug = False
    
    pipeline = SimplePipeline()
    background = torch.tensor([0, 0, 0], dtype=torch.float32, device="cuda")
    
    with torch.no_grad():
        out = render(camera, scene, pipeline, background)
        rgb_tensor = out["render"]
        depth_tensor = out.get("render_depth", None)
    
    rgb_np = rgb_tensor.permute(1, 2, 0).cpu().numpy().clip(0, 1)
    rgb_image = (rgb_np * 255).astype(np.uint8)
    
    if depth_tensor is not None:
        depth_np = depth_tensor.cpu().numpy()
    else:
        depth_np = np.zeros((camera.image_height, camera.image_width), dtype=np.float32)
    
    return rgb_image, depth_np

class FrankaGaussianEnv:
    """Environment class for demo replay with Gaussian splatting"""
    def __init__(self, static_scene, unfiltered_scene, link_models, args):
        self.z_scene_offset = args.z_scene_offset
        self.x_base_offset = args.x_base_offset
        self.y_base_offset = args.y_base_offset
        self.z_base_offset = args.z_base_offset
        self.static_scene = static_scene
        self.unfiltered_scene = unfiltered_scene
        self.link_models = link_models
        
        # Setup hand-eye renderer
        self.handeye_renderer = GaussianSplatRenderer(args.env_model_path, args.env_model_path, invert=False)
        
        # Initialize robot kinematics
        self.robot_kin = FrankaEmikaPanda()
        self.robot_kin.q = self.robot_kin.default_joint_pos.copy()
        
        # End effector setup
        ee_cands = ['panda_hand_tcp', 'panda_hand', 'panda_link8', 'link8', 'tool0']
        self.end_link = None
        if hasattr(self.robot_kin, 'link_dict'):
            for n in ee_cands:
                if n in self.robot_kin.link_dict:
                    self.end_link = self.robot_kin.link_dict[n]
                    break
        if self.end_link is None:
            self.end_link = self.robot_kin.ee_links[0]
        
        # PLY to kinematic mapping
        self.ply_to_kin = {
            "link0": 1, "link1": 2, "link2": 3, "link3": 4,
            "link4": 5, "link5": 6, "link6": 7, "link7": 8,
            "link8": 11, "link9": 12
        }

    def _fkine_all_offset(self, Q):
        """Get all link poses and apply the XYZ base offset."""
        Ts = self.robot_kin.fkine_all(Q)
        for i, T in enumerate(Ts):
            A = T.A.copy()
            A[0,3] -= self.x_base_offset
            A[1,3] -= self.y_base_offset
            A[2,3] -= self.z_base_offset
            Ts[i] = SE3(A)
        return Ts

    def get_agent_scene(self):
        """Get agent view scene (filtered environment + robot)"""
        scene_with_offset = pycopy.deepcopy(self.static_scene)
        scene_with_offset._xyz.data += torch.tensor([0,0,self.z_scene_offset], device=scene_with_offset._xyz.device)
        
        poses = self._fkine_all_offset(self.robot_kin.q)
        rlinks = []
        for name, m in self.link_models.items():
            idx = self.ply_to_kin.get(name)
            if idx and idx < len(poses):
                rlinks.append(transform_gaussians(m, poses[idx].A))
        
        robot_g = compose_gaussians(rlinks)
        agent_scene = compose_gaussians([scene_with_offset, robot_g])
        return agent_scene

    def get_handeye_scene(self):
        """Get hand-eye view scene (unfiltered environment + robot)"""
        scene_with_offset = pycopy.deepcopy(self.unfiltered_scene)
        scene_with_offset._xyz.data += torch.tensor([0,0,self.z_scene_offset], device=scene_with_offset._xyz.device)
        
        poses = self._fkine_all_offset(self.robot_kin.q)
        rlinks = []
        for name, m in self.link_models.items():
            idx = self.ply_to_kin.get(name)
            if idx and idx < len(poses):
                rlinks.append(transform_gaussians(m, poses[idx].A))
        
        robot_g = compose_gaussians(rlinks)
        handeye_scene = compose_gaussians([scene_with_offset, robot_g])
        return handeye_scene

    def reset_to_qpos(self, qpos):
        assert len(qpos) == 9
        self.robot_kin.q = qpos.copy()

    def initialize(self, init):
        if "q0" in init:
            q = init["q0"].copy()
            if "grip0" in init:
                g = float(init["grip0"]) * 0.5
                q[7] = q[8] = g
            self.reset_to_qpos(q)
        elif "A0" in init:
            A0 = init["A0"]
            self._ik_to_pose(SE3.Rt(A0[:3,:3], A0[:3,3], check=False))
            if "grip0" in init:
                g = float(init["grip0"]) * 0.5
                self.robot_kin.q[7] = self.robot_kin.q[8] = g

    def step(self, dp_tool, rvec_tool, grip_width_m):
        Tep = self.robot_kin.fkine(self.robot_kin.q, end=self.end_link)
        R_new = Tep.R * SO3.Exp(rvec_tool)
        p_new = Tep.t + (Tep.R @ dp_tool)
        self._ik_to_pose(SE3.Rt(R_new, p_new))
        fj = float(grip_width_m) * 0.5
        self.robot_kin.q[7] = self.robot_kin.q[8] = fj

    def _ik_to_pose(self, Tgoal: SE3):
        sol = self.robot_kin.ikine_LM(Tgoal, end=self.end_link, q0=self.robot_kin.q[:7].copy(), joint_limits=False)
        if sol.success:
            self.robot_kin.q[:7] = sol.q

    def get_end_effector_pose(self):
        """Get end effector pose with offset applied"""
        ee_pose = self.robot_kin.fkine(self.robot_kin.q, end=self.end_link).A
        ee_pose[0,3] -= self.x_base_offset
        ee_pose[1,3] -= self.y_base_offset
        ee_pose[2,3] -= self.z_base_offset
        return ee_pose

    def set_robot_state_from_hdf5_data(self, demo_data, timestep):
        """
        🛠️ STATE CONSISTENCY FIX: Set environment robot state to exactly match HDF5 data
        
        This ensures the environment state used for point cloud rendering
        exactly matches the state used for agent_pos extraction.
        """
        obs = demo_data['obs']
        
        # Extract and set joint states from HDF5
        if 'joint_states' in obs:
            joint_states = obs['joint_states'][timestep]  # [7]
            # Set joint positions in environment
            self.robot_kin.q[:7] = joint_states.copy()
            
        # Extract and set gripper states from HDF5
        if 'gripper_states' in obs:
            gripper_state = obs['gripper_states'][timestep]
            # Set gripper position in environment (gripper uses half-width)
            gripper_half_width = float(gripper_state[0]) * 0.5
            self.robot_kin.q[7] = gripper_half_width
            self.robot_kin.q[8] = gripper_half_width
        
        print(f"   🔧 Environment state synced to HDF5 timestep {timestep}")

    def reset_to_qpos(self, q):
        """Reset robot to specific joint configuration"""
        if len(q) >= 7:
            self.robot_kin.q[:7] = q[:7].copy()
        if len(q) >= 9:
            self.robot_kin.q[7] = q[7]
            self.robot_kin.q[8] = q[8]

def create_cropped_gaussian_model(original_ply_path: str, roi: dict) -> GR_GaussianModel:
    """Create a cropped Gaussian model using ROI filtering"""
    # Load original model
    original_gaussians = load_gaussian_model_from_ply(original_ply_path)
    
    # Apply ROI filtering
    original_pts = original_gaussians._xyz.detach().cpu().numpy().astype(np.float32)
    xy = original_pts[:, :2]
    
    # XY filtering
    if roi["kind"] == "rot":
        mask_xy = mask_points_in_rotated_rect_xy(xy, roi["center_xy"], roi["size_wh"], roi["angle_rad"])
    else:
        x_c, y_c = roi["corners3d"][:, 0], roi["corners3d"][:, 1]
        xmin, xmax, ymin, ymax = x_c.min(), x_c.max(), y_c.min(), y_c.max()
        mask_xy = (xy[:,0] >= xmin) & (xy[:,0] <= xmax) & (xy[:,1] >= ymin) & (xy[:,1] <= ymax)
    
    # Z filtering
    z_center, half_band = robust_z_band(original_pts[mask_xy, 2], Z_CENTER_MODE, roi["z_level"])
    mask_z = np.abs(original_pts[:,2] - z_center) <= half_band
    final_mask = mask_xy & mask_z
    
    print(f"   Filtering: {final_mask.sum():,} / {len(final_mask):,} points kept ({100.0*final_mask.sum()/len(final_mask):.1f}%)")
    
    # Create new model with filtered points
    cropped_gaussians = GR_GaussianModel(
        sh_degree=original_gaussians.active_sh_degree, 
        distill_feature_dim=0
    )
    
    # Copy filtered attributes
    for attr in ['_xyz', '_features_dc', '_features_rest', '_scaling', '_rotation', '_opacity', 'max_radii2D', '_features_extra']:
        if hasattr(original_gaussians, attr):
            t = getattr(original_gaussians, attr)
            if t is None: 
                continue
            if isinstance(t, torch.nn.Parameter): 
                t = t.data
            if t.shape[0] > 0: 
                setattr(cropped_gaussians, attr, torch.nn.Parameter(t[final_mask]))
    
    return cropped_gaussians

def render_agent_rgb_depth(camera: AgentDummyCamera, scene: GR_GaussianModel):
    """Render RGB and depth from agent view camera"""
    class SimplePipeline:
        def __init__(self):
            self.convert_SHs_python = False
            self.compute_cov3D_python = False
            self.debug = False
    
    pipeline = SimplePipeline()
    background = torch.tensor([0, 0, 0], dtype=torch.float32, device="cuda")
    
    with torch.no_grad():
        out = render(camera, scene, pipeline, background)
        rgb_tensor = out["render"]
        depth_tensor = out.get("render_depth", None)
    
    rgb_np = rgb_tensor.permute(1, 2, 0).cpu().numpy().clip(0, 1)
    rgb_image = (rgb_np * 255).astype(np.uint8)
    
    if depth_tensor is not None:
        depth_np = depth_tensor.cpu().numpy()
    else:
        depth_np = np.zeros((camera.image_height, camera.image_width), dtype=np.float32)
    
    return rgb_image, depth_np

def update_environment_for_demo(demo_idx, args):
    """
    Update environment based on the first frame of the specified demo
    This is the EXACT logic from create_zarr_with_demo_switching_working.py
    """
    if not ENV_UPDATE_AVAILABLE:
        print(f"⚠️  Skipping environment update for demo {demo_idx} - required dependencies not available")
        return False
    
    print(f"\n🔄 [ENVIRONMENT UPDATE] Processing demo {demo_idx}...")
    print(f"   Loading GS model from: {args.env_model_path}")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load GS model for updating (args should have all params from get_combined_args)
    gaussians = GaussianModel(args.sh_degree, args.distill_feature_dim)
    gaussians.training_setup(args)
    scene = Scene(args, gaussians, load_iteration=-1, shuffle=False)
    xyz_world_master = gaussians.get_xyz.detach().cpu().numpy()
    
    # Load decoders/segmenters for environment updating
    decoder = skip_feat_decoder(args.distill_feature_dim, part_level=True).to(device)
    decoder.load_state_dict(torch.load(os.path.join(args.env_model_path, "feat_decoder.pth"), map_location="cpu"))
    decoder.eval()
    segm = featsplat_editor.clip_segmenter(gaussians, decoder)
    
    # Load MobileSAMV2 and CLIP models
    mobilesamv2, ObjAwareModel, sam_predictor = torch.hub.load(
        "RogerQi/MobileSAMV2", args.mobilesamv2_encoder_name, trust_repo=True
    )
    mobilesamv2.to(device=device).eval()
    clip_featurizer = MaskCLIPFeaturizer(device=device)
    
    # Load intrinsics
    try:
        d_intr = np.load(os.path.join(args.source_path, args.intrinsics))
        fx_orig = float(d_intr["fx"])
        fy_orig = float(d_intr["fy"])
        cx_orig = float(d_intr["ppx"])
        cy_orig = float(d_intr["ppy"])
        rgb_path_orig = os.path.join(args.source_path, args.rgb_file)
        H_orig, W_orig, _ = cv2.imread(rgb_path_orig).shape
    except FileNotFoundError:
        print("[WARN] Intrinsics or original RGB file not found. Using placeholder intrinsics.")
        fx_orig = fy_orig = 525.0
        cx_orig = cy_orig = None
        H_orig = W_orig = None
    
    base_path_update = f"data/demo_{demo_idx}"
    
    # Load demo data for environment update
    with h5py.File(args.demo_file_update, 'r') as fupd:
        if base_path_update + "/obs/eye_in_hand_rgb" not in fupd:
            print(f"[WARN] {base_path_update} not in update HDF5; skipping update for this demo.")
            return False
        
        bgr_image_raw = fupd[f'{base_path_update}/obs/eye_in_hand_rgb'][0]
        depth_mm_raw = fupd[f'{base_path_update}/obs/eye_in_hand_rgb_depth'][0]
        pose_vec = fupd[f'{base_path_update}/obs/ee_states'][0]
    
    H_new, W_new = depth_mm_raw.shape
    bgr_image_resized = cv2.resize(bgr_image_raw, (W_new, H_new), interpolation=cv2.INTER_LINEAR)
    
    # Calculate camera intrinsics
    if H_orig is not None and W_orig is not None and cx_orig is not None:
        scale_x, scale_y = W_new / W_orig, H_new / H_orig
        fx, fy = fx_orig * scale_x, fy_orig * scale_y
        cx, cy = cx_orig * scale_x, cy_orig * scale_y
    else:
        fx = fy = 525.0
        cx, cy = W_new / 2.0, H_new / 2.0
    
    o3d_intrinsics = o3d.camera.PinholeCameraIntrinsic(W_new, H_new, fx, fy, cx, cy)
    
    # Calculate camera pose
    bTg = pose_vec_to_4x4_matrix(pose_vec)
    cam_pose_in_world = bTg @ gTc
    
    # Process Gaussian points visibility
    world_to_cam_transform = np.linalg.inv(cam_pose_in_world)
    R_mat, t_vec = world_to_cam_transform[:3, :3], world_to_cam_transform[:3, 3]
    xyz_world = xyz_world_master
    xyz_in_cam_frame = (R_mat @ xyz_world.T).T + t_vec
    u, v, z = project_graphics(xyz_in_cam_frame, fx, fy, cx, cy)
    visible_mask = in_img(u, v, z, W_new, H_new)
    print(f"  -> Visible Gaussians: {visible_mask.sum()}")
    
    # Segment objects using GS and RGB-D
    visible_gs_pcds_world = {}
    full_gs_masks_to_move = {}
    
    # GS-based segmentation
    with torch.no_grad():
        for name, data in OBJECTS_TO_SEGMENT.items():
            s_pos_raw = segm.compute_similarity_one(data["query"], level="object")
            if isinstance(s_pos_raw, torch.Tensor): 
                s_pos_raw = s_pos_raw.cpu().numpy()
            mask_pos = (s_pos_raw > args.gs_pos_thresh)
            
            if data.get("neg_query"):
                s_neg_raw = segm.compute_similarity_one(data["neg_query"], level="object")
                if isinstance(s_neg_raw, torch.Tensor): 
                    s_neg_raw = s_neg_raw.cpu().numpy()
                mask_pos &= (s_neg_raw < args.gs_neg_thresh)
            
            clean_full_mask = edit_utils.cluster_instance(xyz_world, mask_pos)
            full_gs_masks_to_move[name] = clean_full_mask
            
            final_visible_mask = clean_full_mask & visible_mask
            if np.sum(final_visible_mask) > args.min_points:
                pcd = o3d.geometry.PointCloud()
                pcd.points = o3d.utility.Vector3dVector(xyz_world[final_visible_mask])
                visible_gs_pcds_world[name] = pcd
    
    # RGB-D based segmentation
    rgb_image = cv2.cvtColor(bgr_image_resized, cv2.COLOR_BGR2RGB)
    demo_pcds_world = {}
    
    obj_results = ObjAwareModel(rgb_image, device=device, imgsz=args.sam_size, 
                                   conf=0.4, iou=0.9, verbose=False)
    input_boxes_tensor = obj_results[0].boxes.xyxy
    
    if len(input_boxes_tensor) > 0:
        sam_predictor.set_image(rgb_image, image_format="RGB")
        input_boxes_np = input_boxes_tensor.cpu().numpy()
        all_masks_list = [
            torch.from_numpy(sam_predictor.predict(box=box, multimask_output=False)[0][0]).to(device)
            for box in input_boxes_np
        ]
        all_masks = torch.stack(all_masks_list)
        
        # CLIP feature extraction
        img_pil = Image.fromarray(rgb_image)
        clip_preprocess = T.Compose([
            T.Resize((336, 336)), T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        img_tensor = clip_preprocess(img_pil).unsqueeze(0).to(device)
        image_feat_map = clip_featurizer(img_tensor)
        image_feat_map_resized = torch.nn.functional.interpolate(
            image_feat_map, size=(H_new, W_new), mode='bilinear', align_corners=False
        )
        
        object_features, valid_masks = [], []
        for mask in all_masks:
            if mask.sum() > args.min_points:
                valid_masks.append(mask)
                obj_feat = image_feat_map_resized[0, :, mask].mean(dim=1)
                object_features.append(obj_feat / obj_feat.norm())
        
        if object_features:
            object_features = torch.stack(object_features)
            all_masks = torch.stack(valid_masks)
            
            for name, data in OBJECTS_TO_SEGMENT.items():
                text_feat = clip_featurizer.get_text_features([data['query']])
                similarities = object_features @ text_feat.T
                if similarities.numel() == 0:
                    continue
                best_match_idx = similarities.argmax()
                mask_2d = all_masks[best_match_idx].cpu().numpy()
                if np.sum(mask_2d) > 0:
                    masked_bgr = bgr_image_resized.copy()
                    masked_bgr[~mask_2d] = 0
                    masked_depth = depth_mm_raw.copy()
                    masked_depth[~mask_2d] = 0
                    pcd_cam = create_point_cloud_from_rgbd(masked_bgr, masked_depth, o3d_intrinsics)
                    pcd_world = pcd_cam.transform(cam_pose_in_world)
                    pcd_world, _ = pcd_world.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
                    if len(pcd_world.points) > args.min_points:
                        demo_pcds_world[name] = pcd_world
    
    # Apply transforms to Gaussians
    print("  -> Applying object transforms to Gaussians...")
    gaussians_updated = deepcopy(gaussians)
    for name in OBJECTS_TO_SEGMENT.keys():
        if name not in visible_gs_pcds_world or name not in demo_pcds_world:
            continue
        
        gs_points = np.asarray(visible_gs_pcds_world[name].points)
        demo_points = np.asarray(demo_pcds_world[name].points)
        pose_gs = estimate_pose_from_points(gs_points)
        pose_demo = estimate_pose_from_points(demo_points)
        T_move = pose_demo @ np.linalg.inv(pose_gs)
        
        full_mask = full_gs_masks_to_move.get(name)
        if full_mask is None or not np.any(full_mask):
            continue
        
        full_object_pcd = o3d.geometry.PointCloud()
        full_object_pcd.points = o3d.utility.Vector3dVector(xyz_world[full_mask])
        object_bbox = full_object_pcd.get_oriented_bounding_box()
        object_bbox.scale(1.0, center=object_bbox.center)
        
        full_gs_pcd = o3d.geometry.PointCloud()
        full_gs_pcd.points = o3d.utility.Vector3dVector(xyz_world)
        indices_to_move = object_bbox.get_point_indices_within_bounding_box(full_gs_pcd.points)
        object_mask_to_move = np.zeros(len(xyz_world), dtype=bool)
        object_mask_to_move[indices_to_move] = True
        full_gs_masks_to_move[name] = object_mask_to_move
        
        with torch.no_grad():
            positions_torch = gaussians_updated.get_xyz[object_mask_to_move]
            rotations_torch = gaussians_updated.get_rotation[object_mask_to_move]
            pos_np = positions_torch.detach().cpu().numpy()
            pos_hom = np.hstack((pos_np, np.ones((pos_np.shape[0], 1))))
            new_pos_hom = (T_move @ pos_hom.T).T
            new_positions_torch = torch.from_numpy(new_pos_hom[:, :3]).float().to(device)
            new_rotations_torch = compose_quaternions(T_move, rotations_torch)
            gaussians_updated._xyz[object_mask_to_move] = new_positions_torch
            gaussians_updated._rotation[object_mask_to_move] = new_rotations_torch
    
    # Save updated environment
    demo_output_dir = os.path.join(args.updated_scene_dir, f"demo_{demo_idx}")
    print(f"  -> Saving updated GS to {demo_output_dir}...")
    if hasattr(scene, 'loaded_iter') and scene.loaded_iter is not None:
        iteration_name_fallback = f"iteration_{scene.loaded_iter}"
    else:
        iteration_name_fallback = "iteration_30000"
    os.makedirs(os.path.join(demo_output_dir, "point_cloud", iteration_name_fallback), exist_ok=True)
    save_updated_model_both_iters(gaussians_updated, demo_output_dir, iteration_name_fallback)
    
    # Copy supporting files including ROI JSON
    for filename in ["feat_decoder.pth", "cameras.json", "input.ply", "cfg_args"]:
        src = os.path.join(args.env_model_path, filename)
        dst = os.path.join(demo_output_dir, filename)
        if os.path.exists(src) and not os.path.exists(dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copyfile(src, dst)
    
    # Copy ROI JSON files from the source environment
    roi_source_dir = os.path.join(args.env_model_path, "point_cloud", "iteration_15000")
    roi_dest_dir = os.path.join(demo_output_dir, "point_cloud", "iteration_15000")
    os.makedirs(roi_dest_dir, exist_ok=True)
    
    # Find and copy all ROI JSON files
    roi_files = [f for f in os.listdir(roi_source_dir) if f.endswith('.json') and 'roi' in f]
    for roi_file in roi_files:
        src_roi = os.path.join(roi_source_dir, roi_file)
        dst_roi = os.path.join(roi_dest_dir, roi_file)
        if os.path.exists(src_roi) and not os.path.exists(dst_roi):
            shutil.copyfile(src_roi, dst_roi)
            print(f"  -> Copied ROI file: {roi_file}")
    
    print(f"✅ Environment update completed for demo {demo_idx}")
    return True

def main():
    parser = argparse.ArgumentParser(description="Demo Replay with Improved Dual View RGBD Rendering + Environment Updating")
    
    # Add ModelParams, OptimizationParams, PipelineParams if environment updating is available
    if ENV_UPDATE_AVAILABLE:
        ModelParams(parser)
        OptimizationParams(parser)
        PipelineParams(parser)
        # Set defaults for model path
        parser.set_defaults(model_path="./objects_data_large_org_out", source_path="./objects_data_large_org")
    
    # Basic replay parameters
    parser.add_argument("--env_model_path", type=str, default="./objects_data_large_org_out")
    parser.add_argument("--robot_links_dir", type=str, default="./robot")
    parser.add_argument("--demo_file", type=str, default="/home/carl_lab/Riad/graspbility/GraspSplats/new_background_grasp_data_low_depth_with_delta_agent_new.hdf5")
    parser.add_argument("--demo_index", type=int, default=0)
    parser.add_argument("--img_w", type=int, default=IMG_WIDTH)
    parser.add_argument("--img_h", type=int, default=IMG_HEIGHT)
    parser.add_argument("--fov_y", type=float, default=FOV_Y_DEG)
    parser.add_argument("--num_steps", type=int, default=300)
    parser.add_argument("--dt", type=float, default=0.02)
    
    # Offset parameters (EXACT from create_zarr_with_demo_switching_working.py)
    parser.add_argument("--z_scene_offset", type=float, default=0.01)
    parser.add_argument("--x_base_offset", type=float, default=-0.045)
    parser.add_argument("--y_base_offset", type=float, default=0.010)
    parser.add_argument("--z_base_offset", type=float, default=0.09)
    
    # Camera parameters
    parser.add_argument("--camera_offset", type=float, default=CAMERA_OFFSET)
    parser.add_argument("--front_marker_height", type=float, default=FRONT_MARKER_HEIGHT)
    parser.add_argument("--camera_tilt", type=float, default=CAMERA_TILT_DEGREES)
    
    # Output parameters
    parser.add_argument("--save_plots", action="store_true", help="Save plots to files")
    parser.add_argument("--output_dir", type=str, default="./demo_replay_output", help="Output directory for plots")
    parser.add_argument("--plot_interval", type=int, default=10, help="Save plot every N steps")
    
    # Demo-specific environment directory (from create_zarr_with_demo_switching_working.py)
    parser.add_argument("--updated_scene_dir", type=str, default="./output_updated_scene",
                       help="Directory containing demo-specific updated environments (demo_0, demo_1, etc.)")
    
    # Environment updating parameters (from create_zarr_with_demo_switching_working.py)
    parser.add_argument("--create_demo_env", action="store_true",
                       help="Create/update demo-specific environment before replaying")
    parser.add_argument("--demo_file_update", type=str, default="/home/carl_lab/Riad/graspbility/GraspSplats/new_background_grasp_data_low_depth_with_delta_agent_new.hdf5",
                       help="HDF5 file used for environment updating (contains eye_in_hand RGB-D + poses)")
    parser.add_argument("--intrinsics", default="rgb_intrinsics.npz")
    parser.add_argument("--rgb_file", default="images/8.png")
    parser.add_argument("--min_points", type=int, default=100)
    parser.add_argument("--gs_pos_thresh", type=float, default=0.75)
    parser.add_argument("--gs_neg_thresh", type=float, default=0.70)
    parser.add_argument("--sam_size", type=int, default=1024)
    parser.add_argument("--mobilesamv2_encoder_name", type=str, default="mobilesamv2_efficientvit_l2")
    
    # Parse arguments using get_combined_args if available, otherwise regular parse
    if ENV_UPDATE_AVAILABLE:
        args = get_combined_args(parser)
    else:
        args = parser.parse_args()
        # Add missing attributes for basic operation
        args.sh_degree = 3
        args.distill_feature_dim = 0
    
    print("🚀 Starting Demo Replay with Improved Dual View RGBD Rendering...")
    print("=" * 80)
    print("📋 Configuration:")
    print(f"   Demo file: {args.demo_file}")
    print(f"   Demo index: {args.demo_index}")
    print(f"   Default environment: {args.env_model_path}")
    print(f"   Updated scenes directory: {args.updated_scene_dir}")
    print(f"   Robot links: {args.robot_links_dir}")
    print(f"   Image size: {args.img_w}x{args.img_h}")
    print(f"   Max steps: {args.num_steps}")
    print("📐 Offset parameters (from create_zarr_with_demo_switching_working.py):")
    print(f"   z_scene_offset: {args.z_scene_offset}")
    print(f"   x_base_offset: {args.x_base_offset}")
    print(f"   y_base_offset: {args.y_base_offset}")
    print(f"   z_base_offset: {args.z_base_offset}")
    print("=" * 80)
    
    # Create output directory
    if args.save_plots:
        os.makedirs(args.output_dir, exist_ok=True)
        print(f"📁 Output directory: {args.output_dir}")
    
    # 🌟 DEMO-SPECIFIC ENVIRONMENT CREATION & LOADING (from create_zarr_with_demo_switching_working.py)
    # This follows the exact pattern from the reference code where each demo can have
    # its own updated environment based on the first frame of that demo
    print(f"\n🔍 Checking for demo-specific environment for demo {args.demo_index}...")
    demo_specific_env_path = os.path.join(args.updated_scene_dir, f"demo_{args.demo_index}")
    demo_env_ply = os.path.join(demo_specific_env_path, "point_cloud", "iteration_15000", "point_cloud.ply")
    
    # Check if we should create the environment
    if args.create_demo_env:
        if not os.path.exists(demo_env_ply):
            print(f"🔨 Creating demo-specific environment for demo {args.demo_index}...")
            try:
                success = update_environment_for_demo(args.demo_index, args)
                if success:
                    print(f"✅ Successfully created demo-specific environment")
                    env_model_path = demo_specific_env_path
                else:
                    print(f"⚠️  Failed to create demo-specific environment, using default")
                    env_model_path = args.env_model_path
            except Exception as e:
                print(f"❌ Error creating demo-specific environment: {e}")
                print(f"   Using default environment instead")
                import traceback
                traceback.print_exc()
                env_model_path = args.env_model_path
        else:
            print(f"✅ Demo-specific environment already exists for demo {args.demo_index}")
            print(f"   Path: {demo_specific_env_path}")
            env_model_path = demo_specific_env_path
    else:
        # Just check if it exists, don't create it
        if os.path.exists(demo_env_ply):
            print(f"✅ Found demo-specific environment for demo {args.demo_index}")
            print(f"   Path: {demo_specific_env_path}")
            env_model_path = demo_specific_env_path
        else:
            print(f"ℹ️  No demo-specific environment found for demo {args.demo_index}")
            print(f"   Looking in: {demo_specific_env_path}")
            print(f"   💡 Tip: Use --create_demo_env to create it automatically")
            print(f"   Using default environment: {args.env_model_path}")
            env_model_path = args.env_model_path
    
    # 1. Load environment and robot models
    print("📂 Loading environment and robot models...")
    
    # Try iteration_15000 first (where demo-specific envs are saved), then fallback to iteration_3000
    gs_ply_candidates = [
        os.path.join(env_model_path, "point_cloud", "iteration_15000", "point_cloud.ply"),
        os.path.join(env_model_path, "point_cloud", "iteration_3000", "point_cloud.ply"),
        os.path.join(args.env_model_path, "point_cloud", "iteration_15000", "point_cloud.ply"),
        os.path.join(args.env_model_path, "point_cloud", "iteration_3000", "point_cloud.ply")
    ]
    
    gs_ply_path = None
    for candidate in gs_ply_candidates:
        if os.path.exists(candidate):
            gs_ply_path = candidate
            break
    
    if gs_ply_path is None:
        raise FileNotFoundError(f"❌ No environment PLY file found in {env_model_path}")
    
    print(f"📂 Using environment PLY: {gs_ply_path}")
    
    # Load unfiltered environment
    unfiltered_env_gaussians = load_gaussian_model_from_ply(gs_ply_path)
    num_unfiltered_points = unfiltered_env_gaussians._xyz.shape[0]
    print(f"📊 Unfiltered environment contains {num_unfiltered_points:,} points")
    
    # Load ROI and create filtered environment
    roi_path = find_latest_roi_json(os.path.dirname(gs_ply_path))
    if not roi_path:
        # Try looking in the original environment path
        roi_path = find_latest_roi_json(os.path.join(args.env_model_path, "point_cloud", "iteration_15000"))
        if not roi_path:
            roi_path = find_latest_roi_json(os.path.join(args.env_model_path, "point_cloud", "iteration_3000"))
    
    if not roi_path:
        raise FileNotFoundError("❌ No ROI JSON found in any expected location.")
    
    roi = parse_roi(roi_path)
    print(f"📍 Using ROI from: {roi_path}")
    
    print("✂️  Creating filtered Gaussian model for agent view...")
    filtered_env_gaussians = create_cropped_gaussian_model(gs_ply_path, roi)
    num_filtered_points = filtered_env_gaussians._xyz.shape[0]
    print(f"📊 Filtered environment contains {num_filtered_points:,} points")
    
    # Load robot models
    print("🤖 Loading robot models...")
    link_models = load_robot_models(args.robot_links_dir)
    if not link_models:
        raise FileNotFoundError("No robot link models found")
    
    # 2. Setup agent camera
    print("🎥 Setting up agent view camera...")
    agent_cam, camera_pose = setup_agent_camera(
        filtered_env_gaussians, roi, args.img_w, args.img_h, args.fov_y,
        args.camera_offset, args.front_marker_height, args.camera_tilt
    )
    print(f"   Camera position: {camera_pose[:3, 3]}")
    
    # 3. Initialize environment and load demo
    print("🎬 Loading demo and initializing environment...")
    env = FrankaGaussianEnv(filtered_env_gaussians, unfiltered_env_gaussians, link_models, args)
    deltas, init = load_demo_delta_actions(args.demo_file, args.demo_index)
    T = min(args.num_steps, deltas.shape[0])
    env.initialize(init)
    
    print(f"📹 Replaying demo {args.demo_index} for {T} steps...")
    
    # 4. Setup video-like display windows (EXACT like reference code)
    cv2.namedWindow("Agent View RGB", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Hand-Eye View RGB", cv2.WINDOW_NORMAL) 
    cv2.namedWindow("Agent View Depth", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Hand-Eye View Depth", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Dual View RGB", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Dual View RGBD", cv2.WINDOW_NORMAL)
    
    print("🎬 Starting video-like demo replay...")
    print("   - Press 'q' to quit")
    print("   - Press 's' to save current frame")
    print("   - Close any window to stop")
    
    # 5. Run demo replay loop with real-time video display (EXACT like reference code)
    for t in tqdm(range(T), desc="Demo Replay"):
        # Apply action
        env.step(deltas[t][:3], deltas[t][3:6], deltas[t][6])
        
        # Get scenes for both views
        agent_scene = env.get_agent_scene()
        handeye_scene = env.get_handeye_scene()
        
        # Render agent view RGB and depth
        agent_rgb, agent_depth = render_agent_rgb_depth(agent_cam, agent_scene)
        
        # Render hand-eye view RGB and depth
        end_effector_pose = env.get_end_effector_pose()
        handeye_rgb_tensor, handeye_depth_tensor, handeye_cam = env.handeye_renderer.render_with_depth(
            end_effector_pose, handeye_scene
        )
        
        # Process hand-eye RGB and depth
        handeye_rgb = (handeye_rgb_tensor.permute(1,2,0).cpu().numpy().clip(0,1) * 255).astype(np.uint8)
        if handeye_depth_tensor is not None:
            handeye_depth = handeye_depth_tensor.cpu().numpy()
        else:
            handeye_depth = np.zeros((handeye_rgb.shape[0], handeye_rgb.shape[1]), dtype=np.float32)
        
        # Resize to match agent view
        handeye_rgb_resized = cv2.resize(handeye_rgb, (args.img_w, args.img_h))
        handeye_depth_resized = cv2.resize(handeye_depth, (args.img_w, args.img_h))
        
        # Convert RGB images to BGR for OpenCV display (EXACT like reference code)
        agent_rgb_bgr = cv2.cvtColor(agent_rgb, cv2.COLOR_RGB2BGR)
        handeye_rgb_bgr = cv2.cvtColor(handeye_rgb_resized, cv2.COLOR_RGB2BGR)
        
        # Create depth visualizations
        if agent_depth.max() > 0:
            agent_depth_vis = cv2.applyColorMap((agent_depth / agent_depth.max() * 255).astype(np.uint8), cv2.COLORMAP_JET)
        else:
            agent_depth_vis = np.zeros((args.img_h, args.img_w, 3), dtype=np.uint8)
            
        if handeye_depth_resized.max() > 0:
            handeye_depth_vis = cv2.applyColorMap((handeye_depth_resized / handeye_depth_resized.max() * 255).astype(np.uint8), cv2.COLORMAP_JET)
        else:
            handeye_depth_vis = np.zeros((args.img_h, args.img_w, 3), dtype=np.uint8)
        
        # Create side-by-side dual view images
        dual_rgb = np.hstack([agent_rgb_bgr, handeye_rgb_bgr])
        dual_rgbd_top = np.hstack([agent_rgb_bgr, handeye_rgb_bgr]) 
        dual_rgbd_bottom = np.hstack([agent_depth_vis, handeye_depth_vis])
        dual_rgbd = np.vstack([dual_rgbd_top, dual_rgbd_bottom])
        
        # Add text overlays
        cv2.putText(dual_rgb, f"Agent View RGB (Step {t})", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(dual_rgb, f"Hand-Eye View RGB", (args.img_w + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        cv2.putText(dual_rgbd, f"Dual View RGBD (Step {t})", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(dual_rgbd, f"Agent RGB", (10, args.img_h + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(dual_rgbd, f"Hand-Eye RGB", (args.img_w + 10, args.img_h + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(dual_rgbd, f"Agent Depth", (10, args.img_h * 2 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(dual_rgbd, f"Hand-Eye Depth", (args.img_w + 10, args.img_h * 2 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Display all views in real-time (EXACT like reference code)
        cv2.imshow("Agent View RGB", agent_rgb_bgr)
        cv2.imshow("Hand-Eye View RGB", handeye_rgb_bgr)
        cv2.imshow("Agent View Depth", agent_depth_vis)
        cv2.imshow("Hand-Eye View Depth", handeye_depth_vis)
        cv2.imshow("Dual View RGB", dual_rgb)
        cv2.imshow("Dual View RGBD", dual_rgbd)
        
        # Handle keyboard input (EXACT like reference code)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("   Quit requested by user")
            break
        elif key == ord('s') and args.save_plots:
            # Save current frame
            rgb_save_path = os.path.join(args.output_dir, f"dual_view_rgb_step_{t:03d}.png")
            rgbd_save_path = os.path.join(args.output_dir, f"dual_view_rgbd_step_{t:03d}.png")
            cv2.imwrite(rgb_save_path, dual_rgb)
            cv2.imwrite(rgbd_save_path, dual_rgbd)
            print(f"   Saved frame {t} to {args.output_dir}")
        
        # Auto-save at intervals if requested
        if args.save_plots and t % args.plot_interval == 0:
            rgb_save_path = os.path.join(args.output_dir, f"dual_view_rgb_step_{t:03d}.png")
            rgbd_save_path = os.path.join(args.output_dir, f"dual_view_rgbd_step_{t:03d}.png")
            cv2.imwrite(rgb_save_path, dual_rgb)
            cv2.imwrite(rgbd_save_path, dual_rgbd)
        
        # Real-time delay (EXACT like reference code)
        time.sleep(args.dt)
    
    # Cleanup (EXACT like reference code)
    cv2.destroyAllWindows()
    print("✅ Demo replay completed!")
    
    if args.save_plots:
        print(f"📁 Plots saved to: {args.output_dir}")

if __name__ == "__main__":
    main()
