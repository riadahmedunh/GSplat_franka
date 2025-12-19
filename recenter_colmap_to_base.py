#!/usr/bin/env python3
'''
Recenter COLMAP model to robot base frame.
This script takes a COLMAP model folder (containing images.txt, points3D.txt) and overwrites them
with recentered versions aligned to the robot base frame.

Usage:
python recenter_colmap_to_base.py -i /path/to/sparse/0
'''

import os
import json
import argparse
import numpy as np
from scipy.spatial.transform import Rotation as R
import open3d as o3d

# Importing from the external file as requested
from colmap_loader import (
    read_images_text,
    read_points3D_text,
    write_images_text,
    write_points3D_text,
)

def umeyama(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """
    Estimate Sim(3) (scale+R+t) such that B ≈ s R A + t.
    Returns a 4x4 transform bTw with [sR | t; 0 0 0 1].
    """
    assert A.shape == B.shape
    N = A.shape[0]

    centroid_A = A.mean(axis=0)
    centroid_B = B.mean(axis=0)
    AA = A - centroid_A
    BB = B - centroid_B

    # covariance
    H = (AA.T @ BB) / N
    U, S, Vt = np.linalg.svd(H)
    R_opt = Vt.T @ U.T
    if np.linalg.det(R_opt) < 0:
        Vt[-1, :] *= -1
        R_opt = Vt.T @ U.T

    var_A = (AA**2).sum() / N
    scale = np.trace(np.diag(S)) / var_A

    t = centroid_B - scale * R_opt @ centroid_A

    T = np.eye(4)
    T[:3, :3] = scale * R_opt
    T[:3, 3] = t
    print(f"Umeyama transform:\n{T}")
    print(f"Umeyama scale: {scale:.5f}, rotation:\n{R_opt}\ntranslation: {t}")
    
    return T

def invert_transform(T: np.ndarray) -> np.ndarray:
    """Inverse of a 4x4 rigid/sim transform."""
    Tinv = np.linalg.inv(T)
    return Tinv

def ensure_homogeneous(mat: np.ndarray) -> np.ndarray:
    H = np.array(mat).reshape(4,4)
    if not np.allclose(H[3], [0,0,0,1]):
        H = H.T
    return H

def main():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument(
        "--input_model_folder","-i", required=True,
        help="Folder containing sparse/0/<images.txt and points3D.txt>. Files will be OVERWRITTEN."
    )
    args = p.parse_args()
    
    # Target folder is the same as input folder
    model_folder = args.input_model_folder

    # Camera to gripper transform (Franka)
    gTc_franka = np.array([
        [ 0.43598022, -0.89978389, -0.01761255,  0.04382005],
        [ 0.88727399,  0.43302795, -0.15884475,  0.07439883],
        [ 0.15055268,  0.05362601,  0.98714646, -0.02637252],
        [ 0.0,          0.0,          0.0,          1.0]
    ])
    gTc = gTc_franka

    # 1) Locate the poses file
    # We look for "poses/franka_gripper_poses.json" relative to the project root.
    # Assuming input is .../sparse/0, we assume project root is two levels up.
    project_root = os.path.abspath(os.path.join(model_folder, "../../"))
    bTg_json_file = os.path.join(project_root, "poses", "franka_gripper_poses.json")
    
    if not os.path.exists(bTg_json_file):
         # Fallback: check if 'poses' is inside the input folder
         bTg_json_file = os.path.join(model_folder, "poses", "franka_gripper_poses.json")

    if not os.path.exists(bTg_json_file):
        print(f"Error: Could not find poses file. Checked: {bTg_json_file}")
        return

    print(f"Loading poses from: {bTg_json_file}")
    with open(bTg_json_file, 'r') as f:
        bTg_dict = json.load(f)
    
    # Convert lists to numpy arrays
    for k, v in bTg_dict.items():
        bTg_dict[k] = ensure_homogeneous(np.array(v).reshape(4, 4))

    # 2) Load COLMAP model
    images_path = os.path.join(model_folder, "images.txt")
    points_path = os.path.join(model_folder, "points3D.txt")
    
    print(f"Reading COLMAP model from {model_folder}...")
    images = read_images_text(images_path)
    points3d = read_points3D_text(points_path)

    # 3) Build correspondence lists of camera centers
    P_sfm = []
    P_base = []
    cTw_dict = {}
    
    valid_images = []

    for img_id in images:
        img = images[img_id]
        name = img.name

        # COLMAP stores world->camera as (qw,qx,qy,qz) + tvec
        q = img.qvec
        t = img.tvec
        R_cam = R.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
        cTw = np.eye(4)
        cTw[:3, :3] = R_cam
        cTw[:3, 3] = t
        cTw_dict[name] = cTw

        # Invert to camera->world
        wTc = invert_transform(cTw)
        
        # Check if we have a ground truth pose for this image
        if name in bTg_dict:
            P_sfm.append(wTc[:3, 3])
            # compute camera->base = gripper->base @ camera->gripper
            bTc = bTg_dict[name] @ gTc
            P_base.append(bTc[:3, 3])
            valid_images.append(name)

    if not P_sfm:
        print("Error: No matching images found between COLMAP model and poses.json")
        return

    P_sfm = np.vstack(P_sfm)
    P_base = np.vstack(P_base)

    # 4) Estimate Sim(3): sfm_world -> base
    print("Calculating Umeyama alignment...")
    bTw = umeyama(P_sfm, P_base)
    
    # 5) Reproject cameras into base frame
    for img_id in images:
        img = images[img_id]
        cTw = cTw_dict[img.name]
        
        # new world->camera = original world->camera . (base->sfm) 
        wTc = np.linalg.inv(cTw)
        bTc = bTw @ wTc

        sR = bTc[:3,:3] 
        # extract uniform scale
        s = np.cbrt(np.linalg.det(sR))
        bTc_rescaled = np.eye(4)
        bTc_rescaled[:3,:3] = sR / s
        bTc_rescaled[:3,3] = bTc[:3,3]

        cTb = np.linalg.inv(bTc_rescaled)

        Rn = cTb[:3, :3]
        tn = cTb[:3, 3]
        qn = R.from_matrix(Rn).as_quat()  # [x,y,z,w]
        
        # Update the image object directly
        # Note: Depending on how colmap_loader implements the class, we might need to set attributes
        # Since we imported it, we assume standard mutable objects or namedtuples we can't mutate.
        # Standard colmap_loader typically uses namedtuples. 
        # If read_images_text returns namedtuples, we cannot modify img.qvec directly.
        # We must create a new instance using ._replace() if it's a namedtuple, or constructor.
        
        try:
            img.qvec[:] = np.array([qn[3], qn[0], qn[1], qn[2]])
            img.tvec[:] = tn
        except (AttributeError, TypeError):
             # If img is immutable (namedtuple), replace the entry in the dictionary
             # Assuming standard colmap_loader namedtuple structure
             new_qvec = np.array([qn[3], qn[0], qn[1], qn[2]])
             new_tvec = tn
             images[img_id] = img._replace(qvec=new_qvec, tvec=new_tvec)

    # 6) Transform all 3D points into base frame
    for pt_id in points3d:
        pt = points3d[pt_id]
        xyz_h = np.hstack([pt.xyz, 1.0])
        xyz_new = (bTw @ xyz_h)[:3]
        
        try:
            pt.xyz[:] = xyz_new
        except (AttributeError, TypeError):
            # If immutable namedtuple
            points3d[pt_id] = pt._replace(xyz=xyz_new)

    # 7) Overwrite the original files
    print(f"Overwriting {images_path}...")
    write_images_text(images, images_path)
    
    print(f"Overwriting {points_path}...")
    write_points3D_text(points3d, points_path)

    print("✅ Recentered COLMAP text files overwritten.")

    # 8) Recenter points3D.ply file (if it exists)
    ply_file = os.path.join(model_folder, "points3D.ply")
    if os.path.exists(ply_file):
        print(f"Found {ply_file}, recentering...")
        pcd = o3d.io.read_point_cloud(ply_file)
        points = np.asarray(pcd.points)
        points_h = np.hstack([points, np.ones((points.shape[0], 1))])
        
        # Apply transform
        points_new = (bTw @ points_h.T).T[:, :3]

        # Create new cloud
        pcd_base = o3d.geometry.PointCloud()
        pcd_base.points = o3d.utility.Vector3dVector(points_new)
        
        # Preserve colors
        if pcd.has_colors():
            pcd_base.colors = pcd.colors
        
        # Rotate normals
        if pcd.has_normals():
            R_map = bTw[:3,:3] / np.cbrt(np.linalg.det(bTw[:3,:3])) 
            normals = np.asarray(pcd.normals)
            normals_base = (R_map @ normals.T).T
            pcd_base.normals = o3d.utility.Vector3dVector(normals_base)

        # Overwrite PLY
        o3d.io.write_point_cloud(ply_file, pcd_base)
        print("✅ Recentered points3D.ply overwritten.")
    else:
        print("⚠️ No points3D.ply found to recenter.")

if __name__ == "__main__":
    main()