import os
import numpy as np
import torch
from argparse import ArgumentParser
from scipy.spatial.transform import Rotation as R_scipy
import sys
import copy
import time

# Add necessary library imports
import roboticstoolbox as rtb
from roboticstoolbox.robot.ERobot import ERobot
from spatialmath import SE3
import swift
import viser
import viser.transforms as vtf

# Ensure the path to the gaussian-splatting library is correct
sys.path.append("feature-splatting-inria")
sys.path.append(".")

# Imports from the gaussian-splatting library
from scene import Scene
from gaussian_renderer import GaussianModel
from arguments import ModelParams

# --- CUSTOM ROBOT CLASS ---
INIT_QPOS = [0.0, 0.1, 0.0, -2.15, 0.0, 2.25, 0.78, 0.04, 0.04]

class FrankaEmikaPanda(ERobot):
    def __init__(self):
        urdf_path = '/home/carl_lab/Riad/graspbility/GraspSplats/GSplat_franka/urdf/panda.urdf'
        tld_path = os.path.dirname(urdf_path)
        if not os.path.exists(urdf_path):
            raise FileNotFoundError(f"URDF file not found at: {urdf_path}.")
        links, name, urdf_string, urdf_filepath = super().URDF_read(urdf_path, tld=tld_path)
        super().__init__(links, name=name, urdf_string=urdf_string, urdf_filepath=urdf_filepath)
        self.default_joint_pos = np.array(INIT_QPOS)
        self.addconfiguration('qr', self.default_joint_pos)

# --- HELPER FUNCTIONS ---

def sh_to_rgb(sh_features: torch.Tensor) -> np.ndarray:
    C0 = 0.28209479177387814
    rgb = sh_features * C0 + 0.5
    return torch.clamp(rgb, 0.0, 1.0).detach().cpu().numpy()

def load_gaussian_model(model_path: str) -> GaussianModel:
    parser = ArgumentParser(description="Minimal parser for model loading.")
    ModelParams(parser)
    args, _ = parser.parse_known_args(['--source_path', 'dummy', '--distill_feature_dim', '0'])
    gaussians = GaussianModel(args.sh_degree, args.distill_feature_dim)
    gaussians.load_ply(model_path)
    return gaussians

def transform_gaussians(gaussians: GaussianModel, transform_matrix: np.ndarray) -> GaussianModel:
    transformed_gaussians = copy.deepcopy(gaussians)
    transform_matrix_torch = torch.tensor(transform_matrix, dtype=torch.float32).to(transformed_gaussians._xyz.device)
    positions = transformed_gaussians._xyz
    rotations = transformed_gaussians._rotation
    positions_hom = torch.cat([positions, torch.ones(positions.shape[0], 1, device=positions.device)], dim=1)
    transformed_positions = (transform_matrix_torch @ positions_hom.T).T[:, :3]
    rotation_part = transform_matrix_torch[:3, :3]
    r_matrix_scipy = R_scipy.from_matrix(rotation_part.cpu().numpy())
    transform_quat_xyzw = r_matrix_scipy.as_quat()
    transform_quat_wxyz = torch.tensor([transform_quat_xyzw[3], transform_quat_xyzw[0], transform_quat_xyzw[1], transform_quat_xyzw[2]], device=rotations.device, dtype=torch.float32)
    transform_quat_wxyz = transform_quat_wxyz / torch.linalg.norm(transform_quat_wxyz)
    w0, x0, y0, z0 = transform_quat_wxyz
    w1, x1, y1, z1 = rotations[:, 0], rotations[:, 1], rotations[:, 2], rotations[:, 3]
    new_w = w0 * w1 - x0 * x1 - y0 * y1 - z0 * z1
    new_x = w0 * x1 + x0 * w1 + y0 * z1 - z0 * y1
    new_y = w0 * y1 - x0 * z1 + y0 * w1 + z0 * x1
    new_z = w0 * z1 + x0 * y1 - y0 * x1 + z0 * w1
    transformed_rotations = torch.stack([new_w, new_x, new_y, new_z], dim=1)
    transformed_gaussians._xyz = torch.nn.Parameter(transformed_positions)
    transformed_gaussians._rotation = torch.nn.Parameter(transformed_rotations)
    return transformed_gaussians

def compose_gaussians(model_list: list) -> GaussianModel:
    if not model_list:
        raise ValueError("Model list cannot be empty.")
    model_list = [m for m in model_list if m is not None and m._xyz.shape[0] > 0]
    if not model_list:
        raise ValueError("Model list is empty after filtering.")
    composed_model = copy.deepcopy(model_list[0])
    for i in range(1, len(model_list)):
        model_to_add = model_list[i]
        for attr in ['_xyz', '_features_dc', '_features_rest', '_scaling', '_rotation', '_opacity']:
            if hasattr(composed_model, attr) and hasattr(model_to_add, attr):
                composed_tensor = getattr(composed_model, attr).data
                add_tensor = getattr(model_to_add, attr).data
                combined_tensor = torch.cat((composed_tensor, add_tensor), dim=0)
                setattr(composed_model, attr, torch.nn.Parameter(combined_tensor))
    return composed_model

def load_robot_links(robot_links_dir: str) -> dict:
    print("Loading robot link models...")
    link_models = {}
    for i in range(10):
        link_name = f"link{i}"
        ply_filename = f"{link_name}_default.ply"
        ply_path = os.path.join(robot_links_dir, ply_filename)
        if not os.path.exists(ply_path):
            print(f"[WARNING] Link file not found, skipping: {ply_path}")
            continue
        link_model = load_gaussian_model(ply_path)
        print(f"-> Loaded {ply_filename}")
        link_models[link_name] = link_model
    return link_models

def update_robot_gaussians(kin_model, link_models: dict, link_mapping: dict, q: np.ndarray) -> GaussianModel:
    link_poses_world = kin_model.fkine_all(q)
    transformed_links = []
    
    for link_name, model in link_models.items():
        if link_name not in link_mapping:
            continue
            
        pose_index = link_mapping[link_name]
        link_pose = link_poses_world[pose_index].A
        
        transformed_link = transform_gaussians(model, link_pose)
        transformed_links.append(transformed_link)
        
    return compose_gaussians(transformed_links)

def main():
    # Setup paths
    env_model_path = "./objects_data_large_org_out"
    robot_links_dir = "./robot"
    
    # 1. Load Environment and Robot assets
    print(f"Loading environment from: {env_model_path}")
    env_ply_path = os.path.join(env_model_path, "point_cloud", "iteration_15000", "point_cloud.ply")
    if not os.path.exists(env_ply_path):
        raise FileNotFoundError(f"Environment model not found at: {env_ply_path}")
    env_gaussians = load_gaussian_model(env_ply_path)

    link_models = load_robot_links(robot_links_dir)
    robot_kin = FrankaEmikaPanda()
    
    # --- MODIFICATION START ---
    # Using the corrected kinematic map you provided.
    ply_to_kinematic_map = {
        "link0": 1, "link1": 2, "link2": 3, "link3": 4, "link4": 5, "link5": 6, 
        "link6": 7, "link7": 8, "link8": 11, "link9": 12,
    }
    # --- MODIFICATION END ---

    # 2. Define and Set the Robot's Base Pose
    robot_base_pose = np.identity(4, dtype=np.float32)
    robot_kin.base = SE3(robot_base_pose)

    # 3. Setup Simulators
    sim = swift.Swift()
    sim.launch(realtime=True, headless=True)
    sim.add(robot_kin)

    server = viser.ViserServer()
    print("\n✅ Viser server is running. Go to the URL printed above to view the scene.")

    # 4. Generate Trajectory
    q_start = robot_kin.default_joint_pos
    q_end = q_start.copy()
    q_end[1] -= 0.5
    q_end[3] += 0.5
    trajectory = rtb.jtraj(q_start, q_end, 100).q
    # print(trajectory)
    trajectory[0][-2:] = [0.0, 0.0]
    trajectory[1][-2:] = [0.0, 0.0]
    trajectory[2][-2:] = [0.0, 0.0]
    
    
    # 5. Viser Setup
    env_points = env_gaussians._xyz.detach().cpu().numpy()
    env_colors = sh_to_rgb(env_gaussians._features_dc).squeeze(1)
    server.add_point_cloud("environment", points=env_points, colors=env_colors, point_size=0.005)

    # Main visualization loop
    print("Starting real-time movement...")
    while True:
        for q in trajectory:
            sim.q = q
            sim.step()
            
            robot_gaussians = update_robot_gaussians(robot_kin, link_models, ply_to_kinematic_map, q)
            
            robot_points = robot_gaussians._xyz.detach().cpu().numpy()
            robot_colors = sh_to_rgb(robot_gaussians._features_dc).squeeze(1)
            server.add_point_cloud("robot", points=robot_points, colors=robot_colors, point_size=0.01)

            time.sleep(0.02)
        
        trajectory = trajectory[::-1]

if __name__ == "__main__":
    if not torch.cuda.is_available():
        print("[ERROR] This script requires a CUDA-enabled GPU.")
    else:
        main()