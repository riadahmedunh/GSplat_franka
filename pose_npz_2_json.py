#!/usr/bin/env python3

# Convert all 4×4 .npy pose matrices in a folder into a single JSON.
# Example usage:
# python pose_npz_2_json.py /path/to/pose_matrices_folder

import os
import argparse
import json
import numpy as np

def collect_poses(folder_path):
    poses = {}
    for fname in os.listdir(folder_path):
        if not fname.lower().endswith('.npy'):
            continue
        name = os.path.splitext(fname)[0]
        key = f"{name}.png"
        full_path = os.path.join(folder_path, fname)
        mat = np.load(full_path)
        if mat.shape != (4, 4):
            raise ValueError(f"File {fname} has shape {mat.shape}, expected (4,4)")
        poses[key] = mat.flatten().tolist()
    return poses

def main():
    parser = argparse.ArgumentParser(
        description="Convert all 4×4 .npy pose matrices in a folder into a single JSON."
    )
    parser.add_argument(
        "folder",
        help="Path to folder containing <image_name>.npy files"
    )
    args = parser.parse_args()

    folder = args.folder
    if not os.path.isdir(folder):
        parser.error(f"'{folder}' is not a valid directory")

    poses = collect_poses(folder)

    out_path = os.path.join(folder, "franka_gripper_poses.json")
    with open(out_path, 'w') as jf:
        json.dump(poses, jf, indent=2)
    print(f"Wrote {len(poses)} poses to {out_path}")

if __name__ == "__main__":
    main()
