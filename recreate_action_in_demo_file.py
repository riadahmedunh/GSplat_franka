#!/usr/bin/env python3
import argparse
import os
import h5py
import numpy as np
import cv2

def pose16_to_T(pose_flat16, transpose=True):
    """Convert length-16 pose to 4x4 T, then transpose if requested."""
    T = np.asarray(pose_flat16, dtype=np.float64).reshape(4, 4)
    return T.T if transpose else T

def relative_transform(Ta, Tb):
    """T_delta = inv(Ta) @ Tb"""
    return np.linalg.inv(Ta) @ Tb

def R_to_axis_angle_vec(R):
    """3x3 rotation -> 3-vector axis-angle (Rodrigues)."""
    rvec, _ = cv2.Rodrigues(R.astype(np.float64))
    return rvec.reshape(3)

def compute_delta_sequence(ee_states, gripper_measured, transpose=True):
    """
    ee_states: (N,16) flattened 4x4 (or (N,4,4)); gripper_measured: (N,1) or (N,)
    Returns (N,7) float64: [dx,dy,dz, rx,ry,rz, g_sensor]
    """
    N = ee_states.shape[0]
    out = np.zeros((N, 7), dtype=np.float64)

    # Build transforms T_t
    if ee_states.ndim == 2 and ee_states.shape[1] == 16:
        Ts = [pose16_to_T(ee_states[i], transpose=transpose) for i in range(N)]
    elif ee_states.ndim == 3 and ee_states.shape[1:] == (4, 4):
        Ts = [ee_states[i].T if transpose else ee_states[i] for i in range(N)]
    else:
        raise ValueError("Unexpected ee_states shape; expected (N,16) or (N,4,4).")

    # Deltas for i=0..N-2; last row stays zeros
    for i in range(N - 1):
        Td = relative_transform(Ts[i], Ts[i + 1])
        out[i, 0:3] = Td[:3, 3]                      # translation
        out[i, 3:6] = R_to_axis_angle_vec(Td[:3, :3])  # axis-angle

    # Gripper from sensor
    g = gripper_measured[:, 0] if (gripper_measured.ndim == 2 and gripper_measured.shape[1] == 1) else gripper_measured
    out[:, 6] = g.astype(np.float64)
    return out

def copy_entire_file(fin: h5py.File, fout: h5py.File):
    # Copy root attrs
    for k, v in fin.attrs.items():
        fout.attrs[k] = v
    # Copy all root objects recursively
    for name in fin.keys():
        fin.copy(name, fout, name=name)  # recursive copy (groups, datasets, attrs)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_path", required=True, help="Input HDF5 (original)")
    ap.add_argument("--out", dest="out_path", required=True, help="Output HDF5 (NEW)")
    ap.add_argument("--no-transpose", action="store_true",
                    help="Do NOT transpose after reshaping ee_states to 4x4")
    args = ap.parse_args()

    if os.path.abspath(args.in_path) == os.path.abspath(args.out_path):
        raise SystemExit("Output path must differ from input path.")

    with h5py.File(args.in_path, "r") as fin, h5py.File(args.out_path, "w") as fout:
        # 1) Copy everything as-is (recursive)
        copy_entire_file(fin, fout)

        # 2) For each demo: rename actions -> actions_raw, then create new actions
        data_out = fout.get("data", None)
        data_in  = fin.get("data", None)
        if data_in is None or data_out is None:
            raise RuntimeError("Missing 'data' group.")

        demo_keys = [k for k in data_in.keys() if k.startswith("demo_")]
        for dk in sorted(demo_keys, key=lambda x: int(x.split("_")[-1])):
            ep_in  = data_in[dk]
            ep_out = data_out[dk]

            # --- rename existing actions to actions_raw in the NEW file
            if "actions" in ep_out:
                if "actions_raw" in ep_out:
                    # Very unlikely after a fresh copy; keep it safe.
                    del ep_out["actions_raw"]
                ep_out.move("actions", "actions_raw")  # in-place link rename

            # --- compute new delta actions and write as 'actions'
            obs = ep_in["obs"]  # read from source; same shape in dest
            ee  = np.asarray(obs["ee_states"])        # (N,16) float64
            grip= np.asarray(obs["gripper_states"])   # (N,1) float64

            deltas = compute_delta_sequence(
                ee_states=ee,
                gripper_measured=grip,
                transpose=not args.no_transpose,
            ).astype(np.float64)

            # sanity: match length to original actions
            if "actions_raw" in ep_out:
                n_src = ep_out["actions_raw"].shape[0]
                if deltas.shape[0] != n_src:
                    raise RuntimeError(f"{dk}: length mismatch (actions_raw={n_src}, deltas={deltas.shape[0]})")

            if "actions" in ep_out:
                del ep_out["actions"]  # shouldn't exist after move, but just in case

            ep_out.create_dataset(
                "actions",
                data=deltas,
                dtype=np.float64,     # match original dtype
                compression="gzip",
                compression_opts=4,
                shuffle=True,
            )

    print(f"Done. Wrote: {args.out_path}")

if __name__ == "__main__":
    main()
