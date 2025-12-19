#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Interactively select a rotated table region.
- MOUSE WHEEL to ZOOM.
- RIGHT CLICK to PAN.
- LEFT CLICK to DRAW.
- SLIDER to remove floor.
"""

import os, json, time, hashlib
import numpy as np
import open3d as o3d
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.widgets import PolygonSelector, RangeSlider
from matplotlib.path import Path
import sys

# ---------- Fixed project paths ----------
ENV_ROOT = "./objects_data_large_org_out"
PLY_PATH = os.path.join(ENV_ROOT, "point_cloud", "iteration_15000", "point_cloud.ply")

# ---------- KNOBS ----------
VOXEL      = 0.004      # Downsample for speed
SAVE_CROP  = True
Z_OVERRIDE = None

# ---------- OPTIONAL OPENCV ----------
try:
    import cv2
    HAVE_CV2 = True
except Exception:
    HAVE_CV2 = False

# ==================== HELPERS ====================

def load_pcd(path, voxel=None):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Point cloud not found: {path}")
    pcd = o3d.io.read_point_cloud(path)
    if voxel and voxel > 0:
        pcd = pcd.voxel_down_sample(voxel_size=float(voxel))
    return pcd

def min_area_rect_uv(uv: np.ndarray):
    """Fit rotated rectangle to 2D points."""
    uv = np.asarray(uv, dtype=np.float32)
    if HAVE_CV2 and uv.shape[0] >= 3:
        pts = uv.reshape(-1, 1, 2).astype(np.float32)
        rect = cv2.minAreaRect(pts)
        box  = cv2.boxPoints(rect).astype(np.float32)
        center = np.array(rect[0], dtype=np.float32)
        w, h   = float(rect[1][0]), float(rect[1][1])
        angle  = float(rect[2]) * np.pi / 180.0
        return center, (w, h), angle, box

    # Fallback: OBB via Open3D
    P3 = np.c_[uv.astype(np.float64), np.zeros((uv.shape[0], 1))]
    p2 = o3d.geometry.PointCloud(); p2.points = o3d.utility.Vector3dVector(P3)
    obb = o3d.geometry.OrientedBoundingBox.create_from_points(p2.points)
    center3 = np.asarray(obb.center)
    R = np.asarray(obb.R)
    ext = np.asarray(obb.extent) * 0.5
    axes2 = R[:2, :2]
    offsets = np.array([[ ext[0],  ext[1]], [ ext[0], -ext[1]],
                        [-ext[0], -ext[1]], [-ext[0],  ext[1]]], dtype=np.float32)
    box2d = (center3[:2][None, :] + offsets @ axes2.T).astype(np.float32)
    w, h = float(2 * ext[0]), float(2 * ext[1])
    angle = float(np.arctan2(axes2[1, 0], axes2[0, 0]))
    return center3[:2].astype(np.float32), (w, h), angle, box2d

def corners_to_3d(corners2d, z_level):
    c = np.asarray(corners2d, dtype=np.float32)
    return np.c_[c, np.full((c.shape[0],), z_level, dtype=np.float32)]

def make_lineset(corners3d, color=(1.0, 0.0, 0.0)):
    pts = o3d.utility.Vector3dVector(corners3d.astype(np.float64))
    lines = o3d.utility.Vector2iVector([[0,1],[1,2],[2,3],[3,0]])
    ls = o3d.geometry.LineSet(points=pts, lines=lines)
    ls.colors = o3d.utility.Vector3dVector([color]*4)
    return ls

def crop_points_in_rotated_rect_xy(pts_xyz, center2d, size_wh, angle_rad):
    cx, cy = center2d; w, h = size_wh
    xy = pts_xyz[:, :2] - np.array([cx, cy], dtype=np.float32)[None, :]
    ca, sa = np.cos(-angle_rad), np.sin(-angle_rad)
    R2 = np.array([[ca, -sa], [sa, ca]], dtype=np.float32)
    uv = xy @ R2.T
    return (np.abs(uv[:, 0]) <= w * 0.5) & (np.abs(uv[:, 1]) <= h * 0.5)

def default_out_paths(ply_path):
    root = os.path.dirname(ply_path)
    stem = os.path.splitext(os.path.basename(ply_path))[0]
    tag  = hashlib.md5(os.path.abspath(ply_path).encode()).hexdigest()[:8]
    json_out = os.path.join(root, f"{stem}_table_roi_rot_{tag}.json")
    crop_out = os.path.join(root, f"{stem}_table_roi_rot_{tag}_crop.ply")
    return json_out, crop_out

# ==================== ZOOM & PAN LOGIC ====================

class ZoomPan:
    """Adds mouse wheel zoom and right-click pan to a matplotlib axes."""
    def __init__(self, ax, base_scale=1.2):
        self.ax = ax
        self.base_scale = base_scale
        self.press = None
        self.cur_xlim = None
        self.cur_ylim = None
        self.x0 = None
        self.y0 = None
        self.x1 = None
        self.y1 = None
        self.xpress = None
        self.ypress = None
        
        fig = ax.get_figure()
        fig.canvas.mpl_connect('scroll_event', self.on_scroll)
        fig.canvas.mpl_connect('button_press_event', self.on_press)
        fig.canvas.mpl_connect('button_release_event', self.on_release)
        fig.canvas.mpl_connect('motion_notify_event', self.on_motion)

    def on_scroll(self, event):
        if event.inaxes != self.ax: return
        cur_xlim = self.ax.get_xlim()
        cur_ylim = self.ax.get_ylim()
        
        xdata = event.xdata
        ydata = event.ydata
        
        if event.button == 'up':   # Zoom in
            scale = 1 / self.base_scale
        elif event.button == 'down': # Zoom out
            scale = self.base_scale
        else:
            scale = 1
            
        new_w = (cur_xlim[1] - cur_xlim[0]) * scale
        new_h = (cur_ylim[1] - cur_ylim[0]) * scale
        
        relx = (cur_xlim[1] - xdata) / (cur_xlim[1] - cur_xlim[0])
        rely = (cur_ylim[1] - ydata) / (cur_ylim[1] - cur_ylim[0])

        self.ax.set_xlim([xdata - new_w * (1-relx), xdata + new_w * relx])
        self.ax.set_ylim([ydata - new_h * (1-rely), ydata + new_h * rely])
        self.ax.figure.canvas.draw_idle()

    def on_press(self, event):
        if event.button == 3: # Right click
            self.press = self.ax.get_xlim(), self.ax.get_ylim()
            self.x0 = event.xdata
            self.y0 = event.ydata
            self.xpress = event.x
            self.ypress = event.y

    def on_release(self, event):
        self.press = None
        self.ax.figure.canvas.draw_idle()

    def on_motion(self, event):
        if self.press is None: return
        if event.inaxes != self.ax: return
        dx = event.xdata - self.x0
        dy = event.ydata - self.y0
        self.cur_xlim -= dx
        self.cur_ylim -= dy
        self.ax.set_xlim(self.cur_xlim)
        self.ax.set_ylim(self.cur_ylim)
        self.ax.figure.canvas.draw_idle()


# ==================== SELECTOR ====================

class RotRectSelector:
    def __init__(self, pts):
        self.pts = pts  # (N, 3)
        self.verts = None

    def _onselect(self, verts):
        self.verts = np.array(verts, dtype=np.float32)

    def update_val(self, val):
        z_min, z_max = val
        mask = (self.pts[:, 2] >= z_min) & (self.pts[:, 2] <= z_max)
        self.sc.set_offsets(self.pts[mask, :2])
        self.sc.set_array(self.pts[mask, 2])
        self.fig.canvas.draw_idle()

    def run(self):
        # Setup Figure
        self.fig, (self.ax, self.ax_slider) = plt.subplots(
            1, 2, gridspec_kw={'width_ratios': [9, 1]}, figsize=(12, 10)
        )
        self.fig.subplots_adjust(bottom=0.1, right=0.9, top=0.9)

        # Plot Data
        z_vals = self.pts[:, 2]
        vmin, vmax = np.percentile(z_vals, 2), np.percentile(z_vals, 98)
        self.sc = self.ax.scatter(self.pts[:, 0], self.pts[:, 1], 
                                  c=z_vals, s=5.0, cmap='turbo', 
                                  alpha=0.7, vmin=vmin, vmax=vmax)
        
        self.ax.set_aspect("equal", adjustable="box")
        self.ax.set_xlabel("X (m)")
        self.ax.set_ylabel("Y (m)")
        plt.colorbar(self.sc, ax=self.ax, label="Z Height (m)")

        # Auto-Center on Density
        x_med = np.median(self.pts[:, 0])
        y_med = np.median(self.pts[:, 1])
        self.ax.set_xlim(x_med - 1.5, x_med + 1.5)
        self.ax.set_ylim(y_med - 1.5, y_med + 1.5)

        self.ax.set_title(
            "SCROLL = Zoom | RIGHT-CLICK = Pan | LEFT-CLICK = Draw\n"
            "Use Right Slider to remove floor!", 
            fontsize=11, color='blue', fontweight='bold'
        )

        # Attach Zoom/Pan Logic
        self.zp = ZoomPan(self.ax)

        # Slider
        self.slider = RangeSlider(self.ax_slider, "Z-Filter", 
                                  valmin=z_vals.min(), valmax=z_vals.max(), 
                                  valinit=(z_vals.min(), z_vals.max()), 
                                  orientation="vertical")
        self.slider.on_changed(self.update_val)

        # Polygon Selector
        line_style = dict(color='white', linewidth=2, linestyle='--')
        handle_style = dict(marker='o', markersize=8, markeredgecolor='white', markerfacecolor='red')

        # NOTE: useblit=False to prevent conflicts with custom Zoom/Pan redrawing
        try:
            selector = PolygonSelector(self.ax, self._onselect, useblit=False,
                                     props=line_style, handle_props=handle_style)
        except TypeError:
            selector = PolygonSelector(self.ax, self._onselect, useblit=False,
                                     lineprops=line_style, markerprops=handle_style)

        self._selector_ref = selector

        print("\n[CONTROLS]")
        print("  - MOUSE WHEEL: Zoom In/Out")
        print("  - RIGHT CLICK + DRAG: Pan view")
        print("  - LEFT CLICK: Draw Polygon points")
        print("  - SLIDER (Right): Filter Floor")
        print("  - ENTER: Finish")
        
        plt.show()
        return self.verts

# ==================== MAIN ====================

def main():
    # 1) Load cloud
    print(f"[1/6] Loading cloud: {PLY_PATH}")
    pcd = load_pcd(PLY_PATH, voxel=VOXEL)
    pts = np.asarray(pcd.points, dtype=np.float32)
    if pts.shape[0] == 0: raise RuntimeError("Point cloud is empty.")

    # 2) Interactive polygon
    print("[2/6] Launching selector...")
    ui = RotRectSelector(pts)
    poly = ui.run()
    
    if poly is None or len(poly) < 3:
        print("[WARN] Selection cancelled. Exiting.")
        return

    # 3) Fit rotated rectangle
    print("[3/6] Fitting rectangle...")
    center2d, (w, h), angle, box2d = min_area_rect_uv(poly)

    # 4) Decide Z level
    path = Path(poly)
    inside_poly = path.contains_points(pts[:, :2])
    pts_in = pts[inside_poly] if np.any(inside_poly) else pts
    
    if Z_OVERRIDE is not None:
        z_level = float(Z_OVERRIDE)
    else:
        z_level = float(np.median(pts_in[:, 2]))
    
    print(f"      Selected Table Height (Z): {z_level:.3f} m")

    corners3d = corners_to_3d(box2d, z_level)

    # 5) Save
    json_out, crop_out = default_out_paths(PLY_PATH)
    roi = {
        "source_ply": os.path.abspath(PLY_PATH),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "frame": "world_xy_topdown_rotated_rect",
        "polygon_xy": poly.astype(float).tolist(),
        "rotated_rect": {
            "center_xy": [float(center2d[0]), float(center2d[1])],
            "size_wh":   [float(w), float(h)],
            "angle_rad": float(angle),
            "corners_xy": box2d.astype(float).tolist(),
            "z_level":   z_level
        }
    }
    with open(json_out, "w") as f:
        json.dump(roi, f, indent=2)
    print(f"[4/6] Saved JSON: {os.path.basename(json_out)}")

    if SAVE_CROP:
        mask_rot = crop_points_in_rotated_rect_xy(pts, center2d, (w, h), angle)
        pcd_crop = pcd.select_by_index(np.where(mask_rot)[0])
        o3d.io.write_point_cloud(crop_out, pcd_crop)
        print(f"[5/6] Saved Crop: {os.path.basename(crop_out)}")

    # 6) Show 3D overlay
    print("[6/6] Visualizing result...")
    rect_ls = make_lineset(corners3d, color=(1, 0, 0))
    o3d.visualization.draw_geometries([pcd, rect_ls], window_name="Verification")

if __name__ == "__main__":
    main()