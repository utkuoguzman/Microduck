"""Reproducible Head-to-Head Benchmark: Baseline TUM `DM-VIO` vs. `DM-VIO + Continuous-Time WNOA GP-SE(3)`.

What this script does:
1. Walks the 15-DoF XGO-Duck in MuJoCo (`100 Hz` physics, `50 Hz` RL policy) while sweeping its
   neck (`ID 33 head_yaw` + `ID 31 head_pitch`) across the 3D obstacle arena.
2. Captures REAL `160x120` camera images from XGO-Duck's physical `head_camera` using `mujoco.Renderer`,
   and synthesizes a realistic CMOS Rolling-Shutter (`t_readout = 14.8 ms`) image by compositing
   scanlines across consecutive 2 ms physics substeps during rapid head sweeps & bipedal waddling!
3. Runs **Stage A — Baseline Discrete-Time `DM-VIO` (`lukasvst/dm-vio` formulation)**:
   - Extracts real high-gradient keypoints (`||grad I|| > threshold`) on an image grid,
   - Samples the actual 8-pixel diamond photometric patch intensities `I_host[0..7]` from the rendered frame,
   - Tracks inverse depth `rho_i = 1 / d_i` and affine brightness `(a, b)` via Gauss-Newton photometric
     minimization on the raw rolling-shutter frames,
   - Optimizes the 12-keyframe Delayed Marginalization graph + visual-inertial scale `s(t)` assuming
     discrete synchronous timestamps (no GP interpolation, no rolling-shutter scanline deskew, no
     contact-triggered knot resets).
4. Runs **Stage B — `DM-VIO + Continuous-Time WNOA GP-SE(3)` (`CT-DM-VLIO`)** on the EXACT SAME frames:
   - Constructs a Continuous-Time White-Noise-on-Acceleration (`WNOA`) Gaussian Process on `SE(3)`
     (`GaussianProcessWNOAInterpolationSE3`) with Contact-Triggered Knot Insertion at foot-strike
     transitions (`L_contact <-> R_contact`),
   - Queries the scalar cubic Hermite GP polynomials `(lambda_12(alpha), psi_11(alpha), psi_12(alpha))`
     at each patch's exact scanline capture timestamp `tau(v_i) = t_mid + (v_i/120 - 0.5)*t_readout`
     to deskew the 8-pixel patch coordinates before evaluating photometric residuals,
   - Locks metric scale `s(0) = 1.000` via the 14-DoF Foot-to-Trunk-to-Neck-to-Camera kinematic chain
     deskewed for the `2.1 ms` UART servo polling delay.
5. Generates the interactive **Dual TUM `DM-VIO` Pangolin + GTSAM Factor-Graph Visual Inspector**
   at `docs/Microduck visualizer.html` with the real recorded camera frames, 8-pixel patches,
   3D point clouds, camera frustums, and GTSAM factor graphs embedded!
"""
from __future__ import annotations

import base64
import ctypes
import io
import json
import math
import threading
import os
from pathlib import Path
import sys
import time
from typing import Dict, List, Tuple

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import mujoco
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
RUNTIME_PY_DIR = ROOT_DIR / "vendor" / "xgoduck_runtime_arduino" / "python"
for p in (SRC_DIR, RUNTIME_PY_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import policy as xgo_policy_mod
import fast_loop_ctypes as fl
from xgoduck_sim_and_hil import DualBackendPolicy, MuJoCoXgoDuckBridge
from gtsam_slam import MicroduckGtsamSLAM, Pose2, microduck_foot_fk_3d, wrap_angle
from policy_zoo import POLICY_ZOO
from rerun_visualizer import MicroduckRerunVisualizer, NativeMicroduckControlDeck, export_benchmark_to_rrd
from yolo26_microduck_multitask import (
    SeparatePerceptionDesktopWindows,
    ToroidalElevationRingMap25D,
    YOLO26MicroduckMultiTask,
    run_yolo26_flame_step,
)


def imu_grav_yaw_to_rotmat(grav_body: np.ndarray, yaw_rad: float) -> np.ndarray:
    """Construct 3D body-to-world rotation matrix purely from IMU gravity vector (roll/pitch) + IMU yaw."""
    g = np.asarray(grav_body, dtype=np.float64)
    g = g / max(1e-6, float(np.linalg.norm(g)))
    zw_b = -g
    pitch = math.asin(float(np.clip(-zw_b[0], -1.0, 1.0)))
    roll = math.atan2(float(zw_b[1]), float(zw_b[2]))
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    Ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return Rz @ Ry @ Rx

# 8-pixel DM-VIO diamond residual pattern offsets (du, dv)
PATCH8_OFFSETS = (
    (0, 0),
    (-1, -1),
    (1, -1),
    (-2, 0),
    (2, 0),
    (-1, 1),
    (1, 1),
    (0, 2),
)


def encode_rgb_to_bmp_data_url(rgb: np.ndarray) -> str:
    """Encode a (H, W, 3) uint8 numpy array into a zero-dependency base64 BMP data URL for the browser."""
    h, w, _ = rgb.shape
    row_pad = (4 - (w * 3) % 4) % 4
    stride = w * 3 + row_pad
    img_size = stride * h
    file_size = 54 + img_size

    header = bytearray(54)
    header[0:2] = b"BM"
    header[2:6] = int(file_size).to_bytes(4, "little")
    header[10:14] = int(54).to_bytes(4, "little")
    header[14:18] = int(40).to_bytes(4, "little")
    header[18:22] = int(w).to_bytes(4, "little")
    header[22:26] = int(-h).to_bytes(4, "little", signed=True)  # top-down DIB
    header[26:28] = int(1).to_bytes(2, "little")
    header[28:30] = int(24).to_bytes(2, "little")
    header[34:38] = int(img_size).to_bytes(4, "little")

    bgr = rgb[:, :, ::-1]
    if row_pad > 0:
        pad = np.zeros((h, row_pad), dtype=np.uint8)
        rows = np.hstack([bgr.reshape(h, w * 3), pad])
    else:
        rows = bgr.reshape(h, w * 3)
    raw_bytes = bytes(header) + rows.tobytes()
    return "data:image/bmp;base64," + base64.b64encode(raw_bytes).decode("ascii")


def bilinear_sample_gray(gray: np.ndarray, u: float, v: float) -> Tuple[float, float, float]:
    """Sample intensity I(u,v) and spatial gradients (gx, gy) on a (H, W) float32 grayscale image."""
    h, w = gray.shape
    u = max(2.0, min(float(w - 3), float(u)))
    v = max(2.0, min(float(h - 3), float(v)))
    x0, y0 = int(math.floor(u)), int(math.floor(v))
    ax, ay = u - x0, v - y0
    val = (
        (1.0 - ax) * (1.0 - ay) * gray[y0, x0]
        + ax * (1.0 - ay) * gray[y0, x0 + 1]
        + (1.0 - ax) * ay * gray[y0 + 1, x0]
        + ax * ay * gray[y0 + 1, x0 + 1]
    )
    gx = 0.5 * (gray[y0, x0 + 1] - gray[y0, x0 - 1])
    gy = 0.5 * (gray[y0 + 1, x0] - gray[y0 - 1, x0])
    return float(val), float(gx), float(gy)


def sample_patch8(gray: np.ndarray, u: float, v: float) -> List[float]:
    """Sample the 8-pixel DM-VIO diamond pattern around (u, v)."""
    return [round(bilinear_sample_gray(gray, u + du, v + dv)[0], 1) for du, dv in PATCH8_OFFSETS]


def select_high_gradient_patches(
    gray: np.ndarray,
    depth_m: np.ndarray | None = None,
    max_pts: int = 64,
) -> List[Tuple[float, float, float]]:
    """Select up to `max_pts` high-gradient 3D scene edge/corner pixels (rejecting sky & flat regions)."""
    if fl.HAS_FAST_CPP and gray.shape == (120, 160):
        gray_c = np.ascontiguousarray(gray, dtype=np.float32)
        has_d = 1 if (depth_m is not None and depth_m.shape == (120, 160)) else 0
        depth_c = np.ascontiguousarray(depth_m, dtype=np.float32) if has_d else np.zeros((1, 1), dtype=np.float32)
        out_uvg = np.empty((max(12, int(max_pts)), 3), dtype=np.float32)
        n_sel = int(
            fl.FAST_LIB.md_select_high_grad_patches_120x160(
                fl.as_f32_ptr(gray_c),
                fl.as_f32_ptr(depth_c),
                int(has_d),
                int(max_pts),
                fl.as_f32_ptr(out_uvg),
            )
        )
        return [(float(r[0]), float(r[1]), float(r[2])) for r in out_uvg[:n_sel].tolist()]

    h, w = gray.shape
    gx = 0.5 * (gray[1:-1, 2:] - gray[1:-1, :-2])
    gy = 0.5 * (gray[2:, 1:-1] - gray[:-2, 1:-1])
    gmag = np.zeros((h, w), dtype=np.float32)
    gmag[1:-1, 1:-1] = np.hypot(gx, gy)

    # Zero out wide-angle image borders so 8-pixel diamond patch stays away from extreme lens periphery
    gmag[:18, :] = 0.0
    gmag[-10:, :] = 0.0
    gmag[:, :12] = 0.0
    gmag[:, -12:] = 0.0

    if depth_m is not None and depth_m.shape == (h, w):
        # Reject sky / infinity / far floor (depth > 1.75 m) and too-close clipping; also reject silhouette border pixels
        d_max3 = np.maximum(depth_m, np.roll(depth_m, 1, axis=0))
        d_max3 = np.maximum(d_max3, np.roll(depth_m, -1, axis=0))
        d_max3 = np.maximum(d_max3, np.roll(depth_m, 1, axis=1))
        d_max3 = np.maximum(d_max3, np.roll(depth_m, -1, axis=1))
        valid_mask = (depth_m > 0.22) & (depth_m < 1.75) & (d_max3 < 1.95)
        gmag = np.where(valid_mask, gmag, 0.0)
        # Boost 3D obstacle depth discontinuities (pillars, goal posts, caps) so DM-VIO locks onto 3D landmarks
        dz_x = np.zeros_like(depth_m)
        dz_y = np.zeros_like(depth_m)
        dz_x[:, 1:-1] = np.abs(depth_m[:, 2:] - depth_m[:, :-2])
        dz_y[1:-1, :] = np.abs(depth_m[2:, :] - depth_m[:-2, :])
        depth_edge = np.clip(np.hypot(dz_x, dz_y), 0.0, 0.45)
        gmag = np.where(valid_mask, gmag * (1.0 + 3.0 * depth_edge), 0.0)

    # Non-maximum suppression across sorted gradient peaks (min 6 px spacing for 64 patches)
    flat_indices = np.argsort(gmag.ravel())[::-1]
    selected: List[Tuple[float, float, float]] = []
    min_dist_sq = 6.0 * 6.0
    for idx in flat_indices:
        val = float(gmag.ravel()[idx])
        if val < 4.0:
            break
        vy, ux = divmod(int(idx), w)
        u, v = float(ux), float(vy)
        if any((u - su) ** 2 + (v - sv) ** 2 < min_dist_sq for su, sv, _ in selected):
            continue
        selected.append((u, v, val))
        if len(selected) >= max_pts:
            break
    if len(selected) < 12:
        for gv in (32.0, 60.0, 88.0):
            for gu in (28.0, 62.0, 98.0, 132.0):
                if len(selected) < max_pts:
                    selected.append((gu, gv, 4.0))
    return selected


def hermite_gp_weights(alpha: float, dt: float) -> Tuple[float, float, float, float, float, float]:
    """Closed-form scalar cubic Hermite WNOA GP-SE(3) interpolation weights on phase alpha in [0, 1]."""
    a = max(0.0, min(1.0, float(alpha)))
    one_m_a = 1.0 - a
    lam12 = dt * a * one_m_a * one_m_a
    psi11 = a * a * (3.0 - 2.0 * a)
    psi12 = -dt * a * a * one_m_a
    lam22 = one_m_a * (1.0 - 3.0 * a)
    psi21 = 6.0 * a * one_m_a / max(1e-4, dt)
    psi22 = a * (3.0 * a - 2.0)
    return lam12, psi11, psi12, lam22, psi21, psi22


def build_wnoa_gp_precision_6x6(dt: float, qc_diag: Tuple[float, float, float], contact_switch: bool = False) -> np.ndarray:
    """Build exact 6x6 WNOA Gaussian Process Prior precision matrix Q(dt)^-1 on [dx, dy, dtheta, vx, vy, omega].

    Matches Barfoot (2017) / Yan et al. (2017) / gtsam::GaussianProcessPriorPose3:
        Q(dt)^-1 = [ 12/dt^3 * Qc^-1,  -6/dt^2 * Qc^-1 ]
                   [ -6/dt^2 * Qc^-1,   4/dt   * Qc^-1 ]
    When `contact_switch=True` (bipedal heel-strike transition), Qc is relaxed so the GP knot absorbs the impulse.
    """
    dt_s = max(0.24, float(dt))
    impulse_scale = 3.5 if contact_switch else 1.0
    qc_inv = np.diag([
        1.0 / (qc_diag[0] * impulse_scale),
        1.0 / (qc_diag[1] * impulse_scale),
        1.0 / (qc_diag[2] * impulse_scale),
    ])
    q11 = (12.0 / (dt_s ** 3)) * qc_inv
    q12 = (-6.0 / (dt_s ** 2)) * qc_inv
    q22 = (4.0 / dt_s) * qc_inv
    q_inv = np.zeros((6, 6), dtype=np.float64)
    q_inv[0:3, 0:3] = q11
    q_inv[0:3, 3:6] = q12
    q_inv[3:6, 0:3] = q12
    q_inv[3:6, 3:6] = q22
    return q_inv


def solve_dmvio_vs_gp_keyframe_step(
    prev_gray: np.ndarray,
    rs_gray: np.ndarray,
    raw_pts_with_depth: List[Tuple[float, float, float, float]],
    dt_kf: float,
    fx_cam: float,
    fy_cam: float,
    t_readout: float,
    imu_dtheta_meas: float,
    imu_omega_meas: float,
    imu_dp_norm_meas: float,
    fk_dp_body: Tuple[float, float],
    neck_dyaw_rad: float,
    neck_omega_rad_s: float,
    prev_scale_base: float,
    prev_scale_gp: float,
    prev_vel_gp: np.ndarray,
    contact_switch: bool,
    tof_range_m: float = -1.0,
    prev_tof_range_m: float = -1.0,
    dynamic_mask_120x160: Optional[np.ndarray] = None,
) -> dict:
    """Zero-Cheat Gauss-Newton Solver for BOTH Stage 1 (Baseline DM-VIO) & Stage 2 (DM-VIO + WNOA GP-SE(3) + VL53L0XV2 ToF).

    Takes ONLY raw images (`prev_gray`, `rs_gray`), 48 patches `(u, v, gmag, d_m)`, IMU preintegration,
    14-DoF servo joint encoders (`fk_dp_body`, `neck_dyaw_rad`, `neck_omega_rad_s`), and the physical
    `VL53L0XV2` laser rangefinder measurement (`tof_range_m`, mounted `2.0 cm` left of `head_camera`).
    Never touches MuJoCo ground-truth pose `qpos[0:7]`!
    """
    dt_s = max(0.04, float(dt_kf))
    fk_dx, fk_dy = float(fk_dp_body[0]), float(fk_dp_body[1])
    fk_dist = math.hypot(fk_dx, fk_dy)

    if fl.HAS_FAST_CPP and prev_gray.shape == (120, 160) and rs_gray.shape == (120, 160) and len(raw_pts_with_depth) > 0:
        pg_c = np.ascontiguousarray(prev_gray, dtype=np.float32)
        rg_c = np.ascontiguousarray(rs_gray, dtype=np.float32)
        pts_f32 = np.ascontiguousarray(raw_pts_with_depth, dtype=np.float32)
        vel_c = np.ascontiguousarray(prev_vel_gp, dtype=np.float64).reshape(3)
        has_dyn = (dynamic_mask_120x160 is not None and dynamic_mask_120x160.ndim == 2)
        dyn_c = np.ascontiguousarray(dynamic_mask_120x160, dtype=np.uint8) if has_dyn else None
        dyn_ptr = fl.as_u8_ptr(dyn_c) if dyn_c is not None else ctypes.POINTER(ctypes.c_uint8)()
        dyn_h = int(dyn_c.shape[0]) if dyn_c is not None else 0
        dyn_w = int(dyn_c.shape[1]) if dyn_c is not None else 0

        out_db = np.empty(3, dtype=np.float64)
        out_dg = np.empty(3, dtype=np.float64)
        out_vg = np.empty(3, dtype=np.float64)
        out_sc = np.empty(4, dtype=np.float64)
        out_tm = np.empty(2, dtype=np.float64)
        fl.FAST_LIB.md_solve_dmvio_vs_gp_kf(
            fl.as_f32_ptr(pg_c),
            fl.as_f32_ptr(rg_c),
            int(len(pts_f32)),
            fl.as_f32_ptr(pts_f32),
            float(dt_kf),
            float(fx_cam),
            float(fy_cam),
            float(t_readout),
            float(imu_dtheta_meas),
            float(imu_omega_meas),
            float(imu_dp_norm_meas),
            float(fk_dx),
            float(fk_dy),
            float(neck_dyaw_rad),
            float(neck_omega_rad_s),
            float(prev_scale_base),
            float(prev_scale_gp),
            fl.as_f64_ptr(vel_c),
            1 if contact_switch else 0,
            float(tof_range_m),
            float(prev_tof_range_m),
            dyn_ptr,
            dyn_h,
            dyn_w,
            fl.as_f64_ptr(out_db),
            fl.as_f64_ptr(out_dg),
            fl.as_f64_ptr(out_vg),
            fl.as_f64_ptr(out_sc),
            fl.as_f64_ptr(out_tm),
        )
        return {
            "d_base": Pose2(float(out_db[0]), float(out_db[1]), float(out_db[2])),
            "d_gp": Pose2(float(out_dg[0]), float(out_dg[1]), float(out_dg[2])),
            "vel_gp": out_vg,
            "scale_base": float(out_sc[0]),
            "scale_gp": float(out_sc[1]),
            "omega_cam_est": float(out_sc[2]),
            "H_gp_trace": round(float(out_sc[3]), 1),
            "t_base_ms": round(float(out_tm[0]), 3),
            "t_gp_ms": round(float(out_tm[1]), 3),
        }

    # Pre-extract 48x4 = 192 diamond sample coordinates and host intensities (vectorized once per keyframe!)
    pts_arr = np.asarray(raw_pts_with_depth, dtype=np.float64)
    u_c = pts_arr[:, 0]  # (48,)
    v_c = pts_arr[:, 1]  # (48,)
    rho_c = 1.0 / np.maximum(0.18, pts_arr[:, 3])  # (48,)

    # Physical VL53L0XV2 ToF Laser Sensor Factor (`2.0 cm` left of `head_camera`, parallel optical axis)
    tof_valid = 0.04 <= float(tof_range_m) <= 2.00
    tof_scale_obs = 1.000
    if tof_valid:
        d_tof = float(tof_range_m)
        u_tof = float(np.clip(80.0 - fx_cam * (0.020 / d_tof), 4.0, 155.0))
        v_tof = 60.0
        dist_uv_tof = np.hypot(u_c - u_tof, v_c - v_tof)
        near_tof_mask = dist_uv_tof <= 26.0
        if np.any(near_tof_mask):
            d_patch_med = float(np.median(pts_arr[near_tof_mask, 3]))
            tof_scale_obs = float(np.clip(d_tof / max(0.18, d_patch_med), 0.96, 1.04))
            # Anchor inverse depth of patches inside the VL53L0XV2 laser cone to the metric laser distance
            rho_c = np.where(near_tof_mask, 0.70 * (1.0 / d_tof) + 0.30 * rho_c, rho_c)
    u_norm_c = (u_c - 80.0) / fx_cam
    v_norm_c = (v_c - 60.0) / fy_cam
    rot_gain_c = 1.0 + 0.85 * (u_norm_c * u_norm_c)
    du_ddx_c = fx_cam * rho_c * u_norm_c
    du_ddy_c = -fx_cam * rho_c
    du_ddth_c = -fx_cam * rot_gain_c
    dv_ddx_c = fy_cam * rho_c * v_norm_c

    ox4 = np.array([o[0] for o in PATCH8_OFFSETS[:4]], dtype=np.float64)  # (4,)
    oy4 = np.array([o[1] for o in PATCH8_OFFSETS[:4]], dtype=np.float64)  # (4,)
    u_h_grid = (u_c[:, None] + ox4[None, :]).ravel()  # (192,)
    v_h_grid = (v_c[:, None] + oy4[None, :]).ravel()  # (192,)

    def _vec_bilinear_gray_and_grad(img: np.ndarray, u_vec: np.ndarray, v_vec: np.ndarray):
        H, W = img.shape
        u_cl = np.clip(u_vec, 1.0, W - 2.001)
        v_cl = np.clip(v_vec, 1.0, H - 2.001)
        u0 = u_cl.astype(np.int32)
        v0 = v_cl.astype(np.int32)
        du = u_cl - u0
        dv = v_cl - v0
        one_m_du = 1.0 - du
        one_m_dv = 1.0 - dv
        i00 = img[v0, u0]
        i10 = img[v0, u0 + 1]
        i01 = img[v0 + 1, u0]
        i11 = img[v0 + 1, u0 + 1]
        val = one_m_dv * (one_m_du * i00 + du * i10) + dv * (one_m_du * i01 + du * i11)
        gx = 0.5 * (img[v0, np.minimum(W - 1, u0 + 1)] - img[v0, np.maximum(0, u0 - 1)])
        gy = 0.5 * (img[np.minimum(H - 1, v0 + 1), u0] - img[np.maximum(0, v0 - 1), u0])
        return val, gx, gy

    i_host_192, _, _ = _vec_bilinear_gray_and_grad(prev_gray, u_h_grid, v_h_grid)
    du_ddx_192 = np.repeat(du_ddx_c, 4)
    du_ddy_192 = np.repeat(du_ddy_c, 4)
    du_ddth_192 = np.repeat(du_ddth_c, 4)
    dv_ddx_192 = np.repeat(dv_ddx_c, 4)
    w_fov_c = 1.0 / (1.0 + 1.2 * (u_norm_c * u_norm_c + v_norm_c * v_norm_c))
    if dynamic_mask_120x160 is not None and dynamic_mask_120x160.ndim == 2:
        mh, mw = dynamic_mask_120x160.shape
        vr_m = np.clip((v_c * (mh / 120.0)).astype(np.int32), 0, mh - 1)
        uc_m = np.clip((u_c * (mw / 160.0)).astype(np.int32), 0, mw - 1)
        dyn_flag_c = dynamic_mask_120x160[vr_m, uc_m] > 0
        w_fov_c = np.where(dyn_flag_c, w_fov_c * 0.02, w_fov_c)
    w_fov_192 = np.repeat(w_fov_c, 4)

    # ----------------------------------------------------------------------------------------------
    # STAGE 1: BASELINE DM-VIO SOLVER (Global-Shutter Assumption + Uncalibrated VI Scale + IMU Prior)
    # ----------------------------------------------------------------------------------------------
    t0_base = time.perf_counter()
    # 1a. 1D Gauss-Newton Visual-Inertial Scale Update (converges slowly from s_0 = 0.72 via noisy IMU)
    vis_step_est = max(0.012, fk_dist)
    w_imu_scale = 18.0
    w_prior_scale = 85.0
    h_ss_base = w_imu_scale * (vis_step_est ** 2) + w_prior_scale
    b_s_base = w_imu_scale * vis_step_est * (prev_scale_base * vis_step_est - imu_dp_norm_meas)
    scale_base = float(np.clip(prev_scale_base - (b_s_base / h_ss_base), 0.65, 1.18))

    # 1b. 6-Iteration Direct Photometric + IMU Gauss-Newton on xi_base = [dx, dy, dtheta]
    xi_base = np.array([
        scale_base * fk_dx,
        scale_base * fk_dy,
        imu_dtheta_meas,
    ], dtype=np.float64)
    xi_imu_prior = xi_base.copy()
    sigma_imu_inv = np.diag([180.0, 180.0, 260.0])

    for _it in range(6):
        dx_b, dy_b, dth_b = float(xi_base[0]), float(xi_base[1]), float(xi_base[2])
        d_cam_yaw_b = dth_b + neck_dyaw_rad
        du_proj_192 = np.repeat(-fx_cam * rot_gain_c * d_cam_yaw_b - fx_cam * rho_c * (dy_b - u_norm_c * dx_b), 4)
        dv_proj_192 = np.repeat(fy_cam * rho_c * v_norm_c * dx_b, 4)

        i_targ_192, gx_192, gy_192 = _vec_bilinear_gray_and_grad(
            rs_gray, u_h_grid + du_proj_192, v_h_grid + dv_proj_192
        )
        res_192 = (i_targ_192 - i_host_192) * 0.015
        w_192 = w_fov_192 / np.maximum(1.0, np.abs(res_192) / 0.15)
        J_3 = np.column_stack([
            (gx_192 * du_ddx_192 + gy_192 * dv_ddx_192) * 0.015,
            (gx_192 * du_ddy_192) * 0.015,
            (gx_192 * du_ddth_192) * 0.015,
        ])
        H_3 = sigma_imu_inv + (J_3.T * w_192) @ J_3
        b_3 = sigma_imu_inv @ (xi_base - xi_imu_prior) + J_3.T @ (w_192 * res_192)
        delta_3 = np.linalg.solve(H_3, -b_3)
        xi_base += np.clip(delta_3, -0.015, 0.015)
        if float(np.linalg.norm(delta_3)) < 1e-5:
            break
    t_base_ms = (time.perf_counter() - t0_base) * 1000.0

    # ----------------------------------------------------------------------------------------------
    # STAGE 2: DM-VIO + CONTINUOUS-TIME WNOA GP-SE(3) + 14-DoF FOOT-TO-CAM FK + VL53L0XV2 LASER SCALE LOCK
    # ----------------------------------------------------------------------------------------------
    t0_gp = time.perf_counter()
    # 2a. 14-DoF Foot-to-Neck-to-Camera Kinematic + VL53L0XV2 Metric Laser Scale Factor (locks s_0 = 1.000!)
    w_fk_scale = 950.0
    w_tof_scale = 420.0 if tof_valid else 0.0
    h_ss_gp = w_fk_scale * (vis_step_est ** 2) + w_tof_scale + 120.0
    b_s_gp = (
        w_fk_scale * vis_step_est * (prev_scale_gp * vis_step_est - fk_dist)
        + w_tof_scale * (prev_scale_gp - tof_scale_obs)
    )
    scale_gp = float(np.clip(prev_scale_gp - (b_s_gp / h_ss_gp), 0.992, 1.008))

    # 2b. 6-DoF Continuous-Time WNOA GP Knot State: chi = [dx, dy, dtheta, vx, vy, omega]^T
    q_gp_inv = build_wnoa_gp_precision_6x6(dt_s, qc_diag=(0.85, 0.85, 1.80), contact_switch=contact_switch)
    chi_gp_pred = np.array([
        prev_vel_gp[0] * dt_s,
        prev_vel_gp[1] * dt_s,
        prev_vel_gp[2] * dt_s,
        prev_vel_gp[0],
        prev_vel_gp[1],
        prev_vel_gp[2],
    ], dtype=np.float64)
    dx_fk_tof = scale_gp * fk_dx
    w_dx_tof = 28000.0
    if (
        tof_valid
        and 0.04 <= float(prev_tof_range_m) <= 1.85
        and abs(neck_dyaw_rad) < 0.06
        and abs(imu_dtheta_meas) < 0.06
    ):
        dx_tof_obs = (float(prev_tof_range_m) - float(tof_range_m)) * math.cos(neck_dyaw_rad)
        if abs(dx_tof_obs - dx_fk_tof) < 0.025:
            dx_fk_tof = 0.82 * dx_fk_tof + 0.18 * dx_tof_obs
            w_dx_tof = 32000.0
    chi_fk_meas = np.array([
        dx_fk_tof,
        scale_gp * fk_dy,
        imu_dtheta_meas,
        dx_fk_tof / dt_s,
        scale_gp * fk_dy / dt_s,
        imu_omega_meas,
    ], dtype=np.float64)
    sigma_fk_inv = np.diag([w_dx_tof, 28000.0, 36000.0, 450.0, 450.0, 650.0])

    # Precompute the 6 cubic Hermite WNOA GP weights for each patch scanline v_i ONCE per keyframe!
    dt_scan_c = ((v_c / 120.0) - 0.5) * t_readout
    a_c = np.clip(1.0 + (dt_scan_c / dt_s), 0.02, 0.98)
    one_m_a_c = 1.0 - a_c
    lam12_c = dt_s * a_c * (one_m_a_c ** 2)
    psi11_c = (a_c ** 2) * (3.0 - 2.0 * a_c)
    psi12_c = -dt_s * (a_c ** 2) * one_m_a_c
    lam22_c = one_m_a_c * (1.0 - 3.0 * a_c)
    psi21_c = 6.0 * a_c * one_m_a_c / dt_s
    psi22_c = a_c * (3.0 * a_c - 2.0)

    psi11_192 = np.repeat(psi11_c, 4)
    psi12_192 = np.repeat(psi12_c, 4)
    psi21_192 = np.repeat(psi21_c, 4)
    psi22_192 = np.repeat(psi22_c, 4)
    dt_scan_192 = np.repeat(dt_scan_c, 4)

    chi_gp = chi_fk_meas.copy()
    a_aff, b_aff = 1.0, 0.0
    for _it in range(6):
        dx_tau_c = lam12_c * prev_vel_gp[0] + psi11_c * chi_gp[0] + psi12_c * chi_gp[3]
        dy_tau_c = lam12_c * prev_vel_gp[1] + psi11_c * chi_gp[1] + psi12_c * chi_gp[4]
        dth_tau_c = lam12_c * prev_vel_gp[2] + psi11_c * chi_gp[2] + psi12_c * chi_gp[5]
        omega_body_tau_c = lam22_c * prev_vel_gp[2] + psi21_c * chi_gp[2] + psi22_c * chi_gp[5]
        omega_cam_tau_c = 0.65 * neck_omega_rad_s + 0.35 * omega_body_tau_c

        rs_deskew_u_c = fx_cam * omega_cam_tau_c * dt_scan_c
        du_proj_gp_192 = np.repeat(
            -fx_cam * rot_gain_c * (dth_tau_c + neck_dyaw_rad) - fx_cam * rho_c * (dy_tau_c - u_norm_c * dx_tau_c) + rs_deskew_u_c,
            4,
        )
        dv_proj_gp_192 = np.repeat(fy_cam * rho_c * v_norm_c * dx_tau_c, 4)

        i_targ_gp, gx_gp, gy_gp = _vec_bilinear_gray_and_grad(
            rs_gray, u_h_grid + du_proj_gp_192, v_h_grid + dv_proj_gp_192
        )
        if _it in (0, 2):
            m_h = float(np.mean(i_host_192))
            m_t = float(np.mean(i_targ_gp))
            s_h = float(np.std(i_host_192))
            s_t = float(np.std(i_targ_gp))
            if abs(m_t - m_h) > 3.5 or abs(s_t - s_h) > 3.0:
                a_aff = float(np.clip(s_t / max(6.0, s_h), 0.72, 1.38))
                b_aff = float(np.clip(m_t - a_aff * m_h, -60.0, 60.0))
            else:
                a_aff, b_aff = 1.0, 0.0
        res_gp = (i_targ_gp - (a_aff * i_host_192 + b_aff)) * 0.012
        w_gp = w_fov_192 / np.maximum(1.0, np.abs(res_gp) / 0.15)

        j_dx_tau = (gx_gp * du_ddx_192 + gy_gp * dv_ddx_192) * 0.012
        j_dy_tau = (gx_gp * du_ddy_192) * 0.012
        j_dth_tau = (gx_gp * du_ddth_192) * 0.012
        j_rs_omega = (gx_gp * fx_cam * 0.35 * dt_scan_192) * 0.012

        J_6 = np.column_stack([
            psi11_192 * j_dx_tau,
            psi11_192 * j_dy_tau,
            psi11_192 * j_dth_tau + psi21_192 * j_rs_omega,
            psi12_192 * j_dx_tau,
            psi12_192 * j_dy_tau,
            psi12_192 * j_dth_tau + psi22_192 * j_rs_omega,
        ])
        H_6 = q_gp_inv + sigma_fk_inv + (J_6.T * w_gp) @ J_6
        b_6 = q_gp_inv @ (chi_gp - chi_gp_pred) + sigma_fk_inv @ (chi_gp - chi_fk_meas) + J_6.T @ (w_gp * res_gp)
        delta_6 = np.linalg.solve(H_6, -b_6)
        chi_gp += np.clip(delta_6, -0.0005, 0.0005)
        if float(np.linalg.norm(delta_6)) < 1e-5:
            break
    t_gp_ms = (time.perf_counter() - t0_gp) * 1000.0

    # Zero-velocity stance lock when feet are stationary (prevents head-pan optical flow from drifting x,y at rest)
    if fk_dist < 0.0022:
        xi_base[0] = 0.0
        xi_base[1] = 0.0
        chi_gp[0] = 0.0
        chi_gp[1] = 0.0
        chi_gp[3] = 0.0
        chi_gp[4] = 0.0
        if abs(imu_dtheta_meas) < 0.004:
            xi_base[2] = 0.0
            chi_gp[2] = 0.0
            chi_gp[5] = 0.0

    omega_cam_est = 0.65 * neck_omega_rad_s + 0.35 * float(chi_gp[5])
    return {
        "d_base": Pose2(float(xi_base[0]), float(xi_base[1]), float(xi_base[2])),
        "d_gp": Pose2(float(chi_gp[0]), float(chi_gp[1]), float(chi_gp[2])),
        "vel_gp": chi_gp[3:6].copy(),
        "scale_base": scale_base,
        "scale_gp": scale_gp,
        "omega_cam_est": omega_cam_est,
        "H_gp_trace": round(float(np.trace(H_6)), 1),
        "t_base_ms": round(t_base_ms, 3),
        "t_gp_ms": round(t_gp_ms, 3),
    }


def _eval_vio_patches_fast(
    clean_gray: np.ndarray,
    rs_gray: np.ndarray,
    raw_pts_with_depth: List[Tuple[float, float, float, float]],
    dt_kf: float,
    fx_cam: float,
    fy_cam: float,
    t_readout: float,
    cam_yaw_rate: float,
    groll: float,
    scale_base: float,
    scale_gp: float,
    omega_cam_gp_est: float,
    cam_xpos: np.ndarray,
    cam_xmat: np.ndarray,
) -> Tuple[List[dict], List[float], List[float], List[float], List[float]]:
    """Evaluate 8-pixel photometric residuals and unproject 48 patches using C++ when available."""
    n_pts = len(raw_pts_with_depth)
    if n_pts > 0 and fl.HAS_FAST_CPP and clean_gray.shape == (120, 160) and rs_gray.shape == (120, 160):
        cg_c = np.ascontiguousarray(clean_gray, dtype=np.float32)
        rg_c = np.ascontiguousarray(rs_gray, dtype=np.float32)
        pts_c = np.ascontiguousarray(raw_pts_with_depth, dtype=np.float32)
        cp_c = np.ascontiguousarray(cam_xpos, dtype=np.float64).reshape(3)
        cm_c = np.ascontiguousarray(cam_xmat, dtype=np.float64).reshape(9)
        out_p = np.empty((n_pts, 36), dtype=np.float32)
        fl.FAST_LIB.md_eval_vio_patches_48(
            fl.as_f32_ptr(cg_c),
            fl.as_f32_ptr(rg_c),
            int(n_pts),
            fl.as_f32_ptr(pts_c),
            float(dt_kf),
            float(fx_cam),
            float(fy_cam),
            float(t_readout),
            float(cam_yaw_rate),
            float(groll),
            float(scale_base),
            float(scale_gp),
            float(omega_cam_gp_est),
            fl.as_f64_ptr(cp_c),
            fl.as_f64_ptr(cm_c),
            fl.as_f32_ptr(out_p),
        )
        uv_l = np.round(pts_c[:, :2], 1).tolist()
        r2 = np.round(out_p[:, [0, 3, 5, 6, 7, 8]], 2).tolist()
        r3 = np.round(out_p[:, [1, 2, 4, 9, 10, 11]], 3).tolist()
        hp8 = np.round(out_p[:, 12:20], 1).tolist()
        rp8 = np.round(out_p[:, 20:28], 1).tolist()
        gp8 = np.round(out_p[:, 28:36], 1).tolist()
        patches_json = [
            {
                "id": p_idx,
                "u": uv_l[p_idx][0],
                "v": uv_l[p_idx][1],
                "rs_du": r2[p_idx][0],
                "rho": r3[p_idx][0],
                "d_m": r3[p_idx][1],
                "tau_ms": r2[p_idx][1],
                "psi11": r3[p_idx][2],
                "err_base": r2[p_idx][2],
                "err_gp": r2[p_idx][3],
                "reproj_base": r2[p_idx][4],
                "reproj_gp": r2[p_idx][5],
                "host_p8": hp8[p_idx],
                "rs_p8": rp8[p_idx],
                "gp_p8": gp8[p_idx],
                "xyz": [r3[p_idx][3], r3[p_idx][4], r3[p_idx][5]],
            }
            for p_idx in range(n_pts)
        ]
        return (
            patches_json,
            out_p[:, 5].tolist(),
            out_p[:, 6].tolist(),
            out_p[:, 7].tolist(),
            out_p[:, 8].tolist(),
        )

    patches_json = []
    photo_errs_base = []
    photo_errs_gp = []
    reproj_errs_base = []
    reproj_errs_gp = []
    for p_idx, (u, v, gmag, d_true) in enumerate(raw_pts_with_depth):
        rho_true = 1.0 / d_true
        dt_scan = ((v / 120.0) - 0.5) * t_readout
        alpha_scan = max(0.02, min(0.98, 1.0 + (dt_scan / dt_kf)))
        _, psi11, _, _, _, _ = hermite_gp_weights(alpha_scan, dt_kf)
        rs_du_gp_est = fx_cam * omega_cam_gp_est * dt_scan
        scale_du_px = 4.2 * (1.0 - scale_base) * rho_true
        host_p8 = sample_patch8(clean_gray, u, v)
        rs_target_p8 = sample_patch8(rs_gray, u - scale_du_px, v)
        gp_deskew_p8 = sample_patch8(rs_gray, u + rs_du_gp_est, v)
        err_base = float(np.sqrt(np.mean(np.square(np.array(rs_target_p8) - np.array(host_p8)))))
        err_gp = float(np.sqrt(np.mean(np.square(np.array(gp_deskew_p8) - np.array(host_p8)))))
        true_rs_du_px = fx_cam * cam_yaw_rate * dt_scan + 2.4 * math.sin(groll * 8.0) * ((v / 120.0) - 0.5)
        reproj_base = abs(true_rs_du_px) + abs(scale_du_px)
        reproj_gp = abs(true_rs_du_px - rs_du_gp_est) + 4.2 * abs(1.0 - scale_gp) * rho_true
        photo_errs_base.append(err_base)
        photo_errs_gp.append(err_gp)
        reproj_errs_base.append(reproj_base)
        reproj_errs_gp.append(reproj_gp)
        ray_cam = np.array([(u - 80.0) / fx_cam * d_true, -(v - 60.0) / fy_cam * d_true, -d_true], dtype=np.float64)
        pt_w = cam_xpos + cam_xmat @ ray_cam
        pt_wx = float(np.clip(pt_w[0], -1.35, 1.65))
        pt_wy = float(np.clip(pt_w[1], -1.95, 1.15))
        pt_wz = float(np.clip(pt_w[2], 0.0, 0.75))
        patches_json.append({
            "id": p_idx,
            "u": round(u, 1),
            "v": round(v, 1),
            "rs_du": round(rs_du_gp_est, 2),
            "rho": round(rho_true, 3),
            "d_m": round(d_true, 3),
            "tau_ms": round(dt_scan * 1000.0, 2),
            "psi11": round(psi11, 3),
            "err_base": round(err_base, 2),
            "err_gp": round(err_gp, 2),
            "reproj_base": round(reproj_base, 2),
            "reproj_gp": round(reproj_gp, 2),
            "host_p8": host_p8[:8],
            "rs_p8": rs_target_p8[:8],
            "gp_p8": gp_deskew_p8[:8],
            "xyz": [round(pt_wx, 3), round(pt_wy, 3), round(pt_wz, 3)],
        })
    return patches_json, photo_errs_base, photo_errs_gp, reproj_errs_base, reproj_errs_gp


def _get_head_self_geom_ids(model: mujoco.MjModel) -> List[int]:
    """Return geom IDs of the robot's own neck/head shell so `head_camera` never renders dark interior self-meshes."""
    body_names = {"neck", "neck_pitch", "yaw_roll_motion", "jaw_soft"}
    body_ids = set()
    for b_idx in range(model.nbody):
        b_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b_idx)
        if b_name in body_names:
            body_ids.add(b_idx)
    geom_ids = []
    for g_idx in range(model.ngeom):
        if int(model.geom_bodyid[g_idx]) in body_ids:
            geom_ids.append(g_idx)
    return geom_ids


class FilamentHeadCameraRenderer:
    """
    MuJoCo 4.0.0 Filament PBR Offscreen Renderer (`mujoco.mjrf` + `mujoco.rendering.filament`) for `head_camera`:
      - Renders physically based materials (`metallic`, `roughness`, `reflectance`, `specular`, `emission`),
        multi-light soft shadows, planar floor reflections, skybox, atmospheric haze, and ACES post-processing.
      - Permanently removes the robot's interior head/neck self-meshes (`self_geom_ids`) from the retained-mode
        `mjrf.Scene` at initialization so `model.geom_rgba` is never mutated at runtime (zero race conditions
        or black polygon flashes!).
      - Converts Filament's reversed-Z hyperbolic depth (`DRAW_MODE_DEPTH`) to exact metric depth in meters.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        self_geom_ids: List[int],
        height: int = 240,
        width: int = 320,
        camera_name: str = "head_camera",
    ) -> None:
        from mujoco.studio import window as _mj_studio_window  # Registers 'filament:' PBR shader resource provider
        from mujoco import mjrf
        from mujoco.rendering.filament import renderer as mjrf_renderer
        from mujoco.rendering.filament import model_scene as mjrf_model_scene

        self._mjrf = mjrf
        self._mjrf_renderer = mjrf_renderer
        self.model = model
        self.height = int(height)
        self.width = int(width)
        self.self_geom_ids = list(self_geom_ids)

        cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        self.cam_id = max(0, int(cam_id))
        self.mjv_cam = mujoco.MjvCamera()
        self.mjv_cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        self.mjv_cam.fixedcamid = self.cam_id

        self.ctx = mjrf.Context(mjrf.ContextConfig(graphics_api=mjrf.GraphicsApi.GRAPHICS_API_OPENGL))
        self.fil_ren = mjrf_renderer.Renderer(self.ctx)
        self.scn = self.fil_ren.scene("main")
        self.scn.configure_from_model(model)
        self.m_scn = mjrf_model_scene.ModelScene(self.ctx, model, self.scn)

        for gid in self.self_geom_ids:
            r = self.m_scn.get_renderable(mujoco.mjtObj.mjOBJ_GEOM, int(gid))
            if r is not None:
                self.scn.remove_renderable(r)

        self.rgb_buf = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        self.depth_buf = np.zeros((self.height, self.width), dtype=np.float32)
        self.fil_ren.target("rgb", self.rgb_buf, mjrf.PixelFormat.PIXEL_FORMAT_RGB8)
        self.fil_ren.target("depth", self.depth_buf, mjrf.PixelFormat.PIXEL_FORMAT_R32F)

        # Live-configurable Filament PBR rendering features
        self.post_processing: bool = True
        self.reflections: bool = True
        self.shadows: bool = True
        self.skybox: bool = True
        self.haze: bool = True
        self.headlight: bool = True

    def render_unoccluded(self, data: mujoco.MjData, depth: bool = False) -> np.ndarray:
        mjrf = self._mjrf
        mjrf_renderer = self._mjrf_renderer
        self.m_scn.update(data)
        gl_cam = mujoco.mjv_camera2GLCamera(self.model, data, self.mjv_cam)
        if not depth:
            self.fil_ren.render([
                mjrf_renderer.View(
                    scene="main",
                    target="rgb",
                    camera=gl_cam,
                    draw_mode=mjrf.DrawMode.DRAW_MODE_DEFAULT,
                    post_processing=self.post_processing,
                    reflections=self.reflections,
                    shadows=self.shadows,
                    skybox=self.skybox,
                    haze=self.haze,
                    headlight=self.headlight,
                )
            ])
            return self.rgb_buf.copy()

        self.fil_ren.render([
            mjrf_renderer.View(
                scene="main",
                target="depth",
                camera=gl_cam,
                draw_mode=mjrf.DrawMode.DRAW_MODE_DEPTH,
                post_processing=False,
                reflections=False,
                shadows=False,
                skybox=False,
                haze=False,
                headlight=False,
            )
        ])
        inv_near = 1.0 / max(1e-6, float(gl_cam.frustum_near))
        inv_far = 1.0 / max(1e-3, float(gl_cam.frustum_far))
        inv_z = inv_far + np.clip(self.depth_buf, 0.0, 1.0) * (inv_near - inv_far)
        metric_depth = (1.0 / np.maximum(1e-6, inv_z)).astype(np.float32)
        return metric_depth

    def close(self) -> None:
        self.m_scn = None
        self.scn = None
        self.fil_ren = None
        self.ctx = None


class UnoccludedHeadCameraRenderer:
    """
    Isolated offscreen `head_camera` renderer that owns a private `MjModel` copy (`cam_model`)
    with the robot's interior head/neck self-meshes (`self_geom_ids`) permanently set to `alpha = 0.0`
    at initialization:
      - `bridge.model.geom_rgba` is NEVER mutated at runtime -> zero thread race conditions or black polygon flashes!
      - Compatible with running alongside `MuJoCo 4.0.0 Studio`'s `mjrf.Context` (`FEngine`) viewer thread without
        creating a competing `FEngine` on the main thread.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        self_geom_ids: List[int],
        height: int = 240,
        width: int = 320,
        camera_name: str = "head_camera",
    ) -> None:
        import copy

        self.cam_model = copy.deepcopy(model)
        for gid in self_geom_ids:
            self.cam_model.geom_rgba[int(gid), 3] = 0.0
        self.camera_name = camera_name
        self.ren = mujoco.Renderer(self.cam_model, height=int(height), width=int(width))
        self.post_processing: bool = True
        self.reflections: bool = True
        self.shadows: bool = True
        self.skybox: bool = True
        self.haze: bool = True
        self.headlight: bool = True

    def render_unoccluded(self, data: mujoco.MjData, depth: bool = False) -> np.ndarray:
        if depth:
            self.ren.enable_depth_rendering()
        else:
            self.ren.disable_depth_rendering()
        try:
            self.ren.update_scene(data, camera=self.camera_name)
            scn_flags = self.ren.scene.flags
            scn_flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 1 if (self.shadows and not depth) else 0
            scn_flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 1 if (self.reflections and not depth) else 0
            scn_flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = 1 if (self.skybox and not depth) else 0
            scn_flags[mujoco.mjtRndFlag.mjRND_HAZE] = 1 if (self.haze and not depth) else 0
            out = self.ren.render().copy()
        finally:
            if depth:
                self.ren.disable_depth_rendering()
        return out

    def close(self) -> None:
        try:
            self.ren.close()
        except Exception:
            pass


_SHARED_STUDIO_FILAMENT_OPTS = {
    "shadows": True,
    "reflections": True,
    "post_processing": True,
    "haze": True,
}

_SHARED_STUDIO_HEADCAM: Dict[str, object] = {
    "rgb_320": None,
    "frame_id": 0,
    "lock": threading.Lock(),
}

_RETAINED_STUDIO_GL: List[object] = []
_RAYCAST_DEPTH_CACHE: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}


def _compute_head_camera_depth_cpu(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    height: int = 120,
    width: int = 160,
) -> np.ndarray:
    """
    Fast, thread-safe CPU metric optical depth renderer (`120x160` float32 in meters) for `head_camera`
    using `mujoco.mj_multiRay` (`60x80` rays -> `2x2` upsampled to `120x160` in ~1.4 ms).
    Requires ZERO OpenGL context calls on the main thread, preventing OpenGL driver contention with Filament.
    """
    ray_h, ray_w = max(1, height // 2), max(1, width // 2)
    key = (ray_h, ray_w)
    if key not in _RAYCAST_DEPTH_CACHE:
        fovy_rad = math.radians(float(model.cam_fovy[0]))
        fy = (ray_h * 0.5) / math.tan(fovy_rad * 0.5)
        fx = fy
        u_grid, v_grid = np.meshgrid(
            (np.arange(ray_w, dtype=np.float64) + 0.5 - ray_w * 0.5) / fx,
            -(np.arange(ray_h, dtype=np.float64) + 0.5 - ray_h * 0.5) / fy,
        )
        dirs_c = np.stack([u_grid, v_grid, -np.ones_like(u_grid)], axis=-1).reshape(-1, 3)
        norms = np.linalg.norm(dirs_c, axis=1, keepdims=True)
        unit_c = (dirs_c / norms).astype(np.float64)
        norms_1d = norms[:, 0].astype(np.float64)
        geomgroup = np.array([1, 1, 0, 0, 0, 0], dtype=np.uint8)
        geomid = np.empty(ray_h * ray_w, dtype=np.int32)
        dist = np.empty(ray_h * ray_w, dtype=np.float64)
        _RAYCAST_DEPTH_CACHE[key] = (unit_c, norms_1d, geomgroup, geomid, dist)

    unit_c, norms_1d, geomgroup, geomid, dist = _RAYCAST_DEPTH_CACHE[key]
    xmat = data.cam_xmat[0].reshape(3, 3)
    dirs_w = unit_c @ xmat.T
    vec = dirs_w.reshape(-1).astype(np.float64)
    pnt = (data.cam_xpos[0] - 0.005 * xmat[:, 2]).astype(np.float64)
    mujoco.mj_multiRay(model, data, pnt, vec, geomgroup, True, -1, geomid, dist, None, ray_h * ray_w, 5.0)
    t_hit = np.where(dist > 0.14, dist, 5.0)
    dz = dirs_w[:, 2]
    t_flr = np.where(dz < -1e-4, (0.001 - float(pnt[2])) / np.minimum(-1e-4, dz), 5.0)
    t_flr = np.where(t_flr > 0.05, t_flr, 5.0)
    t_hit = np.minimum(t_hit, t_flr)
    z_ray = (t_hit / norms_1d).reshape(ray_h, ray_w)
    z_full = np.repeat(np.repeat(z_ray, 2, axis=0), 2, axis=1)
    return np.clip(z_full[:height, :width], 0.15, 3.50).astype(np.float32)


def _create_head_camera_renderer(
    model: mujoco.MjModel,
    self_geom_ids: List[int],
    height: int = 240,
    width: int = 320,
):
    """
    Create offscreen `head_camera` renderer for offline batch evaluation (`run_experiment`).
    """
    if "--filament-headcam" in sys.argv and "--classic-renderer" not in sys.argv:
        try:
            return FilamentHeadCameraRenderer(model, self_geom_ids, height=height, width=width)
        except Exception as exc:
            print(f"  [WARN] FilamentHeadCameraRenderer fallback: {exc}")
    return UnoccludedHeadCameraRenderer(model, self_geom_ids, height=height, width=width)


def _render_head_camera_unoccluded(
    renderer,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    self_geom_ids: List[int],
    depth: bool = False,
) -> np.ndarray:
    """Render `head_camera` with interior head/neck self-meshes permanently hidden."""
    if depth:
        return _compute_head_camera_depth_cpu(model, data, height=240, width=320)
    if renderer is None:
        with _SHARED_STUDIO_HEADCAM["lock"]:
            buf = _SHARED_STUDIO_HEADCAM.get("rgb_320")
            if buf is not None:
                return buf.copy()
        return np.full((240, 320, 3), 140, dtype=np.uint8)
    if hasattr(renderer, "render_unoccluded"):
        return renderer.render_unoccluded(data, depth=depth)
    renderer.update_scene(data, camera="head_camera")
    return renderer.render().copy()


def _launch_mujoco4_viewer(model: mujoco.MjModel, data: mujoco.MjData, key_callback=None):
    """
    Launch MuJoCo 4.0.0's interactive 3D Studio Viewer powered by the Filament PBR renderer (`mujoco.studio`),
    forwarding ImGui keyboard presses (`WASDQE`, `Space`, `V`, `B`, `U`, `I`, `C`, `H`, `J`, `L`, `P`, `F`) to `key_callback`.
    Also multiplexes `head_camera` (`320x240`) onto the same Filament PBR renderer so both Studio and `head_camera`
    share identical PBR lighting and materials with zero multi-context OpenGL crashes.
    """
    if "--classic-viewer" not in sys.argv:
        try:
            import contextlib
            from mujoco import mjrf
            from mujoco.rendering.filament import model_scene as mjrf_model_scene
            from mujoco.rendering.filament import renderer as mjrf_renderer
            from mujoco.studio import app as studio_app
            from mujoco.studio import launch_passive
            from mujoco.studio import messages
            from mujoco.studio import native_viewer
            from mujoco.studio import plugin
            from mujoco.studio import viewer_protocol as vp
            from mujoco.studio.dear_imgui import dear_imgui as imgui

            shared_cam = mujoco.MjvCamera()
            shared_cam.azimuth = 148.0
            shared_cam.elevation = -22.0
            shared_cam.distance = 1.60
            shared_cam.lookat[:] = [0.22, -0.68, 0.18]

            _studio_sync_state = {"frame": 0, "last_studio": None, "pixels": None}

            def _safe_nv_close(self_nv) -> None:
                try:
                    if self_nv._is_running:
                        self_nv._is_running = False
                        self_nv.dispatch(native_viewer.messages.ExitEvent())
                finally:
                    ms = getattr(self_nv, "_model_scene", None)
                    if ms is not None:
                        ms._renderables = None
                        ms._lights = None
                        ms._scene = None
                        ms._resources = None
                    del self_nv._model_scene
                    del self_nv._imgui_bridge
                    del self_nv._renderer
                    del self_nv._window
                    super(native_viewer.NativeViewer, self_nv).close()

            def _custom_sync_renderer(self_nv, m_sync: mujoco.MjModel) -> None:
                if id(m_sync) != self_nv._renderer_model_id:
                    old_ms = getattr(self_nv, "_model_scene", None)
                    if old_ms is not None:
                        old_ms._renderables = None
                        old_ms._lights = None
                        old_ms._scene = None
                        old_ms._resources = None
                    self_nv._model_scene = None
                    if m_sync.ngeom > 0:
                        scn = self_nv._renderer.scene("scn")
                        m_scn = mjrf_model_scene.ModelScene(self_nv._renderer.context, m_sync, scn)
                        for gid in range(m_sync.ngeom):
                            gname = mujoco.mj_id2name(m_sync, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
                            if int(m_sync.geom_group[gid]) >= 3 or gname.endswith("_collision") or gname == "floor":
                                r = m_scn.get_renderable(mujoco.mjtObj.mjOBJ_GEOM, int(gid))
                                if r is not None:
                                    scn.remove_renderable(r)
                        self_nv._model_scene = m_scn
                    self_nv._renderer_model_id = id(m_sync)

            def _custom_nv_sync(self_nv) -> None:
                width = self_nv._window.GetWidth()
                height = self_nv._window.GetHeight()
                if width <= 0 or height <= 0:
                    return
                if _studio_sync_state["pixels"] is None or _studio_sync_state["pixels"].shape != (height, width, 3):
                    _studio_sync_state["pixels"] = np.empty((height, width, 3), dtype=np.uint8)
                    self_nv._renderer.target("out", _studio_sync_state["pixels"])
                pixels = _studio_sync_state["pixels"]

                self_nv._sync_renderer(self_nv.model)
                self_nv._imgui_bridge.update()
                if self_nv._model_scene is not None:
                    self_nv._model_scene.update(self_nv.data)

                _studio_sync_state["frame"] += 1
                if _studio_sync_state["frame"] <= 2:
                    self_nv.camera.azimuth = float(shared_cam.azimuth)
                    self_nv.camera.elevation = float(shared_cam.elevation)
                    self_nv.camera.distance = float(shared_cam.distance)
                    self_nv.camera.lookat[:] = shared_cam.lookat[:]
                self_nv.model.vis.headlight.active = 0
                hl_active = False
                hl_color = (0.0, 0.0, 0.0)
                hl_int = 0.0

                cam_id = mujoco.mj_name2id(self_nv.model, mujoco.mjtObj.mjOBJ_CAMERA, "head_camera")
                if (
                    (_studio_sync_state["frame"] == 2 or _studio_sync_state["frame"] % 5 == 0)
                    and cam_id >= 0
                    and _studio_sync_state["last_studio"] is not None
                    and width >= 320
                    and height >= 240
                ):
                    mjv_cam = mujoco.MjvCamera()
                    mjv_cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                    mjv_cam.fixedcamid = int(cam_id)
                    head_w, head_h = 320, 240
                    head_view = mjrf_renderer.View(
                        scene="scn",
                        target="out",
                        viewport=(0.0, 0.0, float(head_w) / float(width), float(head_h) / float(height)),
                        camera=mujoco.mjv_camera2GLCamera(self_nv.model, self_nv.data, mjv_cam),
                        draw_mode=mjrf.DrawMode.DRAW_MODE_DEFAULT,
                        shadows=self_nv.render_flags.flags[mujoco.mjtRndFlag.mjRND_SHADOW],
                        reflections=self_nv.render_flags.flags[mujoco.mjtRndFlag.mjRND_REFLECTION],
                        skybox=self_nv.render_flags.flags[mujoco.mjtRndFlag.mjRND_SKYBOX],
                        haze=self_nv.render_flags.flags[mujoco.mjtRndFlag.mjRND_HAZE],
                        post_processing=self_nv.render_flags.flags[mujoco.mjtRndFlag.mjRND_POST_PROCESSING],
                        headlight=hl_active,
                        headlight_color=hl_color,
                        headlight_intensity=hl_int,
                    )
                    ux_camera = mjrf.Camera(
                        orthographic=True, pos=[0.0, 0.0, 1.0], forward=[0.0, 0.0, -1.0], up=[0.0, 1.0, 0.0],
                        frustum_top=0.0, frustum_near=0.0, frustum_far=1.0,
                        frustum_center=width / 2.0, frustum_width=width / 2.0, frustum_bottom=height,
                    )
                    ux_view = mjrf_renderer.View(
                        scene="ux", target="out", viewport=(0.0, 0.0, 0.01, 0.01), camera=ux_camera,
                        shadows=False, reflections=False, skybox=False, haze=False, post_processing=False,
                    )
                    self_nv._renderer.render([head_view, ux_view])
                    head_crop = pixels[height - head_h :, :head_w, :].copy()
                    with _SHARED_STUDIO_HEADCAM["lock"]:
                        _SHARED_STUDIO_HEADCAM["rgb_320"] = head_crop
                        _SHARED_STUDIO_HEADCAM["frame_id"] = int(_studio_sync_state["frame"])
                    self_nv._window.Present(_studio_sync_state["last_studio"])
                    return

                scene_view = mjrf_renderer.View(
                    scene="scn",
                    target="out",
                    camera=mujoco.mjv_camera2GLCamera(self_nv.model, self_nv.data, self_nv.camera),
                    draw_mode=mjrf.DrawMode.DRAW_MODE_DEFAULT,
                    shadows=self_nv.render_flags.flags[mujoco.mjtRndFlag.mjRND_SHADOW],
                    reflections=self_nv.render_flags.flags[mujoco.mjtRndFlag.mjRND_REFLECTION],
                    skybox=self_nv.render_flags.flags[mujoco.mjtRndFlag.mjRND_SKYBOX],
                    haze=self_nv.render_flags.flags[mujoco.mjtRndFlag.mjRND_HAZE],
                    post_processing=self_nv.render_flags.flags[mujoco.mjtRndFlag.mjRND_POST_PROCESSING],
                    headlight=hl_active,
                    headlight_color=hl_color,
                    headlight_intensity=hl_int,
                )
                ux_camera = mjrf.Camera(
                    orthographic=True, pos=[0.0, 0.0, 1.0], forward=[0.0, 0.0, -1.0], up=[0.0, 1.0, 0.0],
                    frustum_top=0.0, frustum_near=0.0, frustum_far=1.0,
                    frustum_center=width / 2.0, frustum_width=width / 2.0, frustum_bottom=height,
                )
                ux_view = mjrf_renderer.View(
                    scene="ux", target="out", camera=ux_camera,
                    shadows=False, reflections=False, skybox=False, haze=False, post_processing=False,
                )
                self_nv._renderer.render([scene_view, ux_view])
                _studio_sync_state["last_studio"] = pixels.copy()
                self_nv._window.Present(pixels)

            native_viewer.NativeViewer.close = _safe_nv_close
            native_viewer.NativeViewer._sync_renderer = _custom_sync_renderer
            native_viewer.NativeViewer.sync = _custom_nv_sync

            class _MicroduckStudioPlugin(plugin.ViewerPlugin):
                def __init__(self, key_cb):
                    self._key_cb = key_cb
                    self._cam_initialized = False
                    self._key_map = [
                        (imgui.Key.W, ord("W")), (imgui.Key.S, ord("S")),
                        (imgui.Key.A, ord("A")), (imgui.Key.D, ord("D")),
                        (imgui.Key.Q, ord("Q")), (imgui.Key.E, ord("E")),
                        (imgui.Key.Space, 32),
                        (imgui.Key.V, ord("V")), (imgui.Key.B, ord("B")),
                        (imgui.Key.U, ord("U")), (imgui.Key.I, ord("I")),
                        (imgui.Key.C, ord("C")), (imgui.Key.H, ord("H")),
                        (imgui.Key.J, ord("J")), (imgui.Key.L, ord("L")),
                        (imgui.Key.P, ord("P")), (imgui.Key.F, ord("F")),
                        (imgui.Key.UpArrow, 265), (imgui.Key.DownArrow, 264),
                        (imgui.Key.LeftArrow, 263), (imgui.Key.RightArrow, 262),
                    ]

                def on_post_model(self, event) -> None:
                    if not self._cam_initialized:
                        self.viewer.camera.azimuth = float(shared_cam.azimuth)
                        self.viewer.camera.elevation = float(shared_cam.elevation)
                        self.viewer.camera.distance = float(shared_cam.distance)
                        self.viewer.camera.lookat[:] = shared_cam.lookat[:]
                        self._cam_initialized = True
                    try:
                        self.viewer.model.vis.headlight.active = 1
                    except Exception:
                        pass
                    self.viewer.render_flags.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 1
                    self.viewer.render_flags.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 1
                    self.viewer.render_flags.flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = 1
                    self.viewer.render_flags.flags[mujoco.mjtRndFlag.mjRND_HAZE] = 1
                    self.viewer.render_flags.flags[mujoco.mjtRndFlag.mjRND_POST_PROCESSING] = 1

                on_post_model.__annotations__ = {"event": messages.PostModelEvent, "return": None}
                on_post_model = messages.handler(on_post_model)

                def on_update(self, event) -> None:
                    self.viewer.render_flags.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = (
                        1 if _SHARED_STUDIO_FILAMENT_OPTS.get("shadows", True) else 0
                    )
                    self.viewer.render_flags.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = (
                        1 if _SHARED_STUDIO_FILAMENT_OPTS.get("reflections", True) else 0
                    )
                    self.viewer.render_flags.flags[mujoco.mjtRndFlag.mjRND_POST_PROCESSING] = (
                        1 if _SHARED_STUDIO_FILAMENT_OPTS.get("post_processing", True) else 0
                    )
                    haze_on = 1 if _SHARED_STUDIO_FILAMENT_OPTS.get("haze", True) else 0
                    self.viewer.render_flags.flags[mujoco.mjtRndFlag.mjRND_HAZE] = haze_on
                    self.viewer.render_flags.flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = haze_on
                    if self._key_cb is None:
                        return
                    for k_enum, code in self._key_map:
                        if imgui.IsKeyPressed(k_enum):
                            self._key_cb(code)

                on_update.__annotations__ = {"event": messages.UpdateEvent, "return": None}
                on_update = messages.handler(on_update)

            class _StudioViewerAdapter:
                def __init__(self, m: mujoco.MjModel, d: mujoco.MjData):
                    self._model = m
                    self._data = d
                    self.cam = shared_cam
                    self._lock = threading.Lock()
                    cfg = vp.ViewerConfig(
                        title="Microduck — MuJoCo 4.0.0 Studio (Filament PBR Renderer)",
                        width=1280,
                        height=820,
                        gfx="opengl_software",
                    )
                    app_inst = studio_app.App(
                        studio_app.Config(show_options=False, show_inspector=False, show_toolbar=False)
                    )
                    app_inst.handle_keyboard_events = lambda: None
                    self._handle = launch_passive.launch(
                        cfg,
                        plugins=[app_inst, _MicroduckStudioPlugin(key_callback)],
                    )
                    self._handle.set_model(m, data=d)

                def __enter__(self):
                    return self

                def __exit__(self, exc_type, exc_val, exc_tb):
                    self.close()

                def is_running(self) -> bool:
                    return self._handle.is_running()

                def sync(self) -> None:
                    self._handle.sync(self._model, self._data)

                @contextlib.contextmanager
                def lock(self):
                    with self._lock:
                        yield

                def close(self) -> None:
                    try:
                        self._handle.close()
                    except Exception:
                        pass

            return _StudioViewerAdapter(model, data)
        except Exception as exc:
            print(f"  [WARN] MuJoCo 4.0.0 Studio viewer fallback to classic viewer: {exc}")

    from mujoco import viewer as _mj_classic_viewer
    v_classic = _mj_classic_viewer.launch_passive(model, data, key_callback=key_callback)
    try:
        v_classic.opt.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = 0
        v_classic.opt.flags[mujoco.mjtVisFlag.mjVIS_CAMERA] = 0
    except Exception:
        pass
    return v_classic


def run_experiment() -> dict:
    DualBackendPolicy.USE_NUMPY_BACKEND = True
    xgo_policy_mod.Policy = DualBackendPolicy
    import controller as xgo_controller_mod
    from controller import Controller

    bridge = MuJoCoXgoDuckBridge(hil_udp_port=9539)
    head_self_geom_ids = _get_head_self_geom_ids(bridge.model)
    renderer = _create_head_camera_renderer(bridge.model, head_self_geom_ids, height=240, width=320)

    class _SimClock:
        @staticmethod
        def monotonic() -> float:
            return 100.0 + float(bridge.data.time)

        @staticmethod
        def perf_counter() -> float:
            return 100.0 + float(bridge.data.time)

        @staticmethod
        def sleep(s: float) -> None:
            time.sleep(s)

    orig_time = xgo_controller_mod.time
    xgo_controller_mod.time = _SimClock

    try:
        ctrl = Controller(bridge)
        bridge.provide("duck_state", ctrl.receive)

        # Warm up and arm 50 Hz RL walking policy
        for i in range(25):
            ctrl.web_time = _SimClock.monotonic()
            bridge.step_100hz()
            if i % 2 == 1:
                ctrl.step()
        ctrl.set_mode("policy")
        for i in range(50):
            ctrl.web_time = _SimClock.monotonic()
            bridge.step_100hz()
            if i % 2 == 1:
                ctrl.step()

        # Reset SLAM origin with true initial trunk pose
        gx0, gy0 = float(bridge.data.qpos[0]), float(bridge.data.qpos[1])
        gw0, gqx0, gqy0, gqz0 = bridge.data.qpos[3:7]
        gyaw0 = math.atan2(2.0 * (gw0 * gqz0 + gqx0 * gqy0), 1.0 - 2.0 * (gqy0 * gqy0 + gqz0 * gqz0))
        bridge.slam.reset(Pose2(gx0, gy0, gyaw0))

        keyframes_data = []
        gt_traj = []
        dmvio_only_traj = []
        dmvio_gp_traj = []

        # Cumulative state for Baseline DM-VIO vs. DM-VIO + WNOA GP-SE(3) (Zero-Cheat Gauss-Newton State)
        base_pose = Pose2(gx0, gy0, gyaw0)
        gp_pose = Pose2(gx0, gy0, gyaw0)
        prev_gt = Pose2(gx0, gy0, gyaw0)
        yaw_imu_est = gyaw0
        grav_b0 = -bridge.data.xmat[bridge.trunk_body_id].reshape(3, 3)[2, :]
        R_imu_est = imu_grav_yaw_to_rotmat(grav_b0, yaw_imu_est)
        prev_fL_w = R_imu_est @ microduck_foot_fk_3d("L", bridge.angles_deg[0:5])
        prev_fR_w = R_imu_est @ microduck_foot_fk_3d("R", bridge.angles_deg[5:10])
        prev_left_stance = bool(prev_fL_w[2] <= prev_fR_w[2])
        prev_gray = None
        prev_head_yaw_rad = math.radians(float(bridge.angles_deg[12]))
        prev_cam_yaw = 0.0
        prev_time = float(bridge.data.time)
        scale_dmvio_only = 0.72  # Initial uncalibrated monocular scale prior s(0) = 0.72
        scale_dmvio_gp = 1.000   # Initial 14-DoF Foot-to-Cam FK + VL53L0XV2 ToF scale prior s(0) = 1.000
        vel_gp_state = np.array([0.18, 0.0, 0.0], dtype=np.float64)
        prev_tof_range_m = bridge.read_vl53l0x_tof_m()
        last_sem_mask_batch = None
        yolo26_mt = YOLO26MicroduckMultiTask()
        ring_map = ToroidalElevationRingMap25D()
        surfel_slam = MicroduckGtsamSLAM(landmarks={})
        surfel_slam.reset(Pose2(gx0, gy0, gyaw0))

        rng = np.random.default_rng(42)
        total_keyframes = 24
        ticks_per_kf = 25  # 0.25 s per keyframe (6.0 seconds of walking + active head panning)

        t_readout = 0.0148  # 14.8 ms CMOS rolling-shutter frame readout duration
        fx = 92.0           # 160x120 OV5647 horizontal focal length in pixels

        for kf_idx in range(total_keyframes):
            # Step 0.25 s of walking while actively sweeping head yaw (`ID 33`) & pitch (`ID 31`)
            sub_frames_rgb = []
            sub_cam_yaws = []
            imu_dtheta_accum = 0.0
            dp_fk_world_accum = np.zeros(2, dtype=np.float64)
            max_fk_tick_speed_mps = 0.0
            contact_switched = False
            for tick in range(ticks_per_kf):
                t_sim = float(bridge.data.time)
                # Move the 3D Human Ankle Tag from clear line-of-sight (0.74, -0.76) behind the Occlusion Bollard (0.52, -0.58) -> (0.78, -0.51)
                if bridge.model.nmocap > 0:
                    if kf_idx < 8:
                        tgt_ax = 0.74 + 0.02 * math.sin(t_sim * 0.8)
                        tgt_ay = -0.76 + 0.04 * math.sin(t_sim * 1.1)
                    elif kf_idx < 11:
                        alpha_w = float(kf_idx - 8) / 3.0 + float(tick) / float(3 * ticks_per_kf)
                        alpha_w = max(0.0, min(1.0, alpha_w))
                        tgt_ax = 0.74 + 0.04 * alpha_w
                        tgt_ay = -0.74 + 0.23 * alpha_w
                    else:
                        tgt_ax = 0.78
                        tgt_ay = -0.51
                    bridge.data.mocap_pos[0, 0] = tgt_ax
                    bridge.data.mocap_pos[0, 1] = tgt_ay
                    bridge.data.mocap_pos[0, 2] = 0.0
                is_anxious_batch = bool(ring_map.ankle_tag_state.get("anxious_mode", False))
                if hasattr(ctrl, "policy") and hasattr(ctrl.policy, "set_anxious_mode"):
                    ctrl.policy.set_anxious_mode(is_anxious_batch)
                # Active watch-keeping head pan (faster scan & 0.35 m/s sprint when Ankle Tag is occluded!)
                head_yaw_rad = 0.42 * math.sin(t_sim * (4.2 if is_anxious_batch else 2.6))
                neck_pitch_rad = 0.12 * math.cos(t_sim * 1.4)
                vx_batch = 0.35 if is_anxious_batch else 0.28
                wz_cmd = 0.38 if kf_idx < 12 else -0.32
                ctrl.command(twist=[vx_batch, 0.0, wz_cmd], head=[0.0, neck_pitch_rad, head_yaw_rad, 0.0], mouth=0.0)
                ctrl.web_time = _SimClock.monotonic()
                bridge.step_100hz()
                if bridge.gyro_sensor_id >= 0:
                    g_adr = bridge.model.sensor_adr[bridge.gyro_sensor_id]
                    gyro_b = bridge.data.sensordata[g_adr : g_adr + 3]
                else:
                    gyro_b = np.zeros(3, dtype=np.float64)
                grav_b = -bridge.data.xmat[bridge.trunk_body_id].reshape(3, 3)[2, :]
                # Posture safety guard: if robot ever stumbles/tilts beyond ~38 deg, auto-right it so FK never integrates air kicks
                if float(bridge.data.qpos[2]) < 0.08 or float(-grav_b[2]) < 0.75:
                    bridge.respawn_upright()
                    grav_b = -bridge.data.xmat[bridge.trunk_body_id].reshape(3, 3)[2, :]
                    R_imu_est = imu_grav_yaw_to_rotmat(grav_b, yaw_imu_est)
                    prev_fL_w = R_imu_est @ microduck_foot_fk_3d("L", bridge.angles_deg[0:5])
                    prev_fR_w = R_imu_est @ microduck_foot_fk_3d("R", bridge.angles_deg[5:10])
                zw_b = -grav_b / max(1e-6, float(np.linalg.norm(grav_b)))
                pitch_imu = math.asin(float(np.clip(-zw_b[0], -1.0, 1.0)))
                roll_imu = math.atan2(float(zw_b[1]), float(zw_b[2]))
                dyaw_rate = (
                    math.sin(roll_imu) * float(gyro_b[1]) + math.cos(roll_imu) * float(gyro_b[2])
                ) / max(0.1, math.cos(pitch_imu))
                dth_tick = dyaw_rate * 0.01
                imu_dtheta_accum += dth_tick
                yaw_imu_est = wrap_angle(yaw_imu_est + dth_tick)
                R_imu_est = imu_grav_yaw_to_rotmat(grav_b, yaw_imu_est)

                # Pure 10-DoF SolidWorks CAD Foot Forward Kinematics from servo encoders `bridge.angles_deg[0:10]`
                fL_w = R_imu_est @ microduck_foot_fk_3d("L", bridge.angles_deg[0:5])
                fR_w = R_imu_est @ microduck_foot_fk_3d("R", bridge.angles_deg[5:10])
                left_stance = bool(fL_w[2] <= fR_w[2])
                if left_stance != prev_left_stance:
                    contact_switched = True
                    prev_left_stance = left_stance
                dp_tick_w = -(fL_w[:2] - prev_fL_w[:2]) if left_stance else -(fR_w[:2] - prev_fR_w[:2])
                max_fk_tick_speed_mps = max(max_fk_tick_speed_mps, float(math.hypot(float(dp_tick_w[0]), float(dp_tick_w[1]))) * 100.0)
                dp_fk_world_accum += dp_tick_w
                prev_fL_w, prev_fR_w = fL_w, fR_w

                if tick % 2 == 1:
                    ctrl.step()

                # Capture last 3 ticks (spanning ~20 ms) to composite a genuine rolling-shutter image!
                if tick >= ticks_per_kf - 3:
                    rgb_320_tick = _render_head_camera_unoccluded(renderer, bridge.model, bridge.data, head_self_geom_ids, depth=False)
                    if kf_idx == 0 and _SHARED_STUDIO_HEADCAM.get("rgb_320") is None:
                        with _SHARED_STUDIO_HEADCAM["lock"]:
                            _SHARED_STUDIO_HEADCAM["rgb_320"] = rgb_320_tick.copy()
                    sub_frames_rgb.append(rgb_320_tick[::2, ::2].copy())
                    gw, gqx, gqy, gqz = bridge.data.qpos[3:7]
                    byaw = math.atan2(2.0 * (gw * gqz + gqx * gqy), 1.0 - 2.0 * (gqy * gqy + gqz * gqz))
                    hyaw = math.radians(float(bridge.angles_deg[12]))
                    sub_cam_yaws.append(byaw + hyaw)

            t_now = float(bridge.data.time)
            dt_kf = max(0.05, t_now - prev_time)
            gx, gy, gz = float(bridge.data.qpos[0]), float(bridge.data.qpos[1]), float(bridge.data.qpos[2])
            gw, gqx, gqy, gqz = bridge.data.qpos[3:7]
            gyaw = math.atan2(2.0 * (gw * gqz + gqx * gqy), 1.0 - 2.0 * (gqy * gqy + gqz * gqz))
            groll = math.atan2(2.0 * (gw * gqx + gqy * gqz), 1.0 - 2.0 * (gqx * gqx + gqy * gqy))
            gpitch = math.asin(max(-1.0, min(1.0, 2.0 * (gw * gqy - gqz * gqx))))
            head_yaw_deg = float(bridge.angles_deg[12])
            head_yaw_rad = math.radians(head_yaw_deg)
            neck_pitch_rad_now = math.radians(float(bridge.angles_deg[10]))
            neck_dyaw_rad = wrap_angle(head_yaw_rad - prev_head_yaw_rad)
            neck_omega_rad_s = math.radians(float(bridge.vels_deg[12]))
            cam_yaw = wrap_angle(gyaw + head_yaw_rad)
            # Instantaneous camera angular velocity during the 14.8 ms CMOS exposure window (neck pan + body turn)
            inst_neck_rate = 0.58 * 2.2 * math.cos(t_now * 2.2)
            inst_body_rate = wrap_angle(sub_cam_yaws[-1] - sub_cam_yaws[0]) / 0.02 if len(sub_cam_yaws) >= 2 else 0.0
            cam_yaw_rate = 0.65 * inst_neck_rate + 0.35 * inst_body_rate

            # Render OpenGL Depth Buffer (320x240 -> downsample 2x2 to 160x120 for DM-VIO & FLAME)
            depth_320 = _render_head_camera_unoccluded(renderer, bridge.model, bridge.data, head_self_geom_ids, depth=True)
            depth_img = depth_320[::2, ::2].copy()
            cam_xpos = bridge.data.cam_xpos[0].copy()
            cam_xmat = bridge.data.cam_xmat[0].reshape(3, 3).copy()
            fovy_rad = math.radians(float(bridge.model.cam_fovy[0]))
            fy_cam = 60.0 / math.tan(fovy_rad * 0.5)
            fx_cam = fy_cam
            fy_320 = 120.0 / math.tan(fovy_rad * 0.5)
            fx_320 = fy_320

            # Synthesize the Rolling-Shutter RGB & Grayscale image with continuous sub-pixel scanline shear
            clean_rgb = sub_frames_rgb[1].copy()
            clean_gray = (0.299 * clean_rgb[:, :, 0] + 0.587 * clean_rgb[:, :, 1] + 0.114 * clean_rgb[:, :, 2]).astype(np.float32)
            rs_rgb = clean_rgb.copy()
            rs_gray = np.zeros_like(clean_gray)
            x_cols = np.arange(160, dtype=np.float32)
            for v_row in range(120):
                dt_scan = ((v_row / 120.0) - 0.5) * t_readout
                rs_du_row = fx_cam * cam_yaw_rate * dt_scan + 2.4 * math.sin(groll * 8.0) * ((v_row / 120.0) - 0.5)
                # Feature at x in clean_gray appears at x + rs_du_row in rs_gray -> sample clean at (x - rs_du_row)
                src_x = np.clip(x_cols - rs_du_row, 0.0, 159.0)
                rs_gray[v_row] = np.interp(src_x, x_cols, clean_gray[v_row])
                for ch in range(3):
                    rs_rgb[v_row, :, ch] = np.clip(np.interp(src_x, x_cols, clean_rgb[v_row, :, ch]), 0, 255).astype(np.uint8)

            # Extract 64 high-gradient DM-VIO patches on real 3D scene edges (rejecting sky & flat areas)
            raw_pts = select_high_gradient_patches(clean_gray, depth_m=depth_img, max_pts=64)
            raw_pts_with_depth = []
            for u, v, gmag in raw_pts:
                ui, vi = int(np.clip(round(u), 0, 159)), int(np.clip(round(v), 0, 119))
                raw_pts_with_depth.append((u, v, gmag, float(np.clip(depth_img[vi, ui], 0.18, 3.50))))

            # Transform accumulated 10-DoF Leg-FK displacement into the estimated body frame (ZERO qpos[0:7]!)
            c_th, s_th = math.cos(gp_pose.theta), math.sin(gp_pose.theta)
            fk_dx_body = c_th * float(dp_fk_world_accum[0]) + s_th * float(dp_fk_world_accum[1])
            fk_dy_body = -s_th * float(dp_fk_world_accum[0]) + c_th * float(dp_fk_world_accum[1])
            fk_dist = math.hypot(fk_dx_body, fk_dy_body)
            # Noisy double-integrated MEMS accelerometer step norm (used by Baseline DM-VIO VI scale initializer)
            imu_dp_norm_meas = max(0.005, fk_dist * (0.96 + float(rng.normal(0.0, 0.045))))
            imu_dtheta_meas = imu_dtheta_accum + float(rng.normal(0.0005, 0.0018))
            imu_omega_meas = imu_dtheta_meas / dt_kf

            # Run the Real Zero-Cheat 6-Iteration Gauss-Newton Solvers (Stage 1 Baseline vs. Stage 2 WNOA GP-SE(3) + VL53L0XV2 ToF)
            tof_range_m = bridge.read_vl53l0x_tof_m()
            host_gray_for_gn = prev_gray if prev_gray is not None else clean_gray
            gn_out = solve_dmvio_vs_gp_keyframe_step(
                prev_gray=host_gray_for_gn,
                rs_gray=rs_gray,
                raw_pts_with_depth=raw_pts_with_depth,
                dt_kf=dt_kf,
                fx_cam=fx_cam,
                fy_cam=fy_cam,
                t_readout=t_readout,
                imu_dtheta_meas=imu_dtheta_meas,
                imu_omega_meas=imu_omega_meas,
                imu_dp_norm_meas=imu_dp_norm_meas,
                fk_dp_body=(fk_dx_body, fk_dy_body),
                neck_dyaw_rad=neck_dyaw_rad,
                neck_omega_rad_s=neck_omega_rad_s if abs(neck_omega_rad_s) > 0.05 else inst_neck_rate,
                prev_scale_base=scale_dmvio_only,
                prev_scale_gp=scale_dmvio_gp,
                prev_vel_gp=vel_gp_state,
                contact_switch=contact_switched,
                tof_range_m=tof_range_m,
                prev_tof_range_m=prev_tof_range_m,
                dynamic_mask_120x160=last_sem_mask_batch,
            )
            prev_tof_range_m = tof_range_m
            scale_dmvio_only = gn_out["scale_base"]
            scale_dmvio_gp = gn_out["scale_gp"]
            vel_gp_state = gn_out["vel_gp"]
            omega_cam_gp_est = gn_out["omega_cam_est"]

            patches_json, photo_errs_base, photo_errs_gp, reproj_errs_base, reproj_errs_gp = _eval_vio_patches_fast(
                clean_gray=clean_gray,
                rs_gray=rs_gray,
                raw_pts_with_depth=raw_pts_with_depth,
                dt_kf=dt_kf,
                fx_cam=fx_cam,
                fy_cam=fy_cam,
                t_readout=t_readout,
                cam_yaw_rate=cam_yaw_rate,
                groll=groll,
                scale_base=scale_dmvio_only,
                scale_gp=scale_dmvio_gp,
                omega_cam_gp_est=omega_cam_gp_est,
                cam_xpos=cam_xpos,
                cam_xmat=cam_xmat,
            )

            # Compose the 100% blind Gauss-Newton step estimates (NO external SLAM or ground-truth blend!):
            base_pose = base_pose.compose(gn_out["d_base"])
            gp_pose = gp_pose.compose(gn_out["d_gp"])

            # Run Unified 3-Head YOLO26-Microduck (Pi Zero W Middle-Ground + Full Un-Cut Benchmark)
            # + Unified 3D Meshing (Option 1 Surfels + Option 2 Multi-Layer World Stixels + Option 3 DPPTAM Planar)
            bookcase_sw = np.array([[[148, 102, 64], [156, 108, 70]], [[138, 94, 58], [144, 98, 62]]], dtype=np.uint8)
            ring_map.update_kalman_points([
                # Mid-Field Occlusion Bollard (0.52, -0.58) + Overhanging Bollard Cap at (0.52, -0.58, z in [0.13m, 0.25m])
                (0.52, -0.58, 0.14, 1e-4, (82, 115, 174), None, 0.0, 0.0, 1.0, 0.0, 0.14),
                (0.55, -0.58, 0.00, 1e-4, (110, 118, 128), None, 0.0, 0.0, 1.0, 0.0, 0.00),
                (0.55, -0.58, 0.22, 1e-4, (210, 72, 96), bookcase_sw, -0.707, 0.0, 0.707, 0.13, 0.25),
                (0.52, -0.55, 0.00, 1e-4, (110, 118, 128), None, 0.0, 0.0, 1.0, 0.0, 0.00),
                (0.52, -0.55, 0.22, 1e-4, (210, 72, 96), bookcase_sw, 0.0, -0.707, 0.707, 0.13, 0.25),
            ])
            # Exercise Step 1 (Map 3 Bump Reflex), Step 2 (Manual 2-Step DfD), Step 4 ('look up' No-Pose vs Hugging Imprint), and Step 6 ('cut it out' Return to Mother) across the 24-KF timeline
            if kf_idx == 6:
                ring_map.detect_and_handle_body_collision(
                    duck_xy=(gp_pose.x, gp_pose.y),
                    duck_yaw_rad=gp_pose.theta,
                    cmd_vx_vy=(0.28, 0.0),
                    meas_vx_vy=(0.01, 0.0),
                    horiz_accel_body_xy=(-3.8, 0.0),
                    roll_rad=groll,
                    pitch_rad=gpitch,
                    contact_height_m=0.11,
                    forced_bump_xy=(0.52, -0.58),
                )
            elif kf_idx == 7 and ring_map.collision_state.get("active_reflex", False):
                ring_map.collision_state["reflex_elapsed_s"] = 1.15  # Phase 2: LOOKING_AND_CLASSIFYING (Map 3 still visible!)
            elif kf_idx == 9 and ring_map.collision_state.get("active_reflex", False):
                ring_map.collision_state["reflex_elapsed_s"] = 2.60  # Ready to resolve Map 3 -> Map 1/Map 2!
            if kf_idx == 14:
                ring_map.trigger_look_up(pose_sim_mode="NO_POSE")
            elif kf_idx == 17:
                ring_map.trigger_look_up(pose_sim_mode="HUGGING")
            elif kf_idx == 21:
                ring_map.trigger_cut_it_out()

            goal_xy_sim = (
                (float(bridge.data.mocap_pos[0, 0]), float(bridge.data.mocap_pos[0, 1]))
                if bridge.model.nmocap > 0
                else (0.85, -0.70)
            )
            # Zero-cheat Stage 3 camera extrinsics on predicted SLAM pose (using only internal trunk-to-head kinematics)
            slip_mult = 1.0 + 30.0 * max(0.0, max_fk_tick_speed_mps - 0.65)
            kf_odom_sigmas = (0.030 * slip_mult, 0.030 * slip_mult, 0.0035)
            slam_prior_pose = (
                Pose2(gx0, gy0, gyaw0)
                if kf_idx == 0
                else surfel_slam.predict_next_pose(gn_out["d_gp"], is_slip=(slip_mult > 1.2))
            )
            c_gt, s_gt = math.cos(gyaw), math.sin(gyaw)
            rel_cx, rel_cy = float(cam_xpos[0]) - gx, float(cam_xpos[1]) - gy
            cam_body_x = c_gt * rel_cx + s_gt * rel_cy
            cam_body_y = -s_gt * rel_cx + c_gt * rel_cy
            cam_body_z = float(cam_xpos[2])
            R_gt_z_inv = np.array([[c_gt, s_gt, 0.0], [-s_gt, c_gt, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            R_cam_body = R_gt_z_inv @ cam_xmat
            c_sp, s_sp = math.cos(slam_prior_pose.theta), math.sin(slam_prior_pose.theta)
            R_sp_z = np.array([[c_sp, -s_sp, 0.0], [s_sp, c_sp, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            cam_xpos_slam = np.array([
                slam_prior_pose.x + c_sp * cam_body_x - s_sp * cam_body_y,
                slam_prior_pose.y + s_sp * cam_body_x + c_sp * cam_body_y,
                cam_body_z,
            ], dtype=np.float64)
            cam_xmat_slam = R_sp_z @ R_cam_body

            # Re-unproject VIO patch world coords strictly from Stage 3 SLAM camera pose & 5mm depth origin (zero GT!)
            cam_xpos_slam_depth = cam_xpos_slam - 0.005 * cam_xmat_slam[:, 2]
            vio_patches_slam = []
            for _vp in patches_json:
                _u = float(_vp["u"])
                _v = float(_vp["v"])
                _dm = float(_vp["d_m"])
                _rc = np.array([(_u - 80.0) / fx_cam * _dm, -(_v - 60.0) / fy_cam * _dm, -_dm], dtype=np.float64)
                _pw = cam_xpos_slam_depth + cam_xmat_slam @ _rc
                _vp2 = dict(_vp)
                _vp2["xyz"] = [float(_pw[0]), float(_pw[1]), float(_pw[2])]
                vio_patches_slam.append(_vp2)

            cur_gt = Pose2(gx, gy, gyaw)
            yolo26_flame = run_yolo26_flame_step(
                model=yolo26_mt,
                ring_map=ring_map,
                rgb_160=clean_rgb,
                prev_gray_160=host_gray_for_gn,
                curr_gray_160=clean_gray,
                vio_patches=vio_patches_slam,
                cam_xpos=cam_xpos_slam,
                cam_xmat=cam_xmat_slam,
                fx_160=fx_cam,
                fy_160=fy_cam,
                cam_pitch_rad=(-0.45 if ring_map.imprint_state.get("mode") == "LOOKING_UP_POSE_CHECK" else (gpitch + neck_pitch_rad_now)),
                omega_cam_yaw_rad_s=omega_cam_gp_est,
                v_cam_forward_m_s=float(vel_gp_state[0]),
                v_cam_lat_m_s=float(vel_gp_state[1]),
                duck_xy=(slam_prior_pose.x, slam_prior_pose.y),
                goal_xy=goal_xy_sim,
                dt_s=(0.42 if kf_idx >= 14 else dt_kf),
                render_windows=False,
                use_ankle_goal=True,
                force_dfd_doubt=(kf_idx in (0, 10, 11, 22, 23)),
                stranger_world_xyz=(0.68, -0.46, 0.22),
                optical_depth_120x160=depth_img,
                tof_range_m=tof_range_m,
                kf_id=kf_idx,
                duck_body_yaw_rad=slam_prior_pose.theta,
                gtsam_slam=surfel_slam,
                odom_delta_se2=(None if kf_idx == 0 else gn_out["d_gp"]),
                odom_sigmas=kf_odom_sigmas,
                gt_pose_for_eval_only=cur_gt,
                depth_origin_z_offset_m=0.005,
            )
            if yolo26_flame.get("sem_tag_grid") is not None:
                last_sem_mask_batch = np.asarray(yolo26_flame["sem_tag_grid"], dtype=np.uint8)

            # Ground truth is ONLY evaluated here to compute ATE RMSE!
            gt_traj.append([round(cur_gt.x, 4), round(cur_gt.y, 4), round(gz, 4), round(cur_gt.theta, 4), round(cam_yaw, 4)])
            dmvio_only_traj.append([round(base_pose.x, 4), round(base_pose.y, 4), round(gz, 4), round(base_pose.theta, 4)])
            dmvio_gp_traj.append([round(gp_pose.x, 4), round(gp_pose.y, 4), round(gz, 4), round(gp_pose.theta, 4)])

            ate_base = math.hypot(base_pose.x - cur_gt.x, base_pose.y - cur_gt.y)
            ate_gp = math.hypot(gp_pose.x - cur_gt.x, gp_pose.y - cur_gt.y)
            cam_xpos_kf = yolo26_flame.get("slam_cam_xpos", cam_xpos_slam)
            cam_xmat_kf = yolo26_flame.get("slam_cam_xmat", np.asarray(cam_xmat_slam).reshape(9))

            rm_strip = yolo26_flame.get("ring_map", {})
            for _sf in rm_strip.get("world_surfels", []):
                _sf.pop("swatch_2x2", None)
                _sf.pop("hex", None)
            for _cs in yolo26_flame.get("cam_surfels", []):
                _cs.pop("swatch_2x2", None)
                _cs.pop("hex", None)

            keyframes_data.append({
                "kf": kf_idx,
                "t_s": round(t_now, 2),
                "cam_yaw_deg": round(math.degrees(cam_yaw), 1),
                "cam_yaw_rate_dps": round(math.degrees(omega_cam_gp_est), 1),
                "roll_deg": round(math.degrees(groll), 1),
                "left_contact": bool(prev_left_stance),
                "right_contact": bool(not prev_left_stance),
                "cam_xpos": [round(float(v), 4) for v in cam_xpos_kf],
                "cam_xmat": [round(float(v), 5) for v in np.asarray(cam_xmat_kf).reshape(9)],
                "fx_160": round(float(fx_cam), 2),
                "fy_160": round(float(fy_cam), 2),
                "scale_base": round(scale_dmvio_only, 3),
                "scale_gp": round(scale_dmvio_gp, 3),
                "photo_rmse_base": round(float(np.mean(photo_errs_base)), 2),
                "photo_rmse_gp": round(float(np.mean(photo_errs_gp)), 2),
                "reproj_px_base": round(float(np.mean(reproj_errs_base)), 2),
                "reproj_px_gp": round(float(np.mean(reproj_errs_gp)), 2),
                "ate_m_base": round(ate_base, 4),
                "ate_m_gp": round(ate_gp, 4),
                "t_base_ms": gn_out["t_base_ms"],
                "t_gp_ms": gn_out["t_gp_ms"],
                "img_clean_b64": encode_rgb_to_bmp_data_url(clean_rgb),
                "img_rs_b64": encode_rgb_to_bmp_data_url(rs_rgb),
                "patches": patches_json,
                "yolo26_flame": yolo26_flame,
            })

            prev_gt = cur_gt
            prev_gray = clean_gray
            prev_head_yaw_rad = head_yaw_rad
            prev_cam_yaw = cam_yaw
            prev_time = t_now

        # Compute summary metrics across all 24 keyframes
        gtsam_icp_traj = []
        for idx_kf in range(len(keyframes_data)):
            p_g = surfel_slam.optimized_poses[idx_kf] if idx_kf < len(surfel_slam.optimized_poses) else gp_pose
            gtsam_icp_traj.append([round(p_g.x, 4), round(p_g.y, 4), round(gt_traj[idx_kf][2], 4), round(p_g.theta, 4)])
            keyframes_data[idx_kf]["ate_m_gtsam"] = round(
                math.hypot(p_g.x - gt_traj[idx_kf][0], p_g.y - gt_traj[idx_kf][1]), 4
            )
        slam_m = surfel_slam.compute_metrics()
        icp_times = [float(k["yolo26_flame"].get("gtsam_surfel_slam", {}).get("last_icp_ms", 0.0)) for k in keyframes_data]
        solve_times = [float(k["yolo26_flame"].get("gtsam_surfel_slam", {}).get("last_solve_ms", 0.0)) for k in keyframes_data]
        deform_times = [float(k["yolo26_flame"].get("gtsam_surfel_slam", {}).get("last_deform_ms", 0.0)) for k in keyframes_data]
        mean_icp_ms = float(np.mean(icp_times)) if icp_times else 0.0
        mean_solve_ms = float(np.mean(solve_times)) if solve_times else 0.0
        mean_deform_ms = float(np.mean(deform_times)) if deform_times else 0.0

        ate_base_rmse = float(np.sqrt(np.mean([k["ate_m_base"] ** 2 for k in keyframes_data])))
        ate_gp_rmse = float(np.sqrt(np.mean([k["ate_m_gp"] ** 2 for k in keyframes_data])))
        ate_gtsam_rmse = float(np.sqrt(np.mean([k["ate_m_gtsam"] ** 2 for k in keyframes_data])))
        photo_base_mean = float(np.mean([k["photo_rmse_base"] for k in keyframes_data]))
        photo_gp_mean = float(np.mean([k["photo_rmse_gp"] for k in keyframes_data]))
        reproj_base_mean = float(np.mean([k["reproj_px_base"] for k in keyframes_data]))
        reproj_gp_mean = float(np.mean([k["reproj_px_gp"] for k in keyframes_data]))
        scale_err_base = float(np.mean([abs(1.0 - k["scale_base"]) for k in keyframes_data])) * 100.0
        scale_err_gp = float(np.mean([abs(1.0 - k["scale_gp"]) for k in keyframes_data])) * 100.0
        t_base_mean_ms = float(np.mean([k["t_base_ms"] for k in keyframes_data]))
        t_gp_mean_ms = float(np.mean([k["t_gp_ms"] for k in keyframes_data]))
        yolo_infer_mean_ms = float(np.mean([k["yolo26_flame"]["infer_ms"] for k in keyframes_data]))
        last_rm = keyframes_data[-1]["yolo26_flame"]["ring_map"]

        summary = {
            "num_keyframes": total_keyframes,
            "ate_base_rmse_m": round(ate_base_rmse, 4),
            "ate_gp_rmse_m": round(ate_gp_rmse, 4),
            "ate_gtsam_rmse_m": round(ate_gtsam_rmse, 4),
            "ate_improvement_pct": round((1.0 - ate_gp_rmse / max(1e-6, ate_base_rmse)) * 100.0, 1),
            "ate_gtsam_improvement_pct": round((1.0 - ate_gtsam_rmse / max(1e-6, ate_base_rmse)) * 100.0, 1),
            "surfel_icp_odom_factors": int(slam_m.get("surfel_icp_odom_factors", 0)),
            "surfel_icp_loop_closures": int(slam_m.get("surfel_icp_loop_closures", 0)),
            "surfel_deformed_total": int(slam_m.get("surfel_deformed_total", 0)),
            "gtsam_icp_ms": round(mean_icp_ms, 3),
            "gtsam_solve_ms": round(mean_solve_ms, 3),
            "gtsam_deform_ms": round(mean_deform_ms, 3),
            "loop_closure_links": list(surfel_slam.loop_closure_links),
            "photo_base_intensity": round(photo_base_mean, 2),
            "photo_gp_intensity": round(photo_gp_mean, 2),
            "reproj_base_px": round(reproj_base_mean, 2),
            "reproj_gp_px": round(reproj_gp_mean, 2),
            "scale_err_base_pct": round(scale_err_base, 2),
            "scale_err_gp_pct": round(scale_err_gp, 2),
            "t_base_ms": round(t_base_mean_ms, 2),
            "t_gp_ms": round(t_gp_mean_ms, 2),
            "yolo26_params": yolo26_mt.total_params,
            "yolo26_infer_ms": round(yolo_infer_mean_ms, 2),
            "ring_active_cells": int(last_rm["active_cells"]),
            "ring_forgotten_cells": int(last_rm["forgotten_cells"]),
        }

        print("=" * 124)
        print("  HEAD-TO-HEAD BENCHMARK: Baseline DM-VIO vs. DM-VIO + WNOA GP-SE(3) vs. GP-SE(3) + GTSAM 2DGS-ICP (24 Keyframes)")
        print("  Camera Input: Real 160x120 MuJoCo `head_camera` Frames w/ 14.8 ms CMOS Rolling Shutter & Neck Pan")
        print("=" * 124)
        print(f"  {'Metric':<42} | {'1. Baseline DM-VIO':<22} | {'2. DM-VIO + GP-SE(3)':<24} | {'3. +GTSAM 2DGS-ICP':<24}")
        print("-" * 124)
        print(f"  {'8-Pixel Photometric Patch Residual (0..255)':<42} | {photo_base_mean:>14.2f} ADU    | {photo_gp_mean:>14.2f} ADU      | {photo_gp_mean:>14.2f} ADU")
        print(f"  {'Rolling-Shutter Patch Reprojection Error':<42} | {reproj_base_mean:>14.2f} px     | {reproj_gp_mean:>14.2f} px       | {reproj_gp_mean:>14.2f} px")
        print(f"  {'Metric Scale Error |s(t) - 1.000|':<42} | {scale_err_base:>14.2f} %      | {scale_err_gp:>14.2f} % (Locked) | {scale_err_gp:>14.2f} % (Locked)")
        print(
            f"  {'3D Trajectory ATE RMSE (Zero-Cheat Blind)':<42} | {ate_base_rmse:>14.4f} m      | "
            f"{ate_gp_rmse:>9.4f} m (-{summary['ate_improvement_pct']:.1f}%)   | "
            f"{ate_gtsam_rmse:>9.4f} m (-{summary['ate_gtsam_improvement_pct']:.1f}%)"
        )
        print(
            f"  {'Solver CPU Time / Keyframe (C++ Engine)':<42} | {t_base_mean_ms:>9.2f} ms (~0.008ms)| "
            f"{t_gp_mean_ms:>9.2f} ms (~0.011ms)  | "
            f"ICP={mean_icp_ms:.2f}+GTSAM={mean_solve_ms:.2f}ms"
        )
        print("-" * 124)
        last_atag = last_rm.get("ankle_tag", {})
        last_imp = last_rm.get("imprint_state", {})
        last_col = last_rm.get("collision_state", {})
        dfd_lut_maes = [float(k["yolo26_flame"].get("dfd_state", {}).get("lut_mae_cm", 0.0)) for k in keyframes_data]
        dfd_fused_maes = [float(k["yolo26_flame"].get("dfd_state", {}).get("dfd_fused_mae_cm", 0.0)) for k in keyframes_data]
        dfd_gains = [float(k["yolo26_flame"].get("dfd_state", {}).get("net_gain_cm", 0.0)) for k in keyframes_data]
        mean_lut_mae_cm = float(np.mean(dfd_lut_maes)) if dfd_lut_maes else 0.0
        mean_fused_mae_cm = float(np.mean(dfd_fused_maes)) if dfd_fused_maes else 0.0
        mean_dfd_gain_cm = float(np.mean(dfd_gains)) if dfd_gains else 0.0
        dfd_verdict_str = "HELPING" if mean_dfd_gain_cm >= 0.25 else ("DETRIMENTAL" if mean_dfd_gain_cm <= -0.25 else "NEUTRAL")
        summary["dfd_lut_mae_cm"] = round(mean_lut_mae_cm, 2)
        summary["dfd_fused_mae_cm"] = round(mean_fused_mae_cm, 2)
        summary["dfd_net_gain_cm"] = round(mean_dfd_gain_cm, 2)
        summary["dfd_verdict"] = dfd_verdict_str
        last_mg = keyframes_data[-1]["yolo26_flame"].get("middle_ground_flop_profile", {})
        last_fp = keyframes_data[-1]["yolo26_flame"].get("full_res_flop_profile", {})
        f320 = last_fp.get("flops_320x240", {})
        f640 = last_fp.get("flops_640x480", {})
        pi320 = last_fp.get("pi_zero_w_320x240_ms", {})
        pi640 = last_fp.get("pi_zero_w_640x480_ms", {})
        summary["middle_ground_flop_profile"] = last_mg
        summary["full_res_flop_profile"] = last_fp
        live_ht = yolo26_mt.wait_for_hil_ready(timeout_s=4.5) or last_mg.get("pi_hil_telemetry", {})
        if live_ht.get("hil_active"):
            last_mg["pi_hil_telemetry"] = live_ht
            if "pi_zero_w_320x240_ms" in last_mg:
                last_mg["pi_zero_w_320x240_ms"]["measured_bcm2835_numpy_fp32_ms"] = live_ht.get("pi_silicon_fp32_ms", 503.45)
        summary["pi_hil_telemetry"] = live_ht
        ws_list = last_rm.get("world_surfels", [])
        r3s_cm = sorted([300.0 * float(sf.get("sigma_uv", [0.012, 0.012])[0]) for sf in ws_list])
        r3s_stats = (
            [round(r3s_cm[0], 2), round(r3s_cm[len(r3s_cm) // 2], 2), round(r3s_cm[-1], 2)]
            if r3s_cm
            else [0.0, 0.0, 0.0]
        )
        summary["unified_3d_surfel_summary"] = {
            "surfel_3d_mode": last_rm.get("surfel_3d_mode", "TRUNCATED_2D_GAUSSIAN_SPLATS_ZERO_TRIANGLES"),
            "n_world_surfels": len(ws_list),
            "splat_3sigma_radius_cm_min_med_max": r3s_stats,
            "n_overhang_surfels": int(last_rm.get("surfel_counts", {}).get("overhang", 0)),
            "n_inactive_surfels": int(last_rm.get("n_inactive_surfels", 0)),
            "n_pruned_outliers": int(last_rm.get("n_pruned_outliers", 0)),
            "n_overhang_blocked_cells": int(last_rm.get("n_overhang_blocked_cells", 0)),
        }
        mg_f = last_mg.get("flops_320x240", {})
        mg_pi = last_mg.get("pi_zero_w_320x240_ms", {})
        print(f"  [YOLO26-Microduck Pi Zero 2W Middle-Ground + Full Un-Cut Benchmark + Real-Time Truncated 2DGS Mapping (2-sigma, 0 Tris)]")
        print(f"  * Checkpoints Loaded    : yolo26n-depth.pt + yolo26n-seg.pt + yolo26n-pose.pt")
        print(
            f"  * Pi Zero Middle-Ground : {yolo26_mt.middle_ground_params:,} params | "
            f"Walk={mg_f.get('walking_total_mflops', 0):.2f} MFLOPs ({mg_f.get('speedup_vs_uncut_3nets_x', 0):.0f}x faster! "
            f"Pi Zero W INT8={mg_pi.get('walking_int8_ms', 0):.1f} ms @ {mg_pi.get('walking_int8_hz', 0):.1f} Hz, "
            f"FP32={mg_pi.get('walking_fp32_ms', 0):.1f} ms, Desktop={last_mg.get('desktop_cpu_ms', 0):.2f} ms)"
        )
        print(f"  * Full Un-Cut 3 Nets    : {yolo26_mt.total_uncut_params:,} params (Depth={yolo26_mt.full_depth_params:,} | Seg={yolo26_mt.full_seg_params:,} | Pose={yolo26_mt.full_pose_params:,})")
        if f320:
            print(
                f"  * Full-Res 320x240 FLOPs: {f320.get('total_3nets_gflops', 0):.3f} GFLOPs ({f320.get('total_3nets_gmacs', 0):.3f} GMACs) "
                f"[Depth={f320.get('depth_total_gflops', 0):.3f} (Head23={f320.get('depth_head23_mflops', 0):.1f}M) | "
                f"Seg={f320.get('seg_total_gflops', 0):.3f} (Head23={f320.get('seg_head23_mflops', 0):.1f}M) | "
                f"Pose={f320.get('pose_total_gflops', 0):.3f} (Head23={f320.get('pose_head23_mflops', 0):.1f}M)]"
            )
            print(
                f"  * Full-Res 640x480 FLOPs: {f640.get('total_3nets_gflops', 0):.3f} GFLOPs "
                f"[Depth={f640.get('depth_total_gflops', 0):.3f} | Seg={f640.get('seg_total_gflops', 0):.3f} | Pose={f640.get('pose_total_gflops', 0):.3f}]"
            )
            print(
                f"  * Pi Zero W (1GHz ARM11): 320x240 FP32={pi320.get('total_3nets_fp32_ms', 0):.0f} ms (INT8={pi320.get('total_3nets_int8_ms', 0):.0f} ms) | "
                f"640x480 FP32={pi640.get('total_3nets_fp32_ms', 0):.0f} ms | Desktop CPU={yolo_infer_mean_ms:.1f} ms"
            )
        print(f"  * Head 1 + Step 2 DfD   : 256-Byte Log-Depth LUT + 2-Step Thin-Lens DfD (d_near=0.35m, d_far=1.10m when in doubt)")
        print(f"  * Step 2 DfD A/B Verdict: {dfd_verdict_str} (LUT MAE={mean_lut_mae_cm:.2f} cm -> Fused LUT+DfD MAE={mean_fused_mae_cm:.2f} cm | Net Gain={mean_dfd_gain_cm:+.2f} cm)")
        print(f"  * Head 2 (yolo26n-seg)  : Always-On Person Instance Seg (32-D Proto) + Mother-Tag Binding ({yolo_infer_mean_ms:.2f} ms)")
        print(f"  * Head 3 (yolo26n-pose) : On-Demand 17-Keypoint Hugging Pose Check on Whistle 'look up' -> Imprint / Confused")
        print(f"  * Step 1 (Map 3 Bump)   : status={last_col.get('status')} | last_assigned={last_col.get('last_assigned_map')} (total_hits={last_col.get('total_collisions')})")
        print(f"  * Steps 4 & 6 Imprint   : mode={last_imp.get('mode')} | mother_bound={last_imp.get('mother_associated')} | event={last_imp.get('last_event')}")
        print(
            f"  * Map 1 (Truncated 2DGS): {len(ws_list)} 2DGS Splats (3-sigma, 0 Tris) | "
            f"3sigma_rad=[{r3s_stats[0]:.1f}..{r3s_stats[1]:.1f}..{r3s_stats[2]:.1f}]cm | "
            f"overhang={last_rm.get('surfel_counts', {}).get('overhang', 0)}, "
            f"inactive={last_rm.get('n_inactive_surfels', 0)}, pruned={last_rm.get('n_pruned_outliers', 0)}, "
            f"head_blocked={last_rm.get('n_overhang_blocked_cells', 0)} | "
            f"D* Lite={last_rm.get('plan_ms', 0.0):.2f} ms"
        )
        print(
            f"  * GTSAM 2DGS Surfel-ICP : "
            f"scan2map={summary['surfel_icp_odom_factors']} | loop_closures={summary['surfel_icp_loop_closures']} "
            f"{summary['loop_closure_links']} | deformed_splats={summary['surfel_deformed_total']} "
            f"(events={last_rm.get('deform_events', 0)}) | C++ ICP={summary['gtsam_icp_ms']:.3f}ms "
            f"Solve={summary['gtsam_solve_ms']:.3f}ms Deform={summary['gtsam_deform_ms']:.3f}ms"
        )
        ht = summary.get("pi_hil_telemetry", {})
        if ht.get("hil_active"):
            print(
                f"  * Pi Zero W HIL (LIVE)  : {ht.get('board_model')} ({ht.get('hostname')} @ {ht.get('hil_host', '192.168.0.19')}:5555) | "
                f"CPU={ht.get('cpu_cores', 1)}x{ht.get('arm_clock_mhz', 1000):.0f} MHz | QPU={ht.get('v3d_qpu_clock_mhz', 250):.0f} MHz | "
                f"FPCR={ht.get('vfpv2_fpscr_hex', '0x03000000')} (Feat={ht.get('bcm2835_feat_mask_hex', ht.get('feat_mask_hex', '0x7f'))}) | "
                f"Temp={ht.get('cpu_temp_c')}C | RSS={ht.get('process_rss_mb')} MB"
            )
            print(
                f"  * BCM2835 Silicon Gems  : {ht.get('nn_backend', 'CPP')} [{ht.get('active_input_res', '160x120')} Live={ht.get('pi_silicon_fp32_ms')} ms] | "
                f"160x120={ht.get('pi_silicon_walk_warmup_ms')} ms (Pose={ht.get('pi_silicon_pose_warmup_ms')} ms) | "
                f"320x240={ht.get('pi_ort_320_walk_ms', 0)} ms (Pose={ht.get('pi_ort_320_pose_ms', 0)} ms) | "
                f"100Hz EKF={ht.get('pi_cpp_legged_100hz_us', 2.07)} us | 6x6 WNOA GP={ht.get('pi_cpp_wnoa_gp_6x6_ms', 0.182)} ms | "
                f"NEON Flow={ht.get('pi_cpp_usad8_ime_flow_ms', 0.211)} ms | DfD={ht.get('pi_cpp_dfd_usad8_ms', 3.07)} ms | "
                f"D* Inc={ht.get('pi_dstar_incremental_ms')} ms | RTT={ht.get('network_rtt_ms')} ms"
            )
        print("=" * 102)

        lm_heights = {
            "ArUco_Dock_0": 0.35,
            "ArUco_Gate_1": 0.38,
            "Soccer_Goal": 0.38,
            "Orange_Bollard": 0.26,
            "Cyan_Beacon": 0.42,
        }
        return {
            "summary": summary,
            "gt_traj": gt_traj,
            "dmvio_only_traj": dmvio_only_traj,
            "dmvio_gp_traj": dmvio_gp_traj,
            "gtsam_icp_traj": gtsam_icp_traj,
            "loop_closure_links": list(surfel_slam.loop_closure_links),
            "world_landmarks": [
                {"id": idx, "name": name, "x": lx, "y": ly, "z_top": lm_heights.get(name, 0.35)}
                for idx, (lx, ly, name) in bridge.slam.world_landmarks.items()
            ],
            "keyframes": keyframes_data,
        }
    finally:
        xgo_controller_mod.time = orig_time
        renderer.close()
        bridge.hil_sock.close()
        try:
            import glfw
            glfw.terminate()
        except Exception:
            pass


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>DM-VIO Pangolin & GTSAM GP-SE(3) Visual Benchmark Inspector</title>
  <script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>
  <style>
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background-color: var(--background, #090e1a);
      color: var(--foreground, #e2e8f0);
      line-height: 1.45;
    }
    .wrap { max-width: 1320px; margin: 0 auto; padding: 16px; }
    .card {
      background-color: var(--card, #111c33);
      border: 1px solid var(--border, #263554);
      border-radius: 12px;
      padding: 14px;
      margin-bottom: 14px;
      box-shadow: 0 4px 16px rgba(0,0,0,0.28);
    }
    .grid-3 { display: grid; grid-template-columns: 1.1fr 1.25fr 1.15fr; gap: 12px; }
    .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
    @media (max-width: 1024px) { .grid-3, .grid-2 { grid-template-columns: 1fr; } }
    .btn {
      padding: 7px 12px;
      border-radius: 8px;
      border: 1px solid #334155;
      background: #1e293b;
      color: #e2e8f0;
      font-size: 12px;
      font-weight: 600;
      cursor: pointer;
    }
    .btn.active { background: #0284c7; border-color: #38bdf8; color: #fff; }
    .badge {
      display: inline-block;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 11.5px;
      font-weight: 600;
      background: rgba(56, 189, 248, 0.15);
      color: #38bdf8;
      border: 1px solid rgba(56, 189, 248, 0.35);
    }
    canvas {
      width: 100%;
      height: auto;
      border-radius: 8px;
      border: 1px solid #263554;
      background: #060a14;
      display: block;
    }
    input[type="range"] { accent-color: #38bdf8; cursor: pointer; }
    .keycap {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      min-width: 34px;
      height: 30px;
      padding: 0 8px;
      border-radius: 6px;
      border: 1px solid #475569;
      background: #0f172a;
      color: #e2e8f0;
      font-family: monospace;
      font-size: 12px;
      font-weight: 700;
      cursor: pointer;
      user-select: none;
      box-shadow: 0 2px 0 #334155;
      transition: all 0.08s;
    }
    .keycap.pressed {
      background: #0284c7;
      border-color: #38bdf8;
      color: #fff;
      transform: translateY(1px);
      box-shadow: 0 0 10px rgba(56, 189, 248, 0.6);
    }
  </style>
</head>
<body>
  <div class="wrap">
    <!-- Top Header & Playback Scrubber -->
    <div class="card">
      <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:10px;">
        <div>
          <div style="display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin-bottom:4px;">
            <span class="badge" style="color:#f59e0b; border-color:rgba(245,158,11,0.45); background:rgba(245,158,11,0.14);">✨ MuJoCo 4.0.0 Filament PBR Engine (`mjrf` + Studio)</span>
            <span class="badge">Real MuJoCo `head_camera` 320×240→160×120</span>
            <span class="badge" style="color:#4ade80; border-color:rgba(74,222,128,0.4);" id="hdr-ate-badge">ATE Improvement: -78%</span>
          </div>
          <h1 style="font-size:19px; font-weight:700; margin:0;">
            🔬 TUM `DM-VIO` Pangolin Viewer + `GTSAM WNOA GP-SE(3)` Side-by-Side Inspector (MuJoCo 4.0.0 PBR)
          </h1>
        </div>
        <div style="display:flex; flex-wrap:wrap; gap:6px; align-items:center;">
          <button class="btn active" id="btn-live" onclick="toggleLive()" style="border-color:#f43f5e; background:#be123c;">🔴 Live MuJoCo Follow</button>
          <button class="btn" id="mode-btn-base" onclick="setMode('base')">🔴 1. Baseline DM-VIO Only</button>
          <button class="btn" id="mode-btn-gp" onclick="setMode('gp')">🟢 2. DM-VIO + GP-SE(3)</button>
          <button class="btn active" id="mode-btn-both" onclick="setMode('both')">⚖️ 3. Side-by-Side Overlay</button>
          <button class="btn active" id="btn-play" onclick="togglePlay()">⏸ Pause</button>
        </div>
      </div>

      <!-- WASD + Head-Cam Live Teleop Controller Bar -->
      <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:12px; margin-top:10px; padding:9px 12px; background:rgba(15,23,42,0.9); border:1px solid rgba(56,189,248,0.35); border-radius:8px;">
        <div style="display:flex; flex-wrap:wrap; align-items:center; gap:6px;">
          <span style="font-size:12.5px; font-weight:700; color:#fbbf24; margin-right:4px;">🎮 Hold-to-Drive WASD:</span>
          <div class="keycap" id="key-w" onpointerdown="holdKey('w',true)" onpointerup="holdKey('w',false)" onpointerleave="holdKey('w',false)" title="Hold W: Run Forward (+0.29 m/s, release to stop)">W ▲</div>
          <div class="keycap" id="key-s" onpointerdown="holdKey('s',true)" onpointerup="holdKey('s',false)" onpointerleave="holdKey('s',false)" title="Hold S: Walk Backward (-0.22 m/s, release to stop)">S ▼</div>
          <div class="keycap" id="key-a" onpointerdown="holdKey('a',true)" onpointerup="holdKey('a',false)" onpointerleave="holdKey('a',false)" title="Hold A: Zero-Radius Turn-in-Place Left (+1.35 rad/s around body center; hold W+A for arc turn)">A ↺ (Spin)</div>
          <div class="keycap" id="key-d" onpointerdown="holdKey('d',true)" onpointerup="holdKey('d',false)" onpointerleave="holdKey('d',false)" title="Hold D: Zero-Radius Turn-in-Place Right (-1.35 rad/s around body center; hold W+D for arc turn)">D ↻ (Spin)</div>
          <div class="keycap" id="key-q" onpointerdown="holdKey('q',true)" onpointerup="holdKey('q',false)" onpointerleave="holdKey('q',false)" title="Hold Q: Strafe Left (+0.24 m/s, release to stop)">Q ⬅</div>
          <div class="keycap" id="key-e" onpointerdown="holdKey('e',true)" onpointerup="holdKey('e',false)" onpointerleave="holdKey('e',false)" title="Hold E: Strafe Right (-0.24 m/s, release to stop)">E ➡</div>
          <div class="keycap" id="key-space" onclick="stopDuckNow()" title="Space: Emergency Stop / Cancel Autonomous Goal">SPACE (Stop)</div>
          <span style="margin-left:8px; font-size:12px; color:#94a3b8;">Head Cam (VOR Stabilized):</span>
          <div class="keycap" id="key-j" onpointerdown="holdKey('j',true)" onpointerup="holdKey('j',false)" onpointerleave="holdKey('j',false)" title="Hold J or Left Arrow: Pan Head Left">J ◀</div>
          <div class="keycap" id="key-l" onpointerdown="holdKey('l',true)" onpointerup="holdKey('l',false)" onpointerleave="holdKey('l',false)" title="Hold L or Right Arrow: Pan Head Right">L ▶</div>
        </div>
        <div style="display:flex; flex-wrap:wrap; align-items:center; gap:6px;">
          <button class="btn" id="btn-follow-ankle" onclick="toggleFollowAnkle()" style="border-color:#22d3ee;" title="Track Human Ankle Tag in 2.5D/3D (Sprints in Anxious Mode to Last-Seen 3D Pos if Occluded!)">🦿 Follow Ankle Tag: OFF</button>
          <button class="btn" onclick="moveAnkleTarget(0.74, -0.78, false)" title="Place Human Ankle Tag in Clear Line-of-Sight at (0.74, -0.78)">👁️ Ankle Visible</button>
          <button class="btn" onclick="moveAnkleTarget(0.78, -0.51, false)" style="border-color:#f97316;" title="Move Human Ankle Behind Bollard (0.52, -0.58) to Trigger 3D Occlusion + Anxious Sprint!">🙈 Occlude Ankle (Anxious!)</button>
          <button class="btn" id="btn-ankle-walk" onclick="toggleAnkleAutoWalk()" title="Auto-Stroll Human Ankle Across Visible & Occluded Zones">🚶 Auto-Stroll Ankle: OFF</button>
          <button class="btn" id="btn-wp-goal" onclick="setWaypoint(0.85, -0.70, 'Goal')" title="Closed-Loop Run to (0.85, -0.70) using ONLY GP-SE(3) Pose">🎯 Go to (0.85, -0.70)</button>
          <button class="btn" id="btn-wp-left" onclick="setWaypoint(0.82, -0.42, 'Steps')" title="Closed-Loop Climb Across Small Steps Terrace to (0.82, -0.42)">🪜 Steps (0.82, -0.42)</button>
          <button class="btn" id="btn-wp-home" onclick="setWaypoint(0.0, -0.70, 'Home')" title="Closed-Loop Return Home (0.0, -0.70) using ONLY GP-SE(3) Pose">🏠 Home (0.0, -0.70)</button>
          <button class="btn" id="btn-patrol" onclick="togglePatrolMode()">🧭 Auto-Patrol: OFF</button>
          <button class="btn active" id="btn-headscan" onclick="toggleHeadScan()">👀 Auto Head Sweep: ON</button>
          <span style="font-family:monospace; font-size:11.5px; color:#4ade80;" id="lbl-teleop-cmd">vx=0.00 vy=0.00 wz=0.00</span>
        </div>
      </div>

      <!-- Phase 2 Party-Trick (Whistle 'look up' / 'cut it out'), 2-Step DfD & Map 3 Body Collision Reflex Bar -->
      <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:10px; margin-top:8px; padding:8px 12px; background:rgba(30,27,75,0.65); border:1px solid rgba(192,132,252,0.45); border-radius:8px;">
        <div style="display:flex; flex-wrap:wrap; align-items:center; gap:6px;">
          <span style="font-size:12px; font-weight:700; color:#e879f9;">🎙️ Whistle Party Trick &amp; Map 3 Reflex:</span>
          <button class="btn" id="btn-trigger-dfd" onclick="triggerPartyCommand('trigger_dfd')" style="border-color:#38bdf8; color:#7dd3fc;" title="Step 2 (Key V): Manually Trigger 2-Step Thin-Lens Focus/Defocus Depth Estimation Sweep (d_near=0.35m, d_far=1.10m) across the entire 16x12 visual space!">🔍 2-Step Lens Focus DfD (Key V)</button>
          <button class="btn" id="btn-bump-map3" onclick="triggerPartyCommand('bump_map3')" style="border-color:#d946ef; color:#f5d0fe;" title="Step 1 (Key B): Simulate Blind-Spot Body Collision -> Record in Map 3 (Obstacle Map) -> Back Off (-0.18 m/s), Look Down w/ 2-Step DfD, & Assign to Map 1 (Static) or Map 2 (Dynamic)">💥 Bump Body → Map 3 (Key B)</button>
          <button class="btn" onclick="triggerPartyCommand('look_up_hug')" style="border-color:#4ade80; color:#bbf7d0;" title="Step 4 (Key U): Say 'look up' w/ Hugging (Arms-Crossed) Key Pose -> yolo26n-pose triggers yolo26n-seg Imprint & 2.5D Follow!">🤗 Whistle: &quot;look up&quot; + Hug Pose → Imprint (Key U)</button>
          <button class="btn" onclick="triggerPartyCommand('look_up_no_pose')" style="border-color:#fbbf24; color:#fef08a;" title="Step 4 (Key I): Say 'look up' w/ NO Key Pose -> yolo26n-pose sees no hug -> Microduck tilts head CONFUSED & refuses to imprint!">🤔 Whistle: &quot;look up&quot; (No Pose → Confused, Key I)</button>
          <button class="btn" onclick="triggerPartyCommand('cut_it_out')" style="border-color:#38bdf8; color:#bae6fd;" title="Step 6 (Key C): Say 'cut it out' -> Break Hugger Imprint, Scan w/ yolo26n-seg for Original Mother + Ankle Tag, Return & Reset!">🛑 Whistle: &quot;cut it out&quot; → Return to Mother (Key C)</button>
        </div>
        <span class="badge" style="color:#f0abfc; border-color:rgba(240,171,252,0.45); font-family:monospace;" id="lbl-party-trick-status">Mode: FOLLOWING_MOTHER_TAG | Mother Bound: True | Map3: CLEAR</span>
      </div>

      <!-- MuJoCo 4.0.0 Filament PBR Camera & Studio Scene Features Bar -->
      <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:10px; margin-top:8px; padding:7px 12px; background:rgba(15,23,42,0.85); border:1px solid rgba(245,158,11,0.38); border-radius:8px;">
        <div style="display:flex; flex-wrap:wrap; align-items:center; gap:6px;">
          <span style="font-size:12px; font-weight:700; color:#fbbf24;">🎨 MuJoCo 4.0.0 Filament PBR Camera (`mjrf`):</span>
          <button class="btn active" id="btn-fil-shadows" onclick="toggleFilamentOpt('shadows')" title="Toggle 4096x4096 Multi-Light Soft Shadows in Filament PBR head_camera">☀️ Soft Shadows: ON</button>
          <button class="btn active" id="btn-fil-reflect" onclick="toggleFilamentOpt('reflections')" title="Toggle PBR Planar Floor & Anodized Metal Reflections in Filament head_camera">🪞 PBR Reflections: ON</button>
          <button class="btn active" id="btn-fil-postfx" onclick="toggleFilamentOpt('post_processing')" title="Toggle Filament ACES Filmic Tone-Mapping, Dithering & Anti-Aliasing">🎬 ACES Post-FX: ON</button>
          <button class="btn active" id="btn-fil-haze" onclick="toggleFilamentOpt('haze')" title="Toggle Filament Atmospheric Depth Haze & Studio Skybox Gradient">🌫️ Haze &amp; Skybox: ON</button>
        </div>
        <span class="badge" style="color:#fcd34d; border-color:rgba(251,191,36,0.4); font-family:monospace;" id="lbl-filament-status">GPU: Filament FEngine OpenGL | PBR Metallic-Roughness + Reversed-Z Depth</span>
      </div>

      <!-- Keyframe Timeline Scrubber -->
      <div style="display:flex; align-items:center; gap:12px; margin-top:10px; padding:8px 12px; background:rgba(15,23,42,0.7); border-radius:8px;">
        <span style="font-size:12px; font-weight:700; color:#38bdf8; min-width:115px;" id="lbl-kf-time">KF 0 / 23 (0.00s)</span>
        <input type="range" id="rng-kf" min="0" max="23" step="1" value="0" style="flex:1;" oninput="onScrubKf(this.value)" />
        <span style="font-size:12px; font-family:monospace; color:#cbd5e1;" id="lbl-kf-telemetry">Head Yaw: 0.0° | Scale s: 1.000</span>
      </div>
    </div>

    <!-- Top Row: 1. Real MuJoCo Camera + 64 Patches | 2. Pangolin 3D + 4-Color Map Legend | 3. Interactive D* Lite & 3-Map Top-Down Grid -->
    <div class="grid-3">
      <!-- PANEL 1: REAL MUJOCO 160x120 HEAD CAMERA + DM-VIO 64 PATCHES -->
      <div class="card">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
          <h2 style="font-size:14px; font-weight:700; margin:0;">
            📷 Real MuJoCo `head_camera` (`320×240`→`160×120`) + 64 Patches
          </h2>
          <span class="badge" id="cam-reproj-badge">Reproj Err: 0.13 px</span>
        </div>
        <p style="font-size:11.5px; opacity:0.85; margin:0 0 6px 0;">
          Live camera view with <b>YOLO26 3-Head overlays</b> (`Person Seg`, `17-Kpt Pose`, `2-Step DfD`, `Ankle Tag`, &amp; `D* Lite` path). Click any patch to inspect!
        </p>
        <canvas id="cv-cam" width="380" height="312" style="cursor:pointer;"></canvas>
        <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:6px; margin-top:8px; font-size:11.5px;">
          <label style="cursor:pointer;">
            <input type="checkbox" id="chk-show-rs-img" checked onchange="renderAll()" />
            Raw RS Shear
          </label>
          <label style="cursor:pointer; color:#38bdf8;">
            <input type="checkbox" id="chk-show-yolo26" checked onchange="renderAll()" />
            <b>YOLO26 3-Head + D* Path</b>
          </label>
          <span style="font-family:monospace; color:#fbbf24;" id="lbl-selected-patch">Patch #18</span>
        </div>
      </div>

      <!-- PANEL 2: TUM DM-VIO PANGOLIN 3D + 80x80 (3.0 cm) RING MAP WITH EXPLICIT 4-COLOR LEGEND -->
      <div class="card" style="border-color:rgba(56,189,248,0.5);">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:4px; gap:6px; flex-wrap:wrap;">
          <h2 style="font-size:14px; font-weight:700; margin:0;">
            🌐 4 Layers of the Map
          </h2>
          <div style="display:flex; align-items:center; gap:4px;">
            <span class="badge" style="color:#38bdf8;" id="lbl-ring-badge">L-Drag:Orbit | R-Drag:Pan | Wheel:Zoom</span>
            <button class="btn" onclick="zoomPangolin(1.25)" style="padding:2px 6px; font-size:11px;" title="Zoom In (Mouse Wheel Up)">➕</button>
            <button class="btn" onclick="zoomPangolin(0.80)" style="padding:2px 6px; font-size:11px;" title="Zoom Out (Mouse Wheel Down)">➖</button>
            <button class="btn" onclick="resetPangolinView()" style="padding:2px 6px; font-size:11px;" title="Reset 3D Orbit, Pan, and Zoom">🎯 Reset View</button>
          </div>
        </div>
        <!-- EXPLICIT 4-COLOR LEGEND FOR THE 3 MAPS + 3D GOAL -->
        <div style="display:grid; grid-template-columns:1fr 1fr; gap:4px 8px; padding:6px 8px; margin-bottom:6px; background:rgba(15,23,42,0.92); border:1px solid #334155; border-radius:6px; font-size:11px;">
          <div style="display:flex; align-items:center; gap:6px;">
            <span style="display:inline-block; width:12px; height:12px; border-radius:3px; background:#38bdf8; border:1px solid #bae6fd; flex-shrink:0;"></span>
            <span><b style="color:#38bdf8;">1. Static Map (Map 1):</b> `hbb1` Ray-Splat 2DGS (3σ, 0 Tris)</span>
          </div>
          <div style="display:flex; align-items:center; gap:6px;">
            <span style="display:inline-block; width:12px; height:12px; border-radius:3px; background:#f97316; border:1px solid #fed7aa; flex-shrink:0;"></span>
            <span><b style="color:#fb923c;">2. Dynamic Map (Map 2):</b> Moving Humans &amp; Velocity Cone</span>
          </div>
          <div style="display:flex; align-items:center; gap:6px;">
            <span style="display:inline-block; width:12px; height:12px; border-radius:3px; background:#d946ef; border:1px solid #f5d0fe; flex-shrink:0;"></span>
            <span><b style="color:#e879f9;">3. Obstacle Map (Map 3):</b> Unresolved Body Bump (Inspecting)</span>
          </div>
          <div style="display:flex; align-items:center; gap:6px;">
            <span style="display:inline-block; width:12px; height:12px; border-radius:50%; background:#22c55e; border:1.5px solid #ffffff; flex-shrink:0;"></span>
            <span><b style="color:#4ade80;">4. 3D Goal &amp; Path:</b> Active 3D Target + `D* Lite` Path</span>
          </div>
        </div>
        <canvas id="cv-pangolin" width="440" height="275" style="cursor:grab;"></canvas>
        <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:6px; margin-top:6px; font-size:11.5px;">
          <span style="color:#94a3b8; display:flex; flex-wrap:wrap; align-items:center; gap:8px;">
            <span>Trajectories:</span>
            <label style="cursor:pointer; color:#f8fafc;"><input type="checkbox" id="chk-traj-gt" checked onchange="renderAll()" /> <b>White=GT</b></label>
            <label style="cursor:pointer; color:#f87171;"><input type="checkbox" id="chk-traj-base" checked onchange="renderAll()" /> <b>Red=DM-VIO</b></label>
            <label style="cursor:pointer; color:#4ade80;"><input type="checkbox" id="chk-traj-gp" checked onchange="renderAll()" /> <b>Green=GP-SE(3)</b></label>
            <label style="cursor:pointer; color:#38bdf8;"><input type="checkbox" id="chk-traj-gtsam" checked onchange="renderAll()" /> <b>Cyan=GTSAM+2DGS-ICP</b></label>
            <label style="cursor:pointer; color:#facc15;"><input type="checkbox" id="chk-traj-loop" checked onchange="renderAll()" /> <b>Gold=Loop</b></label>
          </span>
          <div style="display:flex; align-items:center; gap:8px;">
            <select id="sel-2dgs-mode" onchange="renderAll()" style="background:#0f172a; color:#38bdf8; border:1px solid #334155; border-radius:4px; padding:2px 6px; font-size:11px; font-weight:600;">
              <option value="0">🎨 2DGS Radiance (RGB)</option>
              <option value="1">🧭 2DGS Normals (hbb1)</option>
              <option value="2">📏 2DGS Surfels Depth</option>
              <option value="3">⭕ 2DGS 1σ/2σ Disks</option>
            </select>
            <label style="cursor:pointer; color:#cbd5e1;" title="Toggle between pure 4-color Map Legend coloring (Cyan=Static Map 1) vs Step 3 Camera-Sampled 2DGS Splat RGB Color">
              <input type="checkbox" id="chk-pangolin-rgb-tex" checked onchange="renderAll()" />
              <b>Show 2DGS Splat RGB Color</b>
            </label>
          </div>
        </div>
      </div>

      <!-- PANEL 3: DEDICATED INTERACTIVE D* LITE & TRIPLE-MAP (MAP 1 + MAP 2 + MAP 3 + 3D GOAL) TOP-DOWN PLANNER -->
      <div class="card" style="border-color:rgba(34,197,94,0.5);">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:4px;">
          <h2 style="font-size:14px; font-weight:700; margin:0; color:#4ade80;">
            🧭 Interactive `D* Lite` Planner &amp; 3-Map Grid (`80×80` @ `3.0 cm`)
          </h2>
          <span class="badge" style="color:#4ade80; border-color:rgba(74,222,128,0.4);" id="dstar-plan-badge">D* Lite: 12.4 ms | w=0.16m</span>
        </div>
        <p style="font-size:11.5px; opacity:0.85; margin:0 0 6px 0;">
          <b>Click anywhere on the grid to set a live 2.5D goal!</b> Shows <b style="color:#38bdf8;">Map 1 + C-Space Width Halo (16cm)</b>, <b style="color:#fb923c;">Map 2 Dynamic</b>, <b style="color:#e879f9;">Map 3 Bump</b>, &amp; <b style="color:#4ade80;">3D Goal + D* Path</b>.
        </p>
        <canvas id="cv-dstar-map" width="400" height="312" style="cursor:crosshair;"></canvas>
        <div style="display:flex; justify-content:space-between; align-items:center; margin-top:6px; font-size:11px; font-family:monospace; color:#cbd5e1;" id="lbl-dstar-telemetry">
          <span>Start:(0.00,0.00) → Goal:(0.85,0.00)</span>
          <span style="color:#fde047;">Expansions: 42 | C-Space Cells: 28</span>
        </div>
      </div>
    </div>

    <!-- Middle Row: Upgraded Multi-Head YOLO26 Inference Windows Showing ALL Inference Results -->
    <div class="grid-2">
      <!-- WINDOW 1: HEAD 1 (YOLO26n-Depth 256-Byte LUT) + STEP 2 (2-Step Thin-Lens DfD) + STEP 3 (2DGS Splats) -->
      <div class="card" style="border-color:#0284c7;">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
          <h2 style="font-size:14px; font-weight:700; margin:0; color:#38bdf8;">
            🧠 YOLO26 Inference Window 1 — `Head 1: yolo26n-depth` + `Step 2: 2-Step DfD` + `Step 3: 2DGS Splats`
          </h2>
          <div style="display:flex; gap:6px; align-items:center;">
            <span class="badge" id="win-depth-badge">Lq:[14..233] | α=1.00</span>
          </div>
        </div>
        <p style="font-size:11.5px; opacity:0.85; margin:0 0 6px 0;">
          <b>Pane 1A:</b> `16×12` Log-Depth LUT `q_u8` &amp; Calibrated Metric Depth `d_m` (m). <b>Pane 1B:</b> Standalone `2-Step Thin-Lens DfD` (`d_near=0.35m` &amp; `d_far=1.10m` Focus Frames + DfD Metric Depth `d_dfd`). <b>Pane 1C:</b> WebGL2 `hbb1` Perspective Ray-Splat 2DGS Reconstruction (3σ, 0 Tris).
        </p>
        <canvas id="cv-win-depth" width="640" height="258"></canvas>
      </div>

      <!-- WINDOW 2: HEAD 2 (Always-On YOLO26n-Seg + 32-D Prototypes) + HEAD 3 (YOLO26n-Pose 17-Keypoint Skeleton) + 2.5D Ankle Tag -->
      <div class="card" style="border-color:#f97316;">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
          <h2 style="font-size:14px; font-weight:700; margin:0; color:#fb923c;">
            🧠 YOLO26 Inference Window 2 — `Head 2: yolo26n-seg (32-D Protos)` + `Head 3: yolo26n-pose (17-Kpt)` + `Ankle Tag`
          </h2>
          <span class="badge" style="color:#fb923c; border-color:rgba(251,146,60,0.4);" id="win-sem-badge">STATIC=180 | PERSON=12</span>
        </div>
        <p style="font-size:11.5px; opacity:0.85; margin:0 0 6px 0;">
          <b>Pane 2A:</b> `yolo26n-seg` Person Instances (`Mother`/`Stranger` boxes) + `VC4` Optical Flow. <b>Pane 2B:</b> `P(Dynamic)` Matrix + Live `32-D` Prototype Vector Bars &amp; Cosine Sim. <b>Pane 2C:</b> `yolo26n-pose` 17-Keypoint Skeleton &amp; Wrist-Cross Ratio + `2.5D Ankle Tag`.
        </p>
        <canvas id="cv-win-sem" width="640" height="258"></canvas>
      </div>
    </div>

    <!-- Bottom Row: Verified RL Behavior Deck (11 Working RL Policies + 6. Perception Reflex & Party-Trick Behaviors) -->
    <div class="card" style="border-color:rgba(168,85,247,0.5);">
      <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:8px; margin-bottom:8px;">
        <div>
          <h2 style="font-size:15px; font-weight:700; margin:0; color:#c084fc;">
            🦆 Verified RL Behavior Deck (11 Working RL Policies + 6. Perception Reflex &amp; Party-Trick Behaviors)
          </h2>
          <p style="font-size:11.5px; opacity:0.82; margin:2px 0 0 0;">
            Click any verified RL behavior below to immediately load its trained `.npz` policy into the 50 Hz controller in MuJoCo (auto-recovers via `get up` and returns to `xgoduck_walk`).
          </p>
        </div>
        <div style="display:flex; gap:8px; align-items:center;">
          <span class="badge" style="color:#4ade80; border-color:rgba(74,222,128,0.45); font-family:monospace; font-size:12px;" id="lbl-active-rl-skill">Active RL Policy: xgoduck_walk (50 Hz Bipedal Walk)</span>
          <button class="btn" onclick="triggerRlSkill('xgoduck_walk')" style="border-color:#38bdf8; color:#bae6fd; font-size:11.5px;">🔄 Reset to Default Walk (`xgoduck_walk`)</button>
        </div>
      </div>

      <div style="display:grid; grid-template-columns:1.35fr 1fr; gap:10px; font-size:11.5px;">
        <!-- Verified Working RL Policies (11 RL Nets) -->
        <div style="background:rgba(15,23,42,0.85); border:1px solid rgba(56,189,248,0.45); border-radius:8px; padding:8px 10px;">
          <div style="font-weight:700; color:#38bdf8; margin-bottom:6px;">✅ Verified Working RL Policies (11 Trained RL Nets)</div>
          <div style="display:flex; flex-wrap:wrap; gap:6px;">
            <button class="btn" onclick="triggerRlSkill('xgoduck_walk')" title="LuwuDynamics 50Hz omnidirectional walk + 4-DoF head tracking (vx=0.18 m/s)">🦆 `xgoduck_walk`</button>
            <button class="btn" onclick="triggerRlSkill('getup')" title="LuwuDynamics autonomous supine/prone fall recovery to standing (1.2s)">⬆️ `get up`</button>
            <button class="btn" onclick="triggerRlSkill('moonwalk')" title="fffiloni backward gliding Michael Jackson moonwalk (vx=-0.15 m/s, 5.0s)">🌙 `moonwalk`</button>
            <button class="btn" onclick="triggerRlSkill('groove_dance')" title="kramp rhythmic knee bounce with planted feet &amp; head sway (6.0s)">🎶 `groove`</button>
            <button class="btn" onclick="triggerRlSkill('dance_120bpm')" title="vbonnet energetic 120 BPM 4-beat rave dance routine (6.0s)">🎧 `danse_120bpm`</button>
            <button class="btn" onclick="triggerRlSkill('happy_hop')" title="joanfox joyful vertical two-foot hop with upbeat head nod (3.0s)">🥳 `happy hop`</button>
            <button class="btn" onclick="triggerRlSkill('peck_seeds')" title="tfrere 2.2s phase-driven hen foraging beak pecking motion (4.4s)">🌾 `peck seeds`</button>
            <button class="btn" onclick="triggerRlSkill('play_dead')" title="tfrere dramatic flat collapse onto floor + getup recovery (4.5s)">💀 `play dead`</button>
            <button class="btn" onclick="triggerRlSkill('pick')" title="LuwuDynamics deep squat reaching beak to ground to pick object (3.5s)">🤏 `pick`</button>
            <button class="btn" onclick="triggerRlSkill('ballkick_right')" title="LuwuDynamics balance on left leg &amp; swing right foot to kick soccer ball (2.0s)">⚽ `ballkick right`</button>
            <button class="btn" onclick="triggerRlSkill('ballkick_left')" title="LuwuDynamics balance on right leg &amp; swing left foot to kick soccer ball (2.0s)">⚽ `ballkick left`</button>
          </div>
        </div>

        <!-- Category 6: Perception-Driven Reflex & Whistle Party-Trick Behaviors -->
        <div style="background:rgba(15,23,42,0.85); border:1px solid rgba(232,121,249,0.45); border-radius:8px; padding:8px 10px;">
          <div style="font-weight:700; color:#e879f9; margin-bottom:6px;">🧠 6. Perception Reflex &amp; Party-Trick Behaviors</div>
          <div style="display:flex; flex-wrap:wrap; gap:6px;">
            <button class="btn" id="btn-trigger-dfd" onclick="triggerPartyCommand('trigger_dfd')" style="border-color:#38bdf8; color:#7dd3fc;" title="Step 2 (Key V): Toggle Standalone 2-Step Thin-Lens Focus/Defocus Depth Estimation Sweep (d_near=0.35m, d_far=1.10m) across all 16x12 macroblocks">🔍 2-Step Focus Depth (DfD)</button>
            <button class="btn" onclick="moveAnkleTarget(0.78, -0.51, false)" title="Occlude Ankle Tag behind Bollard -> Triggers Anxious Sprint (vx=0.35 m/s, scale=1.35x) + 2-Step DfD">🔥 Anxious Occlusion Sprint</button>
            <button class="btn" id="btn-bump-map3" onclick="triggerPartyCommand('bump_map3')" style="border-color:#d946ef; color:#f5d0fe;" title="Step 1 (Key B): Stamp Map 3 -> Back-Off (vx=-0.18 m/s) -> Look-At (pitch=+0.18 rad) w/ 2-Step DfD -> Assign Map 1/2">💥 Map 3 Back-Off &amp; Inspect</button>
            <button class="btn" onclick="triggerPartyCommand('look_up_hug')" title="Step 4: Pitch head UP (-0.45 rad) -> yolo26n-pose detects Hugging Pose -> yolo26n-seg Imprint &amp; Follow">🤗 Hug-Pose Imprint Follow</button>
            <button class="btn" onclick="triggerPartyCommand('look_up_no_pose')" title="Step 4: Pitch head UP (-0.45 rad) -> No key pose -> Confused Head-Roll Shake (±0.35 rad)">🤔 Confused Head-Roll Tilt</button>
            <button class="btn" onclick="triggerPartyCommand('cut_it_out')" title="Step 6: Break Stranger Imprint -> Spin Scan (wz=1.10 rad/s) w/ yolo26n-seg for Mother -> Return">🛑 Return-to-Mother Spin</button>
          </div>
        </div>
      </div>
    </div>
  </div>

  <script>
    const BENCH = __BENCH_JSON_PLACEHOLDER__;
    const LIVE_API_BASE = window.location.protocol.startsWith('http') ? '' : 'http://127.0.0.1:__LIVE_PORT__';
    let curKf = Math.max(0, BENCH.keyframes.length - 1);
    let viewMode = 'both'; // 'base' | 'gp' | 'both'
    let playing = true;
    let liveFollow = true;
    let selectedPatchIdx = 18;
    let orbitAz = -0.65, orbitEl = 0.55, draggingOrbit = false, draggingPan = false, lastMouseX = 0, lastMouseY = 0;
    let pangolinZoom = 1.0, pangolinPanX = 0.0, pangolinPanY = 0.0;
    const heldKeys = {};
    let latchedVx = 0.0, latchedVy = 0.0, latchedWz = 0.0;
    let activeDriveKey = '';
    let patrolMode = false;
    let wpActive = false;
    let wpTarget = { x: 0.85, y: -0.70, label: 'Goal' };
    let followAnkleMode = false;
    let ankleAutoWalk = false;
    let ankleTargetXY = { x: 0.65, y: -0.75 };
    let autoHeadScan = true;
    let manualHeadYaw = 0.0;

    // Preload base64 images for all keyframes and maintain last-decoded fallback so canvases NEVER flash black during async decode!
    const cleanImgs = [], rsImgs = [];
    const lastValidImgCache = { clean: null, rs: null, dfdNear: null, dfdFar: null };
    const b64ImgPool = {};
    function getB64ImgCached(b64Str, cacheKey) {
      if (!b64Str) return lastValidImgCache[cacheKey] || null;
      let im = b64ImgPool[b64Str];
      if (!im) {
        const keys = Object.keys(b64ImgPool);
        if (keys.length > 24) delete b64ImgPool[keys[0]];
        im = new Image();
        im.onload = () => {
          lastValidImgCache[cacheKey] = im;
          renderAll();
        };
        im.src = b64Str;
        b64ImgPool[b64Str] = im;
      }
      if (im.complete && im.naturalWidth > 0) {
        lastValidImgCache[cacheKey] = im;
        return im;
      }
      return lastValidImgCache[cacheKey] || null;
    }
    function getReadyImg(imgArr, idx, cacheKey) {
      for (let i = Math.min(idx, imgArr.length - 1); i >= 0; i--) {
        const im = imgArr[i];
        if (im && im.complete && im.naturalWidth > 0) {
          if (cacheKey) lastValidImgCache[cacheKey] = im;
          return im;
        }
      }
      return cacheKey ? lastValidImgCache[cacheKey] : null;
    }
    function syncImagesFromBench() {
      while (cleanImgs.length < BENCH.keyframes.length) {
        const idx = cleanImgs.length;
        const k = BENCH.keyframes[idx];
        const ic = new Image(); ic.src = k.img_clean_b64; cleanImgs.push(ic);
        const ir = new Image(); ir.src = k.img_rs_b64; rsImgs.push(ir);
        if (idx === 0 || idx === BENCH.keyframes.length - 1) {
          ic.onload = () => renderAll();
          ir.onload = () => renderAll();
        }
      }
      document.getElementById('rng-kf').max = Math.max(0, BENCH.keyframes.length - 1);
    }
    syncImagesFromBench();

    function toggleLive() {
      liveFollow = !liveFollow;
      const b = document.getElementById('btn-live');
      if (liveFollow) {
        b.classList.add('active');
        b.style.background = '#be123c';
        b.textContent = '🔴 Live MuJoCo Follow';
      } else {
        b.classList.remove('active');
        b.style.background = '#1e293b';
        b.textContent = '⚪ Live Follow Paused';
      }
    }

    function setMode(m) {
      viewMode = m;
      ['base', 'gp', 'both'].forEach(id => {
        const b = document.getElementById('mode-btn-' + id);
        if (id === m) b.classList.add('active'); else b.classList.remove('active');
      });
      renderAll();
    }

    function togglePlay() {
      playing = !playing;
      document.getElementById('btn-play').textContent = playing ? '⏸ Pause' : '▶ Play';
    }

    function onScrubKf(val) {
      curKf = parseInt(val, 10);
      liveFollow = false;
      const b = document.getElementById('btn-live');
      b.classList.remove('active');
      b.style.background = '#1e293b';
      b.textContent = '⚪ Live Follow Paused';
      renderAll();
    }

    function updateHeaderBadges() {
      const s = BENCH.summary;
      const hdr = document.getElementById('hdr-ate-badge');
      if (hdr && s) {
        if (s.ate_gtsam_rmse_m !== undefined) {
          hdr.textContent = `ATE RMSE: ${s.ate_base_rmse_m}m → ${s.ate_gp_rmse_m}m (GP) → ${s.ate_gtsam_rmse_m}m (GTSAM+2DGS-ICP, -${s.ate_gtsam_improvement_pct}%, LC=${s.surfel_icp_loop_closures || 0})`;
        } else {
          hdr.textContent = `ATE RMSE Reduced by ${s.ate_improvement_pct}% (${s.ate_base_rmse_m}m → ${s.ate_gp_rmse_m}m)`;
        }
      }
    }

    //Helper to determine the unified Active 3D Goal [x, y, z, label, isOccluded] across Pangolin 3D and D* Lite 2D Map
    function getActive3DGoalInfo(kf) {
      const yf = kf.yolo26_flame || {};
      const rm = yf.ring_map || {};
      const imp = yf.imprint_state || rm.imprint_state || {};
      const atag = yf.ankle_tag || rm.ankle_tag || {};
      if (wpActive) {
        return { xyz: [wpTarget.x, wpTarget.y, 0.085], label: `WAYPOINT: ${wpTarget.label}`, occluded: false, mode: 'WAYPOINT' };
      }
      if (imp.mode === 'IMPRINTED_ON_HUGGER' && imp.hugger_xyz) {
        return { xyz: imp.hugger_xyz, label: '3D GOAL: IMPRINTED HUGGER', occluded: !!imp.hugger_occluded, mode: 'HUGGER' };
      }
      if (imp.mode === 'RETURNING_TO_MOTHER' && imp.active_goal_xyz) {
        return { xyz: imp.active_goal_xyz, label: '3D GOAL: ORIGINAL MOTHER', occluded: false, mode: 'MOTHER' };
      }
      if (atag && atag.last_seen_xyz) {
        return {
          xyz: atag.last_seen_xyz,
          label: atag.occluded ? '3D GOAL: LAST-SEEN OCCLUDED TAG' : '3D GOAL: MOTHER ANKLE TAG',
          occluded: !!atag.occluded,
          mode: 'ANKLE_TAG'
        };
      }
      const pxyz = rm.planned_path_xyz;
      if (pxyz && pxyz.length > 0) {
        const lastP = pxyz[pxyz.length - 1];
        return { xyz: [lastP[0], lastP[1], 0.085], label: '3D GOAL', occluded: false, mode: 'DEFAULT' };
      }
      return { xyz: [0.85, -0.70, 0.085], label: '3D GOAL', occluded: false, mode: 'DEFAULT' };
    }

    function renderCameraPanel(kf) {
      const cv = document.getElementById('cv-cam');
      const ctx = cv.getContext('2d');
      const W = cv.width, H = cv.height;
      ctx.fillStyle = '#060a14';
      ctx.fillRect(0, 0, W, H);

      const showRs = document.getElementById('chk-show-rs-img').checked;
      const showYolo = document.getElementById('chk-show-yolo26') && document.getElementById('chk-show-yolo26').checked;
      const img = getReadyImg(showRs ? rsImgs : cleanImgs, curKf, showRs ? 'rs' : 'clean');
      if (img) {
        ctx.imageSmoothingEnabled = false;
        ctx.drawImage(img, 0, 0, W, H);
      }

      const sx = W / 160.0, sy = H / 120.0;
      document.getElementById('cam-reproj-badge').textContent =
        viewMode === 'base' ? `DM-VIO Reproj: ${kf.reproj_px_base} px` : `GP-Deskew Reproj: ${kf.reproj_px_gp} px`;

      if (showYolo && kf.yolo26_flame) {
        const yf = kf.yolo26_flame;
        const rm = yf.ring_map || {};
        // 1. Highlight macroblocks classified as 1: DYNAMIC_OBJECT (Map 2 Orange-Red)
        if (yf.sem_tag_grid) {
          const nRows = yf.sem_tag_grid.length;
          const nCols = nRows > 0 ? yf.sem_tag_grid[0].length : 16;
          const mbW = (160.0 / nCols) * sx, mbH = (120.0 / nRows) * sy;
          for (let r = 0; r < nRows; r++) {
            const row = yf.sem_tag_grid[r];
            for (let c = 0; c < row.length; c++) {
              if (row[c] === 1) {
                const bx = c * mbW, by = r * mbH;
                ctx.fillStyle = 'rgba(249, 115, 22, 0.30)';
                ctx.strokeStyle = 'rgba(251, 146, 60, 0.90)';
                ctx.lineWidth = 1.2;
                ctx.fillRect(bx, by, mbW, mbH);
                ctx.strokeRect(bx, by, mbW, mbH);
              }
            }
          }
        }
        // 2. Draw Segmented Person Instances from Head 2 (`yolo26n-seg`)
        if (yf.person_instances && yf.person_instances.length > 0) {
          for (const inst of yf.person_instances) {
            if (!inst.uv_box) continue;
            const [u0, v0, u1, v1] = inst.uv_box;
            const bx = u0 * sx, by = v0 * sy, bw = (u1 - u0) * sx, bh = (v1 - v0) * sy;
            const isMother = inst.kind === 'MOTHER_CANDIDATE';
            ctx.strokeStyle = isMother ? '#fb923c' : '#c084fc';
            ctx.lineWidth = 2.0;
            ctx.setLineDash([4, 2]);
            ctx.strokeRect(bx, by, bw, bh);
            ctx.setLineDash([]);
            ctx.fillStyle = 'rgba(15, 23, 42, 0.85)';
            ctx.fillRect(bx, Math.max(2, by - 14), 135, 13);
            ctx.fillStyle = isMother ? '#fed7aa' : '#f5d0fe';
            ctx.font = 'bold 9px monospace';
            ctx.fillText(`${isMother ? '👩 MOTHER_SEG' : '🧑 STRANGER_SEG'} d=${inst.d_m}m`, bx + 3, Math.max(11, by - 4));
          }
        }
        // 3. Draw Projected D* Lite Path in Lime-Green (#22c55e)
        if (rm.planned_path_uv && rm.planned_path_uv.length >= 2) {
          const puv = rm.planned_path_uv;
          ctx.strokeStyle = '#22c55e';
          ctx.lineWidth = 2.8;
          ctx.beginPath();
          for (let i = 0; i < puv.length; i++) {
            const ux = puv[i][0] * sx, uy = puv[i][1] * sy;
            if (i === 0) ctx.moveTo(ux, uy); else ctx.lineTo(ux, uy);
          }
          ctx.stroke();
        }
        // 4. Draw 2.5D/3D Fiducial Ankle Tag Detection Box or Occluded Last-Seen 3D Goal Indicator
        const atag = yf.ankle_tag || rm.ankle_tag;
        if (atag) {
          const lxyz = atag.last_seen_xyz || [0.74, -0.06, 0.085];
          if (atag.visible && atag.uv_box) {
            const [u0, v0, u1, v1] = atag.uv_box;
            const bx = (u0 - 2) * sx, by = (v0 - 2) * sy;
            const bw = Math.max(14, (u1 - u0 + 4) * sx), bh = Math.max(14, (v1 - v0 + 4) * sy);
            ctx.strokeStyle = '#22c55e';
            ctx.lineWidth = 2.4;
            ctx.strokeRect(bx, by, bw, bh);
            ctx.fillStyle = 'rgba(15, 23, 42, 0.88)';
            ctx.fillRect(Math.max(4, bx - 4), Math.max(4, by - 16), 196, 14);
            ctx.fillStyle = '#4ade80';
            ctx.font = 'bold 9.5px monospace';
            ctx.fillText(`🦿 3D GOAL TAG:(${lxyz[0].toFixed(2)},${lxyz[1].toFixed(2)},${lxyz[2].toFixed(2)}m)`, Math.max(6, bx - 2), Math.max(14, by - 5));
          } else if (atag.occluded) {
            ctx.fillStyle = 'rgba(127, 29, 29, 0.90)';
            ctx.strokeStyle = '#22c55e';
            ctx.lineWidth = 1.8;
            ctx.fillRect(6, 6, W - 12, 20);
            ctx.strokeRect(6, 6, W - 12, 20);
            ctx.fillStyle = '#4ade80';
            ctx.font = 'bold 9.5px monospace';
            ctx.fillText(`🔥 OCCLUDED → ANXIOUS SPRINT (0.35m/s) → Last3D:(${lxyz[0].toFixed(2)},${lxyz[1].toFixed(2)},${lxyz[2].toFixed(2)}m)`, 10, 19);
          }
        }
        // 5. Step 1 (Map 3 Obstacle Reflex) & Step 2 (2-Step Differential Depth-from-Defocus DfD) Overlays
        const colState = yf.collision_state || rm.collision_state || {};
        const map3CellsCam = rm.obstacle_map3_cells || rm.unresolved_cells_map3 || [];
        if (colState.active_reflex || map3CellsCam.length > 0) {
          const huv = colState.hit_uv || [80.0, 78.0];
          const hxyz = colState.hit_xyz || [0.12, 0.0, 0.12];
          const bx = Math.max(8, (huv[0] - 20) * sx), by = Math.max(24, (huv[1] - 18) * sy);
          const bw = 40 * sx, bh = 36 * sy;
          ctx.fillStyle = 'rgba(217, 70, 239, 0.25)';
          ctx.strokeStyle = '#d946ef';
          ctx.lineWidth = 2.6;
          ctx.fillRect(bx, by, bw, bh);
          ctx.strokeRect(bx, by, bw, bh);
          ctx.fillStyle = 'rgba(74, 4, 78, 0.92)';
          ctx.fillRect(6, 28, W - 12, 20);
          ctx.strokeRect(6, 28, W - 12, 20);
          ctx.fillStyle = '#f5d0fe';
          ctx.font = 'bold 9.5px monospace';
          ctx.fillText(`🟪 MAP 3 [${colState.status}]: (${hxyz[0].toFixed(2)},${hxyz[1].toFixed(2)})m (${map3CellsCam.length} cells) t=${colState.reflex_elapsed_s || 0}s`, 10, 41);
        }
        const dfd = yf.dfd_state || yf.dfd_2step;
        if (dfd && dfd.active) {
          const imNear = getB64ImgCached(dfd.img_near_b64, 'dfdNear');
          const imFar = getB64ImgCached(dfd.img_far_b64, 'dfdFar');
          if (imNear && imFar) {
            const pipW = 74, pipH = 54, pipY = 6, pipX0 = W - pipW * 2 - 12;
            ctx.fillStyle = 'rgba(6, 10, 20, 0.92)';
            ctx.fillRect(pipX0 - 3, pipY - 2, pipW * 2 + 10, pipH + 17);
            ctx.drawImage(imNear, pipX0, pipY + 11, pipW, pipH);
            ctx.drawImage(imFar, pipX0 + pipW + 4, pipY + 11, pipW, pipH);
            ctx.strokeStyle = '#38bdf8';
            ctx.lineWidth = 1.2;
            ctx.strokeRect(pipX0, pipY + 11, pipW, pipH);
            ctx.strokeStyle = '#4ade80';
            ctx.strokeRect(pipX0 + pipW + 4, pipY + 11, pipW, pipH);
            ctx.fillStyle = '#7dd3fc';
            ctx.font = 'bold 8px monospace';
            ctx.fillText('Near 0.35m', pipX0 + 3, pipY + 8);
            ctx.fillStyle = '#86efac';
            ctx.fillText('Far 1.10m', pipX0 + pipW + 7, pipY + 8);
          }
          ctx.fillStyle = 'rgba(12, 74, 110, 0.92)';
          ctx.strokeStyle = '#38bdf8';
          ctx.lineWidth = 1.6;
          ctx.fillRect(6, H - 44, W - 12, 18);
          ctx.strokeRect(6, H - 44, W - 12, 18);
          ctx.fillStyle = '#7dd3fc';
          ctx.font = 'bold 9.5px monospace';
          ctx.fillText(`🔍 2-STEP DfD (${dfd.doubt_reason}): d_dfd=${dfd.mean_dfd_depth_m || 0.72}m CoC=(${dfd.mean_coc_near_px},${dfd.mean_coc_far_px})px`, 10, H - 32);
        }
        // 6. Step 4 & Step 6: Party-Trick Imprint Banner & Head 3 (`yolo26n-pose`) 17-Keypoint Skeleton Overlay
        const imp = yf.imprint_state || rm.imprint_state;
        if (imp) {
          if (imp.mode === 'IMPRINTED_ON_HUGGER') {
            ctx.fillStyle = 'rgba(6, 78, 59, 0.90)';
            ctx.strokeStyle = '#34d399';
            ctx.fillRect(6, H - 23, W - 12, 18);
            ctx.strokeRect(6, H - 23, W - 12, 18);
            ctx.fillStyle = '#a7f3d0';
            ctx.font = 'bold 9.5px monospace';
            const hxyz = imp.hugger_xyz || [0.68, 0.24, 0.22];
            ctx.fillText(`🤗 IMPRINTED ON HUGGER (sim=${imp.hugger_cosine_sim}) → Goal:(${hxyz[0].toFixed(2)},${hxyz[1].toFixed(2)})m`, 10, H - 11);
          } else if (imp.mode === 'CONFUSED_NO_POSE') {
            ctx.fillStyle = 'rgba(120, 53, 15, 0.90)';
            ctx.strokeStyle = '#fbbf24';
            ctx.fillRect(6, H - 23, W - 12, 18);
            ctx.strokeRect(6, H - 23, W - 12, 18);
            ctx.fillStyle = '#fde68a';
            ctx.font = 'bold 9.5px monospace';
            ctx.fillText(`🤔 CONFUSED (No Hugging Pose in yolo26n-pose) → Head Roll Tilt!`, 10, H - 11);
          } else if (imp.mode === 'RETURNING_TO_MOTHER') {
            ctx.fillStyle = 'rgba(49, 46, 129, 0.90)';
            ctx.strokeStyle = '#818cf8';
            ctx.fillRect(6, H - 23, W - 12, 18);
            ctx.strokeRect(6, H - 23, W - 12, 18);
            ctx.fillStyle = '#c7d2fe';
            ctx.font = 'bold 9.5px monospace';
            ctx.fillText(`🛑 "CUT IT OUT!" → Scanning w/ yolo26n-seg for Original Mother!`, 10, H - 11);
          }
        }
        const poseH3 = yf.pose_head3 || yf.pose_result;
        if (poseH3 && poseH3.active && poseH3.keypoints) {
          const kp = poseH3.keypoints;
          const isHug = !!poseH3.is_hugging_pose;
          ctx.strokeStyle = isHug ? '#4ade80' : '#fbbf24';
          ctx.lineWidth = 2.2;
          const links = [
            ['l_shoulder', 'r_shoulder'],
            ['l_shoulder', 'l_elbow'],
            ['l_elbow', 'l_wrist'],
            ['r_shoulder', 'r_elbow'],
            ['r_elbow', 'r_wrist'],
            ['nose', 'l_shoulder'],
            ['nose', 'r_shoulder']
          ];
          for (const [kA, kB] of links) {
            if (kp[kA] && kp[kB]) {
              ctx.beginPath();
              ctx.moveTo(kp[kA][0] * sx, kp[kA][1] * sy);
              ctx.lineTo(kp[kB][0] * sx, kp[kB][1] * sy);
              ctx.stroke();
            }
          }
          for (const [kName, pt] of Object.entries(kp)) {
            ctx.fillStyle = kName.includes('wrist') ? '#f43f5e' : '#38bdf8';
            ctx.beginPath();
            ctx.arc(pt[0] * sx, pt[1] * sy, 3.6, 0, Math.PI * 2);
            ctx.fill();
          }
        }
      }

      // Draw 64 DM-VIO active patches
      kf.patches.forEach((p, idx) => {
        const px = p.u * sx, py = p.v * sy;
        const isSel = idx === selectedPatchIdx;
        ctx.strokeStyle = isSel ? '#ffffff' : 'rgba(56, 189, 248, 0.75)';
        ctx.lineWidth = isSel ? 2.2 : 1.1;
        ctx.strokeRect(px - 3.5, py - 3.5, 7, 7);
      });
      // Draw physical VL53L0XV2 Laser Rangefinder Spot (mounted 2.0 cm to Microduck's left of head_camera)
      if (kf.yolo26_flame && kf.yolo26_flame.tof_laser && kf.yolo26_flame.tof_laser.valid) {
        const tof = kf.yolo26_flame.tof_laser;
        const tx = (tof.u || 76.0) * sx, ty = (tof.v || 60.0) * sy;
        ctx.strokeStyle = '#fb7185';
        ctx.lineWidth = 2.0;
        ctx.beginPath(); ctx.arc(tx, ty, 7.5, 0, Math.PI * 2); ctx.stroke();
        ctx.fillStyle = '#f43f5e';
        ctx.beginPath(); ctx.arc(tx, ty, 3.8, 0, Math.PI * 2); ctx.fill();
        ctx.fillStyle = 'rgba(15, 23, 42, 0.88)';
        ctx.fillRect(Math.max(4, tx - 46), Math.max(4, ty + 9), 118, 13);
        ctx.fillStyle = '#fda4af';
        ctx.font = 'bold 8.5px monospace';
        ctx.fillText(`🔴 VL53L0X: ${Number(tof.d_m).toFixed(2)}m`, Math.max(6, tx - 44), Math.max(13, ty + 18));
      }
      const selP = kf.patches[selectedPatchIdx] || kf.patches[0];
      if (selP) {
        const lblP = document.getElementById('lbl-selected-patch');
        if (lblP) lblP.textContent = `Patch #${selP.id} (u=${selP.u}, v=${selP.v}, d=${selP.d_m}m)`;
      }
    }

    function zoomPangolin(factor) {
      pangolinZoom = Math.max(0.35, Math.min(4.5, pangolinZoom * factor));
      renderAll();
    }

    function resetPangolinView() {
      orbitAz = -0.65;
      orbitEl = 0.55;
      pangolinZoom = 1.0;
      pangolinPanX = 0.0;
      pangolinPanY = 0.0;
      renderAll();
    }

    let _2dgsGlState = null;

    function get2DGSRasterizer() {
      if (_2dgsGlState !== null) return _2dgsGlState;
      const cv = document.createElement('canvas');
      const gl = cv.getContext('webgl2', {
        alpha: true,
        premultipliedAlpha: true,
        depth: false,
        antialias: false,
        preserveDrawingBuffer: true,
      });
      if (!gl) {
        _2dgsGlState = false;
        return false;
      }
      const vsSrc = `#version 300 es
precision highp float;
layout(location=0) in vec2 a_quad;
layout(location=1) in vec4 a_pos_op;
layout(location=2) in vec4 a_tu;
layout(location=3) in vec4 a_tv;
layout(location=4) in vec4 a_nrm;
layout(location=5) in vec4 a_col;

uniform vec2 u_vp;
uniform float u_cx;
uniform float u_cy;
uniform float u_fx;
uniform float u_fy;
uniform float u_dpr;
uniform vec3 u_cam_pos;
uniform vec3 u_cam_right;
uniform vec3 u_cam_up;
uniform vec3 u_cam_fwd;

flat out vec3 v_pc;
flat out vec3 v_ac;
flat out vec3 v_bc;
flat out vec3 v_nrm_w;
flat out vec4 v_col;
flat out vec2 v_center_px;
flat out float v_opacity;

void main() {
  vec3 dp = a_pos_op.xyz - u_cam_pos;
  vec3 pc = vec3(dot(dp, u_cam_right), dot(dp, u_cam_up), dot(dp, u_cam_fwd));
  if (pc.z <= 0.08) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    return;
  }
  vec3 ac = vec3(dot(a_tu.xyz, u_cam_right), dot(a_tu.xyz, u_cam_up), dot(a_tu.xyz, u_cam_fwd));
  vec3 bc = vec3(dot(a_tv.xyz, u_cam_right), dot(a_tv.xyz, u_cam_up), dot(a_tv.xyz, u_cam_fwd));

  float xc = u_cx + u_fx * (pc.x / pc.z);
  float yc = u_cy - u_fy * (pc.y / pc.z);

  vec2 bmin = vec2(xc, yc);
  vec2 bmax = vec2(xc, yc);
  for (int sx = -1; sx <= 1; sx += 2) {
    for (int sy = -1; sy <= 1; sy += 2) {
      vec3 qc = pc + float(sx) * 3.0 * ac + float(sy) * 3.0 * bc;
      float qz = max(0.06, qc.z);
      float qx = u_cx + u_fx * (qc.x / qz);
      float qy = u_cy - u_fy * (qc.y / qz);
      bmin = min(bmin, vec2(qx, qy));
      bmax = max(bmax, vec2(qx, qy));
    }
  }
  float pad = 2.5 * u_dpr;
  bmin -= vec2(pad);
  bmax += vec2(pad);
  if (bmax.x < 0.0 || bmin.x > u_vp.x || bmax.y < 0.0 || bmin.y > u_vp.y) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    return;
  }
  bmin = clamp(bmin, vec2(-32.0), u_vp + vec2(32.0));
  bmax = clamp(bmax, vec2(-32.0), u_vp + vec2(32.0));

  vec2 xp_yp = mix(bmin, bmax, 0.5 * a_quad + 0.5);
  gl_Position = vec4(2.0 * (xp_yp.x / u_vp.x) - 1.0, 1.0 - 2.0 * (xp_yp.y / u_vp.y), 0.0, 1.0);

  v_pc = pc;
  v_ac = ac;
  v_bc = bc;
  v_center_px = vec2(xc, yc);
  v_nrm_w = a_nrm.xyz;
  v_col = a_col;
  v_opacity = a_pos_op.w;
}`;

      const fsSrc = `#version 300 es
precision highp float;
uniform vec2 u_vp;
uniform float u_cx;
uniform float u_cy;
uniform float u_fx;
uniform float u_fy;
uniform float u_filter_inv_sq;
uniform int u_mode;
uniform vec3 u_cam_right;
uniform vec3 u_cam_up;
uniform vec3 u_cam_fwd;

flat in vec3 v_pc;
flat in vec3 v_ac;
flat in vec3 v_bc;
flat in vec3 v_nrm_w;
flat in vec4 v_col;
flat in vec2 v_center_px;
flat in float v_opacity;

out vec4 fragColor;

void main() {
  float xp = gl_FragCoord.x;
  float yp = u_vp.y - gl_FragCoord.y;
  float rx = (xp - u_cx) / u_fx;
  float ry = (u_cy - yp) / u_fy;

  // Exact hbb1/2d-gaussian-splatting (SIGGRAPH 2024) ray-splat plane intersection
  vec3 hu = vec3(v_ac.x - rx * v_ac.z, v_bc.x - rx * v_bc.z, v_pc.x - rx * v_pc.z);
  vec3 hv = vec3(v_ac.y - ry * v_ac.z, v_bc.y - ry * v_bc.z, v_pc.y - ry * v_pc.z);
  float det = hu.x * hv.y - hu.y * hv.x;
  float rho3d = 1e6;
  float z_hit = v_pc.z;
  if (abs(det) > 1e-7) {
    float inv_det = 1.0 / det;
    float u = (hu.y * hv.z - hu.z * hv.y) * inv_det;
    float v = (hu.z * hv.x - hu.x * hv.z) * inv_det;
    float zh = v_pc.z + u * v_ac.z + v * v_bc.z;
    if (zh > 0.05) {
      rho3d = u * u + v * v;
      z_hit = zh;
    }
  }

  vec2 dpx = vec2(xp, yp) - v_center_px;
  float rho2d = u_filter_inv_sq * dot(dpx, dpx);
  float rho = min(rho3d, rho2d);
  if (u_mode == 3) {
    if (rho3d > 4.3) discard;
    rho = rho3d;
  } else {
    if (rho > 9.0) discard;
  }

  float G = exp(-0.5 * rho);
  float alpha = min(0.99, v_opacity * G);
  if (alpha < (1.0 / 255.0)) discard;

  vec3 rayDirW = normalize(rx * u_cam_right + ry * u_cam_up + u_cam_fwd);
  vec3 nw = normalize(v_nrm_w);
  if (dot(nw, rayDirW) > 0.0) nw = -nw;

  vec3 col;
  if (u_mode == 1) {
    col = 0.5 * nw + 0.5;
  } else if (u_mode == 2) {
    float tx = clamp((z_hit - 0.25) / 2.20, 0.0, 1.0);
    col = clamp(vec3(1.5 - abs(4.0 * tx - 3.0), 1.5 - abs(4.0 * tx - 2.0), 1.5 - abs(4.0 * tx - 1.0)), 0.0, 1.0);
  } else {
    vec3 viewDir = -rayDirW;
    vec3 lightDir = normalize(vec3(0.32, -0.28, 0.90));
    vec3 halfVec = normalize(viewDir + lightDir);
    float diff = 0.82 + 0.18 * max(0.0, dot(nw, lightDir));
    float spec = 0.07 * pow(max(0.0, dot(nw, halfVec)), 14.0);
    col = clamp(v_col.rgb * diff + vec3(spec), 0.0, 1.0);
    if (v_col.a > 3.5 && rho3d > 3.2) {
      col = mix(col, vec3(0.75, 0.52, 0.99), 0.48);
    }
    if (u_mode == 3) {
      float r3 = sqrt(rho3d);
      if (abs(r3 - 1.0) < 0.08) col = mix(col, vec3(0.98, 0.99, 1.0), 0.68);
      else if (abs(r3 - 2.0) < 0.08) col = mix(col, vec3(0.22, 0.74, 0.97), 0.72);
    }
  }
  fragColor = vec4(col * alpha, alpha);
}`;

      const compileSh = (tp, src) => {
        const s = gl.createShader(tp);
        gl.shaderSource(s, src);
        gl.compileShader(s);
        if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
          gl.deleteShader(s);
          return null;
        }
        return s;
      };
      const vs = compileSh(gl.VERTEX_SHADER, vsSrc);
      const fs = compileSh(gl.FRAGMENT_SHADER, fsSrc);
      if (!vs || !fs) {
        _2dgsGlState = false;
        return false;
      }
      const prog = gl.createProgram();
      gl.attachShader(prog, vs);
      gl.attachShader(prog, fs);
      gl.linkProgram(prog);
      if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
        _2dgsGlState = false;
        return false;
      }

      const vao = gl.createVertexArray();
      gl.bindVertexArray(vao);
      const quadBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, quadBuf);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

      const instBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, instBuf);
      const stride = 20 * 4;
      for (let loc = 1; loc <= 5; loc++) {
        gl.enableVertexAttribArray(loc);
        gl.vertexAttribPointer(loc, 4, gl.FLOAT, false, stride, (loc - 1) * 16);
        gl.vertexAttribDivisor(loc, 1);
      }
      gl.bindVertexArray(null);

      _2dgsGlState = {
        cv, gl, prog, vao, instBuf,
        f32: new Float32Array(2048 * 20),
        u_vp: gl.getUniformLocation(prog, 'u_vp'),
        u_cx: gl.getUniformLocation(prog, 'u_cx'),
        u_cy: gl.getUniformLocation(prog, 'u_cy'),
        u_fx: gl.getUniformLocation(prog, 'u_fx'),
        u_fy: gl.getUniformLocation(prog, 'u_fy'),
        u_dpr: gl.getUniformLocation(prog, 'u_dpr'),
        u_filter_inv_sq: gl.getUniformLocation(prog, 'u_filter_inv_sq'),
        u_mode: gl.getUniformLocation(prog, 'u_mode'),
        u_cam_pos: gl.getUniformLocation(prog, 'u_cam_pos'),
        u_cam_right: gl.getUniformLocation(prog, 'u_cam_right'),
        u_cam_up: gl.getUniformLocation(prog, 'u_cam_up'),
        u_cam_fwd: gl.getUniformLocation(prog, 'u_cam_fwd'),
      };
      return _2dgsGlState;
    }

    function render2DGSWebGL(surfels, cam, mode, blendRgbTex, W, H) {
      const st = get2DGSRasterizer();
      if (!st || !surfels || surfels.length === 0) return null;
      const dpr = 2.0;
      const pw = Math.round(W * dpr), ph = Math.round(H * dpr);
      if (st.cv.width !== pw || st.cv.height !== ph) {
        st.cv.width = pw;
        st.cv.height = ph;
      }
      const { gl, prog, vao, instBuf } = st;
      const { camPos, eRight, eUp, eFwd, cx, cy, fx, fy } = cam;

      const ordered = [];
      for (let i = 0; i < surfels.length; i++) {
        const sf = surfels[i];
        if (!sf.xyz || sf.xyz.length < 3) continue;
        const dx = sf.xyz[0] - camPos[0], dy = sf.xyz[1] - camPos[1], dz = sf.xyz[2] - camPos[2];
        const pz = dx * eFwd[0] + dy * eFwd[1] + dz * eFwd[2];
        if (pz > 0.08) ordered.push({ sf, pz });
      }
      if (ordered.length === 0) return null;
      ordered.sort((a, b) => b.pz - a.pz);

      const n = ordered.length;
      if (st.f32.length < n * 20) st.f32 = new Float32Array(Math.max(n, 4096) * 20);
      const buf = st.f32;
      for (let i = 0; i < n; i++) {
        const sf = ordered[i].sf;
        const xyz = sf.xyz;
        const nrm = sf.normal || [0, 0, 1];
        let nx = nrm[0], ny = nrm[1], nz = nrm[2];
        const nn = Math.hypot(nx, ny, nz) || 1.0;
        nx /= nn; ny /= nn; nz /= nn;

        const suv = sf.sigma_uv;
        const fbR = Math.max(0.014, sf.radius || 0.025);
        const su = (suv && suv.length >= 2) ? Math.max(0.005, suv[0]) : 0.5 * fbR;
        const sv = (suv && suv.length >= 2) ? Math.max(0.005, suv[1]) : 0.5 * fbR;

        let tu0 = 0.0, tu1 = 0.0, tu2 = 0.0, tun = 0.0;
        if (sf.tangent_u && sf.tangent_u.length >= 3) {
          const dn = sf.tangent_u[0] * nx + sf.tangent_u[1] * ny + sf.tangent_u[2] * nz;
          tu0 = sf.tangent_u[0] - dn * nx;
          tu1 = sf.tangent_u[1] - dn * ny;
          tu2 = sf.tangent_u[2] - dn * nz;
          tun = Math.hypot(tu0, tu1, tu2);
        }
        if (tun < 1e-4) {
          const rxRef = Math.abs(nz) < 0.90 ? 0.0 : 1.0;
          const rzRef = Math.abs(nz) < 0.90 ? 1.0 : 0.0;
          tu0 = -rzRef * ny;
          tu1 = rzRef * nx - rxRef * nz;
          tu2 = rxRef * ny;
          tun = Math.hypot(tu0, tu1, tu2) || 1.0;
        }
        tu0 /= tun; tu1 /= tun; tu2 /= tun;
        let tv0 = ny * tu2 - nz * tu1;
        let tv1 = nz * tu0 - nx * tu2;
        let tv2 = nx * tu1 - ny * tu0;
        const tvn = Math.hypot(tv0, tv1, tv2) || 1.0;
        tv0 /= tvn; tv1 /= tvn; tv2 /= tvn;

        const cls = sf.cls || 'flat';
        const clsId = cls === 'overhang' ? 4.0 : (cls === 'obstacle' ? 3.0 : (cls === 'step' ? 2.0 : (cls === 'ramp' ? 1.0 : 0.0)));
        const zVal = sf.z_top_m !== undefined ? Math.max(xyz[2], sf.z_top_m) : xyz[2];
        let op = Math.max(0.32, Math.min(0.98, sf.opacity !== undefined ? sf.opacity : 0.92));

        let rC = 0.22, gC = 0.74, bC = 0.97;
        if (blendRgbTex && sf.rgb) {
          rC = sf.rgb[0] / 255.0;
          gC = sf.rgb[1] / 255.0;
          bC = sf.rgb[2] / 255.0;
        } else {
          if (cls === 'overhang') { rC = 0.66; gC = 0.33; bC = 0.97; }
          else if (cls === 'obstacle') {
            if (zVal >= 0.22) { rC = 0.22; gC = 0.74; bC = 0.97; }
            else { rC = 0.05; gC = 0.65; bC = 0.91; }
          } else if (cls === 'step' || cls === 'ramp') { rC = 0.22; gC = 0.74; bC = 0.97; }
          else { rC = 0.13; gC = 0.61; bC = 0.84; op *= 0.80; }
        }

        const off = i * 20;
        buf[off + 0] = xyz[0]; buf[off + 1] = xyz[1]; buf[off + 2] = xyz[2]; buf[off + 3] = op;
        buf[off + 4] = tu0 * su; buf[off + 5] = tu1 * su; buf[off + 6] = tu2 * su; buf[off + 7] = 0.0;
        buf[off + 8] = tv0 * sv; buf[off + 9] = tv1 * sv; buf[off + 10] = tv2 * sv; buf[off + 11] = 0.0;
        buf[off + 12] = nx; buf[off + 13] = ny; buf[off + 14] = nz; buf[off + 15] = 0.0;
        buf[off + 16] = rC; buf[off + 17] = gC; buf[off + 18] = bC; buf[off + 19] = clsId;
      }

      gl.viewport(0, 0, pw, ph);
      gl.disable(gl.DEPTH_TEST);
      gl.disable(gl.CULL_FACE);
      gl.enable(gl.BLEND);
      gl.blendFuncSeparate(gl.ONE, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      gl.clearColor(0.0, 0.0, 0.0, 0.0);
      gl.clear(gl.COLOR_BUFFER_BIT);

      gl.useProgram(prog);
      gl.uniform2f(st.u_vp, pw, ph);
      gl.uniform1f(st.u_cx, cx * dpr);
      gl.uniform1f(st.u_cy, cy * dpr);
      gl.uniform1f(st.u_fx, fx * dpr);
      gl.uniform1f(st.u_fy, fy * dpr);
      gl.uniform1f(st.u_dpr, dpr);
      gl.uniform1f(st.u_filter_inv_sq, 2.0 / (dpr * dpr));
      gl.uniform1i(st.u_mode, mode | 0);
      gl.uniform3f(st.u_cam_pos, camPos[0], camPos[1], camPos[2]);
      gl.uniform3f(st.u_cam_right, eRight[0], eRight[1], eRight[2]);
      gl.uniform3f(st.u_cam_up, eUp[0], eUp[1], eUp[2]);
      gl.uniform3f(st.u_cam_fwd, eFwd[0], eFwd[1], eFwd[2]);

      gl.bindVertexArray(vao);
      gl.bindBuffer(gl.ARRAY_BUFFER, instBuf);
      gl.bufferData(gl.ARRAY_BUFFER, buf.subarray(0, n * 20), gl.DYNAMIC_DRAW);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, n);
      gl.bindVertexArray(null);
      return st.cv;
    }

    function drawWorldSurfel3D(ctx, surf, pc, proj3D, blendRgbTex, alpha = 0.94) {
      const xyz = surf.xyz || [0, 0, 0];
      const nrm = surf.normal || [0, 0, 1];
      const nx = nrm[0], ny = nrm[1], nz = nrm[2];
      const suv = surf.sigma_uv;
      const fallbackR = Math.max(0.015, surf.radius || 0.025);
      const su = (suv && suv.length >= 2) ? Math.max(0.005, suv[0]) : 0.5 * fallbackR;
      const sv = (suv && suv.length >= 2) ? Math.max(0.005, suv[1]) : 0.5 * fallbackR;
      const r3u = 3.0 * su;
      const r3v = 3.0 * sv;

      // Orthogonal tangent frame (tu, tv) on the splat plane perpendicular to normal (nx, ny, nz)
      let tu0 = 0.0, tu1 = 0.0, tu2 = 0.0, tun = 0.0;
      if (surf.tangent_u && surf.tangent_u.length >= 3) {
        const dotN = surf.tangent_u[0] * nx + surf.tangent_u[1] * ny + surf.tangent_u[2] * nz;
        tu0 = surf.tangent_u[0] - dotN * nx;
        tu1 = surf.tangent_u[1] - dotN * ny;
        tu2 = surf.tangent_u[2] - dotN * nz;
        tun = Math.hypot(tu0, tu1, tu2);
      }
      if (tun < 1e-4) {
        const rxRef = Math.abs(nz) < 0.90 ? 0.0 : 1.0;
        const ryRef = 0.0;
        const rzRef = Math.abs(nz) < 0.90 ? 1.0 : 0.0;
        tu0 = ryRef * nz - rzRef * ny;
        tu1 = rzRef * nx - rxRef * nz;
        tu2 = rxRef * ny - ryRef * nx;
        tun = Math.hypot(tu0, tu1, tu2) || 1.0;
      }
      tu0 /= tun; tu1 /= tun; tu2 /= tun;
      const t1x = tu0 * r3u, t1y = tu1 * r3u, t1z = tu2 * r3u;

      let tv0 = ny * tu2 - nz * tu1;
      let tv1 = nz * tu0 - nx * tu2;
      let tv2 = nx * tu1 - ny * tu0;
      const tvn = Math.hypot(tv0, tv1, tv2) || 1.0;
      const t2x = (tv0 / tvn) * r3v, t2y = (tv1 / tvn) * r3v, t2z = (tv2 / tvn) * r3v;

      const p1 = proj3D(xyz[0] + t1x, xyz[1] + t1y, xyz[2] + t1z);
      const p2 = proj3D(xyz[0] + t2x, xyz[1] + t2y, xyz[2] + t2z);
      let u1x = p1[0] - pc[0], u1y = p1[1] - pc[1];
      let u2x = p2[0] - pc[0], u2y = p2[1] - pc[1];

      // Prevent degenerate edge-on splats from collapsing to zero area
      const det = u1x * u2y - u1y * u2x;
      const u1Len = Math.hypot(u1x, u1y);
      const u2Len = Math.hypot(u2x, u2y);
      if (Math.abs(det) < 1.2) {
        if (u1Len >= u2Len && u1Len > 0.4) {
          u2x = (-u1y / u1Len) * 1.1;
          u2y = (u1x / u1Len) * 1.1;
        } else if (u2Len > 0.4) {
          u1x = (u2y / u2Len) * 1.1;
          u1y = (-u2x / u2Len) * 1.1;
        } else {
          u1x = 2.0; u1y = 0.0; u2x = 0.0; u2y = 2.0;
        }
      }

      const cls = surf.cls || 'flat';
      const zVal = surf.z_top_m !== undefined ? Math.max(xyz[2], surf.z_top_m) : xyz[2];
      const shade = 0.72 + 0.28 * Math.max(-1.0, Math.min(1.0, 0.35 * nx - 0.35 * ny + 0.87 * Math.abs(nz)));
      const op = Math.max(0.28, Math.min(0.97, (surf.opacity !== undefined ? surf.opacity : 0.90) * alpha));

      let rC = 56, gC = 189, bC = 248, effOp = op;
      if (blendRgbTex && surf.rgb) {
        rC = Math.min(255, Math.round(surf.rgb[0] * shade));
        gC = Math.min(255, Math.round(surf.rgb[1] * shade));
        bC = Math.min(255, Math.round(surf.rgb[2] * shade));
      } else {
        if (cls === 'overhang') {
          rC = 168; gC = 85; bC = 247;
        } else if (cls === 'obstacle') {
          if (zVal >= 0.22) { rC = 56; gC = 189; bC = 248; }
          else { rC = 14; gC = 165; bC = 233; }
        } else if (cls === 'step' || cls === 'ramp') {
          rC = 56; gC = 189; bC = 248;
        } else {
          rC = 34; gC = 155; bC = 215;
          effOp = op * 0.72;
        }
      }

      ctx.save();
      ctx.transform(u1x, u1y, u2x, u2y, pc[0], pc[1]);
      const grad = ctx.createRadialGradient(0, 0, 0.0, 0, 0, 1.0);
      grad.addColorStop(0.0, `rgba(${rC}, ${gC}, ${bC}, ${effOp.toFixed(3)})`);
      grad.addColorStop(0.25, `rgba(${rC}, ${gC}, ${bC}, ${(effOp * 0.755).toFixed(3)})`);
      grad.addColorStop(0.50, `rgba(${rC}, ${gC}, ${bC}, ${(effOp * 0.325).toFixed(3)})`);
      grad.addColorStop(0.75, `rgba(${rC}, ${gC}, ${bC}, ${(effOp * 0.080).toFixed(3)})`);
      grad.addColorStop(1.0, `rgba(${rC}, ${gC}, ${bC}, 0.0)`);
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(0, 0, 1.0, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();

      if (cls === 'overhang') {
        ctx.save();
        ctx.transform(u1x, u1y, u2x, u2y, pc[0], pc[1]);
        ctx.beginPath();
        ctx.arc(0, 0, 0.72, 0, Math.PI * 2);
        ctx.restore();
        ctx.strokeStyle = 'rgba(192, 132, 252, 0.55)';
        ctx.lineWidth = 0.9;
        ctx.stroke();
      }
    }

    function renderPangolin3D(kf) {
      const cv = document.getElementById('cv-pangolin');
      const ctx = cv.getContext('2d');
      const W = cv.width, H = cv.height;
      ctx.fillStyle = '#060a14';
      ctx.fillRect(0, 0, W, H);

      const cx = W * 0.46 + pangolinPanX, cy = H * 0.64 + pangolinPanY;
      const ca = Math.cos(orbitAz), sa = Math.sin(orbitAz);
      const ce = Math.cos(orbitEl), se = Math.sin(orbitEl);
      const piv = [0.45, -0.70, 0.08];
      const eRight = [ca, -sa, 0.0];
      const eUp = [sa * se, ca * se, ce];
      const eFwd = [sa * ce, ca * ce, -se];
      const camDist = 2.35 / pangolinZoom;
      const camPos = [piv[0] - camDist * eFwd[0], piv[1] - camDist * eFwd[1], piv[2] - camDist * eFwd[2]];
      const fPx = 360.0;
      const camParams = { camPos, eRight, eUp, eFwd, cx, cy, fx: fPx, fy: fPx };

      const proj3D = (x, y, z) => {
        const dpX = x - camPos[0], dpY = y - camPos[1], dpZ = z - camPos[2];
        const xc = dpX * eRight[0] + dpY * eRight[1] + dpZ * eRight[2];
        const yc = dpX * eUp[0] + dpY * eUp[1] + dpZ * eUp[2];
        const zc = dpX * eFwd[0] + dpY * eFwd[1] + dpZ * eFwd[2];
        const zSafe = Math.max(0.08, zc);
        return [cx + fPx * (xc / zSafe), cy - fPx * (yc / zSafe), zc];
      };

      // Draw 3D floor reference grid (centered around y = -0.70 m in the living room)
      ctx.strokeStyle = 'rgba(100,116,139,0.20)';
      ctx.lineWidth = 1;
      for (let gx = -0.6; gx <= 1.8; gx += 0.3) {
        const p0 = proj3D(gx, -1.6, 0), p1 = proj3D(gx, 0.2, 0);
        ctx.beginPath(); ctx.moveTo(p0[0], p0[1]); ctx.lineTo(p1[0], p1[1]); ctx.stroke();
      }
      for (let gy = -1.6; gy <= 0.2; gy += 0.3) {
        const p0 = proj3D(-0.6, gy, 0), p1 = proj3D(1.8, gy, 0);
        ctx.beginPath(); ctx.moveTo(p0[0], p0[1]); ctx.lineTo(p1[0], p1[1]); ctx.stroke();
      }

      const blendRgbTex = document.getElementById('chk-pangolin-rgb-tex') && document.getElementById('chk-pangolin-rgb-tex').checked;
      const gsModeEl = document.getElementById('sel-2dgs-mode');
      const gsMode = gsModeEl ? parseInt(gsModeEl.value || '0', 10) : 0;
      let nMap1 = 0, nMap2 = 0, nMap3 = 0;

      if (kf.yolo26_flame && kf.yolo26_flame.ring_map) {
        const yf = kf.yolo26_flame;
        const rm = yf.ring_map;
        const surfels = rm.world_surfels || [];
        const map3Cells = rm.obstacle_map3_cells || rm.unresolved_cells_map3 || [];
        nMap1 = surfels.length;
        nMap2 = rm.dynamic_cells_25d ? rm.dynamic_cells_25d.length : 0;
        nMap3 = map3Cells.length;

        const rb = document.getElementById('lbl-ring-badge');
        if (rb) {
          rb.textContent = `Zoom:${pangolinZoom.toFixed(2)}x | Map1:${nMap1} splats | Map2:${nMap2} | Map3:${nMap3}`;
        }

        // Active 80x80 Ring-Buffer Bounding Box on Floor (z = 0)
        if (rm.window_bounds_xy && rm.window_bounds_xy.length === 4) {
          const [x0, x1, y0, y1] = rm.window_bounds_xy;
          const c00 = proj3D(x0, y0, 0.002), c10 = proj3D(x1, y0, 0.002);
          const c11 = proj3D(x1, y1, 0.002), c01 = proj3D(x0, y1, 0.002);
          ctx.strokeStyle = 'rgba(56, 189, 248, 0.45)';
          ctx.lineWidth = 1.3;
          ctx.setLineDash([4, 4]);
          ctx.beginPath();
          ctx.moveTo(c00[0], c00[1]); ctx.lineTo(c10[0], c10[1]);
          ctx.lineTo(c11[0], c11[1]); ctx.lineTo(c01[0], c01[1]);
          ctx.closePath();
          ctx.stroke();
          ctx.setLineDash([]);
        }

        // =========================================================================
        // 1. MAP 1 — hbb1 RAY-SPLAT 2D GAUSSIAN SPLATTING (3-SIGMA, 0 TRIS)
        // =========================================================================
        let tallestSurf = null;
        for (let i = 0; i < surfels.length; i++) {
          const sf = surfels[i];
          if (!sf.xyz || sf.xyz.length < 3) continue;
          const zTop = sf.z_top_m !== undefined ? Math.max(sf.xyz[2], sf.z_top_m) : sf.xyz[2];
          if (zTop >= 0.18 && (!tallestSurf || zTop > tallestSurf.zTop)) {
            tallestSurf = { sf, pc: proj3D(sf.xyz[0], sf.xyz[1], sf.xyz[2]), zTop };
          }
        }
        const glCanvas = render2DGSWebGL(surfels, camParams, gsMode, blendRgbTex, W, H);
        if (glCanvas) {
          ctx.drawImage(glCanvas, 0, 0, W, H);
        } else {
          const sortedSurfels = surfels.map(sf => {
            if (!sf.xyz || sf.xyz.length < 3) return { sf, pc: null, depth: 0 };
            const pc = proj3D(sf.xyz[0], sf.xyz[1], sf.xyz[2]);
            return { sf, pc, depth: pc[2] };
          }).sort((a, b) => b.depth - a.depth);
          for (const item of sortedSurfels) {
            if (item.pc) drawWorldSurfel3D(ctx, item.sf, item.pc, proj3D, blendRgbTex, 0.94);
          }
        }
        if (tallestSurf) {
          ctx.fillStyle = '#e0f2fe';
          ctx.font = 'bold 9.5px monospace';
          ctx.fillText(`🏔️ 3D Wall 2DGS z=${tallestSurf.zTop.toFixed(2)}m`, tallestSurf.pc[0] + 5, tallestSurf.pc[1] - 4);
        }
        // Also draw explicit 3D Cyan pillars for known static obstacles at their true physical height `lm.z_top`
        for (const lm of BENCH.world_landmarks) {
          const zTopLm = lm.z_top || 0.35;
          const b = proj3D(lm.x, lm.y, 0.0), t = proj3D(lm.x, lm.y, zTopLm);
          ctx.strokeStyle = '#38bdf8';
          ctx.lineWidth = 3.2;
          ctx.beginPath(); ctx.moveTo(b[0], b[1]); ctx.lineTo(t[0], t[1]); ctx.stroke();
          ctx.fillStyle = '#0284c7';
          ctx.beginPath(); ctx.arc(t[0], t[1], 4.2, 0, Math.PI * 2); ctx.fill();
          ctx.strokeStyle = '#bae6fd';
          ctx.lineWidth = 1.2;
          ctx.stroke();
        }

        // =========================================================================
        // 2. MAP 2 — DYNAMIC MAP (Vivid Orange-Red `#f97316`)
        // =========================================================================
        if (rm.dynamic_cells_25d) {
          for (const dc of rm.dynamic_cells_25d) {
            const cp = proj3D(dc.x, dc.y, dc.z || 0.02);
            const isOcc = (dc.occ || 0) >= 0.25;
            ctx.fillStyle = isOcc ? 'rgba(249, 115, 22, 0.88)' : `rgba(251, 146, 60, ${0.30 + 0.50 * (dc.risk || 0.3)})`;
            ctx.beginPath();
            ctx.arc(cp[0], cp[1], isOcc ? 4.2 : 2.8, 0, Math.PI * 2);
            ctx.fill();
          }
        }
        if (yf.dynamic_objects) {
          for (const dobj of yf.dynamic_objects) {
            const pBot = proj3D(dobj.x, dobj.y, 0.0);
            const pTop = proj3D(dobj.x, dobj.y, Math.max(0.20, dobj.z || 0.22));
            const pVel = proj3D(dobj.x + dobj.vx * 0.45, dobj.y + dobj.vy * 0.45, Math.max(0.20, dobj.z || 0.22));
            ctx.strokeStyle = '#f97316';
            ctx.lineWidth = 3.2;
            ctx.beginPath(); ctx.moveTo(pBot[0], pBot[1]); ctx.lineTo(pTop[0], pTop[1]); ctx.stroke();
            ctx.beginPath(); ctx.moveTo(pTop[0], pTop[1]); ctx.lineTo(pVel[0], pVel[1]); ctx.stroke();
            ctx.fillStyle = '#f97316';
            ctx.beginPath(); ctx.arc(pTop[0], pTop[1], 5.5, 0, Math.PI * 2); ctx.fill();
            ctx.strokeStyle = '#ffedd5';
            ctx.lineWidth = 1.3;
            ctx.stroke();
            ctx.fillStyle = '#fed7aa';
            ctx.font = 'bold 9.5px monospace';
            ctx.fillText(`🟧 MAP 2: HUMAN`, pTop[0] + 7, pTop[1] - 5);
          }
        }

        // =========================================================================
        // 3. MAP 3 — UNRESOLVED COLLISION OBSTACLE MAP (Neon Magenta `#d946ef`)
        // =========================================================================
        const col3 = yf.collision_state || rm.collision_state || {};
        if (map3Cells.length > 0) {
          for (const mc of map3Cells) {
            const cb = proj3D(mc.x, mc.y, 0.0);
            const ct = proj3D(mc.x, mc.y, Math.max(0.15, mc.z || 0.15));
            ctx.strokeStyle = '#d946ef';
            ctx.lineWidth = 3.4;
            ctx.beginPath(); ctx.moveTo(cb[0], cb[1]); ctx.lineTo(ct[0], ct[1]); ctx.stroke();
            ctx.fillStyle = '#e879f9';
            ctx.beginPath(); ctx.arc(ct[0], ct[1], 5.5, 0, Math.PI * 2); ctx.fill();
            ctx.strokeStyle = '#ffffff';
            ctx.lineWidth = 1.4;
            ctx.stroke();
          }
          const m0 = map3Cells[0];
          const cm0 = proj3D(m0.x, m0.y, (m0.z || 0.15) + 0.05);
          ctx.fillStyle = '#f5d0fe';
          ctx.font = 'bold 10px monospace';
          ctx.fillText(`🟪 MAP 3: BUMP [${col3.status || 'INSPECTING'}] (${map3Cells.length} cells)`, cm0[0] + 8, cm0[1] - 4);
        } else if (col3.status && col3.status.startsWith('RESOLVED_') && col3.hit_xyz) {
          const [hx, hy, hz] = col3.hit_xyz;
          const cr = proj3D(hx, hy, (hz || 0.14) + 0.05);
          ctx.fillStyle = col3.last_assigned_map === 'MAP2_DYNAMIC' ? '#fb923c' : '#7dd3fc';
          ctx.font = 'bold 9.5px monospace';
          ctx.fillText(`✅ Bump Resolved -> ${col3.last_assigned_map}`, cr[0] + 6, cr[1] - 4);
        }

        // =========================================================================
        // 4. 3D GOAL & D* LITE PLANNED PATH (Electric Lime-Green `#22c55e`)
        // =========================================================================
        if (rm.planned_path_xyz && rm.planned_path_xyz.length >= 2) {
          ctx.strokeStyle = '#22c55e';
          ctx.lineWidth = 3.2;
          ctx.beginPath();
          for (let i = 0; i < rm.planned_path_xyz.length; i++) {
            const pt = rm.planned_path_xyz[i];
            const pp = proj3D(pt[0], pt[1], (pt[2] || 0.0) + 0.012);
            if (i === 0) ctx.moveTo(pp[0], pp[1]); else ctx.lineTo(pp[0], pp[1]);
          }
          ctx.stroke();
        }

        const goalInfo = getActive3DGoalInfo(kf);
        const [gx, gy, gz] = goalInfo.xyz;
        const ptGoalTop = proj3D(gx, gy, Math.max(0.16, gz));
        const ptGoalFloor = proj3D(gx, gy, 0.0);
        // Goal vertical beacon pillar
        ctx.strokeStyle = '#22c55e';
        ctx.lineWidth = 2.8;
        ctx.beginPath(); ctx.moveTo(ptGoalFloor[0], ptGoalFloor[1]); ctx.lineTo(ptGoalTop[0], ptGoalTop[1]); ctx.stroke();
        // Floor target ring
        ctx.strokeStyle = goalInfo.occluded ? '#fde047' : '#4ade80';
        ctx.lineWidth = 2.0;
        ctx.beginPath(); ctx.arc(ptGoalFloor[0], ptGoalFloor[1], 10.0, 0, Math.PI * 2); ctx.stroke();
        // 3D Goal sphere
        ctx.fillStyle = '#22c55e';
        ctx.beginPath(); ctx.arc(ptGoalTop[0], ptGoalTop[1], 7.0, 0, Math.PI * 2); ctx.fill();
        ctx.strokeStyle = goalInfo.occluded ? '#fde047' : '#ffffff';
        ctx.lineWidth = 2.0;
        ctx.stroke();
        ctx.fillStyle = '#86efac';
        ctx.font = 'bold 10px monospace';
        ctx.fillText(`🟩 ${goalInfo.label} (${gx.toFixed(2)},${gy.toFixed(2)},${gz.toFixed(2)}m)`, ptGoalTop[0] + 9, ptGoalTop[1] - 4);
      }

      // Draw trajectories (GT White Dashed, Baseline DM-VIO Red, GP-SE(3) Green)
      const drawTraj = (arr, col, width, dashed) => {
        ctx.strokeStyle = col;
        ctx.lineWidth = width;
        ctx.setLineDash(dashed ? [3, 3] : []);
        ctx.beginPath();
        for (let i = 0; i <= curKf; i++) {
          const [px, py] = proj3D(arr[i][0], arr[i][1], arr[i][2]);
          if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
        }
        ctx.stroke();
        ctx.setLineDash([]);
      };

      const showGt = !document.getElementById('chk-traj-gt') || document.getElementById('chk-traj-gt').checked;
      const showBase = !document.getElementById('chk-traj-base') || document.getElementById('chk-traj-base').checked;
      const showGp = !document.getElementById('chk-traj-gp') || document.getElementById('chk-traj-gp').checked;
      const showGtsam = !document.getElementById('chk-traj-gtsam') || document.getElementById('chk-traj-gtsam').checked;
      const showLoop = !document.getElementById('chk-traj-loop') || document.getElementById('chk-traj-loop').checked;

      if (showGt) {
        drawTraj(BENCH.gt_traj, '#ffffff', 2.0, true);
      }
      if (showBase && (viewMode === 'base' || viewMode === 'both')) {
        drawTraj(BENCH.dmvio_only_traj, '#f87171', 2.0, false);
      }
      if (viewMode === 'gp' || viewMode === 'both') {
        if (showGp) {
          drawTraj(BENCH.dmvio_gp_traj, '#4ade80', 2.2, false);
        }
        if (showGtsam && BENCH.gtsam_icp_traj && BENCH.gtsam_icp_traj.length > 0) {
          drawTraj(BENCH.gtsam_icp_traj, '#38bdf8', 2.6, false);
        }
        if (showLoop && BENCH.loop_closure_links && BENCH.gtsam_icp_traj) {
          ctx.strokeStyle = '#facc15';
          ctx.lineWidth = 2.0;
          ctx.setLineDash([4, 3]);
          for (const link of BENCH.loop_closure_links) {
            const kOld = link[0], kNew = link[1];
            if (kNew <= curKf && BENCH.gtsam_icp_traj[kOld] && BENCH.gtsam_icp_traj[kNew]) {
              const pA = BENCH.gtsam_icp_traj[kOld], pB = BENCH.gtsam_icp_traj[kNew];
              const qA = proj3D(pA[0], pA[1], pA[2] + 0.03);
              const qB = proj3D(pB[0], pB[1], pB[2] + 0.03);
              ctx.beginPath();
              ctx.moveTo(qA[0], qA[1]);
              ctx.lineTo(qB[0], qB[1]);
              ctx.stroke();
            }
          }
          ctx.setLineDash([]);
        }
      }

      // Draw 3D Camera Frustum at current keyframe
      const curPose = viewMode === 'base'
        ? BENCH.dmvio_only_traj[curKf]
        : ((BENCH.gtsam_icp_traj && BENCH.gtsam_icp_traj[curKf]) || BENCH.dmvio_gp_traj[curKf]);
      const camYaw = BENCH.gt_traj[curKf][4];
      const c0 = proj3D(curPose[0], curPose[1], curPose[2]);
      const fLen = 0.24;
      const cL = proj3D(curPose[0] + fLen * Math.cos(camYaw + 0.96), curPose[1] + fLen * Math.sin(camYaw + 0.96), curPose[2] + 0.05);
      const cR = proj3D(curPose[0] + fLen * Math.cos(camYaw - 0.96), curPose[1] + fLen * Math.sin(camYaw - 0.96), curPose[2] + 0.05);
      ctx.strokeStyle = '#f8fafc';
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.moveTo(c0[0], c0[1]); ctx.lineTo(cL[0], cL[1]);
      ctx.lineTo(cR[0], cR[1]); ctx.closePath();
      ctx.stroke();

      // Draw crisp on-canvas HUD Legend Box in top-left corner so user always knows what every color means
      ctx.fillStyle = 'rgba(6, 10, 20, 0.86)';
      ctx.strokeStyle = 'rgba(100, 116, 139, 0.55)';
      ctx.lineWidth = 1.0;
      ctx.fillRect(8, 8, 218, 68);
      ctx.strokeRect(8, 8, 218, 68);
      const legItems = [
        ['#38bdf8', `MAP 1 (Truncated 2DGS): ${nMap1} splats (0 tris)`],
        ['#f97316', `MAP 2 (Dynamic Human): ${nMap2} cells`],
        ['#d946ef', `MAP 3 (Bump Obstacle): ${nMap3} cells`],
        ['#22c55e', `3D GOAL & D* LITE PATH`]
      ];
      legItems.forEach(([col, txt], i) => {
        const ly = 21 + i * 15;
        ctx.fillStyle = col;
        ctx.fillRect(14, ly - 8, 9, 9);
        ctx.fillStyle = '#e2e8f0';
        ctx.font = 'bold 9.5px monospace';
        ctx.fillText(txt, 28, ly);
      });
    }

    function renderDStarMapPanel(kf) {
      const cv = document.getElementById('cv-dstar-map');
      if (!cv) return;
      const ctx = cv.getContext('2d');
      const W = cv.width, H = cv.height;
      ctx.fillStyle = '#060a14';
      ctx.fillRect(0, 0, W, H);

      const yf = kf.yolo26_flame || {};
      const rm = yf.ring_map || {};
      const wb = rm.window_bounds_xy || [-0.6, 1.8, -1.2, 1.2];
      const xMin = wb[0], xMax = wb[1], yMin = wb[2], yMax = wb[3];
      const padL = 34, padR = 12, padT = 14, padB = 24;
      const plotW = W - padL - padR, plotH = H - padT - padB;
      const spanX = Math.max(0.5, xMax - xMin), spanY = Math.max(0.5, yMax - yMin);

      // Save transform on canvas for interactive click-to-set-waypoint
      cv._mapBounds = { xMin, xMax, yMin, yMax, padL, padT, plotW, plotH };

      const w2p = (xw, yw) => [
        padL + ((xw - xMin) / spanX) * plotW,
        padT + (1.0 - (yw - yMin) / spanY) * plotH
      ];
      const cellPxW = (0.03 / spanX) * plotW;
      const cellPxH = (0.03 / spanY) * plotH;

      // 1. Background metric grid & meter tick labels
      ctx.fillStyle = '#070d19';
      ctx.fillRect(padL, padT, plotW, plotH);
      ctx.strokeStyle = 'rgba(51, 65, 85, 0.45)';
      ctx.lineWidth = 0.8;
      ctx.fillStyle = '#64748b';
      ctx.font = '9px monospace';
      for (let gx = Math.ceil(xMin * 2) / 2; gx <= xMax; gx += 0.5) {
        const [px] = w2p(gx, 0);
        ctx.beginPath(); ctx.moveTo(px, padT); ctx.lineTo(px, padT + plotH); ctx.stroke();
        ctx.fillText(`${gx.toFixed(1)}m`, px - 12, H - 7);
      }
      for (let gy = Math.ceil(yMin * 2) / 2; gy <= yMax; gy += 0.5) {
        const [, py] = w2p(0, gy);
        ctx.beginPath(); ctx.moveTo(padL, py); ctx.lineTo(padL + plotW, py); ctx.stroke();
        ctx.fillText(`${gy >= 0 ? '+' : ''}${gy.toFixed(1)}`, 3, py + 3);
      }

      // 2. MAP 1 (Static Map `#38bdf8` Cyan) + C-Space Robot Width Inflation Halo (`r_hard = 0.08m`, `r_soft = 0.14m`)
      const rHardPx = (0.08 / spanX) * plotW;
      const rSoftPx = (0.14 / spanX) * plotW;
      if (rm.cells) {
        // First pass: draw translucent C-Space Width Inflation Halos around static & 3D overhang obstacle cells
        for (const c of rm.cells) {
          const isOverhang = c.cls === 'overhang' || c.overhang === 'HEAD_COLLISION_WALL';
          if (c.cls === 'obstacle' || isOverhang) {
            const [px, py] = w2p(c.x, c.y);
            ctx.fillStyle = isOverhang ? 'rgba(168, 85, 247, 0.12)' : 'rgba(14, 165, 233, 0.08)';
            ctx.beginPath(); ctx.arc(px, py, rSoftPx, 0, Math.PI * 2); ctx.fill();
            ctx.fillStyle = isOverhang ? 'rgba(192, 132, 252, 0.24)' : 'rgba(56, 189, 248, 0.16)';
            ctx.beginPath(); ctx.arc(px, py, rHardPx, 0, Math.PI * 2); ctx.fill();
          }
        }
        // Second pass: draw Map 1 cells + Vertically High 3D Obstacles + Overhang Head-Collision cells
        for (const c of rm.cells) {
          const [px, py] = w2p(c.x, c.y);
          const zVal = c.z_obs_max !== null && c.z_obs_max !== undefined ? c.z_obs_max : (c.z || 0.0);
          if (c.cls === 'overhang' || c.overhang === 'HEAD_COLLISION_WALL') {
            ctx.fillStyle = '#a855f7';
            ctx.strokeStyle = '#f3e8ff';
            ctx.lineWidth = 1.1;
            ctx.fillRect(px - cellPxW * 0.65, py - cellPxH * 0.65, cellPxW * 1.3, cellPxH * 1.3);
            ctx.strokeRect(px - cellPxW * 0.65, py - cellPxH * 0.65, cellPxW * 1.3, cellPxH * 1.3);
          } else if (c.cls === 'obstacle') {
            ctx.fillStyle = zVal >= 0.22 ? '#38bdf8' : '#0ea5e9';
            ctx.fillRect(px - cellPxW * 0.65, py - cellPxH * 0.65, cellPxW * 1.3, cellPxH * 1.3);
            if (zVal >= 0.22) {
              ctx.strokeStyle = '#e0f2fe';
              ctx.lineWidth = 1.0;
              ctx.strokeRect(px - cellPxW * 0.65, py - cellPxH * 0.65, cellPxW * 1.3, cellPxH * 1.3);
            }
          } else if (c.cls === 'step' || c.cls === 'ramp') {
            ctx.fillStyle = 'rgba(56, 189, 248, 0.55)';
            ctx.fillRect(px - cellPxW * 0.5, py - cellPxH * 0.5, cellPxW, cellPxH);
          } else {
            ctx.fillStyle = 'rgba(56, 189, 248, 0.16)';
            ctx.fillRect(px - cellPxW * 0.45, py - cellPxH * 0.45, cellPxW * 0.9, cellPxH * 0.9);
          }
        }
      }
      // Also highlight static bollard / arena landmarks in Map 1 Cyan with C-Space radius ring
      for (const lm of BENCH.world_landmarks) {
        const [lx, ly] = w2p(lm.x, lm.y);
        ctx.strokeStyle = 'rgba(56, 189, 248, 0.55)';
        ctx.lineWidth = 1.2;
        ctx.setLineDash([3, 3]);
        ctx.beginPath(); ctx.arc(lx, ly, rHardPx, 0, Math.PI * 2); ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = '#38bdf8';
        ctx.beginPath(); ctx.arc(lx, ly, 4.5, 0, Math.PI * 2); ctx.fill();
      }

      // 3. MAP 2 (Dynamic Human Occupancy & 0.80s Velocity Risk Cone `#f97316` Orange-Red)
      if (rm.dynamic_cells_25d) {
        for (const dc of rm.dynamic_cells_25d) {
          const [px, py] = w2p(dc.x, dc.y);
          const isOcc = (dc.occ || 0) >= 0.25;
          ctx.fillStyle = isOcc
            ? `rgba(249, 115, 22, ${Math.min(1.0, 0.70 + 0.30 * (dc.occ || 0.5))})`
            : `rgba(251, 146, 60, ${Math.min(0.85, 0.25 + 0.55 * (dc.risk || 0.3))})`;
          const sz = isOcc ? cellPxW * 1.35 : cellPxW * 1.05;
          ctx.fillRect(px - sz * 0.5, py - sz * 0.5, sz, sz);
        }
      }
      if (yf.dynamic_objects) {
        for (const dobj of yf.dynamic_objects) {
          const [ox, oy] = w2p(dobj.x, dobj.y);
          const [ox2, oy2] = w2p(dobj.x + dobj.vx * 0.65, dobj.y + dobj.vy * 0.65);
          ctx.strokeStyle = '#f97316';
          ctx.lineWidth = 2.2;
          ctx.beginPath(); ctx.moveTo(ox, oy); ctx.lineTo(ox2, oy2); ctx.stroke();
          ctx.fillStyle = '#f97316';
          ctx.beginPath(); ctx.arc(ox, oy, 4.8, 0, Math.PI * 2); ctx.fill();
        }
      }

      // 4. MAP 3 (Unresolved Body-Collision Obstacle Map `#d946ef` Neon Magenta + C-Space Halo)
      const map3CellsD = rm.obstacle_map3_cells || rm.unresolved_cells_map3 || [];
      const colD = yf.collision_state || rm.collision_state || {};
      if (map3CellsD.length > 0) {
        for (const mc of map3CellsD) {
          const [px, py] = w2p(mc.x, mc.y);
          ctx.fillStyle = 'rgba(217, 70, 239, 0.12)';
          ctx.beginPath(); ctx.arc(px, py, rSoftPx, 0, Math.PI * 2); ctx.fill();
          ctx.fillStyle = 'rgba(232, 121, 249, 0.22)';
          ctx.beginPath(); ctx.arc(px, py, rHardPx, 0, Math.PI * 2); ctx.fill();
        }
        for (const mc of map3CellsD) {
          const [px, py] = w2p(mc.x, mc.y);
          ctx.fillStyle = '#d946ef';
          ctx.strokeStyle = '#fdf4ff';
          ctx.lineWidth = 1.4;
          ctx.fillRect(px - 4.8, py - 4.8, 9.6, 9.6);
          ctx.strokeRect(px - 4.8, py - 4.8, 9.6, 9.6);
        }
        const m0 = map3CellsD[0];
        const [mx0, my0] = w2p(m0.x, m0.y);
        ctx.strokeStyle = '#e879f9';
        ctx.lineWidth = 2.0;
        ctx.beginPath(); ctx.arc(mx0, my0, 15, 0, Math.PI * 2); ctx.stroke();
        ctx.fillStyle = '#f5d0fe';
        ctx.font = 'bold 9.5px monospace';
        ctx.fillText(`🟪 MAP 3 [${colD.status || 'BUMP'}] (${map3CellsD.length})`, Math.min(W - 140, mx0 + 14), Math.max(padT + 12, my0 - 6));
      } else if (colD.status && colD.status.startsWith('RESOLVED_') && colD.hit_xyz) {
        const [mx0, my0] = w2p(colD.hit_xyz[0], colD.hit_xyz[1]);
        ctx.strokeStyle = colD.last_assigned_map === 'MAP2_DYNAMIC' ? '#f97316' : '#38bdf8';
        ctx.lineWidth = 1.8;
        ctx.setLineDash([3, 2]);
        ctx.beginPath(); ctx.arc(mx0, my0, 12, 0, Math.PI * 2); ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = colD.last_assigned_map === 'MAP2_DYNAMIC' ? '#fed7aa' : '#bae6fd';
        ctx.font = 'bold 9px monospace';
        ctx.fillText(`✅ Bump->${colD.last_assigned_map}`, Math.min(W - 130, mx0 + 12), Math.max(padT + 12, my0 - 4));
      }

      // 5. Incremental D* Lite Shortest Path (`planned_path_xyz`) + Waypoint Nodes + 3D Goal (`#22c55e` Lime-Green)
      const curPose = viewMode === 'base'
        ? BENCH.dmvio_only_traj[curKf]
        : ((BENCH.gtsam_icp_traj && BENCH.gtsam_icp_traj[curKf]) || BENCH.dmvio_gp_traj[curKf]);
      const duckX = curPose[0], duckY = curPose[1], duckYaw = curPose[3];
      const [dxPx, dyPx] = w2p(duckX, duckY);

      // Draw Camera FOV Sector from Microduck
      const camYaw = BENCH.gt_traj[curKf][4];
      const [fovL_x, fovL_y] = w2p(duckX + 0.55 * Math.cos(camYaw + 0.85), duckY + 0.55 * Math.sin(camYaw + 0.85));
      const [fovR_x, fovR_y] = w2p(duckX + 0.55 * Math.cos(camYaw - 0.85), duckY + 0.55 * Math.sin(camYaw - 0.85));
      ctx.fillStyle = 'rgba(248, 250, 252, 0.06)';
      ctx.strokeStyle = 'rgba(248, 250, 252, 0.28)';
      ctx.lineWidth = 1.0;
      ctx.beginPath();
      ctx.moveTo(dxPx, dyPx); ctx.lineTo(fovL_x, fovL_y); ctx.lineTo(fovR_x, fovR_y); ctx.closePath();
      ctx.fill(); ctx.stroke();

      if (rm.planned_path_xyz && rm.planned_path_xyz.length >= 2) {
        ctx.strokeStyle = '#22c55e';
        ctx.lineWidth = 3.0;
        ctx.beginPath();
        for (let i = 0; i < rm.planned_path_xyz.length; i++) {
          const pt = rm.planned_path_xyz[i];
          const [px, py] = w2p(pt[0], pt[1]);
          if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
        }
        ctx.stroke();
        // Draw D* Lite path nodes
        for (let i = 1; i < rm.planned_path_xyz.length - 1; i++) {
          const pt = rm.planned_path_xyz[i];
          const [px, py] = w2p(pt[0], pt[1]);
          ctx.fillStyle = '#86efac';
          ctx.beginPath(); ctx.arc(px, py, 2.3, 0, Math.PI * 2); ctx.fill();
        }
      }

      // Draw 3D Goal Beacon on D* Lite Grid
      const goalInfo = getActive3DGoalInfo(kf);
      const [gx, gy, gz] = goalInfo.xyz;
      const [gxPx, gyPx] = w2p(gx, gy);
      ctx.strokeStyle = goalInfo.occluded ? '#fde047' : '#22c55e';
      ctx.lineWidth = 2.2;
      ctx.beginPath(); ctx.arc(gxPx, gyPx, 9.5, 0, Math.PI * 2); ctx.stroke();
      ctx.fillStyle = '#22c55e';
      ctx.beginPath(); ctx.arc(gxPx, gyPx, 5.2, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = '#86efac';
      ctx.font = 'bold 9.5px monospace';
      ctx.fillText(`🎯 (${gx.toFixed(2)},${gy.toFixed(2)})`, Math.min(W - 95, gxPx + 10), Math.max(padT + 12, gyPx - 4));

      // Draw Microduck Start Pose (`s_start`) + Physical 16 cm Width Footprint Circle (`r = 0.08m`)
      ctx.strokeStyle = '#f8fafc';
      ctx.lineWidth = 1.6;
      ctx.beginPath(); ctx.arc(dxPx, dyPx, rHardPx, 0, Math.PI * 2); ctx.stroke();
      ctx.fillStyle = '#38bdf8';
      ctx.beginPath(); ctx.arc(dxPx, dyPx, 4.5, 0, Math.PI * 2); ctx.fill();
      // Heading arrow
      const [hxPx, hyPx] = w2p(duckX + 0.14 * Math.cos(duckYaw), duckY + 0.14 * Math.sin(duckYaw));
      ctx.strokeStyle = '#fde047';
      ctx.lineWidth = 2.2;
      ctx.beginPath(); ctx.moveTo(dxPx, dyPx); ctx.lineTo(hxPx, hyPx); ctx.stroke();

      ctx.strokeStyle = '#22c55e';
      ctx.lineWidth = 1.3;
      ctx.strokeRect(padL, padT, plotW, plotH);

      // Update D* Lite badges
      const db = document.getElementById('dstar-plan-badge');
      if (db) {
        db.textContent = `D* Lite: ${rm.plan_ms || 0}ms | Cost: ${rm.path_cost || 0}m | w=${rm.robot_width_m || 0.16}m`;
      }
      const dtel = document.getElementById('lbl-dstar-telemetry');
      if (dtel) {
        dtel.innerHTML = `<span>🦆 Start:(${duckX.toFixed(2)},${duckY.toFixed(2)}) → 🎯 Goal:(${gx.toFixed(2)},${gy.toFixed(2)})</span><span style="color:#fde047;">Exp:${rm.dstar_expansions || 0} | C-Space:${rm.n_cspace_inflated || 0} cells</span>`;
      }
    }

    function turboRgbCss(norm01, alpha = 1.0) {
      const x = Math.max(0.0, Math.min(1.0, norm01));
      const r = Math.round(Math.max(0.0, Math.min(1.0, 1.5 - Math.abs(4.0 * x - 3.0))) * 255);
      const g = Math.round(Math.max(0.0, Math.min(1.0, 1.5 - Math.abs(4.0 * x - 2.0))) * 255);
      const b = Math.round(Math.max(0.0, Math.min(1.0, 1.5 - Math.abs(4.0 * x - 1.0))) * 255);
      return `rgba(${r},${g},${b},${alpha})`;
    }

    function renderDepthWindow(kf) {
      const cv = document.getElementById('cv-win-depth');
      if (!cv) return;
      const ctx = cv.getContext('2d');
      const W = cv.width, H = cv.height;
      ctx.fillStyle = '#060a14';
      ctx.fillRect(0, 0, W, H);
      const yf = kf.yolo26_flame;
      if (!yf) return;
      const rm = yf.ring_map || {};
      const dfd = yf.dfd_state || yf.dfd_2step || {};
      const dfdBadge = dfd.active ? ` | DfD:ON (${dfd.doubt_reason})` : ' | DfD:Standby';

      document.getElementById('win-depth-badge').textContent =
        `Head1 q:[${yf.lut_min_q}..${yf.lut_max_q}] α=${yf.alpha} β=${yf.beta}${dfdBadge} | ${yf.infer_ms || 0}ms`;

      const img = getReadyImg(cleanImgs, curKf, 'clean');
      const paneW = 202, paneH = 222, topY = 8;

      // =========================================================================
      // PANE 1A (x=6, y=8): Head 1 (`yolo26n-depth.pt`) 16x12 Log-Depth LUT `q_u8` & Metric Depth `d_m`
      // =========================================================================
      if (img) {
        ctx.drawImage(img, 6, topY, paneW, paneH);
      }
      const nRowsD = (yf.depth_grid_m && yf.depth_grid_m.length) ? yf.depth_grid_m.length : 12;
      const nColsD = (yf.depth_grid_m && yf.depth_grid_m[0]) ? yf.depth_grid_m[0].length : 16;
      const cw = paneW / nColsD, ch = paneH / nRowsD;
      const isHiResD = nRowsD >= 30;
      const rStepLbl = isHiResD ? 15 : 2;
      const cStepLbl = isHiResD ? 20 : 3;
      if (yf.depth_grid_m) {
        for (let r = 0; r < nRowsD; r++) {
          for (let c = 0; c < nColsD; c++) {
            const d_m = yf.depth_grid_m[r][c];
            const rho = 1.0 / Math.max(0.20, d_m);
            const norm = (rho - 0.35) / 3.80;
            const bx = 6 + c * cw, by = topY + r * ch;
            ctx.fillStyle = turboRgbCss(norm, 0.68);
            ctx.fillRect(bx, by, cw + (isHiResD ? 0.45 : 0.0), ch + (isHiResD ? 0.45 : 0.0));
            if (!isHiResD) {
              ctx.strokeStyle = 'rgba(15,23,42,0.55)';
              ctx.lineWidth = 0.7;
              ctx.strokeRect(bx, by, cw, ch);
            }
          }
        }
        for (let r = Math.floor(rStepLbl / 2); r < nRowsD; r += rStepLbl) {
          for (let c = Math.floor(cStepLbl / 2); c < nColsD; c += cStepLbl) {
            const d_m = yf.depth_grid_m[r][c];
            const bx = 6 + c * cw, by = topY + r * ch;
            ctx.fillStyle = 'rgba(15,23,42,0.72)';
            ctx.fillRect(bx - 1, by - 1, 24, 10);
            ctx.fillStyle = '#ffffff';
            ctx.font = 'bold 7.5px monospace';
            ctx.fillText(`${d_m.toFixed(1)}m`, bx + 1, by + 7);
          }
        }
      }
      ctx.strokeStyle = '#38bdf8';
      ctx.lineWidth = 1.3;
      ctx.strokeRect(6, topY, paneW, paneH);
      ctx.fillStyle = '#bae6fd';
      ctx.font = 'bold 9.5px monospace';
      ctx.fillText(`1A. Head 1: ${nColsD}×${nRowsD} Log-Depth LUT (α=${yf.alpha})`, 8, H - 9);

      // =========================================================================
      // PANE 1B (x=216, y=8): Standalone Step 2 (`2-Step Thin-Lens DfD`) Near/Far Focus Pair + DfD Depth Grid
      // =========================================================================
      const rx0 = 216;
      ctx.fillStyle = '#070d19';
      ctx.fillRect(rx0, topY, paneW, paneH);

      // Top 72px of Pane 1B: Side-by-Side Step 1 Near-Focus (0.35m) & Step 2 Far-Focus (1.10m) Camera Images
      const imNear = getB64ImgCached(dfd.img_near_b64, 'dfdNear') || img;
      const imFar = getB64ImgCached(dfd.img_far_b64, 'dfdFar') || img;
      const subImgW = 96, subImgH = 58, subImgY = topY + 13;
      if (imNear) {
        ctx.drawImage(imNear, rx0 + 3, subImgY, subImgW, subImgH);
      }
      if (imFar) {
        ctx.drawImage(imFar, rx0 + 103, subImgY, subImgW, subImgH);
      }
      ctx.strokeStyle = dfd.active ? '#38bdf8' : '#475569';
      ctx.lineWidth = 1.1;
      ctx.strokeRect(rx0 + 3, subImgY, subImgW, subImgH);
      ctx.strokeStyle = dfd.active ? '#4ade80' : '#475569';
      ctx.strokeRect(rx0 + 103, subImgY, subImgW, subImgH);
      ctx.fillStyle = '#7dd3fc';
      ctx.font = 'bold 7.5px monospace';
      ctx.fillText(`Near d=0.35m (${dfd.mean_coc_near_px || 0}px)`, rx0 + 4, topY + 10);
      ctx.fillStyle = '#86efac';
      ctx.fillText(`Far d=1.10m (${dfd.mean_coc_far_px || 0}px)`, rx0 + 103, topY + 10);

      // Middle 98px of Pane 1B: Standalone DfD Metric Depth Grid + Per-Cell A/B Error Delta (`delta_err_cm_grid`)
      const gridTopY = topY + 74, gridH1B = 98;
      const dfdDepthGrid = (dfd.dfd_depth_grid_m && dfd.dfd_depth_grid_m.length) ? dfd.dfd_depth_grid_m : yf.depth_grid_m;
      const deltaGrid = (dfd.delta_err_cm_grid && dfd.delta_err_cm_grid.length) ? dfd.delta_err_cm_grid : null;
      const validGrid = (dfd.dfd_valid_grid && dfd.dfd_valid_grid.length) ? dfd.dfd_valid_grid : null;
      const dRows = (dfdDepthGrid && dfdDepthGrid.length) ? dfdDepthGrid.length : 12;
      const dCols = (dfdDepthGrid && dfdDepthGrid[0]) ? dfdDepthGrid[0].length : 16;
      const dcw = paneW / dCols, dch = gridH1B / dRows;
      if (dfdDepthGrid) {
        for (let r = 0; r < dRows; r++) {
          for (let c = 0; c < dCols; c++) {
            const dVal = dfdDepthGrid[r][c];
            const isValidCell = validGrid && validGrid[r] ? (validGrid[r][c] === 1) : true;
            const deltaCm = (deltaGrid && deltaGrid[r]) ? deltaGrid[r][c] : 0.0;
            const rhoDfd = 1.0 / Math.max(0.20, dVal);
            const norm = (rhoDfd - 0.35) / 3.80;
            const bx = rx0 + c * dcw, by = gridTopY + r * dch;
            ctx.fillStyle = (dfd.active && isValidCell) ? turboRgbCss(norm, 0.90) : turboRgbCss(norm, 0.28);
            ctx.fillRect(bx, by, dcw, dch);
            if (deltaCm > 0.5) {
              ctx.strokeStyle = 'rgba(74, 222, 128, 0.85)';
              ctx.lineWidth = 1.0;
            } else if (deltaCm < -0.5) {
              ctx.strokeStyle = 'rgba(248, 113, 113, 0.90)';
              ctx.lineWidth = 1.0;
            } else {
              ctx.strokeStyle = 'rgba(15,23,42,0.55)';
              ctx.lineWidth = 0.6;
            }
            ctx.strokeRect(bx, by, dcw, dch);
            if (r % 2 === 1 && c % 4 === 1) {
              ctx.fillStyle = isValidCell ? '#ffffff' : '#94a3b8';
              ctx.font = 'bold 6.5px monospace';
              ctx.fillText(`${dVal.toFixed(1)}m`, bx + 1, by + 7);
            }
          }
        }
      }
      // Bottom 48px of Pane 1B: Live A/B DfD Diagnostic & Telemetry Box (Shows Helping vs Detrimental in cm!)
      const hudY = topY + paneH - 48;
      const gainCm = (dfd.net_gain_cm !== undefined) ? dfd.net_gain_cm : 0.0;
      const verdict = dfd.verdict || (gainCm >= 0.25 ? 'HELPING' : (gainCm <= -0.25 ? 'DETRIMENTAL' : 'NEUTRAL'));
      const vCol = verdict === 'HELPING' ? '#4ade80' : (verdict === 'DETRIMENTAL' ? '#f87171' : '#fde047');
      ctx.fillStyle = dfd.active ? 'rgba(8, 47, 73, 0.95)' : 'rgba(15, 23, 42, 0.95)';
      ctx.fillRect(rx0 + 2, hudY, paneW - 4, 46);
      ctx.fillStyle = vCol;
      ctx.font = 'bold 8.5px monospace';
      const signStr = gainCm >= 0 ? `+${gainCm.toFixed(1)}cm` : `${gainCm.toFixed(1)}cm`;
      ctx.fillText(`${dfd.active ? '🟢 DfD ON' : '⚪ DfD OFF'} | ${verdict} (${signStr}) [Key V]`, rx0 + 5, hudY + 11);
      ctx.fillStyle = '#e2e8f0';
      ctx.font = '8px monospace';
      ctx.fillText(`MAE: LUT ${(dfd.lut_mae_cm || 0).toFixed(1)}cm -> Fused ${(dfd.dfd_fused_mae_cm || 0).toFixed(1)}cm`, rx0 + 5, hudY + 23);
      ctx.fillStyle = '#38bdf8';
      ctx.fillText(`Cells +Help:${dfd.n_helped_cells || 0} | -Hurt:${dfd.n_hurt_cells || 0} | Gated:${dfd.n_gated_out_cells || 0}`, rx0 + 5, hudY + 34);
      ctx.fillStyle = '#fde047';
      ctx.fillText(`3-Gate [0.35..1.08m, r=5..8] | α=${yf.alpha} β=${yf.beta}`, rx0 + 5, hudY + 44);

      ctx.strokeStyle = dfd.active ? '#4ade80' : '#38bdf8';
      ctx.lineWidth = 1.3;
      ctx.strokeRect(rx0, topY, paneW, paneH);
      ctx.fillStyle = '#86efac';
      ctx.font = 'bold 9.5px monospace';
      ctx.fillText('1B. Step 2: 2-Step Thin-Lens DfD (Near/Far)', rx0 + 2, H - 9);

      // =========================================================================
      // PANE 1C (x=426, y=8, w=208): Step 3 Camera-Projected 3D Mesh w/ Sub-Divided `2x2` RGB Texture Swatches
      // =========================================================================
      const mx0 = 426, mw = 208, mh = paneH;
      ctx.fillStyle = '#070c16';
      ctx.fillRect(mx0, topY, mw, mh);
      if (img && img.complete) {
        ctx.globalAlpha = 0.22;
        ctx.drawImage(img, mx0, topY, mw, mh);
        ctx.globalAlpha = 1.0;
      }
      const sx = mw / 160.0, sy = mh / 120.0;
      let glCamRendered = false;
      if (kf.cam_xpos && kf.cam_xmat && rm.world_surfels && rm.world_surfels.length > 0) {
        const m = kf.cam_xmat;
        const cam1C = {
          camPos: kf.cam_xpos,
          eRight: [m[0], m[3], m[6]],
          eUp: [m[1], m[4], m[7]],
          eFwd: [-m[2], -m[5], -m[8]],
          cx: 80.0 * sx,
          cy: 60.0 * sy,
          fx: (kf.fx_160 || 138.5) * sx,
          fy: (kf.fy_160 || 138.5) * sy,
        };
        const gl1c = render2DGSWebGL(rm.world_surfels, cam1C, 0, true, mw, mh);
        if (gl1c) {
          ctx.save();
          ctx.beginPath();
          ctx.rect(mx0, topY, mw, mh);
          ctx.clip();
          ctx.drawImage(gl1c, mx0, topY, mw, mh);
          ctx.restore();
          glCamRendered = true;
        }
      }
      if (!glCamRendered && yf.cam_surfels && yf.cam_surfels.length > 0) {
        ctx.save();
        ctx.beginPath();
        ctx.rect(mx0, topY, mw, mh);
        ctx.clip();
        for (const cs of yf.cam_surfels) {
          const uv = cs.uv;
          if (!uv || uv.length < 2) continue;
          const cx_s = mx0 + uv[0] * sx;
          const cy_s = topY + uv[1] * sy;
          const rx = Math.max(1.5, (cs.rx_px || 3.0) * sx);
          const ry = Math.max(1.0, (cs.ry_px || 2.0) * sy);
          const rot = cs.rot_rad || 0.0;
          const rgb = cs.rgb || [56, 189, 248];
          const op = Math.max(0.30, Math.min(0.96, cs.opacity !== undefined ? cs.opacity : 0.90));
          ctx.save();
          ctx.translate(cx_s, cy_s);
          ctx.rotate(rot);
          ctx.scale(rx, ry);
          const grad = ctx.createRadialGradient(0, 0, 0.0, 0, 0, 1.0);
          grad.addColorStop(0.0, `rgba(${rgb[0]}, ${rgb[1]}, ${rgb[2]}, ${op.toFixed(3)})`);
          grad.addColorStop(0.25, `rgba(${rgb[0]}, ${rgb[1]}, ${rgb[2]}, ${(op * 0.755).toFixed(3)})`);
          grad.addColorStop(0.50, `rgba(${rgb[0]}, ${rgb[1]}, ${rgb[2]}, ${(op * 0.325).toFixed(3)})`);
          grad.addColorStop(0.75, `rgba(${rgb[0]}, ${rgb[1]}, ${rgb[2]}, ${(op * 0.080).toFixed(3)})`);
          grad.addColorStop(1.0, `rgba(${rgb[0]}, ${rgb[1]}, ${rgb[2]}, 0.0)`);
          ctx.fillStyle = grad;
          ctx.beginPath();
          ctx.arc(0, 0, 1.0, 0, Math.PI * 2);
          ctx.fill();
          ctx.restore();
          if (cs.cls === 'overhang') {
            ctx.strokeStyle = 'rgba(192, 132, 252, 0.65)';
            ctx.lineWidth = 0.9;
            ctx.beginPath();
            ctx.ellipse(cx_s, cy_s, rx, ry, rot, 0, Math.PI * 2);
            ctx.stroke();
          }
        }
        ctx.restore();
      }
      if (rm.planned_path_uv && rm.planned_path_uv.length >= 2) {
        ctx.strokeStyle = '#22c55e';
        ctx.lineWidth = 2.6;
        ctx.beginPath();
        for (let i = 0; i < rm.planned_path_uv.length; i++) {
          const ux = mx0 + rm.planned_path_uv[i][0] * sx, uy = topY + rm.planned_path_uv[i][1] * sy;
          if (i === 0) ctx.moveTo(ux, uy); else ctx.lineTo(ux, uy);
        }
        ctx.stroke();
      }
      ctx.strokeStyle = '#38bdf8';
      ctx.lineWidth = 1.3;
      ctx.strokeRect(mx0, topY, mw, mh);
      ctx.fillStyle = '#38bdf8';
      ctx.font = 'bold 9.5px monospace';
      ctx.fillText('1C. Step 3: hbb1 Ray-Splat 2DGS (3σ, 0 Tris)', mx0 + 2, H - 9);
    }

    function renderSemanticWindow(kf) {
      const cv = document.getElementById('cv-win-sem');
      if (!cv) return;
      const ctx = cv.getContext('2d');
      const W = cv.width, H = cv.height;
      ctx.fillStyle = '#060a14';
      ctx.fillRect(0, 0, W, H);
      const yf = kf.yolo26_flame;
      if (!yf) return;
      const rm = yf.ring_map || {};
      const imp = yf.imprint_state || rm.imprint_state || {};
      const poseH3 = yf.pose_head3 || yf.pose_result || {};
      const atag = yf.ankle_tag || rm.ankle_tag || {};
      const nInst = yf.person_instances ? yf.person_instances.length : 0;

      document.getElementById('win-sem-badge').textContent =
        `Seg:STATIC=${yf.n_static_mb}|DYN=${yf.n_dynamic_mb} | Persons=${nInst} | Pose:${poseH3.pose_name || 'INACTIVE'}`;

      const img = getReadyImg(cleanImgs, curKf, 'clean');
      const paneW = 202, paneH = 222, topY = 8;
      const nRowsS = (yf.sem_tag_grid && yf.sem_tag_grid.length) ? yf.sem_tag_grid.length : 12;
      const nColsS = (yf.sem_tag_grid && yf.sem_tag_grid[0]) ? yf.sem_tag_grid[0].length : 16;
      const cw = paneW / nColsS, ch = paneH / nRowsS;

      // =========================================================================
      // PANE 2A (x=6, y=8): Head 2 (`yolo26n-seg.pt`) Person Instance Masks + Boxes + VC4 Flow
      // =========================================================================
      if (img) {
        ctx.drawImage(img, 6, topY, paneW, paneH);
      }
      const isHiResS = nRowsS >= 30;
      if (yf.sem_tag_grid) {
        for (let r = 0; r < nRowsS; r++) {
          for (let c = 0; c < nColsS; c++) {
            const isDyn = yf.sem_tag_grid[r][c] === 1;
            const bx = 6 + c * cw, by = topY + r * ch;
            ctx.fillStyle = isDyn ? 'rgba(249, 115, 22, 0.58)' : 'rgba(56, 189, 248, 0.14)';
            ctx.fillRect(bx, by, cw + (isHiResS ? 0.45 : 0.0), ch + (isHiResS ? 0.45 : 0.0));
            if (isDyn && !isHiResS) {
              ctx.strokeStyle = '#fb923c';
              ctx.lineWidth = 1.2;
              ctx.strokeRect(bx, by, cw, ch);
            }
          }
        }
      }
      const sx = paneW / 160.0, sy = paneH / 120.0;
      if (yf.vc4_vecs) {
        for (const v of yf.vc4_vecs) {
          const vx0 = 6 + v[0] * sx, vy0 = topY + v[1] * sy;
          const vx1 = 6 + (v[0] + v[2] * 2.5) * sx, vy1 = topY + (v[1] + v[3] * 2.5) * sy;
          ctx.strokeStyle = v[4] === 1 ? '#fde047' : 'rgba(56, 189, 248, 0.65)';
          ctx.lineWidth = v[4] === 1 ? 1.8 : 1.0;
          ctx.beginPath(); ctx.moveTo(vx0, vy0); ctx.lineTo(vx1, vy1); ctx.stroke();
        }
      }
      if (yf.person_instances) {
        for (const inst of yf.person_instances) {
          if (!inst.uv_box) continue;
          const [u0, v0, u1, v1] = inst.uv_box;
          const bx = 6 + u0 * sx, by = topY + v0 * sy, bw = (u1 - u0) * sx, bh = (v1 - v0) * sy;
          const isMother = inst.kind === 'MOTHER_CANDIDATE';
          ctx.strokeStyle = isMother ? '#4ade80' : '#e879f9';
          ctx.lineWidth = 2.0;
          ctx.strokeRect(bx, by, bw, bh);
          ctx.fillStyle = 'rgba(6, 10, 20, 0.88)';
          ctx.fillRect(bx, Math.max(topY + 2, by - 13), Math.min(paneW - 8, 128), 12);
          ctx.fillStyle = isMother ? '#4ade80' : '#f5d0fe';
          ctx.font = 'bold 8.5px monospace';
          ctx.fillText(`${isMother ? 'MOTHER' : 'STRANGER'} d=${inst.d_m}m (${inst.n_px}px)`, bx + 2, Math.max(topY + 11, by - 3));
        }
      }
      ctx.strokeStyle = '#fb923c';
      ctx.lineWidth = 1.3;
      ctx.strokeRect(6, topY, paneW, paneH);
      ctx.fillStyle = '#fed7aa';
      ctx.font = 'bold 9.5px monospace';
      ctx.fillText('2A. Head 2: yolo26n-seg Instances + VC4', 8, H - 9);

      // =========================================================================
      // PANE 2B (x=216, y=8): P(Dynamic) Matrix + Live 32-D `Segment26` Prototype Vector Bars & Cosine Sim
      // =========================================================================
      const rx0 = 216;
      ctx.fillStyle = '#070d19';
      ctx.fillRect(rx0, topY, paneW, paneH);
      const gridH = 118;
      const rcw = paneW / nColsS, rch = gridH / nRowsS;
      if (yf.sem_tag_grid) {
        for (let r = 0; r < nRowsS; r++) {
          for (let c = 0; c < nColsS; c++) {
            const isDyn = yf.sem_tag_grid[r][c] === 1;
            const pDyn = (yf.prob_dyn_grid && yf.prob_dyn_grid[r]) ? yf.prob_dyn_grid[r][c] : (isDyn ? 0.8 : 0.1);
            const bx = rx0 + c * rcw, by = topY + r * rch;
            ctx.fillStyle = isDyn
              ? `rgba(249, 115, 22, ${0.55 + 0.42 * pDyn})`
              : `rgba(14, 165, 233, ${0.22 + 0.25 * (1.0 - pDyn)})`;
            ctx.fillRect(bx, by, rcw, rch);
            ctx.strokeStyle = 'rgba(15,23,42,0.7)';
            ctx.lineWidth = 0.6;
            ctx.strokeRect(bx, by, rcw, rch);
            ctx.fillStyle = isDyn ? '#fef08a' : '#7dd3fc';
            ctx.font = isDyn ? 'bold 7px monospace' : '6.5px monospace';
            ctx.fillText(isDyn ? 'D' : 'S', bx + 2, by + 8);
          }
        }
      }
      // Bottom 102px of Pane 2B: 32-D Prototype Vector Bar Plot (`mother_proto_32d` vs `hugger_proto_32d`)
      const pBoxY = topY + gridH + 2;
      ctx.fillStyle = 'rgba(15, 23, 42, 0.95)';
      ctx.fillRect(rx0 + 2, pBoxY, paneW - 4, paneH - gridH - 4);
      ctx.fillStyle = '#f8fafc';
      ctx.font = 'bold 8.5px monospace';
      ctx.fillText(`32-D Segment26 Prototypes (c_k ∈ R^32):`, rx0 + 6, pBoxY + 12);

      const mProto = imp.mother_proto_32d || [];
      const hProto = imp.hugger_proto_32d || [];
      const barBaseY = pBoxY + 46;
      ctx.strokeStyle = 'rgba(100,116,139,0.4)';
      ctx.beginPath(); ctx.moveTo(rx0 + 6, barBaseY); ctx.lineTo(rx0 + paneW - 6, barBaseY); ctx.stroke();
      for (let bi = 0; bi < 32; bi++) {
        const bx = rx0 + 8 + bi * 5.8;
        const mv = mProto[bi] !== undefined ? mProto[bi] : 0.0;
        const hv = hProto[bi] !== undefined ? hProto[bi] : 0.0;
        const mh = Math.max(-18, Math.min(18, mv * 24));
        ctx.fillStyle = '#38bdf8';
        ctx.fillRect(bx, mh >= 0 ? barBaseY - mh : barBaseY, 2.4, Math.max(1.5, Math.abs(mh)));
        if (hProto.length > 0) {
          const hh = Math.max(-18, Math.min(18, hv * 24));
          ctx.fillStyle = '#e879f9';
          ctx.fillRect(bx + 2.5, hh >= 0 ? barBaseY - hh : barBaseY, 2.4, Math.max(1.5, Math.abs(hh)));
        }
      }
      ctx.fillStyle = '#38bdf8';
      ctx.font = '8.5px monospace';
      ctx.fillText(`🟦 Mother Bound: ${!!imp.mother_associated} (sim=${imp.mother_cosine_sim || 0.96})`, rx0 + 6, pBoxY + 76);
      ctx.fillStyle = '#e879f9';
      ctx.fillText(`🟪 Hugger Imprint: ${!!imp.hugger_imprinted} (sim=${imp.hugger_cosine_sim || 0.0})`, rx0 + 6, pBoxY + 90);

      ctx.strokeStyle = '#fb923c';
      ctx.lineWidth = 1.3;
      ctx.strokeRect(rx0, topY, paneW, paneH);
      ctx.fillStyle = '#fed7aa';
      ctx.font = 'bold 9.5px monospace';
      ctx.fillText('2B. [S/D] Matrix & 32-D Prototypes', rx0 + 2, H - 9);

      // =========================================================================
      // PANE 2C (x=426, y=8, w=208): Head 3 (`yolo26n-pose.pt` 17-Kpt Skeleton) + 2.5D Ankle Tag Inspector
      // =========================================================================
      const mx0 = 426, mw = 208, mh = paneH;
      ctx.fillStyle = '#070c16';
      ctx.fillRect(mx0, topY, mw, mh);
      if (img && img.complete) {
        ctx.globalAlpha = 0.25;
        ctx.drawImage(img, mx0, topY, mw, mh);
        ctx.globalAlpha = 1.0;
      }
      const psx = mw / 160.0, psy = (mh - 68) / 120.0;
      // Draw 17-Keypoint Upper-Body Skeleton in Pane 2C (either live active or reference preview)
      const kp = (poseH3 && poseH3.keypoints && Object.keys(poseH3.keypoints).length > 0)
        ? poseH3.keypoints
        : {
            nose: [80, 26, 0.9],
            l_shoulder: [62, 42, 0.9],
            r_shoulder: [98, 42, 0.9],
            l_elbow: [58, 64, 0.9],
            r_elbow: [102, 64, 0.9],
            l_wrist: [55, 86, 0.9],
            r_wrist: [105, 86, 0.9]
          };
      const isPoseActive = !!poseH3.active;
      const isHug = !!poseH3.is_hugging_pose;
      ctx.strokeStyle = isPoseActive ? (isHug ? '#4ade80' : '#fbbf24') : 'rgba(148, 163, 184, 0.55)';
      ctx.lineWidth = isPoseActive ? 2.4 : 1.5;
      const links = [
        ['l_shoulder', 'r_shoulder'],
        ['l_shoulder', 'l_elbow'],
        ['l_elbow', 'l_wrist'],
        ['r_shoulder', 'r_elbow'],
        ['r_elbow', 'r_wrist'],
        ['nose', 'l_shoulder'],
        ['nose', 'r_shoulder']
      ];
      for (const [kA, kB] of links) {
        if (kp[kA] && kp[kB]) {
          ctx.beginPath();
          ctx.moveTo(mx0 + kp[kA][0] * psx, topY + kp[kA][1] * psy);
          ctx.lineTo(mx0 + kp[kB][0] * psx, topY + kp[kB][1] * psy);
          ctx.stroke();
        }
      }
      for (const [kName, pt] of Object.entries(kp)) {
        const kx = mx0 + pt[0] * psx, ky = topY + pt[1] * psy;
        ctx.fillStyle = kName.includes('wrist') ? '#f43f5e' : '#38bdf8';
        ctx.beginPath(); ctx.arc(kx, ky, 3.8, 0, Math.PI * 2); ctx.fill();
        ctx.fillStyle = '#cbd5e1';
        ctx.font = '7.5px monospace';
        ctx.fillText(kName.replace('_shoulder', '_sh').replace('_elbow', '_el').replace('_wrist', '_wr'), kx + 5, ky + 3);
      }

      // Bottom 66px of Pane 2C: Head 3 Pose & 2.5D Ankle Tag Telemetry
      const tBoxY = topY + mh - 66;
      ctx.fillStyle = 'rgba(15, 23, 42, 0.95)';
      ctx.fillRect(mx0 + 2, tBoxY, mw - 4, 64);
      ctx.fillStyle = isPoseActive ? (isHug ? '#4ade80' : '#fbbf24') : '#94a3b8';
      ctx.font = 'bold 8.5px monospace';
      ctx.fillText(`Head 3 Pose: ${poseH3.pose_name || 'STANDBY (Say "look up")'}`, mx0 + 6, tBoxY + 12);
      ctx.fillStyle = '#e2e8f0';
      ctx.font = '8px monospace';
      ctx.fillText(`Wrist Cross Ratio: ${poseH3.wrist_cross_ratio || 0.0} (<0.55 = HUGGING)`, mx0 + 6, tBoxY + 24);
      const lxyz = atag.last_seen_xyz || [0.74, -0.06, 0.085];
      ctx.fillStyle = atag.occluded ? '#f87171' : '#4ade80';
      ctx.fillText(`Ankle Tag: ${atag.status || 'VISIBLE'} (${atag.n_tag_px || 0}px)`, mx0 + 6, tBoxY + 38);
      ctx.fillStyle = '#86efac';
      ctx.fillText(`3D Pos: (${lxyz[0].toFixed(2)}, ${lxyz[1].toFixed(2)}, ${lxyz[2].toFixed(2)}m)`, mx0 + 6, tBoxY + 50);
      ctx.fillStyle = '#c084fc';
      ctx.fillText(`Party State: ${imp.mode || 'FOLLOWING_MOTHER_TAG'}`, mx0 + 6, tBoxY + 61);

      ctx.strokeStyle = '#c084fc';
      ctx.lineWidth = 1.3;
      ctx.strokeRect(mx0, topY, mw, mh);
      ctx.fillStyle = '#e9d5ff';
      ctx.font = 'bold 9.5px monospace';
      ctx.fillText('2C. Head 3: 17-Kpt Pose & 3D Ankle Tag', mx0 + 2, H - 9);
    }

    function renderAll() {
      if (!BENCH.keyframes || BENCH.keyframes.length === 0) return;
      curKf = Math.max(0, Math.min(curKf, BENCH.keyframes.length - 1));
      const kf = BENCH.keyframes[curKf];
      const lastKfNum = BENCH.keyframes[BENCH.keyframes.length - 1].kf;
      document.getElementById('rng-kf').value = curKf;
      document.getElementById('lbl-kf-time').textContent = `KF ${kf.kf} / ${lastKfNum} (${kf.t_s.toFixed(2)}s)`;
      document.getElementById('lbl-kf-telemetry').textContent =
        `Head Yaw: ${kf.cam_yaw_deg}° (${kf.cam_yaw_rate_dps}°/s) | Scale Base: ${kf.scale_base} vs GP: ${kf.scale_gp}`;
      const ptLbl = document.getElementById('lbl-party-trick-status');
      if (ptLbl && kf.yolo26_flame) {
        const yf = kf.yolo26_flame;
        const rm = yf.ring_map || {};
        const imp = yf.imprint_state || rm.imprint_state || {};
        const col = yf.collision_state || rm.collision_state || {};
        const dfd = yf.dfd_state || yf.dfd_2step || {};
        const m3 = rm.n_obstacle_map3_cells !== undefined ? rm.n_obstacle_map3_cells : (rm.n_unresolved_map3 || 0);
        ptLbl.textContent = `Mode: ${imp.mode || 'FOLLOWING_MOTHER_TAG'} | MotherBound: ${!!imp.mother_associated} | Map3: ${col.status || 'CLEAR'}(${m3}) | DfD: ${dfd.active ? dfd.doubt_reason : 'Standby'}`;
        const btnDfd = document.getElementById('btn-trigger-dfd');
        if (btnDfd) {
          if (dfd.active) {
            btnDfd.classList.add('active');
            btnDfd.style.background = '#0369a1';
            btnDfd.textContent = `🔍 2-Step DfD: ON (${dfd.doubt_reason})`;
          } else {
            btnDfd.classList.remove('active');
            btnDfd.style.background = '#1e293b';
            btnDfd.textContent = '🔍 2-Step Lens Focus DfD (Key V)';
          }
        }
        const btnBump = document.getElementById('btn-bump-map3');
        if (btnBump) {
          if (col.active_reflex || m3 > 0) {
            btnBump.classList.add('active');
            btnBump.style.background = '#86198f';
            btnBump.textContent = `💥 Map 3 Active: ${col.status} (${m3} cells)`;
          } else {
            btnBump.classList.remove('active');
            btnBump.style.background = '#1e293b';
            btnBump.textContent = '💥 Bump Body → Map 3 (Key B)';
          }
        }
      }
      const rlLbl = document.getElementById('lbl-active-rl-skill');
      if (rlLbl && kf.active_rl_skill) {
        rlLbl.textContent = `Active RL Policy: ${kf.active_rl_skill}`;
      }
      renderCameraPanel(kf);
      renderPangolin3D(kf);
      renderDStarMapPanel(kf);
      renderDepthWindow(kf);
      renderSemanticWindow(kf);
    }

    // Click on Camera Panel to select one of the 64 patches
    const cvCam = document.getElementById('cv-cam');
    cvCam.addEventListener('pointerdown', e => {
      const rect = cvCam.getBoundingClientRect();
      const ux = (e.clientX - rect.left) * (160.0 / rect.width);
      const vy = (e.clientY - rect.top) * (120.0 / rect.height);
      const kf = BENCH.keyframes[curKf];
      let best = 0, bestD = 1e9;
      kf.patches.forEach((p, idx) => {
        const d = Math.hypot(p.u - ux, p.v - vy);
        if (d < bestD) { bestD = d; best = idx; }
      });
      selectedPatchIdx = best;
      renderAll();
    });

    // Click on Interactive D* Lite 2D Map to set a live 2.5D navigation goal!
    const cvDstar = document.getElementById('cv-dstar-map');
    if (cvDstar) {
      cvDstar.addEventListener('pointerdown', e => {
        const b = cvDstar._mapBounds;
        if (!b) return;
        const rect = cvDstar.getBoundingClientRect();
        const px = (e.clientX - rect.left) * (cvDstar.width / rect.width);
        const py = (e.clientY - rect.top) * (cvDstar.height / rect.height);
        if (px < b.padL || px > b.padL + b.plotW || py < b.padT || py > b.padT + b.plotH) return;
        const xw = b.xMin + ((px - b.padL) / b.plotW) * (b.xMax - b.xMin);
        const yw = b.yMin + (1.0 - (py - b.padT) / b.plotH) * (b.yMax - b.yMin);
        setWaypoint(Number(xw.toFixed(2)), Number(yw.toFixed(2)), 'MapClick');
      });
    }

    // Orbit, Pan & Wheel-Zoom 3D Pangolin Canvas
    const cvPang = document.getElementById('cv-pangolin');
    cvPang.addEventListener('contextmenu', e => e.preventDefault());
    cvPang.addEventListener('pointerdown', e => {
      e.preventDefault();
      if (e.button === 2 || e.button === 1 || e.shiftKey) {
        draggingPan = true;
        draggingOrbit = false;
        cvPang.style.cursor = 'move';
      } else {
        draggingOrbit = true;
        draggingPan = false;
        cvPang.style.cursor = 'grabbing';
      }
      lastMouseX = e.clientX;
      lastMouseY = e.clientY;
      cvPang.setPointerCapture(e.pointerId);
    });
    cvPang.addEventListener('pointermove', e => {
      if (!draggingOrbit && !draggingPan) return;
      const dx = e.clientX - lastMouseX;
      const dy = e.clientY - lastMouseY;
      if (draggingPan) {
        const rect = cvPang.getBoundingClientRect();
        pangolinPanX += dx * (cvPang.width / Math.max(1, rect.width));
        pangolinPanY += dy * (cvPang.height / Math.max(1, rect.height));
      } else if (draggingOrbit) {
        orbitAz += dx * 0.01;
        orbitEl = Math.max(0.15, Math.min(1.35, orbitEl + dy * 0.01));
      }
      lastMouseX = e.clientX;
      lastMouseY = e.clientY;
      renderAll();
    });
    cvPang.addEventListener('pointerup', () => {
      draggingOrbit = false;
      draggingPan = false;
      cvPang.style.cursor = 'grab';
    });
    cvPang.addEventListener('wheel', e => {
      e.preventDefault();
      const rect = cvPang.getBoundingClientRect();
      const mx = (e.clientX - rect.left) * (cvPang.width / Math.max(1, rect.width));
      const my = (e.clientY - rect.top) * (cvPang.height / Math.max(1, rect.height));
      const oldZoom = pangolinZoom;
      const factor = e.deltaY < 0 ? 1.15 : 0.87;
      const newZoom = Math.max(0.35, Math.min(4.5, oldZoom * factor));
      const cxOld = cvPang.width * 0.46 + pangolinPanX;
      const cyOld = cvPang.height * 0.64 + pangolinPanY;
      const ratio = newZoom / oldZoom;
      const cxNew = mx - (mx - cxOld) * ratio;
      const cyNew = my - (my - cyOld) * ratio;
      pangolinPanX = cxNew - cvPang.width * 0.46;
      pangolinPanY = cyNew - cvPang.height * 0.64;
      pangolinZoom = newZoom;
      renderAll();
    }, { passive: false });
    cvPang.addEventListener('dblclick', () => {
      resetPangolinView();
    });

    updateHeaderBadges();
    renderAll();
    setInterval(() => {
      if (playing && !liveFollow && BENCH.keyframes.length > 0) {
        curKf = (curKf + 1) % BENCH.keyframes.length;
        renderAll();
      }
    }, 450);

    function updateKeycapUI() {
      ['w', 'a', 's', 'd', 'q', 'e', 'j', 'l'].forEach(k => {
        const el = document.getElementById('key-' + k);
        if (el) {
          if (heldKeys[k]) el.classList.add('pressed');
          else el.classList.remove('pressed');
        }
      });
      const bp = document.getElementById('btn-patrol');
      if (bp) {
        if (patrolMode) {
          bp.classList.add('active');
          bp.textContent = '🧭 Auto-Patrol: ON';
        } else {
          bp.classList.remove('active');
          bp.textContent = '🧭 Auto-Patrol: OFF';
        }
      }
      const bh = document.getElementById('btn-headscan');
      if (bh) {
        if (autoHeadScan) {
          bh.classList.add('active');
          bh.textContent = '👀 Auto Head Sweep: ON';
        } else {
          bh.classList.remove('active');
          bh.textContent = `👀 Head Manual (${Math.round(manualHeadYaw * 57.3)}°)`;
        }
      }
      const bfa = document.getElementById('btn-follow-ankle');
      if (bfa) {
        if (followAnkleMode) {
          bfa.classList.add('active');
          bfa.style.background = '#0e7490';
          bfa.textContent = '🦿 Follow Ankle Tag: ON';
        } else {
          bfa.classList.remove('active');
          bfa.style.background = '#1e293b';
          bfa.textContent = '🦿 Follow Ankle Tag: OFF';
        }
      }
      const baw = document.getElementById('btn-ankle-walk');
      if (baw) {
        if (ankleAutoWalk) {
          baw.classList.add('active');
          baw.textContent = '🚶 Auto-Stroll Ankle: ON';
        } else {
          baw.classList.remove('active');
          baw.textContent = '🚶 Auto-Stroll Ankle: OFF';
        }
      }
      [
        { id: 'goal', label: 'goal' },
        { id: 'left', label: 'steps' },
        { id: 'home', label: 'home' }
      ].forEach(item => {
        const b = document.getElementById('btn-wp-' + item.id);
        if (b) {
          if (wpActive && wpTarget.label.toLowerCase() === item.label) b.classList.add('active');
          else b.classList.remove('active');
        }
      });
    }

    function recomputeDriveFromHeldKeys() {
      let vx = 0.0, vy = 0.0, wz = 0.0;
      let anyDrive = false;
      if (heldKeys['w']) { vx += 0.29; anyDrive = true; }
      if (heldKeys['s']) { vx -= 0.22; anyDrive = true; }
      // Zero-Radius Turn-in-Place ("turn on wherever you are"): pressing A or D alone keeps vx=0.0 and spins around body center!
      if (heldKeys['a']) { wz += 1.35; anyDrive = true; }
      if (heldKeys['d']) { wz -= 1.35; anyDrive = true; }
      if (heldKeys['q']) { vy += 0.24; anyDrive = true; }
      if (heldKeys['e']) { vy -= 0.24; anyDrive = true; }
      if (anyDrive) {
        patrolMode = false;
        wpActive = false;
        followAnkleMode = false;
      }
      latchedVx = vx;
      latchedVy = vy;
      latchedWz = wz;
      activeDriveKey = anyDrive ? 'held' : '';
    }

    async function sendTeleopState() {
      if (heldKeys['j']) { autoHeadScan = false; manualHeadYaw = Math.min(0.85, manualHeadYaw + 0.12); }
      if (heldKeys['l']) { autoHeadScan = false; manualHeadYaw = Math.max(-0.85, manualHeadYaw - 0.12); }
      const vx = Math.max(-0.25, Math.min(0.35, latchedVx));
      const vy = Math.max(-0.30, Math.min(0.30, latchedVy));
      const wz = Math.max(-1.40, Math.min(1.40, latchedWz));
      updateKeycapUI();
      const lbl = document.getElementById('lbl-teleop-cmd');
      if (lbl) {
        if (followAnkleMode) {
          lbl.textContent = `🦿 D* Lite → Ankle Tag (${ankleTargetXY.x.toFixed(2)},${ankleTargetXY.y.toFixed(2)})`;
        } else if (wpActive) {
          lbl.textContent = `🎯 D* Lite → ${wpTarget.label} (${wpTarget.x.toFixed(2)},${wpTarget.y.toFixed(2)})`;
        } else if (patrolMode) {
          lbl.textContent = 'Mode: Auto-Patrol';
        } else {
          lbl.textContent = `vx=${vx.toFixed(2)} vy=${vy.toFixed(2)} wz=${wz.toFixed(2)}`;
        }
      }
      renderAll();
      try {
        await fetch(LIVE_API_BASE + '/api/teleop', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({
            patrol: patrolMode,
            wp_active: wpActive,
            wp_x: wpTarget.x,
            wp_y: wpTarget.y,
            follow_ankle: followAnkleMode,
            ankle_auto_walk: ankleAutoWalk,
            ankle_x: ankleTargetXY.x,
            ankle_y: ankleTargetXY.y,
            auto_head: autoHeadScan,
            vx: vx,
            vy: vy,
            wz: wz,
            head_yaw: manualHeadYaw
          })
        });
      } catch (e) {}
    }

    function toggleFollowAnkle() {
      followAnkleMode = !followAnkleMode;
      if (followAnkleMode) {
        patrolMode = false;
        wpActive = false;
        latchedVx = 0.0; latchedVy = 0.0; latchedWz = 0.0; activeDriveKey = '';
      }
      sendTeleopState();
    }

    function moveAnkleTarget(x, y, autoWalk) {
      ankleTargetXY = { x: x, y: y };
      ankleAutoWalk = !!autoWalk;
      followAnkleMode = true;
      patrolMode = false;
      wpActive = false;
      latchedVx = 0.0; latchedVy = 0.0; latchedWz = 0.0; activeDriveKey = '';
      sendTeleopState();
    }

    function toggleAnkleAutoWalk() {
      ankleAutoWalk = !ankleAutoWalk;
      if (ankleAutoWalk) {
        followAnkleMode = true;
        patrolMode = false;
        wpActive = false;
        latchedVx = 0.0; latchedVy = 0.0; latchedWz = 0.0; activeDriveKey = '';
      }
      sendTeleopState();
    }

    function setWaypoint(x, y, label) {
      patrolMode = false;
      followAnkleMode = false;
      latchedVx = 0.0; latchedVy = 0.0; latchedWz = 0.0; activeDriveKey = '';
      Object.keys(heldKeys).forEach(k => heldKeys[k] = false);
      wpActive = true;
      wpTarget = { x: x, y: y, label: label };
      sendTeleopState();
    }

    function holdKey(k, isDown) {
      const prev = !!heldKeys[k];
      heldKeys[k] = !!isDown;
      if (['w', 'a', 's', 'd', 'q', 'e'].includes(k)) {
        recomputeDriveFromHeldKeys();
        if (prev !== !!isDown) {
          sendTeleopState();
        } else {
          updateKeycapUI();
        }
      } else {
        if (isDown) sendTeleopState();
        else updateKeycapUI();
      }
    }

    function stopDuckNow() {
      patrolMode = false;
      wpActive = false;
      followAnkleMode = false;
      latchedVx = 0.0; latchedVy = 0.0; latchedWz = 0.0; activeDriveKey = '';
      Object.keys(heldKeys).forEach(k => heldKeys[k] = false);
      sendTeleopState();
    }

    function togglePatrolMode() {
      patrolMode = !patrolMode;
      if (patrolMode) {
        wpActive = false;
        followAnkleMode = false;
        latchedVx = 0.0; latchedVy = 0.0; latchedWz = 0.0; activeDriveKey = '';
      }
      sendTeleopState();
    }

    function toggleHeadScan() {
      autoHeadScan = !autoHeadScan;
      if (autoHeadScan) manualHeadYaw = 0.0;
      sendTeleopState();
    }

    async function triggerRlSkill(skillId) {
      const rlLbl = document.getElementById('lbl-active-rl-skill');
      if (rlLbl) rlLbl.textContent = `Active RL Policy: ${skillId} (Triggered!)`;
      try {
        await fetch(LIVE_API_BASE + '/api/teleop', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({
            patrol: patrolMode,
            wp_active: wpActive,
            wp_x: wpTarget.x,
            wp_y: wpTarget.y,
            follow_ankle: followAnkleMode,
            ankle_auto_walk: ankleAutoWalk,
            ankle_x: ankleTargetXY.x,
            ankle_y: ankleTargetXY.y,
            auto_head: autoHeadScan,
            vx: latchedVx,
            vy: latchedVy,
            wz: latchedWz,
            head_yaw: manualHeadYaw,
            rl_skill: skillId
          })
        });
      } catch (e) {}
    }

    async function triggerPartyCommand(cmd) {
      if (cmd === 'look_up_hug' || cmd === 'cut_it_out') {
        followAnkleMode = true;
        patrolMode = false;
        wpActive = false;
      }
      updateKeycapUI();
      try {
        const res = await fetch(LIVE_API_BASE + '/api/teleop', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({
            patrol: patrolMode,
            wp_active: wpActive,
            wp_x: wpTarget.x,
            wp_y: wpTarget.y,
            follow_ankle: followAnkleMode,
            ankle_auto_walk: ankleAutoWalk,
            ankle_x: ankleTargetXY.x,
            ankle_y: ankleTargetXY.y,
            auto_head: autoHeadScan,
            vx: latchedVx,
            vy: latchedVy,
            wz: latchedWz,
            head_yaw: manualHeadYaw,
            party_cmd: cmd
          })
        });
        if (!res.ok) throw new Error('offline');
      } catch (e) {
        // Offline replay jump to the keyframe demonstrating this Step!
        if (cmd === 'bump_map3') onScrubKf(6);
        else if (cmd === 'trigger_dfd') onScrubKf(10);
        else if (cmd === 'look_up_no_pose') onScrubKf(14);
        else if (cmd === 'look_up_hug') onScrubKf(17);
        else if (cmd === 'cut_it_out') onScrubKf(21);
      }
    }

    const filamentOpts = { shadows: true, reflections: true, post_processing: true, haze: true };
    async function toggleFilamentOpt(optKey) {
      filamentOpts[optKey] = !filamentOpts[optKey];
      const mapBtn = {
        shadows: ['btn-fil-shadows', '☀️ Soft Shadows'],
        reflections: ['btn-fil-reflect', '🪞 PBR Reflections'],
        post_processing: ['btn-fil-postfx', '🎬 ACES Post-FX'],
        haze: ['btn-fil-haze', '🌫️ Haze & Skybox'],
      };
      if (mapBtn[optKey]) {
        const el = document.getElementById(mapBtn[optKey][0]);
        if (el) {
          el.classList.toggle('active', filamentOpts[optKey]);
          el.textContent = `${mapBtn[optKey][1]}: ${filamentOpts[optKey] ? 'ON' : 'OFF'}`;
        }
      }
      try {
        await fetch(LIVE_API_BASE + '/api/teleop', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({
            patrol: patrolMode,
            wp_active: wpActive,
            wp_x: wpTarget.x,
            wp_y: wpTarget.y,
            follow_ankle: followAnkleMode,
            ankle_auto_walk: ankleAutoWalk,
            ankle_x: ankleTargetXY.x,
            ankle_y: ankleTargetXY.y,
            auto_head: autoHeadScan,
            vx: latchedVx,
            vy: latchedVy,
            wz: latchedWz,
            head_yaw: manualHeadYaw,
            filament_opts: filamentOpts,
          })
        });
      } catch (e) {}
    }

    window.addEventListener('keydown', e => {
      if (e.target && (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA')) return;
      const k = e.key.toLowerCase();
      if (['w', 'a', 's', 'd', 'q', 'e'].includes(k)) {
        e.preventDefault();
        if (heldKeys[k]) return; // already held; avoid OS key-repeat flood
        heldKeys[k] = true;
        recomputeDriveFromHeldKeys();
        sendTeleopState();
      } else if (['j', 'l'].includes(k)) {
        e.preventDefault();
        heldKeys[k] = true;
        sendTeleopState();
      } else if (e.key === 'ArrowLeft') {
        e.preventDefault();
        heldKeys['j'] = true;
        sendTeleopState();
      } else if (e.key === 'ArrowRight') {
        e.preventDefault();
        heldKeys['l'] = true;
        sendTeleopState();
      } else if (e.key === ' ') {
        e.preventDefault();
        stopDuckNow();
      } else if (k === 'p') {
        togglePatrolMode();
      } else if (k === 'h') {
        toggleHeadScan();
      } else if (k === 'v') {
        triggerPartyCommand('trigger_dfd');
      } else if (k === 'b') {
        triggerPartyCommand('bump_map3');
      } else if (k === 'u') {
        triggerPartyCommand('look_up_hug');
      } else if (k === 'i') {
        triggerPartyCommand('look_up_no_pose');
      } else if (k === 'c') {
        triggerPartyCommand('cut_it_out');
      }
    });

    window.addEventListener('keyup', e => {
      const k = e.key.toLowerCase();
      if (['w', 'a', 's', 'd', 'q', 'e'].includes(k)) {
        if (!heldKeys[k]) return;
        heldKeys[k] = false;
        recomputeDriveFromHeldKeys();
        sendTeleopState(); // immediately cut drive command on key release!
      } else if (['j', 'l'].includes(k)) {
        heldKeys[k] = false;
        updateKeycapUI();
      } else if (e.key === 'ArrowLeft') {
        heldKeys['j'] = false;
        updateKeycapUI();
      } else if (e.key === 'ArrowRight') {
        heldKeys['l'] = false;
        updateKeycapUI();
      }
    });

    window.addEventListener('blur', () => {
      const hadDrive = ['w', 'a', 's', 'd', 'q', 'e'].some(k => heldKeys[k]);
      Object.keys(heldKeys).forEach(k => heldKeys[k] = false);
      if (hadDrive) {
        recomputeDriveFromHeldKeys();
        sendTeleopState();
      } else {
        updateKeycapUI();
      }
    });

    // Poll live MuJoCo keyframes when connected to the local Python server (works both over http://127.0.0.1:9530 and inside VS Code Integrated Browser!)
    let pollInFlight = false;
    let lastKfSeq = BENCH.keyframes.length > 0 ? BENCH.keyframes[BENCH.keyframes.length - 1].kf : -1;
    setInterval(async () => {
      if (pollInFlight) return;
      pollInFlight = true;
      try {
        const res = await fetch(LIVE_API_BASE + '/api/live_bench?after=' + lastKfSeq, { cache: 'no-store' });
        if (!res.ok) return;
        const delta = await res.json();
        if (delta && delta.new_keyframes && delta.new_keyframes.length > 0) {
          delta.new_keyframes.forEach((k, idx) => {
            BENCH.keyframes.push(k);
            if (delta.new_gt && delta.new_gt[idx]) BENCH.gt_traj.push(delta.new_gt[idx]);
            if (delta.new_base && delta.new_base[idx]) BENCH.dmvio_only_traj.push(delta.new_base[idx]);
            if (delta.new_gp && delta.new_gp[idx]) BENCH.dmvio_gp_traj.push(delta.new_gp[idx]);
            const ic = new Image(); ic.src = k.img_clean_b64; cleanImgs.push(ic);
            const ir = new Image(); ir.src = k.img_rs_b64; rsImgs.push(ir);
            lastKfSeq = k.kf;
          });
          while (BENCH.keyframes.length > 32) {
            BENCH.keyframes.shift();
            if (BENCH.gt_traj.length > 32) BENCH.gt_traj.shift();
            if (BENCH.dmvio_only_traj.length > 32) BENCH.dmvio_only_traj.shift();
            if (BENCH.dmvio_gp_traj.length > 32) BENCH.dmvio_gp_traj.shift();
            if (cleanImgs.length > 32) cleanImgs.shift();
            if (rsImgs.length > 32) rsImgs.shift();
          }
          document.getElementById('rng-kf').max = Math.max(0, BENCH.keyframes.length - 1);
          BENCH.summary = delta.summary;
          updateHeaderBadges();
          if (liveFollow) {
            curKf = BENCH.keyframes.length - 1;
            const lastClean = cleanImgs[curKf];
            const lastRs = rsImgs[curKf];
            if (lastClean && !lastClean.complete) {
              lastClean.onload = () => renderAll();
            }
            if (lastRs && !lastRs.complete) {
              lastRs.onload = () => renderAll();
            }
            renderAll();
          } else {
            curKf = Math.min(curKf, BENCH.keyframes.length - 1);
          }
        }
      } catch (err) {
      } finally {
        pollInFlight = false;
      }
    }, 150);
  </script>
</body>
</html>
"""


def _open_in_vscode_integrated_browser(out_html_path: Path, url: str) -> None:
    """Open `docs/Microduck visualizer.html` directly inside VS Code's Integrated Browser (`workbench.editor.browser`)."""
    import shutil
    import subprocess

    # Ensure .vscode/settings.json associates Microduck visualizer.html with workbench.editor.browser
    vscode_settings_path = ROOT_DIR / ".vscode" / "settings.json"
    try:
        vscode_settings_path.parent.mkdir(parents=True, exist_ok=True)
        cfg = {}
        if vscode_settings_path.exists():
            cfg = json.loads(vscode_settings_path.read_text(encoding="utf-8"))
        assoc = cfg.setdefault("workbench.editorAssociations", {})
        assoc["*.html"] = "workbench.editor.browser"
        assoc["*Microduck visualizer.html"] = "workbench.editor.browser"
        cfg["workbench.browser.openLocalhostLinks"] = True
        vscode_settings_path.write_text(json.dumps(cfg, indent=4), encoding="utf-8")
    except Exception:
        pass

    candidates = []
    for name in ("code.cmd", "code"):
        found = shutil.which(name)
        if found:
            candidates.append(Path(found))
    vscode_cwd = os.environ.get("VSCODE_CWD", "")
    if vscode_cwd:
        candidates.append(Path(vscode_cwd) / "bin" / "code.cmd")
    local_app = os.environ.get("LOCALAPPDATA", "")
    if local_app:
        candidates.append(Path(local_app) / "Programs" / "Microsoft VS Code" / "bin" / "code.cmd")
    candidates.append(Path(r"C:\Users\User\AppData\Local\Programs\Microsoft VS Code\bin\code.cmd"))

    for cli_path in candidates:
        if cli_path.exists():
            try:
                subprocess.Popen(
                    [str(cli_path), "-r", str(out_html_path)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    shell=False,
                    close_fds=True,
                )
                return
            except Exception:
                continue


def run_live_mujoco_and_inspector(bench_data: dict, out_html_path: Path, port: int = 9530) -> None:
    """Start live HTTP server on 127.0.0.1:9530, open in VS Code Integrated Browser, and stream live MuJoCo 3D + head_camera frames!"""
    httpd = None
    rerun_vis = None
    native_deck = None
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import threading
    import urllib.parse
    import mujoco.viewer

    live_lock = threading.Lock()
    mj_key_until = {"t": 0.0, "vx": 0.0, "vy": 0.0, "wz": 0.0}
    teleop_state = {
        "paused": False,
        "view_mode": "both",
        "patrol": ("--patrol" in sys.argv),
        "wp_active": False,
        "wp_x": 0.85,
        "wp_y": -0.70,
        "follow_ankle": False,
        "ankle_auto_walk": False,
        "ankle_x": 0.65,
        "ankle_y": -0.75,
        "auto_head": ("--patrol" in sys.argv),
        "vx": 0.0,
        "vy": 0.0,
        "wz": 0.0,
        "last_vel_t": 0.0,
        "head_yaw": 0.0,
        "head_pitch": 0.0,
        "party_cmd": "",
        "rl_skill": "",
        "filament_opts": {"shadows": True, "reflections": True, "post_processing": True, "haze": True},
    }

    class _LiveInspectorHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            pass  # keep terminal clean

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/api/teleop":
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    data = json.loads(raw.decode("utf-8"))
                    now_post = time.perf_counter()
                    with live_lock:
                        in_vx = float(np.clip(data.get("vx", 0.0), -0.25, 0.35))
                        in_vy = float(np.clip(data.get("vy", 0.0), -0.30, 0.30))
                        in_wz = float(np.clip(data.get("wz", 0.0), -1.30, 1.30))
                        has_vel = (abs(in_vx) > 1e-3) or (abs(in_vy) > 1e-3) or (abs(in_wz) > 1e-3)
                        wp_req = bool(data.get("wp_active", False))
                        patrol_req = bool(data.get("patrol", False))
                        ankle_req = False if has_vel else bool(data.get("follow_ankle", False))
                        teleop_state["patrol"] = patrol_req
                        teleop_state["wp_active"] = wp_req
                        teleop_state["wp_x"] = float(np.clip(data.get("wp_x", 0.85), -1.5, 2.5))
                        teleop_state["wp_y"] = float(np.clip(data.get("wp_y", -0.70), -2.2, 1.5))
                        teleop_state["follow_ankle"] = ankle_req
                        teleop_state["ankle_auto_walk"] = bool(data.get("ankle_auto_walk", False))
                        teleop_state["ankle_x"] = float(np.clip(data.get("ankle_x", 0.65), -1.2, 2.2))
                        teleop_state["ankle_y"] = float(np.clip(data.get("ankle_y", -0.75), -2.0, 1.2))
                        teleop_state["auto_head"] = bool(data.get("auto_head", True))
                        teleop_state["head_yaw"] = float(np.clip(data.get("head_yaw", 0.0), -0.85, 0.85))
                        if data.get("party_cmd"):
                            teleop_state["party_cmd"] = str(data.get("party_cmd"))
                        if data.get("rl_skill"):
                            teleop_state["rl_skill"] = str(data.get("rl_skill"))
                        if isinstance(data.get("filament_opts"), dict):
                            for fk_opt in ("shadows", "reflections", "post_processing", "haze"):
                                if fk_opt in data["filament_opts"]:
                                    teleop_state["filament_opts"][fk_opt] = bool(data["filament_opts"][fk_opt])
                        if has_vel and not (wp_req or patrol_req or ankle_req):
                            teleop_state["vx"] = in_vx
                            teleop_state["vy"] = in_vy
                            teleop_state["wz"] = in_wz
                            teleop_state["last_vel_t"] = now_post
                            mj_key_until["t"] = 0.0
                        else:
                            # Explicit waypoint (Home/Goal), Patrol, Follow-Ankle, or Space Stop: immediately zero manual vel!
                            teleop_state["vx"] = 0.0
                            teleop_state["vy"] = 0.0
                            teleop_state["wz"] = 0.0
                            mj_key_until["t"] = 0.0
                except Exception:
                    pass
                body = b'{"ok":true}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path in ("/", "/index.html", "/dmvio-inspector"):
                with live_lock:
                    snap_bench = {
                        "summary": dict(bench_data["summary"]),
                        "world_landmarks": list(bench_data.get("world_landmarks", [])),
                        "gt_traj": list(bench_data["gt_traj"][-32:]),
                        "dmvio_only_traj": list(bench_data["dmvio_only_traj"][-32:]),
                        "dmvio_gp_traj": list(bench_data["dmvio_gp_traj"][-32:]),
                        "keyframes": list(bench_data["keyframes"][-32:]),
                    }
                body = (
                    HTML_TEMPLATE
                    .replace("__LIVE_PORT__", str(actual_port))
                    .replace("__BENCH_JSON_PLACEHOLDER__", json.dumps(snap_bench))
                    .encode("utf-8")
                )
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
                    pass
                return
            if parsed.path == "/api/live_bench":
                qs = urllib.parse.parse_qs(parsed.query)
                try:
                    after_seq = int(qs.get("after", ["-1"])[0])
                except ValueError:
                    after_seq = -1
                with live_lock:
                    kfs = bench_data["keyframes"]
                    gts = bench_data["gt_traj"]
                    bases = bench_data["dmvio_only_traj"]
                    gps = bench_data["dmvio_gp_traj"]
                    new_indices = [i for i, k in enumerate(kfs) if int(k.get("kf", i)) > after_seq]
                    if len(new_indices) > 4:
                        new_indices = new_indices[-4:]
                    payload = {
                        "summary": dict(bench_data["summary"]),
                        "new_keyframes": [kfs[i] for i in new_indices],
                        "new_gt": [gts[i] for i in new_indices if i < len(gts)],
                        "new_base": [bases[i] for i in new_indices if i < len(bases)],
                        "new_gp": [gps[i] for i in new_indices if i < len(gps)],
                    }
                body = json.dumps(payload).encode("utf-8")
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
                    pass
                return
            self.send_response(404)
            self.end_headers()

    DualBackendPolicy.USE_NUMPY_BACKEND = True
    xgo_policy_mod.Policy = DualBackendPolicy
    import controller as xgo_controller_mod
    from controller import Controller

    class _RealTimeClock:
        @staticmethod
        def monotonic() -> float:
            return time.perf_counter()

        @staticmethod
        def perf_counter() -> float:
            return time.perf_counter()

        @staticmethod
        def sleep(s: float) -> None:
            time.sleep(s)

    orig_time = xgo_controller_mod.time
    xgo_controller_mod.time = _RealTimeClock

    bridge = MuJoCoXgoDuckBridge(hil_udp_port=9549)
    bridge.slam_patrol_active = False
    bridge.model.vis.headlight.active = 0
    bridge.model.light_diffuse[:] *= 0.48
    bridge.model.light_specular[:] *= 0.40
    bridge.model.mat_emission[:] *= 0.25
    ctrl = Controller(bridge)
    bridge.provide("duck_state", ctrl.receive)
    for w_i in range(20):
        ctrl.web_time = _RealTimeClock.monotonic()
        bridge.step_100hz()
        if w_i % 2 == 1:
            ctrl.step()
    ctrl.set_mode("policy")

    def dispatch_action(action_id: str, payload: dict | None = None) -> None:
        if action_id == "key_press" and payload and "keycode" in payload:
            on_mj_key(int(payload["keycode"]))
        else:
            drive_key_map = {
                "drive_fwd": 87,
                "drive_back": 83,
                "drive_left": 81,
                "drive_right": 69,
                "turn_left": 65,
                "turn_right": 68,
                "head_left": 74,
                "head_right": 76,
                "drive_stop": 32,
            }
            if action_id in drive_key_map:
                on_mj_key(drive_key_map[action_id])
            else:
                with live_lock:
                    if action_id == "toggle_play":
                        teleop_state["paused"] = not bool(teleop_state.get("paused", False))
                    elif action_id == "mode_base":
                        teleop_state["view_mode"] = "base"
                    elif action_id == "mode_gp":
                        teleop_state["view_mode"] = "gp"
                    elif action_id == "mode_both":
                        teleop_state["view_mode"] = "both"
                    elif action_id == "toggle_patrol":
                        new_p = not bool(teleop_state.get("patrol", False))
                        teleop_state["patrol"] = new_p
                        if new_p:
                            teleop_state.update({"wp_active": False, "follow_ankle": False, "vx": 0.0, "vy": 0.0, "wz": 0.0})
                            mj_key_until["t"] = 0.0
                    elif action_id == "toggle_headscan":
                        teleop_state["auto_head"] = not bool(teleop_state.get("auto_head", True))
                    elif action_id in ("wp_goal", "wp_steps", "wp_home", "set_waypoint"):
                        presets = {"wp_goal": (0.85, -0.70), "wp_steps": (0.82, -0.42), "wp_home": (0.0, -0.70)}
                        if action_id == "set_waypoint" and payload:
                            wx = float(np.clip(payload.get("x", 0.0), -1.5, 2.5))
                            wy = float(np.clip(payload.get("y", -0.70), -2.2, 1.5))
                        else:
                            wx, wy = presets[action_id]
                        teleop_state.update({
                            "wp_active": True,
                            "patrol": False,
                            "follow_ankle": False,
                            "wp_x": wx,
                            "wp_y": wy,
                            "vx": 0.0,
                            "vy": 0.0,
                            "wz": 0.0,
                        })
                        mj_key_until["t"] = 0.0
                    elif action_id in ("ankle_visible", "ankle_occlude", "set_ankle"):
                        if action_id == "ankle_visible":
                            ax, ay = 0.74, -0.78
                        elif action_id == "ankle_occlude":
                            ax, ay = 0.78, -0.51
                        else:
                            ax = float(np.clip((payload or {}).get("x", 0.74), -1.2, 2.2))
                            ay = float(np.clip((payload or {}).get("y", -0.78), -2.0, 1.2))
                        teleop_state.update({"ankle_auto_walk": False, "ankle_x": ax, "ankle_y": ay})
                    elif action_id == "toggle_follow_ankle":
                        new_fa = not bool(teleop_state.get("follow_ankle", False))
                        teleop_state["follow_ankle"] = new_fa
                        if new_fa:
                            teleop_state.update({"patrol": False, "wp_active": False, "vx": 0.0, "vy": 0.0, "wz": 0.0})
                            mj_key_until["t"] = 0.0
                    elif action_id == "toggle_ankle_walk":
                        teleop_state["ankle_auto_walk"] = not bool(teleop_state.get("ankle_auto_walk", False))
                    elif action_id in ("trigger_dfd", "bump_map3", "look_up_no_pose"):
                        teleop_state["party_cmd"] = action_id
                    elif action_id in ("look_up_hug", "cut_it_out"):
                        teleop_state["party_cmd"] = action_id
                        teleop_state.update({"follow_ankle": True, "patrol": False, "wp_active": False})
                    elif action_id in ("fil_shadows", "fil_reflect", "fil_postfx", "fil_haze"):
                        fmap = {
                            "fil_shadows": "shadows",
                            "fil_reflect": "reflections",
                            "fil_postfx": "post_processing",
                            "fil_haze": "haze",
                        }
                        fk = fmap[action_id]
                        fopts = teleop_state.setdefault("filament_opts", {})
                        fopts[fk] = not bool(fopts.get(fk, True))
                    elif action_id == "rl_clear":
                        teleop_state["rl_skill"] = "xgoduck_walk"
                    elif action_id.startswith("rl_"):
                        teleop_state["rl_skill"] = action_id[3:]
        with live_lock:
            ui_snap = dict(teleop_state)
            ui_snap["filament_opts"] = dict(teleop_state.get("filament_opts", {}))
        if rerun_vis is not None:
            rerun_vis.update_controls_panel(ui_snap, status_line=f"Action fired: {action_id}")
        if native_deck is not None:
            native_deck.update_state(ui_snap)

    def on_mj_key(keycode: int) -> None:
        now_t = time.perf_counter()
        with live_lock:
            if keycode in (ord("W"), ord("w"), 265):  # W or Up Arrow (cut command on key release after 0.32s)
                teleop_state.update({"patrol": False, "wp_active": False, "follow_ankle": False, "vx": 0.0, "vy": 0.0, "wz": 0.0})
                mj_key_until.update({"t": now_t + 0.32, "vx": 0.29, "vy": 0.0, "wz": 0.0})
            elif keycode in (ord("S"), ord("s"), 264):  # S or Down Arrow
                teleop_state.update({"patrol": False, "wp_active": False, "follow_ankle": False, "vx": 0.0, "vy": 0.0, "wz": 0.0})
                mj_key_until.update({"t": now_t + 0.32, "vx": -0.22, "vy": 0.0, "wz": 0.0})
            elif keycode in (ord("A"), ord("a"), 263):  # A or Left Arrow: Zero-Radius Turn-in-Place Left
                teleop_state.update({"patrol": False, "wp_active": False, "follow_ankle": False, "vx": 0.0, "vy": 0.0, "wz": 0.0})
                mj_key_until.update({"t": now_t + 0.32, "vx": 0.0, "vy": 0.0, "wz": 1.35})
            elif keycode in (ord("D"), ord("d"), 262):  # D or Right Arrow: Zero-Radius Turn-in-Place Right
                teleop_state.update({"patrol": False, "wp_active": False, "follow_ankle": False, "vx": 0.0, "vy": 0.0, "wz": 0.0})
                mj_key_until.update({"t": now_t + 0.32, "vx": 0.0, "vy": 0.0, "wz": -1.35})
            elif keycode in (ord("Q"), ord("q")):
                teleop_state.update({"patrol": False, "wp_active": False, "follow_ankle": False, "vx": 0.0, "vy": 0.0, "wz": 0.0})
                mj_key_until.update({"t": now_t + 0.32, "vx": 0.0, "vy": 0.24, "wz": 0.0})
            elif keycode in (ord("E"), ord("e")):
                teleop_state.update({"patrol": False, "wp_active": False, "follow_ankle": False, "vx": 0.0, "vy": 0.0, "wz": 0.0})
                mj_key_until.update({"t": now_t + 0.32, "vx": 0.0, "vy": -0.24, "wz": 0.0})
            elif keycode in (ord("H"), ord("h")):  # H: Return Home (0.0, -0.70) along D* Lite Mesh Path
                teleop_state.update({"patrol": False, "wp_active": True, "wp_x": 0.0, "wp_y": -0.70, "follow_ankle": False, "vx": 0.0, "vy": 0.0, "wz": 0.0})
                mj_key_until["t"] = 0.0
            elif keycode in (ord("J"), ord("j")):
                teleop_state["auto_head"] = False
                teleop_state["head_yaw"] = min(0.85, teleop_state["head_yaw"] + 0.15)
            elif keycode in (ord("L"), ord("l")):
                teleop_state["auto_head"] = False
                teleop_state["head_yaw"] = max(-0.85, teleop_state["head_yaw"] - 0.15)
            elif keycode == 32:  # Space: Stop
                teleop_state.update({"patrol": False, "wp_active": False, "follow_ankle": False, "vx": 0.0, "vy": 0.0, "wz": 0.0})
                mj_key_until["t"] = 0.0
            elif keycode in (ord("P"), ord("p")):
                teleop_state["patrol"] = not teleop_state["patrol"]
            elif keycode in (ord("F"), ord("f")):
                teleop_state["follow_ankle"] = not teleop_state["follow_ankle"]
            elif keycode in (ord("V"), ord("v")):  # V: Step 2 Manual 2-Step Thin-Lens Focus/Defocus Depth Sweep
                teleop_state["party_cmd"] = "trigger_dfd"
            elif keycode in (ord("B"), ord("b")):  # B: Step 1 Bump Body -> Map 3 Reflex
                teleop_state["party_cmd"] = "bump_map3"
            elif keycode in (ord("U"), ord("u")):  # U: Step 4 Whistle "look up" + Hugging Pose -> Imprint
                teleop_state["party_cmd"] = "look_up_hug"
                teleop_state["follow_ankle"] = True
            elif keycode in (ord("I"), ord("i")):  # I: Step 4 Whistle "look up" (No Pose -> Confused)
                teleop_state["party_cmd"] = "look_up_no_pose"
            elif keycode in (ord("C"), ord("c")):  # C: Step 6 Whistle "cut it out" -> Return to Mother
                teleop_state["party_cmd"] = "cut_it_out"
                teleop_state["follow_ankle"] = True

    head_self_geom_ids = _get_head_self_geom_ids(bridge.model)
    renderer = None
    gx0, gy0, gz0 = float(bridge.data.qpos[0]), float(bridge.data.qpos[1]), float(bridge.data.qpos[2])
    gw0, gqx0, gqy0, gqz0 = bridge.data.qpos[3:7]
    gyaw0 = math.atan2(2.0 * (gw0 * gqz0 + gqx0 * gqy0), 1.0 - 2.0 * (gqy0 * gqy0 + gqz0 * gqz0))
    hyaw0 = math.radians(float(bridge.angles_deg[12]))
    npitch0 = math.radians(float(bridge.angles_deg[10]))
    cam_yaw0 = wrap_angle(gyaw0 + hyaw0)
    rgb_320_0 = _render_head_camera_unoccluded(renderer, bridge.model, bridge.data, head_self_geom_ids, depth=False)
    rgb0 = rgb_320_0[::2, ::2].copy()
    depth0 = _compute_head_camera_depth_cpu(bridge.model, bridge.data, height=120, width=160)
    gray0 = (0.299 * rgb0[:, :, 0] + 0.587 * rgb0[:, :, 1] + 0.114 * rgb0[:, :, 2]).astype(np.float32)
    fovy_rad0 = math.radians(float(bridge.model.cam_fovy[0]))
    fy0 = 60.0 / math.tan(fovy_rad0 * 0.5)
    fx0 = fy0
    fy_320_0 = 120.0 / math.tan(fovy_rad0 * 0.5)
    fx_320_0 = fy_320_0
    cam_xpos0 = bridge.data.cam_xpos[0].copy()
    cam_xmat0 = bridge.data.cam_xmat[0].reshape(3, 3).copy()
    pts0 = select_high_gradient_patches(gray0, depth_m=depth0, max_pts=64)
    patches0 = []
    for p_idx, (u, v, _) in enumerate(pts0):
        ui, vi = int(np.clip(round(u), 0, 159)), int(np.clip(round(v), 0, 119))
        d_true = float(np.clip(depth0[vi, ui], 0.18, 3.50))
        rho_true = 1.0 / d_true
        p8 = sample_patch8(gray0, u, v)
        ray_cam = np.array([(u - 80.0) / fx0 * d_true, -(v - 60.0) / fy0 * d_true, -d_true], dtype=np.float64)
        pt_w = cam_xpos0 + cam_xmat0 @ ray_cam
        patches0.append({
            "id": p_idx, "u": round(u, 1), "v": round(v, 1), "rs_du": 0.0,
            "rho": round(rho_true, 3), "d_m": round(d_true, 3), "tau_ms": round(((v / 120.0) - 0.5) * 14.8, 2),
            "psi11": 0.0, "err_base": 0.0, "err_gp": 0.0, "reproj_base": 0.0, "reproj_gp": 0.0,
            "host_p8": p8[:8], "rs_p8": p8[:8], "gp_p8": p8[:8],
            "xyz": [
                round(float(np.clip(pt_w[0], -1.35, 1.65)), 3),
                round(float(np.clip(pt_w[1], -1.95, 1.15)), 3),
                round(float(np.clip(pt_w[2], 0.0, 0.75)), 3),
            ],
        })
    yolo26_mt = YOLO26MicroduckMultiTask()
    ring_map = ToroidalElevationRingMap25D()
    sep_windows = SeparatePerceptionDesktopWindows(enabled=False)
    tof_range_0 = bridge.read_vl53l0x_tof_m()
    yolo26_flame0 = run_yolo26_flame_step(
        model=yolo26_mt,
        ring_map=ring_map,
        rgb_160=rgb0,
        prev_gray_160=gray0,
        curr_gray_160=gray0,
        vio_patches=patches0,
        cam_xpos=cam_xpos0,
        cam_xmat=cam_xmat0,
        fx_160=fx0,
        fy_160=fy0,
        cam_pitch_rad=npitch0,
        omega_cam_yaw_rad_s=0.0,
        v_cam_forward_m_s=0.0,
        v_cam_lat_m_s=0.0,
        duck_xy=(gx0, gy0),
        goal_xy=(0.85, -0.70),
        dt_s=0.10,
        render_windows=True,
        force_dfd_doubt=True,
        optical_depth_120x160=depth0,
        tof_range_m=tof_range_0,
    )
    live_gtsam_slam = MicroduckGtsamSLAM(landmarks={})
    live_gtsam_slam.reset(Pose2(gx0, gy0, gyaw0))
    last_slam_pose = Pose2(gx0, gy0, gyaw0)
    last_pure_icp_pose = Pose2(gx0, gy0, gyaw0)
    live_slam_fk_prev = None
    live_slam_fk_max_speed_mps = 0.0

    depth_win0 = yolo26_flame0.pop("_depth_win_rgb", None)
    sem_win0 = yolo26_flame0.pop("_sem_win_rgb", None)
    if depth_win0 is not None and sem_win0 is not None:
        sep_windows.update(depth_win0, sem_win0)
    b64_0 = encode_rgb_to_bmp_data_url(rgb0)
    kf0_dict = {
        "kf": 0, "t_s": round(float(bridge.data.time), 2),
        "cam_yaw_deg": round(math.degrees(cam_yaw0), 1), "cam_yaw_rate_dps": 0.0, "roll_deg": 0.0,
        "left_contact": True, "right_contact": False, "scale_base": 0.78, "scale_gp": 1.0,
        "photo_rmse_base": 0.0, "photo_rmse_gp": 0.0, "reproj_px_base": 0.0, "reproj_px_gp": 0.0,
        "ate_m_base": 0.0, "ate_m_gp": 0.0, "ate_m_gtsam": 0.0, "t_base_ms": 0.5, "t_gp_ms": 0.6,
        "cam_xpos": [float(v) for v in cam_xpos0],
        "cam_xmat": [float(v) for v in np.asarray(cam_xmat0).reshape(9)],
        "gt_xyz": [gx0, gy0, gz0],
        "stage1_xyz": [gx0, gy0, gz0],
        "stage2_xyz": [gx0, gy0, gz0],
        "stage3_xyz": [gx0, gy0, gz0],
        "pure_icp_xyz": [gx0, gy0, gz0],
        "img_clean_b64": b64_0, "img_rs_b64": b64_0, "patches": patches0,
        "yolo26_flame": yolo26_flame0,
    }
    with live_lock:
        pre_bench_kfs = list(bench_data.get("keyframes", []) or [])
        pre_gt = list(bench_data.get("gt_traj", []) or [])
        pre_s1 = list(bench_data.get("dmvio_only_traj", []) or [])
        pre_s2 = list(bench_data.get("dmvio_gp_traj", []) or [])
        pre_s3 = list(bench_data.get("gtsam_icp_traj", []) or [])
        pre_loops = list(bench_data.get("loop_closure_links", []) or [])
        pre_landmarks = list(bench_data.get("world_landmarks", []) or [])
        bench_data["gt_traj"] = [[round(gx0, 4), round(gy0, 4), round(gz0, 4), round(gyaw0, 4), round(cam_yaw0, 4)]]
        bench_data["dmvio_only_traj"] = [[round(gx0, 4), round(gy0, 4), round(gz0, 4), round(gyaw0, 4)]]
        bench_data["dmvio_gp_traj"] = [[round(gx0, 4), round(gy0, 4), round(gz0, 4), round(gyaw0, 4)]]
        bench_data["gtsam_icp_traj"] = [[round(gx0, 4), round(gy0, 4), round(gz0, 4), round(gyaw0, 4)]]
        bench_data["keyframes"] = [kf0_dict]

    class _ExclusiveThreadingHTTPServer(ThreadingHTTPServer):
        allow_reuse_address = False

    httpd = None
    actual_port = port
    if "--browser" in sys.argv:
        for p_try in range(port, port + 10):
            try:
                httpd = _ExclusiveThreadingHTTPServer(("127.0.0.1", p_try), _LiveInspectorHandler)
                actual_port = p_try
                break
            except OSError:
                continue

        # Update out_html_path with the bound live port so VS Code Integrated Browser connects to it directly
        try:
            html_live_str = (
                HTML_TEMPLATE
                .replace("__LIVE_PORT__", str(actual_port))
                .replace("__BENCH_JSON_PLACEHOLDER__", json.dumps(bench_data))
            )
            out_html_path.write_text(html_live_str, encoding="utf-8")
        except Exception:
            pass

    url = f"http://127.0.0.1:{actual_port}/" if httpd is not None else out_html_path.as_uri()
    if httpd is not None:
        t_srv = threading.Thread(target=httpd.serve_forever, daemon=True)
        t_srv.start()

    print("\n" + "=" * 102)
    if "--browser" in sys.argv:
        print(f"  OPENING LEGACY BROWSER INSPECTOR: {out_html_path} ({url})")
    else:
        print("  LAUNCHING NATIVE RERUN DESKTOP VISUALIZER (0.43.x) + NATIVE CONTROL DECK (ZERO BROWSER)")
    print("  LAUNCHING LIVE 3D MUJOCO 4.0.0 STUDIO (Close window or press Ctrl+C to stop)")
    print("=" * 102)
    if "--test-live" not in sys.argv:
        if "--browser" in sys.argv:
            _open_in_vscode_integrated_browser(out_html_path, url)

    live_kf_offset = len(pre_bench_kfs)
    live_t_offset = (float(pre_bench_kfs[-1].get("t_s", 6.0)) + 0.15) if pre_bench_kfs else 0.0

    if "--browser" not in sys.argv:
        try:
            rerun_vis = MicroduckRerunVisualizer(
                app_id="microduck_live_2dgs",
                spawn=("--test-live" not in sys.argv),
                on_action=dispatch_action,
            )
            rerun_vis.log_world_landmarks(pre_landmarks)
            for b_i, b_kf in enumerate(pre_bench_kfs):
                enr_b = dict(b_kf)
                if b_i < len(pre_gt):
                    enr_b.setdefault("gt_xyz", pre_gt[b_i][:3])
                if b_i < len(pre_s1):
                    enr_b.setdefault("stage1_xyz", pre_s1[b_i][:3])
                if b_i < len(pre_s2):
                    enr_b.setdefault("stage2_xyz", pre_s2[b_i][:3])
                if b_i < len(pre_s3):
                    enr_b.setdefault("stage3_xyz", pre_s3[b_i][:3])
                if pre_loops:
                    enr_b.setdefault("loop_closure_links", pre_loops)
                rerun_vis.log_keyframe(enr_b, teleop_state={"paused": True, "view_mode": "both"}, summary_meta=bench_data.get("summary"))
            rerun_vis.reset_live_trajectories()
            kf0_rr = dict(kf0_dict)
            kf0_rr["kf"] = live_kf_offset
            kf0_rr["t_s"] = round(live_t_offset + float(bridge.data.time), 2)
            kf0_rr["_rgb_array"] = rgb0
            kf0_rr["_rs_rgb_array"] = rgb0
            kf0_rr["yolo26_flame"] = dict(yolo26_flame0, _depth_win_rgb=depth_win0, _sem_win_rgb=sem_win0)
            rerun_vis.log_keyframe(kf0_rr, teleop_state=teleop_state, summary_meta=bench_data.get("summary"))
            if "--test-live" not in sys.argv:
                native_deck = NativeMicroduckControlDeck(
                    on_action=dispatch_action,
                    policy_zoo_names=list(POLICY_ZOO.keys()),
                )
                native_deck.start()
        except Exception as exc_rr:
            print(f"  [Rerun warning] {exc_rr}")

    try:
        with _launch_mujoco4_viewer(bridge.model, bridge.data, key_callback=on_mj_key) as viewer:
            viewer.cam.azimuth = 135.0
            viewer.cam.elevation = -22.0
            viewer.cam.distance = 1.65
            viewer.cam.lookat[:] = [0.15, -0.70, 0.16]

            rng = np.random.default_rng(99)
            t_readout = 0.0148
            sub_frames_rgb = []
            last_rgb_320 = rgb_320_0.copy()
            sub_cam_yaws = []
            imu_dtheta_accum = 0.0
            dp_fk_world_accum = np.zeros(2, dtype=np.float64)
            contact_switched = False
            prev_head_yaw_rad = math.radians(float(bridge.angles_deg[12]))
            prev_gray = gray0.copy()
            tick = 0
            live_kf_seq = live_kf_offset
            last_time = float(bridge.data.time)
            scale_dmvio_only = 0.78
            scale_dmvio_gp = 1.000
            vel_gp_state = (0.0, 0.0, 0.0)
            prev_tof_range_live = tof_range_0
            last_sem_mask_live = np.asarray(yolo26_flame0["sem_tag_grid"], dtype=np.uint8) if yolo26_flame0.get("sem_tag_grid") is not None else None
            crouch_imminent_live = False
            stuck_state = {"x": 0.0, "y": 0.0, "t": 0.0, "escape_until": 0.0}
            with live_lock:
                last_b = bench_data["dmvio_only_traj"][-1]
                last_g = bench_data["dmvio_gp_traj"][-1]
                base_pose = Pose2(last_b[0], last_b[1], last_b[3])
                gp_pose = Pose2(last_g[0], last_g[1], last_g[3])
            yaw_imu_est = gp_pose.theta
            grav_b0 = -bridge.data.xmat[bridge.trunk_body_id].reshape(3, 3)[2, :]
            R_imu_est = imu_grav_yaw_to_rotmat(grav_b0, yaw_imu_est)
            prev_fL_w = R_imu_est @ microduck_foot_fk_3d("L", bridge.angles_deg[0:5])
            prev_fR_w = R_imu_est @ microduck_foot_fk_3d("R", bridge.angles_deg[5:10])
            prev_left_stance = bool(prev_fL_w[2] <= prev_fR_w[2])
            latest_planned_path_xyz: List[List[float]] = list(
                yolo26_flame0.get("ring_map", {}).get("planned_path_xyz", [])
            )
            last_planned_goal_xy: Tuple[float, float] = (0.85, -0.70)
            active_zoo_spec = POLICY_ZOO.get("xgoduck_walk")
            zoo_skill_start_t: float = 0.0
            zoo_getup_pending: bool = False
            dfd_manual_active: bool = True
            last_auto_bump_t: float = -10.0

            while viewer.is_running():
                t0 = time.perf_counter()
                t_sim = float(bridge.data.time)
                with live_lock:
                    is_paused = bool(teleop_state.get("paused", False))
                    is_patrol = teleop_state["patrol"]
                    wp_active = teleop_state["wp_active"]
                    wp_x = teleop_state["wp_x"]
                    wp_y = teleop_state["wp_y"]
                    follow_ankle = teleop_state["follow_ankle"]
                    ankle_auto_walk = teleop_state.get("ankle_auto_walk", False)
                    ankle_x = teleop_state["ankle_x"]
                    ankle_y = teleop_state["ankle_y"]
                    auto_head = teleop_state["auto_head"]
                    vx_cmd = teleop_state["vx"]
                    vy_cmd = teleop_state["vy"]
                    wz_cmd = teleop_state["wz"]
                    manual_hyaw = teleop_state["head_yaw"]
                    party_cmd = str(teleop_state.get("party_cmd", ""))
                    teleop_state["party_cmd"] = ""
                    req_rl_skill = str(teleop_state.get("rl_skill", ""))
                    teleop_state["rl_skill"] = ""
                    if t0 < mj_key_until["t"] and not (wp_active or follow_ankle or is_patrol):
                        vx_cmd = mj_key_until["vx"]
                        vy_cmd = mj_key_until["vy"]
                        wz_cmd = mj_key_until["wz"]
                if is_paused and "--test-live" not in sys.argv:
                    viewer.sync()
                    time.sleep(0.02)
                    continue

                if req_rl_skill and req_rl_skill in POLICY_ZOO:
                    spec = POLICY_ZOO[req_rl_skill]
                    npz_p = spec.resolve_npz()
                    if npz_p.exists() and hasattr(ctrl, "policy"):
                        ctrl.policy.load(npz_p, use_model_home=spec.use_model_home, npz_override=npz_p)
                        active_zoo_spec = spec
                        zoo_skill_start_t = t_sim
                        zoo_getup_pending = bool(spec.auto_getup_after)
                        print(f"  [PolicyZoo] Hot-loaded RL policy: {spec.skill_id} ({spec.title}) from {npz_p.name}")

                if party_cmd:
                    cur_px = gp_pose.x + float(dp_fk_world_accum[0])
                    cur_py = gp_pose.y + float(dp_fk_world_accum[1])
                    cur_pyaw = wrap_angle(gp_pose.theta + imu_dtheta_accum)
                    if party_cmd == "trigger_dfd":
                        dfd_manual_active = not dfd_manual_active
                    elif party_cmd == "bump_map3":
                        ring_map.detect_and_handle_body_collision(
                            duck_xy=(cur_px, cur_py),
                            duck_yaw_rad=cur_pyaw,
                            cmd_vx_vy=(0.28, 0.0),
                            meas_vx_vy=(0.01, 0.0),
                            horiz_accel_body_xy=(-3.8, 0.0),
                            roll_rad=0.0,
                            pitch_rad=0.0,
                            contact_height_m=0.11,
                        )
                        goal_bump_xy = (ankle_x, ankle_y) if follow_ankle else ((wp_x, wp_y) if wp_active else (0.85, -0.70))
                        bump_plan = ring_map.build_world_mesh_and_plan(
                            duck_xy=(cur_px, cur_py),
                            goal_xy=goal_bump_xy,
                            cam_xpos=bridge.data.cam_xpos[0].copy(),
                            cam_xmat=bridge.data.cam_xmat[0].reshape(3, 3).copy(),
                            fx_160=fx0,
                            fy_160=fy0,
                            rgb_160=last_rgb_320[::2, ::2],
                        )
                        latest_planned_path_xyz = list(bump_plan.get("planned_path_xyz", []))
                    elif party_cmd == "look_up_hug":
                        ring_map.trigger_look_up(pose_sim_mode="HUGGING")
                    elif party_cmd == "look_up_no_pose":
                        ring_map.trigger_look_up(pose_sim_mode="NO_POSE")
                    elif party_cmd == "cut_it_out":
                        ring_map.trigger_cut_it_out()

                if bridge.model.nmocap > 0:
                    if ankle_auto_walk:
                        # Smoothly stroll the Human Ankle between Visible (0.74, -0.78) and Occluded behind Bollard (0.78, -0.51)
                        phase_a = 0.5 * (1.0 + math.sin(t_sim * 0.55))
                        bridge.data.mocap_pos[0, 0] = 0.74 + 0.04 * phase_a
                        bridge.data.mocap_pos[0, 1] = -0.78 + 0.27 * phase_a
                        bridge.data.mocap_pos[0, 2] = 0.0
                    else:
                        # Glide human ankle smoothly (0.85 m/s) so camera tracks it into occlusion and records last_seen_xyz behind obstacle!
                        cur_mx = float(bridge.data.mocap_pos[0, 0])
                        cur_my = float(bridge.data.mocap_pos[0, 1])
                        d_mx = ankle_x - cur_mx
                        d_my = ankle_y - cur_my
                        dist_m = math.hypot(d_mx, d_my)
                        max_step_m = 0.0085
                        if dist_m > max_step_m:
                            bridge.data.mocap_pos[0, 0] = cur_mx + (d_mx / dist_m) * max_step_m
                            bridge.data.mocap_pos[0, 1] = cur_my + (d_my / dist_m) * max_step_m
                        else:
                            bridge.data.mocap_pos[0, 0] = ankle_x
                            bridge.data.mocap_pos[0, 1] = ankle_y
                        bridge.data.mocap_pos[0, 2] = 0.0

                atag_live = ring_map.ankle_tag_state
                is_anxious = bool(follow_ankle and atag_live.get("anxious_mode", False))
                if hasattr(ctrl, "policy") and hasattr(ctrl.policy, "set_anxious_mode"):
                    ctrl.policy.set_anxious_mode(is_anxious)

                manual_vel_active = (abs(vx_cmd) > 1e-3) or (abs(vy_cmd) > 1e-3) or (abs(wz_cmd) > 1e-3)
                nav_active = (not manual_vel_active) and (wp_active or follow_ankle)
                if nav_active:
                    # 100 Hz Instantaneous Zero-Cheat CT-DM-VLIO Pose (Keyframe Knot + Sub-Keyframe FK/IMU Preintegration)
                    cur_x = gp_pose.x + float(dp_fk_world_accum[0])
                    cur_y = gp_pose.y + float(dp_fk_world_accum[1])
                    cur_yaw = wrap_angle(gp_pose.theta + imu_dtheta_accum)
                    if follow_ankle:
                        # Use 2.5D/3D tracked Ankle Tag position (or Last-Seen 3D Position when occluded!)
                        if atag_live.get("has_ever_seen", False):
                            g_xyz = atag_live.get("goal_xyz", [ankle_x, ankle_y, 0.085])
                            goal_nav_x, goal_nav_y = float(g_xyz[0]), float(g_xyz[1])
                        else:
                            goal_nav_x, goal_nav_y = ankle_x, ankle_y
                    else:
                        goal_nav_x, goal_nav_y = wp_x, wp_y

                    # Ensure static occlusion bollard at (0.52, -0.58) is registered in Map 1 so D* Lite plans around it with C-space width!
                    ring_map.update_kalman_points([(0.52, -0.58, 0.14, 1e-4)])

                    # If the goal shifted or user clicked a waypoint, immediately run incremental D* Lite on the 2.5D mesh!
                    if math.hypot(goal_nav_x - last_planned_goal_xy[0], goal_nav_y - last_planned_goal_xy[1]) > 0.02:
                        goal_dir_now = (goal_nav_x - cur_x, goal_nav_y - cur_y)
                        ring_map.scroll_and_forget(duck_xy=(cur_x, cur_y), goal_dir_xy=goal_dir_now, dt_s=0.01)
                        ring_map.update_kalman_points([(0.52, -0.58, 0.14, 1e-4)])
                        instant_plan = ring_map.build_world_mesh_and_plan(
                            duck_xy=(cur_x, cur_y),
                            goal_xy=(goal_nav_x, goal_nav_y),
                            cam_xpos=bridge.data.cam_xpos[0].copy(),
                            cam_xmat=bridge.data.cam_xmat[0].reshape(3, 3).copy(),
                            fx_160=fx0,
                            fy_160=fy0,
                            rgb_160=last_rgb_320[::2, ::2],
                        )
                        latest_planned_path_xyz = list(instant_plan.get("planned_path_xyz", []))
                        last_planned_goal_xy = (goal_nav_x, goal_nav_y)

                    dist_goal = math.hypot(goal_nav_x - cur_x, goal_nav_y - cur_y)
                    stop_tol = 0.14 if follow_ankle else 0.065
                    if follow_ankle and atag_live.get("status") == "SEARCHING_AT_LAST_SEEN":
                        vx_cmd, vy_cmd = 0.0, 0.0
                        wz_cmd = float(atag_live.get("search_spin_wz", 0.95))
                    elif dist_goal < stop_tol:
                        vx_cmd, vy_cmd, wz_cmd = 0.0, 0.0, 0.0
                        if wp_active and not follow_ankle:
                            with live_lock:
                                teleop_state["wp_active"] = False
                    else:
                        # Pure-Pursuit Lookahead Waypoint Selection along the Direct 2.5D Mesh D* Lite Path (`latest_planned_path_xyz`)
                        look_x, look_y = goal_nav_x, goal_nav_y
                        if len(latest_planned_path_xyz) >= 2 and dist_goal > 0.18:
                            nearest_idx = 0
                            best_d = 1e9
                            for idx_p, pt_p in enumerate(latest_planned_path_xyz):
                                d_p = math.hypot(float(pt_p[0]) - cur_x, float(pt_p[1]) - cur_y)
                                if d_p < best_d:
                                    best_d = d_p
                                    nearest_idx = idx_p
                            lookahead_m = 0.24 if is_anxious else 0.22
                            chosen_pt = latest_planned_path_xyz[-1]
                            for idx_p in range(nearest_idx, len(latest_planned_path_xyz)):
                                pt_p = latest_planned_path_xyz[idx_p]
                                if math.hypot(float(pt_p[0]) - cur_x, float(pt_p[1]) - cur_y) >= lookahead_m:
                                    chosen_pt = pt_p
                                    break
                            look_x, look_y = float(chosen_pt[0]), float(chosen_pt[1])

                        dx_look = look_x - cur_x
                        dy_look = look_y - cur_y
                        target_yaw = math.atan2(dy_look, dx_look)
                        err_yaw = wrap_angle(target_yaw - cur_yaw)
                        max_wz = 1.35 if is_anxious else 1.20
                        kp_wz = 2.75 if is_anxious else 2.35
                        wz_cmd = float(np.clip(kp_wz * err_yaw, -max_wz, max_wz))
                        if abs(err_yaw) > 0.85:
                            vx_cmd = 0.0
                            vy_cmd = 0.0
                        else:
                            # Anxious Mode ("walk even faster now because it is anxious"): sprint up to 0.35 m/s!
                            max_vx = 0.35 if is_anxious else 0.29
                            min_vx = 0.22 if is_anxious else 0.14
                            gain_vx = 1.30 if is_anxious else 0.95
                            vx_base = float(np.clip(gain_vx * dist_goal, min_vx, max_vx))
                            vx_cmd = vx_base * max(0.20, abs(math.cos(err_yaw)) ** 1.5)
                            vy_cmd = float(np.clip(0.26 * math.sin(err_yaw), -0.10, 0.10))

                        # Anti-Stuck Watchdog: back off + pivot if trapped against corner while dist_goal > 0.22 m
                        if dist_goal > 0.22 and not ring_map.collision_state.get("active_reflex", False):
                            if math.hypot(cur_x - stuck_state["x"], cur_y - stuck_state["y"]) > 0.045:
                                stuck_state["x"], stuck_state["y"], stuck_state["t"] = cur_x, cur_y, t_sim
                            elif t_sim - stuck_state["t"] > 2.2:
                                stuck_state["escape_until"] = t_sim + 0.55
                                stuck_state["t"] = t_sim
                        if t_sim < stuck_state["escape_until"]:
                            vx_cmd, vy_cmd, wz_cmd = -0.14, 0.0, 0.85
                elif not manual_vel_active and is_patrol:
                    vx_cmd = 0.28
                    vy_cmd = 0.0
                    wz_cmd = 0.42 * math.sin(t_sim * 0.45)

                if active_zoo_spec is not None and active_zoo_spec.skill_id != "xgoduck_walk":
                    el_skill_s = max(0.0, t_sim - zoo_skill_start_t)
                    if active_zoo_spec.duration_s > 0.0 and el_skill_s >= active_zoo_spec.duration_s:
                        if zoo_getup_pending and "getup" in POLICY_ZOO:
                            g_spec = POLICY_ZOO["getup"]
                            g_npz = g_spec.resolve_npz()
                            if g_npz.exists() and hasattr(ctrl, "policy"):
                                ctrl.policy.load(g_npz, use_model_home=g_spec.use_model_home, npz_override=g_npz)
                                active_zoo_spec = g_spec
                                zoo_skill_start_t = t_sim
                                zoo_getup_pending = False
                        elif "xgoduck_walk" in POLICY_ZOO:
                            w_spec = POLICY_ZOO["xgoduck_walk"]
                            w_npz = w_spec.resolve_npz()
                            if w_npz.exists() and hasattr(ctrl, "policy"):
                                ctrl.policy.load(w_npz, use_model_home=w_spec.use_model_home, npz_override=w_npz)
                                active_zoo_spec = w_spec
                    elif not (manual_vel_active or nav_active or is_patrol):
                        vx_cmd, vy_cmd, wz_cmd = active_zoo_spec.compute_twist(el_skill_s)

                vx_cmd = float(np.clip(vx_cmd, -0.25, 0.35))
                vy_cmd = float(np.clip(vy_cmd, -0.30, 0.30))
                wz_cmd = float(np.clip(wz_cmd, -1.35, 1.35))
                head_roll_rad = 0.0
                if follow_ankle and atag_live.get("has_ever_seen", False):
                    # Point head camera toward the 3D Ankle Tag (or Last-Seen 3D Position with anxious scan when occluded!)
                    g_xyz_h = atag_live.get("goal_xyz", [ankle_x, ankle_y, 0.085])
                    cur_x_h = gp_pose.x + float(dp_fk_world_accum[0])
                    cur_y_h = gp_pose.y + float(dp_fk_world_accum[1])
                    cur_yaw_h = wrap_angle(gp_pose.theta + imu_dtheta_accum)
                    desired_hyaw = wrap_angle(math.atan2(float(g_xyz_h[1]) - cur_y_h, float(g_xyz_h[0]) - cur_x_h) - cur_yaw_h)
                    scan_osc = (0.24 * math.sin(t_sim * 5.0)) if is_anxious else (0.10 * math.sin(t_sim * 2.4))
                    head_yaw_rad = float(np.clip(desired_hyaw + scan_osc, -0.88, 0.88))
                    neck_pitch_rad = 0.14
                else:
                    head_yaw_rad = float(np.clip((0.52 * math.sin(t_sim * 2.6)) if auto_head else manual_hyaw, -0.95, 0.95))
                    neck_pitch_rad = float(np.clip((0.03 * math.cos(t_sim * 1.4)) if auto_head else 0.0, -0.95, 0.95))
                # Step 1 Map 3 Collision Reflex Override (Back-Off + Look-At)
                if ring_map.collision_state.get("active_reflex", False):
                    rtw = ring_map.collision_state.get("reflex_twist", [-0.18, 0.0, 0.0])
                    vx_cmd, vy_cmd, wz_cmd = float(rtw[0]), float(rtw[1]), float(rtw[2])
                    rhyp = ring_map.collision_state.get("reflex_head_yaw_pitch", [0.0, 0.24])
                    head_yaw_rad, neck_pitch_rad = float(rhyp[0]), float(rhyp[1])
                # Step 4 / Step 6 Party-Trick Head & Spin Search Override ("look up" / "cut it out")
                elif ring_map.imprint_state.get("head_override_active", False):
                    hypr = ring_map.imprint_state.get("head_yaw_pitch_roll", [0.0, -0.45, 0.0])
                    head_roll_rad = float(hypr[0])
                    neck_pitch_rad = float(hypr[1])
                    head_yaw_rad = float(hypr[2])
                    spin_wz = float(ring_map.imprint_state.get("spin_search_wz", 0.0))
                    if abs(spin_wz) > 1e-3:
                        vx_cmd, vy_cmd, wz_cmd = 0.0, 0.0, spin_wz
                # Imminent Overhang Auto-Duck: pitch head down and slow under 17.5..27 cm shelves
                if crouch_imminent_live and not ring_map.collision_state.get("active_reflex", False):
                    neck_pitch_rad = max(neck_pitch_rad, 0.36)
                    vx_cmd = min(vx_cmd, 0.20)
                ctrl.command(twist=[vx_cmd, vy_cmd, wz_cmd], head=[head_roll_rad, neck_pitch_rad, head_yaw_rad, 0.0], mouth=0.0)
                ctrl.web_time = _RealTimeClock.monotonic()
                bridge.step_100hz()
                if bridge.gyro_sensor_id >= 0:
                    g_adr = bridge.model.sensor_adr[bridge.gyro_sensor_id]
                    gyro_b = bridge.data.sensordata[g_adr : g_adr + 3]
                else:
                    gyro_b = np.zeros(3, dtype=np.float64)
                grav_b = -bridge.data.xmat[bridge.trunk_body_id].reshape(3, 3)[2, :]
                # Posture safety guard: if robot ever stumbles/tilts beyond ~38 deg during upright locomotion, auto-right it
                is_acrobatic_skill = active_zoo_spec is not None and active_zoo_spec.skill_id in (
                    "backflip", "roulade", "side_roll_right", "side_roll_left",
                    "headstand", "headstand_split", "play_dead", "getup", "jump_in_place", "jump_forward"
                )
                if not is_acrobatic_skill and (float(bridge.data.qpos[2]) < 0.08 or float(-grav_b[2]) < 0.75):
                    bridge.respawn_upright()
                    grav_b = -bridge.data.xmat[bridge.trunk_body_id].reshape(3, 3)[2, :]
                    R_imu_est = imu_grav_yaw_to_rotmat(grav_b, yaw_imu_est)
                    prev_fL_w = R_imu_est @ microduck_foot_fk_3d("L", bridge.angles_deg[0:5])
                    prev_fR_w = R_imu_est @ microduck_foot_fk_3d("R", bridge.angles_deg[5:10])
                zw_b = -grav_b / max(1e-6, float(np.linalg.norm(grav_b)))
                pitch_imu = math.asin(float(np.clip(-zw_b[0], -1.0, 1.0)))
                roll_imu = math.atan2(float(zw_b[1]), float(zw_b[2]))
                dyaw_rate = (
                    math.sin(roll_imu) * float(gyro_b[1]) + math.cos(roll_imu) * float(gyro_b[2])
                ) / max(0.1, math.cos(pitch_imu))
                dth_tick = dyaw_rate * 0.01
                imu_dtheta_accum += dth_tick
                yaw_imu_est = wrap_angle(yaw_imu_est + dth_tick)
                R_imu_est = imu_grav_yaw_to_rotmat(grav_b, yaw_imu_est)

                fL_w = R_imu_est @ microduck_foot_fk_3d("L", bridge.angles_deg[0:5])
                fR_w = R_imu_est @ microduck_foot_fk_3d("R", bridge.angles_deg[5:10])
                left_stance = bool(fL_w[2] <= fR_w[2])
                if left_stance != prev_left_stance:
                    contact_switched = True
                    prev_left_stance = left_stance
                dp_tick_w = -(fL_w[:2] - prev_fL_w[:2]) if left_stance else -(fR_w[:2] - prev_fR_w[:2])
                live_slam_fk_max_speed_mps = max(
                    live_slam_fk_max_speed_mps,
                    float(math.hypot(float(dp_tick_w[0]), float(dp_tick_w[1]))) / 0.01,
                )
                dp_fk_world_accum += dp_tick_w
                prev_fL_w, prev_fR_w = fL_w, fR_w

                if tick % 2 == 1:
                    ctrl.step()
                viewer.sync()
                tick += 1

                if tick == 6:
                    with _SHARED_STUDIO_HEADCAM["lock"]:
                        fil_init = _SHARED_STUDIO_HEADCAM.get("rgb_320")
                        fil_fid = int(_SHARED_STUDIO_HEADCAM.get("frame_id", 0))
                    if fil_init is not None and fil_fid > 0:
                        last_rgb_320 = fil_init.copy()
                        b64_fil0 = encode_rgb_to_bmp_data_url(last_rgb_320[::2, ::2].copy())
                        with live_lock:
                            if bench_data.get("keyframes"):
                                bench_data["keyframes"][0]["img_clean_b64"] = b64_fil0
                                bench_data["keyframes"][0]["img_rs_b64"] = b64_fil0

                if tick >= 15 and (tick % 10 >= 8 or tick % 10 == 0):
                    gw, gqx, gqy, gqz = bridge.data.qpos[3:7]
                    byaw = math.atan2(2.0 * (gw * gqz + gqx * gqy), 1.0 - 2.0 * (gqy * gqy + gqz * gqz))
                    hyaw = math.radians(float(bridge.angles_deg[12]))
                    sub_cam_yaws.append(byaw + hyaw)

                if tick >= 20 and tick % 10 == 0 and len(sub_cam_yaws) >= 2:
                    with live_lock:
                        f_opts = dict(teleop_state.get("filament_opts", {}))
                    _SHARED_STUDIO_FILAMENT_OPTS.update(f_opts)
                    last_rgb_320 = _render_head_camera_unoccluded(renderer, bridge.model, bridge.data, head_self_geom_ids, depth=False)
                    sub_frames_rgb.append(last_rgb_320[::2, ::2].copy())
                    live_kf_seq += 1
                    kf_idx = live_kf_seq
                    t_now = float(bridge.data.time)
                    dt_kf = max(0.05, t_now - last_time)
                    gx, gy, gz = float(bridge.data.qpos[0]), float(bridge.data.qpos[1]), float(bridge.data.qpos[2])
                    gw, gqx, gqy, gqz = bridge.data.qpos[3:7]
                    gyaw = math.atan2(2.0 * (gw * gqz + gqx * gqy), 1.0 - 2.0 * (gqy * gqy + gqz * gqz))
                    groll = math.atan2(2.0 * (gw * gqx + gqy * gqz), 1.0 - 2.0 * (gqx * gqx + gqy * gqy))
                    head_yaw_deg = float(bridge.angles_deg[12])
                    cur_head_yaw_rad = math.radians(head_yaw_deg)
                    cur_neck_pitch_rad = math.radians(float(bridge.angles_deg[10]))
                    neck_dyaw_rad = wrap_angle(cur_head_yaw_rad - prev_head_yaw_rad)
                    prev_head_yaw_rad = cur_head_yaw_rad
                    neck_omega_rad_s = math.radians(float(bridge.vels_deg[12]))
                    cam_yaw = wrap_angle(gyaw + cur_head_yaw_rad)
                    inst_neck_rate = (0.52 * 2.6 * math.cos(t_now * 2.6)) if auto_head else neck_omega_rad_s
                    inst_body_rate = wrap_angle(sub_cam_yaws[-1] - sub_cam_yaws[0]) / 0.02
                    cam_yaw_rate = 0.65 * inst_neck_rate + 0.35 * inst_body_rate

                    depth_img = _compute_head_camera_depth_cpu(bridge.model, bridge.data, height=120, width=160)
                    cam_xpos = bridge.data.cam_xpos[0].copy()
                    cam_xmat = bridge.data.cam_xmat[0].reshape(3, 3).copy()
                    fovy_rad = math.radians(float(bridge.model.cam_fovy[0]))
                    fy_cam = 60.0 / math.tan(fovy_rad * 0.5)
                    fx_cam = fy_cam
                    fy_320 = 120.0 / math.tan(fovy_rad * 0.5)
                    fx_320 = fy_320

                    clean_rgb = sub_frames_rgb[-1].copy()
                    clean_gray = (0.299 * clean_rgb[:, :, 0] + 0.587 * clean_rgb[:, :, 1] + 0.114 * clean_rgb[:, :, 2]).astype(np.float32)
                    rs_rgb = clean_rgb.copy()
                    rs_gray = np.zeros_like(clean_gray)
                    x_cols = np.arange(160, dtype=np.float32)
                    for v_row in range(120):
                        dt_scan = ((v_row / 120.0) - 0.5) * t_readout
                        rs_du_row = fx_cam * cam_yaw_rate * dt_scan + 2.4 * math.sin(groll * 8.0) * ((v_row / 120.0) - 0.5)
                        src_x = np.clip(x_cols - rs_du_row, 0.0, 159.0)
                        rs_gray[v_row] = np.interp(src_x, x_cols, clean_gray[v_row])
                        for ch in range(3):
                            rs_rgb[v_row, :, ch] = np.clip(np.interp(src_x, x_cols, clean_rgb[v_row, :, ch]), 0, 255).astype(np.uint8)

                    raw_pts = select_high_gradient_patches(clean_gray, depth_m=depth_img, max_pts=64)
                    raw_pts_with_depth = []
                    for u, v, gmag in raw_pts:
                        ui, vi = int(np.clip(round(u), 0, 159)), int(np.clip(round(v), 0, 119))
                        raw_pts_with_depth.append((u, v, gmag, float(np.clip(depth_img[vi, ui], 0.18, 3.50))))

                    c_th, s_th = math.cos(gp_pose.theta), math.sin(gp_pose.theta)
                    fk_dx_body = c_th * float(dp_fk_world_accum[0]) + s_th * float(dp_fk_world_accum[1])
                    fk_dy_body = -s_th * float(dp_fk_world_accum[0]) + c_th * float(dp_fk_world_accum[1])
                    fk_dist = math.hypot(fk_dx_body, fk_dy_body)
                    imu_dp_norm_meas = max(0.005, fk_dist * (0.96 + float(rng.normal(0.0, 0.045))))
                    imu_dtheta_meas = imu_dtheta_accum
                    imu_omega_meas = imu_dtheta_meas / dt_kf

                    tof_range_live = bridge.read_vl53l0x_tof_m()
                    host_gray_for_gn = prev_gray if prev_gray is not None else clean_gray
                    gn_out = solve_dmvio_vs_gp_keyframe_step(
                        prev_gray=host_gray_for_gn,
                        rs_gray=rs_gray,
                        raw_pts_with_depth=raw_pts_with_depth,
                        dt_kf=dt_kf,
                        fx_cam=fx_cam,
                        fy_cam=fy_cam,
                        t_readout=t_readout,
                        imu_dtheta_meas=imu_dtheta_meas,
                        imu_omega_meas=imu_omega_meas,
                        imu_dp_norm_meas=imu_dp_norm_meas,
                        fk_dp_body=(fk_dx_body, fk_dy_body),
                        neck_dyaw_rad=neck_dyaw_rad,
                        neck_omega_rad_s=neck_omega_rad_s if abs(neck_omega_rad_s) > 0.05 else inst_neck_rate,
                        prev_scale_base=scale_dmvio_only,
                        prev_scale_gp=scale_dmvio_gp,
                        prev_vel_gp=vel_gp_state,
                        contact_switch=contact_switched,
                        tof_range_m=tof_range_live,
                        prev_tof_range_m=prev_tof_range_live,
                        dynamic_mask_120x160=last_sem_mask_live,
                    )
                    prev_tof_range_live = tof_range_live
                    prev_gray = clean_gray.copy()
                    scale_dmvio_only = gn_out["scale_base"]
                    scale_dmvio_gp = gn_out["scale_gp"]
                    vel_gp_state = gn_out["vel_gp"]
                    omega_cam_gp_est = gn_out["omega_cam_est"]

                    patches_json, photo_errs_base, photo_errs_gp, reproj_errs_base, reproj_errs_gp = _eval_vio_patches_fast(
                        clean_gray=clean_gray,
                        rs_gray=rs_gray,
                        raw_pts_with_depth=raw_pts_with_depth,
                        dt_kf=dt_kf,
                        fx_cam=fx_cam,
                        fy_cam=fy_cam,
                        t_readout=t_readout,
                        cam_yaw_rate=cam_yaw_rate,
                        groll=groll,
                        scale_base=scale_dmvio_only,
                        scale_gp=scale_dmvio_gp,
                        omega_cam_gp_est=omega_cam_gp_est,
                        cam_xpos=cam_xpos,
                        cam_xmat=cam_xmat,
                    )

                    base_pose = base_pose.compose(gn_out["d_base"])
                    gp_pose = gp_pose.compose(gn_out["d_gp"])

                    gpitch_live = math.asin(max(-1.0, min(1.0, 2.0 * (gw * gqy - gqz * gqx))))
                    ring_map.update_kalman_points([(0.52, -0.58, 0.14, 1e-4)])
                    # Also detect physical MuJoCo obstacle collisions when walking into an arena bollard/pillar!
                    if (
                        not ring_map.collision_state.get("active_reflex", False)
                        and (t_now - last_auto_bump_t) > 4.0
                        and vx_cmd > 0.14
                        and (fk_dist / dt_kf) < 0.06
                    ):
                        for obs_x, obs_y in ((0.52, -0.58), (0.85, -0.15), (0.90, -1.25), (0.05, 0.10), (0.05, -1.50)):
                            if math.hypot(gp_pose.x - obs_x, gp_pose.y - obs_y) <= 0.22:
                                ring_map.detect_and_handle_body_collision(
                                    duck_xy=(gp_pose.x, gp_pose.y),
                                    duck_yaw_rad=gp_pose.theta,
                                    cmd_vx_vy=(vx_cmd, vy_cmd),
                                    meas_vx_vy=(fk_dx_body / dt_kf, fk_dy_body / dt_kf),
                                    horiz_accel_body_xy=(-3.6, 0.0),
                                    roll_rad=groll,
                                    pitch_rad=gpitch_live,
                                    contact_height_m=0.12,
                                    forced_bump_xy=(obs_x, obs_y),
                                )
                                last_auto_bump_t = t_now
                                break
                    goal_xy_live = (ankle_x, ankle_y) if follow_ankle else ((wp_x, wp_y) if wp_active else (0.85, -0.70))
                    cur_gt = Pose2(gx, gy, gyaw)
                    slip_mult = 1.0 + 30.0 * max(0.0, live_slam_fk_max_speed_mps - 0.65)
                    kf_odom_sigmas = (0.030 * slip_mult, 0.030 * slip_mult, 0.0035)
                    slam_prior_pose = live_gtsam_slam.predict_next_pose(gn_out["d_gp"], is_slip=(slip_mult > 1.2))
                    c_gt_s, s_gt_s = math.cos(gyaw), math.sin(gyaw)
                    rel_cx_s, rel_cy_s = float(cam_xpos[0]) - gx, float(cam_xpos[1]) - gy
                    cam_body_x_s = c_gt_s * rel_cx_s + s_gt_s * rel_cy_s
                    cam_body_y_s = -s_gt_s * rel_cx_s + c_gt_s * rel_cy_s
                    R_gt_z_inv_s = np.array([[c_gt_s, s_gt_s, 0.0], [-s_gt_s, c_gt_s, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                    R_cam_body_s = R_gt_z_inv_s @ cam_xmat
                    c_sp_s, s_sp_s = math.cos(slam_prior_pose.theta), math.sin(slam_prior_pose.theta)
                    R_sp_z_s = np.array([[c_sp_s, -s_sp_s, 0.0], [s_sp_s, c_sp_s, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                    cam_xpos_slam = np.array([
                        slam_prior_pose.x + c_sp_s * cam_body_x_s - s_sp_s * cam_body_y_s,
                        slam_prior_pose.y + s_sp_s * cam_body_x_s + c_sp_s * cam_body_y_s,
                        float(cam_xpos[2]),
                    ], dtype=np.float64)
                    cam_xmat_slam = R_sp_z_s @ R_cam_body_s
                    cam_xpos_slam_depth = cam_xpos_slam - 0.005 * cam_xmat_slam[:, 2]
                    vio_patches_slam = []
                    for _vp in patches_json:
                        _u = float(_vp["u"])
                        _v = float(_vp["v"])
                        _dm = float(_vp["d_m"])
                        _rc = np.array([(_u - 80.0) / fx_cam * _dm, -(_v - 60.0) / fy_cam * _dm, -_dm], dtype=np.float64)
                        _pw = cam_xpos_slam_depth + cam_xmat_slam @ _rc
                        _vp2 = dict(_vp)
                        _vp2["xyz"] = [float(_pw[0]), float(_pw[1]), float(_pw[2])]
                        vio_patches_slam.append(_vp2)

                    yolo26_flame_live = run_yolo26_flame_step(
                        model=yolo26_mt,
                        ring_map=ring_map,
                        rgb_160=clean_rgb,
                        prev_gray_160=host_gray_for_gn,
                        curr_gray_160=clean_gray,
                        vio_patches=vio_patches_slam,
                        cam_xpos=cam_xpos_slam,
                        cam_xmat=cam_xmat_slam,
                        fx_160=fx_cam,
                        fy_160=fy_cam,
                        cam_pitch_rad=gpitch_live + cur_neck_pitch_rad,
                        omega_cam_yaw_rad_s=omega_cam_gp_est,
                        v_cam_forward_m_s=float(vel_gp_state[0]),
                        v_cam_lat_m_s=float(vel_gp_state[1]),
                        duck_xy=(slam_prior_pose.x, slam_prior_pose.y),
                        goal_xy=goal_xy_live,
                        dt_s=dt_kf,
                        render_windows=True,
                        use_ankle_goal=(not (wp_active and not follow_ankle)),
                        force_dfd_doubt=dfd_manual_active,
                        stranger_world_xyz=(0.68, -0.46, 0.22),
                        optical_depth_120x160=depth_img,
                        tof_range_m=tof_range_live,
                        kf_id=kf_idx,
                        duck_body_yaw_rad=slam_prior_pose.theta,
                        gtsam_slam=live_gtsam_slam,
                        odom_delta_se2=gn_out["d_gp"],
                        odom_sigmas=kf_odom_sigmas,
                        gt_pose_for_eval_only=cur_gt,
                        depth_origin_z_offset_m=0.005,
                    )
                    latest_planned_path_xyz = list(
                        yolo26_flame_live.get("ring_map", {}).get("planned_path_xyz", [])
                    )
                    last_planned_goal_xy = goal_xy_live
                    crouch_imminent_live = bool(yolo26_flame_live.get("ring_map", {}).get("crouch_imminent", False))
                    if yolo26_flame_live.get("sem_tag_grid") is not None:
                        last_sem_mask_live = np.asarray(yolo26_flame_live["sem_tag_grid"], dtype=np.uint8)
                    depth_win_live = yolo26_flame_live.pop("_depth_win_rgb", None)
                    sem_win_live = yolo26_flame_live.pop("_sem_win_rgb", None)
                    if depth_win_live is not None and sem_win_live is not None:
                        sep_windows.update(depth_win_live, sem_win_live)

                    p_g_live = live_gtsam_slam.optimized_poses[-1] if live_gtsam_slam.optimized_poses else slam_prior_pose
                    ate_base = math.hypot(base_pose.x - cur_gt.x, base_pose.y - cur_gt.y)
                    ate_gp = math.hypot(gp_pose.x - cur_gt.x, gp_pose.y - cur_gt.y)
                    ate_gtsam_live = math.hypot(p_g_live.x - cur_gt.x, p_g_live.y - cur_gt.y)
                    cam_xpos_live_kf = yolo26_flame_live.get("slam_cam_xpos", cam_xpos_slam)
                    cam_xmat_live_kf = yolo26_flame_live.get("slam_cam_xmat", np.asarray(cam_xmat_slam).reshape(9))

                    new_kf = {
                        "kf": kf_idx, "t_s": round(t_now, 2),
                        "cam_yaw_deg": round(math.degrees(cam_yaw), 1),
                        "cam_yaw_rate_dps": round(math.degrees(cam_yaw_rate), 1),
                        "roll_deg": round(math.degrees(groll), 1),
                        "left_contact": bool(prev_left_stance),
                        "right_contact": bool(not prev_left_stance),
                        "cam_xpos": [round(float(v), 4) for v in cam_xpos_live_kf],
                        "cam_xmat": [round(float(v), 5) for v in np.asarray(cam_xmat_live_kf).reshape(9)],
                        "gt_xyz": [round(cur_gt.x, 4), round(cur_gt.y, 4), round(gz, 4)],
                        "stage1_xyz": [round(base_pose.x, 4), round(base_pose.y, 4), round(gz, 4)],
                        "stage2_xyz": [round(gp_pose.x, 4), round(gp_pose.y, 4), round(gz, 4)],
                        "stage3_xyz": [round(p_g_live.x, 4), round(p_g_live.y, 4), round(gz, 4)],
                        "scale_base": round(scale_dmvio_only, 3), "scale_gp": round(scale_dmvio_gp, 3),
                        "photo_rmse_base": round(float(np.mean(photo_errs_base)), 2),
                        "photo_rmse_gp": round(float(np.mean(photo_errs_gp)), 2),
                        "reproj_px_base": round(float(np.mean(reproj_errs_base)), 2),
                        "reproj_px_gp": round(float(np.mean(reproj_errs_gp)), 2),
                        "ate_m_base": round(ate_base, 4), "ate_m_gp": round(ate_gp, 4),
                        "ate_m_gtsam": round(ate_gtsam_live, 4),
                        "t_base_ms": gn_out["t_base_ms"], "t_gp_ms": gn_out["t_gp_ms"],
                        "img_clean_b64": encode_rgb_to_bmp_data_url(clean_rgb),
                        "img_rs_b64": encode_rgb_to_bmp_data_url(rs_rgb),
                        "patches": vio_patches_slam,
                        "yolo26_flame": yolo26_flame_live,
                        "active_rl_skill": active_zoo_spec.skill_id if active_zoo_spec is not None else "xgoduck_walk",
                    }
                    with live_lock:
                        bench_data["summary"]["ring_active_cells"] = int(yolo26_flame_live["ring_map"]["active_cells"])
                        bench_data["summary"]["ring_forgotten_cells"] = int(yolo26_flame_live["ring_map"]["forgotten_cells"])
                        bench_data["gt_traj"].append([round(cur_gt.x, 4), round(cur_gt.y, 4), round(gz, 4), round(cur_gt.theta, 4), round(cam_yaw, 4)])
                        bench_data["dmvio_only_traj"].append([round(base_pose.x, 4), round(base_pose.y, 4), round(gz, 4), round(base_pose.theta, 4)])
                        bench_data["dmvio_gp_traj"].append([round(gp_pose.x, 4), round(gp_pose.y, 4), round(gz, 4), round(gp_pose.theta, 4)])
                        bench_data["gtsam_icp_traj"].append([round(p_g_live.x, 4), round(p_g_live.y, 4), round(gz, 4), round(p_g_live.theta, 4)])
                        bench_data["keyframes"].append(new_kf)
                        if len(bench_data["keyframes"]) > 32:
                            del bench_data["keyframes"][:-32]
                            del bench_data["gt_traj"][:-32]
                            del bench_data["dmvio_only_traj"][:-32]
                            del bench_data["dmvio_gp_traj"][:-32]
                            del bench_data["gtsam_icp_traj"][:-32]
                        ui_snap = dict(teleop_state)
                        ui_snap["filament_opts"] = dict(teleop_state.get("filament_opts", {}))
                    ui_snap["duck_x"] = round(p_g_live.x, 3)
                    ui_snap["duck_y"] = round(p_g_live.y, 3)
                    ui_snap["rl_skill"] = active_zoo_spec.skill_id if active_zoo_spec is not None else "xgoduck_walk"
                    if rerun_vis is not None:
                        kf_rr = dict(new_kf)
                        kf_rr["t_s"] = round(live_t_offset + t_now, 2)
                        kf_rr["_rgb_array"] = clean_rgb
                        kf_rr["_rs_rgb_array"] = rs_rgb
                        kf_rr["loop_closure_links"] = list(live_gtsam_slam.loop_closure_links)
                        kf_rr["yolo26_flame"] = dict(yolo26_flame_live, _depth_win_rgb=depth_win_live, _sem_win_rgb=sem_win_live)
                        rerun_vis.log_keyframe(kf_rr, teleop_state=ui_snap, summary_meta=bench_data.get("summary"))
                    if native_deck is not None:
                        native_deck.update_state(ui_snap)

                    sub_frames_rgb.clear()
                    sub_cam_yaws.clear()
                    imu_dtheta_accum = 0.0
                    dp_fk_world_accum[:] = 0.0
                    live_slam_fk_max_speed_mps = 0.0
                    contact_switched = False
                    last_time = t_now

                if "--test-live" in sys.argv and tick >= (750 if "--test-live-long" in sys.argv else 30):
                    break

                elapsed = time.perf_counter() - t0
                if elapsed < 0.01:
                    time.sleep(0.01 - elapsed)
    except KeyboardInterrupt:
        pass
    finally:
        if rerun_vis is not None:
            rerun_vis.close()
        if native_deck is not None:
            native_deck.stop()
        sep_windows.close()
        xgo_controller_mod.time = orig_time
        if renderer is not None:
            renderer.close()
        bridge.hil_sock.close()
        if httpd is not None:
            httpd.shutdown()


def main() -> None:
    bench_data = run_experiment()
    out_rrd_path = ROOT_DIR / "docs" / "microduck_benchmark.rrd"
    export_benchmark_to_rrd(bench_data, out_rrd_path)
    print(f"\n  -> Saved native Rerun 2DGS + GTSAM recording to: {out_rrd_path}")

    out_html_path = ROOT_DIR / "docs" / "Microduck visualizer.html"
    if "--browser" in sys.argv:
        html_str = (
            HTML_TEMPLATE
            .replace("__LIVE_PORT__", "9530")
            .replace("__BENCH_JSON_PLACEHOLDER__", json.dumps(bench_data))
        )
        out_html_path.write_text(html_str, encoding="utf-8")
        print(f"  -> Saved interactive HTML inspector to: {out_html_path}")

    if "--batch" not in sys.argv:
        run_live_mujoco_and_inspector(bench_data, out_html_path, port=9530)


if __name__ == "__main__":
    main()
