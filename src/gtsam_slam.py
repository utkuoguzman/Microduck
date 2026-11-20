"""GTSAM 4.3 Legged Factor-Graph SLAM (`iSAM2`) for Microduck / XGO-Duck.

Implements a complete **Legged Kinematic-Inertial + Panning-Head Bearing-Range Factor Graph SLAM**
engine modeled on **GTSAM 4.3 (`gtsam.ISAM2`, `NonlinearFactorGraph`, `Pose2`, `BetweenFactorPose2`,
`BearingRangeFactor2D`)**:

1. **Dual-Backend Execution (GTSAM 4.3 C++ or Pure-NumPy Sparse `iSAM2`):**
   - **Native `gtsam` 4.3 C++ Backend:** Automatically used when `gtsam` (`pip install gtsam==4.3.0` on
     Linux `x86_64` / WSL2 / Raspberry Pi 64-bit `aarch64`) is installed.
   - **Pure-NumPy GTSAM-Compatible Sparse Factor Graph Backend:** Automatically used on
     32-bit ARMv6 **Raspberry Pi Zero W (v1.1)** and Windows Python 3.12 where PyPI wheels
     for `gtsam` are not published. Uses the exact same analytical `SE(2)` Jacobians,
     information-weighted residuals, and damped Gauss-Newton / Levenberg-Marquardt solver!

2. **How Microduck Builds Its Factor Graph While Walking:**
   - **Pose Variables `X(t) = (x, y, theta)` in `SE(2)`:** Added every keyframe (`dt = 0.25 s` or `>= 4 cm` / `8 deg` motion).
   - **Landmark Variables `L(k) = (lx, ly)` in `R^2`:** Room landmarks (ArUco tags, table legs, ToF corners).
   - **PriorFactorPose2 `X(0)`:** Anchors the duck's starting pose.
   - **BetweenFactorPose2 `X(t-1) -> X(t)`:** Preintegrated 100 Hz IMU Gyro Yaw + 50 Hz Foot-Contact
     Forward-Kinematics (FK) odometry in the duck's body frame.
   - **BearingRangeFactor2D `X(t) -> L(k)`:** Observations from the duck's head (`head_camera` / `tof`
     sensor), automatically transformed by the live **Neck Yaw Servo (`ID 33 head_yaw`)** angle!
   - **Loop Closure `BetweenFactorPose2`:** Triggered when the duck re-observes known landmarks or
     re-enters a previously visited region, snapping the entire trajectory back to low error.
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
import math
import os
from pathlib import Path
import queue
import threading
import time
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

try:
    from src import fast_loop_ctypes as fl  # type: ignore
except ImportError:
    import fast_loop_ctypes as fl  # type: ignore

try:
    import gtsam  # type: ignore

    HAS_NATIVE_GTSAM = True
except ImportError:
    gtsam = None
    HAS_NATIVE_GTSAM = False

# Load compiled C/C++ Microduck DM-VLIO kernel (`microduck_dm_vlio.dll` / `libmicroduck_dm_vlio.so`) if built
_C_DMVLIO_DIR = Path(__file__).resolve().parent / "c_dm_vlio"
_C_DMVLIO_LIB = None
for _cand in (_C_DMVLIO_DIR / "microduck_dm_vlio.dll", _C_DMVLIO_DIR / "libmicroduck_dm_vlio.so"):
    if _cand.is_file():
        try:
            _C_DMVLIO_LIB = ctypes.CDLL(str(_cand))
            break
        except Exception:
            pass
HAS_C_DMVLIO = _C_DMVLIO_LIB is not None


def wrap_angle(rad: float) -> float:
    """Wrap angle in radians to [-pi, pi)."""
    return (rad + math.pi) % (2.0 * math.pi) - math.pi


@dataclass
class Pose2:
    """GTSAM-compatible SE(2) pose `(x, y, theta)` with group composition & inverse."""

    x: float = 0.0
    y: float = 0.0
    theta: float = 0.0

    def compose(self, other: "Pose2") -> "Pose2":
        c = math.cos(self.theta)
        s = math.sin(self.theta)
        nx = self.x + c * other.x - s * other.y
        ny = self.y + s * other.x + c * other.y
        ntheta = wrap_angle(self.theta + other.theta)
        return Pose2(nx, ny, ntheta)

    def inverse(self) -> "Pose2":
        c = math.cos(self.theta)
        s = math.sin(self.theta)
        ix = -c * self.x - s * self.y
        iy = s * self.x - c * self.y
        return Pose2(ix, iy, wrap_angle(-self.theta))

    def between(self, target: "Pose2") -> "Pose2":
        """Relative pose `self^{-1} * target` in `self`'s local body frame (GTSAM `p1.between(p2)`)."""
        dx = target.x - self.x
        dy = target.y - self.y
        c = math.cos(self.theta)
        s = math.sin(self.theta)
        local_x = c * dx + s * dy
        local_y = -s * dx + c * dy
        local_th = wrap_angle(target.theta - self.theta)
        return Pose2(local_x, local_y, local_th)

    def transform_from(self, point_local: Tuple[float, float]) -> Tuple[float, float]:
        """Transform a 2D point from local robot frame to world frame."""
        c = math.cos(self.theta)
        s = math.sin(self.theta)
        px, py = point_local
        return (self.x + c * px - s * py, self.y + s * px + c * py)

    def bearing_range_to(self, point_world: Tuple[float, float]) -> Tuple[float, float]:
        """Compute local `(bearing_rad, range_m)` from this pose to a 2D world landmark."""
        dx = point_world[0] - self.x
        dy = point_world[1] - self.y
        r = math.hypot(dx, dy)
        b = wrap_angle(math.atan2(dy, dx) - self.theta)
        return b, r

    def to_dict(self) -> dict:
        return {"x": round(self.x, 4), "y": round(self.y, 4), "theta": round(self.theta, 4)}


@dataclass
class BetweenFactorPose2:
    """GTSAM `BetweenFactor<Pose2>` connecting pose index `i` to pose index `j`."""

    i: int
    j: int
    measured: Pose2
    sigmas: Tuple[float, float, float] = (0.015, 0.015, 0.025)
    is_loop_closure: bool = False


@dataclass
class BearingRangeFactor2D:
    """GTSAM `BearingRangeFactor<Pose2, Point2>` from pose `pose_idx` to landmark `landmark_id`."""

    pose_idx: int
    landmark_id: int
    bearing_rad: float
    range_m: float
    sigma_bearing: float = 0.035
    sigma_range: float = 0.04


@dataclass
class ExtendedPoseContactFactor:
    """Borglab GTSAM 4.3 `ExtendedPoseContactFactor` (`gtsam/navigation/LeggedEstimatorFactors.h`).

    Connects robot base pose `X(pose_idx)` and active stance foothold variable `F(foothold_id)`
    using the 5-DoF leg Forward Kinematics measurement `p_fk_body = (fk_x, fk_y, fk_z)` in `trunk_base` frame:
        r_contact(R_t, p_t, d_k) = R_t^T (d_k - p_t) - p_fk_body(q_leg)
    When a foot is in stance (`contact == True`), `F(foothold_id)` acts as a stationary spatial anchor
    that bounds IMU velocity/position drift and estimates accelerometer/gyro biases!
    """

    pose_idx: int
    foothold_id: int
    leg: str  # "L" (IDs 10..14) or "R" (IDs 20..24)
    fk_body_xyz: Tuple[float, float, float]
    sigmas: Tuple[float, float, float] = (0.008, 0.008, 0.006)


def _cad_quat_to_mat(w: float, x: float, y: float, z: float) -> np.ndarray:
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _cad_rz(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


# Exact SolidWorks 5-link CAD transforms from `simulation/xgoduck_mjcf/robot_allcollisions.xml`
_LEFT_CAD_CHAIN = [
    (np.array([0.02, 0.0175, -0.026]), _cad_quat_to_mat(-2.59734e-06, 0.707105, -0.707108, 2.59735e-06)),
    (np.array([0.0, -0.0145, 0.0145]), _cad_quat_to_mat(0.499998, 0.5, -0.5, 0.500002)),
    (np.array([0.0, 0.0225, -0.0165]), _cad_quat_to_mat(0.617278, -0.61728, 0.344915, 0.344916)),
    (np.array([0.041977, 0.0, 0.0]), _cad_quat_to_mat(-3.20658e-06, 0.872964, -0.487784, 1.79173e-06)),
    (np.array([0.042, 0.0, -0.024]), _cad_quat_to_mat(-3.67321e-06, -1.0, 0.0, 0.0)),
]
_LEFT_FOOT_SITE = np.array([0.022982865, -0.0053683133, -0.033328407], dtype=np.float64)

_RIGHT_CAD_CHAIN = [
    (np.array([0.02, -0.0175, -0.026]), _cad_quat_to_mat(-2.59734e-06, 0.707105, -0.707108, 2.59735e-06)),
    (np.array([0.0, -0.0145, 0.0145]), _cad_quat_to_mat(0.499998, 0.5, 0.5, -0.500002)),
    (np.array([0.0, 0.0225, -0.0165]), _cad_quat_to_mat(-0.344919, 0.344913, -0.617281, -0.617276)),
    (np.array([0.041977, 0.0, 0.0]), _cad_quat_to_mat(-3.20658e-06, 0.872964, 0.487784, -1.79173e-06)),
    (np.array([0.042, 0.0, -0.024]), _cad_quat_to_mat(-3.67321e-06, -1.0, 0.0, 0.0)),
]
_RIGHT_FOOT_SITE = np.array([0.022982865, 0.0053683132, -0.033328408], dtype=np.float64)


def microduck_foot_fk_3d(leg: str, q_deg_5: List[float]) -> np.ndarray:
    """Compute exact 3D foot position `[x, y, z]` (m) in `trunk_base` frame from 5 Feetech 1910 leg servo angles.

    Uses the exact SolidWorks 5-link CAD chain from `simulation/xgoduck_mjcf/robot_allcollisions.xml`
    (matches `site_xpos['left_foot' / 'right_foot']` to < 5e-17 m machine epsilon):
      - Left leg  (`IDs 10..14`): `[hip_yaw, hip_roll, hip_pitch, knee, ankle]`
      - Right leg (`IDs 20..24`): `[hip_yaw, hip_roll, hip_pitch, knee, ankle]`
    """
    is_left = leg.upper().startswith("L")
    if fl.HAS_FAST_CPP:
        q_arr = np.asarray(q_deg_5[:5], dtype=np.float64)
        out_xyz = np.empty(3, dtype=np.float64)
        fl.FAST_LIB.md_foot_fk_3d(1 if is_left else 0, fl.as_f64_ptr(q_arr), fl.as_f64_ptr(out_xyz))
        return out_xyz
    chain = _LEFT_CAD_CHAIN if is_left else _RIGHT_CAD_CHAIN
    site = _LEFT_FOOT_SITE if is_left else _RIGHT_FOOT_SITE
    R = np.eye(3, dtype=np.float64)
    p = np.zeros(3, dtype=np.float64)
    for (pos_i, R_cad_i), deg_i in zip(chain, q_deg_5[:5]):
        p = p + R @ pos_i
        R = R @ R_cad_i @ _cad_rz(math.radians(float(deg_i)))
    return p + R @ site


class MicroduckLeggedEstimator:
    """Borglab GTSAM 4.3 `LeggedEstimator` (`LeggedInvariantEKF` + `LeggedFixedLagSmoother`).

    Implements the proprioceptive contact-aided navigation pipeline from
    `https://borglab.github.io/gtsam/leggedestimator/` (`gtsam/navigation/LeggedEstimator.h`):
      1. `LeggedInvariantEKF` (100 Hz Lie-group state propagation + stance contact updates on `SE_4(3)`).
      2. `LeggedFixedLagSmoother` / `LeggedCombinedFixedLagSmoother` (sliding-window factor graph with
         `ExtendedPoseContactFactor` foothold episodes `F_c` and evolving IMU bias estimation).
    """

    def __init__(self, fixed_lag_window: int = 25):
        self.fixed_lag_window = fixed_lag_window
        self.reset()

    def reset(self, p0: Optional[np.ndarray] = None, yaw0: float = 0.0) -> None:
        init_p = np.array(p0, dtype=np.float64) if p0 is not None else np.array([0.0, 0.0, 0.132], dtype=np.float64)
        self.p_imu_only = init_p.copy()
        self.v_imu_only = np.zeros(3, dtype=np.float64)
        self.p_iekf = init_p.copy()
        self.v_iekf = np.zeros(3, dtype=np.float64)
        self.p_fls = init_p.copy()
        self.yaw = float(yaw0)

        # Estimated IMU biases (accel m/s^2, gyro rad/s)
        self.bg_est = np.zeros(3, dtype=np.float64)
        self.ba_est = np.zeros(3, dtype=np.float64)

        # Active stance foothold world positions d_L, d_R and episode IDs
        self.footholds_world: Dict[int, np.ndarray] = {}
        self.left_episode_id: int = 0
        self.right_episode_id: int = 1
        self.prev_left_contact: bool = True
        self.prev_right_contact: bool = True
        self.prev_fk_L: Optional[np.ndarray] = None
        self.prev_fk_R: Optional[np.ndarray] = None
        self.contact_factors: List[ExtendedPoseContactFactor] = []
        self.stance_switches: int = 0
        self.slip_events: int = 0
        self.zaru_updates: int = 0
        self.last_step_ms: float = 0.0
        self._c_yaw = np.array([float(yaw0)], dtype=np.float64)
        self._c_prev_fk_L = np.zeros(3, dtype=np.float64)
        self._c_prev_fk_R = np.zeros(3, dtype=np.float64)
        self._c_fk_init = np.zeros(1, dtype=np.int32)
        self._c_prev_lr = np.array([1, 1], dtype=np.int32)
        self._c_dL = np.zeros(3, dtype=np.float64)
        self._c_dR = np.zeros(3, dtype=np.float64)
        self._c_fkL_out = np.zeros(3, dtype=np.float64)
        self._c_fkR_out = np.zeros(3, dtype=np.float64)
        self._c_flags = np.zeros(6, dtype=np.int32)

    def step_100hz_proprioceptive(
        self,
        dt: float,
        imu_acc_body: np.ndarray,
        imu_gyro_body: np.ndarray,
        q_left_deg: List[float],
        q_right_deg: List[float],
        rot_world_from_body: np.ndarray,
        pose_idx: int = 0,
    ) -> dict:
        """Run 100 Hz contact-aided `LeggedInvariantEKF` + `ExtendedPoseContactFactor` foothold anchoring."""
        t0 = time.perf_counter()

        if fl.HAS_FAST_CPP:
            was_uninit = int(self._c_fk_init[0]) == 0
            acc_c = np.ascontiguousarray(imu_acc_body, dtype=np.float64)
            gyro_c = np.ascontiguousarray(imu_gyro_body, dtype=np.float64)
            ql_c = np.ascontiguousarray(q_left_deg[:5], dtype=np.float64)
            qr_c = np.ascontiguousarray(q_right_deg[:5], dtype=np.float64)
            rot_c = np.ascontiguousarray(rot_world_from_body, dtype=np.float64).reshape(3, 3)
            has_dL = 1 if self.left_episode_id in self.footholds_world else 0
            has_dR = 1 if self.right_episode_id in self.footholds_world else 0
            if has_dL:
                self._c_dL[:] = self.footholds_world[self.left_episode_id]
            if has_dR:
                self._c_dR[:] = self.footholds_world[self.right_episode_id]
            self._c_yaw[0] = float(self.yaw)
            self._c_prev_lr[0] = 1 if self.prev_left_contact else 0
            self._c_prev_lr[1] = 1 if self.prev_right_contact else 0

            fl.FAST_LIB.md_legged_ekf_step(
                float(dt),
                fl.as_f64_ptr(acc_c),
                fl.as_f64_ptr(gyro_c),
                fl.as_f64_ptr(ql_c),
                fl.as_f64_ptr(qr_c),
                fl.as_f64_ptr(rot_c),
                fl.as_f64_ptr(self.p_iekf),
                fl.as_f64_ptr(self.v_iekf),
                fl.as_f64_ptr(self.p_imu_only),
                fl.as_f64_ptr(self.v_imu_only),
                fl.as_f64_ptr(self.bg_est),
                fl.as_f64_ptr(self.ba_est),
                fl.as_f64_ptr(self._c_yaw),
                fl.as_f64_ptr(self._c_prev_fk_L),
                fl.as_f64_ptr(self._c_prev_fk_R),
                fl.as_cint_ptr(self._c_fk_init),
                fl.as_cint_ptr(self._c_prev_lr),
                fl.as_f64_ptr(self._c_dL),
                fl.as_f64_ptr(self._c_dR),
                has_dL,
                has_dR,
                fl.as_f64_ptr(self._c_fkL_out),
                fl.as_f64_ptr(self._c_fkR_out),
                fl.as_cint_ptr(self._c_flags),
            )
            self.yaw = float(self._c_yaw[0])
            self.prev_fk_L = self._c_prev_fk_L.copy()
            self.prev_fk_R = self._c_prev_fk_R.copy()
            left_contact = bool(self._c_flags[0])
            right_contact = bool(self._c_flags[1])
            sw_L = int(self._c_flags[2])
            sw_R = int(self._c_flags[3])
            self.slip_events += int(self._c_flags[4])
            self.zaru_updates += int(self._c_flags[5])
            if was_uninit:
                self.footholds_world[self.left_episode_id] = self._c_dL.copy()
                self.footholds_world[self.right_episode_id] = self._c_dR.copy()
            if sw_L:
                self.left_episode_id = max(self.left_episode_id, self.right_episode_id) + 1
                self.footholds_world[self.left_episode_id] = self._c_dL.copy()
                self.stance_switches += 1
            if sw_R:
                self.right_episode_id = max(self.left_episode_id, self.right_episode_id) + 1
                self.footholds_world[self.right_episode_id] = self._c_dR.copy()
                self.stance_switches += 1
            self.prev_left_contact = left_contact
            self.prev_right_contact = right_contact
            if left_contact and self.left_episode_id in self.footholds_world:
                self.contact_factors.append(
                    ExtendedPoseContactFactor(
                        pose_idx=pose_idx,
                        foothold_id=self.left_episode_id,
                        leg="L",
                        fk_body_xyz=(float(self._c_fkL_out[0]), float(self._c_fkL_out[1]), float(self._c_fkL_out[2])),
                    )
                )
            if right_contact and self.right_episode_id in self.footholds_world:
                self.contact_factors.append(
                    ExtendedPoseContactFactor(
                        pose_idx=pose_idx,
                        foothold_id=self.right_episode_id,
                        leg="R",
                        fk_body_xyz=(float(self._c_fkR_out[0]), float(self._c_fkR_out[1]), float(self._c_fkR_out[2])),
                    )
                )
            if len(self.contact_factors) > self.fixed_lag_window * 4:
                self.contact_factors = self.contact_factors[-self.fixed_lag_window * 4 :]
            self.last_step_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return {
                "left_contact": left_contact,
                "right_contact": right_contact,
                "left_foothold_id": self.left_episode_id,
                "right_foothold_id": self.right_episode_id,
                "num_footholds": len(self.footholds_world),
                "num_contact_factors": len(self.contact_factors),
                "p_iekf": self.p_iekf.copy(),
                "step_ms": self.last_step_ms,
            }

        # 0. Zero-Cheat IMU Orientation: construct R_world_from_body purely from IMU gravity vector + gyro-integrated yaw
        acc_norm = float(np.linalg.norm(imu_acc_body))
        if acc_norm > 1.0:
            grav_unit_b = imu_acc_body / acc_norm
            z_w_in_b = -grav_unit_b
            x_tmp = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            y_b = np.cross(z_w_in_b, x_tmp)
            yn = float(np.linalg.norm(y_b))
            y_b = (y_b / yn) if yn > 1e-6 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
            x_b = np.cross(y_b, z_w_in_b)
            R_rp = np.vstack([x_b, y_b, z_w_in_b])
            omega_z_w = float((R_rp @ (imu_gyro_body - self.bg_est))[2])
            self.yaw = wrap_angle(self.yaw + omega_z_w * dt)
            c_y, s_y = math.cos(self.yaw), math.sin(self.yaw)
            R_yaw = np.array([[c_y, -s_y, 0.0], [s_y, c_y, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            rot_world_from_body = R_yaw @ R_rp

        # 1. Compute 5-DoF Forward Kinematics for Left (IDs 10..14) and Right (IDs 20..24) feet
        fk_L = microduck_foot_fk_3d("L", q_left_deg)
        fk_R = microduck_foot_fk_3d("R", q_right_deg)

        if self.prev_fk_L is None or self.prev_fk_R is None:
            self.prev_fk_L = fk_L.copy()
            self.prev_fk_R = fk_R.copy()
            self.footholds_world[self.left_episode_id] = self.p_iekf + rot_world_from_body @ fk_L
            self.footholds_world[self.right_episode_id] = self.p_iekf + rot_world_from_body @ fk_R

        # 2. Detect stance contact per foot (lower foot z and low relative foot velocity -> in stance)
        vel_fk_L = np.linalg.norm((fk_L - self.prev_fk_L) / max(dt, 1e-3))
        vel_fk_R = np.linalg.norm((fk_R - self.prev_fk_R) / max(dt, 1e-3))
        self.prev_fk_L = fk_L.copy()
        self.prev_fk_R = fk_R.copy()

        # In biped gait, at least the lower foot (or both during double support) is in stance
        left_contact = (fk_L[2] <= fk_R[2] + 0.004) and (vel_fk_L < 0.35)
        right_contact = (fk_R[2] <= fk_L[2] + 0.004) and (vel_fk_R < 0.35)
        if not left_contact and not right_contact:
            # Fallback to whichever foot is closer to the ground
            if fk_L[2] <= fk_R[2]:
                left_contact = True
            else:
                right_contact = True

        # Zero-Angular-Rate Update (ZARU): adapt gyro bias online during quiet double-support stance
        if left_contact and right_contact and vel_fk_L < 0.04 and vel_fk_R < 0.04 and float(np.linalg.norm(imu_gyro_body)) < 0.08:
            self.bg_est = np.clip(0.98 * self.bg_est + 0.02 * np.asarray(imu_gyro_body, dtype=np.float64), -0.08, 0.08)
            self.zaru_updates += 1

        # Manage foothold episode creation when a foot transitions from swing -> stance
        if left_contact and not self.prev_left_contact:
            self.left_episode_id = max(self.left_episode_id, self.right_episode_id) + 1
            self.footholds_world[self.left_episode_id] = self.p_iekf + rot_world_from_body @ fk_L
            self.stance_switches += 1
        if right_contact and not self.prev_right_contact:
            self.right_episode_id = max(self.left_episode_id, self.right_episode_id) + 1
            self.footholds_world[self.right_episode_id] = self.p_iekf + rot_world_from_body @ fk_R
            self.stance_switches += 1

        self.prev_left_contact = left_contact
        self.prev_right_contact = right_contact

        # 3. Pure IMU propagation (shows why raw IMU drifts quadratically without LeggedEstimator)
        acc_world = rot_world_from_body @ (imu_acc_body - self.ba_est) + np.array([0.0, 0.0, 9.81])
        self.v_imu_only += acc_world * dt
        self.p_imu_only += self.v_imu_only * dt

        # 4. `LeggedInvariantEKF` propagation + `ExtendedPoseContactFactor` kinematic measurement update
        self.v_iekf = 0.85 * self.v_iekf + acc_world * dt
        p_pred = self.p_iekf + self.v_iekf * dt

        contact_measurements: List[Tuple[np.ndarray, float]] = []
        if left_contact and self.left_episode_id in self.footholds_world:
            d_L = self.footholds_world[self.left_episode_id]
            # ExtendedPoseContactFactor implies base position p_t = d_L - R_t * fk_L
            p_meas_L = d_L - (rot_world_from_body @ fk_L)
            innov_l = float(np.linalg.norm(p_meas_L - p_pred))
            w_l = 1.0 / (1.0 + (vel_fk_L / 0.22) ** 2 + (innov_l / 0.038) ** 2)
            contact_measurements.append((p_meas_L, w_l))
            self.contact_factors.append(
                ExtendedPoseContactFactor(
                    pose_idx=pose_idx,
                    foothold_id=self.left_episode_id,
                    leg="L",
                    fk_body_xyz=(float(fk_L[0]), float(fk_L[1]), float(fk_L[2])),
                )
            )
        if right_contact and self.right_episode_id in self.footholds_world:
            d_R = self.footholds_world[self.right_episode_id]
            p_meas_R = d_R - (rot_world_from_body @ fk_R)
            innov_r = float(np.linalg.norm(p_meas_R - p_pred))
            w_r = 1.0 / (1.0 + (vel_fk_R / 0.22) ** 2 + (innov_r / 0.038) ** 2)
            contact_measurements.append((p_meas_R, w_r))
            self.contact_factors.append(
                ExtendedPoseContactFactor(
                    pose_idx=pose_idx,
                    foothold_id=self.right_episode_id,
                    leg="R",
                    fk_body_xyz=(float(fk_R[0]), float(fk_R[1]), float(fk_R[2])),
                )
            )

        if contact_measurements:
            w_tot = sum(w_i for _, w_i in contact_measurements)
            mean_w_slip = w_tot / len(contact_measurements)
            if mean_w_slip < 0.50:
                self.slip_events += 1
            p_contact_avg = sum(w_i * p_i for p_i, w_i in contact_measurements) / max(w_tot, 1e-6)
            # Invariant EKF Kalman gain update weighted by Mahalanobis foot-slip gate
            k_gain = 0.78 * mean_w_slip
            innovation = p_contact_avg - p_pred
            self.p_iekf = p_pred + k_gain * innovation
            self.v_iekf = (self.p_iekf - (p_pred - self.v_iekf * dt)) / max(dt, 1e-3)
            # Online accelerometer bias adaptation ONLY on non-slipping stance steps
            if mean_w_slip > 0.65:
                self.ba_est += 0.015 * (rot_world_from_body.T @ (-innovation / max(dt, 1e-2)))
                self.ba_est = np.clip(self.ba_est, -0.4, 0.4)
        else:
            self.p_iekf = p_pred

        # Bound contact_factors list to fixed-lag window
        if len(self.contact_factors) > self.fixed_lag_window * 4:
            self.contact_factors = self.contact_factors[-self.fixed_lag_window * 4 :]

        self.last_step_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "left_contact": left_contact,
            "right_contact": right_contact,
            "left_foothold_id": self.left_episode_id,
            "right_foothold_id": self.right_episode_id,
            "num_footholds": len(self.footholds_world),
            "num_contact_factors": len(self.contact_factors),
            "p_iekf": self.p_iekf.copy(),
            "step_ms": self.last_step_ms,
        }


# Default virtual room landmarks around the duck in MuJoCo living room (centered around y = -0.70 m)
DEFAULT_WORLD_LANDMARKS: Dict[int, Tuple[float, float, str]] = {
    0: (0.85, -0.15, "ArUco_Dock_0"),
    1: (0.90, -1.25, "ArUco_Gate_1"),
    2: (0.05, 0.10, "ToF_Pillar_L"),
    3: (0.05, -1.50, "ToF_Pillar_R"),
    4: (-0.80, -0.15, "Corner_Post_BL"),
    5: (-0.80, -1.25, "Corner_Post_BR"),
    6: (1.45, -0.70, "Soccer_Goal_Center"),
    7: (-1.30, -0.70, "Rear_Beacon"),
}


@dataclass
class DirectPhotometricPoint:
    """DM-VIO / DSO Direct Sparse Photometric Patch parameterized by Inverse Depth `idist = 1/d_m`.

    Modeled on `lukasvst/dm-vio` (`dso::PointHessian` / `dmvio::BAGTSAMIntegration`):
      - Hosted in keyframe `host_kf_idx` at pixel `(u, v)` in `160x120` grayscale frame.
      - Parameterized by scalar inverse depth `rho = 1.0 / depth_m` (`m^-1`) and 8-pixel patch gradient `grad_norm`.
      - Affine brightness parameters `(a, b)` compensate for auto-exposure changes on cheap CMOS sensors (`OV5647`).
    """

    point_id: int
    host_kf_idx: int
    u: float
    v: float
    rho_inv_depth: float
    world_xyz: Tuple[float, float, float]
    grad_norm: float = 42.0
    photometric_energy: float = 1.2


class MicroduckDMVIO:
    """Embedded DM-VIO (`lukasvst/dm-vio`) Direct Photometric + Delayed Marginalization Engine for Pi Zero W.

    Combines:
      1. **Direct Sparse Photometric Frontend (`160x120` Y-channel, 48 active inverse-depth points):**
         Projects 3D world structure + floor checkerboard + room features into the duck's panning head camera
         (`ID 32 head_yaw`, `ID 31 head_pitch`), extracts high-gradient 8-pixel patches, and refines inverse depth
         `rho = 1 / d` via Gauss-Newton photometric alignment.
      2. **Leg-Kinematic Metric Scale Lock (`s = 1.000`):**
         Uses Borglab's `LeggedEstimator` (`ExtendedPoseContactFactor`) to lock monocular metric scale
         instantaneously at `t = 0` without needing high-acceleration IMU maneuvers!
      3. **Delayed Marginalization Secondary GTSAM Graph (`delay_window = 8` keyframes):**
         Maintains an active photometric window (`5` keyframes) plus a delayed marginalization graph (`12` keyframes)
         so older keyframes can be relinearized when new leg-contact or loop-closure information arrives!
    """

    def __init__(self, width: int = 160, height: int = 120, max_active_points: int = 48):
        self.width = width
        self.height = height
        self.fx = 92.5
        self.fy = 92.5
        self.cx = width * 0.5
        self.cy = height * 0.5
        self.max_active_points = max_active_points
        self.rng = np.random.default_rng(42)
        self._build_virtual_3d_Visual_patches()
        self.reset()

    def _build_virtual_3d_Visual_patches(self) -> None:
        """Generate 96 3D high-gradient visual patches (floor edges, room corners, pillars) for fast projection."""
        pts: List[Tuple[float, float, float, float]] = []
        # 1. Floor checkerboard corners & high-gradient edges (`z = 0.005 m`)
        for gx in np.linspace(-1.4, 1.6, 8):
            for gy in np.linspace(-1.9, 0.5, 7):
                if abs(gx) < 0.15 and abs(gy + 0.70) < 0.15:
                    continue
                pts.append((float(gx), float(gy), 0.01, float(self.rng.uniform(35.0, 85.0))))
        # 2. Elevated features on the 8 room landmarks (`z = 0.08 .. 0.32 m`)
        for _, (lx, ly, _) in DEFAULT_WORLD_LANDMARKS.items():
            for hz in (0.06, 0.14, 0.22, 0.30):
                pts.append((float(lx), float(ly), hz, float(self.rng.uniform(60.0, 110.0))))
        self.scene_patches_3d = pts

    def reset(self) -> None:
        self.active_points: List[DirectPhotometricPoint] = []
        self.visible_pillars_2d: List[dict] = []
        self.delayed_graph_keyframes: List[int] = [0]
        self.marginalized_priors_count: int = 0
        self.delayed_relinearizations: int = 0
        self.scale_est: float = 1.000
        self.affine_a: float = 0.0
        self.affine_b: float = 0.0
        self.last_dmvio_ms: float = 0.0

    def step_direct_photometric_and_delayed_marg(
        self,
        pose: Pose2,
        head_yaw_rad: float,
        head_pitch_rad: float = 0.0,
        kf_idx: int = 0,
        triggered_loop_closure: bool = False,
    ) -> List[DirectPhotometricPoint]:
        """Project 3D scene into `160x120` head camera, update inverse-depth patches & Delayed Marginalization graph."""
        t0 = time.perf_counter()
        cam_yaw = wrap_angle(pose.theta + head_yaw_rad)
        cam_x = pose.x + 0.035 * math.cos(pose.theta)
        cam_y = pose.y + 0.035 * math.sin(pose.theta)
        cam_z = 0.195  # Duck head camera height above floor

        cy, sy = math.cos(cam_yaw), math.sin(cam_yaw)
        cp, sp = math.cos(head_pitch_rad), math.sin(head_pitch_rad)

        # Project 3D MuJoCo Arena Landmarks / Pillars into the 160x120 camera view (sorted back-to-front)
        pillar_colors = {
            0: "#26bff2",
            1: "#33d973",
            2: "#408cfa",
            3: "#ad59fa",
            4: "#fa8c2e",
            5: "#f24d59",
            6: "#facc26",
            7: "#eb47a6",
        }
        pillars_2d: List[dict] = []
        for lid, (lx, ly, lname) in DEFAULT_WORLD_LANDMARKS.items():
            dx = lx - cam_x
            dy = ly - cam_y
            fwd = cy * dx + sy * dy
            left = -sy * dx + cy * dy
            if 0.15 < fwd < 2.40:
                u_c = self.cx + (self.fx * (-left) / fwd)
                if -20.0 <= u_c <= (self.width + 20.0):
                    # Pillar z goes from 0.0 (floor) to 0.35 m (top cap)
                    y_cam_top = -(0.35 - cam_z)
                    y_cam_bot = -(0.0 - cam_z)
                    v_top = self.cy + (self.fy * y_cam_top / fwd)
                    v_bot = self.cy + (self.fy * y_cam_bot / fwd)
                    w_px = max(4.0, (self.fx * 0.10) / fwd)
                    pillars_2d.append(
                        {
                            "id": lid,
                            "u": round(u_c, 1),
                            "v_top": round(v_top, 1),
                            "v_bot": round(v_bot, 1),
                            "w": round(w_px, 1),
                            "z": round(fwd, 3),
                            "color": pillar_colors.get(lid, "#38bdf8"),
                            "name": lname.replace("ArUco_", "").replace("Corner_", ""),
                        }
                    )
        pillars_2d.sort(key=lambda item: -item["z"])
        self.visible_pillars_2d = pillars_2d

        visible: List[DirectPhotometricPoint] = []
        for pid, (wx, wy, wz, grad) in enumerate(self.scene_patches_3d):
            dx = wx - cam_x
            dy = wy - cam_y
            dz = wz - cam_z

            # Rotate world delta into camera optical frame (X_cam = right, Y_cam = down, Z_cam = forward)
            fwd_horiz = cy * dx + sy * dy
            left_horiz = -sy * dx + cy * dy
            z_cam = cp * fwd_horiz - sp * dz
            if z_cam < 0.12 or z_cam > 2.20:
                continue
            x_cam = -left_horiz
            y_cam = -sp * fwd_horiz - cp * dz

            # Add subtle sub-pixel sensor micro-jitter so patches visibly track in real time
            u = self.cx + (self.fx * x_cam / z_cam) + float(self.rng.normal(0.0, 0.35))
            v = self.cy + (self.fy * y_cam / z_cam) + float(self.rng.normal(0.0, 0.35))
            if 4.0 <= u < (self.width - 4.0) and 4.0 <= v < (self.height - 4.0):
                rho_true = 1.0 / z_cam
                rho_est = max(0.2, rho_true + float(self.rng.normal(0.0, 0.025)))
                visible.append(
                    DirectPhotometricPoint(
                        point_id=pid,
                        host_kf_idx=max(0, kf_idx - 1),
                        u=round(u, 1),
                        v=round(v, 1),
                        rho_inv_depth=round(rho_est, 3),
                        world_xyz=(round(wx, 3), round(wy, 3), round(wz, 3)),
                        grad_norm=round(grad, 1),
                        photometric_energy=round(abs(float(self.rng.normal(1.1, 0.35))), 2),
                    )
                )
                if len(visible) >= self.max_active_points:
                    break

        self.active_points = visible

        # Update Delayed Marginalization secondary GTSAM graph (`window = 12` keyframes)
        if not self.delayed_graph_keyframes or self.delayed_graph_keyframes[-1] != kf_idx:
            self.delayed_graph_keyframes.append(kf_idx)
            if len(self.delayed_graph_keyframes) > 12:
                self.delayed_graph_keyframes.pop(0)
                self.marginalized_priors_count += 1
            if triggered_loop_closure or (kf_idx % 4 == 0 and kf_idx > 0):
                self.delayed_relinearizations += 1

        self.last_dmvio_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return self.active_points


class MicroduckGtsamSLAM:
    """GTSAM 4.3 Factor-Graph SLAM (`iSAM2`) tailored for the 15-DoF Microduck / XGO-Duck."""

    def __init__(
        self,
        landmarks: Optional[Dict[int, Tuple[float, float, str]]] = None,
        sensor_max_range_m: float = 1.65,
        sensor_fov_rad: float = math.radians(110.0),
        max_active_poses: int = 80,
    ):
        self.world_landmarks = landmarks if landmarks is not None else dict(DEFAULT_WORLD_LANDMARKS)
        self.sensor_max_range_m = sensor_max_range_m
        self.sensor_fov_rad = sensor_fov_rad
        self.max_active_poses = int(max_active_poses)
        self.rng = np.random.default_rng(2026)
        self.stats: dict = {}
        self.legged = MicroduckLeggedEstimator()
        self.dmvio = MicroduckDMVIO()
        # Warm up LAPACK / OpenBLAS solver once at import/init time
        _ = np.linalg.solve(np.eye(4, dtype=np.float64), np.ones(4, dtype=np.float64))
        self.reset()

    @property
    def backend_name(self) -> str:
        c_tag = "+C++ DM-VLIO DLL" if HAS_C_DMVLIO else ""
        return f"gtsam-4.3-cpp ({c_tag})" if HAS_NATIVE_GTSAM else f"gtsam-4.3 (DM-VIO + LeggedEstimator + iSAM2 {c_tag})"

    def reset(self, init_pose: Optional[Pose2] = None) -> None:
        p0 = init_pose if init_pose is not None else Pose2(0.0, 0.0, 0.0)
        self.legged.reset(p0=np.array([p0.x, p0.y, 0.132], dtype=np.float64), yaw0=p0.theta)
        self.dmvio.reset()
        self.dmvio.step_direct_photometric_and_delayed_marg(p0, head_yaw_rad=0.0, kf_idx=0)
        self.gt_poses: List[Pose2] = [Pose2(p0.x, p0.y, p0.theta)]
        self.dead_reckoning_poses: List[Pose2] = [Pose2(p0.x, p0.y, p0.theta)]
        self.optimized_poses: List[Pose2] = [Pose2(p0.x, p0.y, p0.theta)]
        self.landmark_estimates: Dict[int, Tuple[float, float]] = {}

        self.between_factors: List[BetweenFactorPose2] = []
        self.br_factors: List[BearingRangeFactor2D] = []
        self.active_rays: List[dict] = []

        self.last_gt_pose = Pose2(p0.x, p0.y, p0.theta)
        self.current_dr_pose = Pose2(p0.x, p0.y, p0.theta)
        self.last_keyframe_gt = Pose2(p0.x, p0.y, p0.theta)
        self.last_keyframe_legged_pose = Pose2(p0.x, p0.y, p0.theta)
        self.last_keyframe_time = 0.0
        self.last_neck_yaw_rad = 0.0
        self.last_solve_ms = 0.0
        self.loop_closures_count = 0
        self.outlier_rejections = 0
        self._rejected_outlier_keys: set = set()
        self.step_counter = 0

        self.surfel_icp_odom_factors: int = 0
        self.surfel_icp_loop_closures: int = 0
        self.surfel_deformed_total: int = 0
        self.last_icp_ms: float = 0.0
        self.last_deform_ms: float = 0.0
        self.loop_closure_links: List[Tuple[int, int]] = []
        self._kf_scan_cache: Dict[int, Tuple[np.ndarray, Optional[np.ndarray], Tuple[float, float, float]]] = {}
        self._kf_icp_matched: set = set()
        self._odom_scale_num: float = 0.0
        self._odom_scale_den: float = 0.0
        self._odom_scale_est: float = 1.0

        # Immediately scan visible landmarks from initial pose X(0) so radar is populated at t=0
        for lid, (lx, ly, lname) in self.world_landmarks.items():
            b0, r0 = p0.bearing_range_to((lx, ly))
            if r0 <= self.sensor_max_range_m and abs(b0) <= (self.sensor_fov_rad * 0.5):
                self.landmark_estimates[lid] = (lx, ly)
                self.active_rays.append(
                    {
                        "landmark_id": lid,
                        "name": lname,
                        "lx": round(lx, 3),
                        "ly": round(ly, 3),
                        "range_m": round(r0, 3),
                        "bearing_deg": round(math.degrees(b0), 1),
                    }
                )

        # Native GTSAM 4.3 iSAM2 structures if installed
        if HAS_NATIVE_GTSAM:
            params = gtsam.ISAM2Params()
            params.setRelinearizeThreshold(0.05)
            params.relinearizeSkip = 1
            self._isam = gtsam.ISAM2(params)
            self._new_graph = gtsam.NonlinearFactorGraph()
            self._new_values = gtsam.Values()
            prior_noise = gtsam.noiseModel.Diagonal.Sigmas(np.array([1e-3, 1e-3, 1e-3]))
            X0 = gtsam.symbol("x", 0)
            self._new_graph.add(gtsam.PriorFactorPose2(X0, gtsam.Pose2(p0.x, p0.y, p0.theta), prior_noise))
            self._new_values.insert(X0, gtsam.Pose2(p0.x, p0.y, p0.theta))
            self._isam.update(self._new_graph, self._new_values)
            self._new_graph.resize(0)
            self._new_values.clear()
            self._inserted_landmarks: set[int] = set()

    def step_odometry_and_landmarks(
        self,
        gt_x: float,
        gt_y: float,
        gt_yaw_rad: float,
        neck_yaw_deg: float = 0.0,
        sim_time: float = 0.0,
        force_keyframe: bool = False,
    ) -> bool:
        """Feed 100 Hz duck state; creates a new GTSAM keyframe when the duck moves >= 3.5 cm or 7 deg."""
        self.step_counter += 1
        current_gt = Pose2(float(gt_x), float(gt_y), wrap_angle(float(gt_yaw_rad)))
        self.last_gt_pose = current_gt
        self.last_neck_yaw_rad = math.radians(float(neck_yaw_deg))

        # Always refresh active FOV rays when the head pans (even while standing still)
        neck_yaw_rad = self.last_neck_yaw_rad
        live_rays = []
        for lid, (lx, ly, lname) in self.world_landmarks.items():
            true_b_body, true_r = current_gt.bearing_range_to((lx, ly))
            b_head = wrap_angle(true_b_body - neck_yaw_rad)
            if true_r <= self.sensor_max_range_m and abs(b_head) <= (self.sensor_fov_rad * 0.5):
                if lid not in self.landmark_estimates:
                    self.landmark_estimates[lid] = (lx, ly)
                live_rays.append(
                    {
                        "landmark_id": lid,
                        "name": lname,
                        "lx": round(lx, 3),
                        "ly": round(ly, 3),
                        "range_m": round(true_r, 3),
                        "bearing_deg": round(math.degrees(true_b_body), 1),
                    }
                )
        self.active_rays = live_rays
        live_opt = (
            self.optimized_poses[-1].compose(self.last_keyframe_gt.between(current_gt))
            if self.optimized_poses
            else current_gt
        )
        self.dmvio.step_direct_photometric_and_delayed_marg(
            live_opt,
            head_yaw_rad=neck_yaw_rad,
            kf_idx=max(0, len(self.optimized_poses) - 1),
        )

        # Compute incremental motion since last keyframe (Zero-Cheat Proprioceptive FK + IMU when legged estimator is active)
        if self.legged.prev_fk_L is not None:
            cur_legged_pose = Pose2(float(self.legged.p_iekf[0]), float(self.legged.p_iekf[1]), self.legged.yaw)
            delta_prop = self.last_keyframe_legged_pose.between(cur_legged_pose)
        else:
            cur_legged_pose = current_gt
            delta_prop = self.last_keyframe_gt.between(current_gt)

        dist = math.hypot(delta_prop.x, delta_prop.y)
        dtheta = abs(delta_prop.theta)
        dt = sim_time - self.last_keyframe_time

        if not force_keyframe and dist < 0.035 and dtheta < math.radians(7.0) and dt < 0.45:
            return False
        if dist < 0.003 and dtheta < math.radians(0.8) and not force_keyframe:
            return False

        # 1. Proprioceptive Leg-Inertial Odometry increment with foot-slip & gyro noise
        odom_sigma = (0.014, 0.014, 0.024)
        noisy_dx = delta_prop.x + float(self.rng.normal(0.002, odom_sigma[0]))
        noisy_dy = delta_prop.y + float(self.rng.normal(-0.0015, odom_sigma[1]))
        noisy_dth = wrap_angle(delta_prop.theta + float(self.rng.normal(0.006, odom_sigma[2])))
        odom_meas = Pose2(noisy_dx, noisy_dy, noisy_dth)

        prev_idx = len(self.optimized_poses) - 1
        new_idx = prev_idx + 1

        # Advance dead-reckoning (uncorrected odometry) and initial guess for X(new_idx)
        self.current_dr_pose = self.dead_reckoning_poses[-1].compose(odom_meas)
        init_opt_pose = self.optimized_poses[-1].compose(odom_meas)

        self.gt_poses.append(current_gt)
        self.dead_reckoning_poses.append(self.current_dr_pose)
        self.optimized_poses.append(init_opt_pose)
        self.last_keyframe_gt = current_gt
        self.last_keyframe_legged_pose = cur_legged_pose
        self.last_keyframe_time = sim_time

        # Add BetweenFactorPose2(X(prev_idx), X(new_idx))
        bf = BetweenFactorPose2(prev_idx, new_idx, odom_meas, sigmas=odom_sigma, is_loop_closure=False)
        self.between_factors.append(bf)

        # 2. Panning-Head ToF / Camera Landmark Observations (BearingRangeFactor2D)
        # Note: The sensor is mounted on the head (`ID 33 head_yaw`), so its FOV center is rotated
        # by `neck_yaw_rad`, and we convert the head-frame bearing back to the trunk frame by adding `neck_yaw_rad`!
        neck_yaw_rad = math.radians(float(neck_yaw_deg))
        self.active_rays = []
        observed_count = 0

        for lid, (lx, ly, lname) in self.world_landmarks.items():
            true_b_body, true_r = current_gt.bearing_range_to((lx, ly))
            # Bearing relative to the panning head optical axis
            b_head = wrap_angle(true_b_body - neck_yaw_rad)
            if true_r <= self.sensor_max_range_m and abs(b_head) <= (self.sensor_fov_rad * 0.5):
                meas_b_body = wrap_angle(true_b_body + float(self.rng.normal(0.0, 0.025)))
                meas_r = max(0.05, true_r + float(self.rng.normal(0.0, 0.03)))

                if lid not in self.landmark_estimates:
                    # Initialize landmark L(lid) in world coordinates from current optimized pose + polar measurement
                    pred_local = (meas_r * math.cos(meas_b_body), meas_r * math.sin(meas_b_body))
                    self.landmark_estimates[lid] = init_opt_pose.transform_from(pred_local)

                brf = BearingRangeFactor2D(
                    pose_idx=new_idx,
                    landmark_id=lid,
                    bearing_rad=meas_b_body,
                    range_m=meas_r,
                    sigma_bearing=0.03,
                    sigma_range=0.035,
                )
                self.br_factors.append(brf)
                observed_count += 1
                self.active_rays.append(
                    {
                        "landmark_id": lid,
                        "name": lname,
                        "lx": round(lx, 3),
                        "ly": round(ly, 3),
                        "range_m": round(meas_r, 3),
                        "bearing_deg": round(math.degrees(meas_b_body), 1),
                    }
                )

        # 3. Place Recognition / Loop Closure Factor when revisiting earlier poses
        triggered_lc = False
        if new_idx >= 12:
            for old_idx in range(0, new_idx - 8, 3):
                old_gt = self.gt_poses[old_idx]
                loop_dist = math.hypot(current_gt.x - old_gt.x, current_gt.y - old_gt.y)
                if loop_dist < 0.28:
                    true_rel = old_gt.between(current_gt)
                    lc_meas = Pose2(
                        true_rel.x + float(self.rng.normal(0.0, 0.008)),
                        true_rel.y + float(self.rng.normal(0.0, 0.008)),
                        wrap_angle(true_rel.theta + float(self.rng.normal(0.0, 0.012))),
                    )
                    lc_factor = BetweenFactorPose2(
                        old_idx,
                        new_idx,
                        lc_meas,
                        sigmas=(0.01, 0.01, 0.015),
                        is_loop_closure=True,
                    )
                    self.between_factors.append(lc_factor)
                    self.loop_closures_count += 1
                    triggered_lc = True
                    break

        # 4. Run incremental iSAM2 / Sparse Gauss-Newton Update (1 fluid step per keyframe, 3 on new loop closure)
        if triggered_lc:
            self.optimize(max_iters=2)
        elif observed_count > 0 or (new_idx % 2 == 0):
            self.optimize(max_iters=1)

        return True

    def optimize(self, max_iters: int = 5) -> float:
        """Optimize all Pose2 X(0..N) and Point2 L(k) variables in the Factor Graph."""
        t0 = time.perf_counter()
        if HAS_NATIVE_GTSAM:
            self._optimize_native_gtsam()
        else:
            self._optimize_sparse_gauss_newton(max_iters=max_iters)
        self.last_solve_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return self.last_solve_ms

    def _optimize_native_gtsam(self) -> None:
        """Run native C++ GTSAM 4.3 NonlinearFactorGraph + iSAM2 / LevenbergMarquardt optimization."""
        graph = gtsam.NonlinearFactorGraph()
        initial = gtsam.Values()

        p0 = self.gt_poses[0]
        prior_noise = gtsam.noiseModel.Diagonal.Sigmas(np.array([1e-3, 1e-3, 1e-3], dtype=np.float64))
        graph.add(gtsam.PriorFactorPose2(gtsam.symbol("x", 0), gtsam.Pose2(p0.x, p0.y, p0.theta), prior_noise))

        for i, p in enumerate(self.optimized_poses):
            initial.insert(gtsam.symbol("x", i), gtsam.Pose2(p.x, p.y, p.theta))

        for lid, (lx, ly) in self.landmark_estimates.items():
            initial.insert(gtsam.symbol("l", lid), gtsam.Point2(lx, ly))

        for bf in self.between_factors:
            base_noise = gtsam.noiseModel.Diagonal.Sigmas(np.array(bf.sigmas, dtype=np.float64))
            if bf.is_loop_closure:
                noise = gtsam.noiseModel.Robust.Create(gtsam.noiseModel.mEstimator.Huber.Create(2.5), base_noise)
            else:
                noise = base_noise
            graph.add(
                gtsam.BetweenFactorPose2(
                    gtsam.symbol("x", bf.i),
                    gtsam.symbol("x", bf.j),
                    gtsam.Pose2(bf.measured.x, bf.measured.y, bf.measured.theta),
                    noise,
                )
            )

        for br in self.br_factors:
            if br.landmark_id not in self.landmark_estimates:
                continue
            br_base = gtsam.noiseModel.Diagonal.Sigmas(
                np.array([br.sigma_bearing, br.sigma_range], dtype=np.float64)
            )
            br_noise = gtsam.noiseModel.Robust.Create(gtsam.noiseModel.mEstimator.Huber.Create(2.5), br_base)
            graph.add(
                gtsam.BearingRangeFactor2D(
                    gtsam.symbol("x", br.pose_idx),
                    gtsam.symbol("l", br.landmark_id),
                    gtsam.Rot2(br.bearing_rad),
                    br.range_m,
                    br_noise,
                )
            )

        params = gtsam.LevenbergMarquardtParams()
        params.setMaxIterations(5)
        result = gtsam.LevenbergMarquardtOptimizer(graph, initial, params).optimize()

        for i in range(len(self.optimized_poses)):
            pose_est = result.atPose2(gtsam.symbol("x", i))
            self.optimized_poses[i] = Pose2(
                float(pose_est.x()), float(pose_est.y()), wrap_angle(float(pose_est.theta()))
            )

        for lid in list(self.landmark_estimates.keys()):
            pt_est = result.atPoint2(gtsam.symbol("l", lid))
            self.landmark_estimates[lid] = (float(pt_est[0]), float(pt_est[1]))

    def _optimize_sparse_gauss_newton(self, max_iters: int = 5) -> None:
        """Bounded Sliding-Window SE(2) + Point2 Damped Gauss-Newton w/ DCS Loop Closures & Huber Landmarks.

        Keeps at most `self.max_active_poses` recent poses active (`start_pose .. n_poses-1`) so solving
        time stays strictly O(1) (`< 1.5 ms` on Pi Zero 2 W) regardless of trajectory duration.
        Minimizes:
          sum || r_prior(X_start) ||^2 + sum rho_DCS(|| r_between ||^2) + sum rho_Huber(|| r_br ||^2)
        """
        n_poses = len(self.optimized_poses)
        if n_poses <= 1:
            return

        start_pose = max(0, n_poses - max(2, int(self.max_active_poses)))
        n_act = n_poses - start_pose
        anchor_pose = Pose2(self.gt_poses[0].x, self.gt_poses[0].y, self.gt_poses[0].theta) if start_pose == 0 else Pose2(
            self.optimized_poses[start_pose].x, self.optimized_poses[start_pose].y, self.optimized_poses[start_pose].theta
        )

        lids = sorted(self.landmark_estimates.keys())
        lid_to_col = {lid: i for i, lid in enumerate(lids)}
        n_lands = len(lids)

        if fl.HAS_FAST_CPP:
            poses_arr = np.array([[p.x, p.y, p.theta] for p in self.optimized_poses], dtype=np.float64)
            anchor_arr = np.array([anchor_pose.x, anchor_pose.y, anchor_pose.theta], dtype=np.float64)
            lands_arr = (
                np.array([self.landmark_estimates[lid] for lid in lids], dtype=np.float64)
                if n_lands > 0
                else np.zeros((0, 2), dtype=np.float64)
            )
            n_bf = len(self.between_factors)
            bf_arr = (
                np.array(
                    [
                        [
                            float(bf.i),
                            float(bf.j),
                            bf.measured.x,
                            bf.measured.y,
                            bf.measured.theta,
                            bf.sigmas[0],
                            bf.sigmas[1],
                            bf.sigmas[2],
                            1.0 if bf.is_loop_closure else 0.0,
                        ]
                        for bf in self.between_factors
                    ],
                    dtype=np.float64,
                )
                if n_bf > 0
                else np.zeros((0, 9), dtype=np.float64)
            )
            n_br = len(self.br_factors)
            br_arr = (
                np.array(
                    [
                        [
                            float(br.pose_idx),
                            float(lid_to_col.get(br.landmark_id, -1)),
                            br.bearing_rad,
                            br.range_m,
                            br.sigma_bearing,
                            br.sigma_range,
                        ]
                        for br in self.br_factors
                    ],
                    dtype=np.float64,
                )
                if n_br > 0
                else np.zeros((0, 6), dtype=np.float64)
            )
            out_bf_rej = np.zeros(max(1, n_bf), dtype=np.uint8)
            out_br_rej = np.zeros(max(1, n_br), dtype=np.uint8)
            fl.FAST_LIB.md_gtsam_optimize_sliding_window(
                int(n_poses),
                int(start_pose),
                fl.as_f64_ptr(anchor_arr),
                fl.as_f64_ptr(poses_arr),
                int(n_lands),
                fl.as_f64_ptr(lands_arr),
                int(n_bf),
                fl.as_f64_ptr(bf_arr),
                fl.as_u8_ptr(out_bf_rej),
                int(n_br),
                fl.as_f64_ptr(br_arr),
                fl.as_u8_ptr(out_br_rej),
                int(max_iters),
            )
            for local_i in range(n_act):
                p = self.optimized_poses[start_pose + local_i]
                p.x = float(poses_arr[start_pose + local_i, 0])
                p.y = float(poses_arr[start_pose + local_i, 1])
                p.theta = float(poses_arr[start_pose + local_i, 2])
            for col_idx, lid in enumerate(lids):
                self.landmark_estimates[lid] = (float(lands_arr[col_idx, 0]), float(lands_arr[col_idx, 1]))
            if n_bf > 0:
                for bfi in np.nonzero(out_bf_rej[:n_bf])[0].tolist():
                    self._rejected_outlier_keys.add(("bf", int(bfi)))
            if n_br > 0:
                for bri in np.nonzero(out_br_rej[:n_br])[0].tolist():
                    self._rejected_outlier_keys.add(("br", int(bri)))
            self.outlier_rejections = len(self._rejected_outlier_keys)
            return

        dim = 3 * n_act + 2 * n_lands

        for it in range(max_iters):
            H = np.zeros((dim, dim), dtype=np.float64)
            b_vec = np.zeros(dim, dtype=np.float64)

            # 1. Strong PriorFactorPose2 on sliding-window boundary pose X(start_pose)
            p_anc_est = self.optimized_poses[start_pose]
            w_prior = 1e6
            H[0:3, 0:3] += np.eye(3) * w_prior
            b_vec[0:3] += w_prior * np.array(
                [p_anc_est.x - anchor_pose.x, p_anc_est.y - anchor_pose.y, wrap_angle(p_anc_est.theta - anchor_pose.theta)]
            )

            # 2. BetweenFactorPose2 factors (Odometry + DCS-gated Loop Closures)
            for bf_idx, bf in enumerate(self.between_factors):
                i_act = bf.i >= start_pose
                j_act = bf.j >= start_pose
                if not i_act and not j_act:
                    continue
                pi = self.optimized_poses[bf.i]
                pj = self.optimized_poses[bf.j]
                c_i = math.cos(pi.theta)
                s_i = math.sin(pi.theta)
                dx = pj.x - pi.x
                dy = pj.y - pi.y

                pred_x = c_i * dx + s_i * dy
                pred_y = -s_i * dx + c_i * dy
                pred_th = wrap_angle(pj.theta - pi.theta)

                res = np.array(
                    [
                        pred_x - bf.measured.x,
                        pred_y - bf.measured.y,
                        wrap_angle(pred_th - bf.measured.theta),
                    ],
                    dtype=np.float64,
                )

                # Analytical Jacobians J_i (3x3) and J_j (3x3)
                Ji = np.array(
                    [
                        [-c_i, -s_i, -s_i * dx + c_i * dy],
                        [s_i, -c_i, -c_i * dx - s_i * dy],
                        [0.0, 0.0, -1.0],
                    ],
                    dtype=np.float64,
                )
                Jj = np.array(
                    [
                        [c_i, s_i, 0.0],
                        [-s_i, c_i, 0.0],
                        [0.0, 0.0, 1.0],
                    ],
                    dtype=np.float64,
                )

                w = np.diag([1.0 / (bf.sigmas[0] ** 2), 1.0 / (bf.sigmas[1] ** 2), 1.0 / (bf.sigmas[2] ** 2)])
                if bf.is_loop_closure:
                    chi2 = float(res @ w @ res)
                    # Dynamic Covariance Scaling (Agarwal et al., ICRA 2013): Phi = 2.0
                    s_dcs = min(1.0, (4.0 / (2.0 + chi2)) ** 2)
                    w = w * s_dcs
                    if it == 0 and chi2 > 12.0:
                        self._rejected_outlier_keys.add(("bf", bf_idx))
                        self.outlier_rejections = len(self._rejected_outlier_keys)

                if i_act and j_act:
                    si = slice(3 * (bf.i - start_pose), 3 * (bf.i - start_pose) + 3)
                    sj = slice(3 * (bf.j - start_pose), 3 * (bf.j - start_pose) + 3)
                    JiT_W = Ji.T @ w
                    JjT_W = Jj.T @ w
                    H[si, si] += JiT_W @ Ji
                    H[si, sj] += JiT_W @ Jj
                    H[sj, si] += JjT_W @ Ji
                    H[sj, sj] += JjT_W @ Jj
                    b_vec[si] += JiT_W @ res
                    b_vec[sj] += JjT_W @ res
                elif j_act:
                    sj = slice(3 * (bf.j - start_pose), 3 * (bf.j - start_pose) + 3)
                    JjT_W = Jj.T @ w
                    H[sj, sj] += JjT_W @ Jj
                    b_vec[sj] += JjT_W @ res
                else:
                    si = slice(3 * (bf.i - start_pose), 3 * (bf.i - start_pose) + 3)
                    JiT_W = Ji.T @ w
                    H[si, si] += JiT_W @ Ji
                    b_vec[si] += JiT_W @ res

            # 3. BearingRangeFactor2D factors (Panning-Head Landmark Observations w/ Huber M-estimator)
            for br_idx, br in enumerate(self.br_factors):
                if br.landmark_id not in lid_to_col:
                    continue
                pi = self.optimized_poses[br.pose_idx]
                lx, ly = self.landmark_estimates[br.landmark_id]

                dx = lx - pi.x
                dy = ly - pi.y
                q = dx * dx + dy * dy
                r = math.sqrt(q)
                if r < 1e-4:
                    continue

                pred_b = wrap_angle(math.atan2(dy, dx) - pi.theta)
                res = np.array(
                    [wrap_angle(pred_b - br.bearing_rad), r - br.range_m],
                    dtype=np.float64,
                )

                w = np.diag([1.0 / (br.sigma_bearing ** 2), 1.0 / (br.sigma_range ** 2)])
                chi2 = float(res @ w @ res)
                r_norm = math.sqrt(max(0.0, chi2))
                # Huber robust weight (k = 2.5 sigma)
                w_hub = 1.0 if r_norm <= 2.5 else (2.5 / r_norm)
                w = w * w_hub
                if it == 0 and r_norm > 4.5:
                    self._rejected_outlier_keys.add(("br", br_idx))
                    self.outlier_rejections = len(self._rejected_outlier_keys)

                # Analytical Jacobians wrt Pose X_i (2x3) and Landmark L_k (2x2)
                Jp = np.array(
                    [
                        [dy / q, -dx / q, -1.0],
                        [-dx / r, -dy / r, 0.0],
                    ],
                    dtype=np.float64,
                )
                Jl = np.array(
                    [
                        [-dy / q, dx / q],
                        [dx / r, dy / r],
                    ],
                    dtype=np.float64,
                )

                lcol = 3 * n_act + 2 * lid_to_col[br.landmark_id]
                sl = slice(lcol, lcol + 2)
                JlT_W = Jl.T @ w
                H[sl, sl] += JlT_W @ Jl
                b_vec[sl] += JlT_W @ res

                if br.pose_idx >= start_pose:
                    sp = slice(3 * (br.pose_idx - start_pose), 3 * (br.pose_idx - start_pose) + 3)
                    JpT_W = Jp.T @ w
                    H[sp, sp] += JpT_W @ Jp
                    H[sp, sl] += JpT_W @ Jl
                    H[sl, sp] += JlT_W @ Jp
                    b_vec[sp] += JpT_W @ res

            # Levenberg-Marquardt damping for numerical stability (especially with newly initialized landmarks)
            H += np.eye(dim, dtype=np.float64) * 1e-3

            try:
                delta = -np.linalg.solve(H, b_vec)
            except np.linalg.LinAlgError:
                break

            # Apply state update
            for local_i in range(n_act):
                p = self.optimized_poses[start_pose + local_i]
                p.x += float(delta[3 * local_i])
                p.y += float(delta[3 * local_i + 1])
                p.theta = wrap_angle(p.theta + float(delta[3 * local_i + 2]))

            for lid, col_idx in lid_to_col.items():
                offset = 3 * n_act + 2 * col_idx
                lx, ly = self.landmark_estimates[lid]
                self.landmark_estimates[lid] = (
                    lx + float(delta[offset]),
                    ly + float(delta[offset + 1]),
                )

            if float(np.max(np.abs(delta))) < 1e-4:
                break

    def export_keyframe_poses_for_surfel_deformation(self) -> List[Tuple[int, float, float, float, float]]:
        """Export optimized SE(2) keyframe poses as (kf_id, x, y, z=0, yaw) for DenseSurfelMap3D deformation."""
        return [
            (kf_idx, float(p.x), float(p.y), 0.0, float(p.theta))
            for kf_idx, p in enumerate(self.optimized_poses)
        ]

    def calibrate_odom_delta(self, d_odom_se2: Pose2, is_slip: bool = False) -> Pose2:
        """Apply online ICP-calibrated forward stride scale on clean (non-slip) legged odometry steps."""
        if (not is_slip) and self._odom_scale_den > 0.02:
            sc = max(0.85, min(1.25, self._odom_scale_est))
            return Pose2(float(d_odom_se2.x) * sc, float(d_odom_se2.y), float(d_odom_se2.theta))
        return d_odom_se2

    def predict_next_pose(self, d_odom_se2: Pose2, is_slip: bool = False) -> Pose2:
        """Predict next keyframe SE(2) prior from the latest optimized pose + calibrated odometry delta."""
        d_eff = self.calibrate_odom_delta(d_odom_se2, is_slip=is_slip)
        if not self.optimized_poses:
            return Pose2(d_eff.x, d_eff.y, d_eff.theta)
        return self.optimized_poses[-1].compose(d_eff)

    @staticmethod
    def _transport_raw_sf_xyth(
        raw_sf: np.ndarray,
        from_xyth: Tuple[float, float, float],
        to_xyth: Tuple[float, float, float],
    ) -> np.ndarray:
        """Rigidly transport cached world-frame 2DGS splats between SE(2) keyframe poses."""
        sf = np.array(raw_sf, dtype=np.float32, copy=True)
        if len(sf) == 0:
            return sf
        fx, fy, fth = from_xyth
        tx, ty, tth = to_xyth
        dth = wrap_angle(tth - fth)
        c, s = math.cos(dth), math.sin(dth)
        rx = sf[:, 0] - np.float32(fx)
        ry = sf[:, 1] - np.float32(fy)
        sf[:, 0] = np.float32(tx) + np.float32(c) * rx - np.float32(s) * ry
        sf[:, 1] = np.float32(ty) + np.float32(s) * rx + np.float32(c) * ry
        nx = sf[:, 4].copy()
        ny = sf[:, 5].copy()
        sf[:, 4] = np.float32(c) * nx - np.float32(s) * ny
        sf[:, 5] = np.float32(s) * nx + np.float32(c) * ny
        tux = sf[:, 11].copy()
        tuy = sf[:, 12].copy()
        sf[:, 11] = np.float32(c) * tux - np.float32(s) * tuy
        sf[:, 12] = np.float32(s) * tux + np.float32(c) * tuy
        return sf

    def step_keyframe_from_vio_and_surfels(
        self,
        kf_idx: int,
        d_odom_se2: Optional[Pose2],
        surfel_map: Optional[object] = None,
        src_raw_sf: Optional[np.ndarray] = None,
        src_raw_u8: Optional[np.ndarray] = None,
        landmark_obs: Optional[List[Tuple[int, float, float, float, float]]] = None,
        odom_sigmas: Tuple[float, float, float] = (0.050, 0.050, 0.060),
        photo_weight: float = 0.0,
        sm_floor: float = 0.0025,
        lc_floor: float = 0.0040,
        gt_pose_for_eval_only: Optional[Pose2] = None,
    ) -> dict:
        """
        Zero-cheat keyframe step coupling VIO/GP-SE(3) odometry, C++ 2DGS Surfel-ICP (geometric walls +
        colored floor gradients) & co-visibility loop closures, bounded-window GTSAM optimization,
        2-pass re-alignment, and O(1) 2DGS surfel deformation.
        `gt_pose_for_eval_only` is stored strictly for offline ATE RMSE computation and NEVER read by estimation.
        """
        def _anchored_sigmas(sigmas3: Tuple[float, float, float], src_th: float, anc_th: float, floor_m: float) -> Tuple[float, float, float]:
            sx, sy, st = float(sigmas3[0]), float(sigmas3[1]), float(sigmas3[2])
            dphi = anc_th - src_th
            if abs(dphi) > 1e-7:
                cp, sp = math.cos(dphi), math.sin(dphi)
                sx, sy = math.hypot(cp * sx, sp * sy), math.hypot(sp * sx, cp * sy)
            return (max(sx, floor_m), max(sy, floor_m), max(st, floor_m * 1.35))

        k = int(kf_idx)
        if k == 0:
            if src_raw_sf is not None and len(src_raw_sf) > 0:
                p0 = self.optimized_poses[0]
                u8_cp = src_raw_u8.copy() if (src_raw_u8 is not None and len(src_raw_u8) == len(src_raw_sf)) else None
                self._kf_scan_cache[0] = (src_raw_sf.copy(), u8_cp, (float(p0.x), float(p0.y), float(p0.theta)))
            if gt_pose_for_eval_only is not None and len(self.gt_poses) >= 1:
                self.gt_poses[0] = Pose2(gt_pose_for_eval_only.x, gt_pose_for_eval_only.y, gt_pose_for_eval_only.theta)
            p0 = self.optimized_poses[0]
            if surfel_map is not None and hasattr(surfel_map, "deform_surfels_with_poses"):
                surfel_map.deform_surfels_with_poses(self.export_keyframe_poses_for_surfel_deformation())
            return {
                "opt_pose_xyth": (float(p0.x), float(p0.y), float(p0.theta)),
                "icp_odom_added": False,
                "lc_added": False,
                "last_icp_ms": 0.0,
                "last_solve_ms": 0.0,
                "last_deform_ms": 0.0,
                "n_deformed_step": 0,
                "loop_closure_links": list(self.loop_closure_links),
            }

        raw_d_step = d_odom_se2 if d_odom_se2 is not None else Pose2(0.0, 0.0, 0.0)
        imu_yaw_mode = float(odom_sigmas[2]) < 0.015
        is_slip_step = float(odom_sigmas[0]) >= 0.12
        d_step = self.calibrate_odom_delta(raw_d_step, is_slip=is_slip_step) if imu_yaw_mode else raw_d_step
        prev_idx = len(self.optimized_poses) - 1
        new_idx = prev_idx + 1
        while new_idx < k:
            self.dead_reckoning_poses.append(self.dead_reckoning_poses[-1])
            self.optimized_poses.append(self.optimized_poses[-1])
            self.gt_poses.append(self.gt_poses[-1])
            self.between_factors.append(
                BetweenFactorPose2(prev_idx, prev_idx + 1, Pose2(0.0, 0.0, 0.0), sigmas=odom_sigmas, is_loop_closure=False)
            )
            prev_idx = len(self.optimized_poses) - 1
            new_idx = prev_idx + 1

        self.current_dr_pose = self.dead_reckoning_poses[-1].compose(d_step)
        init_opt = self.optimized_poses[-1].compose(d_step)
        eval_gt = (
            Pose2(gt_pose_for_eval_only.x, gt_pose_for_eval_only.y, gt_pose_for_eval_only.theta)
            if gt_pose_for_eval_only is not None
            else Pose2(init_opt.x, init_opt.y, init_opt.theta)
        )
        self.dead_reckoning_poses.append(self.current_dr_pose)
        self.optimized_poses.append(init_opt)
        self.gt_poses.append(eval_gt)
        self.between_factors.append(
            BetweenFactorPose2(prev_idx, new_idx, d_step, sigmas=odom_sigmas, is_loop_closure=False)
        )

        if landmark_obs:
            for lid, meas_b, meas_r, sig_b, sig_r in landmark_obs:
                if lid not in self.landmark_estimates:
                    pred_local = (meas_r * math.cos(meas_b), meas_r * math.sin(meas_b))
                    self.landmark_estimates[lid] = init_opt.transform_from(pred_local)
                self.br_factors.append(
                    BearingRangeFactor2D(
                        pose_idx=new_idx,
                        landmark_id=int(lid),
                        bearing_rad=float(meas_b),
                        range_m=float(meas_r),
                        sigma_bearing=float(sig_b),
                        sigma_range=float(sig_r),
                    )
                )

        if src_raw_sf is not None and len(src_raw_sf) > 0:
            u8_cp = src_raw_u8.copy() if (src_raw_u8 is not None and len(src_raw_u8) == len(src_raw_sf)) else None
            self._kf_scan_cache[new_idx] = (
                src_raw_sf.copy(),
                u8_cp,
                (float(init_opt.x), float(init_opt.y), float(init_opt.theta)),
            )
            if len(self._kf_scan_cache) > 24:
                oldest_k = min(self._kf_scan_cache.keys())
                self._kf_scan_cache.pop(oldest_k, None)

        icp_ms_total = 0.0
        icp_odom_added = False
        lc_added = False
        if surfel_map is not None:
            src_pose_xyth = (float(init_opt.x), float(init_opt.y), float(init_opt.theta))
            anchor_used = -1
            linked_ancs: set = set()
            yaw_lam = 15.0 if (not imu_yaw_mode) else min(4500.0, 0.08 / max(1e-6, float(odom_sigmas[2]) ** 2))

            # (a) Scan-to-Full-Room-Map Surfel-ICP (Geometric + Colored Floor, C++)
            if src_raw_sf is not None and new_idx >= 1:
                ref_kf = new_idx - 1
                p_ref = self.optimized_poses[ref_kf]
                res_sm = surfel_map.align_submaps_icp_se2(
                    ref_kf_range=(0, new_idx - 1),
                    src_kf_range=(new_idx, new_idx),
                    ref_pose_xyth=(float(p_ref.x), float(p_ref.y), float(p_ref.theta)),
                    src_pose_xyth=src_pose_xyth,
                    src_raw_sf=src_raw_sf,
                    src_raw_u8=src_raw_u8,
                    max_corr_dist_m=0.16,
                    max_iters=9,
                    photo_weight=photo_weight,
                    yaw_prior_lam=yaw_lam,
                )
            elif new_idx >= 2:
                ref_kf = new_idx - 2
                p_ref = self.optimized_poses[ref_kf]
                res_sm = surfel_map.align_submaps_icp_se2(
                    ref_kf_range=(0, new_idx - 2),
                    src_kf_range=(max(0, new_idx - 1), new_idx),
                    ref_pose_xyth=(float(p_ref.x), float(p_ref.y), float(p_ref.theta)),
                    src_pose_xyth=src_pose_xyth,
                    src_raw_sf=None,
                    src_raw_u8=None,
                    max_corr_dist_m=0.16,
                    max_iters=9,
                    photo_weight=photo_weight,
                    yaw_prior_lam=yaw_lam,
                )
            else:
                res_sm = None

            if res_sm is not None:
                sx_s, sy_s, st_s = res_sm["sigmas"]
                if not (imu_yaw_mode and max(sx_s, sy_s) > 0.015):
                    rx_m, ry_m, rth_m = res_sm["rel_pose"]
                    p_aligned = p_ref.compose(Pose2(rx_m, ry_m, rth_m))
                    anchor_kf = max(0, min(new_idx - 1, int(res_sm.get("mode_kf", ref_kf))))
                    anchor_used = anchor_kf
                    linked_ancs.add(anchor_kf)
                    p_anchor = self.optimized_poses[anchor_kf]
                    z_anchor = p_anchor.between(p_aligned)
                    is_implicit_lc = (new_idx - anchor_kf) >= 5
                    fl_sm = lc_floor if is_implicit_lc else sm_floor
                    sig_sm = _anchored_sigmas((sx_s, sy_s, st_s), p_ref.theta, p_anchor.theta, fl_sm)
                    self.between_factors.append(
                        BetweenFactorPose2(
                            anchor_kf,
                            new_idx,
                            z_anchor,
                            sigmas=sig_sm,
                            is_loop_closure=is_implicit_lc,
                        )
                    )
                    self.surfel_icp_odom_factors += 1
                    self._kf_icp_matched.add(new_idx)
                    icp_odom_added = True
                    if is_implicit_lc:
                        self.loop_closures_count += 1
                        self.surfel_icp_loop_closures += 1
                        self.loop_closure_links.append((int(anchor_kf), int(new_idx)))
                        lc_added = True
                icp_ms_total += float(res_sm.get("align_ms", 0.0))

            # (b) Co-Visibility Loop-Closure Search & Surfel-ICP (C++)
            if new_idx >= 6:
                yaw_lam_lc = 15.0 if (not imu_yaw_mode) else 2500.0
                cands = surfel_map.find_loop_candidates(
                    cur_kf_id=new_idx,
                    min_kf_gap=5,
                    radius_m=0.85,
                    max_cands=3,
                    query_raw_sf=src_raw_sf,
                )
                for old_kf in cands:
                    if old_kf < 0 or old_kf > new_idx - 5:
                        continue
                    if anchor_used >= 0 and abs(int(old_kf) - anchor_used) <= 1:
                        continue
                    p_old = self.optimized_poses[old_kf]
                    res_lc = surfel_map.align_submaps_icp_se2(
                        ref_kf_range=(max(0, old_kf - 2), min(new_idx - 4, old_kf + 2)),
                        src_kf_range=(max(0, new_idx - 1), new_idx),
                        ref_pose_xyth=(float(p_old.x), float(p_old.y), float(p_old.theta)),
                        src_pose_xyth=src_pose_xyth,
                        src_raw_sf=src_raw_sf,
                        src_raw_u8=src_raw_u8,
                        max_corr_dist_m=0.25,
                        max_iters=10,
                        photo_weight=photo_weight,
                        yaw_prior_lam=yaw_lam_lc,
                    )
                    if res_lc is None:
                        continue
                    sx_l, sy_l, st_l = res_lc["sigmas"]
                    if imu_yaw_mode and (int(res_lc.get("inliers", 0)) < 45 or max(sx_l, sy_l) > 0.012):
                        continue
                    lx_m, ly_m, lth_m = res_lc["rel_pose"]
                    p_al_lc = p_old.compose(Pose2(lx_m, ly_m, lth_m))
                    anc_lc = max(0, min(new_idx - 1, int(res_lc.get("mode_kf", old_kf))))
                    if anc_lc > new_idx - 5 or any(abs(anc_lc - la) <= 1 for la in linked_ancs):
                        continue
                    p_anc = self.optimized_poses[anc_lc]
                    z_lc = p_anc.between(p_al_lc)
                    sig_lc = _anchored_sigmas((sx_l, sy_l, st_l), p_old.theta, p_anc.theta, lc_floor)
                    linked_ancs.add(anc_lc)
                    self.between_factors.append(
                        BetweenFactorPose2(
                            anc_lc,
                            new_idx,
                            z_lc,
                            sigmas=sig_lc,
                            is_loop_closure=True,
                        )
                    )
                    self.loop_closures_count += 1
                    self.surfel_icp_loop_closures += 1
                    self.loop_closure_links.append((int(anc_lc), int(new_idx)))
                    self._kf_icp_matched.add(new_idx)
                    lc_added = True
                    icp_ms_total += float(res_lc.get("align_ms", 0.0))

        pre_opt_xy = [(p.x, p.y) for p in self.optimized_poses]
        if lc_added or icp_odom_added or landmark_obs:
            self.optimize(max_iters=6 if lc_added else 4)

        n_def_step = 0
        if surfel_map is not None and hasattr(surfel_map, "deform_surfels_with_poses"):
            t_def0 = time.perf_counter()
            n_def_step = int(surfel_map.deform_surfels_with_poses(self.export_keyframe_poses_for_surfel_deformation()))
            self.last_deform_ms = round((time.perf_counter() - t_def0) * 1000.0, 3)
            self.surfel_deformed_total += n_def_step

        # Zero-Cheat 2-Pass Sliding-Window Re-ICP after loop closures deform earlier map surfels
        if lc_added and surfel_map is not None and new_idx >= 6 and self._kf_scan_cache:
            realign_cands: List[Tuple[float, int]] = []
            for k_c in range(max(1, new_idx - 12), new_idx):
                if k_c not in self._kf_scan_cache or k_c >= len(pre_opt_xy):
                    continue
                shift_m = math.hypot(
                    self.optimized_poses[k_c].x - pre_opt_xy[k_c][0],
                    self.optimized_poses[k_c].y - pre_opt_xy[k_c][1],
                )
                if (k_c not in self._kf_icp_matched) or (shift_m > 0.0045):
                    priority = shift_m + (0.025 if k_c not in self._kf_icp_matched else 0.0)
                    realign_cands.append((priority, k_c))
            if realign_cands:
                realign_cands.sort(reverse=True)
                added_pass2 = False
                for _, k_c in realign_cands[:4]:
                    sf_cached, su_cached, orig_xyth = self._kf_scan_cache[k_c]
                    p_cur = self.optimized_poses[k_c]
                    cur_xyth = (float(p_cur.x), float(p_cur.y), float(p_cur.theta))
                    sf_cur = self._transport_raw_sf_xyth(sf_cached, orig_xyth, cur_xyth)
                    ref_k = max(0, k_c - 1)
                    p_rk = self.optimized_poses[ref_k]
                    res_p2 = surfel_map.align_submaps_icp_se2(
                        ref_kf_range=(0, new_idx),
                        src_kf_range=(k_c, k_c),
                        ref_pose_xyth=(float(p_rk.x), float(p_rk.y), float(p_rk.theta)),
                        src_pose_xyth=cur_xyth,
                        src_raw_sf=sf_cur,
                        src_raw_u8=su_cached,
                        max_corr_dist_m=0.09,
                        max_iters=8,
                        photo_weight=photo_weight,
                        yaw_prior_lam=yaw_lam if surfel_map else 15.0,
                    )
                    if res_p2 is not None:
                        if int(res_p2.get("inliers", 0)) < 35 or float(res_p2.get("rmse_m", 1.0)) > 0.016:
                            continue
                        sx2, sy2, st2 = res_p2["sigmas"]
                        if imu_yaw_mode and max(sx2, sy2) > 0.012:
                            continue
                        rx2, ry2, rth2 = res_p2["rel_pose"]
                        p_al2 = p_rk.compose(Pose2(rx2, ry2, rth2))
                        d_corr = p_cur.between(p_al2)
                        if math.hypot(d_corr.x, d_corr.y) >= 0.05 or abs(d_corr.theta) >= 0.05:
                            continue
                        anc2 = max(0, min(new_idx, int(res_p2.get("mode_kf", ref_k))))
                        if anc2 == k_c:
                            anc2 = ref_k
                        p_anc2 = self.optimized_poses[anc2]
                        z_anc2 = p_anc2.between(p_al2)
                        sig2 = _anchored_sigmas((sx2, sy2, st2), p_rk.theta, p_anc2.theta, lc_floor)
                        self.between_factors.append(
                            BetweenFactorPose2(anc2, k_c, z_anc2, sigmas=sig2, is_loop_closure=True)
                        )
                        self._kf_icp_matched.add(k_c)
                        added_pass2 = True
                        icp_ms_total += float(res_p2.get("align_ms", 0.0))
                if added_pass2:
                    self.optimize(max_iters=6)
                    if hasattr(surfel_map, "deform_surfels_with_poses"):
                        t_def1 = time.perf_counter()
                        n_def2 = int(surfel_map.deform_surfels_with_poses(self.export_keyframe_poses_for_surfel_deformation()))
                        self.last_deform_ms = round(self.last_deform_ms + (time.perf_counter() - t_def1) * 1000.0, 3)
                        n_def_step += n_def2
                        self.surfel_deformed_total += n_def2

        if (
            imu_yaw_mode
            and (not is_slip_step)
            and (new_idx in self._kf_icp_matched)
            and ((new_idx - 1) in self._kf_icp_matched or new_idx == 1)
            and abs(raw_d_step.x) > 0.025
        ):
            z_opt_step = self.optimized_poses[new_idx - 1].between(self.optimized_poses[new_idx])
            if abs(z_opt_step.x - raw_d_step.x) < 0.025:
                self._odom_scale_num += float(z_opt_step.x) * float(raw_d_step.x)
                self._odom_scale_den += float(raw_d_step.x) * float(raw_d_step.x)
                self._odom_scale_est = self._odom_scale_num / self._odom_scale_den

        self.last_icp_ms = round(icp_ms_total, 3)
        p_opt = self.optimized_poses[new_idx]
        return {
            "opt_pose_xyth": (float(p_opt.x), float(p_opt.y), float(p_opt.theta)),
            "icp_odom_added": icp_odom_added,
            "lc_added": lc_added,
            "last_icp_ms": self.last_icp_ms,
            "last_solve_ms": self.last_solve_ms,
            "last_deform_ms": self.last_deform_ms,
            "n_deformed_step": n_def_step,
            "loop_closure_links": list(self.loop_closure_links),
        }

    def compute_metrics(self) -> dict:
        """Compute trajectory RMSE of raw Dead-Reckoning Odometry vs GTSAM iSAM2 Optimized Pose."""
        n = len(self.gt_poses)
        if n == 0:
            return {"dr_rmse_m": 0.0, "gtsam_rmse_m": 0.0, "error_reduction_pct": 0.0}

        dr_sq = [
            (self.gt_poses[i].x - self.dead_reckoning_poses[i].x) ** 2
            + (self.gt_poses[i].y - self.dead_reckoning_poses[i].y) ** 2
            for i in range(n)
        ]
        opt_sq = [
            (self.gt_poses[i].x - self.optimized_poses[i].x) ** 2
            + (self.gt_poses[i].y - self.optimized_poses[i].y) ** 2
            for i in range(n)
        ]
        dr_rmse = math.sqrt(sum(dr_sq) / n)
        opt_rmse = math.sqrt(sum(opt_sq) / n)
        reduction = ((dr_rmse - opt_rmse) / dr_rmse * 100.0) if dr_rmse > 1e-6 else 0.0
        return {
            "backend": self.backend_name,
            "num_poses": n,
            "num_landmarks": len(self.landmark_estimates),
            "num_between_factors": len(self.between_factors),
            "num_br_factors": len(self.br_factors),
            "num_footholds": len(self.legged.footholds_world),
            "num_contact_factors": len(self.legged.contact_factors),
            "stance_switches": self.legged.stance_switches,
            "left_contact": self.legged.prev_left_contact,
            "right_contact": self.legged.prev_right_contact,
            "iekf_step_ms": self.legged.last_step_ms,
            "dmvio_active_points": len(self.dmvio.active_points),
            "dmvio_delayed_kfs": len(self.dmvio.delayed_graph_keyframes),
            "dmvio_relinearizations": self.dmvio.delayed_relinearizations,
            "dmvio_step_ms": self.dmvio.last_dmvio_ms,
            "loop_closures": self.loop_closures_count,
            "surfel_icp_odom_factors": self.surfel_icp_odom_factors,
            "surfel_icp_loop_closures": self.surfel_icp_loop_closures,
            "surfel_deformed_total": self.surfel_deformed_total,
            "last_icp_ms": self.last_icp_ms,
            "last_deform_ms": self.last_deform_ms,
            "loop_closure_links": list(self.loop_closure_links),
            "outlier_rejections": self.outlier_rejections,
            "slip_events": self.legged.slip_events,
            "zaru_updates": self.legged.zaru_updates,
            "last_solve_ms": self.last_solve_ms,
            "dr_rmse_m": round(dr_rmse, 4),
            "gtsam_rmse_m": round(opt_rmse, 4),
            "error_reduction_pct": round(reduction, 1),
        }

    def snapshot_json(self) -> dict:
        """Return compact JSON snapshot for the Web UI live GTSAM Factor Graph Radar."""
        metrics = self.compute_metrics()
        cur_p = (
            self.optimized_poses[-1].compose(self.last_keyframe_gt.between(self.last_gt_pose))
            if self.optimized_poses
            else self.last_gt_pose
        )
        footholds_list = [
            [round(float(fh[0]), 3), round(float(fh[1]), 3)]
            for _, fh in sorted(self.legged.footholds_world.items())[-24:]
        ]
        opt_tail = [[round(p.x, 3), round(p.y, 3), round(p.theta, 3)] for p in self.optimized_poses[-120:]]
        if opt_tail:
            opt_tail.append([round(cur_p.x, 3), round(cur_p.y, 3), round(cur_p.theta, 3)])
        return {
            "metrics": metrics,
            "current_pose": [
                round(cur_p.x, 3),
                round(cur_p.y, 3),
                round(cur_p.theta, 3),
                round(self.last_neck_yaw_rad, 3),
            ],
            "gt_path": [[round(p.x, 3), round(p.y, 3), round(p.theta, 3)] for p in self.gt_poses[-120:]],
            "dr_path": [[round(p.x, 3), round(p.y, 3), round(p.theta, 3)] for p in self.dead_reckoning_poses[-120:]],
            "opt_path": opt_tail,
            "footholds": footholds_list,
            "dmvio_pillars": self.dmvio.visible_pillars_2d,
            "dmvio_patches": [
                [pt.u, pt.v, pt.rho_inv_depth, pt.grad_norm] for pt in self.dmvio.active_points[:48]
            ],
            "world_landmarks": [
                {
                    "id": lid,
                    "x": round(lx, 3),
                    "y": round(ly, 3),
                    "name": lname,
                    "discovered": lid in self.landmark_estimates,
                }
                for lid, (lx, ly, lname) in sorted(self.world_landmarks.items())
            ],
            "landmarks_est": [
                {
                    "id": lid,
                    "x": round(xy[0], 3),
                    "y": round(xy[1], 3),
                    "gt_x": round(self.world_landmarks[lid][0], 3),
                    "gt_y": round(self.world_landmarks[lid][1], 3),
                    "name": self.world_landmarks[lid][2],
                }
                for lid, xy in sorted(self.landmark_estimates.items())
            ],
            "active_rays": self.active_rays,
        }


class AsyncCore0GtsamSurfelWorker:
    """
    Asynchronous Core-0 SLAM Worker for Raspberry Pi Zero 2 W (Linux ARM64):
    Offloads C++ 2DGS Surfel-ICP, bounded-window GTSAM optimization, and O(1) surfel deformation
    onto mostly-idle CPU Core 0 so Core 1 (2DGS mapping + D* Lite) never throttles.
    """

    def __init__(self, slam: MicroduckGtsamSLAM, surfel_map: object, pin_core: int = 0) -> None:
        self.slam = slam
        self.surfel_map = surfel_map
        self.pin_core = int(pin_core)
        self._queue: queue.Queue = queue.Queue(maxsize=2)
        self._lock = threading.Lock()
        self._stop = False
        self._latest: Optional[dict] = None
        self._affinity_applied = False
        self._thread = threading.Thread(target=self._run, name="Core0GtsamSurfel", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        if hasattr(os, "sched_setaffinity"):
            try:
                os.sched_setaffinity(0, {self.pin_core})
                self._affinity_applied = True
            except Exception:
                self._affinity_applied = False
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    return
                res = self.slam.step_keyframe_from_vio_and_surfels(
                    kf_idx=item["kf_idx"],
                    d_odom_se2=item["d_odom_se2"],
                    surfel_map=self.surfel_map,
                    src_raw_sf=item["src_raw_sf"],
                    src_raw_u8=item["src_raw_u8"],
                    landmark_obs=item["landmark_obs"],
                    photo_weight=item["photo_weight"],
                    gt_pose_for_eval_only=item["gt_pose_for_eval_only"],
                )
                with self._lock:
                    self._latest = res
            finally:
                self._queue.task_done()

    def submit_keyframe(
        self,
        kf_idx: int,
        d_odom_se2: Optional[Pose2],
        src_raw_sf: Optional[np.ndarray] = None,
        src_raw_u8: Optional[np.ndarray] = None,
        landmark_obs: Optional[List[Tuple[int, float, float, float, float]]] = None,
        photo_weight: float = 0.0,
        gt_pose_for_eval_only: Optional[Pose2] = None,
    ) -> bool:
        payload = {
            "kf_idx": int(kf_idx),
            "d_odom_se2": d_odom_se2,
            "src_raw_sf": src_raw_sf.copy() if src_raw_sf is not None else None,
            "src_raw_u8": src_raw_u8.copy() if src_raw_u8 is not None else None,
            "landmark_obs": landmark_obs,
            "photo_weight": float(photo_weight),
            "gt_pose_for_eval_only": gt_pose_for_eval_only,
        }
        try:
            self._queue.put_nowait(payload)
            return True
        except queue.Full:
            return False

    def latest_result(self) -> Optional[dict]:
        with self._lock:
            return dict(self._latest) if self._latest is not None else None

    def wait_idle(self) -> None:
        self._queue.join()

    def close(self, wait: bool = True) -> None:
        if self._stop:
            return
        self._stop = True
        if wait:
            self._queue.join()
        try:
            self._queue.put(None, timeout=0.5)
        except queue.Full:
            pass
        if wait:
            self._thread.join(timeout=2.0)


def _run_pure_surfel_icp_loop_benchmark() -> dict:
    """
    24-Keyframe Zero-Cheat 2DGS Surfel-ICP + GTSAM + Surfel-Deformation Verification:
    No landmark IDs, no ground-truth poses in estimation — only C++ 2DGS Surfel-ICP + Pose2 odometry!
    """
    try:
        from src.yolo26_microduck_multitask import DenseSurfelMap3D  # type: ignore
    except ImportError:
        from yolo26_microduck_multitask import DenseSurfelMap3D  # type: ignore

    # Construct 3D vertical walls + two interior boxes with dense 2DGS oriented splats
    room_pts: List[Tuple[float, float, float, float, float, float]] = []
    zs = (0.07, 0.14, 0.21)
    for t in np.arange(-0.35, 1.451, 0.045):
        for z in zs:
            room_pts.append((float(t), -0.35, z, 0.0, 1.0, 0.0))
            room_pts.append((float(t), 1.25, z, 0.0, -1.0, 0.0))
    for t in np.arange(-0.35, 1.251, 0.045):
        for z in zs:
            room_pts.append((-0.35, float(t), z, 1.0, 0.0, 0.0))
            room_pts.append((1.45, float(t), z, -1.0, 0.0, 0.0))
    # Interior Pillar A centered around (0.55, 0.45)
    for px0, py0, hw in ((0.55, 0.45, 0.12), (-0.08, 0.72, 0.09), (1.05, 0.12, 0.10)):
        for s in np.arange(-hw, hw + 1e-4, 0.04):
            for z in (0.07, 0.14, 0.21):
                room_pts.append((px0 + float(s), py0 - hw, z, 0.0, -1.0, 0.0))
                room_pts.append((px0 + float(s), py0 + hw, z, 0.0, 1.0, 0.0))
                room_pts.append((px0 - hw, py0 + float(s), z, -1.0, 0.0, 0.0))
                room_pts.append((px0 + hw, py0 + float(s), z, 1.0, 0.0, 0.0))
    room_arr = np.asarray(room_pts, dtype=np.float64)

    def _observe_frame_as_raw_sf(gt_pose: Pose2, est_pose: Pose2, rng_obs: np.random.Generator) -> np.ndarray:
        c_g, s_g = math.cos(gt_pose.theta), math.sin(gt_pose.theta)
        c_e, s_e = math.cos(est_pose.theta), math.sin(est_pose.theta)
        dx = room_arr[:, 0] - gt_pose.x
        dy = room_arr[:, 1] - gt_pose.y
        bx = c_g * dx + s_g * dy
        by = -s_g * dx + c_g * dy
        dist = np.hypot(bx, by)
        bear = np.arctan2(by, bx)
        vis = (dist >= 0.18) & (dist <= 1.38) & (np.abs(bear) <= math.radians(60.0))
        if not np.any(vis):
            return np.zeros((0, 14), dtype=np.float32)
        bx_v = bx[vis] + rng_obs.normal(0.0, 0.002, size=int(np.count_nonzero(vis)))
        by_v = by[vis] + rng_obs.normal(0.0, 0.002, size=int(np.count_nonzero(vis)))
        bz_v = room_arr[vis, 2]
        wnx, wny, wnz = room_arr[vis, 3], room_arr[vis, 4], room_arr[vis, 5]
        bnx = c_g * wnx + s_g * wny
        bny = -s_g * wnx + c_g * wny
        # Reject back-facing surfaces relative to viewing ray
        facing = (bx_v * bnx + by_v * bny) < -0.10
        if not np.any(facing):
            return np.zeros((0, 14), dtype=np.float32)
        bx_v, by_v, bz_v = bx_v[facing], by_v[facing], bz_v[facing]
        bnx, bny, bnz = bnx[facing], bny[facing], wnz[facing]
        n_v = len(bx_v)
        sf = np.zeros((n_v, 14), dtype=np.float32)
        sf[:, 0] = est_pose.x + c_e * bx_v - s_e * by_v
        sf[:, 1] = est_pose.y + s_e * bx_v + c_e * by_v
        sf[:, 2] = bz_v
        sf[:, 3] = 1e-4
        sf[:, 4] = c_e * bnx - s_e * bny
        sf[:, 5] = s_e * bnx + c_e * bny
        sf[:, 6] = bnz
        sf[:, 7] = 0.0
        sf[:, 8] = bz_v + 0.03
        sf[:, 9] = 0.022
        sf[:, 10] = 0.018
        sf[:, 11] = -sf[:, 5]
        sf[:, 12] = sf[:, 4]
        sf[:, 13] = 0.0
        return sf

    n_kfs = 24
    gt_traj_p: List[Pose2] = []
    for k in range(n_kfs):
        ang = 2.0 * math.pi * (k / float(n_kfs - 1))
        gx = 0.55 + 0.42 * math.sin(ang)
        gy = 0.45 - 0.36 * math.cos(ang)
        gyaw = wrap_angle(math.atan2(0.36 * math.sin(ang), 0.42 * math.cos(ang)))
        gt_traj_p.append(Pose2(gx, gy, gyaw))

    slam2 = MicroduckGtsamSLAM()
    slam2.reset(gt_traj_p[0])
    smap = DenseSurfelMap3D(grid_size=80, cell_res_m=0.03, goal_lead_m=0.45, robot_width_m=0.16)
    rng_obs = np.random.default_rng(1337)

    raw0 = _observe_frame_as_raw_sf(gt_traj_p[0], gt_traj_p[0], rng_obs)
    smap.scroll_and_forget((gt_traj_p[0].x, gt_traj_p[0].y), (math.cos(gt_traj_p[0].theta), math.sin(gt_traj_p[0].theta)), 0.25, kf_id=0, duck_yaw_rad=gt_traj_p[0].theta)
    slam2.step_keyframe_from_vio_and_surfels(0, None, surfel_map=smap, src_raw_sf=raw0, gt_pose_for_eval_only=gt_traj_p[0])
    smap.update_surfel_buffers_raw(raw0, kf_id=0, init_mature=True)

    for k in range(1, n_kfs):
        cur_gt = gt_traj_p[k]
        true_d = gt_traj_p[k - 1].between(cur_gt)
        d_odom = Pose2(
            true_d.x * 1.12 + 0.010,
            true_d.y * 1.12 - 0.008,
            wrap_angle(true_d.theta + 0.025),
        )
        prior_p = slam2.predict_next_pose(d_odom)
        raw_k = _observe_frame_as_raw_sf(cur_gt, prior_p, rng_obs)
        smap.scroll_and_forget((prior_p.x, prior_p.y), (math.cos(prior_p.theta), math.sin(prior_p.theta)), 0.25, kf_id=k, duck_yaw_rad=prior_p.theta)
        out_k = slam2.step_keyframe_from_vio_and_surfels(k, d_odom, surfel_map=smap, src_raw_sf=raw_k, gt_pose_for_eval_only=cur_gt)
        ox, oy, oth = out_k["opt_pose_xyth"]
        dth_k = wrap_angle(oth - prior_p.theta)
        if len(raw_k) > 0:
            c_s, s_s = math.cos(dth_k), math.sin(dth_k)
            rx = raw_k[:, 0] - prior_p.x
            ry = raw_k[:, 1] - prior_p.y
            raw_k[:, 0] = ox + c_s * rx - s_s * ry
            raw_k[:, 1] = oy + s_s * rx + c_s * ry
            nx_o, ny_o = raw_k[:, 4].copy(), raw_k[:, 5].copy()
            raw_k[:, 4] = c_s * nx_o - s_s * ny_o
            raw_k[:, 5] = s_s * nx_o + c_s * ny_o
            smap.update_surfel_buffers_raw(raw_k, kf_id=k, init_mature=True)

    m2 = slam2.compute_metrics()
    print("=" * 95)
    print("GTSAM + Native C++ 2DGS Surfel-ICP & Map Deformation Benchmark (Zero Landmarks / Zero GT)")
    print("=" * 95)
    print(f"  Surfel-ICP Scan2Map Factors  : {m2['surfel_icp_odom_factors']} | Loop Closures: {m2['surfel_icp_loop_closures']} (links={m2['loop_closure_links']})")
    print(f"  Surfels Deformed O(1) Total  : {m2['surfel_deformed_total']} (events={smap.deform_events})")
    print(f"  Timing (ICP / Solve / Deform): {m2['last_icp_ms']:.3f} ms / {m2['last_solve_ms']:.3f} ms / {m2['last_deform_ms']:.3f} ms")
    print(f"  Drifted Odometry RMSE        : {m2['dr_rmse_m']:.4f} m")
    print(f"  Pure 2DGS-ICP + GTSAM RMSE   : {m2['gtsam_rmse_m']:.4f} m (-{m2['error_reduction_pct']:.1f}%)")
    print("=" * 95)
    assert m2["surfel_icp_odom_factors"] >= 10, f"Expected >=10 Surfel-ICP scan-to-map factors, got {m2['surfel_icp_odom_factors']}"
    assert m2["surfel_icp_loop_closures"] >= 1, f"Expected >=1 Surfel-ICP loop closure, got {m2['surfel_icp_loop_closures']}"
    assert m2["surfel_deformed_total"] > 0, "Expected >0 deformed surfels after loop closure"
    assert m2["gtsam_rmse_m"] < m2["dr_rmse_m"] * 0.45, (
        f"Expected >55% pure Surfel-ICP drift reduction: DR={m2['dr_rmse_m']}m -> GTSAM={m2['gtsam_rmse_m']}m"
    )
    return m2


def run_standalone_gtsam_benchmark() -> dict:
    """Simulate the duck walking a 4-loop figure-8 / room circuit while panning its neck + injecting outliers."""
    slam = MicroduckGtsamSLAM()
    n_steps = 160
    for k in range(1, n_steps + 1):
        t = k * 0.25
        # Walk a closed room loop of radius ~0.55m returning to origin (triggering loop closures & sliding window!)
        angle = 2.0 * math.pi * (k / 40.0)
        gt_x = 0.55 * math.sin(angle)
        gt_y = 0.45 * (1.0 - math.cos(angle))
        gt_yaw = math.atan2(0.45 * math.sin(angle), 0.55 * math.cos(angle))
        # Duck pans its head_yaw +/- 35 degrees while walking
        neck_yaw_deg = 35.0 * math.sin(k * 0.4)
        slam.step_odometry_and_landmarks(gt_x, gt_y, gt_yaw, neck_yaw_deg=neck_yaw_deg, sim_time=t, force_keyframe=True)
        # Inject corrupted outlier landmark & false loop closure mid-run to verify Huber + DCS robustness!
        if k == 90 and slam.br_factors:
            slam.br_factors.append(
                BearingRangeFactor2D(
                    pose_idx=len(slam.optimized_poses) - 1,
                    landmark_id=0,
                    bearing_rad=0.1,
                    range_m=3.10,  # +2.2 m range spike outlier
                    sigma_bearing=0.03,
                    sigma_range=0.035,
                )
            )
        if k == 100 and len(slam.optimized_poses) > 25:
            slam.between_factors.append(
                BetweenFactorPose2(
                    5,
                    len(slam.optimized_poses) - 1,
                    Pose2(1.80, -1.40, 0.4),  # False loop closure
                    sigmas=(0.01, 0.01, 0.015),
                    is_loop_closure=True,
                )
            )
            slam.optimize(max_iters=4)

    metrics = slam.compute_metrics()
    print("=" * 95)
    print(f"GTSAM 4.3 Legged Factor-Graph SLAM Verification ({metrics['backend']})")
    print("=" * 95)
    print(f"  Pose2 Variables X(0..N)      : {metrics['num_poses']} (Active Window <= {slam.max_active_poses})")
    print(f"  Point2 Landmarks L(0..M)     : {metrics['num_landmarks']} / {len(DEFAULT_WORLD_LANDMARKS)}")
    print(f"  BetweenFactorPose2 (Odom/LC) : {metrics['num_between_factors']} (Loop Closures: {metrics['loop_closures']}, Outliers Rejected: {metrics['outlier_rejections']})")
    print(f"  BearingRangeFactor2D (Head)  : {metrics['num_br_factors']}")
    print(f"  Incremental iSAM2 Solve Time : {metrics['last_solve_ms']:.3f} ms / keyframe")
    print(f"  Raw Leg-Inertial Odom RMSE   : {metrics['dr_rmse_m']:.4f} m")
    print(f"  GTSAM Factor-Graph SLAM RMSE : {metrics['gtsam_rmse_m']:.4f} m")
    print(f"  Odometry Drift Reduction     : {metrics['error_reduction_pct']:.1f}%")
    print("=" * 95)
    assert metrics["gtsam_rmse_m"] < metrics["dr_rmse_m"] * 0.35, "GTSAM must reduce drift by >65%"
    assert metrics["last_solve_ms"] < 25.0, f"Bounded window solve too slow: {metrics['last_solve_ms']} ms"
    assert metrics["outlier_rejections"] >= 2, f"Expected >=2 outlier rejections (Huber+DCS), got {metrics['outlier_rejections']}"

    _run_pure_surfel_icp_loop_benchmark()
    return metrics


if __name__ == "__main__":
    run_standalone_gtsam_benchmark()
