"""
Shared `ctypes` binding wrapper for `microduck_fast_loop.dll` / `libmicroduck_fast_loop.so`.

Loads the compiled native C++17 engine once per process and exposes zero-copy
NumPy-backed bindings for:
  1. Pi Zero HIL server ONNX pre/post tensor packing (`hil_u8_to_f32_norm`, `hil_pack_ort_outputs`)
  2. Thin-lens optical DfD & VC4 macroblock flow (`render_thin_lens_focus_rgb`, `dfd_tenengrad_and_median_12x16`, `compute_vc4_flow_12x16`)
  3. YOLO26 Head 1/2 postproc, Ankle-Tag scan & FLaME SLIC-Depth Surfel Unprojection (`head12_postproc_120x160`, `scan_ankle_tag_120x160`, `fuse_flame_and_unproject`)
  4. True 3D Dense Surfel Mapping (`HKUST-Aerial-Robotics/DenseSurfelMapping`, Zero Triangles) & Transient C-Space Incremental D* Lite (`surfel_*`)
  5. GTSAM Sliding-Window SE(2)+Point2 solver & 100 Hz Legged Invariant EKF (`foot_fk_3d`, `legged_ekf_step`, `gtsam_optimize_sliding_window`)
  6. DM-VIO vs WNOA GP-SE(3) keyframe solver & patch evaluator (`select_high_grad_patches_120x160`, `solve_dmvio_vs_gp_kf`, `eval_vio_patches_48`)
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Optional

import numpy as np

_C_DIR = Path(__file__).resolve().parent / "c_dm_vlio"
_LIB_CANDIDATES = (
    (_C_DIR / "microduck_fast_loop.dll",) if os.name == "nt" else (_C_DIR / "libmicroduck_fast_loop.so",)
)

_U8_P = ctypes.POINTER(ctypes.c_uint8)
_I32_P = ctypes.POINTER(ctypes.c_int32)
_CINT_P = ctypes.POINTER(ctypes.c_int)
_F32_P = ctypes.POINTER(ctypes.c_float)
_F64_P = ctypes.POINTER(ctypes.c_double)


def _load_fast_loop_lib() -> Optional[ctypes.CDLL]:
    for cand in _LIB_CANDIDATES:
        if cand.is_file():
            try:
                lib = ctypes.CDLL(str(cand))

                lib.md_hil_u8_to_f32_norm.argtypes = [_U8_P, _F32_P, ctypes.c_int]
                lib.md_hil_u8_to_f32_norm.restype = None

                lib.md_hil_pack_ort_outputs.argtypes = [
                    _F32_P, ctypes.c_int, ctypes.c_int,
                    _F32_P, _F32_P, ctypes.c_int, ctypes.c_int,
                    _F32_P, ctypes.c_int, _F32_P,
                ]
                lib.md_hil_pack_ort_outputs.restype = ctypes.c_int

                lib.md_render_thin_lens_focus_rgb.argtypes = [
                    _U8_P, ctypes.c_int, ctypes.c_int,
                    _F32_P, ctypes.c_float,
                    _U8_P, _F32_P, _F32_P,
                ]
                lib.md_render_thin_lens_focus_rgb.restype = ctypes.c_float

                lib.md_dfd_tenengrad_and_median_12x16.argtypes = [
                    _F32_P, _F32_P, _F32_P, _F32_P,
                    _F32_P, _F32_P, _F32_P, _F32_P, _F32_P,
                ]
                lib.md_dfd_tenengrad_and_median_12x16.restype = None

                lib.md_compute_vc4_flow_12x16.argtypes = [
                    _F32_P, _F32_P,
                    ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
                    _F32_P, _F32_P, _F32_P, _F32_P,
                ]
                lib.md_compute_vc4_flow_12x16.restype = ctypes.c_int

                lib.md_head12_postproc_120x160.argtypes = [
                    _U8_P,
                    ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
                    _F32_P, _F32_P, _F32_P, _F32_P, _F32_P,
                    _F32_P, ctypes.c_int,
                    _U8_P, _F32_P, _F32_P, _F32_P, _U8_P, _U8_P,
                    _F32_P, _CINT_P,
                ]
                lib.md_head12_postproc_120x160.restype = None

                lib.md_scan_ankle_tag_120x160.argtypes = [_U8_P, ctypes.c_int, ctypes.c_int, _CINT_P, _F32_P]
                lib.md_scan_ankle_tag_120x160.restype = ctypes.c_int

                lib.md_fuse_flame_and_unproject.argtypes = [
                    ctypes.c_int, _F32_P,
                    ctypes.c_int, _F32_P,
                    ctypes.c_float, _U8_P,
                    _F32_P, _U8_P, _F32_P, _F32_P, _F32_P,
                    _F64_P, _F64_P, ctypes.c_double, ctypes.c_double, ctypes.c_double,
                    ctypes.c_int, _F32_P, _U8_P,
                    ctypes.c_int, ctypes.c_int,
                    _F32_P, _U8_P, _F32_P, _F32_P, _F32_P, _F32_P, _CINT_P,
                ]
                lib.md_fuse_flame_and_unproject.restype = None

                # True 3D Dense Surfel Mapping (HKUST DenseSurfelMapping, Zero Triangles)
                lib.md_surfel_create.argtypes = [ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_float]
                lib.md_surfel_create.restype = ctypes.c_void_p

                lib.md_surfel_destroy.argtypes = [ctypes.c_void_p]
                lib.md_surfel_destroy.restype = None

                lib.md_surfel_maintain_local.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
                    ctypes.c_int, ctypes.c_float,
                    _F32_P, _CINT_P,
                ]
                lib.md_surfel_maintain_local.restype = ctypes.c_int

                lib.md_surfel_fuse_observations.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_int, ctypes.c_int, ctypes.c_int,
                    _F64_P, _F64_P, ctypes.c_double, ctypes.c_double,
                    ctypes.c_int, _F32_P, _U8_P,
                    ctypes.c_int, _F32_P, ctypes.c_int,
                ]
                lib.md_surfel_fuse_observations.restype = None

                lib.md_surfel_deform_poses.argtypes = [
                    ctypes.c_void_p, ctypes.c_int, _I32_P, _F32_P,
                ]
                lib.md_surfel_deform_poses.restype = ctypes.c_int

                lib.md_surfel_find_loop_candidates.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_int, ctypes.c_int, ctypes.c_float,
                    ctypes.c_int, _F32_P,
                    ctypes.c_int, _I32_P,
                ]
                lib.md_surfel_find_loop_candidates.restype = ctypes.c_int

                lib.md_surfel_icp_align_se2.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_int, ctypes.c_int,
                    ctypes.c_int, ctypes.c_int,
                    ctypes.c_int, _F32_P,
                    _F64_P, _F64_P,
                    ctypes.c_float, ctypes.c_int,
                    _F64_P, _F64_P, _F64_P,
                ]
                lib.md_surfel_icp_align_se2.restype = ctypes.c_int

                lib.md_surfel_icp_align_colored_se2.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_int, ctypes.c_int,
                    ctypes.c_int, ctypes.c_int,
                    ctypes.c_int, _F32_P, _U8_P,
                    _F64_P, _F64_P,
                    ctypes.c_float, ctypes.c_int,
                    ctypes.c_float, ctypes.c_float,
                    _F64_P, _F64_P, _F64_P,
                ]
                lib.md_surfel_icp_align_colored_se2.restype = ctypes.c_int

                lib.md_surfel_stamp_dynamic.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_int, _F32_P,
                    ctypes.c_int, _F32_P,
                ]
                lib.md_surfel_stamp_dynamic.restype = None

                lib.md_surfel_stamp_map3_bump.argtypes = [
                    ctypes.c_void_p, ctypes.c_float, ctypes.c_float, ctypes.c_float,
                ]
                lib.md_surfel_stamp_map3_bump.restype = None

                lib.md_surfel_pop_map3_unres.argtypes = [
                    ctypes.c_void_p, ctypes.c_float, ctypes.c_int, _F32_P, ctypes.c_int,
                ]
                lib.md_surfel_pop_map3_unres.restype = ctypes.c_int

                lib.md_surfel_query_local.argtypes = [
                    ctypes.c_void_p, ctypes.c_float, ctypes.c_float, ctypes.c_float, _F32_P,
                ]
                lib.md_surfel_query_local.restype = None

                lib.md_surfel_splat_and_plan.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
                    ctypes.c_float, ctypes.c_float,
                    _F64_P, _F64_P, ctypes.c_double, ctypes.c_double,
                    _CINT_P, _F32_P,
                ]
                lib.md_surfel_splat_and_plan.restype = None

                lib.md_surfel_get_plan_buffers.argtypes = [
                    ctypes.c_void_p,
                    _F32_P, _U8_P, _I32_P,
                    _F32_P, _I32_P,
                    _F32_P, _F32_P, _CINT_P,
                ]
                lib.md_surfel_get_plan_buffers.restype = None

                lib.md_surfel_get_export_counts_and_buffers.argtypes = [
                    ctypes.c_void_p,
                    _CINT_P,
                    _F32_P, _U8_P, _F32_P, _F32_P,
                ]
                lib.md_surfel_get_export_counts_and_buffers.restype = None

                lib.md_foot_fk_3d.argtypes = [ctypes.c_int, _F64_P, _F64_P]
                lib.md_foot_fk_3d.restype = None

                lib.md_legged_ekf_step.argtypes = [
                    ctypes.c_double,
                    _F64_P, _F64_P, _F64_P, _F64_P, _F64_P,
                    _F64_P, _F64_P, _F64_P, _F64_P, _F64_P, _F64_P, _F64_P,
                    _F64_P, _F64_P, _CINT_P, _CINT_P,
                    _F64_P, _F64_P, ctypes.c_int, ctypes.c_int,
                    _F64_P, _F64_P, _CINT_P,
                ]
                lib.md_legged_ekf_step.restype = None

                lib.md_gtsam_optimize_sliding_window.argtypes = [
                    ctypes.c_int, ctypes.c_int, _F64_P,
                    _F64_P, ctypes.c_int, _F64_P,
                    ctypes.c_int, _F64_P, _U8_P,
                    ctypes.c_int, _F64_P, _U8_P,
                    ctypes.c_int,
                ]
                lib.md_gtsam_optimize_sliding_window.restype = ctypes.c_int

                lib.md_select_high_grad_patches_120x160.argtypes = [
                    _F32_P, _F32_P, ctypes.c_int, ctypes.c_int, _F32_P,
                ]
                lib.md_select_high_grad_patches_120x160.restype = ctypes.c_int

                lib.md_solve_dmvio_vs_gp_kf.argtypes = [
                    _F32_P, _F32_P, ctypes.c_int, _F32_P,
                    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
                    ctypes.c_double, ctypes.c_double, ctypes.c_double,
                    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
                    ctypes.c_double, ctypes.c_double, _F64_P, ctypes.c_int,
                    ctypes.c_double, ctypes.c_double, _U8_P, ctypes.c_int, ctypes.c_int,
                    _F64_P, _F64_P, _F64_P, _F64_P, _F64_P,
                ]
                lib.md_solve_dmvio_vs_gp_kf.restype = None

                lib.md_eval_vio_patches_48.argtypes = [
                    _F32_P, _F32_P, ctypes.c_int, _F32_P,
                    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
                    ctypes.c_double, ctypes.c_double,
                    ctypes.c_double, ctypes.c_double, ctypes.c_double,
                    _F64_P, _F64_P, _F32_P,
                ]
                lib.md_eval_vio_patches_48.restype = None

                return lib
            except Exception:
                return None
    return None


FAST_LIB: Optional[ctypes.CDLL] = _load_fast_loop_lib()
HAS_FAST_CPP: bool = FAST_LIB is not None


def as_f32_ptr(arr: np.ndarray):
    return arr.ctypes.data_as(_F32_P)


def as_f64_ptr(arr: np.ndarray):
    return arr.ctypes.data_as(_F64_P)


def as_u8_ptr(arr: np.ndarray):
    return arr.ctypes.data_as(_U8_P)


def as_i32_ptr(arr: np.ndarray):
    return arr.ctypes.data_as(_I32_P)


def as_cint_ptr(arr: np.ndarray):
    return arr.ctypes.data_as(_CINT_P)
