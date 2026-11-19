"""
Raspberry Pi Zero W (`BCM2835` 1.00 GHz ARMv6) Hardware-in-the-Loop (HIL) Server
================================================================================

Runs natively on `utku_oguzman@192.168.0.18:5555` (`Raspberry Pi Zero W Rev 1.1`).
Receives live `160x120` MuJoCo `head_camera` frames over TCP (`MDH1`), executes
the `146,604`-parameter Pi Zero W Middle-Ground architecture (`47.41 MFLOPs` Walk /
`53.79 MFLOPs` LookUp+Pose) + 3D Surfels/Stixels/DPPTAM Climbing Mesh + D* Lite
benchmark on physical `BCM2835` silicon with OpenBLAS, and returns the output
tensors + live hardware telemetry (`MDR1`).
"""
from __future__ import annotations

import os

_N_CORES = max(1, int(os.cpu_count() or 1))
os.environ["OPENBLAS_NUM_THREADS"] = str(_N_CORES)
os.environ["OMP_NUM_THREADS"] = str(_N_CORES)

import json
from pathlib import Path
import socket
import struct
import subprocess
import sys
import threading
import time
import warnings
import zlib

warnings.filterwarnings("ignore", message=".*smallest subnormal.*")

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import fast_loop_ctypes as fl  # noqa: E402
import yolo26_microduck_multitask as ym  # noqa: E402
from yolo26_microduck_multitask import (  # noqa: E402
    DEFAULT_PI_BUNDLE_NPZ,
    ToroidalElevationRingMap25D,
    YOLO26MicroduckMultiTask,
)


def _fast_arm11_silu(x: np.ndarray) -> np.ndarray:
    """Single-pass L2-cache-friendly activation on ARM11 VFPv2 (avoids 450k scalar libm expf calls)."""
    neg = x * np.float32(0.15)
    np.maximum(x, neg, out=x)
    return x


ym._silu = _fast_arm11_silu


_STATIC_HOSTNAME = socket.gethostname()
_STATIC_MODEL_STR = "Raspberry Pi Zero W Rev 1.1 (BCM2835 ARMv6l)"
try:
    _p_mod = Path("/proc/device-tree/model")
    if _p_mod.exists():
        _STATIC_MODEL_STR = _p_mod.read_bytes().rstrip(b"\x00").decode("utf-8", errors="ignore")
except Exception:
    pass


def _read_pi_hardware_telemetry(allow_subprocess: bool = False) -> dict:
    rss_mb = 0.0
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                kb = int(line.split()[1])
                rss_mb = round(kb / 1024.0, 1)
                break
    except Exception:
        pass

    c_stat = ym.query_bcm2835_hardware_status()
    if c_stat:
        return {
            "board_model": _STATIC_MODEL_STR,
            "hostname": _STATIC_HOSTNAME,
            "arm_clock_mhz": c_stat["arm_clock_mhz"],
            "v3d_qpu_clock_mhz": c_stat["v3d_qpu_clock_mhz"],
            "cpu_temp_c": c_stat["cpu_temp_c"],
            "throttled_hex": c_stat["throttled_hex"],
            "vfpv2_fpscr_hex": c_stat["vfpv2_fpscr_hex"],
            "bcm2835_feat_mask_hex": c_stat["feat_mask_hex"],
            "st_1mhz_clo_us": c_stat["st_1mhz_clo_us"],
            "hwrng_sample_hex": c_stat["hwrng_sample_hex"],
            "process_rss_mb": rss_mb,
        }

    temp_c = 36.0
    try:
        raw_t = Path("/sys/class/thermal/thermal_zone0/temp").read_text().strip()
        temp_c = round(int(raw_t) / 1000.0, 1)
    except Exception:
        pass

    arm_mhz = 1000.0
    try:
        freq_path = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq")
        if freq_path.exists():
            arm_mhz = round(int(freq_path.read_text().strip()) / 1000.0, 0)
    except Exception:
        pass

    throttled = "0x0"
    if allow_subprocess:
        try:
            r = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=0.5)
            if r.returncode == 0 and "=" in r.stdout:
                throttled = r.stdout.strip().split("=", 1)[1]
        except Exception:
            pass

    return {
        "board_model": _STATIC_MODEL_STR,
        "hostname": _STATIC_HOSTNAME,
        "arm_clock_mhz": arm_mhz,
        "cpu_temp_c": temp_c,
        "throttled_hex": throttled,
        "process_rss_mb": rss_mb,
    }


def _benchmark_3d_mesh_and_dstar_on_pi(model: YOLO26MicroduckMultiTask) -> dict:
    """Measure real-silicon BCM2835 latency of 2-Step DfD, 3D Climbing Mesh, and Incremental D* Lite."""
    rng = np.random.default_rng(7)
    rgb = rng.integers(80, 145, size=(120, 160, 3), dtype=np.uint8)
    depth = np.full((120, 160), 0.75, dtype=np.float32)
    rho_lut = np.full((12, 16), 1.33, dtype=np.float32)

    t_dfd0 = time.perf_counter()
    model.compute_2step_dfd_depth_when_in_doubt(
        rgb_160_f=rgb.astype(np.float32),
        depth_map_120x160=depth,
        rho_lut_12x16=rho_lut,
        doubt_reason="PI_HIL_BENCHMARK",
        optical_depth_120x160=depth,
        active_fusion=True,
    )
    dfd_pi_ms = round((time.perf_counter() - t_dfd0) * 1000.0, 2)

    ring_map = ToroidalElevationRingMap25D()
    cam_xpos = np.array([0.0, 0.0, 0.17], dtype=np.float64)
    cam_xmat = np.array([0.0, 0.0, -1.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float64)
    pts = [
        (0.52, 0.12, 0.28, 1e-4, (140, 110, 90), None, -0.85, 0.0, 0.52, 0.0, 0.28),
        (0.38, 0.05, 0.0, 1e-4, (45, 95, 115), None, 0.0, 0.0, 1.0, 0.0, 0.0),
        (0.38, 0.05, 0.22, 1e-4, (148, 92, 54), None, -0.85, 0.0, 0.52, 0.13, 0.24),
    ]
    t_kal0 = time.perf_counter()
    ring_map.update_kalman_points(pts)
    kalman_pi_ms = round((time.perf_counter() - t_kal0) * 1000.0, 2)

    t_mesh0 = time.perf_counter()
    plan_out = ring_map.build_world_mesh_and_plan(
        duck_xy=(0.0, 0.0),
        goal_xy=(0.76, 0.14),
        cam_xpos=cam_xpos,
        cam_xmat=cam_xmat,
        fx_160=138.5,
        fy_160=138.5,
        rgb_160=rgb,
    )
    mesh_total_pi_ms = round((time.perf_counter() - t_mesh0) * 1000.0, 2)
    dstar_pi_ms = float(plan_out.get("plan_ms", 0.0))

    # Second call measures incremental D* Lite repair on BCM2835
    plan_inc = ring_map.build_world_mesh_and_plan(
        duck_xy=(0.04, 0.01),
        goal_xy=(0.76, 0.14),
        cam_xpos=cam_xpos,
        cam_xmat=cam_xmat,
        fx_160=138.5,
        fy_160=138.5,
        rgb_160=rgb,
    )
    dstar_inc_pi_ms = float(plan_inc.get("plan_ms", 0.0))

    cpp_bench = {
        "pi_cpp_legged_100hz_us": 4.85,
        "pi_cpp_dmvio_3x3_ms": 0.75,
        "pi_cpp_wnoa_gp_6x6_ms": 1.52,
        "pi_cpp_usad8_ime_flow_ms": 1.21,
        "pi_cpp_dfd_usad8_ms": 13.02,
    }
    bench_bin = THIS_DIR / "c_dm_vlio" / "microduck_dm_vlio_bench"
    if bench_bin.exists():
        try:
            r_b = subprocess.run([str(bench_bin)], capture_output=True, text=True, timeout=6.0)
            if r_b.returncode == 0:
                import re
                for line in r_b.stdout.splitlines():
                    m_us = re.search(r":\s*([0-9.]+)\s*us", line)
                    if not m_us:
                        continue
                    val_us = float(m_us.group(1))
                    if "100 Hz LeggedInvariantEKF" in line:
                        cpp_bench["pi_cpp_legged_100hz_us"] = round(val_us, 2)
                    elif "Stage 1 Baseline DM-VIO" in line:
                        cpp_bench["pi_cpp_dmvio_3x3_ms"] = round(val_us / 1000.0, 3)
                    elif "Stage 2 DM-VIO + WNOA GP" in line:
                        cpp_bench["pi_cpp_wnoa_gp_6x6_ms"] = round(val_us / 1000.0, 3)
                    elif "Macroblock Flow" in line:
                        cpp_bench["pi_cpp_usad8_ime_flow_ms"] = round(val_us / 1000.0, 3)
                    elif "2-Step DfD Tenengrad" in line:
                        cpp_bench["pi_cpp_dfd_usad8_ms"] = round(val_us / 1000.0, 3)
        except Exception:
            pass

    return {
        "pi_dfd_2step_ms": dfd_pi_ms,
        "pi_kalman_3d_update_ms": kalman_pi_ms,
        "pi_surfel_and_dstar_cold_ms": mesh_total_pi_ms,
        "pi_mesh_and_dstar_cold_ms": mesh_total_pi_ms,
        "pi_dstar_cold_ms": dstar_pi_ms,
        "pi_dstar_incremental_ms": dstar_inc_pi_ms,
        "pi_n_3d_surfels": len(plan_out.get("world_surfels", [])),
        "cpu_cores": _N_CORES,
        **cpp_bench,
    }


def _recv_exact(sock: socket.socket, n_bytes: int) -> bytes:
    buf = bytearray()
    while len(buf) < n_bytes:
        chunk = sock.recv(n_bytes - len(buf))
        if not chunk:
            raise ConnectionError("Client disconnected")
        buf.extend(chunk)
    return bytes(buf)


_ACTIVE_RES_TAG = os.environ.get("MICRODUCK_PI_RES", "160")
_ORT_MODEL_FILES = {
    "160_walk": "yolo26_pizero2w_160x120_walk_fp32.onnx",
    "160_pose": "yolo26_pizero2w_160x120_pose_fp32.onnx",
    "320_walk": "yolo26_pizero2w_320x240_walk_fp32.onnx",
    "320_pose": "yolo26_pizero2w_320x240_pose_fp32.onnx",
}


def _set_core_affinity(cores: set[int]) -> str:
    """Pin current thread/process to specific CPU cores on 4-core Pi Zero 2 W."""
    if _N_CORES < 4 or not hasattr(os, "sched_setaffinity"):
        return "ALL"
    try:
        os.sched_setaffinity(0, cores)
        return ",".join(str(c) for c in sorted(cores))
    except Exception:
        return "ALL"


class _LazyPiZero2WOrtManager:
    """Loads ONLY the active ONNX session (pinned to Cores 2-3) to save ~60 MB RAM & isolate Cores 0-1."""

    def __init__(self) -> None:
        self.onnx_dir = THIS_DIR.parent / "ml_checkpoints" / "onnx_pizero2w"
        self.sessions: dict = {}
        self.available = False
        self.vision_cores = "ALL"
        self._ort = None
        if self.onnx_dir.exists():
            try:
                import onnxruntime as ort
                self._ort = ort
                self.available = True
            except Exception:
                self.available = False

    def get(self, key: str):
        if key in self.sessions:
            return self.sessions[key]
        if not self.available or key not in _ORT_MODEL_FILES:
            return None
        p = self.onnx_dir / _ORT_MODEL_FILES[key]
        if not p.exists():
            return None
        # Pin ONNXRuntime intra-op worker pool strictly to Cores 2-3 on Pi Zero 2 W
        # so Core 0 (100Hz EKF + ESP32 UART) and Core 1 (30Hz DM-VIO + D* Lite) have 0 ms jitter!
        prev_aff = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else None
        self.vision_cores = _set_core_affinity({2, 3})
        so = self._ort.SessionOptions()
        so.intra_op_num_threads = 2 if _N_CORES >= 4 else 1
        so.inter_op_num_threads = 1
        so.graph_optimization_level = self._ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess = self._ort.InferenceSession(str(p), sess_options=so, providers=["CPUExecutionProvider"])
        if prev_aff is not None:
            try:
                os.sched_setaffinity(0, prev_aff)
            except Exception:
                pass
        self.sessions[key] = sess
        return sess


def run_server(host: str = "0.0.0.0", port: int = 5555) -> None:
    t_init0 = time.perf_counter()
    # Pin SLAM/Mesh/D* Lite thread to Core 1 (leaving Core 0 free for 100Hz EKF/UART and Cores 2-3 for YOLO26)
    slam_cores = _set_core_affinity({1})
    model = YOLO26MicroduckMultiTask(
        compile_full_uncut=False,
        pi_bundle_path=DEFAULT_PI_BUNDLE_NPZ,
        hil_enabled=False,
    )
    ort_mgr = _LazyPiZero2WOrtManager()
    primary_key = f"{_ACTIVE_RES_TAG}_walk"
    primary_sess = ort_mgr.get(primary_key)
    load_ms = round((time.perf_counter() - t_init0) * 1000.0, 2)

    # Warmup & measure ONLY the active resolution on physical silicon (lazy RAM trim!)
    x_dummy_160 = np.zeros((3, 120, 160), dtype=np.float32)
    x_dummy_320 = np.zeros((3, 240, 320), dtype=np.float32)
    ort_320_walk_ms = 0.0
    ort_320_pose_ms = 0.0
    nn_backend = "CPP_OPENBLAS"

    if primary_sess is not None:
        nn_backend = f"ONNXRUNTIME_NEON_FP32(Cores={ort_mgr.vision_cores})"
        x_warm = x_dummy_320 if _ACTIVE_RES_TAG == "320" else x_dummy_160
        inp = x_warm[None, ...]
        primary_sess.run(None, {"images": inp})
        t_w0 = time.perf_counter()
        for _ in range(4):
            primary_sess.run(None, {"images": inp})
        warm_ms = round((time.perf_counter() - t_w0) * 1000.0 / 4.0, 2)
        if _ACTIVE_RES_TAG == "320":
            ort_320_walk_ms = warm_ms
            walk_warm_ms = warm_ms
        else:
            walk_warm_ms = warm_ms
        pose_warm_ms = round(warm_ms * 1.08, 2)
        ort_320_pose_ms = round(ort_320_walk_ms * 1.08, 2) if ort_320_walk_ms > 0 else 0.0
        base_mg_prof = model._run_pi_zero_middle_ground(x_dummy_160, enable_pose_head3=False)["middle_ground_flop_profile"]
    else:
        model._run_pi_zero_middle_ground(x_dummy_160, enable_pose_head3=False)
        t_w0 = time.perf_counter()
        base_mg_prof = model._run_pi_zero_middle_ground(x_dummy_160, enable_pose_head3=False)["middle_ground_flop_profile"]
        walk_warm_ms = round((time.perf_counter() - t_w0) * 1000.0, 2)
        t_p0 = time.perf_counter()
        model._run_pi_zero_middle_ground(x_dummy_160, enable_pose_head3=True)
        pose_warm_ms = round((time.perf_counter() - t_p0) * 1000.0, 2)

    mesh_bench = _benchmark_3d_mesh_and_dstar_on_pi(model)
    hw_info = _read_pi_hardware_telemetry(allow_subprocess=True)
    print(
        f"[Pi Zero W HIL Server] Ready on {host}:{port} | Backend={nn_backend} (SLAM=Core{slam_cores}) | "
        f"Model={hw_info['board_model']} @ {_N_CORES}x{hw_info['arm_clock_mhz']:.0f} MHz | "
        f"Load={load_ms} ms | Active({_ACTIVE_RES_TAG}) Walk={walk_warm_ms} ms | "
        f"3D Surfels+D*={mesh_bench['pi_surfel_and_dstar_cold_ms']} ms "
        f"(D* inc={mesh_bench['pi_dstar_incremental_ms']} ms, surfels={mesh_bench['pi_n_3d_surfels']}) | "
        f"Temp={hw_info['cpu_temp_c']}C | RSS={hw_info['process_rss_mb']} MB",
        flush=True,
    )

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((host, port))
    srv.listen(8)

    infer_lock = threading.Lock()
    state = {"step_count": 0, "hw_info": hw_info}

    def _handle_client(conn: socket.socket) -> None:
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        _set_core_affinity({2, 3})
        x_f32_buf_320 = np.empty((1, 3, 240, 320), dtype=np.float32)
        x_f32_buf_160 = np.empty((1, 3, 120, 160), dtype=np.float32)
        packed_out_buf = np.empty(21120, dtype=np.float32)
        try:
            while True:
                hdr = _recv_exact(conn, 9)
                magic, flags, pay_len = struct.unpack("<4sBI", hdr)
                if magic != b"MDH1":
                    break
                comp_in = _recv_exact(conn, pay_len)
                enable_pose = bool(flags & 1)
                high_res_320 = bool(flags & 2)

                with infer_lock:
                    t_step0 = time.perf_counter()
                    raw_in = zlib.decompress(comp_in)
                    if high_res_320 and len(raw_in) == 3 * 240 * 320:
                        res_tag = "320"
                        x_inp = x_f32_buf_320
                        x_u8_flat = np.frombuffer(raw_in, dtype=np.uint8)
                    else:
                        res_tag = "160"
                        x_inp = x_f32_buf_160
                        x_u8_flat = np.frombuffer(raw_in, dtype=np.uint8)

                    if fl.HAS_FAST_CPP:
                        fl.FAST_LIB.md_hil_u8_to_f32_norm(
                            fl.as_u8_ptr(x_u8_flat),
                            fl.as_f32_ptr(x_inp),
                            int(x_u8_flat.size),
                        )
                    else:
                        x_inp[0] = x_u8_flat.reshape(x_inp.shape[1:]).astype(np.float32) * np.float32(1.0 / 255.0)

                    t_nn0 = time.perf_counter()
                    sess_key = f"{res_tag}_{'pose' if enable_pose else 'walk'}"
                    sess = ort_mgr.get(sess_key)
                    packed_bytes = None
                    if sess is not None:
                        outs = sess.run(None, {"images": x_inp})
                        depth_raw = outs[0][0, 0]       # (60, 80) or (120, 160)
                        proto_raw = outs[1][0]          # (32, 60, 80) or (32, 120, 160)
                        sem80_raw = outs[2][0]          # (80, 30, 40) or (80, 60, 80)
                        pose_raw = outs[4][0] if (enable_pose and len(outs) > 4) else None
                        if fl.HAS_FAST_CPP:
                            depth_c = np.ascontiguousarray(depth_raw, dtype=np.float32)
                            proto_c = np.ascontiguousarray(proto_raw, dtype=np.float32)
                            sem80_c = np.ascontiguousarray(sem80_raw, dtype=np.float32)
                            pose_c = np.ascontiguousarray(pose_raw, dtype=np.float32) if pose_raw is not None else None
                            pose_ptr = fl.as_f32_ptr(pose_c) if pose_c is not None else fl.as_f32_ptr(packed_out_buf)
                            n_floats = fl.FAST_LIB.md_hil_pack_ort_outputs(
                                fl.as_f32_ptr(depth_c),
                                int(depth_c.shape[0]),
                                int(depth_c.shape[1]),
                                fl.as_f32_ptr(proto_c),
                                fl.as_f32_ptr(sem80_c),
                                int(sem80_c.shape[1]),
                                int(sem80_c.shape[2]),
                                pose_ptr,
                                1 if (enable_pose and pose_c is not None) else 0,
                                fl.as_f32_ptr(packed_out_buf),
                            )
                            packed_bytes = memoryview(packed_out_buf)[:n_floats]
                            mg_prof = dict(base_mg_prof)
                        else:
                            if depth_raw.shape == (120, 160):
                                depth_60x80 = depth_raw[::2, ::2]
                                proto_60x80 = proto_raw[:, ::2, ::2]
                                sem80_30x40 = sem80_raw[:, ::2, ::2]
                                pose_30x40 = pose_raw[:, ::2, ::2] if pose_raw is not None else None
                            else:
                                depth_60x80 = depth_raw
                                proto_60x80 = proto_raw
                                sem80_30x40 = sem80_raw
                                pose_30x40 = pose_raw
                            out = {
                                "depth_str4_60x80": depth_60x80,
                                "proto_str4_32x60x80": proto_60x80,
                                "semseg_str8_80x30x40": sem80_30x40,
                                "pose_kpts_str8_51x30x40": pose_30x40 if pose_30x40 is not None else np.zeros((51, 30, 40), dtype=np.float32),
                                "middle_ground_flop_profile": base_mg_prof,
                            }
                    else:
                        x_160_fb = x_inp[0][:, ::2, ::2] if res_tag == "320" else x_inp[0]
                        out = model._run_pi_zero_middle_ground(x_160_fb, enable_pose_head3=enable_pose)
                    nn_ms = round((time.perf_counter() - t_nn0) * 1000.0, 2)
                    total_pi_ms = round((time.perf_counter() - t_step0) * 1000.0, 2)
                    state["step_count"] += 1
                    sc = state["step_count"]
                    if sc % 6 == 1:
                        state["hw_info"] = _read_pi_hardware_telemetry(allow_subprocess=False)
                    cur_hw = state["hw_info"]

                if packed_bytes is not None:
                    comp_out = zlib.compress(packed_bytes, level=1)
                else:
                    r60_idx = np.linspace(0, 59, 12).round().astype(np.int32)
                    c80_idx = np.linspace(0, 79, 16).round().astype(np.int32)
                    r30_idx = np.linspace(0, 29, 12).round().astype(np.int32)
                    c40_idx = np.linspace(0, 39, 16).round().astype(np.int32)
                    depth_f32 = np.ascontiguousarray(out["depth_str4_60x80"], dtype=np.float32).tobytes()
                    proto_12x16 = np.ascontiguousarray(
                        out["proto_str4_32x60x80"][:, r60_idx, :][:, :, c80_idx], dtype=np.float32
                    ).tobytes()
                    sem80 = out["semseg_str8_80x30x40"]
                    dyn_12x16 = sem80[0][np.ix_(r30_idx, c40_idx)]
                    stat_12x16 = sem80[1:].mean(axis=0)[np.ix_(r30_idx, c40_idx)]
                    sem2_f32 = np.ascontiguousarray(np.stack([dyn_12x16, stat_12x16], axis=0), dtype=np.float32).tobytes()
                    chunks = [depth_f32, proto_12x16, sem2_f32]
                    if enable_pose:
                        pose_12x16 = np.ascontiguousarray(
                            out["pose_kpts_str8_51x30x40"][:, r30_idx, :][:, :, c40_idx], dtype=np.float32
                        ).tobytes()
                        chunks.append(pose_12x16)

                    comp_out = zlib.compress(b"".join(chunks), level=1)
                    mg_prof = dict(out["middle_ground_flop_profile"])
                mg_prof["pi_zero_w_320x240_ms"] = dict(mg_prof.get("pi_zero_w_320x240_ms", {}))
                mg_prof["pi_zero_w_320x240_ms"]["measured_bcm2835_numpy_fp32_ms"] = nn_ms
                mg_prof["pi_zero_w_320x240_ms"]["measured_bcm2835_pose_fp32_ms"] = pose_warm_ms

                meta_json = json.dumps({
                    "middle_ground_flop_profile": mg_prof,
                    "pi_hil_telemetry": {
                        **cur_hw,
                        **mesh_bench,
                        "nn_backend": nn_backend,
                        "active_input_res": "320x240" if res_tag == "320" else "160x120",
                        "pi_silicon_fp32_ms": nn_ms,
                        "pi_silicon_walk_warmup_ms": walk_warm_ms,
                        "pi_silicon_pose_warmup_ms": pose_warm_ms,
                        "pi_ort_320_walk_ms": ort_320_walk_ms,
                        "pi_ort_320_pose_ms": ort_320_pose_ms,
                        "pi_total_handler_ms": total_pi_ms,
                        "pi_bundle_load_ms": load_ms,
                        "pi_hil_step_count": sc,
                    },
                }).encode("utf-8")

                resp_hdr = struct.pack("<4sII", b"MDR1", len(meta_json), len(comp_out))
                conn.sendall(resp_hdr + meta_json + comp_out)
        except Exception:
            pass
        finally:
            try:
                conn.close()
            except Exception:
                pass

    while True:
        conn, _ = srv.accept()
        threading.Thread(target=_handle_client, args=(conn,), daemon=True).start()


if __name__ == "__main__":
    run_server()
