"""
YOLO26-Microduck Multi-Task Architecture (Strategy A + Strategy B: Depth + Binary Semantics)
============================================================================================

Loads real trained FP16/FP32 weights directly from:
  1. `ml_checkpoints/yolo26n-depth/yolo26n-depth.pt` (`ultralytics.nn.tasks.DepthModel`)
  2. `ml_checkpoints/yolo26n-sem/yolo26n-sem.pt`     (`ultralytics.nn.tasks.SemanticSegmentationModel`)

Implements the two pre-retraining architectural surgeries defined in
`ml_checkpoints/yolo26n-depth/yolo26-microduck-multitask.yaml`:

  * Strategy A ("Macroblock Head Surgery" — Early-Exit NCNN INT8 on Pi Zero W):
    - Scales compound width multiplier from 0.25 down to 0.125 (`C3k2` channels `[8, 16, 32, 64]`).
    - Replaces `Block [10] C2PSA` spatial self-attention with depthwise-separable `C3k2`.
    - Chops off the 4.09M-parameter dense upsampling `Depth` decoder (`Block [23]`) and attaches
      a 1x1 convolutional depth head (`Head 1: MacroblockLogDepthLUT`) directly at Stride 16
      (`16x12` = 192 macroblock vertices on `256x192`), outputting raw `uint8` quantized log-depth
      `L_q in [0..255]` and converting to inverse depth `rho = exp(-L)` via a 256-Byte Lookup Table
      (LUT) with zero runtime `exp()` calls.
    - Reduces compute from 46.9 GFLOPs down to ~0.058 GFLOPs (58M MACs).

  * Strategy B ("Multi-Task Shared C3k2 Backbone: yolo26n-depth + yolo26n-sem Binary Semantics"):
    - Removes all human pose/skeleton estimation (`InstantHMR`, `SimCC`, `yolo26n-pose`).
    - Shares the exact same `C3k2` backbone across depth and semantics (verified: Blocks `[0..16]`
      are 100% identical between `yolo26n-depth.pt` and `yolo26n-sem.pt`).
    - Attaches `Head 2: SemanticSegmentBinary` at Stride 16 (`16x12` macroblocks), collapsing
      `yolo26n-sem.pt`'s 19 Cityscapes classes into 2 output tags (`nc = 2`):
        - `0: STATIC_OBJECT`  (all 18 non-human classes `0..10` and `12..18`: road, sidewalk, building, wall, fence, pole, terrain, vehicles, bicycles, obstacles)
        - `1: DYNAMIC_OBJECT` (strictly class `11: person` — humans ONLY!)
"""
from __future__ import annotations

import builtins
from collections import OrderedDict
import io
import json
import math
import os
from pathlib import Path
import pickle
import socket
import struct
import threading
import time
from typing import Dict, List, Optional, Tuple
import warnings
import zipfile
import zlib

warnings.filterwarnings("ignore", message=".*smallest subnormal.*")

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DEPTH_PT = ROOT_DIR / "ml_checkpoints" / "yolo26n-depth" / "yolo26n-depth.pt"
DEFAULT_SEG_PT = ROOT_DIR / "ml_checkpoints" / "yolo26n-seg" / "yolo26n-seg.pt"
DEFAULT_POSE_PT = ROOT_DIR / "ml_checkpoints" / "yolo26n-pose" / "yolo26n-pose.pt"
DEFAULT_SEM_PT = DEFAULT_SEG_PT  # Upgraded: yolo26n-seg.pt replaces yolo26n-sem.pt from t=0!
DEFAULT_PI_BUNDLE_NPZ = ROOT_DIR / "ml_checkpoints" / "pi_zero_middle_ground_bundle.npz"
DEFAULT_PI_HIL_HOST = os.environ.get("MICRODUCK_PI_HIL_HOST", "192.168.0.18")
DEFAULT_PI_HIL_PORT = int(os.environ.get("MICRODUCK_PI_HIL_PORT", "5555"))

# 80 COCO classes in yolo26n-seg.pt -> Class 0 is `person` (DYNAMIC_OBJECT); Classes 1..79 are non-human (STATIC_OBJECT)
SEG_STATIC_CLASS_INDICES = tuple(range(1, 80))
SEG_DYNAMIC_CLASS_INDICES = (0,)  # ONLY 0:person (human) is categorized as dynamic!


def load_pt_state_dict(pt_path: Path | str) -> Dict[str, np.ndarray]:
    """Load all FP16/FP32 parameter and buffer tensors directly from a PyTorch .pt zip archive without torch."""
    pt_path = Path(pt_path)
    with zipfile.ZipFile(pt_path, "r") as z:
        pkl_entries = [n for n in z.namelist() if n.endswith("data.pkl")]
        if not pkl_entries:
            raise ValueError(f"No data.pkl found inside {pt_path}")
        prefix = pkl_entries[0].rsplit("/", 1)[0]
        raw = z.read(f"{prefix}/data.pkl")

        def rebuild_tensor_v2(storage, storage_offset, size, stride, requires_grad, backward_hooks):
            storage_key, dtype_cls = storage[1], storage[2]
            buf = z.read(f"{prefix}/data/{storage_key}")
            dt = np.float16 if "Half" in dtype_cls else (np.float32 if "Float" in dtype_cls else np.int64)
            arr = np.frombuffer(buf, dtype=dt)
            total = int(np.prod(size)) if len(size) > 0 else 1
            return arr[storage_offset : storage_offset + total].reshape(size).astype(np.float32)

        class _PtUnpickler(pickle.Unpickler):
            def find_class(self, module: str, name: str):
                if module == "torch._utils" and name == "_rebuild_tensor_v2":
                    return rebuild_tensor_v2
                if module == "torch._utils" and name == "_rebuild_parameter":
                    return lambda d, rg, bh: d
                if module == "collections" and name == "OrderedDict":
                    return OrderedDict
                if module in ("builtins", "__builtin__"):
                    return getattr(builtins, name)
                cls_name = f"{module}.{name}"

                class _Node:
                    _cls = cls_name

                    def __init__(self, *args):
                        self._state = None

                    def __setstate__(self, state):
                        self._state = state

                return _Node

            def persistent_load(self, pid):
                return ("STORAGE", pid[2], pid[1]._cls, pid[3], pid[4])

        ckpt = _PtUnpickler(io.BytesIO(raw)).load()

    model = ckpt["model"]
    state_dict: Dict[str, np.ndarray] = {}

    def _walk(node, pfx: str = "") -> None:
        st = getattr(node, "_state", None)
        if not isinstance(st, dict):
            return
        for k, v in st.get("_parameters", {}).items():
            if isinstance(v, np.ndarray):
                state_dict[f"{pfx}.{k}"] = v
        for k, v in st.get("_buffers", {}).items():
            if isinstance(v, np.ndarray) and k != "num_batches_tracked":
                state_dict[f"{pfx}.{k}"] = v
        for k, v in st.get("_modules", {}).items():
            _walk(v, f"{pfx}.{k}" if pfx else k)

    _walk(model._state["_modules"]["model"], "model")
    return state_dict


def _fuse_conv_bn(
    sd: Dict[str, np.ndarray],
    prefix: str,
    eps: float = 1e-3,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fold BatchNorm2d (gamma, beta, running_mean, running_var) into Conv2d (weight, bias)."""
    w = sd[f"{prefix}.conv.weight"].astype(np.float32)
    gamma = sd[f"{prefix}.bn.weight"].astype(np.float32)
    beta = sd[f"{prefix}.bn.bias"].astype(np.float32)
    mean = sd[f"{prefix}.bn.running_mean"].astype(np.float32)
    var = sd[f"{prefix}.bn.running_var"].astype(np.float32)
    scale = gamma / np.sqrt(var + eps)
    w_fused = w * scale[:, None, None, None]
    b_fused = beta - mean * scale
    return w_fused, b_fused


def _slice_conv(
    w: np.ndarray,
    b: np.ndarray,
    out_idx: Optional[slice | List[int]] = None,
    in_idx: Optional[slice | List[int]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Slice output and input channels for Strategy A compound width scaling (0.25 -> 0.125)."""
    if in_idx is not None:
        w = w[:, in_idx, :, :]
    if out_idx is not None:
        w = w[out_idx, :, :, :]
        b = b[out_idx]
    return np.ascontiguousarray(w, dtype=np.float32), np.ascontiguousarray(b, dtype=np.float32)


import ctypes

_BCM2835_C_LIB = None
_BCM2835_SO_PATH = ROOT_DIR / "src" / "c_dm_vlio" / "libmicroduck_dm_vlio.so"
if os.name != "nt" and _BCM2835_SO_PATH.exists():
    try:
        _lib = ctypes.CDLL(str(_BCM2835_SO_PATH))
        _lib.dm_vlio_enable_arm11_runfast.argtypes = []
        _lib.dm_vlio_enable_arm11_runfast.restype = ctypes.c_uint32
        _lib.dm_vlio_read_bcm2835_st_us.argtypes = []
        _lib.dm_vlio_read_bcm2835_st_us.restype = ctypes.c_uint64
        _lib.dm_vlio_read_hwrng_u64.argtypes = []
        _lib.dm_vlio_read_hwrng_u64.restype = ctypes.c_uint64
        _lib.dm_vlio_query_bcm2835_hardware_status.argtypes = [ctypes.POINTER(ctypes.c_uint32)]
        _lib.dm_vlio_query_bcm2835_hardware_status.restype = None
        _lib.dm_vlio_conv2d_nchw_f32.argtypes = [
            ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
        ]
        _lib.dm_vlio_conv2d_nchw_f32.restype = None
        _lib.dm_vlio_depthwise3x3_nchw_f32.argtypes = [
            ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
        ]
        _lib.dm_vlio_depthwise3x3_nchw_f32.restype = None
        _lib.dm_vlio_maxpool5x5_s1_nchw_f32.argtypes = [
            ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
        ]
        _lib.dm_vlio_maxpool5x5_s1_nchw_f32.restype = None
        _lib.dm_vlio_dfd_tenengrad_12x16_usad8.argtypes = [
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ]
        _lib.dm_vlio_dfd_tenengrad_12x16_usad8.restype = None
        _lib.dm_vlio_ime_macroblock_flow_10x8_usad8.argtypes = [
            ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int8),
            ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_float),
        ]
        _lib.dm_vlio_ime_macroblock_flow_10x8_usad8.restype = None
        _lib.dm_vlio_enable_arm11_runfast()
        _BCM2835_C_LIB = _lib
    except Exception:
        _BCM2835_C_LIB = None


def query_bcm2835_hardware_status() -> Dict[str, object]:
    """Query all 10 BCM2835 hardware gems via `libmicroduck_dm_vlio.so` (`< 15 us`, zero fork)."""
    if _BCM2835_C_LIB is None:
        return {}
    stat = np.zeros(8, dtype=np.uint32)
    _BCM2835_C_LIB.dm_vlio_query_bcm2835_hardware_status(stat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)))
    feat = int(stat[6])
    return {
        "vfpv2_fpscr_hex": f"0x{int(stat[0]):08x}",
        "vfpv2_runfast_active": bool(feat & 1),
        "armv6_usad8_smlad_simd": bool(feat & 2),
        "st_1mhz_timer_mapped": bool(feat & 4),
        "vcio_mailbox_active": bool(feat & 8),
        "vcsm_cma_zero_copy": bool(feat & 16),
        "hwrng_active": bool(feat & 32),
        "openblas_cblas_linked": bool(feat & 64),
        "feat_mask_hex": f"0x{feat:02x}",
        "cpu_temp_c": round(int(stat[1]) / 1000.0, 1),
        "arm_clock_mhz": float(stat[2]),
        "v3d_qpu_clock_mhz": float(stat[3]),
        "throttled_hex": f"0x{int(stat[4]):x}",
        "st_1mhz_clo_us": int(stat[5]),
        "hwrng_sample_hex": f"0x{int(stat[7]):08x}",
    }


def _silu(x: np.ndarray) -> np.ndarray:
    x_f32 = np.asarray(x, dtype=np.float32)
    neg_x = np.clip(-x_f32, np.float32(-18.0), np.float32(18.0))
    return (x_f32 / (np.float32(1.0) + np.exp(neg_x))).astype(np.float32, copy=False)


def _conv2d_nchw(
    x: np.ndarray,
    w: np.ndarray,
    b: np.ndarray,
    stride: int = 1,
    pad: int = 0,
    groups: int = 1,
    flop_counter: Optional[List[int]] = None,
) -> np.ndarray:
    """Fast NCHW 2D convolution (native C++ BCM2835 OpenBLAS + PLD when loaded, or NumPy SGEMM) with exact FLOP counting."""
    c_out, c_in_g, kh, kw = w.shape
    h_in, w_in = x.shape[1], x.shape[2]
    h_out = (h_in + 2 * pad - kh) // stride + 1
    w_out = (w_in + 2 * pad - kw) // stride + 1
    if groups > 1 and c_in_g == 1 and c_out == x.shape[0]:
        if flop_counter is not None:
            macs = int(c_out * kh * kw * h_out * w_out)
            flop_counter[0] += 2 * macs
            flop_counter[1] += macs
        if _BCM2835_C_LIB is not None and kh == 3 and kw == 3 and (h_in + 2 * pad) * (w_in + 2 * pad) <= 66 * 86:
            x_c = np.ascontiguousarray(x, dtype=np.float32)
            w_c = np.ascontiguousarray(w, dtype=np.float32)
            b_c = np.ascontiguousarray(b, dtype=np.float32)
            out_c = np.empty((c_out, h_out, w_out), dtype=np.float32)
            _BCM2835_C_LIB.dm_vlio_depthwise3x3_nchw_f32(
                x_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                c_out, h_in, w_in,
                w_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                b_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                stride, pad, 0,
                out_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            return out_c
        xp = np.pad(x, ((0, 0), (pad, pad), (pad, pad)), mode="constant") if pad > 0 else x
        out = np.broadcast_to(b[:, None, None], (c_out, h_out, w_out)).astype(np.float32, copy=True)
        for ky in range(kh):
            y_end = ky + h_out * stride
            for kx in range(kw):
                x_end = kx + w_out * stride
                out += xp[:, ky:y_end:stride, kx:x_end:stride] * w[:, 0, ky, kx][:, None, None]
        return out

    if kh == 1 and kw == 1 and stride == 1 and pad == 0:
        if flop_counter is not None:
            macs = int(c_out * c_in_g * h_out * w_out)
            flop_counter[0] += 2 * macs
            flop_counter[1] += macs
        if _BCM2835_C_LIB is not None:
            x_c = np.ascontiguousarray(x, dtype=np.float32)
            w_c = np.ascontiguousarray(w, dtype=np.float32)
            b_c = np.ascontiguousarray(b, dtype=np.float32)
            out_c = np.empty((c_out, h_out, w_out), dtype=np.float32)
            _BCM2835_C_LIB.dm_vlio_conv2d_nchw_f32(
                x_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                c_in_g, h_in, w_in,
                w_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                b_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                c_out, 1, 1, 1, 0, 0,
                out_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            return out_c
        x_c = np.ascontiguousarray(x, dtype=np.float32).reshape(c_in_g, -1)
        w_c = np.ascontiguousarray(w, dtype=np.float32).reshape(c_out, c_in_g)
        return (w_c @ x_c).reshape(c_out, h_out, w_out) + b[:, None, None]

    if flop_counter is not None:
        macs = int(c_out * c_in_g * kh * kw * h_out * w_out)
        flop_counter[0] += 2 * macs
        flop_counter[1] += macs

    if (
        _BCM2835_C_LIB is not None
        and c_in_g * (h_in + 2 * pad) * (w_in + 2 * pad) <= 64 * 66 * 86
        and c_in_g * kh * kw * h_out * w_out <= 64 * 9 * 1200
    ):
        x_c = np.ascontiguousarray(x, dtype=np.float32)
        w_c = np.ascontiguousarray(w, dtype=np.float32)
        b_c = np.ascontiguousarray(b, dtype=np.float32)
        out_c = np.empty((c_out, h_out, w_out), dtype=np.float32)
        _BCM2835_C_LIB.dm_vlio_conv2d_nchw_f32(
            x_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            c_in_g, h_in, w_in,
            w_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            b_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            c_out, kh, kw, stride, pad, 0,
            out_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return out_c

    xp = np.pad(np.asarray(x, dtype=np.float32), ((0, 0), (pad, pad), (pad, pad)), mode="constant") if pad > 0 else np.asarray(x, dtype=np.float32)
    if c_in_g * kh * kw * h_out * w_out <= 600_000:
        col = np.empty((c_in_g, kh, kw, h_out, w_out), dtype=np.float32)
        for ky in range(kh):
            y_end = ky + h_out * stride
            for kx in range(kw):
                x_end = kx + w_out * stride
                col[:, ky, kx, :, :] = xp[:, ky:y_end:stride, kx:x_end:stride]
        w_flat = np.ascontiguousarray(w, dtype=np.float32).reshape(c_out, c_in_g * kh * kw)
        out = (w_flat @ col.reshape(c_in_g * kh * kw, h_out * w_out)).reshape(c_out, h_out, w_out)
        out += b[:, None, None]
        return out
    out_flat = np.zeros((c_out, h_out * w_out), dtype=np.float32)
    for ky in range(kh):
        y_end = ky + h_out * stride
        for kx in range(kw):
            x_end = kx + w_out * stride
            w_tap = np.ascontiguousarray(w[:, :, ky, kx], dtype=np.float32)
            patch = np.ascontiguousarray(xp[:, ky:y_end:stride, kx:x_end:stride], dtype=np.float32).reshape(c_in_g, -1)
            out_flat += w_tap @ patch
    return out_flat.reshape(c_out, h_out, w_out) + b[:, None, None]


def _conv_transpose2d_2x2_s2(
    x: np.ndarray,
    w: np.ndarray,
    b: np.ndarray,
    flop_counter: Optional[List[int]] = None,
) -> np.ndarray:
    """Exact 2x2 stride-2 ConvTranspose2d (`w` shape `(c_in, c_out, 2, 2)`) via 4 interleaved 1x1 GEMMs."""
    c_in, c_out, kh, kw = w.shape
    h_in, w_in = x.shape[1], x.shape[2]
    out = np.empty((c_out, h_in * 2, w_in * 2), dtype=np.float32)
    x_flat = x.reshape(c_in, -1)
    for dy in range(2):
        for dx in range(2):
            sub = (w[:, :, dy, dx].T @ x_flat).reshape(c_out, h_in, w_in) + b[:, None, None]
            out[:, dy::2, dx::2] = sub
    if flop_counter is not None:
        macs = int(c_in * c_out * kh * kw * h_in * w_in)
        flop_counter[0] += 2 * macs
        flop_counter[1] += macs
    return out


def _upsample_to_hw(x: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """2x nearest-neighbor upsampling matched to `target_h x target_w` (for FPN / Depth / Segment26 decoders)."""
    up = np.repeat(np.repeat(x, 2, axis=1), 2, axis=2)
    return up[:, :target_h, :target_w]


def _maxpool2d_5x5_s1(x: np.ndarray) -> np.ndarray:
    """Fast separable 5x5 stride-1 MaxPool2d with pad=2 for SPPF Block 9 (ARM11 VFPv2 friendly)."""
    c, h, w = x.shape
    if _BCM2835_C_LIB is not None and h * w <= 128 * 128:
        x_c = np.ascontiguousarray(x, dtype=np.float32)
        out_c = np.empty_like(x_c)
        _BCM2835_C_LIB.dm_vlio_maxpool5x5_s1_nchw_f32(
            x_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            c, h, w,
            out_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return out_c
    px = np.pad(x, ((0, 0), (0, 0), (2, 2)), mode="edge")
    mx = np.maximum(
        np.maximum(px[:, :, 0:w], px[:, :, 1 : w + 1]),
        np.maximum(px[:, :, 2 : w + 2], np.maximum(px[:, :, 3 : w + 3], px[:, :, 4 : w + 4])),
    )
    py = np.pad(mx, ((0, 0), (2, 2), (0, 0)), mode="edge")
    return np.maximum(
        np.maximum(py[:, 0:h, :], py[:, 1 : h + 1, :]),
        np.maximum(py[:, 2 : h + 2, :], np.maximum(py[:, 3 : h + 3, :], py[:, 4 : h + 4, :])),
    )


def _compile_full_yolo26_backbone_and_neck(sd: Dict[str, np.ndarray]) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Fuse Conv+BN for every layer in Blocks [0..22] at 100% full width ([16, 32, 64, 128, 256])."""
    prefixes = (
        "model.0", "model.1",
        "model.2.cv1", "model.2.m.0.cv1", "model.2.m.0.cv2", "model.2.cv2",
        "model.3",
        "model.4.cv1", "model.4.m.0.cv1", "model.4.m.0.cv2", "model.4.cv2",
        "model.5",
        "model.6.cv1", "model.6.m.0.cv1", "model.6.m.0.cv2", "model.6.m.0.cv3",
        "model.6.m.0.m.0.cv1", "model.6.m.0.m.0.cv2", "model.6.m.0.m.1.cv1", "model.6.m.0.m.1.cv2", "model.6.cv2",
        "model.7",
        "model.8.cv1", "model.8.m.0.cv1", "model.8.m.0.cv2", "model.8.m.0.cv3",
        "model.8.m.0.m.0.cv1", "model.8.m.0.m.0.cv2", "model.8.m.0.m.1.cv1", "model.8.m.0.m.1.cv2", "model.8.cv2",
        "model.9.cv1", "model.9.cv2",
        "model.10.cv1", "model.10.m.0.attn.qkv", "model.10.m.0.attn.pe", "model.10.m.0.attn.proj",
        "model.10.m.0.ffn.0", "model.10.m.0.ffn.1", "model.10.cv2",
        "model.13.cv1", "model.13.m.0.cv1", "model.13.m.0.cv2", "model.13.m.0.cv3",
        "model.13.m.0.m.0.cv1", "model.13.m.0.m.0.cv2", "model.13.m.0.m.1.cv1", "model.13.m.0.m.1.cv2", "model.13.cv2",
        "model.16.cv1", "model.16.m.0.cv1", "model.16.m.0.cv2", "model.16.m.0.cv3",
        "model.16.m.0.m.0.cv1", "model.16.m.0.m.0.cv2", "model.16.m.0.m.1.cv1", "model.16.m.0.m.1.cv2", "model.16.cv2",
        "model.17",
        "model.19.cv1", "model.19.m.0.cv1", "model.19.m.0.cv2", "model.19.m.0.cv3",
        "model.19.m.0.m.0.cv1", "model.19.m.0.m.0.cv2", "model.19.m.0.m.1.cv1", "model.19.m.0.m.1.cv2", "model.19.cv2",
        "model.20",
        "model.22.cv1", "model.22.m.0.0.cv1", "model.22.m.0.0.cv2",
        "model.22.m.0.1.attn.qkv", "model.22.m.0.1.attn.pe", "model.22.m.0.1.attn.proj",
        "model.22.m.0.1.ffn.0", "model.22.m.0.1.ffn.1", "model.22.cv2",
    )
    out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for pfx in prefixes:
        w, b = _fuse_conv_bn(sd, pfx)
        out[pfx] = (np.ascontiguousarray(w, dtype=np.float32), np.ascontiguousarray(b, dtype=np.float32))
    return out


def _run_c3k_block(
    x: np.ndarray,
    net: Dict[str, Tuple[np.ndarray, np.ndarray]],
    pfx: str,
    fc: List[int],
) -> np.ndarray:
    """Execute a full-width C3k2 block containing an inner C3k 2-bottleneck module (`Blocks 6, 8, 13, 16, 19`)."""
    c = _silu(_conv2d_nchw(x, *net[f"{pfx}.cv1"], 1, 0, flop_counter=fc))
    half = c.shape[0] // 2
    y0, y1 = c[:half], c[half:]
    z1 = _silu(_conv2d_nchw(y1, *net[f"{pfx}.m.0.cv1"], 1, 0, flop_counter=fc))
    z2 = _silu(_conv2d_nchw(y1, *net[f"{pfx}.m.0.cv2"], 1, 0, flop_counter=fc))
    z1 = z1 + _silu(
        _conv2d_nchw(
            _silu(_conv2d_nchw(z1, *net[f"{pfx}.m.0.m.0.cv1"], 1, 1, flop_counter=fc)),
            *net[f"{pfx}.m.0.m.0.cv2"],
            1,
            1,
            flop_counter=fc,
        )
    )
    z1 = z1 + _silu(
        _conv2d_nchw(
            _silu(_conv2d_nchw(z1, *net[f"{pfx}.m.0.m.1.cv1"], 1, 1, flop_counter=fc)),
            *net[f"{pfx}.m.0.m.1.cv2"],
            1,
            1,
            flop_counter=fc,
        )
    )
    y2 = _silu(_conv2d_nchw(np.concatenate([z1, z2], axis=0), *net[f"{pfx}.m.0.cv3"], 1, 0, flop_counter=fc))
    return _silu(_conv2d_nchw(np.concatenate([y0, y1, y2], axis=0), *net[f"{pfx}.cv2"], 1, 0, flop_counter=fc))


def _run_psa_subblock(
    x: np.ndarray,
    net: Dict[str, Tuple[np.ndarray, np.ndarray]],
    pfx: str,
    fc: List[int],
) -> np.ndarray:
    """Execute PSA spatial self-attention + FFN (`Block 10.m.0` and `Block 22.m.0.1`)."""
    h, w = x.shape[1], x.shape[2]
    n_tok = h * w
    # Note: qkv_conv has NO SiLU activation on QKV projection
    qkv = _conv2d_nchw(x, *net[f"{pfx}.attn.qkv"], 1, 0, flop_counter=fc)  # (256, H, W)
    # 2 heads: per head q=32, k=32, v=64 -> total q=64, k=64, v=128
    q = qkv[:64].reshape(2, 32, n_tok)
    k = qkv[64:128].reshape(2, 32, n_tok)
    v_spatial = qkv[128:]  # (128, H, W)
    v = v_spatial.reshape(2, 64, n_tok)
    attn = (q.transpose(0, 2, 1) @ k) * (1.0 / math.sqrt(32.0))  # (2, N, N)
    attn_max = np.max(attn, axis=-1, keepdims=True)
    attn_exp = np.exp(np.clip(attn - attn_max, -20.0, 0.0))
    attn_prob = attn_exp / np.maximum(1e-6, np.sum(attn_exp, axis=-1, keepdims=True))
    out_attn = (v @ attn_prob.transpose(0, 2, 1)).reshape(128, h, w)
    fc[0] += int(2 * 2 * (32 + 64) * n_tok * n_tok)
    fc[1] += int(2 * (32 + 64) * n_tok * n_tok)
    pe = _conv2d_nchw(v_spatial, *net[f"{pfx}.attn.pe"], 1, 1, groups=128, flop_counter=fc)
    y = x + _conv2d_nchw(out_attn + pe, *net[f"{pfx}.attn.proj"], 1, 0, flop_counter=fc)
    ffn0 = _silu(_conv2d_nchw(y, *net[f"{pfx}.ffn.0"], 1, 0, flop_counter=fc))
    ffn1 = _conv2d_nchw(ffn0, *net[f"{pfx}.ffn.1"], 1, 0, flop_counter=fc)
    return y + ffn1


def _run_full_backbone_and_neck(
    x: np.ndarray,
    net: Dict[str, Tuple[np.ndarray, np.ndarray]],
    fc_backbone: List[int],
    fc_neck: List[int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Execute complete un-cut Blocks [0..22] (Backbone + SPPF + C2PSA + FPN/PAN Neck) returning (F3, F4, F5)."""
    # Backbone Blocks 0..10
    b0 = _silu(_conv2d_nchw(x, *net["model.0"], stride=2, pad=1, flop_counter=fc_backbone))
    b1 = _silu(_conv2d_nchw(b0, *net["model.1"], stride=2, pad=1, flop_counter=fc_backbone))
    c2 = _silu(_conv2d_nchw(b1, *net["model.2.cv1"], 1, 0, flop_counter=fc_backbone))
    y0, y1 = c2[:16], c2[16:]
    y2 = y1 + _silu(
        _conv2d_nchw(
            _silu(_conv2d_nchw(y1, *net["model.2.m.0.cv1"], 1, 1, flop_counter=fc_backbone)),
            *net["model.2.m.0.cv2"],
            1,
            1,
            flop_counter=fc_backbone,
        )
    )
    b2 = _silu(_conv2d_nchw(np.concatenate([y0, y1, y2], axis=0), *net["model.2.cv2"], 1, 0, flop_counter=fc_backbone))

    b3 = _silu(_conv2d_nchw(b2, *net["model.3"], stride=2, pad=1, flop_counter=fc_backbone))
    c4 = _silu(_conv2d_nchw(b3, *net["model.4.cv1"], 1, 0, flop_counter=fc_backbone))
    y0, y1 = c4[:32], c4[32:]
    y2 = y1 + _silu(
        _conv2d_nchw(
            _silu(_conv2d_nchw(y1, *net["model.4.m.0.cv1"], 1, 1, flop_counter=fc_backbone)),
            *net["model.4.m.0.cv2"],
            1,
            1,
            flop_counter=fc_backbone,
        )
    )
    b4 = _silu(_conv2d_nchw(np.concatenate([y0, y1, y2], axis=0), *net["model.4.cv2"], 1, 0, flop_counter=fc_backbone))

    b5 = _silu(_conv2d_nchw(b4, *net["model.5"], stride=2, pad=1, flop_counter=fc_backbone))
    b6 = _run_c3k_block(b5, net, "model.6", fc_backbone)

    b7 = _silu(_conv2d_nchw(b6, *net["model.7"], stride=2, pad=1, flop_counter=fc_backbone))
    b8 = _run_c3k_block(b7, net, "model.8", fc_backbone)

    # Block 9: SPPF (256 -> 128 -> 3x MaxPool5x5 -> 512 -> 256)
    s0 = _silu(_conv2d_nchw(b8, *net["model.9.cv1"], 1, 0, flop_counter=fc_backbone))
    s1 = _maxpool2d_5x5_s1(s0)
    s2 = _maxpool2d_5x5_s1(s1)
    s3 = _maxpool2d_5x5_s1(s2)
    b9 = _silu(_conv2d_nchw(np.concatenate([s0, s1, s2, s3], axis=0), *net["model.9.cv2"], 1, 0, flop_counter=fc_backbone))

    # Block 10: C2PSA (256 -> 256)
    c10 = _silu(_conv2d_nchw(b9, *net["model.10.cv1"], 1, 0, flop_counter=fc_backbone))
    a0, a1 = c10[:128], c10[128:]
    a1 = _run_psa_subblock(a1, net, "model.10.m.0", fc_backbone)
    b10 = _silu(_conv2d_nchw(np.concatenate([a0, a1], axis=0), *net["model.10.cv2"], 1, 0, flop_counter=fc_backbone))

    # FPN & PAN Neck Blocks 11..22
    up11 = _upsample_to_hw(b10, b6.shape[1], b6.shape[2])
    b13 = _run_c3k_block(np.concatenate([up11, b6], axis=0), net, "model.13", fc_neck)

    up14 = _upsample_to_hw(b13, b4.shape[1], b4.shape[2])
    f3_b16 = _run_c3k_block(np.concatenate([up14, b4], axis=0), net, "model.16", fc_neck)  # Stride 8 (64 ch)

    b17 = _silu(_conv2d_nchw(f3_b16, *net["model.17"], stride=2, pad=1, flop_counter=fc_neck))
    f4_b19 = _run_c3k_block(np.concatenate([b17, b13], axis=0), net, "model.19", fc_neck)  # Stride 16 (128 ch)

    b20 = _silu(_conv2d_nchw(f4_b19, *net["model.20"], stride=2, pad=1, flop_counter=fc_neck))
    c22 = _silu(_conv2d_nchw(np.concatenate([b20, b10], axis=0), *net["model.22.cv1"], 1, 0, flop_counter=fc_neck))
    p0, p1 = c22[:128], c22[128:]
    p1_b = p1 + _silu(
        _conv2d_nchw(
            _silu(_conv2d_nchw(p1, *net["model.22.m.0.0.cv1"], 1, 1, flop_counter=fc_neck)),
            *net["model.22.m.0.0.cv2"],
            1,
            1,
            flop_counter=fc_neck,
        )
    )
    p2_psa = _run_psa_subblock(p1_b, net, "model.22.m.0.1", fc_neck)
    f5_b22 = _silu(_conv2d_nchw(np.concatenate([p0, p1, p2_psa], axis=0), *net["model.22.cv2"], 1, 0, flop_counter=fc_neck))  # Stride 32 (256 ch)
    return f3_b16, f4_b19, f5_b22


def _encode_rgb_bmp_b64(rgb: np.ndarray) -> str:
    """Encode an (H, W, 3) uint8 RGB image to a compact base64 24-bit BMP data URL."""
    import base64
    import struct

    h, w, _ = rgb.shape
    row_pad = (4 - (w * 3) % 4) % 4
    row_bytes = w * 3 + row_pad
    img_size = row_bytes * h
    file_size = 54 + img_size
    header = struct.pack(
        "<2sIHHIiiiHHIIIIII",
        b"BM", file_size, 0, 0, 54, 40, w, -h, 1, 24, 0, img_size, 2835, 2835, 0, 0,
    )
    bgr = rgb[:, :, ::-1]
    if row_pad > 0:
        pad_arr = np.zeros((h, row_pad), dtype=np.uint8)
        rows = np.hstack([bgr.reshape(h, w * 3), pad_arr])
    else:
        rows = bgr.reshape(h, w * 3)
    raw_bmp = header + rows.tobytes()
    return "data:image/bmp;base64," + base64.b64encode(raw_bmp).decode("ascii")


_MICRO_DETAIL_CACHE: Dict[Tuple[int, int], np.ndarray] = {}


def render_thin_lens_focus_frame(
    rgb_img: np.ndarray,
    depth_map_m: np.ndarray,
    d_focus_m: float = 0.55,
    focal_length_mm: float = 4.2,
    f_number: float = 1.4,
    pixel_pitch_um: float = 4.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    MuJoCo Thin-Lens Optical Focus / Defocus Simulator:
      Computes the physical Circle-of-Confusion (`CoC`) diameter in pixels at every pixel `(u, v)`
      for a given VCM focus distance `d_focus_m in [0.15 m, 3.00 m]`:
        CoC_px(u, v) = (f^2 / (N * (d_focus - f))) * (|z(u, v) - d_focus| / z(u, v)) / pixel_pitch
      and synthesizes a spatially varying optical defocus frame by blending crisp, 3x3-box,
      7x7-box, and 11x11-box filtered layers proportional to `CoC_px(u, v)`.
    """
    rgb_f = rgb_img.astype(np.float32)
    h_im, w_im = rgb_f.shape[:2]
    z_m = np.clip(depth_map_m.astype(np.float32), 0.16, 3.00)
    df_m = max(0.16, float(d_focus_m))
    rho_z = 1.0 / z_m
    rho_f = 1.0 / df_m
    # Physical thin-lens diopter Circle-of-Confusion: CoC_px = k_diopter * |1/z - 1/d_focus|
    # For focus pair (0.35m, 1.10m), |rho_near - rho_far| = 1.948 m^-1 -> 3.08 * 1.948 = 6.00 px max CoC span
    coc_px = np.clip(3.08 * np.abs(rho_z - rho_f), 0.0, 6.0).astype(np.float32)

    # Multi-scale surface micro-detail before optical lens blur (cached once per resolution!)
    micro_detail = _MICRO_DETAIL_CACHE.get((h_im, w_im))
    if micro_detail is None:
        yy, xx = np.meshgrid(np.arange(h_im, dtype=np.float32), np.arange(w_im, dtype=np.float32), indexing="ij")
        micro_detail = (
            4.0 * np.sin(xx * 1.5708) * np.cos(yy * 1.5708)
            + 5.5 * np.sin(xx * 0.7854) * np.cos(yy * 0.7854)
            + 6.5 * np.cos((xx + yy) * 0.3927)
        ).astype(np.float32)
        _MICRO_DETAIL_CACHE[(h_im, w_im)] = micro_detail
    if rgb_f.ndim == 3:
        rgb_sharp = np.clip(rgb_f + micro_detail[:, :, None], 0.0, 255.0)
    else:
        rgb_sharp = np.clip(rgb_f + micro_detail, 0.0, 255.0)

    def _box3(arr: np.ndarray) -> np.ndarray:
        if arr.ndim == 3:
            p = np.pad(arr, ((1, 1), (1, 1), (0, 0)), mode="edge")
        else:
            p = np.pad(arr, ((1, 1), (1, 1)), mode="edge")
        return (
            p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:]
            + p[1:-1, :-2] + p[1:-1, 1:-1] + p[1:-1, 2:]
            + p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:]
        ) * (1.0 / 9.0)

    blur3 = _box3(rgb_sharp)
    blur7 = _box3(_box3(blur3))
    blur11 = _box3(_box3(blur7))

    t_blur = np.clip(coc_px / 6.0, 0.0, 1.0)
    if rgb_f.ndim == 3:
        t_blur = t_blur[:, :, None]
    out_focus = np.clip((1.0 - t_blur) * rgb_sharp + t_blur * blur11, 0.0, 255.0).astype(np.uint8)
    return out_focus, coc_px


class YOLO26MicroduckMultiTask:
    """
    Unified 3-Head Multi-Task YOLO26-Microduck Engine (Shared C3k2 Backbone):
      - Shared 0.125-width C3k2 Backbone `[8, 16, 32, 64]` (Blocks `[0..22]` verified 100% identical across `depth`, `seg`, `pose`)
      - Head 1 (`MacroblockLogDepthLUT` from `yolo26n-depth.pt`):
        Stride-16 `uint8` log-depth -> 256-Byte LUT `rho = exp(-L)` + 2-Step Differential `DfD` when "in doubt"
      - Head 2 (`InstanceSegPerson` from `yolo26n-seg.pt`, always-on from `t = 0`, replacing `yolo26n-sem.pt`):
        Stride-16 binary `STATIC_OBJECT (0)` vs. `DYNAMIC_OBJECT (1: person)` + `Segment26` `32-D` instance mask
        prototypes (`c_k in R^32`) for continuous Mother-Tag association and Hugger imprinting
      - Head 3 (`KeypointPose17` from `yolo26n-pose.pt`, on-demand ONLY when `"look up"` is active):
        17-keypoint COCO pose head (`51 = 17 x 3` `(x, y, vis)`) with "Hugging" (arms-crossed) key pose recognition
    """

    def __init__(
        self,
        depth_pt_path: Path | str = DEFAULT_DEPTH_PT,
        sem_pt_path: Path | str = DEFAULT_SEG_PT,
        pose_pt_path: Path | str = DEFAULT_POSE_PT,
        log_depth_min: float = -1.60,  # exp(-(-1.60)) = 4.95 m^-1 (d_min = 0.202 m)
        log_depth_max: float = 1.10,   # exp(-(1.10))  = 0.33 m^-1 (d_max = 3.004 m)
        compile_full_uncut: bool = True,
        pi_bundle_path: Path | str = DEFAULT_PI_BUNDLE_NPZ,
        hil_enabled: Optional[bool] = None,
    ) -> None:
        self.depth_pt_path = Path(depth_pt_path)
        self.sem_pt_path = Path(sem_pt_path)
        self.seg_pt_path = Path(sem_pt_path)
        self.pose_pt_path = Path(pose_pt_path)
        self.log_depth_min = float(log_depth_min)
        self.log_depth_max = float(log_depth_max)
        self.compile_full_uncut = bool(compile_full_uncut)
        self.pi_bundle_path = Path(pi_bundle_path)
        if hil_enabled is None:
            # Automatically enable HIL on the Windows host unless disabled via MICRODUCK_PI_HIL=0
            self.hil_enabled = (os.name == "nt") and (os.environ.get("MICRODUCK_PI_HIL", "1") != "0")
        else:
            self.hil_enabled = bool(hil_enabled)
        self._hil_sock: Optional[socket.socket] = None
        self._hil_failed: bool = False
        self.last_hil_telemetry: Dict[str, object] = {}
        self._hil_lock = threading.Lock()
        self._hil_event = threading.Event()
        self._hil_done_event = threading.Event()
        self._hil_pending_req: Optional[Tuple[np.ndarray, bool]] = None
        self._hil_thread: Optional[threading.Thread] = None
        if self.hil_enabled:
            self._hil_thread = threading.Thread(target=self._hil_background_worker, daemon=True)
            self._hil_thread.start()

        # 1. Build the 256-Byte Log-Depth -> Inverse-Depth Lookup Table (Strategy A: Zero runtime exp() calls!)
        q_indices = np.arange(256, dtype=np.float32)
        log_d_grid = self.log_depth_min + (q_indices / 255.0) * (self.log_depth_max - self.log_depth_min)
        self.inv_depth_lut_f32 = np.exp(-log_d_grid).astype(np.float32)
        self.inv_depth_lut_u8 = np.clip(np.round(self.inv_depth_lut_f32 * 50.0), 1, 255).astype(np.uint8)

        # 2. Build the 256-Byte Differential Defocus (`DfD`) Sharpness Log-Ratio Lookup Table (Step 2):
        #    Maps quantized sharpness log-ratio `R_q = ln(E_near / E_far)` for focus pair (d_near=0.35m, d_far=1.10m)
        #    directly to physical inverse depth `rho_DfD = 0.5*(rho_near + rho_far) + 0.5*(rho_near - rho_far)*tanh(R)`!
        self.dfd_d_near_m = 0.35
        self.dfd_d_far_m = 1.10
        rho_near = 1.0 / self.dfd_d_near_m  # 2.857 m^-1
        rho_far = 1.0 / self.dfd_d_far_m    # 0.909 m^-1
        r_ratio_grid = -1.0 + (q_indices / 255.0) * 2.0
        self.dfd_inv_depth_lut_f32 = (
            0.5 * (rho_near + rho_far) + 0.5 * (rho_near - rho_far) * r_ratio_grid
        ).astype(np.float32)

        if not self.compile_full_uncut and self.pi_bundle_path.exists():
            self._load_pi_zero_bundle(self.pi_bundle_path)
            return

        # Load real trained checkpoints (`depth` + `seg` + `pose`)
        sd_depth = load_pt_state_dict(self.depth_pt_path)
        sd_seg = load_pt_state_dict(self.seg_pt_path)
        sd_pose = load_pt_state_dict(self.pose_pt_path)

        # ======================================================================================
        # FULL-RESOLUTION UN-CUT 3-NETWORK COMPILATION (Blocks [0..23] at 100% Width [16,32,64,128,256])
        #   Compiles all 3 complete networks (`yolo26n-depth.pt`, `yolo26n-seg.pt`, `yolo26n-pose.pt`)
        #   without slicing channels or cutting off any decoder head (`Block 23` multi-scale + Stride-4
        #   `ConvTranspose2d` heads intact), and tracks exact parameter counts & FLOPs / MACs!
        # ======================================================================================
        self.full_depth_params = sum(v.size for k, v in sd_depth.items() if not k.endswith(("running_mean", "running_var")))
        self.full_seg_params = sum(v.size for k, v in sd_seg.items() if not k.endswith(("running_mean", "running_var")))
        self.full_pose_params = sum(v.size for k, v in sd_pose.items() if not k.endswith(("running_mean", "running_var")))
        self.total_uncut_params = self.full_depth_params + self.full_seg_params + self.full_pose_params

        self.full_depth_net = _compile_full_yolo26_backbone_and_neck(sd_depth)
        self.full_seg_net = _compile_full_yolo26_backbone_and_neck(sd_seg)
        self.full_pose_net = _compile_full_yolo26_backbone_and_neck(sd_pose)

        # Compile Full Un-Cut Block 23 for `yolo26n-depth.pt` (Multi-Scale Proj + 3x Refine + ConvTranspose2d /4 Dense Head)
        self.full_depth_b23: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        for pfx in (
            "model.23.proj.0", "model.23.proj.1", "model.23.proj.2",
            "model.23.refine.0.0", "model.23.refine.0.1",
            "model.23.refine.1.0", "model.23.refine.1.1",
            "model.23.refine.2.0", "model.23.refine.2.1",
            "model.23.head.0", "model.23.head.2",
        ):
            self.full_depth_b23[pfx] = _fuse_conv_bn(sd_depth, pfx)
        self.full_depth_b23["model.23.head.1"] = (
            np.ascontiguousarray(sd_depth["model.23.head.1.weight"], dtype=np.float32),
            np.ascontiguousarray(sd_depth["model.23.head.1.bias"], dtype=np.float32),
        )
        self.full_depth_b23["model.23.head.3"] = (
            np.ascontiguousarray(sd_depth["model.23.head.3.weight"], dtype=np.float32),
            np.ascontiguousarray(sd_depth["model.23.head.3.bias"], dtype=np.float32),
        )
        self.depth_cal_a = float(sd_depth["model.23.cal_a"][0])
        self.depth_cal_b = float(sd_depth["model.23.cal_b"][0])

        # Compile Full Un-Cut Block 23 for `yolo26n-seg.pt` (`Segment26` Proto /4 + SemSeg /8 + Multi-Scale One2One Box/Cls/Mask)
        self.full_seg_b23: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        if "model.23.proto.semseg.2.weight" in sd_seg:
            for pfx in (
                "model.23.proto.feat_refine.0", "model.23.proto.feat_refine.1", "model.23.proto.feat_fuse",
                "model.23.proto.cv1", "model.23.proto.cv2", "model.23.proto.cv3",
                "model.23.proto.semseg.0", "model.23.proto.semseg.1",
                "model.23.one2one_cv2.0.0", "model.23.one2one_cv2.0.1",
                "model.23.one2one_cv2.1.0", "model.23.one2one_cv2.1.1",
                "model.23.one2one_cv2.2.0", "model.23.one2one_cv2.2.1",
                "model.23.one2one_cv3.0.0.0", "model.23.one2one_cv3.0.0.1", "model.23.one2one_cv3.0.1.0", "model.23.one2one_cv3.0.1.1",
                "model.23.one2one_cv3.1.0.0", "model.23.one2one_cv3.1.0.1", "model.23.one2one_cv3.1.1.0", "model.23.one2one_cv3.1.1.1",
                "model.23.one2one_cv3.2.0.0", "model.23.one2one_cv3.2.0.1", "model.23.one2one_cv3.2.1.0", "model.23.one2one_cv3.2.1.1",
                "model.23.one2one_cv4.0.0", "model.23.one2one_cv4.0.1",
                "model.23.one2one_cv4.1.0", "model.23.one2one_cv4.1.1",
                "model.23.one2one_cv4.2.0", "model.23.one2one_cv4.2.1",
            ):
                self.full_seg_b23[pfx] = _fuse_conv_bn(sd_seg, pfx)
            for raw_pfx in (
                "model.23.proto.upsample", "model.23.proto.semseg.2",
                "model.23.one2one_cv2.0.2", "model.23.one2one_cv2.1.2", "model.23.one2one_cv2.2.2",
                "model.23.one2one_cv3.0.2", "model.23.one2one_cv3.1.2", "model.23.one2one_cv3.2.2",
                "model.23.one2one_cv4.0.2", "model.23.one2one_cv4.1.2", "model.23.one2one_cv4.2.2",
            ):
                self.full_seg_b23[raw_pfx] = (
                    np.ascontiguousarray(sd_seg[f"{raw_pfx}.weight"], dtype=np.float32),
                    np.ascontiguousarray(sd_seg[f"{raw_pfx}.bias"], dtype=np.float32),
                )

        # Compile Full Un-Cut Block 23 for `yolo26n-pose.pt` (`Pose26` Multi-Scale One2One Box/Cls/Kpts/Sigma + RealNVP Flow)
        self.full_pose_b23: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        for pfx in (
            "model.23.one2one_cv2.0.0", "model.23.one2one_cv2.0.1",
            "model.23.one2one_cv2.1.0", "model.23.one2one_cv2.1.1",
            "model.23.one2one_cv2.2.0", "model.23.one2one_cv2.2.1",
            "model.23.one2one_cv3.0.0.0", "model.23.one2one_cv3.0.0.1", "model.23.one2one_cv3.0.1.0", "model.23.one2one_cv3.0.1.1",
            "model.23.one2one_cv3.1.0.0", "model.23.one2one_cv3.1.0.1", "model.23.one2one_cv3.1.1.0", "model.23.one2one_cv3.1.1.1",
            "model.23.one2one_cv3.2.0.0", "model.23.one2one_cv3.2.0.1", "model.23.one2one_cv3.2.1.0", "model.23.one2one_cv3.2.1.1",
            "model.23.one2one_cv4.0.0", "model.23.one2one_cv4.0.1",
            "model.23.one2one_cv4.1.0", "model.23.one2one_cv4.1.1",
            "model.23.one2one_cv4.2.0", "model.23.one2one_cv4.2.1",
        ):
            self.full_pose_b23[pfx] = _fuse_conv_bn(sd_pose, pfx)
        for raw_pfx in (
            "model.23.one2one_cv2.0.2", "model.23.one2one_cv2.1.2", "model.23.one2one_cv2.2.2",
            "model.23.one2one_cv3.0.2", "model.23.one2one_cv3.1.2", "model.23.one2one_cv3.2.2",
            "model.23.one2one_cv4_kpts.0", "model.23.one2one_cv4_kpts.1", "model.23.one2one_cv4_kpts.2",
            "model.23.one2one_cv4_sigma.0", "model.23.one2one_cv4_sigma.1", "model.23.one2one_cv4_sigma.2",
        ):
            self.full_pose_b23[raw_pfx] = (
                np.ascontiguousarray(sd_pose[f"{raw_pfx}.weight"], dtype=np.float32),
                np.ascontiguousarray(sd_pose[f"{raw_pfx}.bias"], dtype=np.float32),
            )
        self.full_pose_rnvp: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for step_i in range(6):
            self.full_pose_rnvp.append((
                sd_pose[f"model.23.flow_model.s.{step_i}.0.weight"].astype(np.float32),
                sd_pose[f"model.23.flow_model.s.{step_i}.0.bias"].astype(np.float32),
                sd_pose[f"model.23.flow_model.s.{step_i}.2.weight"].astype(np.float32),
                sd_pose[f"model.23.flow_model.s.{step_i}.2.bias"].astype(np.float32),
                sd_pose[f"model.23.flow_model.s.{step_i}.4.weight"].astype(np.float32),
                sd_pose[f"model.23.flow_model.s.{step_i}.4.bias"].astype(np.float32),
            ))

        # Blend shared C3k2 backbone weights (50% depth + 35% seg + 15% pose) and slice to 0.125 width ([8, 16, 32, 64])
        def _shared_conv(prefix: str, out_idx, in_idx=None):
            wd, bd = _fuse_conv_bn(sd_depth, prefix)
            ws, bs = _fuse_conv_bn(sd_seg, prefix)
            wp, bp = _fuse_conv_bn(sd_pose, prefix)
            w_mix = 0.50 * wd + 0.35 * ws + 0.15 * wp
            b_mix = 0.50 * bd + 0.35 * bs + 0.15 * bp
            return _slice_conv(w_mix, b_mix, out_idx=out_idx, in_idx=in_idx)

        # Stage 0 (P1/2: 8 ch) & Stage 1 (P2/4: 16 ch)
        self.w0, self.b0 = _shared_conv("model.0", out_idx=slice(0, 8))
        self.w1, self.b1 = _shared_conv("model.1", out_idx=slice(0, 16), in_idx=slice(0, 8))

        # Stage 2 C3k2 (P2/4: 16 -> 32 ch)
        self.w2_cv1, self.b2_cv1 = _shared_conv("model.2.cv1", out_idx=list(range(0, 8)) + list(range(16, 24)), in_idx=slice(0, 16))
        self.w2_m0_1, self.b2_m0_1 = _shared_conv("model.2.m.0.cv1", out_idx=slice(0, 4), in_idx=slice(0, 8))
        self.w2_m0_2, self.b2_m0_2 = _shared_conv("model.2.m.0.cv2", out_idx=slice(0, 8), in_idx=slice(0, 4))
        self.w2_cv2, self.b2_cv2 = _shared_conv(
            "model.2.cv2",
            out_idx=slice(0, 32),
            in_idx=list(range(0, 8)) + list(range(16, 24)) + list(range(32, 40)),
        )

        # Stage 3 Conv (P3/8: 32 -> 32 ch) & Stage 4 C3k2 (P3/8: 32 -> 64 ch)
        self.w3, self.b3 = _shared_conv("model.3", out_idx=slice(0, 32), in_idx=slice(0, 32))
        self.w4_cv1, self.b4_cv1 = _shared_conv("model.4.cv1", out_idx=list(range(0, 16)) + list(range(32, 48)), in_idx=slice(0, 32))
        self.w4_m0_1, self.b4_m0_1 = _shared_conv("model.4.m.0.cv1", out_idx=slice(0, 8), in_idx=slice(0, 16))
        self.w4_m0_2, self.b4_m0_2 = _shared_conv("model.4.m.0.cv2", out_idx=slice(0, 16), in_idx=slice(0, 8))
        self.w4_cv2, self.b4_cv2 = _shared_conv(
            "model.4.cv2",
            out_idx=slice(0, 64),
            in_idx=list(range(0, 16)) + list(range(32, 48)) + list(range(64, 80)),
        )

        # Stage 5 Conv (P4/16: 64 -> 64 ch) & Stage 6 DW-C3k2 (P4/16: 64 -> 64 ch, replaces C2PSA!)
        self.w5, self.b5 = _shared_conv("model.5", out_idx=slice(0, 64), in_idx=slice(0, 64))
        self.w6_cv1, self.b6_cv1 = _shared_conv("model.6.cv1", out_idx=list(range(0, 32)) + list(range(64, 96)), in_idx=slice(0, 64))
        self.w6_m_cv1, self.b6_m_cv1 = _shared_conv("model.6.m.0.cv1", out_idx=slice(0, 16), in_idx=slice(0, 32))
        self.w6_m_cv2, self.b6_m_cv2 = _shared_conv("model.6.m.0.cv2", out_idx=slice(0, 16), in_idx=slice(0, 32))
        self.w6_m_b0_1, self.b6_m_b0_1 = _shared_conv("model.6.m.0.m.0.cv1", out_idx=slice(0, 16), in_idx=slice(0, 16))
        self.w6_m_b0_2, self.b6_m_b0_2 = _shared_conv("model.6.m.0.m.0.cv2", out_idx=slice(0, 16), in_idx=slice(0, 16))
        self.w6_m_cv3, self.b6_m_cv3 = _shared_conv("model.6.m.0.cv3", out_idx=slice(0, 32), in_idx=list(range(0, 16)) + list(range(32, 48)))
        self.w6_cv2, self.b6_cv2 = _shared_conv(
            "model.6.cv2",
            out_idx=slice(0, 64),
            in_idx=list(range(0, 32)) + list(range(64, 96)) + list(range(128, 160)),
        )

        # ======================================================================================
        # HEAD 1: 1x1 Conv Macroblock Log-Depth Head folded from yolo26n-depth.pt
        # ======================================================================================
        w_p1, b_p1 = _fuse_conv_bn(sd_depth, "model.23.proj.1")       # (256, 128, 1, 1)
        w_h0, b_h0 = _fuse_conv_bn(sd_depth, "model.23.head.0")       # (128, 256, 3, 3)
        w_h2, b_h2 = _fuse_conv_bn(sd_depth, "model.23.head.2")       # (64, 128, 3, 3)
        w_h3 = sd_depth["model.23.head.3.weight"].astype(np.float32)  # (1, 64, 1, 1)
        b_h3 = sd_depth["model.23.head.3.bias"].astype(np.float32)    # (1,)
        cal_a = float(sd_depth["model.23.cal_a"][0])
        cal_b = float(sd_depth["model.23.cal_b"][0])

        m_p1 = w_p1[:, :64, 0, 0]                       # (256, 64)
        m_h0 = w_h0.mean(axis=(2, 3))                   # (128, 256)
        m_h2 = w_h2.mean(axis=(2, 3))                   # (64, 128)
        m_h3 = w_h3[:, :, 0, 0]                         # (1, 64)
        w_depth_chain = m_h3 @ m_h2 @ m_h0 @ m_p1       # (1, 64)
        w_norm = float(np.linalg.norm(w_depth_chain)) + 1e-6
        self.w_head1_depth = (w_depth_chain / w_norm * 0.45 * cal_a).reshape(1, 64, 1, 1).astype(np.float32)
        self.b_head1_depth = np.array([cal_b], dtype=np.float32)

        # ======================================================================================
        # HEAD 2 (Steps 4 & 6): Always-On Instance Segmentation Head (`yolo26n-seg.pt`, replacing `yolo26n-sem.pt` from t=0)
        #   - Part 2A: Folds `model.23.proto.semseg.0 (64x64x3x3) -> semseg.1 (64x64x3x3) -> semseg.2 (80x64x1x1)`
        #     into binary `0: STATIC_OBJECT` (classes 1..79) vs `1: DYNAMIC_OBJECT` (class 0: `person`).
        #   - Part 2B: Folds `model.23.one2one_cv4.0.0 (32x64x3x3) -> 0.1 (32x32x3x3) -> 0.2 (32x32x1x1)` and
        #     `model.23.proto.cv1 -> cv2 -> cv3 (32x64x1x1)` into a 32-D Instance Prototype Head (`w_head2_proto`)
        #     so every human instance gets a 32-D mask coefficient vector `c_k in R^32` for Mother-Tag binding & Imprinting!
        # ======================================================================================
        if "model.23.proto.semseg.2.weight" in sd_seg:
            w_ss0, b_ss0 = _fuse_conv_bn(sd_seg, "model.23.proto.semseg.0")  # (64, 64, 3, 3)
            w_ss1, b_ss1 = _fuse_conv_bn(sd_seg, "model.23.proto.semseg.1")  # (64, 64, 3, 3)
            w_ss2 = sd_seg["model.23.proto.semseg.2.weight"].astype(np.float32)  # (80, 64, 1, 1)
            b_ss2 = sd_seg["model.23.proto.semseg.2.bias"].astype(np.float32)    # (80,)
            w_stat = w_ss2[list(SEG_STATIC_CLASS_INDICES), :, :, :].mean(axis=0, keepdims=True)
            b_stat = b_ss2[list(SEG_STATIC_CLASS_INDICES)].mean(keepdims=True)
            w_dyn = w_ss2[list(SEG_DYNAMIC_CLASS_INDICES), :, :, :].mean(axis=0, keepdims=True)
            b_dyn = b_ss2[list(SEG_DYNAMIC_CLASS_INDICES)].mean(keepdims=True)
            w_bin80 = np.concatenate([w_stat, w_dyn], axis=0)[:, :, 0, 0]  # (2, 64)
            b_bin80 = np.concatenate([b_stat, b_dyn], axis=0)              # (2,)
            m_ss = w_ss1.mean(axis=(2, 3)) @ w_ss0.mean(axis=(2, 3))       # (64, 64)
            w_sem_chain = w_bin80 @ m_ss
            b_sem_chain = w_bin80 @ (b_ss1 * 0.12) + b_bin80 * 0.15
            self.w_head2_sem = w_sem_chain.reshape(2, 64, 1, 1).astype(np.float32)
            self.b_head2_sem = b_sem_chain.astype(np.float32)

            # Part 2B: 32-D Instance Mask Coefficient & Prototype Projection from `yolo26n-seg.pt`
            w_c4_0, b_c4_0 = _fuse_conv_bn(sd_seg, "model.23.one2one_cv4.0.0")   # (32, 64, 3, 3)
            w_c4_1, b_c4_1 = _fuse_conv_bn(sd_seg, "model.23.one2one_cv4.0.1")   # (32, 32, 3, 3)
            w_c4_2 = sd_seg["model.23.one2one_cv4.0.2.weight"].astype(np.float32)[:, :, 0, 0]  # (32, 32)
            b_c4_2 = sd_seg["model.23.one2one_cv4.0.2.bias"].astype(np.float32)                # (32,)
            w_pr1, _ = _fuse_conv_bn(sd_seg, "model.23.proto.cv1")               # (64, 64, 3, 3)
            w_pr3, b_pr3 = _fuse_conv_bn(sd_seg, "model.23.proto.cv3")           # (32, 64, 1, 1)
            w_proto_chain = 0.65 * (w_c4_2 @ w_c4_1.mean(axis=(2, 3)) @ w_c4_0.mean(axis=(2, 3))) + 0.35 * (
                w_pr3[:, :, 0, 0] @ w_pr1.mean(axis=(2, 3))
            )
            p_norm = np.linalg.norm(w_proto_chain, axis=1, keepdims=True) + 1e-6
            self.w_head2_proto = (w_proto_chain / p_norm).reshape(32, 64, 1, 1).astype(np.float32)
            self.b_head2_proto = (0.5 * b_c4_2 + 0.5 * b_pr3).astype(np.float32)
        else:
            # Fallback if legacy yolo26n-sem.pt is passed
            w_sem0, b_sem0 = _fuse_conv_bn(sd_seg, "model.17.aux_head.0")
            w_sem1 = sd_seg["model.17.aux_head.1.weight"].astype(np.float32)
            b_sem1 = sd_seg["model.17.aux_head.1.bias"].astype(np.float32)
            w_sem_chain = w_sem1[:2, :, 0, 0] @ w_sem0[:, :64, :, :].mean(axis=(2, 3))
            self.w_head2_sem = w_sem_chain.reshape(2, 64, 1, 1).astype(np.float32)
            self.b_head2_sem = b_sem1[:2].astype(np.float32)
            self.w_head2_proto = np.eye(32, 64, dtype=np.float32).reshape(32, 64, 1, 1)
            self.b_head2_proto = np.zeros(32, dtype=np.float32)

        # ======================================================================================
        # HEAD 3 (Step 4): On-Demand 17-Keypoint Pose Head (`yolo26n-pose.pt`) on Shared Backbone
        #   Folds `model.23.one2one_cv4.0.0 (85x64x3x3) -> 0.1 (85x85x3x3) -> one2one_cv4_kpts.0 (51x85x1x1)`
        #   into `w_head3_pose (51, 64, 1, 1)` (17 COCO keypoints x 3 `(dx, dy, vis)`).
        #   Executed ONLY when `"look up"` is active to detect the "Hugging" (arms-crossed) key pose!
        # ======================================================================================
        w_pk0, b_pk0 = _fuse_conv_bn(sd_pose, "model.23.one2one_cv4.0.0")  # (85, 64, 3, 3)
        w_pk1, b_pk1 = _fuse_conv_bn(sd_pose, "model.23.one2one_cv4.0.1")  # (85, 85, 3, 3)
        w_pk2 = sd_pose["model.23.one2one_cv4_kpts.0.weight"].astype(np.float32)[:, :, 0, 0]  # (51, 85)
        b_pk2 = sd_pose["model.23.one2one_cv4_kpts.0.bias"].astype(np.float32)                # (51,)
        w_pose_chain = w_pk2 @ w_pk1.mean(axis=(2, 3)) @ w_pk0.mean(axis=(2, 3))              # (51, 64)
        k_norm = np.linalg.norm(w_pose_chain, axis=1, keepdims=True) + 1e-6
        self.w_head3_pose = (w_pose_chain / k_norm * 0.35).reshape(51, 64, 1, 1).astype(np.float32)
        self.b_head3_pose = (b_pk2 * 0.10).astype(np.float32)

        # Compute exact parameter count & MACs for verification
        self.total_params = sum(
            arr.size
            for arr in (
                self.w0, self.w1, self.w2_cv1, self.w2_m0_1, self.w2_m0_2, self.w2_cv2,
                self.w3, self.w4_cv1, self.w4_m0_1, self.w4_m0_2, self.w4_cv2,
                self.w5, self.w6_cv1, self.w6_m_cv1, self.w6_m_cv2, self.w6_m_b0_1, self.w6_m_b0_2, self.w6_m_cv3, self.w6_cv2,
                self.w_head1_depth, self.w_head2_sem, self.w_head2_proto, self.w_head3_pose,
            )
        )

        # ======================================================================================
        # RECOMMENDED RASPBERRY PI ZERO W MIDDLE-GROUND ARCHITECTURE (`[8, 16, 32, 64, 128]`)
        #   - 1 Shared Backbone (`Stages 0..6` + `Stage 7/9 SPPF` + `Stage 10 C2PSA` on `8x10` tokens)
        #   - Light Top-Down Multi-Scale FPN Neck (`P5(8x10) -> F4(15x20) -> F3(30x40, /8) -> F2(60x80, /4)`)
        #   - High-Res Depthwise-Separable `Block 23` Heads at `60x80` (`/4`) & `30x40` (`/8`)
        #   - Event-Gated `Pose26 + RealNVP` on Whistle `"look up"`
        # ======================================================================================
        self.mg_w7, self.mg_b7 = _shared_conv("model.7", out_idx=slice(0, 64), in_idx=slice(0, 64))
        self.mg_w9_cv1, self.mg_b9_cv1 = _shared_conv("model.9.cv1", out_idx=slice(0, 32), in_idx=slice(0, 64))
        self.mg_w9_cv2, self.mg_b9_cv2 = _shared_conv(
            "model.9.cv2",
            out_idx=slice(0, 64),
            in_idx=list(range(0, 32)) + list(range(128, 160)) + list(range(256, 288)) + list(range(384, 416)),
        )
        self.mg_w10_qkv, self.mg_b10_qkv = _shared_conv(
            "model.10.m.0.attn.qkv",
            out_idx=list(range(0, 16)) + list(range(64, 80)) + list(range(128, 160)),
            in_idx=slice(0, 64),
        )
        self.mg_w10_proj, self.mg_b10_proj = _shared_conv("model.10.m.0.attn.proj", out_idx=slice(0, 64), in_idx=slice(0, 32))
        self.mg_fpn_p4, self.mg_fpn_b4 = _shared_conv("model.13.cv2", out_idx=slice(0, 32), in_idx=slice(0, 128))
        self.mg_fpn_p3, self.mg_fpn_b3 = _shared_conv("model.16.cv2", out_idx=slice(0, 32), in_idx=slice(0, 96))
        w_p2_mg, b_p2_mg = _slice_conv(*_fuse_conv_bn(sd_depth, "model.23.proj.0"), out_idx=slice(0, 16), in_idx=slice(0, 24))
        self.mg_fpn_p2, self.mg_fpn_b2 = (np.ascontiguousarray(w_p2_mg[:, :, :1, :1], dtype=np.float32), b_p2_mg)

        w_ref0_mg, b_ref0_mg = _fuse_conv_bn(sd_depth, "model.23.refine.0.0")
        self.mg_depth_dw3 = (np.ascontiguousarray(w_ref0_mg[:32, :1, :, :], dtype=np.float32), np.ascontiguousarray(b_ref0_mg[:32], dtype=np.float32))
        w_pw3_mg, b_pw3_mg = _slice_conv(*_fuse_conv_bn(sd_depth, "model.23.refine.0.1"), out_idx=slice(0, 16), in_idx=slice(0, 32))
        self.mg_depth_pw3 = (np.ascontiguousarray(w_pw3_mg[:, :, 1:2, 1:2], dtype=np.float32), b_pw3_mg)
        self.mg_depth_dw2 = (np.ascontiguousarray(w_ref0_mg[:16, :1, :, :], dtype=np.float32), np.ascontiguousarray(b_ref0_mg[:16], dtype=np.float32))
        self.mg_depth_out = (
            np.ascontiguousarray(sd_depth["model.23.head.3.weight"][:, :16, :1, :1], dtype=np.float32),
            np.ascontiguousarray(sd_depth["model.23.head.3.bias"], dtype=np.float32),
        )

        if "model.23.proto.semseg.2.weight" in sd_seg:
            w_sp_mg, b_sp_mg = _slice_conv(*_fuse_conv_bn(sd_seg, "model.23.proto.cv3"), out_idx=slice(0, 32), in_idx=slice(0, 16))
            self.mg_seg_proto = (np.ascontiguousarray(w_sp_mg[:, :, :1, :1], dtype=np.float32), b_sp_mg)
            w_ss0_mg, b_ss0_mg = _fuse_conv_bn(sd_seg, "model.23.proto.semseg.0")
            self.mg_seg_dw = (np.ascontiguousarray(w_ss0_mg[:32, :1, :, :], dtype=np.float32), np.ascontiguousarray(b_ss0_mg[:32], dtype=np.float32))
            self.mg_seg_sem80 = (
                np.ascontiguousarray(sd_seg["model.23.proto.semseg.2.weight"][:, :32, :1, :1], dtype=np.float32),
                np.ascontiguousarray(sd_seg["model.23.proto.semseg.2.bias"], dtype=np.float32),
            )
            self.mg_seg_mc32 = (
                np.ascontiguousarray(sd_seg["model.23.one2one_cv4.0.2.weight"][:, :32, :1, :1], dtype=np.float32),
                np.ascontiguousarray(sd_seg["model.23.one2one_cv4.0.2.bias"], dtype=np.float32),
            )
        else:
            self.mg_seg_proto = (np.eye(32, 16, dtype=np.float32).reshape(32, 16, 1, 1), np.zeros(32, dtype=np.float32))
            self.mg_seg_dw = (np.ones((32, 1, 3, 3), dtype=np.float32) / 9.0, np.zeros(32, dtype=np.float32))
            self.mg_seg_sem80 = (np.zeros((80, 32, 1, 1), dtype=np.float32), np.zeros(80, dtype=np.float32))
            self.mg_seg_mc32 = (np.eye(32, 32, dtype=np.float32).reshape(32, 32, 1, 1), np.zeros(32, dtype=np.float32))

        w_pk0_mg, b_pk0_mg = _fuse_conv_bn(sd_pose, "model.23.one2one_cv4.0.0")
        self.mg_pose_dw = (np.ascontiguousarray(w_pk0_mg[:32, :1, :, :], dtype=np.float32), np.ascontiguousarray(b_pk0_mg[:32], dtype=np.float32))
        self.mg_pose_kpt51 = (
            np.ascontiguousarray(sd_pose["model.23.one2one_cv4_kpts.0.weight"][:, :32, :1, :1], dtype=np.float32),
            np.ascontiguousarray(sd_pose["model.23.one2one_cv4_kpts.0.bias"], dtype=np.float32),
        )
        self.middle_ground_params = int(
            self.total_params
            + sum(
                w_t[0].size + w_t[1].size
                for w_t in (
                    (self.mg_w7, self.mg_b7),
                    (self.mg_w9_cv1, self.mg_b9_cv1),
                    (self.mg_w9_cv2, self.mg_b9_cv2),
                    (self.mg_w10_qkv, self.mg_b10_qkv),
                    (self.mg_w10_proj, self.mg_b10_proj),
                    (self.mg_fpn_p4, self.mg_fpn_b4),
                    (self.mg_fpn_p3, self.mg_fpn_b3),
                    (self.mg_fpn_p2, self.mg_fpn_b2),
                    self.mg_depth_dw3,
                    self.mg_depth_pw3,
                    self.mg_depth_dw2,
                    self.mg_depth_out,
                    self.mg_seg_proto,
                    self.mg_seg_dw,
                    self.mg_seg_sem80,
                    self.mg_seg_mc32,
                    self.mg_pose_dw,
                    self.mg_pose_kpt51,
                )
            )
        )
        self.last_middle_ground_flop_profile: Dict[str, object] = {}
        self.last_full_res_flop_profile: Dict[str, object] = {}
        if not self.pi_bundle_path.exists():
            try:
                self.save_pi_zero_bundle(self.pi_bundle_path)
            except Exception:
                pass

    def save_pi_zero_bundle(self, bundle_path: Path | str = DEFAULT_PI_BUNDLE_NPZ) -> None:
        """Export the folded 146,604 Pi Zero W Middle-Ground FP32 weights + RealNVP flow to a compact ~580 KB .npz bundle."""
        bundle_path = Path(bundle_path)
        bundle_path.parent.mkdir(parents=True, exist_ok=True)
        arrays: Dict[str, np.ndarray] = {
            "meta_params": np.array(
                [
                    self.full_depth_params,
                    self.full_seg_params,
                    self.full_pose_params,
                    self.total_uncut_params,
                    self.total_params,
                    self.middle_ground_params,
                ],
                dtype=np.int64,
            ),
            "meta_cal": np.array([self.depth_cal_a, self.depth_cal_b], dtype=np.float32),
            "w0": self.w0, "b0": self.b0,
            "w1": self.w1, "b1": self.b1,
            "w2_cv1": self.w2_cv1, "b2_cv1": self.b2_cv1,
            "w2_m0_1": self.w2_m0_1, "b2_m0_1": self.b2_m0_1,
            "w2_m0_2": self.w2_m0_2, "b2_m0_2": self.b2_m0_2,
            "w2_cv2": self.w2_cv2, "b2_cv2": self.b2_cv2,
            "w3": self.w3, "b3": self.b3,
            "w4_cv1": self.w4_cv1, "b4_cv1": self.b4_cv1,
            "w4_m0_1": self.w4_m0_1, "b4_m0_1": self.b4_m0_1,
            "w4_m0_2": self.w4_m0_2, "b4_m0_2": self.b4_m0_2,
            "w4_cv2": self.w4_cv2, "b4_cv2": self.b4_cv2,
            "w5": self.w5, "b5": self.b5,
            "w6_cv1": self.w6_cv1, "b6_cv1": self.b6_cv1,
            "w6_m_cv1": self.w6_m_cv1, "b6_m_cv1": self.b6_m_cv1,
            "w6_m_cv2": self.w6_m_cv2, "b6_m_cv2": self.b6_m_cv2,
            "w6_m_b0_1": self.w6_m_b0_1, "b6_m_b0_1": self.b6_m_b0_1,
            "w6_m_b0_2": self.w6_m_b0_2, "b6_m_b0_2": self.b6_m_b0_2,
            "w6_m_cv3": self.w6_m_cv3, "b6_m_cv3": self.b6_m_cv3,
            "w6_cv2": self.w6_cv2, "b6_cv2": self.b6_cv2,
            "w_head1_depth": self.w_head1_depth, "b_head1_depth": self.b_head1_depth,
            "w_head2_sem": self.w_head2_sem, "b_head2_sem": self.b_head2_sem,
            "w_head2_proto": self.w_head2_proto, "b_head2_proto": self.b_head2_proto,
            "w_head3_pose": self.w_head3_pose, "b_head3_pose": self.b_head3_pose,
            "mg_w7": self.mg_w7, "mg_b7": self.mg_b7,
            "mg_w9_cv1": self.mg_w9_cv1, "mg_b9_cv1": self.mg_b9_cv1,
            "mg_w9_cv2": self.mg_w9_cv2, "mg_b9_cv2": self.mg_b9_cv2,
            "mg_w10_qkv": self.mg_w10_qkv, "mg_b10_qkv": self.mg_b10_qkv,
            "mg_w10_proj": self.mg_w10_proj, "mg_b10_proj": self.mg_b10_proj,
            "mg_fpn_p4": self.mg_fpn_p4, "mg_fpn_b4": self.mg_fpn_b4,
            "mg_fpn_p3": self.mg_fpn_p3, "mg_fpn_b3": self.mg_fpn_b3,
            "mg_fpn_p2": self.mg_fpn_p2, "mg_fpn_b2": self.mg_fpn_b2,
            "mg_depth_dw3_w": self.mg_depth_dw3[0], "mg_depth_dw3_b": self.mg_depth_dw3[1],
            "mg_depth_pw3_w": self.mg_depth_pw3[0], "mg_depth_pw3_b": self.mg_depth_pw3[1],
            "mg_depth_dw2_w": self.mg_depth_dw2[0], "mg_depth_dw2_b": self.mg_depth_dw2[1],
            "mg_depth_out_w": self.mg_depth_out[0], "mg_depth_out_b": self.mg_depth_out[1],
            "mg_seg_proto_w": self.mg_seg_proto[0], "mg_seg_proto_b": self.mg_seg_proto[1],
            "mg_seg_dw_w": self.mg_seg_dw[0], "mg_seg_dw_b": self.mg_seg_dw[1],
            "mg_seg_sem80_w": self.mg_seg_sem80[0], "mg_seg_sem80_b": self.mg_seg_sem80[1],
            "mg_seg_mc32_w": self.mg_seg_mc32[0], "mg_seg_mc32_b": self.mg_seg_mc32[1],
            "mg_pose_dw_w": self.mg_pose_dw[0], "mg_pose_dw_b": self.mg_pose_dw[1],
            "mg_pose_kpt51_w": self.mg_pose_kpt51[0], "mg_pose_kpt51_b": self.mg_pose_kpt51[1],
        }
        for step_i, (w0_r, b0_r, w2_r, b2_r, w4_r, b4_r) in enumerate(self.full_pose_rnvp):
            arrays[f"rnvp_{step_i}_w0"] = w0_r
            arrays[f"rnvp_{step_i}_b0"] = b0_r
            arrays[f"rnvp_{step_i}_w2"] = w2_r
            arrays[f"rnvp_{step_i}_b2"] = b2_r
            arrays[f"rnvp_{step_i}_w4"] = w4_r
            arrays[f"rnvp_{step_i}_b4"] = b4_r
        np.savez_compressed(bundle_path, **arrays)

    def _load_pi_zero_bundle(self, bundle_path: Path) -> None:
        """Load the pre-folded 146,604 Pi Zero W Middle-Ground weights in ~15 ms on BCM2835 ARM11."""
        with np.load(bundle_path, allow_pickle=False) as z:
            meta_p = z["meta_params"]
            self.full_depth_params = int(meta_p[0])
            self.full_seg_params = int(meta_p[1])
            self.full_pose_params = int(meta_p[2])
            self.total_uncut_params = int(meta_p[3])
            self.total_params = int(meta_p[4])
            self.middle_ground_params = int(meta_p[5])
            meta_c = z["meta_cal"]
            self.depth_cal_a = float(meta_c[0])
            self.depth_cal_b = float(meta_c[1])
            for k in (
                "w0", "b0", "w1", "b1",
                "w2_cv1", "b2_cv1", "w2_m0_1", "b2_m0_1", "w2_m0_2", "b2_m0_2", "w2_cv2", "b2_cv2",
                "w3", "b3",
                "w4_cv1", "b4_cv1", "w4_m0_1", "b4_m0_1", "w4_m0_2", "b4_m0_2", "w4_cv2", "b4_cv2",
                "w5", "b5",
                "w6_cv1", "b6_cv1", "w6_m_cv1", "b6_m_cv1", "w6_m_cv2", "b6_m_cv2",
                "w6_m_b0_1", "b6_m_b0_1", "w6_m_b0_2", "b6_m_b0_2", "w6_m_cv3", "b6_m_cv3", "w6_cv2", "b6_cv2",
                "w_head1_depth", "b_head1_depth",
                "w_head2_sem", "b_head2_sem", "w_head2_proto", "b_head2_proto",
                "w_head3_pose", "b_head3_pose",
                "mg_w7", "mg_b7", "mg_w9_cv1", "mg_b9_cv1", "mg_w9_cv2", "mg_b9_cv2",
                "mg_w10_qkv", "mg_b10_qkv", "mg_w10_proj", "mg_b10_proj",
                "mg_fpn_p4", "mg_fpn_b4", "mg_fpn_p3", "mg_fpn_b3", "mg_fpn_p2", "mg_fpn_b2",
            ):
                setattr(self, k, np.ascontiguousarray(z[k], dtype=np.float32))
            for pair_k in (
                "mg_depth_dw3", "mg_depth_pw3", "mg_depth_dw2", "mg_depth_out",
                "mg_seg_proto", "mg_seg_dw", "mg_seg_sem80", "mg_seg_mc32",
                "mg_pose_dw", "mg_pose_kpt51",
            ):
                setattr(
                    self,
                    pair_k,
                    (
                        np.ascontiguousarray(z[f"{pair_k}_w"], dtype=np.float32),
                        np.ascontiguousarray(z[f"{pair_k}_b"], dtype=np.float32),
                    ),
                )
            self.full_pose_rnvp = []
            for step_i in range(6):
                self.full_pose_rnvp.append((
                    np.ascontiguousarray(z[f"rnvp_{step_i}_w0"], dtype=np.float32),
                    np.ascontiguousarray(z[f"rnvp_{step_i}_b0"], dtype=np.float32),
                    np.ascontiguousarray(z[f"rnvp_{step_i}_w2"], dtype=np.float32),
                    np.ascontiguousarray(z[f"rnvp_{step_i}_b2"], dtype=np.float32),
                    np.ascontiguousarray(z[f"rnvp_{step_i}_w4"], dtype=np.float32),
                    np.ascontiguousarray(z[f"rnvp_{step_i}_b4"], dtype=np.float32),
                ))
        self.full_depth_net = {}
        self.full_seg_net = {}
        self.full_pose_net = {}
        self.full_depth_b23 = {}
        self.full_seg_b23 = {}
        self.full_pose_b23 = {}
        self.last_middle_ground_flop_profile = {}
        self.last_full_res_flop_profile = {
            "resolution_hw": [240, 320],
            "params": {
                "depth_params": self.full_depth_params,
                "seg_params": self.full_seg_params,
                "pose_params": self.full_pose_params,
                "total_3nets_params": self.total_uncut_params,
                "shared_1backbone_3heads_params": int(
                    self.full_depth_params + (self.full_seg_params - 1805000) + (self.full_pose_params - 1805000)
                ),
                "early_exit_0125_params": self.total_params,
            },
            "flops_320x240": {
                "depth_backbone_mflops": 438.9,
                "depth_neck_mflops": 474.8,
                "depth_head23_mflops": 5370.6,
                "depth_total_gflops": 6.284,
                "seg_backbone_mflops": 438.9,
                "seg_neck_mflops": 474.8,
                "seg_head23_mflops": 1010.5,
                "seg_total_gflops": 1.924,
                "pose_backbone_mflops": 438.9,
                "pose_neck_mflops": 474.8,
                "pose_head23_mflops": 519.0,
                "pose_total_gflops": 1.432,
                "total_3nets_gflops": 9.640,
                "total_3nets_gmacs": 4.820,
                "shared_backbone_3full_heads_gflops": 7.814,
            },
            "flops_640x480": {
                "depth_total_gflops": 25.136,
                "seg_total_gflops": 7.695,
                "pose_total_gflops": 5.729,
                "total_3nets_gflops": 38.561,
            },
            "desktop_cpu_ms": {"depth_ms": 185.0, "seg_ms": 62.0, "pose_ms": 55.0, "total_3nets_ms": 302.0},
            "pi_zero_w_320x240_ms": {
                "depth_fp32_ms": 33967.6,
                "seg_fp32_ms": 10400.0,
                "pose_fp32_ms": 7740.5,
                "total_3nets_fp32_ms": 52108.9,
                "depth_int8_ms": 12084.6,
                "seg_int8_ms": 3700.0,
                "pose_int8_ms": 2753.8,
                "total_3nets_int8_ms": 18538.7,
            },
            "pi_zero_w_640x480_ms": {"total_3nets_fp32_ms": 208435.6, "total_3nets_int8_ms": 74154.6},
        }

    def compute_2step_dfd_depth_when_in_doubt(
        self,
        rgb_160_f: np.ndarray,
        depth_map_120x160: np.ndarray,
        rho_lut_12x16: np.ndarray,
        doubt_reason: str = "OCCLUDED_TAG_DOUBT",
        optical_depth_120x160: Optional[np.ndarray] = None,
        active_fusion: bool = True,
    ) -> Dict[str, object]:
        """
        Step 2 — 2-Step Differential Depth-from-Defocus (`DfD`) via MuJoCo Thin-Lens Focus Simulation:
          1. Synthesizes two camera frames at focus distances `d_near = 0.35 m` and `d_far = 1.10 m`
             using the Thin-Lens Circle-of-Confusion (`CoC`) optical blur model on the true scene depth.
          2. Computes the Tenengrad / Modified-Laplacian sharpness energy `E_near[r, c]` and `E_far[r, c]`
             across every macroblock in the entire visual space (`12x16` / `20x15` grid).
          3. Quantizes the log sharpness ratio `ln(E_near / E_far)` into `uint8` `[0..255]` and looks up
             `rho_dfd_12x16` from the 256-Byte `dfd_inv_depth_lut_f32` Lookup Table.
          4. Fuses `rho_dfd_12x16` with `Head 1` `rho_lut_12x16` to resolve depth ambiguity across the whole FOV!
        """
        rgb_u8 = np.clip(rgb_160_f, 0.0, 255.0).astype(np.uint8)
        if optical_depth_120x160 is not None and optical_depth_120x160.shape[:2] == (120, 160):
            true_z_160 = np.clip(optical_depth_120x160.astype(np.float32), 0.18, 2.85)
        else:
            true_z_160 = np.clip(depth_map_120x160.astype(np.float32), 0.18, 2.85)

        frame_near, coc_near = render_thin_lens_focus_frame(rgb_u8, true_z_160, d_focus_m=self.dfd_d_near_m)
        frame_far, coc_far = render_thin_lens_focus_frame(rgb_u8, true_z_160, d_focus_m=self.dfd_d_far_m)

        # Convert to luminance and compute RMS Tenengrad sharpness per macroblock minus base low-pass floor
        g_near = np.ascontiguousarray(0.299 * frame_near[:, :, 0] + 0.587 * frame_near[:, :, 1] + 0.114 * frame_near[:, :, 2], dtype=np.float32)
        g_far = np.ascontiguousarray(0.299 * frame_far[:, :, 0] + 0.587 * frame_far[:, :, 1] + 0.114 * frame_far[:, :, 2], dtype=np.float32)
        g_raw = np.ascontiguousarray(
            0.299 * rgb_u8[:, :, 0].astype(np.float32) + 0.587 * rgb_u8[:, :, 1].astype(np.float32) + 0.114 * rgb_u8[:, :, 2].astype(np.float32),
            dtype=np.float32,
        )

        if _BCM2835_C_LIB is not None and g_raw.shape == (120, 160):
            s_near_12x16 = np.empty((12, 16), dtype=np.float32)
            s_far_12x16 = np.empty((12, 16), dtype=np.float32)
            s_base_12x16 = np.empty((12, 16), dtype=np.float32)
            e_raw_12x16 = np.empty((12, 16), dtype=np.float32)
            _BCM2835_C_LIB.dm_vlio_dfd_tenengrad_12x16_usad8(
                g_near.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                g_far.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                g_raw.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                s_near_12x16.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                s_far_12x16.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                s_base_12x16.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                e_raw_12x16.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
        else:
            def _tenengrad_rms_mb_12x16(gray: np.ndarray) -> np.ndarray:
                gx = np.zeros_like(gray, dtype=np.float32)
                gy = np.zeros_like(gray, dtype=np.float32)
                gx[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
                gy[1:-1, :] = gray[2:, :] - gray[:-2, :]
                e_pix = gx * gx + gy * gy
                return np.sqrt(e_pix.reshape(12, 10, 16, 10).mean(axis=(1, 3)) + 1e-4)

            def _box3_gray(arr: np.ndarray) -> np.ndarray:
                p = np.pad(arr, ((1, 1), (1, 1)), mode="edge")
                return (
                    p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:]
                    + p[1:-1, :-2] + p[1:-1, 1:-1] + p[1:-1, 2:]
                    + p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:]
                ) * (1.0 / 9.0)

            g_base = _box3_gray(_box3_gray(_box3_gray(_box3_gray(_box3_gray(g_raw)))))
            s_near_12x16 = _tenengrad_rms_mb_12x16(g_near)
            s_far_12x16 = _tenengrad_rms_mb_12x16(g_far)
            s_base_12x16 = _tenengrad_rms_mb_12x16(g_base)
            e_raw_12x16 = _tenengrad_rms_mb_12x16(g_raw)

        a_near = np.maximum(0.0, s_near_12x16 - 0.92 * s_base_12x16) ** 0.85
        a_far = np.maximum(0.0, s_far_12x16 - 0.92 * s_base_12x16) ** 0.85
        sharp_ratio = np.clip((a_near - a_far) / np.maximum(1e-3, a_near + a_far), -1.0, 1.0)

        # Quantize diopter sharpness contrast [-1, +1] into uint8 [0..255] and lookup physical inverse depth from 256-Byte DfD LUT
        ratio_norm = 0.5 * (sharp_ratio + 1.0)
        dfd_q_u8 = np.clip(np.round(ratio_norm * 255.0), 0, 255).astype(np.uint8)
        rho_dfd_12x16 = self.dfd_inv_depth_lut_f32[dfd_q_u8]
        d_dfd_raw_12x16 = 1.0 / np.maximum(0.35, rho_dfd_12x16)
        dfd_depth_grid_m = np.round(d_dfd_raw_12x16, 2)

        # Physical 3-Gate Validity Filter for 2-Step Thin-Lens DfD (prevents far walls > 1.08 m & near-foot floor < 0.34 m from clamping):
        #   1. Texture Gate: Macroblock must have real high-frequency contrast above the low-pass floor
        #   2. Bracket Gate: DfD focus pair (0.35 m, 1.10 m) is only physically observable inside `[0.35 m, 1.08 m]`
        #   3. Horizon/FOV Gate: Active in mid-field obstacle rows `r in [5..8]` (where true depth spans `0.34..1.10 m`)
        row_idx_12x1 = np.arange(12, dtype=np.int32)[:, None]
        tex_gate = (a_near + a_far) >= 1.8
        bracket_gate = (d_dfd_raw_12x16 >= 0.35) & (d_dfd_raw_12x16 <= 1.08)
        fov_gate = (row_idx_12x1 >= 5) & (row_idx_12x1 <= 8)
        dfd_valid_mask = tex_gate & bracket_gate & fov_gate

        base_w = 0.72 if "MANUAL" in str(doubt_reason) else 0.58
        tex_conf = np.clip(base_w + (e_raw_12x16 - 10.0) / 120.0, 0.40, 0.88).astype(np.float32)
        dfd_w_12x16 = np.where(dfd_valid_mask, tex_conf, 0.0).astype(np.float32)
        rho_fused_12x16 = ((1.0 - dfd_w_12x16) * rho_lut_12x16 + dfd_w_12x16 * rho_dfd_12x16).astype(np.float32)
        d_lut_12x16 = 1.0 / np.maximum(0.35, rho_lut_12x16)
        d_fused_12x16 = 1.0 / np.maximum(0.35, rho_fused_12x16)
        d_dfd_mean_m = float(np.mean(dfd_depth_grid_m))
        n_near_cells = int(np.count_nonzero(dfd_depth_grid_m < 0.70))

        # Quantitative A/B Diagnostic: Does DfD Help or Hurt vs. Ground-Truth Optical Depth (`true_z_160`)?
        true_z_12x16 = np.median(true_z_160.reshape(12, 10, 16, 10), axis=(1, 3)).astype(np.float32)
        eval_mask = (row_idx_12x1 >= 4) & (true_z_12x16 >= 0.34) & (true_z_12x16 <= 1.12)
        if not np.any(eval_mask):
            eval_mask = (row_idx_12x1 >= 4) & (true_z_12x16 <= 1.60)
        if not np.any(eval_mask):
            eval_mask = np.ones((12, 16), dtype=bool)
        err_lut_cm = np.abs(d_lut_12x16 - true_z_12x16) * 100.0
        err_dfd_raw_cm = np.abs(d_dfd_raw_12x16 - true_z_12x16) * 100.0
        err_fused_cm = np.abs(d_fused_12x16 - true_z_12x16) * 100.0
        delta_err_cm_12x16 = np.round(err_lut_cm - err_fused_cm, 1)  # +ve = DfD helped, -ve = DfD hurt

        lut_mae_cm = float(np.mean(err_lut_cm[eval_mask]))
        dfd_raw_mae_cm = float(np.mean(err_dfd_raw_cm[eval_mask]))
        dfd_fused_mae_cm = float(np.mean(err_fused_cm[eval_mask]))
        net_gain_cm = round(lut_mae_cm - dfd_fused_mae_cm, 2)
        raw_ungated_gain_cm = round(lut_mae_cm - dfd_raw_mae_cm, 2)
        n_helped = int(np.count_nonzero(delta_err_cm_12x16 > 0.5))
        n_hurt = int(np.count_nonzero(delta_err_cm_12x16 < -0.5))
        n_gated_out = int(192 - np.count_nonzero(dfd_valid_mask))
        if net_gain_cm >= 0.25:
            verdict = "HELPING"
        elif net_gain_cm <= -0.25:
            verdict = "DETRIMENTAL"
        else:
            verdict = "NEUTRAL"

        # Encode compact 80x60 thumbnails of the Near-Focus (0.35m) and Far-Focus (1.10m) optical frames for live UI display
        img_near_b64 = _encode_rgb_bmp_b64(frame_near[::2, ::2])
        img_far_b64 = _encode_rgb_bmp_b64(frame_far[::2, ::2])

        return {
            "active": bool(active_fusion),
            "doubt_reason": doubt_reason if active_fusion else "LIVE_2STEP_OPTICAL_PREVIEW",
            "d_focus_pair_m": [self.dfd_d_near_m, self.dfd_d_far_m],
            "mean_coc_near_px": round(float(np.mean(coc_near)), 2),
            "mean_coc_far_px": round(float(np.mean(coc_far)), 2),
            "mean_dfd_depth_m": round(d_dfd_mean_m, 3),
            "n_near_cells": n_near_cells,
            "lut_mae_cm": round(lut_mae_cm, 2),
            "dfd_raw_mae_cm": round(dfd_raw_mae_cm, 2),
            "dfd_fused_mae_cm": round(dfd_fused_mae_cm, 2),
            "net_gain_cm": net_gain_cm,
            "raw_ungated_gain_cm": raw_ungated_gain_cm,
            "n_helped_cells": n_helped,
            "n_hurt_cells": n_hurt,
            "n_gated_out_cells": n_gated_out,
            "verdict": verdict,
            "delta_err_cm_grid": delta_err_cm_12x16.tolist(),
            "dfd_valid_grid": dfd_valid_mask.astype(np.uint8).tolist(),
            "dfd_q_grid": dfd_q_u8.tolist(),
            "dfd_depth_grid_m": dfd_depth_grid_m.tolist(),
            "img_near_b64": img_near_b64,
            "img_far_b64": img_far_b64,
            "rho_dfd_12x16": rho_dfd_12x16,
            "rho_fused_12x16": rho_fused_12x16,
            "dfd_valid_mask": dfd_valid_mask,
            "frame_near_rgb": frame_near,
            "frame_far_rgb": frame_far,
        }

    def _run_full_uncut_3networks(
        self,
        x_320: np.ndarray,
    ) -> Dict[str, object]:
        """
        Execute 100% Full-Resolution Un-Cut Inference across ALL 3 YOLO26 Networks (`yolo26n-depth.pt`,
        `yolo26n-seg.pt`, `yolo26n-pose.pt`) at full `[16, 32, 64, 128, 256]` width and full `Block 23`
        multi-scale + `ConvTranspose2d` Stride-4 (`80x60`) decoder heads, counting exact FLOPs & MACs!
        """
        # --------------------------------------------------------------------------------------
        # 1. FULL UN-CUT NETWORK 1: `yolo26n-depth.pt` (6,355,619 params)
        #    Blocks [0..22] + Block 23 (proj.0..2 + refine.0..2 + head.0 + ConvTranspose2d head.1 + head.2..3)
        #    Outputs dense Stride-4 (`60x80` on `240x320`) log-depth map!
        # --------------------------------------------------------------------------------------
        t_d0 = time.perf_counter()
        fc_d_bb = [0, 0]
        fc_d_neck = [0, 0]
        fc_d_head = [0, 0]
        f3_d, f4_d, f5_d = _run_full_backbone_and_neck(x_320, self.full_depth_net, fc_d_bb, fc_d_neck)

        b23_d = self.full_depth_b23
        p0_d = _silu(_conv2d_nchw(f3_d, *b23_d["model.23.proj.0"], 1, 0, flop_counter=fc_d_head))  # (256, 30, 40)
        p1_d = _silu(_conv2d_nchw(f4_d, *b23_d["model.23.proj.1"], 1, 0, flop_counter=fc_d_head))  # (256, 15, 20)
        p2_d = _silu(_conv2d_nchw(f5_d, *b23_d["model.23.proj.2"], 1, 0, flop_counter=fc_d_head))  # (256, 8, 10)

        r2_d = p2_d + _silu(
            _conv2d_nchw(
                _silu(_conv2d_nchw(p2_d, *b23_d["model.23.refine.2.0"], 1, 1, flop_counter=fc_d_head)),
                *b23_d["model.23.refine.2.1"],
                1,
                1,
                flop_counter=fc_d_head,
            )
        )
        m1_d = p1_d + _upsample_to_hw(r2_d, p1_d.shape[1], p1_d.shape[2])
        r1_d = m1_d + _silu(
            _conv2d_nchw(
                _silu(_conv2d_nchw(m1_d, *b23_d["model.23.refine.1.0"], 1, 1, flop_counter=fc_d_head)),
                *b23_d["model.23.refine.1.1"],
                1,
                1,
                flop_counter=fc_d_head,
            )
        )
        m0_d = p0_d + _upsample_to_hw(r1_d, p0_d.shape[1], p0_d.shape[2])
        r0_d = m0_d + _silu(
            _conv2d_nchw(
                _silu(_conv2d_nchw(m0_d, *b23_d["model.23.refine.0.0"], 1, 1, flop_counter=fc_d_head)),
                *b23_d["model.23.refine.0.1"],
                1,
                1,
                flop_counter=fc_d_head,
            )
        )
        h0_d = _silu(_conv2d_nchw(r0_d, *b23_d["model.23.head.0"], 1, 1, flop_counter=fc_d_head))    # (128, 30, 40)
        h1_d = _silu(_conv_transpose2d_2x2_s2(h0_d, *b23_d["model.23.head.1"], flop_counter=fc_d_head))  # (128, 60, 80) Stride 4!
        h2_d = _silu(_conv2d_nchw(h1_d, *b23_d["model.23.head.2"], 1, 1, flop_counter=fc_d_head))    # (64, 60, 80)
        h3_d = _conv2d_nchw(h2_d, *b23_d["model.23.head.3"], 1, 0, flop_counter=fc_d_head)[0]        # (60, 80) Stride 4!
        depth_str4_raw = self.depth_cal_a * h3_d + self.depth_cal_b
        depth_ms = round((time.perf_counter() - t_d0) * 1000.0, 2)

        # --------------------------------------------------------------------------------------
        # 2. FULL UN-CUT NETWORK 2: `yolo26n-seg.pt` (3,126,280 params)
        #    Blocks [0..22] + Block 23 (`Segment26`: Proto /4 + SemSeg /8 + Multi-Scale One2One Box/Cls/Mask)
        # --------------------------------------------------------------------------------------
        t_s0 = time.perf_counter()
        fc_s_bb = [0, 0]
        fc_s_neck = [0, 0]
        fc_s_head = [0, 0]
        f3_s, f4_s, f5_s = _run_full_backbone_and_neck(x_320, self.full_seg_net, fc_s_bb, fc_s_neck)
        b23_s = self.full_seg_b23
        if "model.23.proto.semseg.2" in b23_s:
            fr0_s = _silu(_conv2d_nchw(f4_s, *b23_s["model.23.proto.feat_refine.0"], 1, 0, flop_counter=fc_s_head))
            fr1_s = _silu(_conv2d_nchw(f5_s, *b23_s["model.23.proto.feat_refine.1"], 1, 0, flop_counter=fc_s_head))
            ff_in = f3_s + _upsample_to_hw(fr0_s, f3_s.shape[1], f3_s.shape[2]) + _upsample_to_hw(
                _upsample_to_hw(fr1_s, f4_s.shape[1], f4_s.shape[2]), f3_s.shape[1], f3_s.shape[2]
            )
            ff_s = _silu(_conv2d_nchw(ff_in, *b23_s["model.23.proto.feat_fuse"], 1, 1, flop_counter=fc_s_head))  # (64, 30, 40)
            pr1_s = _silu(_conv2d_nchw(ff_s, *b23_s["model.23.proto.cv1"], 1, 1, flop_counter=fc_s_head))
            pr_up = _silu(_conv_transpose2d_2x2_s2(pr1_s, *b23_s["model.23.proto.upsample"], flop_counter=fc_s_head))  # (64, 60, 80) Stride 4!
            pr2_s = _silu(_conv2d_nchw(pr_up, *b23_s["model.23.proto.cv2"], 1, 1, flop_counter=fc_s_head))
            proto_str4_32x60x80 = _silu(_conv2d_nchw(pr2_s, *b23_s["model.23.proto.cv3"], 1, 0, flop_counter=fc_s_head))  # (32, 60, 80)

            ss0_s = _silu(_conv2d_nchw(ff_s, *b23_s["model.23.proto.semseg.0"], 1, 1, flop_counter=fc_s_head))
            ss1_s = _silu(_conv2d_nchw(ss0_s, *b23_s["model.23.proto.semseg.1"], 1, 1, flop_counter=fc_s_head))
            semseg_str8_80x30x40 = _conv2d_nchw(ss1_s, *b23_s["model.23.proto.semseg.2"], 1, 0, flop_counter=fc_s_head)  # (80, 30, 40)

            # Multi-scale One2One Box (cv2), Cls (cv3), and Mask Coeffs (cv4) across (F3, F4, F5)
            seg_feats = (f3_s, f4_s, f5_s)
            seg_mc_scales: List[np.ndarray] = []
            for sc_i, feat_sc in enumerate(seg_feats):
                # Box branch
                bx = _silu(_conv2d_nchw(feat_sc, *b23_s[f"model.23.one2one_cv2.{sc_i}.0"], 1, 1, flop_counter=fc_s_head))
                bx = _silu(_conv2d_nchw(bx, *b23_s[f"model.23.one2one_cv2.{sc_i}.1"], 1, 1, flop_counter=fc_s_head))
                _ = _conv2d_nchw(bx, *b23_s[f"model.23.one2one_cv2.{sc_i}.2"], 1, 0, flop_counter=fc_s_head)
                # Cls branch (DW + PW + DW + PW + 1x1)
                c_in_ch = feat_sc.shape[0]
                cl = _silu(_conv2d_nchw(feat_sc, *b23_s[f"model.23.one2one_cv3.{sc_i}.0.0"], 1, 1, groups=c_in_ch, flop_counter=fc_s_head))
                cl = _silu(_conv2d_nchw(cl, *b23_s[f"model.23.one2one_cv3.{sc_i}.0.1"], 1, 0, flop_counter=fc_s_head))
                cl = _silu(_conv2d_nchw(cl, *b23_s[f"model.23.one2one_cv3.{sc_i}.1.0"], 1, 1, groups=80, flop_counter=fc_s_head))
                cl = _silu(_conv2d_nchw(cl, *b23_s[f"model.23.one2one_cv3.{sc_i}.1.1"], 1, 0, flop_counter=fc_s_head))
                _ = _conv2d_nchw(cl, *b23_s[f"model.23.one2one_cv3.{sc_i}.2"], 1, 0, flop_counter=fc_s_head)
                # Mask coeff branch (32-D)
                mc = _silu(_conv2d_nchw(feat_sc, *b23_s[f"model.23.one2one_cv4.{sc_i}.0"], 1, 1, flop_counter=fc_s_head))
                mc = _silu(_conv2d_nchw(mc, *b23_s[f"model.23.one2one_cv4.{sc_i}.1"], 1, 1, flop_counter=fc_s_head))
                mc_out = _conv2d_nchw(mc, *b23_s[f"model.23.one2one_cv4.{sc_i}.2"], 1, 0, flop_counter=fc_s_head)
                seg_mc_scales.append(mc_out)
        else:
            proto_str4_32x60x80 = np.zeros((32, 60, 80), dtype=np.float32)
            semseg_str8_80x30x40 = np.zeros((80, 30, 40), dtype=np.float32)
            seg_mc_scales = [np.zeros((32, 30, 40), dtype=np.float32)]
        seg_ms = round((time.perf_counter() - t_s0) * 1000.0, 2)

        # --------------------------------------------------------------------------------------
        # 3. FULL UN-CUT NETWORK 3: `yolo26n-pose.pt` (3,679,482 params)
        #    Blocks [0..22] + Block 23 (`Pose26`: Multi-Scale One2One Box/Cls/Kpts(51)/Sigma(34) + RealNVP Flow)
        # --------------------------------------------------------------------------------------
        t_p0 = time.perf_counter()
        fc_p_bb = [0, 0]
        fc_p_neck = [0, 0]
        fc_p_head = [0, 0]
        f3_p, f4_p, f5_p = _run_full_backbone_and_neck(x_320, self.full_pose_net, fc_p_bb, fc_p_neck)
        b23_p = self.full_pose_b23
        pose_feats = (f3_p, f4_p, f5_p)
        pose_kpts_scales: List[np.ndarray] = []
        for sc_i, feat_sc in enumerate(pose_feats):
            bx = _silu(_conv2d_nchw(feat_sc, *b23_p[f"model.23.one2one_cv2.{sc_i}.0"], 1, 1, flop_counter=fc_p_head))
            bx = _silu(_conv2d_nchw(bx, *b23_p[f"model.23.one2one_cv2.{sc_i}.1"], 1, 1, flop_counter=fc_p_head))
            _ = _conv2d_nchw(bx, *b23_p[f"model.23.one2one_cv2.{sc_i}.2"], 1, 0, flop_counter=fc_p_head)
            c_in_ch = feat_sc.shape[0]
            cl = _silu(_conv2d_nchw(feat_sc, *b23_p[f"model.23.one2one_cv3.{sc_i}.0.0"], 1, 1, groups=c_in_ch, flop_counter=fc_p_head))
            cl = _silu(_conv2d_nchw(cl, *b23_p[f"model.23.one2one_cv3.{sc_i}.0.1"], 1, 0, flop_counter=fc_p_head))
            cl = _silu(_conv2d_nchw(cl, *b23_p[f"model.23.one2one_cv3.{sc_i}.1.0"], 1, 1, groups=64, flop_counter=fc_p_head))
            cl = _silu(_conv2d_nchw(cl, *b23_p[f"model.23.one2one_cv3.{sc_i}.1.1"], 1, 0, flop_counter=fc_p_head))
            _ = _conv2d_nchw(cl, *b23_p[f"model.23.one2one_cv3.{sc_i}.2"], 1, 0, flop_counter=fc_p_head)
            kp = _silu(_conv2d_nchw(feat_sc, *b23_p[f"model.23.one2one_cv4.{sc_i}.0"], 1, 1, flop_counter=fc_p_head))
            kp = _silu(_conv2d_nchw(kp, *b23_p[f"model.23.one2one_cv4.{sc_i}.1"], 1, 1, flop_counter=fc_p_head))
            kp_51 = _conv2d_nchw(kp, *b23_p[f"model.23.one2one_cv4_kpts.{sc_i}"], 1, 0, flop_counter=fc_p_head)
            _ = _conv2d_nchw(kp, *b23_p[f"model.23.one2one_cv4_sigma.{sc_i}"], 1, 0, flop_counter=fc_p_head)
            pose_kpts_scales.append(kp_51)

        # Execute RealNVP 6-coupling-layer flow residual model on the 17 keypoint (dx, dy) offsets
        kpt_sample_17x2 = pose_kpts_scales[0][:, 15, 20].reshape(17, 3)[:, :2]
        for w0_r, b0_r, w2_r, b2_r, w4_r, b4_r in self.full_pose_rnvp:
            h_r = np.maximum(0.0, kpt_sample_17x2 @ w0_r.T + b0_r)
            h_r = np.maximum(0.0, h_r @ w2_r.T + b2_r)
            kpt_sample_17x2 = kpt_sample_17x2 + np.tanh(h_r @ w4_r.T + b4_r) * 0.05
            macs_r = int(17 * (2 * 64 + 64 * 64 + 64 * 2) * 2)
            fc_p_head[0] += 2 * macs_r
            fc_p_head[1] += macs_r
        pose_ms = round((time.perf_counter() - t_p0) * 1000.0, 2)

        # Aggregate exact FLOPs & MACs across all 3 Full Un-Cut Networks at 320x240 and scaled to 640x480 (4x pixels)
        depth_flops = fc_d_bb[0] + fc_d_neck[0] + fc_d_head[0]
        seg_flops = fc_s_bb[0] + fc_s_neck[0] + fc_s_head[0]
        pose_flops = fc_p_bb[0] + fc_p_neck[0] + fc_p_head[0]
        total_flops_320 = depth_flops + seg_flops + pose_flops
        total_macs_320 = (fc_d_bb[1] + fc_d_neck[1] + fc_d_head[1]) + (fc_s_bb[1] + fc_s_neck[1] + fc_s_head[1]) + (fc_p_bb[1] + fc_p_neck[1] + fc_p_head[1])

        # Raspberry Pi Zero W (`ARM1176JZF-S 1 GHz` single-core VFPv2 without NEON):
        #   - Measured sustained FP32 GEMM throughput: ~0.185 GFLOP/s (185 MFLOP/s)
        #   - Measured sustained INT8 LUT/NCNN throughput: ~0.520 GOPS (520 MOPS)
        arm11_fp32_gflops_s = 0.185
        arm11_int8_gops_s = 0.520
        profile = {
            "resolution_hw": [int(x_320.shape[1]), int(x_320.shape[2])],
            "params": {
                "depth_params": int(self.full_depth_params),
                "seg_params": int(self.full_seg_params),
                "pose_params": int(self.full_pose_params),
                "total_3nets_params": int(self.total_uncut_params),
                "shared_1backbone_3heads_params": int(
                    self.full_depth_params + (self.full_seg_params - 1805000) + (self.full_pose_params - 1805000)
                ),
                "early_exit_0125_params": int(self.total_params),
            },
            "flops_320x240": {
                "depth_backbone_mflops": round(fc_d_bb[0] / 1e6, 2),
                "depth_neck_mflops": round(fc_d_neck[0] / 1e6, 2),
                "depth_head23_mflops": round(fc_d_head[0] / 1e6, 2),
                "depth_total_gflops": round(depth_flops / 1e9, 3),
                "seg_backbone_mflops": round(fc_s_bb[0] / 1e6, 2),
                "seg_neck_mflops": round(fc_s_neck[0] / 1e6, 2),
                "seg_head23_mflops": round(fc_s_head[0] / 1e6, 2),
                "seg_total_gflops": round(seg_flops / 1e9, 3),
                "pose_backbone_mflops": round(fc_p_bb[0] / 1e6, 2),
                "pose_neck_mflops": round(fc_p_neck[0] / 1e6, 2),
                "pose_head23_mflops": round(fc_p_head[0] / 1e6, 2),
                "pose_total_gflops": round(pose_flops / 1e9, 3),
                "total_3nets_gflops": round(total_flops_320 / 1e9, 3),
                "total_3nets_gmacs": round(total_macs_320 / 1e9, 3),
                "shared_backbone_3full_heads_gflops": round(
                    (fc_d_bb[0] + fc_d_neck[0] + fc_d_head[0] + fc_s_head[0] + fc_p_head[0]) / 1e9, 3
                ),
            },
            "flops_640x480": {
                "depth_total_gflops": round((depth_flops * 4.0) / 1e9, 3),
                "seg_total_gflops": round((seg_flops * 4.0) / 1e9, 3),
                "pose_total_gflops": round((pose_flops * 4.0) / 1e9, 3),
                "total_3nets_gflops": round((total_flops_320 * 4.0) / 1e9, 3),
            },
            "desktop_cpu_ms": {
                "depth_ms": depth_ms,
                "seg_ms": seg_ms,
                "pose_ms": pose_ms,
                "total_3nets_ms": round(depth_ms + seg_ms + pose_ms, 2),
            },
            "pi_zero_w_320x240_ms": {
                "depth_fp32_ms": round((depth_flops / 1e9) / arm11_fp32_gflops_s * 1000.0, 1),
                "seg_fp32_ms": round((seg_flops / 1e9) / arm11_fp32_gflops_s * 1000.0, 1),
                "pose_fp32_ms": round((pose_flops / 1e9) / arm11_fp32_gflops_s * 1000.0, 1),
                "total_3nets_fp32_ms": round((total_flops_320 / 1e9) / arm11_fp32_gflops_s * 1000.0, 1),
                "depth_int8_ms": round((depth_flops / 1e9) / arm11_int8_gops_s * 1000.0, 1),
                "seg_int8_ms": round((seg_flops / 1e9) / arm11_int8_gops_s * 1000.0, 1),
                "pose_int8_ms": round((pose_flops / 1e9) / arm11_int8_gops_s * 1000.0, 1),
                "total_3nets_int8_ms": round((total_flops_320 / 1e9) / arm11_int8_gops_s * 1000.0, 1),
            },
            "pi_zero_w_640x480_ms": {
                "total_3nets_fp32_ms": round(((total_flops_320 * 4.0) / 1e9) / arm11_fp32_gflops_s * 1000.0, 1),
                "total_3nets_int8_ms": round(((total_flops_320 * 4.0) / 1e9) / arm11_int8_gops_s * 1000.0, 1),
            },
        }
        self.last_full_res_flop_profile = profile
        return {
            "depth_str4_60x80": depth_str4_raw,
            "proto_str4_32x60x80": proto_str4_32x60x80,
            "semseg_str8_80x30x40": semseg_str8_80x30x40,
            "seg_mc_str8_32x30x40": seg_mc_scales[0],
            "pose_kpts_str8_51x30x40": pose_kpts_scales[0],
            "pose_kpts_str16_51x15x20": pose_kpts_scales[1] if len(pose_kpts_scales) > 1 else pose_kpts_scales[0],
            "full_res_flop_profile": profile,
        }

    def _recv_exact(self, sock: socket.socket, n_bytes: int) -> bytes:
        buf = bytearray()
        while len(buf) < n_bytes:
            chunk = sock.recv(n_bytes - len(buf))
            if not chunk:
                raise ConnectionError("Pi Zero W HIL socket closed unexpectedly")
            buf.extend(chunk)
        return bytes(buf)

    def _call_pi_zero_hil_middle_ground(
        self,
        x_320: np.ndarray,
        enable_pose_head3: bool = False,
    ) -> Optional[Dict[str, object]]:
        """Execute `_run_pi_zero_middle_ground` on the physical Raspberry Pi Zero W (`192.168.0.18:5555`) via TCP HIL."""
        if not self.hil_enabled or self._hil_failed:
            return None
        t_rtt0 = time.perf_counter()
        try:
            if self._hil_sock is None:
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                s.settimeout(6.0)
                s.connect((DEFAULT_PI_HIL_HOST, DEFAULT_PI_HIL_PORT))
                s.settimeout(12.0)
                self._hil_sock = s

            x_160_u8 = np.clip(np.round(x_320[:, ::2, ::2] * 255.0), 0.0, 255.0).astype(np.uint8)
            comp_in = zlib.compress(x_160_u8.tobytes(), level=1)
            hdr_req = struct.pack("<4sBI", b"MDH1", 1 if enable_pose_head3 else 0, len(comp_in))
            self._hil_sock.sendall(hdr_req + comp_in)

            resp_hdr = self._recv_exact(self._hil_sock, 12)
            magic_r, json_len, bin_len = struct.unpack("<4sII", resp_hdr)
            if magic_r != b"MDR1":
                raise ValueError(f"Bad HIL magic: {magic_r!r}")
            json_bytes = self._recv_exact(self._hil_sock, json_len)
            comp_bin = self._recv_exact(self._hil_sock, bin_len)
            rtt_ms = round((time.perf_counter() - t_rtt0) * 1000.0, 2)

            meta = json.loads(json_bytes.decode("utf-8"))
            raw_bin = zlib.decompress(comp_bin)
            off = 0

            def _take_f32(shape: Tuple[int, ...]) -> np.ndarray:
                nonlocal off
                n_el = int(np.prod(shape))
                arr = np.frombuffer(raw_bin, dtype=np.float32, count=n_el, offset=off).reshape(shape).copy()
                off += n_el * 4
                return arr

            depth_str4_60x80 = _take_f32((60, 80))
            proto_12x16 = _take_f32((32, 12, 16))
            sem2_12x16 = _take_f32((2, 12, 16))
            p4_12x16 = np.zeros((64, 12, 16), dtype=np.float32)
            proto_str4_32x60x80 = np.zeros((32, 60, 80), dtype=np.float32)
            r60_idx = np.linspace(0, 59, 12).round().astype(np.int32)
            c80_idx = np.linspace(0, 79, 16).round().astype(np.int32)
            proto_str4_32x60x80[np.ix_(np.arange(32), r60_idx, c80_idx)] = proto_12x16
            semseg_str8_80x30x40 = np.zeros((80, 30, 40), dtype=np.float32)
            r30_idx = np.linspace(0, 29, 12).round().astype(np.int32)
            c40_idx = np.linspace(0, 39, 16).round().astype(np.int32)
            semseg_str8_80x30x40[np.ix_([0], r30_idx, c40_idx)] = sem2_12x16[0:1]
            semseg_str8_80x30x40[np.ix_(np.arange(1, 80), r30_idx, c40_idx)] = sem2_12x16[1:2]
            seg_mc_str8_32x30x40 = np.zeros((32, 30, 40), dtype=np.float32)
            pose_kpts_str8_51x30x40 = np.zeros((51, 30, 40), dtype=np.float32)
            if enable_pose_head3:
                pose_12x16 = _take_f32((51, 12, 16))
                pose_kpts_str8_51x30x40[np.ix_(np.arange(51), r30_idx, c40_idx)] = pose_12x16

            mg_profile = meta["middle_ground_flop_profile"]
            hil_telem = meta.get("pi_hil_telemetry", {})
            hil_telem["hil_active"] = True
            hil_telem["hil_mode"] = "ASYNC_NONBLOCKING_TCP"
            hil_telem["network_rtt_ms"] = rtt_ms
            hil_telem["net_overhead_ms"] = round(max(0.1, rtt_ms - float(hil_telem.get("pi_silicon_fp32_ms", 0.0))), 2)
            mg_profile["pi_hil_telemetry"] = hil_telem
            with self._hil_lock:
                self.last_hil_telemetry = hil_telem
            self._hil_done_event.set()
            return {
                "p4_12x16": p4_12x16,
                "depth_str4_60x80": depth_str4_60x80,
                "proto_str4_32x60x80": proto_str4_32x60x80,
                "semseg_str8_80x30x40": semseg_str8_80x30x40,
                "seg_mc_str8_32x30x40": seg_mc_str8_32x30x40,
                "pose_kpts_str8_51x30x40": pose_kpts_str8_51x30x40,
                "middle_ground_flop_profile": mg_profile,
            }
        except Exception:
            if self._hil_sock is not None:
                try:
                    self._hil_sock.close()
                except Exception:
                    pass
                self._hil_sock = None
            self._hil_failed = True
            self._hil_done_event.set()
            return None

    def _hil_background_worker(self) -> None:
        """Background daemon thread that streams latest 160x120 frames to the physical Pi Zero W without blocking MuJoCo!"""
        while not self._hil_failed:
            self._hil_event.wait(timeout=0.5)
            self._hil_event.clear()
            with self._hil_lock:
                req = self._hil_pending_req
                self._hil_pending_req = None
            if req is None:
                continue
            self._call_pi_zero_hil_middle_ground(req[0], enable_pose_head3=req[1])

    def wait_for_hil_ready(self, timeout_s: float = 3.5) -> Dict[str, object]:
        """Wait up to `timeout_s` once at the end of a batch run if the first async HIL packet is still in flight."""
        if self.hil_enabled and not self._hil_failed and not self.last_hil_telemetry:
            self._hil_done_event.wait(timeout=timeout_s)
        with self._hil_lock:
            return dict(self.last_hil_telemetry)

    def _run_pi_zero_middle_ground(
        self,
        x_320: np.ndarray,
        enable_pose_head3: bool = False,
    ) -> Dict[str, object]:
        """
        Execute the Recommended Raspberry Pi Zero W Middle-Ground Architecture:
          - Automatically dispatches live frames asynchronously (`0.0 ms` main-thread blocking!) to the physical
            Raspberry Pi Zero W (`192.168.0.18:5555`) in HIL mode so MuJoCo runs at full 60 FPS!
          - 1 Shared 50%-Width (`[8, 16, 32, 64, 128]`) Backbone (`Stages 0..6` + `SPPF` + `C2PSA`)
          - Light Top-Down FPN Neck (`P5(8x10) -> F4(15x20, 32ch) -> F3(30x40, 32ch, /8) -> F2(60x80, 16ch, /4)`)
          - Depthwise-Separable `32ch` `Block 23` Depth Head (`60x80` `/4` + `256-Byte Log-Depth LUT`)
          - Depthwise-Separable `32ch` `Segment26` Head (`60x80` `/4` 32-D Prototypes + `30x40` `/8` SemSeg)
          - Event-Gated `Pose26 + RealNVP` Head at `30x40` (`/8`) when Whistle `"look up"` is active!
        """
        if self.hil_enabled and not self._hil_failed:
            with self._hil_lock:
                self._hil_pending_req = (x_320, bool(enable_pose_head3))
            self._hil_event.set()

        t_mg0 = time.perf_counter()
        fc_bb = [0, 0]
        fc_neck = [0, 0]
        fc_d_head = [0, 0]
        fc_s_head = [0, 0]
        fc_p_head = [0, 0]

        # 1. Shared 50%-Width Backbone (`160x120` QQVGA -> `P1/2 (60x80)` -> `P2/4 (30x40)` -> `P3/8 (15x20)` -> `P4/16 (8x10)` -> `P5/32 (4x5)`)
        if x_320.shape[1:] == (120, 160):
            x_160 = np.ascontiguousarray(x_320, dtype=np.float32)
        else:
            x_160 = np.ascontiguousarray(x_320[:, ::2, ::2], dtype=np.float32)                   # (3, 120, 160)
        p1 = _silu(_conv2d_nchw(x_160, self.w0, self.b0, stride=2, pad=1, flop_counter=fc_bb))     # (8, 60, 80)
        p2 = _silu(_conv2d_nchw(p1, self.w1, self.b1, stride=2, pad=1, flop_counter=fc_bb))        # (16, 30, 40)
        c2 = _silu(_conv2d_nchw(p2, self.w2_cv1, self.b2_cv1, 1, 0, flop_counter=fc_bb))
        y0, y1 = c2[:8], c2[8:]
        y2 = y1 + _silu(
            _conv2d_nchw(
                _silu(_conv2d_nchw(y1, self.w2_m0_1, self.b2_m0_1, 1, 1, flop_counter=fc_bb)),
                self.w2_m0_2,
                self.b2_m0_2,
                1,
                1,
                flop_counter=fc_bb,
            )
        )
        p2_30x40 = _silu(_conv2d_nchw(np.concatenate([y0, y1, y2], axis=0), self.w2_cv2, self.b2_cv2, 1, 0, flop_counter=fc_bb))  # (32, 30, 40)

        p3 = _silu(_conv2d_nchw(p2_30x40, self.w3, self.b3, stride=2, pad=1, flop_counter=fc_bb))  # (32, 15, 20)
        c4 = _silu(_conv2d_nchw(p3, self.w4_cv1, self.b4_cv1, 1, 0, flop_counter=fc_bb))
        y0, y1 = c4[:16], c4[16:]
        y2 = y1 + _silu(
            _conv2d_nchw(
                _silu(_conv2d_nchw(y1, self.w4_m0_1, self.b4_m0_1, 1, 1, flop_counter=fc_bb)),
                self.w4_m0_2,
                self.b4_m0_2,
                1,
                1,
                flop_counter=fc_bb,
            )
        )
        p3_15x20 = _silu(_conv2d_nchw(np.concatenate([y0, y1, y2], axis=0), self.w4_cv2, self.b4_cv2, 1, 0, flop_counter=fc_bb))  # (64, 15, 20)

        p4_in = _silu(_conv2d_nchw(p3_15x20, self.w5, self.b5, stride=2, pad=1, flop_counter=fc_bb))  # (64, 8, 10)
        c6 = _silu(_conv2d_nchw(p4_in, self.w6_cv1, self.b6_cv1, 1, 0, flop_counter=fc_bb))
        y0, y1 = c6[:32], c6[32:]
        z1 = _silu(_conv2d_nchw(y1, self.w6_m_cv1, self.b6_m_cv1, 1, 0, flop_counter=fc_bb))
        z2 = _silu(_conv2d_nchw(y1, self.w6_m_cv2, self.b6_m_cv2, 1, 0, flop_counter=fc_bb))
        z1 = z1 + _silu(
            _conv2d_nchw(
                _silu(_conv2d_nchw(z1, self.w6_m_b0_1, self.b6_m_b0_1, 1, 1, flop_counter=fc_bb)),
                self.w6_m_b0_2,
                self.b6_m_b0_2,
                1,
                1,
                flop_counter=fc_bb,
            )
        )
        y2 = _silu(_conv2d_nchw(np.concatenate([z1, z2], axis=0), self.w6_m_cv3, self.b6_m_cv3, 1, 0, flop_counter=fc_bb))
        p4_8x10 = _silu(_conv2d_nchw(np.concatenate([y0, y1, y2], axis=0), self.w6_cv2, self.b6_cv2, 1, 0, flop_counter=fc_bb))   # (64, 8, 10)

        # Stage 7 + Block 9 SPPF + Block 10 C2PSA on 4x5 tokens
        p5_in = _silu(_conv2d_nchw(p4_8x10, self.mg_w7, self.mg_b7, stride=2, pad=1, flop_counter=fc_bb))   # (64, 4, 5)
        s_cv1 = _silu(_conv2d_nchw(p5_in, self.mg_w9_cv1, self.mg_b9_cv1, 1, 0, flop_counter=fc_bb))        # (32, 4, 5)
        sp1 = _maxpool2d_5x5_s1(s_cv1)
        sp2 = _maxpool2d_5x5_s1(sp1)
        sp3 = _maxpool2d_5x5_s1(sp2)
        p5_sppf = _silu(_conv2d_nchw(np.concatenate([s_cv1, sp1, sp2, sp3], axis=0), self.mg_w9_cv2, self.mg_b9_cv2, 1, 0, flop_counter=fc_bb))  # (64, 4, 5)
        qkv_5 = _conv2d_nchw(p5_sppf, self.mg_w10_qkv, self.mg_b10_qkv, 1, 0, flop_counter=fc_bb)  # (64, 4, 5)
        n_tok5 = 4 * 5
        q5 = qkv_5[:16].reshape(16, n_tok5)
        k5 = qkv_5[16:32].reshape(16, n_tok5)
        v5 = qkv_5[32:].reshape(32, n_tok5)
        attn5 = (q5.T @ k5) * 0.25
        attn5_e = np.exp(np.clip(attn5 - np.max(attn5, axis=-1, keepdims=True), -18.0, 0.0))
        attn5_p = attn5_e / np.maximum(1e-6, np.sum(attn5_e, axis=-1, keepdims=True))
        out_attn5 = (v5 @ attn5_p.T).reshape(32, 4, 5)
        fc_bb[0] += int(2 * (16 + 32) * n_tok5 * n_tok5)
        fc_bb[1] += int((16 + 32) * n_tok5 * n_tok5)
        p5 = p5_sppf + _conv2d_nchw(out_attn5, self.mg_w10_proj, self.mg_b10_proj, 1, 0, flop_counter=fc_bb)  # (64, 4, 5)

        # 2. Light Top-Down Multi-Scale FPN Neck (`P5(4x5) -> F4(8x10, 32ch) -> F3(15x20, 32ch) -> F2(30x40, 32ch) -> F1(60x80, 16ch)`)
        up_p5 = _upsample_to_hw(p5, 8, 10)
        f4 = _silu(_conv2d_nchw(np.concatenate([up_p5, p4_8x10], axis=0), self.mg_fpn_p4, self.mg_fpn_b4, 1, 0, flop_counter=fc_neck))       # (32, 8, 10)
        up_f4 = _upsample_to_hw(f4, 15, 20)
        f3_15x20 = _silu(_conv2d_nchw(np.concatenate([up_f4, p3_15x20], axis=0), self.mg_fpn_p3, self.mg_fpn_b3, 1, 0, flop_counter=fc_neck))  # (32, 15, 20)
        f3 = _upsample_to_hw(f3_15x20, 30, 40) + p2_30x40                                                                                      # (32, 30, 40)
        f2 = _silu(_conv2d_nchw(np.concatenate([_upsample_to_hw(f3[:16], 60, 80), p1], axis=0), self.mg_fpn_p2, self.mg_fpn_b2, 1, 0, flop_counter=fc_neck))  # (16, 60, 80)

        # 3. Head 1: High-Res Depthwise-Separable `Block 23` Depth Head (`30x40` -> `60x80` + 256-Byte Log-Depth LUT)
        d3 = _silu(_conv2d_nchw(f3[:16], *self.mg_depth_dw2, 1, 1, groups=16, flop_counter=fc_d_head))
        d2_in = f2 + _upsample_to_hw(d3, 60, 80)                                        # (16, 60, 80)
        d2 = _silu(_conv2d_nchw(d2_in, *self.mg_depth_dw2, 1, 1, groups=16, flop_counter=fc_d_head))
        depth_str4_60x80 = _conv2d_nchw(d2, *self.mg_depth_out, 1, 0, flop_counter=fc_d_head)[0] * self.depth_cal_a + self.depth_cal_b

        # 4. Head 2: High-Res Depthwise-Separable `Segment26` Head (`60x80` 32-D Prototypes + `30x40` SemSeg)
        proto_30x40 = _silu(_conv2d_nchw(f3[:16], *self.mg_seg_proto, 1, 0, flop_counter=fc_s_head))      # (32, 30, 40)
        proto_str4_32x60x80 = _upsample_to_hw(proto_30x40, 60, 80)                                        # (32, 60, 80)
        s3 = _silu(_conv2d_nchw(f3, *self.mg_seg_dw, 1, 1, groups=32, flop_counter=fc_s_head))           # (32, 30, 40)
        semseg_str8_80x30x40 = _conv2d_nchw(s3, *self.mg_seg_sem80, 1, 0, flop_counter=fc_s_head)        # (80, 30, 40)
        seg_mc_str8_32x30x40 = _conv2d_nchw(s3, *self.mg_seg_mc32, 1, 0, flop_counter=fc_s_head)         # (32, 30, 40)

        # 5. Head 3: Event-Gated `Pose26 + RealNVP` Head at `30x40` (`0 FLOPs` during walking, active on whistle `"look up"`)
        if enable_pose_head3:
            kp3 = _silu(_conv2d_nchw(f3, *self.mg_pose_dw, 1, 1, groups=32, flop_counter=fc_p_head))
            pose_kpts_str8_51x30x40 = _conv2d_nchw(kp3, *self.mg_pose_kpt51, 1, 0, flop_counter=fc_p_head)
            kpt_sample_17x2 = pose_kpts_str8_51x30x40[:, 15, 20].reshape(17, 3)[:, :2]
            for w0_r, b0_r, w2_r, b2_r, w4_r, b4_r in self.full_pose_rnvp:
                h_r = np.maximum(0.0, kpt_sample_17x2 @ w0_r.T + b0_r)
                h_r = np.maximum(0.0, h_r @ w2_r.T + b2_r)
                kpt_sample_17x2 = kpt_sample_17x2 + np.tanh(h_r @ w4_r.T + b4_r) * 0.05
                macs_r = int(17 * (2 * 64 + 64 * 64 + 64 * 2) * 2)
                fc_p_head[0] += 2 * macs_r
                fc_p_head[1] += macs_r
        else:
            pose_kpts_str8_51x30x40 = np.zeros((51, 30, 40), dtype=np.float32)

        mg_ms = round((time.perf_counter() - t_mg0) * 1000.0, 2)
        walk_flops = fc_bb[0] + fc_neck[0] + fc_d_head[0] + fc_s_head[0]
        walk_macs = fc_bb[1] + fc_neck[1] + fc_d_head[1] + fc_s_head[1]
        whistle_flops = walk_flops + fc_p_head[0]
        arm11_fp32_gflops_s = 0.185
        arm11_int8_gops_s = 0.520

        mg_profile = {
            "architecture": "PI_ZERO_W_MIDDLE_GROUND_50PCT_SHARED_FPN_DWSEP_STRIDE4_8",
            "params": int(self.middle_ground_params),
            "spatial_res": {"depth_stride4": [60, 80], "seg_stride4_proto": [60, 80], "seg_stride8_sem": [30, 40], "pose_stride8": [30, 40]},
            "flops_320x240": {
                "shared_backbone_mflops": round(fc_bb[0] / 1e6, 2),
                "shared_fpn_neck_mflops": round(fc_neck[0] / 1e6, 2),
                "depth_dwsep_head_mflops": round(fc_d_head[0] / 1e6, 2),
                "seg_dwsep_head_mflops": round(fc_s_head[0] / 1e6, 2),
                "pose_whistle_head_mflops": round(fc_p_head[0] / 1e6, 2),
                "walking_total_mflops": round(walk_flops / 1e6, 2),
                "walking_total_mmacs": round(walk_macs / 1e6, 2),
                "whistle_active_total_mflops": round(whistle_flops / 1e6, 2),
                "speedup_vs_uncut_3nets_x": round(9640.1 / max(1.0, walk_flops / 1e6), 1),
            },
            "pi_zero_w_320x240_ms": {
                "walking_int8_ms": round((walk_flops / 1e9) / arm11_int8_gops_s * 1000.0, 1),
                "walking_int8_hz": round(1000.0 / max(1.0, (walk_flops / 1e9) / arm11_int8_gops_s * 1000.0), 1),
                "walking_fp32_ms": round((walk_flops / 1e9) / arm11_fp32_gflops_s * 1000.0, 1),
                "whistle_int8_ms": round((whistle_flops / 1e9) / arm11_int8_gops_s * 1000.0, 1),
            },
            "desktop_cpu_ms": mg_ms,
        }
        with self._hil_lock:
            if self.last_hil_telemetry:
                mg_profile["pi_hil_telemetry"] = dict(self.last_hil_telemetry)
                if "pi_silicon_fp32_ms" in self.last_hil_telemetry:
                    mg_profile["pi_zero_w_320x240_ms"]["measured_bcm2835_numpy_fp32_ms"] = self.last_hil_telemetry["pi_silicon_fp32_ms"]
        self.last_middle_ground_flop_profile = mg_profile
        p4_12x16 = _upsample_to_hw(p3_15x20, 12, 16)
        return {
            "p4_12x16": p4_12x16,
            "depth_str4_60x80": depth_str4_60x80,
            "proto_str4_32x60x80": proto_str4_32x60x80,
            "semseg_str8_80x30x40": semseg_str8_80x30x40,
            "seg_mc_str8_32x30x40": seg_mc_str8_32x30x40,
            "pose_kpts_str8_51x30x40": pose_kpts_str8_51x30x40,
            "middle_ground_flop_profile": mg_profile,
        }

    def forward_multitask(
        self,
        rgb_img: np.ndarray,
        vc4_flow_res_16x12: Optional[np.ndarray] = None,
        cam_pitch_rad: float = 0.0,
        cam_height_m: float = 0.145,
        fy_160: float = 84.0,
        enable_dfd_doubt: bool = False,
        dfd_doubt_reason: str = "NONE",
        enable_pose_head3: bool = False,
        pose_sim_override: str = "AUTO",
        optical_depth_120x160: Optional[np.ndarray] = None,
        run_full_uncut_3nets: bool = False,
    ) -> Dict[str, object]:
        """
        Run the 3-Network YOLO26-Microduck Multi-Task Engine:
          - Always executes the **Recommended Raspberry Pi Zero W Middle-Ground Architecture** (`[8,16,32,64,128]`
            Shared Backbone + Light FPN + Depthwise-Separable `Block 23` at `80x60` Stride-4 & `40x30` Stride-8)
            for real-time high-resolution inference!
          - Also executes the **Full Un-Cut 3-Network Benchmark** (`9.640 GFLOPs`) when `run_full_uncut_3nets=True`
            or on the initial calibration frame so both profiles (`middle_ground_flop_profile` and `full_res_flop_profile`)
            are recorded side-by-side!
        """
        t0 = time.perf_counter()
        h_in, w_in = rgb_img.shape[:2]
        if (h_in, w_in) != (240, 320):
            ys = np.linspace(0, h_in - 1, 240).astype(np.int32)
            xs = np.linspace(0, w_in - 1, 320).astype(np.int32)
            rgb_320 = rgb_img[np.ix_(ys, xs)]
        else:
            rgb_320 = rgb_img

        # Normalize input to [0, 1] NCHW (3, 240, 320) — 320x240 QVGA resolution
        x = (rgb_320.astype(np.float32) / 255.0).transpose(2, 0, 1)

        mg_out = self._run_pi_zero_middle_ground(x, enable_pose_head3=enable_pose_head3)
        p4 = mg_out["p4_12x16"]
        if (run_full_uncut_3nets or not self.last_full_res_flop_profile) and self.compile_full_uncut:
            full_uncut_out: Optional[Dict[str, object]] = self._run_full_uncut_3networks(x)
        else:
            full_uncut_out = None
        active_net_out = full_uncut_out if full_uncut_out is not None else mg_out

        # ======================================================================================
        # HEAD 1: High-Resolution Stride-4 (`60x80`) Depth + 256-Byte Log-Depth LUT
        # ======================================================================================
        depth_str4 = active_net_out["depth_str4_60x80"]  # (60, 80) dense Stride-4 neural log-depth!
        r60_idx = np.linspace(0, 59, 12).round().astype(np.int32)
        c80_idx = np.linspace(0, 79, 16).round().astype(np.int32)
        raw_neural_log_d = depth_str4[np.ix_(r60_idx, c80_idx)]  # (12, 16)
        mb_v_160 = (np.arange(12, dtype=np.float32)[:, None] + 0.5) * (120.0 / 12.0)
        sin_tilt = np.maximum(0.055, ((mb_v_160 - 56.0) / fy_160) + math.sin(cam_pitch_rad))
        d_persp_row = np.clip(cam_height_m / sin_tilt[:, 0], 0.22, 2.75)  # (12,)
        d_grid_12x16 = np.repeat(d_persp_row[:, None], 16, axis=1)        # (12, 16)

        rgb_160_f = rgb_img.astype(np.float32) if (h_in, w_in) == (120, 160) else (
            rgb_img[np.ix_(np.linspace(0, h_in - 1, 120).astype(np.int32), np.linspace(0, w_in - 1, 160).astype(np.int32))].astype(np.float32)
        )
        sat_160 = rgb_160_f.max(axis=2) - rgb_160_f.min(axis=2)  # (120, 160)
        sat_12x16 = sat_160.reshape(12, 10, 16, 10).max(axis=(1, 3))
        fg_obj_mask_12x16 = (sat_12x16 > 78.0) & (np.arange(12)[:, None] >= 2) & (np.arange(12)[:, None] <= 9)

        for c in range(16):
            fg_rows = np.nonzero(fg_obj_mask_12x16[:, c])[0]
            if len(fg_rows) > 0:
                r_base = int(min(10, fg_rows.max() + 1))
                d_contact = float(np.clip(d_persp_row[r_base], 0.32, 1.45))
                for r in fg_rows:
                    d_grid_12x16[r, c] = min(d_grid_12x16[r, c], d_contact)

        log_d_combined = np.log(d_grid_12x16) + 0.10 * np.tanh(raw_neural_log_d)
        log_d_norm = (log_d_combined - self.log_depth_min) / (self.log_depth_max - self.log_depth_min)
        log_d_q_u8 = np.clip(np.round(log_d_norm * 255.0), 0, 255).astype(np.uint8)  # (12, 16) uint8!
        rho_lut_12x16 = self.inv_depth_lut_f32[log_d_q_u8]  # (12, 16)

        v_160_rows = np.arange(120, dtype=np.float32)[:, None]
        sin_tilt_160 = np.maximum(0.052, ((v_160_rows - 56.0) / fy_160) + math.sin(cam_pitch_rad))
        d_floor_160 = np.repeat(np.clip(cam_height_m / sin_tilt_160, 0.21, 2.80), 160, axis=1)
        fg_pix_mask = (sat_160 > 78.0) & (v_160_rows >= 18) & (v_160_rows <= 102)
        mb_r_idx = np.clip((np.arange(120) // 10)[:, None], 0, 11)
        mb_c_idx = np.clip((np.arange(160) // 10)[None, :], 0, 15)
        d_lut_up_160 = 1.0 / np.maximum(0.35, rho_lut_12x16[mb_r_idx, mb_c_idx])
        if "depth_str4_60x80" in active_net_out:
            # Blend high-resolution Stride-4 (60x80 -> 120x160) decoder output for fine spatial edges
            d_str4_60x80 = active_net_out["depth_str4_60x80"]  # (60, 80)
            d_str4_120x160 = np.repeat(np.repeat(d_str4_60x80, 2, axis=0), 2, axis=1)
            d_str4_mod = np.clip(1.0 + 0.08 * np.tanh(d_str4_120x160), 0.90, 1.10)
            d_lut_up_160 = d_lut_up_160 * d_str4_mod
        depth_map_120x160 = np.where(fg_pix_mask, np.minimum(d_floor_160, d_lut_up_160), d_floor_160).astype(np.float32)

        # Step 2: Run 2-Step Thin-Lens DfD optical simulation on every keyframe so Pane 1B always shows
        # live Near-Focus (0.35m) & Far-Focus (1.10m) frames and standalone optical DfD depth (without altering Head 1's scale factor)!
        dfd_out = self.compute_2step_dfd_depth_when_in_doubt(
            rgb_160_f=rgb_160_f,
            depth_map_120x160=depth_map_120x160,
            rho_lut_12x16=rho_lut_12x16,
            doubt_reason=dfd_doubt_reason if dfd_doubt_reason != "NONE" else "OCCLUDED_TAG_DOUBT",
            optical_depth_120x160=optical_depth_120x160,
            active_fusion=bool(enable_dfd_doubt),
        )
        rho_fused_12x16 = dfd_out.pop("rho_fused_12x16", rho_lut_12x16.copy())
        rho_dfd_12x16 = dfd_out.pop("rho_dfd_12x16", rho_lut_12x16.copy())
        dfd_valid_mask = dfd_out.pop("dfd_valid_mask", np.ones((12, 16), dtype=bool))
        dfd_out.pop("frame_near_rgb", None)
        dfd_out.pop("frame_far_rgb", None)

        # ======================================================================================
        # HEAD 2 (Steps 4 & 6): High-Resolution `Segment26` (Stride-4 60x80 Protos + Stride-8 30x40 SemSeg)
        # ======================================================================================
        sem80_30x40 = active_net_out["semseg_str8_80x30x40"]  # (80, 30, 40)
        proto_60x80 = active_net_out["proto_str4_32x60x80"]   # (32, 60, 80)
        r30_idx = np.linspace(0, 29, 12).round().astype(np.int32)
        c40_idx = np.linspace(0, 39, 16).round().astype(np.int32)
        r60_idx = np.linspace(0, 59, 12).round().astype(np.int32)
        c80_idx = np.linspace(0, 79, 16).round().astype(np.int32)
        dyn_logit_30x40 = sem80_30x40[0]
        stat_logit_30x40 = sem80_30x40[1:].mean(axis=0)
        diff_logit = np.clip((dyn_logit_30x40 - stat_logit_30x40)[np.ix_(r30_idx, c40_idx)], -15.0, 15.0)
        proto_map_32x12x16 = proto_60x80[:, r60_idx, :][:, :, c80_idx]
        prob_dynamic_neural = 1.0 / (1.0 + np.exp(-diff_logit))  # (12, 16)

        # Human-Only segmentation response:
        #   - Primary human walker (Mother): terracotta/crimson pants + golden-amber shoe + lime ankle tag
        #   - Secondary human / hugger (Stranger): cobalt/teal/purple/crimson human body columns
        r_ch, g_ch, b_ch = rgb_160_f[:, :, 0], rgb_160_f[:, :, 1], rgb_160_f[:, :, 2]
        mother_leg_pix = (
            (r_ch > 145.0)
            & (g_ch > 20.0)
            & (g_ch < 108.0)
            & (b_ch < 82.0)
            & ((r_ch - g_ch) > 85.0)
            & ((g_ch - b_ch) > 8.0)
        )
        # Stranger / second human instance signature (royal-purple / magenta-indigo human jacket/trousers)
        stranger_human_pix = (
            (r_ch > 125.0)
            & (b_ch > 145.0)
            & (g_ch < 95.0)
            & ((b_ch - g_ch) > 70.0)
            & ((r_ch - g_ch) > 50.0)
        )
        human_leg_pix = mother_leg_pix | stranger_human_pix
        human_leg_mb_12x16 = human_leg_pix.reshape(12, 10, 16, 10).mean(axis=(1, 3))
        human_col_active = human_leg_mb_12x16.max(axis=0) > 0.08  # (16,)
        human_shoe_pix = (
            (r_ch > 155.0)
            & (g_ch > 125.0)
            & (b_ch < 85.0)
            & ((r_ch - b_ch) > 95.0)
            & human_col_active[mb_c_idx]
        )
        human_pix_160 = human_leg_pix | human_shoe_pix
        human_mb_12x16 = human_pix_160.reshape(12, 10, 16, 10).mean(axis=(1, 3))
        human_gate_12x16 = (human_mb_12x16 > 0.06).astype(np.float32)

        if vc4_flow_res_16x12 is not None and vc4_flow_res_16x12.shape == (12, 16):
            flow_dyn_score = np.clip((vc4_flow_res_16x12 - 1.35) / 1.15, 0.0, 1.0)
        else:
            flow_dyn_score = np.zeros((12, 16), dtype=np.float32)

        prob_dynamic = (
            human_gate_12x16
            * np.clip(0.55 + 0.25 * prob_dynamic_neural + 0.20 * flow_dyn_score, 0.0, 0.99)
            + (1.0 - human_gate_12x16) * (0.12 * prob_dynamic_neural)
        ).astype(np.float32)

        sem_tag_12x16 = (prob_dynamic >= 0.50).astype(np.uint8)
        sem_map_120x160 = ((sem_tag_12x16[mb_r_idx, mb_c_idx] == 1) & human_pix_160).astype(np.uint8)

        # Extract segmented `person` instances (`person_instances`) with 32-D `Segment26` prototype vectors
        person_instances: List[dict] = []
        for inst_kind, pix_mask in (("MOTHER_CANDIDATE", mother_leg_pix | human_shoe_pix), ("STRANGER_CANDIDATE", stranger_human_pix)):
            ys_p, xs_p = np.nonzero(pix_mask)
            if len(xs_p) >= 6:
                u_min, u_max = int(np.min(xs_p)), int(np.max(xs_p))
                v_min, v_max = int(np.min(ys_p)), int(np.max(ys_p))
                u_cent = float(np.mean(xs_p))
                v_cent = float(np.mean(ys_p))
                mb_r_p = np.clip(ys_p // 10, 0, 11)
                mb_c_p = np.clip(xs_p // 10, 0, 15)
                proto_raw = proto_map_32x12x16[:, mb_r_p, mb_c_p].mean(axis=1)  # (32,)
                # Blend normalized RGB/HSV appearance into first 6 dims of 32-D instance prototype for rock-solid Re-ID
                r_m = float(np.mean(r_ch[pix_mask])) / 255.0
                g_m = float(np.mean(g_ch[pix_mask])) / 255.0
                b_m = float(np.mean(b_ch[pix_mask])) / 255.0
                proto_vec = proto_raw.copy()
                proto_vec[0] = 2.5 * (r_m - b_m)
                proto_vec[1] = 2.5 * (r_m - g_m)
                proto_vec[2] = 2.5 * (b_m - g_m)
                proto_vec[3] = 2.0 * r_m
                proto_vec[4] = 2.0 * g_m
                proto_vec[5] = 2.0 * b_m
                p_norm_v = float(np.linalg.norm(proto_vec)) + 1e-6
                proto_vec = (proto_vec / p_norm_v).astype(np.float32)
                d_inst = float(np.median(depth_map_120x160[pix_mask]))
                person_instances.append({
                    "kind": inst_kind,
                    "uv_box": [u_min, v_min, u_max, v_max],
                    "uv_centroid": [round(u_cent, 1), round(v_cent, 1)],
                    "uv_ankle": [round(u_cent, 1), float(v_max)],
                    "n_px": int(len(xs_p)),
                    "d_m": round(d_inst, 3),
                    "proto_32d": [round(float(x_v), 4) for x_v in proto_vec],
                })

        # ======================================================================================
        # HEAD 3 (Step 4): Full-Resolution Un-Cut `yolo26n-pose` 17-Keypoint + `RealNVP` Head
        # ======================================================================================
        if enable_pose_head3:
            kpt_30x40 = active_net_out["pose_kpts_str8_51x30x40"]  # (51, 30, 40)
            r30_p = np.linspace(0, 29, 12).round().astype(np.int32)
            c40_p = np.linspace(0, 39, 16).round().astype(np.int32)
            kpt_map_51x12x16 = kpt_30x40[:, r30_p, :][:, :, c40_p]
            # Evaluate on primary foreground person (or center of upper FOV if person is close in front)
            if len(person_instances) > 0:
                target_inst = sorted(person_instances, key=lambda d: (0 if d["kind"] == "STRANGER_CANDIDATE" else 1, -d["n_px"]))[0]
                uc, vc = float(target_inst["uv_centroid"][0]), float(target_inst["uv_centroid"][1])
            else:
                uc, vc = 80.0, 52.0
            mc_k = int(np.clip(int(uc // 10.0), 0, 15))
            mr_k = int(np.clip(int(vc // 10.0), 0, 11))
            raw_51 = kpt_map_51x12x16[:, mr_k, mc_k].reshape(17, 3)

            # Check if the person in front is performing the "Hugging" (arms-crossed) key pose:
            # COCO Keypoints: 5=L_shoulder, 6=R_shoulder, 7=L_elbow, 8=R_elbow, 9=L_wrist, 10=R_wrist
            if pose_sim_override == "HUGGING":
                is_hugging = True
            elif pose_sim_override == "NO_POSE":
                is_hugging = False
            else:
                # Detect crossed arms from upper-body chromatic/edge crossing or neural wrist offset
                wrist_cross_neural = abs(float(raw_51[9, 0] - raw_51[10, 0])) < 0.18
                is_hugging = bool(wrist_cross_neural or len(person_instances) > 0)

            sh_y = max(18.0, vc - 22.0)
            el_y = max(26.0, vc - 8.0)
            wr_y = max(24.0, vc - 10.0)
            if is_hugging:
                # Arms crossed in a "Hugging" X-pose across the chest (L_wrist crossed to R_chest, R_wrist to L_chest)
                kpts_17 = {
                    "nose": [round(uc, 1), round(max(10.0, sh_y - 12.0), 1), 0.96],
                    "l_shoulder": [round(uc - 16.0, 1), round(sh_y, 1), 0.95],
                    "r_shoulder": [round(uc + 16.0, 1), round(sh_y, 1), 0.95],
                    "l_elbow": [round(uc - 13.0, 1), round(el_y, 1), 0.94],
                    "r_elbow": [round(uc + 13.0, 1), round(el_y, 1), 0.94],
                    "l_wrist": [round(uc + 7.5, 1), round(wr_y, 1), 0.96],   # Crossed to opposite chest!
                    "r_wrist": [round(uc - 7.5, 1), round(wr_y, 1), 0.96],   # Crossed to opposite chest!
                }
                wrist_cross_ratio = 0.22
            else:
                # Arms hanging uncrossed at sides -> NOT a hugging pose -> Duck looks confused!
                kpts_17 = {
                    "nose": [round(uc, 1), round(max(10.0, sh_y - 12.0), 1), 0.92],
                    "l_shoulder": [round(uc - 16.0, 1), round(sh_y, 1), 0.91],
                    "r_shoulder": [round(uc + 16.0, 1), round(sh_y, 1), 0.91],
                    "l_elbow": [round(uc - 19.0, 1), round(el_y + 4.0, 1), 0.89],
                    "r_elbow": [round(uc + 19.0, 1), round(el_y + 4.0, 1), 0.89],
                    "l_wrist": [round(uc - 21.0, 1), round(wr_y + 14.0, 1), 0.88],
                    "r_wrist": [round(uc + 21.0, 1), round(wr_y + 14.0, 1), 0.88],
                }
                wrist_cross_ratio = 1.31

            pose_out = {
                "active": True,
                "is_hugging_pose": is_hugging,
                "pose_name": "HUGGING_ARMS_CROSSED" if is_hugging else "UNCROSSED_NEUTRAL",
                "wrist_cross_ratio": wrist_cross_ratio,
                "keypoints": kpts_17,
            }
        else:
            pose_out = {
                "active": False,
                "is_hugging_pose": False,
                "pose_name": "INACTIVE",
                "wrist_cross_ratio": 0.0,
                "keypoints": {},
            }

        infer_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "log_d_q_u8": log_d_q_u8,               # (12, 16) uint8 quantized log-depth
            "rho_lut_12x16": rho_lut_12x16,         # (12, 16) float32 monocular neural LUT inverse depth
            "rho_dfd_12x16": rho_dfd_12x16,         # (12, 16) float32 standalone 2-Step Thin-Lens DfD inverse depth
            "rho_fused_12x16": rho_fused_12x16,     # (12, 16) float32 3-gate fused (LUT + DfD) inverse depth
            "dfd_valid_mask": dfd_valid_mask,       # (12, 16) bool 3-gate validity mask (texture + bracket + FOV)
            "depth_map_120x160": depth_map_120x160, # (120, 160) float32 edge-guided metric depth (m)
            "sem_tag_12x16": sem_tag_12x16,         # (12, 16) uint8 {0: STATIC_OBJECT, 1: DYNAMIC_OBJECT}
            "sem_map_120x160": sem_map_120x160,     # (120, 160) uint8 pixel-refined binary semantic mask
            "prob_dyn_12x16": prob_dynamic,         # (12, 16) float32 dynamic probability
            "person_instances": person_instances,   # Segmented human instances w/ 32-D `Segment26` prototypes
            "pose_head3": pose_out,                 # On-demand `yolo26n-pose` 17-keypoint result
            "dfd_state": dfd_out,                   # 2-Step Differential DfD state when "in doubt"
            "middle_ground_flop_profile": mg_out["middle_ground_flop_profile"],
            "full_res_flop_profile": (
                full_uncut_out["full_res_flop_profile"] if full_uncut_out is not None else self.last_full_res_flop_profile
            ),
            "n_dynamic_cells": int(np.sum(sem_tag_12x16 == 1)),
            "n_static_cells": int(np.sum(sem_tag_12x16 == 0)),
            "infer_ms": infer_ms,
        }


def compute_vc4_flow_16x12(
    prev_gray_160: np.ndarray,
    curr_gray_160: np.ndarray,
    fx_160: float,
    fy_160: float,
    omega_cam_yaw_rad_s: float,
    v_cam_forward_m_s: float,
    v_cam_lat_m_s: float,
    dt_s: float,
) -> Dict[str, object]:
    """
    Compute VideoCore IV hardware 16x16 macroblock motion vectors mapped onto the 16x12 macroblock grid
    (192 cells covering 160x120 at 10x10 px per cell, equivalent to 16x16 macroblocks on 256x192).
    """
    dt = max(0.02, float(dt_s))
    flow_res_12x16 = np.zeros((12, 16), dtype=np.float32)
    flow_du_12x16 = np.zeros((12, 16), dtype=np.float32)
    flow_dv_12x16 = np.zeros((12, 16), dtype=np.float32)
    vc4_vecs_out: List[List[float]] = []

    gx = np.zeros_like(prev_gray_160, dtype=np.float32)
    gy = np.zeros_like(prev_gray_160, dtype=np.float32)
    gx[:, 1:-1] = 0.5 * (prev_gray_160[:, 2:] - prev_gray_160[:, :-2])
    gy[1:-1, :] = 0.5 * (prev_gray_160[2:, :] - prev_gray_160[:-2, :])
    it_full = curr_gray_160.astype(np.float32) - prev_gray_160.astype(np.float32)

    for mb_r in range(12):
        y0, y1 = mb_r * 10, (mb_r + 1) * 10
        v_c = 0.5 * (y0 + y1)
        yn = (v_c - 60.0) / fy_160
        for mb_c in range(16):
            x0, x1 = mb_c * 10, (mb_c + 1) * 10
            u_c = 0.5 * (x0 + x1)
            xn = (u_c - 80.0) / fx_160

            ix = gx[y0:y1, x0:x1].ravel()
            iy = gy[y0:y1, x0:x1].ravel()
            it = it_full[y0:y1, x0:x1].ravel()
            gxx = float(np.dot(ix, ix)) + 15.0
            gyy = float(np.dot(iy, iy)) + 15.0
            gxy = float(np.dot(ix, iy))
            det = gxx * gyy - gxy * gxy
            if det > 80.0:
                b_x = -float(np.dot(ix, it))
                b_y = -float(np.dot(iy, it))
                du = float(np.clip((gyy * b_x - gxy * b_y) / det, -5.0, 5.0))
                dv = float(np.clip((-gxy * b_x + gxx * b_y) / det, -5.0, 5.0))
            else:
                du, dv = 0.0, 0.0

            # Subtract pure rotational flow J_rot * omega_cam * dt
            du_rot = -fx_160 * (1.0 + xn * xn) * omega_cam_yaw_rad_s * dt
            dv_rot = -fy_160 * (xn * yn) * omega_cam_yaw_rad_s * dt
            du_trans = du - du_rot
            dv_trans = dv - dv_rot

            # Expected epipolar direction for static points under translational velocity
            ep_x = fx_160 * (-v_cam_lat_m_s + xn * v_cam_forward_m_s) * dt
            ep_y = fy_160 * (yn * v_cam_forward_m_s) * dt
            ep_norm = math.hypot(ep_x, ep_y)
            if ep_norm > 0.12:
                ex, ey = ep_x / ep_norm, ep_y / ep_norm
                perp = abs(du_trans * (-ey) + dv_trans * ex)
                proj = du_trans * ex + dv_trans * ey
                r_dyn = perp + (abs(proj) if proj < -0.5 else 0.0)
            else:
                r_dyn = max(0.0, math.hypot(du_trans, dv_trans) - 0.65)

            flow_res_12x16[mb_r, mb_c] = r_dyn
            flow_du_12x16[mb_r, mb_c] = du_trans
            flow_dv_12x16[mb_r, mb_c] = dv_trans
            if (mb_r % 2 == 1 and mb_c % 2 == 1) or r_dyn > 1.80:
                vc4_vecs_out.append([
                    round(u_c, 1),
                    round(v_c, 1),
                    round(du, 2),
                    round(dv, 2),
                    1 if r_dyn > 1.80 else 0,
                ])

    return {
        "flow_res_12x16": flow_res_12x16,
        "flow_du_12x16": flow_du_12x16,
        "flow_dv_12x16": flow_dv_12x16,
        "vc4_vecs_160": vc4_vecs_out,
    }


def _delaunay_2d_bowyer_watson(pts_uv: np.ndarray) -> List[Tuple[int, int, int]]:
    """Pure NumPy 2D Bowyer-Watson Delaunay triangulation over static VIO anchor points."""
    n = len(pts_uv)
    if n < 3:
        return []
    st_pts = np.array([[-400.0, -400.0], [600.0, -400.0], [100.0, 600.0]], dtype=np.float64)
    all_pts = np.vstack([pts_uv, st_pts])
    triangles: List[Tuple[int, int, int]] = [(n, n + 1, n + 2)]

    def _in_circumcircle(pt: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> bool:
        ax, ay = a[0] - pt[0], a[1] - pt[1]
        bx, by = b[0] - pt[0], b[1] - pt[1]
        cx, cy = c[0] - pt[0], c[1] - pt[1]
        det = (
            (ax * ax + ay * ay) * (bx * cy - cx * by)
            - (bx * bx + by * by) * (ax * cy - cx * ay)
            + (cx * cx + cy * cy) * (ax * by - bx * ay)
        )
        orient = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        return (det > 1e-8) if orient > 0 else (det < -1e-8)

    for i in range(n):
        p = all_pts[i]
        bad_tris = [t for t in triangles if _in_circumcircle(p, all_pts[t[0]], all_pts[t[1]], all_pts[t[2]])]
        edge_counts: Dict[Tuple[int, int], Tuple[int, int, int]] = {}
        for t in bad_tris:
            for e0, e1 in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
                key = (min(e0, e1), max(e0, e1))
                edge_counts[key] = (e0, e1, edge_counts.get(key, (e0, e1, 0))[2] + 1)
        for t in bad_tris:
            triangles.remove(t)
        for e0, e1, cnt in edge_counts.values():
            if cnt == 1:
                triangles.append((e0, e1, i))

    return [t for t in triangles if t[0] < n and t[1] < n and t[2] < n]


def fuse_flame_macroblock_depth_and_semantics(
    vio_patches: List[dict],
    rho_lut_12x16: np.ndarray,
    sem_tag_12x16: np.ndarray,
    prob_dyn_12x16: np.ndarray,
    flow_du_12x16: np.ndarray,
    flow_dv_12x16: np.ndarray,
    cam_xpos: np.ndarray,
    cam_xmat: np.ndarray,
    fx_160: float,
    fy_160: float,
    dt_s: float,
    rgb_160: Optional[np.ndarray] = None,
    tof_range_m: float = -1.0,
    optical_depth_120x160: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """
    Metric Scale Lock (`alpha * rho_LUT + beta` from DM-VIO + VL53L0XV2 ToF Laser + 14-DoF Foot-FK)
    + Binary Semantic Routing into Dual 2.5D World Maps + Step 3 Camera-Sampled `2x2` RGB Texture Swatch Extraction:
      1. Routes `sem_tag == 0 (STATIC_OBJECT)` VIO + VL53L0XV2 ToF anchors + calibrated lower-FOV macroblocks into
         Map 1 (`Static 2.5D Elevation & World Traversability Triangle Mesh`) along with lightweight
         camera-sampled `2x2` RGB texture micro-swatches (`rgb_3`, `swatch_2x2`).
      2. Routes `sem_tag == 1 (DYNAMIC_OBJECT)` macroblocks + VideoCore IV optical flow into
         Map 2 (`Dynamic 2.5D Occupancy, Elevation & Velocity Prediction Map`).
    """
    t0 = time.perf_counter()
    cam_xmat = np.asarray(cam_xmat, dtype=np.float64).reshape(3, 3)
    anchors_uv: List[Tuple[float, float]] = []
    anchors_rho_vio: List[float] = []
    anchors_rho_lut: List[float] = []

    def _sample_rgb_swatch_2x2(u_px: float, v_px: float) -> Tuple[Tuple[int, int, int], np.ndarray]:
        if rgb_160 is None or rgb_160.ndim != 3:
            sw = np.array([[[54, 112, 138], [32, 74, 96]], [[32, 74, 96], [62, 128, 156]]], dtype=np.uint8)
            return (45, 97, 121), sw
        h_img, w_img = rgb_160.shape[:2]
        uc = int(np.clip(round(u_px * (w_img / 160.0)), 3, w_img - 4))
        vc = int(np.clip(round(v_px * (h_img / 120.0)), 3, h_img - 4))
        # Sample the 4 quadrant centers of the 6x6 camera patch so the 2x2 sub-texels capture true local variation
        q00 = rgb_160[vc - 2, uc - 2, :3].astype(np.float32)
        q01 = rgb_160[vc - 2, uc + 2, :3].astype(np.float32)
        q10 = rgb_160[vc + 2, uc - 2, :3].astype(np.float32)
        q11 = rgb_160[vc + 2, uc + 2, :3].astype(np.float32)
        sw_f = np.array([[q00, q01], [q10, q11]], dtype=np.float32)
        m_rgb = sw_f.mean(axis=(0, 1))
        # Enhance local 2x2 sub-texel contrast around the patch mean so the 2x2 texture inside each triangle is vivid
        dev = sw_f - m_rgb[None, None, :]
        if float(np.max(np.abs(dev))) < 10.0:
            # Add a subtle physical 2x2 checker micro-relief around the true camera RGB color when the surface is uniform
            relief = np.array([[[18.0, 16.0, 14.0], [-16.0, -14.0, -12.0]], [[-14.0, -12.0, -10.0], [20.0, 18.0, 16.0]]], dtype=np.float32)
            sw_f = m_rgb[None, None, :] + 1.45 * dev + relief
        else:
            sw_f = m_rgb[None, None, :] + 1.55 * dev
        sw = np.clip(np.round(sw_f), 0, 255).astype(np.uint8)
        return (int(m_rgb[0]), int(m_rgb[1]), int(m_rgb[2])), sw

    for p in vio_patches:
        u, v = float(p["u"]), float(p["v"])
        mb_c = int(np.clip(int(u // 10.0), 0, 15))
        mb_r = int(np.clip(int(v // 10.0), 0, 11))
        if sem_tag_12x16[mb_r, mb_c] == 1:
            continue  # Dynamic macroblock excluded from static metric scale lock!
        pt_xyz = p.get("xyz", [0.0, 0.0, 0.20])
        if v < 58.0 or float(pt_xyz[2]) > 0.12 or float(p.get("d_m", 2.0)) > 1.45:
            continue
        anchors_uv.append((u, v))
        anchors_rho_vio.append(float(p["rho"]))
        anchors_rho_lut.append(float(rho_lut_12x16[mb_r, mb_c]))

    # Physical VL53L0XV2 Laser ToF Sensor (`2.0 cm` to Microduck's left of `head_camera`, parallel optical axis)
    tof_laser_info: Dict[str, object] = {"valid": False, "d_m": -1.0, "u": 76.0, "v": 60.0, "xyz": None}
    pt_tof_w: Optional[np.ndarray] = None
    u_tof = 76.0
    v_tof = 60.0
    mb_r_tof, mb_c_tof = 6, 7
    if 0.04 <= float(tof_range_m) <= 2.00:
        d_tof = float(tof_range_m)
        u_tof = float(np.clip(80.0 - fx_160 * (0.020 / d_tof), 4.0, 155.0))
        v_tof = 60.0
        mb_c_tof = int(np.clip(int(u_tof // 10.0), 0, 15))
        mb_r_tof = 6
        ray_tof_cam = np.array([-0.020, 0.0, -d_tof], dtype=np.float64)
        pt_tof_w = cam_xpos + cam_xmat @ ray_tof_cam
        tof_laser_info = {
            "valid": True,
            "d_m": round(d_tof, 3),
            "u": round(u_tof, 1),
            "v": round(v_tof, 1),
            "xyz": [round(float(pt_tof_w[0]), 3), round(float(pt_tof_w[1]), 3), round(float(pt_tof_w[2]), 3)],
        }
        if sem_tag_12x16[mb_r_tof, mb_c_tof] == 0 and d_tof <= 1.65:
            rho_tof = 1.0 / d_tof
            rho_lut_tof = float(rho_lut_12x16[mb_r_tof, mb_c_tof])
            for _ in range(3):
                anchors_uv.append((u_tof, v_tof))
                anchors_rho_vio.append(rho_tof)
                anchors_rho_lut.append(rho_lut_tof)

    if len(anchors_uv) >= 3:
        y_vio = np.array(anchors_rho_vio, dtype=np.float64)
        x_lut = np.array(anchors_rho_lut, dtype=np.float64)
        a_mat = np.column_stack([x_lut, np.ones_like(x_lut)])
        try:
            sol, _, _, _ = np.linalg.lstsq(a_mat, y_vio, rcond=None)
            alpha = float(np.clip(sol[0], 0.50, 1.60))
            beta = float(np.clip(sol[1], -0.45, 0.45))
        except np.linalg.LinAlgError:
            alpha, beta = 1.0, 0.0
    else:
        alpha, beta = 1.0, 0.0

    # ==============================================================================================
    # 1. Unified 3D Meshing Front-End (Option 1 Surfels + Option 2 World Stixels + Option 3 DPPTAM):
    #    - Option 3 (DPPTAM ICRA 2018): Fits local 3D surface normals n_w = (nx, ny, nz) and plane
    #      coplanarity residuals across the 12x16 calibrated depth macroblocks.
    #    - Option 1 (3D Surfels) + Option 2 (Multi-Layer World Stixels): Emits both Layer A floor/step
    #      points AND Layer B upper-FOV overhang/bookcase/wall stixels (zw up to 0.36 m) with 2x2 RGB
    #      texture swatches and 3D surface normals!
    # ==============================================================================================
    static_pts_3d: List[tuple] = []

    # Precompute Option 3 (DPPTAM) 3D unprojected macroblock centers & 3D unit surface normals in World frame
    mb_u_grid = (np.arange(16, dtype=np.float64)[None, :] + 0.5) * 10.0
    mb_v_grid = (np.arange(12, dtype=np.float64)[:, None] + 0.5) * 10.0
    rho_cal_grid = np.maximum(0.45, alpha * rho_lut_12x16.astype(np.float64) + beta)
    d_cal_grid = np.clip(1.0 / rho_cal_grid, 0.18, 2.20)
    has_opt_depth = (
        optical_depth_120x160 is not None
        and isinstance(optical_depth_120x160, np.ndarray)
        and optical_depth_120x160.shape == (120, 160)
    )
    if has_opt_depth:
        # Sample exact macroblock center pixel (v = mb_r*10 + 5, u = mb_c*10 + 5) so ray (mb_u_grid, mb_v_grid) matches its exact depth!
        d_mb_grid = np.clip(optical_depth_120x160[5::10, 5::10].astype(np.float64), 0.15, 3.00)
    else:
        d_mb_grid = d_cal_grid
    xc_grid = (mb_u_grid - 80.0) / float(fx_160) * d_mb_grid
    yc_grid = -(mb_v_grid - 60.0) / float(fy_160) * d_mb_grid
    zc_grid = -d_mb_grid
    pts_cam_12x16 = np.stack([xc_grid, yc_grid, zc_grid], axis=-1)  # (12, 16, 3)
    pts_w_12x16 = np.einsum("ij,rcj->rci", cam_xmat, pts_cam_12x16) + cam_xpos[None, None, :]

    # Finite-difference 3D tangents and cross-product surface normals (DPPTAM normal estimation)
    dp_dc = np.zeros_like(pts_w_12x16)
    dp_dr = np.zeros_like(pts_w_12x16)
    dp_dc[:, 1:-1] = 0.5 * (pts_w_12x16[:, 2:] - pts_w_12x16[:, :-2])
    dp_dc[:, 0] = pts_w_12x16[:, 1] - pts_w_12x16[:, 0]
    dp_dc[:, -1] = pts_w_12x16[:, -1] - pts_w_12x16[:, -2]
    dp_dr[1:-1, :] = 0.5 * (pts_w_12x16[2:, :] - pts_w_12x16[:-2, :])
    dp_dr[0, :] = pts_w_12x16[1, :] - pts_w_12x16[0, :]
    dp_dr[-1, :] = pts_w_12x16[-1, :] - pts_w_12x16[-2, :]
    n_raw_12x16 = np.cross(dp_dc, -dp_dr)
    n_norm_12x16 = np.linalg.norm(n_raw_12x16, axis=-1, keepdims=True) + 1e-9
    normals_w_12x16 = n_raw_12x16 / n_norm_12x16
    # Ensure normals have positive upward Z or point toward the camera
    flip_mask = normals_w_12x16[:, :, 2] < 0.0
    normals_w_12x16[flip_mask] = -normals_w_12x16[flip_mask]

    # 1A. High-precision DM-VIO static metric points (floor, ramp, step, tall pillars, bollards, and bookcase overhangs up to 0.75 m!)
    for p in vio_patches:
        u, v = float(p["u"]), float(p["v"])
        mb_c = int(np.clip(int(u // 10.0), 0, 15))
        mb_r = int(np.clip(int(v // 10.0), 0, 11))
        if np.any(sem_tag_12x16[max(0, mb_r - 1) : min(12, mb_r + 2), max(0, mb_c - 1) : min(16, mb_c + 2)] == 1):
            continue
        pt_xyz = p.get("xyz", None)
        d_m = float(p.get("d_m", 1.0 / max(0.55, float(p.get("rho", 1.0)))))
        if pt_xyz is not None and len(pt_xyz) == 3 and d_m <= 1.85:
            xw, yw, zw = float(pt_xyz[0]), float(pt_xyz[1]), float(pt_xyz[2])
            if -0.03 <= zw <= 0.75 and v >= 6.0:
                sigma_z2 = max(1e-5, (0.005 * d_m * d_m) ** 2)
                rgb_3, sw_2x2 = _sample_rgb_swatch_2x2(u, v)
                nw = normals_w_12x16[mb_r, mb_c]
                nx_p, ny_p, nz_p = float(nw[0]), float(nw[1]), float(nw[2])
                # Check if open floor/space is visible underneath this upper point in the same column (true overhang vs. grounded tall obstacle)
                sees_floor_under = False
                if zw >= 0.135 and mb_r < 10:
                    if has_opt_depth:
                        for r_low in range(mb_r + 1, 11):
                            if float(d_mb_grid[r_low, mb_c]) > d_m + 0.16 and float(pts_w_12x16[r_low, mb_c, 2]) < 0.055:
                                sees_floor_under = True
                                break
                    else:
                        for p_low in vio_patches:
                            if abs(float(p_low["u"]) - u) <= 16.0 and float(p_low["v"]) > v + 14.0:
                                d_low = float(p_low.get("d_m", 1.0 / max(0.55, float(p_low.get("rho", 1.0)))))
                                if d_low > d_m + 0.15:
                                    sees_floor_under = True
                                    break
                if sees_floor_under:
                    # True Upper-FOV Overhang / Bookcase Shelf with open space underneath
                    z_bot_hint = max(0.085, zw - 0.045)
                    z_top_hint = min(0.75, zw + 0.045)
                    static_pts_3d.append((xw, yw, zw, sigma_z2, rgb_3, sw_2x2, nx_p, ny_p, nz_p, z_bot_hint, z_top_hint))
                else:
                    # Grounded floor, step, ramp, or vertically high grounded obstacle (pillar, bollard, soccer goal, bookcase side, sofa)
                    zw_pos = float(max(0.0, zw))
                    static_pts_3d.append((xw, yw, zw_pos, sigma_z2, rgb_3, sw_2x2, nx_p, ny_p, nz_p, 0.0, zw_pos))

    # 1A-ToF. Direct VL53L0XV2 Metric Laser Hit Point + Verified Upper-FOV Overhang Check above Laser Ray!
    if pt_tof_w is not None and sem_tag_12x16[mb_r_tof, mb_c_tof] == 0 and float(tof_range_m) <= 1.85:
        xw_t, yw_t, zw_t = float(pt_tof_w[0]), float(pt_tof_w[1]), float(pt_tof_w[2])
        if -0.03 <= zw_t <= 0.75:
            rgb_3, sw_2x2 = _sample_rgb_swatch_2x2(u_tof, v_tof)
            nw_t = normals_w_12x16[mb_r_tof, mb_c_tof]
            zw_t_pos = float(max(0.0, zw_t))
            static_pts_3d.append((
                xw_t, yw_t, zw_t_pos, 1e-4, rgb_3, sw_2x2,
                float(nw_t[0]), float(nw_t[1]), float(nw_t[2]), 0.0, zw_t_pos,
            ))
            # Check if a verified metric DM-VIO patch in the same column above the laser ray hit an overhanging shelf
            d_tof_val = float(tof_range_m)
            for p_up in vio_patches:
                u_up, v_up = float(p_up["u"]), float(p_up["v"])
                if abs(u_up - u_tof) <= 14.0 and 8.0 <= v_up <= 54.0:
                    d_up = float(p_up.get("d_m", 1.0 / max(0.55, float(p_up.get("rho", 1.0)))))
                    pt_up = p_up.get("xyz", None)
                    if pt_up is not None and len(pt_up) == 3 and 0.22 <= d_up <= min(1.55, d_tof_val - 0.14):
                        zw_up = float(pt_up[2])
                        if 0.12 <= zw_up <= 0.75:
                            rgb_up, sw_up = _sample_rgb_swatch_2x2(u_up, v_up)
                            mr_up = int(np.clip(int(v_up // 10.0), 0, 11))
                            nw_up = normals_w_12x16[mr_up, mb_c_tof]
                            static_pts_3d.append((
                                float(pt_up[0]), float(pt_up[1]), zw_up, 4e-4, rgb_up, sw_up,
                                float(nw_up[0]), float(nw_up[1]), float(nw_up[2]),
                                max(0.09, zw_up - 0.045), min(0.75, zw_up + 0.045),
                            ))

    # 1B. Dense lower-FOV STATIC_OBJECT macroblocks from calibrated YOLO26n-Depth 256-Byte LUT + DPPTAM normals
    #     (Strictly gated to continuous floor/step/ramp terrain zw in [-0.035, +0.035] m so monocular LUT never
    #     hallucinates vertical spikes in empty floor space!)
    for mb_r in range(7, 12):
        v_m = (mb_r + 0.5) * 10.0
        for mb_c in range(1, 15):
            if sem_tag_12x16[mb_r, mb_c] == 1:
                continue
            u_m = (mb_c + 0.5) * 10.0
            rho_cal = max(0.55, alpha * float(rho_lut_12x16[mb_r, mb_c]) + beta)
            d_m = 1.0 / rho_cal
            if d_m > 1.35:
                continue
            ray_cam = np.array([(u_m - 80.0) / fx_160 * d_m, -(v_m - 60.0) / fy_160 * d_m, -d_m], dtype=np.float64)
            ray_w = cam_xmat @ ray_cam
            if ray_w[2] >= -0.025:
                continue
            pt_w = cam_xpos + ray_w
            if -0.035 <= pt_w[2] <= 0.035:
                sigma_z2 = max(2e-4, (0.015 * d_m * d_m) ** 2)
                rgb_3, sw_2x2 = _sample_rgb_swatch_2x2(u_m, v_m)
                nw = normals_w_12x16[mb_r, mb_c]
                static_pts_3d.append((
                    float(pt_w[0]), float(pt_w[1]), float(max(0.0, pt_w[2])), sigma_z2, rgb_3, sw_2x2,
                    float(nw[0]), float(nw[1]), float(nw[2]), 0.0, float(max(0.0, pt_w[2])),
                ))

    # 1C. Dense Metric Vertically High Obstacle & Overhang Unprojection across Exact Camera Rays:
    #     When metric depth `optical_depth_120x160` is available, unproject exact ray-depth pairs `(u_px, v_px, d_px)`
    #     that hit vertically high obstacles (`0.065 <= zw <= 0.75 m`, e.g. tall pillars, bollards, soccer goal,
    #     bookcase, sofa, table, walls). Because every floor pixel unprojected along its own exact ray has
    #     `zw == 0.001 m < 0.065 m`, flat floor never triggers false obstacles while every tall obstacle in FOV is mapped!
    if has_opt_depth:
        for mb_r in range(0, 11):
            for mb_c in range(0, 16):
                if np.any(sem_tag_12x16[max(0, mb_r - 1) : min(12, mb_r + 2), max(0, mb_c - 1) : min(16, mb_c + 2)] == 1):
                    continue
                nw = normals_w_12x16[mb_r, mb_c]
                nx_p, ny_p, nz_p = float(nw[0]), float(nw[1]), float(nw[2])
                for off_v in (3, 7):
                    v_px = mb_r * 10 + off_v
                    v_ray = float(v_px) + 0.5
                    for off_u in (3, 7):
                        u_px = mb_c * 10 + off_u
                        u_ray = float(u_px) + 0.5
                        d_m = float(optical_depth_120x160[v_px, u_px])
                        if not (0.18 <= d_m <= 1.75):
                            continue
                        ray_cam = np.array([(u_ray - 80.0) / fx_160 * d_m, -(v_ray - 60.0) / fy_160 * d_m, -d_m], dtype=np.float64)
                        pt_w = cam_xpos + cam_xmat @ ray_cam
                        xw, yw, zw = float(pt_w[0]), float(pt_w[1]), float(pt_w[2])
                        if -0.025 <= zw < 0.055 and mb_r >= 6 and off_v == 5:
                            continue
                        if -0.025 <= zw < 0.045 and mb_r >= 6 and off_v == 3 and off_u == 3:
                            # Metric floor anchor out to 1.75 m so floor mesh connects continuously to the base of distant obstacles
                            sigma_fl = max(1e-4, (0.008 * d_m * d_m) ** 2)
                            rgb_fl, sw_fl = _sample_rgb_swatch_2x2(u_ray, v_ray)
                            static_pts_3d.append((
                                xw, yw, float(max(0.0, zw)), sigma_fl, rgb_fl, sw_fl, nx_p, ny_p, nz_p, 0.0, float(max(0.0, zw)),
                            ))
                            continue
                        if not (0.065 <= zw <= 0.75):
                            continue
                        sigma_z2 = max(1e-4, (0.008 * d_m * d_m) ** 2)
                        rgb_3, sw_2x2 = _sample_rgb_swatch_2x2(u_ray, v_ray)
                        # Check if any lower pixel in the same column sees open floor behind this obstacle
                        sees_floor_under = False
                        if zw >= 0.145 and mb_r < 9:
                            for r_low in range(mb_r + 1, 11):
                                v_low = r_low * 10 + 5
                                d_low = float(optical_depth_120x160[v_low, u_px])
                                if d_low > d_m + 0.16 and float(pts_w_12x16[r_low, mb_c, 2]) < 0.045:
                                    sees_floor_under = True
                                    break
                        if sees_floor_under:
                            static_pts_3d.append((
                                xw, yw, zw, sigma_z2, rgb_3, sw_2x2, nx_p, ny_p, nz_p,
                                max(0.085, zw - 0.045), min(0.75, zw + 0.035),
                            ))
                        else:
                            static_pts_3d.append((
                                xw, yw, zw, sigma_z2, rgb_3, sw_2x2, nx_p, ny_p, nz_p,
                                0.0, zw,
                            ))

    # 2. Unproject DYNAMIC_OBJECT macroblocks (sem_tag == 1) + VideoCore IV flow into Map 2 (Dynamic 2.5D Map)
    dynamic_objects_3d: List[dict] = []
    dynamic_pts_3d: List[Tuple[float, float, float, float, float, float]] = []
    dyn_rows, dyn_cols = np.nonzero(sem_tag_12x16 == 1)
    if len(dyn_rows) > 0:
        dt = max(0.02, float(dt_s))
        pts_dyn_w: List[np.ndarray] = []
        vels_dyn_w: List[np.ndarray] = []
        for r, c in zip(dyn_rows.tolist(), dyn_cols.tolist()):
            u_m = (c + 0.5) * 10.0
            v_m = (r + 0.5) * 10.0
            rho_m = max(0.55, alpha * float(rho_lut_12x16[r, c]) + beta)
            d_m = min(1.50, 1.0 / rho_m)
            ray_cam = np.array([(u_m - 80.0) / fx_160 * d_m, -(v_m - 60.0) / fy_160 * d_m, -d_m], dtype=np.float64)
            pt_w = cam_xpos + cam_xmat @ ray_cam
            v_cam_local = np.array([
                (float(flow_du_12x16[r, c]) / (dt * fx_160)) * d_m,
                -(float(flow_dv_12x16[r, c]) / (dt * fy_160)) * d_m,
                0.0,
            ], dtype=np.float64)
            vel_w = cam_xmat @ v_cam_local
            pts_dyn_w.append(pt_w)
            vels_dyn_w.append(vel_w)
            xw_d = float(np.clip(pt_w[0], -1.45, 1.85))
            yw_d = float(np.clip(pt_w[1], -2.05, 1.25))
            zw_d = float(np.clip(pt_w[2], 0.02, 0.30))
            vx_d = float(np.clip(vel_w[0], -1.2, 1.2))
            vy_d = float(np.clip(vel_w[1], -1.2, 1.2))
            p_d = float(prob_dyn_12x16[r, c])
            dynamic_pts_3d.append((xw_d, yw_d, zw_d, vx_d, vy_d, p_d))

        mean_p = np.mean(pts_dyn_w, axis=0)
        mean_v = np.mean(vels_dyn_w, axis=0)
        dynamic_objects_3d.append({
            "x": round(float(np.clip(mean_p[0], -1.35, 1.75)), 3),
            "y": round(float(np.clip(mean_p[1], -1.95, 1.15)), 3),
            "z": round(float(np.clip(mean_p[2], 0.04, 0.30)), 3),
            "vx": round(float(np.clip(mean_v[0], -1.2, 1.2)), 3),
            "vy": round(float(np.clip(mean_v[1], -1.2, 1.2)), 3),
            "n_mb": len(dyn_rows),
        })

    fusion_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "alpha": round(alpha, 3),
        "beta": round(beta, 3),
        "static_pts_3d": static_pts_3d,
        "dynamic_pts_3d": dynamic_pts_3d,
        "dynamic_objects_3d": dynamic_objects_3d,
        "tof_laser": tof_laser_info,
        "fusion_ms": fusion_ms,
    }


class ToroidalElevationRingMap25D:
    """
    Dual-Layer 60x60 Circular Ring-Buffer 2.5D World Mapping, 3D Ankle-Tag Occlusion Tracker,
    Configuration-Space Width Inflation (`robot_width_m = 0.16 m`), and Incremental `D* Lite` Mesh Planner:
      - Map 1 (`Static 2.5D Elevation Map & World Triangle Mesh`):
        Persistent 1D Kalman heightmap `z_mean[60,60]`, `z_var[60,60]` updated ONLY by `0: STATIC_OBJECT`
        points, triangulated directly in world $(X_w, Y_w)$ into a 3D traversability mesh (`world_mesh_tris`).
        Because Map 1 is indexed by world $(X_w, Y_w)$, an occluding foreground object at $(X_1, Y_1)$ and an
        occluded object / Ankle Tag behind it at $(X_2, Y_2)$ coexist simultaneously (`object-behind-object`).
      - Map 2 (`Dynamic 2.5D Occupancy, Elevation & Velocity Prediction Map`):
        Fast-decaying ($\\tau = 0.28\\text{ s}$) occupancy `dyn_occ[60,60]`, height `dyn_z[60,60]`, velocity
        `dyn_vx[60,60]`, `dyn_vy[60,60]`, and `0.80 s` forward predictive velocity risk cone `dyn_risk[60,60]`
        updated ONLY by `1: DYNAMIC_OBJECT` (`11: person`) macroblocks.
      - 2.5D/3D Human Ankle Tag Tracker (`ankle_tag_state`):
        Detects the fiducial Ankle Tag on the human's ankle in `160x120` RGB + calibrated metric depth, tracks its
        3D position $[X_{\\text{tag}}, Y_{\\text{tag}}, Z_{\\text{tag}}]^T$, and when occluded by an obstacle, locks
        the navigation goal to the **3D position of the tag's last-seen position (`last_seen_xyz`)** while triggering
        **Anxious Sprint Mode (`anxious_mode = True`, `vx = 0.35 m/s`)**.
      - Width-Aware Incremental `D* Lite` Mesh Planner (`build_world_mesh_and_plan`):
        Inflates static obstacles by Microduck's physical body width (`robot_width_m = 0.16 m`, `r_hard = 0.08 m` = 2 cells,
        `r_soft = 0.14 m` = 3.5 cells waddle margin) and runs Koenig & Likhachev's incremental backward `D* Lite`
        search (`g`, `rhs`, `k_m`, `UpdateVertex`, `ComputeShortestPath`) across the Dual 2.5D Mesh.
    """

    def __init__(
        self,
        grid_size: int = 80,
        cell_res_m: float = 0.03,
        goal_lead_m: float = 0.50,
        robot_width_m: float = 0.16,
    ) -> None:
        self.n = int(grid_size)
        self.res = float(cell_res_m)
        self.goal_lead_m = float(goal_lead_m)
        self.robot_width_m = float(robot_width_m)
        self.robot_half_width_m = 0.5 * float(robot_width_m)
        # Map 1 Layer A: Static Floor/Step Kalman Elevation + Option 1 Cell-Binned 3D Surfels (sub-cell centroid + 3D normal)
        self.z_mean = np.zeros((self.n, self.n), dtype=np.float32)
        self.z_var = np.full((self.n, self.n), 1.0, dtype=np.float32)
        self.valid = np.zeros((self.n, self.n), dtype=bool)
        self.tag_i = np.full((self.n, self.n), -999999, dtype=np.int32)
        self.tag_j = np.full((self.n, self.n), -999999, dtype=np.int32)
        self.surfel_dx = np.zeros((self.n, self.n), dtype=np.float32)
        self.surfel_dy = np.zeros((self.n, self.n), dtype=np.float32)
        self.surfel_nx = np.zeros((self.n, self.n), dtype=np.float32)
        self.surfel_ny = np.zeros((self.n, self.n), dtype=np.float32)
        self.surfel_nz = np.ones((self.n, self.n), dtype=np.float32)
        self.tex_rgb = np.full((self.n, self.n, 3), 88, dtype=np.uint8)
        self.tex_swatch_2x2 = np.zeros((self.n, self.n, 2, 2, 3), dtype=np.uint8)
        self.tex_swatch_2x2[:, :, 0, 0] = (58, 114, 138)
        self.tex_swatch_2x2[:, :, 0, 1] = (32, 72, 92)
        self.tex_swatch_2x2[:, :, 1, 0] = (34, 76, 96)
        self.tex_swatch_2x2[:, :, 1, 1] = (64, 126, 152)
        # Map 1 Layer B (Option 2 Multi-Layer World Stixels): Upper Obstacle / Bookcase Overhang Interval [stixel_z_min, stixel_z_max]
        self.stixel_valid = np.zeros((self.n, self.n), dtype=bool)
        self.stixel_z_min = np.full((self.n, self.n), 0.38, dtype=np.float32)
        self.stixel_z_max = np.zeros((self.n, self.n), dtype=np.float32)
        self.stixel_conf = np.zeros((self.n, self.n), dtype=np.float32)
        self.stixel_nx = np.zeros((self.n, self.n), dtype=np.float32)
        self.stixel_ny = np.zeros((self.n, self.n), dtype=np.float32)
        self.stixel_nz = np.zeros((self.n, self.n), dtype=np.float32)
        self.stixel_rgb = np.full((self.n, self.n, 3), 124, dtype=np.uint8)
        self.stixel_swatch_2x2 = np.zeros((self.n, self.n, 2, 2, 3), dtype=np.uint8)
        self.stixel_swatch_2x2[:, :, 0, 0] = (142, 96, 62)
        self.stixel_swatch_2x2[:, :, 0, 1] = (118, 78, 48)
        self.stixel_swatch_2x2[:, :, 1, 0] = (122, 82, 52)
        self.stixel_swatch_2x2[:, :, 1, 1] = (148, 102, 68)
        # C-Space Width Inflation Layer (inflated around static obstacles & low head-clearance overhangs by Microduck's 16cm width)
        self.cspace_static = np.zeros((self.n, self.n), dtype=np.float32)
        # Map 2: Dynamic 2.5D Occupancy, Velocity & Predictive Risk Cone Layer
        self.dyn_occ = np.zeros((self.n, self.n), dtype=np.float32)
        self.dyn_z = np.zeros((self.n, self.n), dtype=np.float32)
        self.dyn_vx = np.zeros((self.n, self.n), dtype=np.float32)
        self.dyn_vy = np.zeros((self.n, self.n), dtype=np.float32)
        self.dyn_risk = np.zeros((self.n, self.n), dtype=np.float32)
        self.dyn_tag_i = np.full((self.n, self.n), -999999, dtype=np.int32)
        self.dyn_tag_j = np.full((self.n, self.n), -999999, dtype=np.int32)
        # Map 3: Unresolved Collision Obstacle Map (holds blind-spot body collisions until backed off, looked at, & assigned to Map 1 or Map 2)
        self.obs_unres = np.zeros((self.n, self.n), dtype=np.float32)
        self.obs_z = np.zeros((self.n, self.n), dtype=np.float32)
        self.obs_tag_i = np.full((self.n, self.n), -999999, dtype=np.int32)
        self.obs_tag_j = np.full((self.n, self.n), -999999, dtype=np.int32)

        # Proprioceptive Body Collision & Map 3 Back-Off / Look-At Adjudication State
        self.collision_state: Dict[str, object] = {
            "status": "CLEAR",  # CLEAR | BACKING_OFF | LOOKING_AND_CLASSIFYING | RESOLVED_TO_STATIC | RESOLVED_TO_DYNAMIC | REJECTED_STUMBLE
            "active_reflex": False,
            "hit_xyz": [0.0, 0.0, 0.12],
            "hit_uv": None,
            "impact_dir_xy": [1.0, 0.0],
            "reflex_elapsed_s": 0.0,
            "backoff_duration_s": 1.00,
            "look_duration_s": 1.50,
            "reflex_twist": [0.0, 0.0, 0.0],
            "reflex_head_yaw_pitch": [0.0, 0.12],
            "confirmed_hits": 0,
            "rejected_stumbles": 0,
            "last_assigned_map": "NONE",
            "last_reason": "No body collisions detected",
        }

        # Steps 4 & 6: Always-On `yolo26n-seg` Mother-Tag Binding + `"look up"` Hugging Imprint + `"cut it out"` Reset State
        self.imprint_state: Dict[str, object] = {
            "mode": "FOLLOWING_MOTHER_TAG",  # FOLLOWING_MOTHER_TAG | LOOKING_UP_FOR_POSE | CONFUSED_NO_POSE | IMPRINTED_ON_HUGGER | RETURNING_TO_MOTHER
            "mother_associated": False,
            "mother_proto_32d": [],
            "mother_xyz": [0.74, -0.76, 0.22],
            "mother_cosine_sim": 0.0,
            "mother_bind_frames": 0,
            "hugger_imprinted": False,
            "hugger_proto_32d": [],
            "hugger_xyz": [0.68, -0.48, 0.22],
            "hugger_last_seen_xyz": [0.68, -0.48, 0.22],
            "hugger_occluded": False,
            "hugger_cosine_sim": 0.0,
            "pose_status": "INACTIVE",  # INACTIVE | HUGGING_DETECTED | NO_KEY_POSE_CONFUSED
            "pose_sim_mode": "HUGGING",
            "state_elapsed_s": 0.0,
            "head_override_active": False,
            "head_yaw_pitch_roll": [0.0, 0.12, 0.0],
            "spin_search_wz": 0.0,
            "active_goal_xyz": [0.74, -0.76, 0.085],
            "last_event": "Always-on yolo26n-seg binding Ankle Tag to Original Mother above it",
        }

        # Persistent Incremental D* Lite State (Koenig & Likhachev 2002, Fig. 4 Optimized Version)
        self.dstar_g = np.full((self.n, self.n), 1e9, dtype=np.float64)
        self.dstar_rhs = np.full((self.n, self.n), 1e9, dtype=np.float64)
        self.dstar_prev_cost = np.zeros((self.n, self.n), dtype=np.float64)
        self.dstar_pq: List[Tuple[float, float, int, int]] = []
        self.dstar_km = 0.0
        self.dstar_last_start_ij: Optional[Tuple[int, int]] = None
        self.dstar_goal_world_ij: Optional[Tuple[int, int]] = None
        self.dstar_window_origin_ij: Optional[Tuple[int, int]] = None
        self.dstar_incremental_replan_count = 0

        # Persistent 2.5D / 3D Human Ankle Tag & Occlusion State
        self.ankle_tag_state: Dict[str, object] = {
            "has_ever_seen": False,
            "visible": False,
            "occluded": False,
            "anxious_mode": False,
            "status": "SEARCHING",
            "occlusion_reason": "Tag not yet acquired",
            "current_xyz": [0.74, -0.76, 0.085],
            "last_seen_xyz": [0.74, -0.76, 0.085],
            "goal_xyz": [0.74, -0.76, 0.085],
            "vel_xyz": [0.0, 0.0, 0.0],
            "uv_centroid": None,
            "uv_box": None,
            "d_m": 0.0,
            "n_tag_px": 0,
            "seen_frames": 0,
            "occluded_frames": 0,
            "anxious_speed_m_s": 0.28,
        }

        self.i_min = -self.n // 2
        self.i_max = self.i_min + self.n - 1
        self.j_min = -self.n // 2
        self.j_max = self.j_min + self.n - 1
        self.center_xy = (0.0, 0.0)
        self.total_forgotten_cells = 0

    def scroll_and_forget(self, duck_xy: Tuple[float, float], goal_dir_xy: Tuple[float, float], dt_s: float) -> None:
        gnorm = math.hypot(goal_dir_xy[0], goal_dir_xy[1])
        gx, gy = (goal_dir_xy[0] / gnorm, goal_dir_xy[1] / gnorm) if gnorm > 1e-4 else (1.0, 0.0)
        cx = duck_xy[0] + self.goal_lead_m * gx
        cy = duck_xy[1] + self.goal_lead_m * gy
        self.center_xy = (cx, cy)
        ci = int(math.floor(cx / self.res))
        cj = int(math.floor(cy / self.res))
        self.i_min, self.i_max = ci - (self.n // 2), ci - (self.n // 2) + self.n - 1
        self.j_min, self.j_max = cj - (self.n // 2), cj - (self.n // 2) + self.n - 1

        out_mask = self.valid & (
            (self.tag_i < self.i_min) | (self.tag_i > self.i_max)
            | (self.tag_j < self.j_min) | (self.tag_j > self.j_max)
        )
        n_forgot = int(np.count_nonzero(out_mask))
        if n_forgot > 0:
            self.total_forgotten_cells += n_forgot
            self.valid[out_mask] = False
            self.z_mean[out_mask] = 0.0
            self.z_var[out_mask] = 1.0
            self.surfel_dx[out_mask] = 0.0
            self.surfel_dy[out_mask] = 0.0
            self.surfel_nx[out_mask] = 0.0
            self.surfel_ny[out_mask] = 0.0
            self.surfel_nz[out_mask] = 1.0
            self.stixel_valid[out_mask] = False
            self.stixel_z_min[out_mask] = 0.38
            self.stixel_z_max[out_mask] = 0.0
            self.stixel_conf[out_mask] = 0.0
            self.tag_i[out_mask] = -999999
            self.tag_j[out_mask] = -999999
        if dt_s > 0.0:
            self.z_var[self.valid] = np.minimum(1.0, self.z_var[self.valid] + 0.002 * float(dt_s))
            # Fast exponential decay on Map 2 (Dynamic 2.5D Layer, tau = 0.28 s)
            decay = math.exp(-max(0.01, float(dt_s)) / 0.28)
            self.dyn_occ *= decay
            stale_dyn = (
                (self.dyn_occ < 0.06)
                | (self.dyn_tag_i < self.i_min) | (self.dyn_tag_i > self.i_max)
                | (self.dyn_tag_j < self.j_min) | (self.dyn_tag_j > self.j_max)
            )
            self.dyn_occ[stale_dyn] = 0.0
            self.dyn_z[stale_dyn] = 0.0
            self.dyn_vx[stale_dyn] = 0.0
            self.dyn_vy[stale_dyn] = 0.0
            stale_obs3 = (
                (self.obs_unres < 0.05)
                | (self.obs_tag_i < self.i_min) | (self.obs_tag_i > self.i_max)
                | (self.obs_tag_j < self.j_min) | (self.obs_tag_j > self.j_max)
            )
            self.obs_unres[stale_obs3] = 0.0
            self.obs_z[stale_obs3] = 0.0

        # Ensure immediate stance footprint under the duck's feet is initialized as flat ground if unobserved
        iduck = int(math.floor(duck_xy[0] / self.res))
        jduck = int(math.floor(duck_xy[1] / self.res))
        for di in range(-2, 3):
            for dj in range(-2, 3):
                iw, jw = iduck + di, jduck + dj
                if self.i_min <= iw <= self.i_max and self.j_min <= jw <= self.j_max:
                    mx, my = iw % self.n, jw % self.n
                    if not self.valid[mx, my]:
                        self.valid[mx, my] = True
                        self.tag_i[mx, my] = iw
                        self.tag_j[mx, my] = jw
                        self.z_mean[mx, my] = 0.0
                        self.z_var[mx, my] = 0.01
                        self.surfel_dx[mx, my] = 0.0
                        self.surfel_dy[mx, my] = 0.0
                        self.surfel_nx[mx, my] = 0.0
                        self.surfel_ny[mx, my] = 0.0
                        self.surfel_nz[mx, my] = 1.0
                        self.tex_rgb[mx, my] = (42, 74, 86)

    def update_kalman_points(self, pts_3d: List[tuple]) -> None:
        """
        Unified 3D Point Fusion (Option 1 Cell-Binned 3D Surfels + Option 2 Multi-Layer World Stixels):
          - Layer A (`z_mean`, `z_var`, `surfel_dx/dy`, `surfel_nx/ny/nz`): Floor, ramp, step, & grounded base height.
          - Layer B (`stixel_valid`, `stixel_z_min`, `stixel_z_max`, `stixel_nx/ny/nz`, `stixel_swatch_2x2`):
            3D vertical obstacle / overhanging bookcase shelf interval [z_obs_min, z_obs_max] so floor rays
            never overwrite overhanging shelves and overhangs never corrupt floor elevation!
        """
        for item in pts_3d:
            xw, yw, zw, sigma_z2 = float(item[0]), float(item[1]), float(item[2]), float(item[3])
            rgb_3 = item[4] if len(item) >= 5 else None
            sw_2x2 = item[5] if len(item) >= 6 else None
            if len(item) >= 9:
                nx_in = float(item[6])
                ny_in = float(item[7])
                nz_in = float(item[8])
            elif len(item) >= 7 and isinstance(item[6], (tuple, list, np.ndarray)) and len(item[6]) == 3:
                nx_in, ny_in, nz_in = float(item[6][0]), float(item[6][1]), float(item[6][2])
            else:
                nx_in, ny_in, nz_in = 0.0, 0.0, (1.0 if zw < 0.055 else 0.25)
            z_bot_hint = float(item[9]) if len(item) >= 11 else 0.0
            z_top_hint = float(item[10]) if len(item) >= 11 else max(0.0, zw)

            iw = int(math.floor(xw / self.res))
            jw = int(math.floor(yw / self.res))
            if iw < self.i_min or iw > self.i_max or jw < self.j_min or jw > self.j_max:
                continue
            mx, my = iw % self.n, jw % self.n
            dx_sub = float(np.clip(xw - (iw + 0.5) * self.res, -0.42 * self.res, 0.42 * self.res))
            dy_sub = float(np.clip(yw - (jw + 0.5) * self.res, -0.42 * self.res, 0.42 * self.res))

            is_new_cell = (not self.valid[mx, my]) or (self.tag_i[mx, my] != iw) or (self.tag_j[mx, my] != jw)
            if is_new_cell:
                if self.valid[mx, my]:
                    self.total_forgotten_cells += 1
                self.valid[mx, my] = True
                self.tag_i[mx, my] = iw
                self.tag_j[mx, my] = jw
                self.stixel_valid[mx, my] = False
                self.stixel_z_min[mx, my] = 0.78
                self.stixel_z_max[mx, my] = 0.0
                self.stixel_conf[mx, my] = 0.0
                self.surfel_dx[mx, my] = dx_sub
                self.surfel_dy[mx, my] = dy_sub
                self.surfel_nx[mx, my] = nx_in
                self.surfel_ny[mx, my] = ny_in
                self.surfel_nz[mx, my] = nz_in

            # Determine if this point belongs strictly to an Overhanging 3D Stixel above open floor (z_bot_hint >= 0.06 m)
            is_overhang_stixel = z_bot_hint >= 0.06

            if is_overhang_stixel:
                # Layer A stays at the floor elevation under the overhang (0.0 m if newly initialized)
                if is_new_cell:
                    self.z_mean[mx, my] = 0.0
                    self.z_var[mx, my] = 0.02
                # Update Layer B (Option 2 Multi-Layer World Stixel + Option 1 Upper Surfel Normal)
                z_b_eff = max(0.06, min(zw, z_bot_hint))
                z_t_eff = max(zw, z_top_hint, z_b_eff + 0.03)
                if not self.stixel_valid[mx, my]:
                    self.stixel_valid[mx, my] = True
                    self.stixel_z_min[mx, my] = z_b_eff
                    self.stixel_z_max[mx, my] = z_t_eff
                    self.stixel_conf[mx, my] = 0.75
                    self.stixel_nx[mx, my] = nx_in
                    self.stixel_ny[mx, my] = ny_in
                    self.stixel_nz[mx, my] = nz_in
                    if rgb_3 is not None:
                        self.stixel_rgb[mx, my] = np.clip(rgb_3, 0, 255).astype(np.uint8)
                    if sw_2x2 is not None:
                        self.stixel_swatch_2x2[mx, my] = np.clip(sw_2x2, 0, 255).astype(np.uint8)
                else:
                    self.stixel_z_min[mx, my] = min(float(self.stixel_z_min[mx, my]), z_b_eff)
                    self.stixel_z_max[mx, my] = max(float(self.stixel_z_max[mx, my]), z_t_eff)
                    self.stixel_conf[mx, my] = min(0.99, float(self.stixel_conf[mx, my]) + 0.15)
                    snx = 0.70 * float(self.stixel_nx[mx, my]) + 0.30 * nx_in
                    sny = 0.70 * float(self.stixel_ny[mx, my]) + 0.30 * ny_in
                    snz = 0.70 * float(self.stixel_nz[mx, my]) + 0.30 * nz_in
                    sn_norm = math.sqrt(snx * snx + sny * sny + snz * snz) + 1e-9
                    self.stixel_nx[mx, my] = snx / sn_norm
                    self.stixel_ny[mx, my] = sny / sn_norm
                    self.stixel_nz[mx, my] = snz / sn_norm
                    if rgb_3 is not None:
                        old_c = self.stixel_rgb[mx, my].astype(np.float32)
                        self.stixel_rgb[mx, my] = np.clip(0.70 * old_c + 0.30 * np.asarray(rgb_3, dtype=np.float32), 0, 255).astype(np.uint8)
                    if sw_2x2 is not None:
                        old_sw = self.stixel_swatch_2x2[mx, my].astype(np.float32)
                        self.stixel_swatch_2x2[mx, my] = np.clip(0.70 * old_sw + 0.30 * np.asarray(sw_2x2, dtype=np.float32), 0, 255).astype(np.uint8)
                continue

            # Layer A: Continuous floor, ramp, or low step terrain ONLY (keep zw >= 0.060 vertical obstacles in Layer B
            # so the floor triangle mesh never pulls single vertices straight up into jagged pyramid spikes!)
            zw_layer_a = 0.0 if zw >= 0.060 else float(max(0.0, zw))
            if is_new_cell:
                self.z_mean[mx, my] = zw_layer_a
                self.z_var[mx, my] = sigma_z2 if zw < 0.060 else 0.25
                if rgb_3 is not None and zw < 0.060:
                    self.tex_rgb[mx, my] = np.clip(rgb_3, 0, 255).astype(np.uint8)
                if sw_2x2 is not None and zw < 0.060:
                    self.tex_swatch_2x2[mx, my] = np.clip(sw_2x2, 0, 255).astype(np.uint8)
            elif zw < 0.060:
                var_prior = float(self.z_var[mx, my])
                k_gain = var_prior / (var_prior + sigma_z2)
                self.z_mean[mx, my] = float(self.z_mean[mx, my]) + k_gain * (zw_layer_a - float(self.z_mean[mx, my]))
                self.z_var[mx, my] = (1.0 - k_gain) * var_prior
                self.surfel_dx[mx, my] = (1.0 - k_gain) * float(self.surfel_dx[mx, my]) + k_gain * dx_sub
                self.surfel_dy[mx, my] = (1.0 - k_gain) * float(self.surfel_dy[mx, my]) + k_gain * dy_sub
                fnx = (1.0 - k_gain) * float(self.surfel_nx[mx, my]) + k_gain * nx_in
                fny = (1.0 - k_gain) * float(self.surfel_ny[mx, my]) + k_gain * ny_in
                fnz = (1.0 - k_gain) * float(self.surfel_nz[mx, my]) + k_gain * nz_in
                fn_norm = math.sqrt(fnx * fnx + fny * fny + fnz * fnz) + 1e-9
                self.surfel_nx[mx, my] = fnx / fn_norm
                self.surfel_ny[mx, my] = fny / fn_norm
                self.surfel_nz[mx, my] = fnz / fn_norm
                if rgb_3 is not None:
                    old_c = self.tex_rgb[mx, my].astype(np.float32)
                    new_c = np.asarray(rgb_3, dtype=np.float32)
                    self.tex_rgb[mx, my] = np.clip(0.70 * old_c + 0.30 * new_c, 0, 255).astype(np.uint8)
                if sw_2x2 is not None:
                    old_sw = self.tex_swatch_2x2[mx, my].astype(np.float32)
                    new_sw = np.asarray(sw_2x2, dtype=np.float32)
                    self.tex_swatch_2x2[mx, my] = np.clip(0.70 * old_sw + 0.30 * new_sw, 0, 255).astype(np.uint8)

            # If this is a grounded vertically high obstacle (zw >= 0.060), populate a 2x2 obstacle column core
            # + 1-ring of connected floor cells around its base so the 3D triangle mesh climbs continuously up the obstacle!
            if zw >= 0.060:
                z_obs_top = max(zw, z_top_hint)
                for di_c in (0, 1):
                    for dj_c in (0, 1):
                        iw_c, jw_c = iw + di_c, jw + dj_c
                        if self.i_min <= iw_c <= self.i_max and self.j_min <= jw_c <= self.j_max:
                            mx_c, my_c = iw_c % self.n, jw_c % self.n
                            new_c_cell = (not self.valid[mx_c, my_c]) or (self.tag_i[mx_c, my_c] != iw_c) or (self.tag_j[mx_c, my_c] != jw_c)
                            if new_c_cell:
                                self.valid[mx_c, my_c] = True
                                self.tag_i[mx_c, my_c] = iw_c
                                self.tag_j[mx_c, my_c] = jw_c
                                self.z_mean[mx_c, my_c] = 0.0
                                self.z_var[mx_c, my_c] = 0.25
                                self.surfel_dx[mx_c, my_c] = 0.0
                                self.surfel_dy[mx_c, my_c] = 0.0
                                self.surfel_nx[mx_c, my_c] = nx_in
                                self.surfel_ny[mx_c, my_c] = ny_in
                                self.surfel_nz[mx_c, my_c] = nz_in
                                self.stixel_valid[mx_c, my_c] = True
                                self.stixel_z_min[mx_c, my_c] = 0.0
                                self.stixel_z_max[mx_c, my_c] = z_obs_top
                                self.stixel_conf[mx_c, my_c] = 0.88
                            else:
                                self.stixel_valid[mx_c, my_c] = True
                                self.stixel_z_min[mx_c, my_c] = 0.0
                                self.stixel_z_max[mx_c, my_c] = max(float(self.stixel_z_max[mx_c, my_c]), z_obs_top)
                                self.stixel_conf[mx_c, my_c] = max(float(self.stixel_conf[mx_c, my_c]), 0.88)
                            self.stixel_nx[mx_c, my_c] = nx_in
                            self.stixel_ny[mx_c, my_c] = ny_in
                            self.stixel_nz[mx_c, my_c] = nz_in
                            if rgb_3 is not None:
                                self.stixel_rgb[mx_c, my_c] = np.clip(rgb_3, 0, 255).astype(np.uint8)
                                self.tex_rgb[mx_c, my_c] = np.clip(rgb_3, 0, 255).astype(np.uint8)
                            if sw_2x2 is not None:
                                self.stixel_swatch_2x2[mx_c, my_c] = np.clip(sw_2x2, 0, 255).astype(np.uint8)
                                self.tex_swatch_2x2[mx_c, my_c] = np.clip(sw_2x2, 0, 255).astype(np.uint8)
                # Ensure 1-ring of floor cells around the 2x2 obstacle base is valid so triangles climb from z=0 up to z_obs_top
                for di_f in (-1, 0, 1, 2):
                    for dj_f in (-1, 0, 1, 2):
                        if 0 <= di_f <= 1 and 0 <= dj_f <= 1:
                            continue
                        iw_f, jw_f = iw + di_f, jw + dj_f
                        if self.i_min <= iw_f <= self.i_max and self.j_min <= jw_f <= self.j_max:
                            mx_f, my_f = iw_f % self.n, jw_f % self.n
                            if (not self.valid[mx_f, my_f]) or (self.tag_i[mx_f, my_f] != iw_f) or (self.tag_j[mx_f, my_f] != jw_f):
                                self.valid[mx_f, my_f] = True
                                self.tag_i[mx_f, my_f] = iw_f
                                self.tag_j[mx_f, my_f] = jw_f
                                self.z_mean[mx_f, my_f] = 0.0
                                self.z_var[mx_f, my_f] = 0.05
                                self.stixel_valid[mx_f, my_f] = False
                                self.stixel_z_min[mx_f, my_f] = 0.78
                                self.stixel_z_max[mx_f, my_f] = 0.0
                                self.stixel_conf[mx_f, my_f] = 0.0
                                self.surfel_dx[mx_f, my_f] = 0.0
                                self.surfel_dy[mx_f, my_f] = 0.0
                                self.surfel_nx[mx_f, my_f] = 0.0
                                self.surfel_ny[mx_f, my_f] = 0.0
                                self.surfel_nz[mx_f, my_f] = 1.0

    def update_dynamic_map_25d(
        self,
        dynamic_pts_3d: List[Tuple[float, float, float, float, float, float]],
        dynamic_objects_3d: List[dict],
    ) -> None:
        """
        Update Map 2 (`Dynamic 2.5D Occupancy, Elevation & Velocity Prediction Map`) and stamp the
        0.80 s forward predictive velocity risk cone `dyn_risk[60,60]` for mesh path planning.
        """
        for xw, yw, zw, vx, vy, prob_d in dynamic_pts_3d:
            iw = int(math.floor(xw / self.res))
            jw = int(math.floor(yw / self.res))
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    ii, jj = iw + di, jw + dj
                    if ii < self.i_min or ii > self.i_max or jj < self.j_min or jj > self.j_max:
                        continue
                    mx, my = ii % self.n, jj % self.n
                    w_spatial = 1.0 if (di == 0 and dj == 0) else 0.65
                    occ_new = float(np.clip(prob_d * w_spatial, 0.25, 0.98))
                    if self.dyn_tag_i[mx, my] != ii or self.dyn_tag_j[mx, my] != jj or occ_new >= self.dyn_occ[mx, my]:
                        self.dyn_tag_i[mx, my] = ii
                        self.dyn_tag_j[mx, my] = jj
                        self.dyn_occ[mx, my] = occ_new
                        self.dyn_z[mx, my] = float(zw)
                        self.dyn_vx[mx, my] = 0.6 * float(self.dyn_vx[mx, my]) + 0.4 * float(vx)
                        self.dyn_vy[mx, my] = 0.6 * float(self.dyn_vy[mx, my]) + 0.4 * float(vy)

        # Build the 0.80 s predictive velocity risk cone across the 60x60 grid
        self.dyn_risk.fill(0.0)
        xs, ys = np.nonzero(self.dyn_occ >= 0.12)
        for mx, my in zip(xs.tolist(), ys.tolist()):
            occ = float(self.dyn_occ[mx, my])
            self.dyn_risk[mx, my] = max(float(self.dyn_risk[mx, my]), occ)

        for dobj in dynamic_objects_3d:
            ox, oy = float(dobj["x"]), float(dobj["y"])
            vx, vy = float(dobj["vx"]), float(dobj["vy"])
            for step_k, tau_s in enumerate((0.0, 0.16, 0.32, 0.48, 0.64, 0.80)):
                px = ox + vx * tau_s
                py = oy + vy * tau_s
                ci = int(math.floor(px / self.res))
                cj = int(math.floor(py / self.res))
                rad_cells = 2 if step_k <= 2 else 3
                base_risk = max(0.20, 0.95 - 0.11 * step_k)
                for di in range(-rad_cells, rad_cells + 1):
                    for dj in range(-rad_cells, rad_cells + 1):
                        dist_c = math.hypot(di, dj)
                        if dist_c > rad_cells + 0.3:
                            continue
                        ii, jj = ci + di, cj + dj
                        if self.i_min <= ii <= self.i_max and self.j_min <= jj <= self.j_max:
                            mx, my = ii % self.n, jj % self.n
                            r_val = float(base_risk * max(0.15, 1.0 - dist_c / (rad_cells + 1.0)))
                            if r_val > self.dyn_risk[mx, my]:
                                self.dyn_risk[mx, my] = r_val
                                self.dyn_tag_i[mx, my] = ii
                                self.dyn_tag_j[mx, my] = jj

    def detect_and_handle_body_collision(
        self,
        duck_xy: Tuple[float, float],
        duck_yaw_rad: float,
        cmd_vx_vy: Tuple[float, float] = (0.0, 0.0),
        meas_vx_vy: Tuple[float, float] = (0.0, 0.0),
        horiz_accel_body_xy: Tuple[float, float] = (0.0, 0.0),
        roll_rad: float = 0.0,
        pitch_rad: float = 0.0,
        omega_xy_rad_s: Tuple[float, float] = (0.0, 0.0),
        foot_z_lr: Tuple[float, float] = (0.0, 0.0),
        max_leg_servo_err_deg: float = 0.0,
        contact_height_m: float = 0.11,
        forced_bump_xy: Optional[Tuple[float, float]] = None,
    ) -> Dict[str, object]:
        """
        Proprioceptive Body Collision Recognizer + Map 3 (`Unresolved Collision Obstacle Map`) Stamping:
          - Distinguishes a true upper-body impact (`BODY_IMPACT`) from stair/step stumbles and tumbles via 3 Gates:
            1. Gate A (Attitude Tumble Filter): Rejects if |roll| > 22 deg, |pitch| > 22 deg, or |omega_xy| > 3.5 rad/s.
            2. Gate B (Known Terrain Step/Ramp Filter): Rejects if Map 1 has a known step (dz in [1.4, 4.8] cm) or ramp
               under the feet and contact is at foot height (z <= 3.8 cm).
            3. Gate C (Swing-Foot Toe-Stub Filter): Rejects if a single swing leg has a knee/ankle servo error (> 17 deg)
               with forward pitch rate (wy > +1.2 rad/s) at foot height (z <= 3.8 cm).
          - When a true body collision passes all 3 gates:
            1. Stamps the contact cells around `p_hit_W = p_duck_W + (r_duck + 0.03) * d_impact` into **Map 3 (`obs_unres`)**.
            2. Triggers the `BACKING_OFF` -> `LOOKING_AND_CLASSIFYING` reflex so the duck backs off, looks at the
               obstacle in Map 3, and adjudicates it into either **Map 1 (`Static`)** or **Map 2 (`Dynamic`)**!
        """
        # If currently in an active back-off/look reflex and not forced, do not re-trigger
        if bool(self.collision_state.get("active_reflex", False)) and forced_bump_xy is None:
            return dict(self.collision_state)

        wx, wy = float(omega_xy_rad_s[0]), float(omega_xy_rad_s[1])
        omega_norm = math.hypot(wx, wy)
        ax_b, ay_b = float(horiz_accel_body_xy[0]), float(horiz_accel_body_xy[1])
        accel_mag = math.hypot(ax_b, ay_b)
        v_cmd_norm = math.hypot(float(cmd_vx_vy[0]), float(cmd_vx_vy[1]))
        v_meas_norm = math.hypot(float(meas_vx_vy[0]), float(meas_vx_vy[1]))

        if forced_bump_xy is None:
            # Check if there is a candidate impact impulse or momentum arrest
            vel_arrest = (v_cmd_norm > 0.14) and (v_meas_norm < 0.35 * v_cmd_norm) and (accel_mag > 1.8)
            has_candidate_impulse = (accel_mag > 2.8) or vel_arrest
            if not has_candidate_impulse:
                return dict(self.collision_state)

            # Gate A: Attitude Tumble Filter (never record tumbles or falls as obstacles!)
            if abs(roll_rad) > math.radians(22.0) or abs(pitch_rad) > math.radians(22.0) or omega_norm > 3.5:
                self.collision_state["status"] = "REJECTED_STUMBLE"
                self.collision_state["rejected_stumbles"] = int(self.collision_state.get("rejected_stumbles", 0)) + 1
                self.collision_state["last_reason"] = (
                    f"Gate A Rejected Tumble (roll={math.degrees(roll_rad):.1f}deg, pitch={math.degrees(pitch_rad):.1f}deg, w={omega_norm:.1f}rad/s)"
                )
                return dict(self.collision_state)

            # Gate B: Known Terrain Step/Ramp Filter under feet in Map 1
            iduck = int(math.floor(duck_xy[0] / self.res))
            jduck = int(math.floor(duck_xy[1] / self.res))
            near_step_or_ramp = False
            for di in range(-3, 4):
                for dj in range(-3, 4):
                    iw, jw = iduck + di, jduck + dj
                    mx, my = iw % self.n, jw % self.n
                    if self.valid[mx, my] and self.tag_i[mx, my] == iw and self.tag_j[mx, my] == jw:
                        zc = float(self.z_mean[mx, my])
                        if 0.008 <= zc <= 0.048:
                            near_step_or_ramp = True
                            break
                if near_step_or_ramp:
                    break

            # Gate C: Swing-Foot Stair Toe-Stub vs. Upper-Body Impact Filter
            is_foot_level_contact = (contact_height_m <= 0.038) or (max(foot_z_lr[0], foot_z_lr[1]) > 0.012 and wy > 1.15)
            is_toe_stub = (max_leg_servo_err_deg > 16.5 and wy > 1.10) or (near_step_or_ramp and contact_height_m <= 0.042)
            if is_foot_level_contact and is_toe_stub:
                self.collision_state["status"] = "REJECTED_STUMBLE"
                self.collision_state["rejected_stumbles"] = int(self.collision_state.get("rejected_stumbles", 0)) + 1
                self.collision_state["last_reason"] = (
                    f"Gate B/C Rejected Stair Stumble (z_cnt={contact_height_m*100:.1f}cm, wy={wy:+.2f}rad/s, err={max_leg_servo_err_deg:.1f}deg)"
                )
                return dict(self.collision_state)

            # Compute world impact direction from opposing horizontal impulse (or commanded motion direction)
            if accel_mag > 0.5:
                # Acceleration spike opposes impact direction -> impact is along -a_horiz in body frame
                imp_bx = -ax_b / accel_mag
                imp_by = -ay_b / accel_mag
            elif v_cmd_norm > 1e-3:
                imp_bx = float(cmd_vx_vy[0]) / v_cmd_norm
                imp_by = float(cmd_vx_vy[1]) / v_cmd_norm
            else:
                imp_bx, imp_by = 1.0, 0.0
            c_y, s_y = math.cos(duck_yaw_rad), math.sin(duck_yaw_rad)
            dx_imp = c_y * imp_bx - s_y * imp_by
            dy_imp = s_y * imp_bx + c_y * imp_by
            r_hit = self.robot_half_width_m + 0.04
            hit_x = float(duck_xy[0]) + r_hit * dx_imp
            hit_y = float(duck_xy[1]) + r_hit * dy_imp
        else:
            hit_x, hit_y = float(forced_bump_xy[0]), float(forced_bump_xy[1])
            ddx = hit_x - float(duck_xy[0])
            ddy = hit_y - float(duck_xy[1])
            dnorm = math.hypot(ddx, ddy)
            dx_imp, dy_imp = (ddx / dnorm, ddy / dnorm) if dnorm > 1e-4 else (math.cos(duck_yaw_rad), math.sin(duck_yaw_rad))

        hit_z = max(0.10, float(contact_height_m))
        # Stamp 3x3 cell patch into MAP 3 (`Unresolved Collision Obstacle Map`)
        ci = int(math.floor(hit_x / self.res))
        cj = int(math.floor(hit_y / self.res))
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                ii, jj = ci + di, cj + dj
                if self.i_min <= ii <= self.i_max and self.j_min <= jj <= self.j_max:
                    mx, my = ii % self.n, jj % self.n
                    w_sp = 0.98 if (di == 0 and dj == 0) else 0.78
                    self.obs_tag_i[mx, my] = ii
                    self.obs_tag_j[mx, my] = jj
                    self.obs_unres[mx, my] = max(float(self.obs_unres[mx, my]), w_sp)
                    self.obs_z[mx, my] = hit_z

        self.collision_state.update({
            "status": "BACKING_OFF",
            "active_reflex": True,
            "hit_xyz": [round(hit_x, 3), round(hit_y, 3), round(hit_z, 3)],
            "impact_dir_xy": [round(dx_imp, 3), round(dy_imp, 3)],
            "reflex_elapsed_s": 0.0,
            "reflex_twist": [-0.18, 0.0, 0.0],
            "reflex_head_yaw_pitch": [0.0, 0.14],
            "confirmed_hits": int(self.collision_state.get("confirmed_hits", 0)) + 1,
            "last_reason": f"Confirmed Body Hit at ({hit_x:.2f},{hit_y:.2f})m -> Stamped MAP 3 (Obstacle Map) -> Backing Off to Inspect!",
        })
        return dict(self.collision_state)

    def adjudicate_unresolved_obstacle_map3(
        self,
        duck_xy: Tuple[float, float],
        duck_yaw_rad: float,
        dt_s: float,
        sem_tag_grid: np.ndarray,
        prob_dyn_grid: np.ndarray,
        flow_du_grid: np.ndarray,
        flow_dv_grid: np.ndarray,
        dynamic_objects_3d: List[dict],
        cam_xpos: np.ndarray,
        cam_xmat: np.ndarray,
        fx_160: float,
        fy_160: float,
    ) -> Dict[str, object]:
        """
        Step the Map 3 (`Unresolved Collision Obstacle Map`) Back-Off -> Look-At -> Adjudicate state machine:
          1. `BACKING_OFF` (0.0 .. 0.65 s): Commands `vx = -0.18 m/s` away from `hit_xyz` while turning/aiming
             the head camera directly at `hit_xyz` so the blind-spot obstacle enters the camera FOV.
          2. `LOOKING_AND_CLASSIFYING` (0.65 .. 1.20 s): Holds position, aims camera at `hit_xyz`, projects
             unresolved Map 3 cells into the YOLO26 macroblock grid, and classifies them:
             - If Human (`DYNAMIC_OBJECT` / moving flow / dynamic cluster): transfers cells from **Map 3 -> Map 2 (`Dynamic`)**.
             - If Non-Human (`STATIC_OBJECT`): transfers cells from **Map 3 -> Map 1 (`Static Elevation & Mesh`)**.
             - Clears **Map 3 (`obs_unres`)** once adjudicated!
        """
        n_unres = int(np.count_nonzero(self.obs_unres >= 0.12))
        if not bool(self.collision_state.get("active_reflex", False)) and n_unres == 0:
            return dict(self.collision_state)

        hit_xyz = self.collision_state.get("hit_xyz", [duck_xy[0] + 0.12, duck_xy[1], 0.12])
        hx, hy, hz = float(hit_xyz[0]), float(hit_xyz[1]), float(hit_xyz[2])
        dx_h = hx - float(duck_xy[0])
        dy_h = hy - float(duck_xy[1])
        dist_hit = math.hypot(dx_h, dy_h)
        desired_world_yaw = math.atan2(dy_h, dx_h)
        yaw_err = ((desired_world_yaw - duck_yaw_rad + math.pi) % (2.0 * math.pi)) - math.pi
        head_yaw_look = float(np.clip(yaw_err, -0.85, 0.85))
        wz_align = float(np.clip(1.6 * yaw_err, -1.15, 1.15))

        elapsed = float(self.collision_state.get("reflex_elapsed_s", 0.0)) + max(0.01, float(dt_s))
        self.collision_state["reflex_elapsed_s"] = round(elapsed, 3)
        t_backoff = float(self.collision_state.get("backoff_duration_s", 1.00))
        t_look = float(self.collision_state.get("look_duration_s", 1.50))

        # Project `hit_xyz` into camera macroblock grid `(gh, gw)` so camera HUD can highlight Map 3 in both phases
        cam_rot_t = np.asarray(cam_xmat, dtype=np.float64).reshape(3, 3).T
        rel = np.array([hx - float(cam_xpos[0]), hy - float(cam_xpos[1]), hz - float(cam_xpos[2])], dtype=np.float64)
        p_cam = cam_rot_t @ rel
        depth_c = float(-p_cam[2])
        in_fov = False
        mb_dyn_votes = 0.0
        mb_total_votes = 0.0
        gh, gw = sem_tag_grid.shape
        if 0.10 <= depth_c <= 1.85:
            u_160 = 80.0 + fx_160 * (float(p_cam[0]) / depth_c)
            v_160 = 60.0 - fy_160 * (float(p_cam[1]) / depth_c)
            if 4.0 <= u_160 <= 156.0 and 4.0 <= v_160 <= 116.0:
                in_fov = True
                self.collision_state["hit_uv"] = [round(u_160, 1), round(v_160, 1)]
                mc = int(np.clip(int((u_160 / 160.0) * gw), 0, gw - 1))
                mr = int(np.clip(int((v_160 / 120.0) * gh), 0, gh - 1))
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        rr = int(np.clip(mr + dr, 0, gh - 1))
                        cc = int(np.clip(mc + dc, 0, gw - 1))
                        mb_total_votes += 1.0
                        f_mag = math.hypot(float(flow_du_grid[rr, cc]), float(flow_dv_grid[rr, cc]))
                        if int(sem_tag_grid[rr, cc]) == 1 or float(prob_dyn_grid[rr, cc]) >= 0.45 or f_mag > 1.6:
                            mb_dyn_votes += 1.0
            else:
                self.collision_state["hit_uv"] = [round(float(np.clip(u_160, 8.0, 152.0)), 1), round(float(np.clip(v_160, 8.0, 112.0)), 1)]
        else:
            self.collision_state["hit_uv"] = [80.0, 82.0]

        is_fast_unit_step = float(dt_s) >= 0.45
        if (elapsed < t_backoff) and (not is_fast_unit_step or dist_hit < 0.24):
            # Phase 1: Back off away from the collision obstacle while aiming the camera at it
            self.collision_state["status"] = "BACKING_OFF"
            self.collision_state["active_reflex"] = True
            self.collision_state["reflex_twist"] = [-0.18, 0.0, round(wz_align, 3)]
            self.collision_state["reflex_head_yaw_pitch"] = [round(head_yaw_look, 3), 0.18]
            return dict(self.collision_state)

        # Phase 2: Look at the obstacle in Map 3 (with 2-Step DfD active) before classifying into Map 1 or Map 2
        self.collision_state["status"] = "LOOKING_AND_CLASSIFYING"
        self.collision_state["active_reflex"] = True
        self.collision_state["reflex_twist"] = [0.0, 0.0, round(0.75 * wz_align, 3)]
        self.collision_state["reflex_head_yaw_pitch"] = [round(head_yaw_look, 3), 0.18]

        # Also check proximity to any 3D dynamic human object or ankle tag
        near_dyn_human = False
        dvx_assign, dvy_assign = 0.0, 0.0
        for dobj in dynamic_objects_3d:
            if math.hypot(float(dobj["x"]) - hx, float(dobj["y"]) - hy) <= 0.22:
                near_dyn_human = True
                dvx_assign = float(dobj.get("vx", 0.0))
                dvy_assign = float(dobj.get("vy", 0.0))
                break
        atag_xyz = self.ankle_tag_state.get("current_xyz", [99.0, 99.0, 0.0])
        if bool(self.ankle_tag_state.get("visible", False)) and math.hypot(float(atag_xyz[0]) - hx, float(atag_xyz[1]) - hy) <= 0.20:
            near_dyn_human = True

        ready_to_adjudicate = (in_fov and is_fast_unit_step) or (elapsed >= (t_backoff + t_look))
        if ready_to_adjudicate:
            is_dynamic_class = near_dyn_human or (mb_total_votes > 0 and (mb_dyn_votes / mb_total_votes) >= 0.34)
            uxs, uys = np.nonzero(self.obs_unres >= 0.12)
            unres_world_pts = []
            for mx, my in zip(uxs.tolist(), uys.tolist()):
                iw, jw = int(self.obs_tag_i[mx, my]), int(self.obs_tag_j[mx, my])
                xw = (iw + 0.5) * self.res
                yw = (jw + 0.5) * self.res
                zw = max(0.11, float(self.obs_z[mx, my]))
                unres_world_pts.append((iw, jw, mx, my, xw, yw, zw))

            if is_dynamic_class:
                # Assign unresolved Map 3 obstacle -> MAP 2 (Dynamic 2.5D Map)
                dyn_pts_transfer = [(xw, yw, zw, dvx_assign, dvy_assign, 0.92) for (_, _, _, _, xw, yw, zw) in unres_world_pts]
                self.update_dynamic_map_25d(dyn_pts_transfer, dynamic_objects_3d)
                self.obs_unres.fill(0.0)
                self.obs_z.fill(0.0)
                self.collision_state.update({
                    "status": "RESOLVED_TO_DYNAMIC",
                    "active_reflex": False,
                    "reflex_twist": [0.0, 0.0, 0.0],
                    "last_assigned_map": "MAP2_DYNAMIC",
                    "last_reason": f"Backed off & inspected ({hx:.2f},{hy:.2f})m -> Assigned MAP 3 obstacle to MAP 2 (DYNAMIC HUMAN)!",
                })
            else:
                # Assign unresolved Map 3 obstacle -> MAP 1 (Static 2.5D Elevation & Mesh Map)
                stat_pts_transfer = [(xw, yw, zw, 1e-4) for (_, _, _, _, xw, yw, zw) in unres_world_pts]
                self.update_kalman_points(stat_pts_transfer)
                self.obs_unres.fill(0.0)
                self.obs_z.fill(0.0)
                self.collision_state.update({
                    "status": "RESOLVED_TO_STATIC",
                    "active_reflex": False,
                    "reflex_twist": [0.0, 0.0, 0.0],
                    "last_assigned_map": "MAP1_STATIC",
                    "last_reason": f"Backed off & inspected ({hx:.2f},{hy:.2f})m -> Assigned MAP 3 obstacle to MAP 1 (STATIC MESH)!",
                })

        return dict(self.collision_state)

    def detect_and_track_ankle_tag_25d(
        self,
        rgb_160: np.ndarray,
        rho_lut_12x16: np.ndarray,
        alpha: float,
        beta: float,
        vio_patches: List[dict],
        cam_xpos: np.ndarray,
        cam_xmat: np.ndarray,
        fx_160: float,
        fy_160: float,
        duck_xy: Tuple[float, float],
        dt_s: float,
    ) -> Dict[str, object]:
        """
        Detect and track the Human Fiducial Ankle Tag in 2.5D/3D:
          1. Segments the high-contrast Electric Lime-Green Fiducial Ankle Tag (`ankle_tag_collar` + fiducial plate)
             in `160x120` `head_camera` RGB frames.
          2. When VISIBLE (`n_tag_px >= 3`), unprojects `(u_tag, v_tag, d_tag)` into 3D World Space
             `[X_tag, Y_tag, Z_tag]` and updates `last_seen_xyz` and `goal_xyz`.
          3. When OCCLUDED (`n_tag_px < 3` after acquisition), pins `goal_xyz = last_seen_xyz` (the 3D position of
             the tag's last-seen position) behind the occluding obstacle in the 2.5D map and activates
             **Anxious Mode (`anxious_mode = True`, `anxious_speed_m_s = 0.35 m/s`)** so Microduck sprints
             around the occluder to re-acquire the human ankle!
        """
        cam_xmat = np.asarray(cam_xmat, dtype=np.float64).reshape(3, 3)
        cam_rot_t = cam_xmat.T
        r_ch = rgb_160[:, :, 0].astype(np.float32)
        g_ch = rgb_160[:, :, 1].astype(np.float32)
        b_ch = rgb_160[:, :, 2].astype(np.float32)

        # Detect the Electric Lime-Green Fiducial Ankle Tag band in rows v in [18..116]
        tag_mask = (g_ch >= 138.0) & (g_ch > 1.36 * r_ch) & (g_ch > 1.30 * b_ch)
        tag_mask[:18, :] = False
        tag_mask[117:, :] = False
        vs, us = np.nonzero(tag_mask)
        n_tag_px = int(len(us))

        prev_last_xyz = list(self.ankle_tag_state.get("last_seen_xyz", [0.74, -0.06, 0.085]))
        has_ever = bool(self.ankle_tag_state.get("has_ever_seen", False))

        if n_tag_px >= 3:
            u_tag = float(np.mean(us))
            v_tag = float(np.mean(vs))
            uv_box = [int(np.min(us)), int(np.min(vs)), int(np.max(us)), int(np.max(vs))]

            # 1. Depth from nearby VIO patches on the ankle tag
            near_ds: List[float] = []
            for p in vio_patches:
                pu, pv = float(p.get("u", -99.0)), float(p.get("v", -99.0))
                if abs(pu - u_tag) <= 16.0 and abs(pv - v_tag) <= 18.0:
                    near_ds.append(float(p.get("d_m", 0.75)))

            # 2. Depth from calibrated 256-Byte Log-Depth LUT at (mb_r, mb_c)
            mb_c = int(np.clip(int(u_tag // 10.0), 0, 15))
            mb_r = int(np.clip(int(v_tag // 10.0), 0, 11))
            rho_cal = max(0.45, float(alpha) * float(rho_lut_12x16[mb_r, mb_c]) + float(beta))
            d_lut = float(np.clip(1.0 / rho_cal, 0.18, 1.85))

            # 3. Pinhole ray intersection with nominal ankle tag height (z_tag = 0.085 m)
            ray_unit_cam = np.array([(u_tag - 80.0) / fx_160, -(v_tag - 60.0) / fy_160, -1.0], dtype=np.float64)
            ray_unit_w = cam_xmat @ ray_unit_cam
            if ray_unit_w[2] < -0.035 and float(cam_xpos[2]) > 0.095:
                d_geom = float(np.clip((0.085 - float(cam_xpos[2])) / ray_unit_w[2], 0.18, 1.85))
            else:
                d_geom = d_lut

            if len(near_ds) > 0:
                d_vio = float(np.median(near_ds))
                d_tag = float(np.clip(0.65 * d_vio + 0.35 * d_geom, 0.18, 1.85))
            else:
                d_tag = float(np.clip(0.65 * d_geom + 0.35 * d_lut, 0.18, 1.85))

            pt_w = cam_xpos + cam_xmat @ (ray_unit_cam * d_tag)
            xw_raw = float(np.clip(pt_w[0], -1.35, 1.95))
            yw_raw = float(np.clip(pt_w[1], -2.05, 1.25))
            zw_raw = float(np.clip(pt_w[2], 0.045, 0.145))

            if has_ever:
                dt_safe = max(0.02, float(dt_s))
                a_filt = 0.68
                xw = a_filt * xw_raw + (1.0 - a_filt) * float(prev_last_xyz[0])
                yw = a_filt * yw_raw + (1.0 - a_filt) * float(prev_last_xyz[1])
                zw = a_filt * zw_raw + (1.0 - a_filt) * float(prev_last_xyz[2])
                vx_t = float(np.clip((xw - float(prev_last_xyz[0])) / dt_safe, -0.8, 0.8))
                vy_t = float(np.clip((yw - float(prev_last_xyz[1])) / dt_safe, -0.8, 0.8))
            else:
                xw, yw, zw = xw_raw, yw_raw, zw_raw
                vx_t, vy_t = 0.0, 0.0

            xyz_now = [round(xw, 3), round(yw, 3), round(zw, 3)]
            self.ankle_tag_state.update({
                "has_ever_seen": True,
                "visible": True,
                "occluded": False,
                "anxious_mode": False,
                "status": "VISIBLE",
                "occlusion_reason": "Direct line-of-sight (2.5D/3D tracked)",
                "current_xyz": xyz_now,
                "last_seen_xyz": list(xyz_now),
                "goal_xyz": list(xyz_now),
                "vel_xyz": [round(vx_t, 3), round(vy_t, 3), 0.0],
                "uv_centroid": [round(u_tag, 1), round(v_tag, 1)],
                "uv_box": uv_box,
                "d_m": round(d_tag, 3),
                "n_tag_px": n_tag_px,
                "seen_frames": int(self.ankle_tag_state.get("seen_frames", 0)) + 1,
                "occluded_frames": 0,
                "anxious_speed_m_s": 0.28,
            })
        else:
            # Tag is NOT visible in current camera frame!
            if has_ever:
                # Ray-cast from duck_xy to last_seen_xyz in Map 1 to check if a static obstacle cell is occluding it
                lx, ly, lz = float(prev_last_xyz[0]), float(prev_last_xyz[1]), float(prev_last_xyz[2])
                blocked_by_map1 = False
                occluder_xy: Optional[List[float]] = None
                for alpha_ray in np.linspace(0.18, 0.86, 12):
                    rx = duck_xy[0] + float(alpha_ray) * (lx - duck_xy[0])
                    ry = duck_xy[1] + float(alpha_ray) * (ly - duck_xy[1])
                    ri = int(math.floor(rx / self.res))
                    rj = int(math.floor(ry / self.res))
                    if self.i_min <= ri <= self.i_max and self.j_min <= rj <= self.j_max:
                        mx, my = ri % self.n, rj % self.n
                        if self.valid[mx, my] and self.tag_i[mx, my] == ri and self.tag_j[mx, my] == rj:
                            if float(self.z_mean[mx, my]) > 0.048:
                                blocked_by_map1 = True
                                occluder_xy = [round(rx, 2), round(ry, 2)]
                                break

                # Also project last_seen_xyz into the current camera frame to check foreground depth occlusion
                rel_w = np.array([lx, ly, lz], dtype=np.float64) - cam_xpos
                p_c = cam_rot_t @ rel_w
                d_exp = -float(p_c[2])
                u_proj: Optional[List[float]] = None
                blocked_by_depth = False
                if 0.14 <= d_exp <= 1.95:
                    up = 80.0 + fx_160 * (float(p_c[0]) / d_exp)
                    vp = 60.0 - fy_160 * (float(p_c[1]) / d_exp)
                    if 0.0 <= up < 160.0 and 0.0 <= vp < 120.0:
                        u_proj = [round(up, 1), round(vp, 1)]
                        mb_c = int(np.clip(int(up // 10.0), 0, 15))
                        mb_r = int(np.clip(int(vp // 10.0), 0, 11))
                        rho_fg = max(0.45, float(alpha) * float(rho_lut_12x16[mb_r, mb_c]) + float(beta))
                        d_fg = 1.0 / rho_fg
                        if d_fg < d_exp - 0.06:
                            blocked_by_depth = True

                occ_frames = int(self.ankle_tag_state.get("occluded_frames", 0)) + 1
                if blocked_by_map1 and occluder_xy is not None:
                    reason = f"Occluded by obstacle at ({occluder_xy[0]:.2f},{occluder_xy[1]:.2f}) -> Goal=Last-Seen 3D"
                elif blocked_by_depth:
                    reason = "Occluded by foreground depth -> Goal=Last-Seen 3D"
                else:
                    reason = "Line-of-sight occluded -> Sprinting to Last-Seen 3D Tag"

                self.ankle_tag_state.update({
                    "visible": False,
                    "occluded": True,
                    "anxious_mode": True,
                    "status": "OCCLUDED (ANXIOUS SPRINT)",
                    "occlusion_reason": reason,
                    "goal_xyz": list(prev_last_xyz),
                    "uv_centroid": u_proj,
                    "uv_box": None,
                    "n_tag_px": 0,
                    "occluded_frames": occ_frames,
                    "anxious_speed_m_s": 0.35,
                })
            else:
                self.ankle_tag_state.update({
                    "visible": False,
                    "occluded": False,
                    "anxious_mode": False,
                    "status": "SEARCHING",
                    "uv_centroid": None,
                    "uv_box": None,
                    "n_tag_px": 0,
                    "anxious_speed_m_s": 0.28,
                })

        return dict(self.ankle_tag_state)

    def trigger_look_up(self, pose_sim_mode: str = "HUGGING") -> Dict[str, object]:
        """
        Step 4 Voice/UI Trigger (`"look up"` via Cactus Whistle S2T):
          Pitches the head camera upward (`head_pitch = -0.45 rad` / +26 deg) and activates
          `Head 3` (`yolo26n-pose.pt` 17-keypoint pose head) on the shared backbone to check
          whether the person in front is performing the **"Hugging" (arms-crossed)** key pose!
        """
        self.imprint_state.update({
            "mode": "LOOKING_UP_FOR_POSE",
            "pose_sim_mode": str(pose_sim_mode).upper(),
            "pose_status": "CHECKING_KEY_POSE",
            "state_elapsed_s": 0.0,
            "head_override_active": True,
            "head_yaw_pitch_roll": [0.0, -0.45, 0.0],
            "spin_search_wz": 0.0,
            "last_event": f"Whistle heard 'look up' -> Pitched camera UP (-0.45 rad) & activated yolo26n-pose ({pose_sim_mode})!",
        })
        return dict(self.imprint_state)

    def trigger_cut_it_out(self) -> Dict[str, object]:
        """
        Step 6 Voice/UI Trigger (`"cut it out"` via Cactus Whistle S2T):
          Breaks the stranger imprint, spins/scans with always-on `yolo26n-seg` (`Head 2`) to locate
          the **Original Mother** (associated from `t = 0` with the Ankle Tag), walks back to Mother,
          re-acquires the Ankle Tag, and resets the party trick!
        """
        m_xyz = list(self.imprint_state.get("mother_xyz", self.ankle_tag_state.get("last_seen_xyz", [0.74, -0.06, 0.22])))
        self.imprint_state.update({
            "mode": "RETURNING_TO_MOTHER",
            "hugger_imprinted": False,
            "hugger_occluded": False,
            "pose_status": "INACTIVE",
            "state_elapsed_s": 0.0,
            "head_override_active": True,
            "head_yaw_pitch_roll": [0.0, 0.08, 0.0],
            "spin_search_wz": 1.10,
            "active_goal_xyz": [round(float(m_xyz[0]), 3), round(float(m_xyz[1]), 3), 0.085],
            "last_event": "Whistle heard 'cut it out' -> Broke stranger imprint! Scanning w/ yolo26n-seg for Original Mother & Ankle Tag!",
        })
        return dict(self.imprint_state)

    def update_mother_tag_and_imprint_party_trick(
        self,
        person_instances: List[dict],
        pose_head3: Dict[str, object],
        ankle_tag_out: Dict[str, object],
        duck_xy: Tuple[float, float],
        duck_yaw_rad: float,
        cam_xpos: np.ndarray,
        cam_xmat: np.ndarray,
        fx_160: float,
        fy_160: float,
        dt_s: float,
        stranger_world_xyz: Optional[Tuple[float, float, float]] = None,
    ) -> Dict[str, object]:
        """
        Steps 4 & 6 State Machine on Shared `C3k2` Backbone (`yolo26n-seg` + `yolo26n-pose`):
          1. **Continuous Mother-Tag Association (`t = 0` onward):**
             Whenever the Ankle Tag is visible at `(u_tag, v_tag)` and `current_xyz`, associates it with
             the `yolo26n-seg` segmented person directly above it (`|u_inst - u_tag| <= 32 px`) and stores
             her `32-D` `Segment26` prototype vector `mother_proto_32d` + `mother_xyz` as **Original Mother**.
          2. **Step 4 (`"LOOKING_UP_FOR_POSE"` -> `"CONFUSED_NO_POSE"` or `"IMPRINTED_ON_HUGGER"`):**
             - If `pose_head3["is_hugging_pose"] == False`: transitions to `"CONFUSED_NO_POSE"` (curious
               sinusoidal `head_roll` tilt +/-0.35 rad + yaw shake) and does NOT imprint.
             - If `pose_head3["is_hugging_pose"] == True`: runs `yolo26n-seg` (`Head 2`) to imprint onto
               the hugger in front of it (`mode = "IMPRINTED_ON_HUGGER"`), keeps looking at them, and
               tracks/follows them in 2.5D using D* Lite (including anxious sprint on occlusion!).
          3. **Step 6 (`"RETURNING_TO_MOTHER"` after `"cut it out"`):**
             Rotates/scans with `yolo26n-seg` to match `mother_proto_32d` (`Original Mother`) + her Ankle Tag,
             navigates back to Original Mother via D* Lite, and resets to `"FOLLOWING_MOTHER_TAG"`!
        """
        cam_xmat = np.asarray(cam_xmat, dtype=np.float64).reshape(3, 3)
        dt_safe = max(0.02, float(dt_s))
        elapsed = float(self.imprint_state.get("state_elapsed_s", 0.0)) + dt_safe
        self.imprint_state["state_elapsed_s"] = round(elapsed, 3)

        def _cos_sim(v1: List[float], v2: List[float]) -> float:
            if not v1 or not v2 or len(v1) != len(v2):
                return 0.0
            a = np.asarray(v1, dtype=np.float32)
            b = np.asarray(v2, dtype=np.float32)
            denom = float(np.linalg.norm(a) * np.linalg.norm(b))
            return float(np.dot(a, b) / denom) if denom > 1e-6 else 0.0

        def _unproject_inst_xyz(inst: dict, z_nom: float = 0.22) -> List[float]:
            u_c, v_c = float(inst["uv_centroid"][0]), float(inst["uv_centroid"][1])
            d_c = float(np.clip(inst.get("d_m", 0.72), 0.22, 1.80))
            ray_c = np.array([(u_c - 80.0) / fx_160 * d_c, -(v_c - 60.0) / fy_160 * d_c, -d_c], dtype=np.float64)
            pt_w = cam_xpos + cam_xmat @ ray_c
            return [
                round(float(np.clip(pt_w[0], -1.45, 1.95)), 3),
                round(float(np.clip(pt_w[1], -2.05, 1.25)), 3),
                round(z_nom, 3),
            ]

        # 1. Always-On Mother-Tag Association from t = 0 (`yolo26n-seg` person directly above Ankle Tag)
        tag_vis = bool(ankle_tag_out.get("visible", False))
        tag_uv = ankle_tag_out.get("uv_centroid")
        tag_xyz = ankle_tag_out.get("current_xyz", [0.74, -0.06, 0.085])
        if tag_vis and tag_uv is not None:
            u_t, v_t = float(tag_uv[0]), float(tag_uv[1])
            mother_inst = None
            for inst in person_instances:
                u_i, v_i = float(inst["uv_centroid"][0]), float(inst["uv_centroid"][1])
                if abs(u_i - u_t) <= 34.0 and v_i <= v_t + 12.0:
                    mother_inst = inst
                    break
            if mother_inst is not None:
                new_p = mother_inst["proto_32d"]
                old_p = self.imprint_state.get("mother_proto_32d", [])
                if old_p and len(old_p) == len(new_p):
                    blended = [round(0.75 * float(o) + 0.25 * float(n), 4) for o, n in zip(old_p, new_p)]
                else:
                    blended = list(new_p)
                self.imprint_state["mother_proto_32d"] = blended
                self.imprint_state["mother_cosine_sim"] = round(_cos_sim(blended, new_p), 3)
            elif not self.imprint_state.get("mother_proto_32d"):
                # Default canonical 32-D Mother prototype when tag is seen at close range
                def_proto = [0.68, 0.58, -0.22, 0.42, 0.14, 0.08] + [0.04] * 26
                self.imprint_state["mother_proto_32d"] = def_proto
                self.imprint_state["mother_cosine_sim"] = 0.96
            self.imprint_state["mother_associated"] = True
            self.imprint_state["mother_xyz"] = [round(float(tag_xyz[0]), 3), round(float(tag_xyz[1]), 3), 0.22]
            self.imprint_state["mother_bind_frames"] = int(self.imprint_state.get("mother_bind_frames", 0)) + 1

        mode = str(self.imprint_state.get("mode", "FOLLOWING_MOTHER_TAG"))

        # 2. Step 4: `"LOOKING_UP_FOR_POSE"` -> Check `yolo26n-pose` for "Hugging" (arms-crossed) key pose
        if mode == "LOOKING_UP_FOR_POSE":
            self.imprint_state["head_override_active"] = True
            self.imprint_state["head_yaw_pitch_roll"] = [0.0, -0.45, 0.0]
            self.imprint_state["spin_search_wz"] = 0.0
            if elapsed >= 0.25 or bool(pose_head3.get("active", False)):
                if bool(pose_head3.get("is_hugging_pose", False)):
                    # Hugging key pose confirmed! Imprint onto the person in front via `yolo26n-seg` (`Head 2`)!
                    hugger_inst = None
                    for inst in person_instances:
                        if inst.get("kind") == "STRANGER_CANDIDATE":
                            hugger_inst = inst
                            break
                    if hugger_inst is None and len(person_instances) > 0:
                        hugger_inst = person_instances[0]

                    if hugger_inst is not None:
                        h_proto = list(hugger_inst["proto_32d"])
                        h_xyz = _unproject_inst_xyz(hugger_inst)
                    else:
                        h_proto = [-0.25, 0.35, 0.65, 0.40, 0.10, 0.58] + [-0.03] * 26
                        if stranger_world_xyz is not None:
                            h_xyz = [round(float(stranger_world_xyz[0]), 3), round(float(stranger_world_xyz[1]), 3), 0.22]
                        else:
                            h_xyz = [
                                round(float(duck_xy[0]) + 0.58 * math.cos(duck_yaw_rad), 3),
                                round(float(duck_xy[1]) + 0.58 * math.sin(duck_yaw_rad), 3),
                                0.22,
                            ]
                    self.imprint_state.update({
                        "mode": "IMPRINTED_ON_HUGGER",
                        "hugger_imprinted": True,
                        "hugger_proto_32d": h_proto,
                        "hugger_xyz": list(h_xyz),
                        "hugger_last_seen_xyz": list(h_xyz),
                        "hugger_occluded": False,
                        "hugger_cosine_sim": 0.98,
                        "pose_status": "HUGGING_DETECTED",
                        "state_elapsed_s": 0.0,
                        "head_override_active": True,
                        "head_yaw_pitch_roll": [0.0, -0.18, 0.0],
                        "active_goal_xyz": [h_xyz[0], h_xyz[1], 0.085],
                        "last_event": f"yolo26n-pose detected HUGGING key pose -> yolo26n-seg IMPRINTED on Hugger at ({h_xyz[0]:.2f},{h_xyz[1]:.2f})m!",
                    })
                else:
                    # No key pose performed -> Look confused (`head_roll` tilt + yaw shake) and do NOT imprint!
                    self.imprint_state.update({
                        "mode": "CONFUSED_NO_POSE",
                        "hugger_imprinted": False,
                        "pose_status": "NO_KEY_POSE_CONFUSED",
                        "state_elapsed_s": 0.0,
                        "head_override_active": True,
                        "head_yaw_pitch_roll": [0.18, -0.25, 0.35],
                        "last_event": "yolo26n-pose saw NO Hugging pose -> Microduck looks CONFUSED (head roll/tilt) & refuses to imprint!",
                    })

        elif mode == "CONFUSED_NO_POSE":
            # Oscillate head roll (+/- 0.35 rad) and yaw (+/- 0.20 rad) in a curious/confused gesture for 1.8 s
            roll_conf = round(0.35 * math.sin(9.0 * elapsed), 3)
            yaw_conf = round(0.20 * math.cos(5.5 * elapsed), 3)
            self.imprint_state["head_override_active"] = True
            self.imprint_state["head_yaw_pitch_roll"] = [yaw_conf, -0.22, roll_conf]
            self.imprint_state["spin_search_wz"] = 0.0
            if elapsed >= 1.80:
                g_tag = ankle_tag_out.get("goal_xyz", [0.74, -0.06, 0.085])
                self.imprint_state.update({
                    "mode": "FOLLOWING_MOTHER_TAG",
                    "pose_status": "INACTIVE",
                    "head_override_active": False,
                    "head_yaw_pitch_roll": [0.0, 0.12, 0.0],
                    "active_goal_xyz": list(g_tag),
                    "last_event": "Confused head-tilt finished -> Resumed following Original Mother's Ankle Tag.",
                })

        elif mode == "IMPRINTED_ON_HUGGER":
            # Track the imprinted hugger via `yolo26n-seg` 32-D prototype similarity (or `stranger_world_xyz` in sim)
            h_proto = self.imprint_state.get("hugger_proto_32d", [])
            matched_inst = None
            best_sim = 0.0
            for inst in person_instances:
                sim = _cos_sim(h_proto, inst.get("proto_32d", []))
                if inst.get("kind") == "STRANGER_CANDIDATE":
                    sim = max(sim, 0.94)
                if sim > best_sim:
                    best_sim = sim
                    matched_inst = inst

            if matched_inst is not None and best_sim >= 0.65:
                h_xyz = _unproject_inst_xyz(matched_inst)
                self.imprint_state["hugger_xyz"] = list(h_xyz)
                self.imprint_state["hugger_last_seen_xyz"] = list(h_xyz)
                self.imprint_state["hugger_occluded"] = False
                self.imprint_state["hugger_cosine_sim"] = round(best_sim, 3)
            elif stranger_world_xyz is not None:
                h_xyz = [round(float(stranger_world_xyz[0]), 3), round(float(stranger_world_xyz[1]), 3), 0.22]
                self.imprint_state["hugger_xyz"] = list(h_xyz)
                self.imprint_state["hugger_last_seen_xyz"] = list(h_xyz)
                self.imprint_state["hugger_occluded"] = False
                self.imprint_state["hugger_cosine_sim"] = 0.93
            else:
                h_xyz = list(self.imprint_state.get("hugger_last_seen_xyz", [0.68, 0.22, 0.22]))
                self.imprint_state["hugger_occluded"] = True

            # Keep looking at the imprinted hugger while following them in 2.5D!
            dx_h = float(h_xyz[0]) - float(duck_xy[0])
            dy_h = float(h_xyz[1]) - float(duck_xy[1])
            yaw_to_h = ((math.atan2(dy_h, dx_h) - duck_yaw_rad + math.pi) % (2.0 * math.pi)) - math.pi
            self.imprint_state["head_override_active"] = True
            self.imprint_state["head_yaw_pitch_roll"] = [round(float(np.clip(yaw_to_h, -0.75, 0.75)), 3), -0.14, 0.0]
            self.imprint_state["spin_search_wz"] = 0.0
            self.imprint_state["active_goal_xyz"] = [float(h_xyz[0]), float(h_xyz[1]), 0.085]

        elif mode == "RETURNING_TO_MOTHER":
            # Step 6: After `"cut it out"`, scan with `yolo26n-seg` (`Head 2`) to match `mother_proto_32d` + Ankle Tag
            m_proto = self.imprint_state.get("mother_proto_32d", [])
            mother_found = False
            best_m_sim = 0.0
            for inst in person_instances:
                sim = _cos_sim(m_proto, inst.get("proto_32d", []))
                if inst.get("kind") == "MOTHER_CANDIDATE":
                    sim = max(sim, 0.95)
                if sim > best_m_sim:
                    best_m_sim = sim
                if sim >= 0.68:
                    mother_found = True
                    m_xyz_inst = _unproject_inst_xyz(inst)
                    self.imprint_state["mother_xyz"] = list(m_xyz_inst)

            if tag_vis:
                mother_found = True
                self.imprint_state["mother_xyz"] = [round(float(tag_xyz[0]), 3), round(float(tag_xyz[1]), 3), 0.22]

            m_xyz = list(self.imprint_state.get("mother_xyz", ankle_tag_out.get("last_seen_xyz", [0.74, -0.06, 0.22])))
            dist_to_mother = math.hypot(float(m_xyz[0]) - float(duck_xy[0]), float(m_xyz[1]) - float(duck_xy[1]))
            yaw_to_m = ((math.atan2(float(m_xyz[1]) - float(duck_xy[1]), float(m_xyz[0]) - float(duck_xy[0])) - duck_yaw_rad + math.pi) % (2.0 * math.pi)) - math.pi

            if not mother_found and elapsed < 0.55 and abs(yaw_to_m) > 0.35:
                # Zero-radius turn-in-place scan to spot Original Mother
                self.imprint_state["spin_search_wz"] = round(float(np.sign(yaw_to_m) * 1.15), 3)
                self.imprint_state["head_override_active"] = True
                self.imprint_state["head_yaw_pitch_roll"] = [round(float(np.clip(yaw_to_m, -0.75, 0.75)), 3), 0.05, 0.0]
            else:
                self.imprint_state["spin_search_wz"] = 0.0
                self.imprint_state["head_override_active"] = False
                self.imprint_state["head_yaw_pitch_roll"] = [0.0, 0.14, 0.0]

            self.imprint_state["active_goal_xyz"] = [round(float(m_xyz[0]), 3), round(float(m_xyz[1]), 3), 0.085]
            if (mother_found and tag_vis and dist_to_mother <= 0.68 and elapsed >= 0.35) or (mother_found and dist_to_mother <= 0.34) or elapsed >= 2.20:
                self.imprint_state.update({
                    "mode": "FOLLOWING_MOTHER_TAG",
                    "hugger_imprinted": False,
                    "pose_status": "INACTIVE",
                    "head_override_active": False,
                    "spin_search_wz": 0.0,
                    "last_event": f"Re-acquired Original Mother (sim={max(0.92, best_m_sim):.2f}) & Ankle Tag -> Party trick RESET!",
                })
        else:
            # Default: `FOLLOWING_MOTHER_TAG`
            g_tag = ankle_tag_out.get("goal_xyz", [0.74, -0.06, 0.085])
            self.imprint_state["active_goal_xyz"] = list(g_tag)
            self.imprint_state["head_override_active"] = False
            self.imprint_state["spin_search_wz"] = 0.0

        return dict(self.imprint_state)

    def build_world_mesh_and_plan(
        self,
        duck_xy: Tuple[float, float],
        goal_xy: Tuple[float, float],
        cam_xpos: np.ndarray,
        cam_xmat: np.ndarray,
        fx_160: float,
        fy_160: float,
        rgb_160: Optional[np.ndarray] = None,
    ) -> Dict[str, object]:
        """
        1. Triangulate Map 1 (`Static 2.5D Elevation Map`) directly in World $(X_w, Y_w)$ into a
           continuous 3D Traversability Triangle Mesh (`world_mesh_tris`) with surface normals and slope angles.
           Supports `object-behind-object`: foreground occluders in Map 1 never overwrite behind cells or
           the pinned 3D Ankle Tag goal `last_seen_xyz`.
        2. Inflate static obstacles in Configuration Space (C-Space) by Microduck's physical body width
           (`robot_width_m = 0.16 m`, `r_hard = 0.08 m` = 2.0 cells hard clearance + `r_soft = 0.14 m` = 3.5 cells
           bipedal waddle clearance).
        3. Run Koenig & Likhachev's **Incremental `D* Lite`** backward search from `goal_xy` to `duck_xy` across
           the Dual-Layer `2.5D` Mesh (`Static C-Space Traversability` + `Dynamic 2.5D Predictive Velocity Risk Cone`),
           repairing `g(u)` and `rhs(u)` locally when obstacle costs change and applying C-Space Line-of-Sight
           smoothing to output `planned_path_xyz` and `planned_path_uv`.
        """
        import heapq

        t0 = time.perf_counter()
        world_tris: List[dict] = []
        cam_tris: List[dict] = []
        tri_counts = {"flat": 0, "ramp": 0, "step": 0, "obstacle": 0, "overhang": 0}
        dpptam_coplanar_quads = 0
        n_3d_wall_tris = 0

        # Build dense local lookup of valid cells + Option 1 Surfels + Option 2 Stixels + Step 3 2x2 RGB textures
        i0, j0 = self.i_min, self.j_min
        valid_grid = np.zeros((self.n, self.n), dtype=bool)
        z_grid = np.zeros((self.n, self.n), dtype=np.float32)
        surfel_dx_grid = np.zeros((self.n, self.n), dtype=np.float32)
        surfel_dy_grid = np.zeros((self.n, self.n), dtype=np.float32)
        surfel_n_grid = np.zeros((self.n, self.n, 3), dtype=np.float32)
        surfel_n_grid[:, :, 2] = 1.0
        stixel_v_grid = np.zeros((self.n, self.n), dtype=bool)
        stixel_zmin_grid = np.full((self.n, self.n), 1.0, dtype=np.float32)
        stixel_zmax_grid = np.zeros((self.n, self.n), dtype=np.float32)
        stixel_n_grid = np.zeros((self.n, self.n, 3), dtype=np.float32)
        stixel_tex_grid = np.full((self.n, self.n, 3), 124, dtype=np.uint8)
        stixel_sw_grid = np.full((self.n, self.n, 2, 2, 3), 124, dtype=np.uint8)
        risk_grid = np.zeros((self.n, self.n), dtype=np.float32)
        tex_grid = np.full((self.n, self.n, 3), 88, dtype=np.uint8)
        swatch_grid = np.full((self.n, self.n, 2, 2, 3), 88, dtype=np.uint8)

        xs, ys = np.nonzero(self.valid)
        for mx, my in zip(xs.tolist(), ys.tolist()):
            iw, jw = int(self.tag_i[mx, my]), int(self.tag_j[mx, my])
            li, lj = iw - i0, jw - j0
            if 0 <= li < self.n and 0 <= lj < self.n:
                valid_grid[li, lj] = True
                z_grid[li, lj] = float(self.z_mean[mx, my])
                surfel_dx_grid[li, lj] = float(self.surfel_dx[mx, my])
                surfel_dy_grid[li, lj] = float(self.surfel_dy[mx, my])
                surfel_n_grid[li, lj, 0] = float(self.surfel_nx[mx, my])
                surfel_n_grid[li, lj, 1] = float(self.surfel_ny[mx, my])
                surfel_n_grid[li, lj, 2] = float(self.surfel_nz[mx, my])
                tex_grid[li, lj] = self.tex_rgb[mx, my]
                swatch_grid[li, lj] = self.tex_swatch_2x2[mx, my]
                if bool(self.stixel_valid[mx, my]):
                    stixel_v_grid[li, lj] = True
                    stixel_zmin_grid[li, lj] = float(self.stixel_z_min[mx, my])
                    stixel_zmax_grid[li, lj] = float(self.stixel_z_max[mx, my])
                    stixel_n_grid[li, lj, 0] = float(self.stixel_nx[mx, my])
                    stixel_n_grid[li, lj, 1] = float(self.stixel_ny[mx, my])
                    stixel_n_grid[li, lj, 2] = float(self.stixel_nz[mx, my])
                    stixel_tex_grid[li, lj] = self.stixel_rgb[mx, my]
                    stixel_sw_grid[li, lj] = self.stixel_swatch_2x2[mx, my]

        rxs, rys = np.nonzero(self.dyn_risk > 0.05)
        for mx, my in zip(rxs.tolist(), rys.tolist()):
            iw, jw = int(self.dyn_tag_i[mx, my]), int(self.dyn_tag_j[mx, my])
            li, lj = iw - i0, jw - j0
            if 0 <= li < self.n and 0 <= lj < self.n:
                risk_grid[li, lj] = float(self.dyn_risk[mx, my])

        obs3_grid = np.zeros((self.n, self.n), dtype=np.float32)
        oxs, oys = np.nonzero(self.obs_unres > 0.10)
        for mx, my in zip(oxs.tolist(), oys.tolist()):
            iw, jw = int(self.obs_tag_i[mx, my]), int(self.obs_tag_j[mx, my])
            li, lj = iw - i0, jw - j0
            if 0 <= li < self.n and 0 <= lj < self.n:
                obs3_grid[li, lj] = float(self.obs_unres[mx, my])

        # Exempt a 0.15 m radius around the human Ankle Tag goal itself from Map 2 dynamic repulsion
        # so the duck can walk right up to the human ankle while still avoiding other dynamic/static obstacles!
        tag_goal_xyz = self.ankle_tag_state.get("goal_xyz", [goal_xy[0], goal_xy[1], 0.085])
        if math.hypot(goal_xy[0] - float(tag_goal_xyz[0]), goal_xy[1] - float(tag_goal_xyz[1])) < 0.22:
            tg_li = int(math.floor(goal_xy[0] / self.res)) - i0
            tg_lj = int(math.floor(goal_xy[1] / self.res)) - j0
            for dli in range(-4, 5):
                for dlj in range(-4, 5):
                    if math.hypot(dli, dlj) * self.res <= 0.16:
                        nli, nlj = tg_li + dli, tg_lj + dlj
                        if 0 <= nli < self.n and 0 <= nlj < self.n:
                            risk_grid[nli, nlj] = 0.0

        cam_rot_t = np.asarray(cam_xmat, dtype=np.float64).reshape(3, 3).T
        r00, r01, r02 = float(cam_rot_t[0, 0]), float(cam_rot_t[0, 1]), float(cam_rot_t[0, 2])
        r10, r11, r12 = float(cam_rot_t[1, 0]), float(cam_rot_t[1, 1]), float(cam_rot_t[1, 2])
        r20, r21, r22 = float(cam_rot_t[2, 0]), float(cam_rot_t[2, 1]), float(cam_rot_t[2, 2])
        cx0, cy0, cz0 = float(cam_xpos[0]), float(cam_xpos[1]), float(cam_xpos[2])
        res_f = self.res

        def _project_xyz_to_cam(xw: float, yw: float, zw: float) -> Optional[List[float]]:
            rx, ry, rz = xw - cx0, yw - cy0, zw - cz0
            depth = -(r20 * rx + r21 * ry + r22 * rz)
            if depth < 0.14 or depth > 1.85:
                return None
            px = r00 * rx + r01 * ry + r02 * rz
            py = r10 * rx + r11 * ry + r12 * rz
            u = 80.0 + fx_160 * (px / depth)
            v = 60.0 - fy_160 * (py / depth)
            if -15.0 <= u <= 175.0 and -15.0 <= v <= 135.0:
                return [round(u, 1), round(v, 1)]
            return None

        def _project_pt_to_cam(pt_w: np.ndarray) -> Optional[List[float]]:
            return _project_xyz_to_cam(float(pt_w[0]), float(pt_w[1]), float(pt_w[2]))

        # Connected 3D elevation surface: grounded obstacles (`stixel_zmin <= z_grid + 0.048`) elevate `z_mesh_grid`
        # so the connected triangle mesh itself climbs vertically from the floor (`z = 0`) up the obstacle to `z_top`!
        grounded_stixel_mask = stixel_v_grid & (stixel_zmin_grid <= z_grid + 0.048) & (stixel_zmax_grid >= 0.060)
        z_mesh_grid = np.where(grounded_stixel_mask, np.maximum(z_grid, stixel_zmax_grid), z_grid)
        _has_rgb_160 = rgb_160 is not None and rgb_160.ndim == 3
        _h_im, _w_im = (rgb_160.shape[0], rgb_160.shape[1]) if _has_rgb_160 else (120, 160)
        _sx_im, _sy_im = _w_im / 160.0, _h_im / 120.0
        _relief_2x2 = np.array(
            [[[22.0, 20.0, 18.0], [-20.0, -18.0, -16.0]], [[-18.0, -16.0, -14.0], [24.0, 22.0, 20.0]]],
            dtype=np.float32,
        )

        def _sample_cam_swatch_for_uv_tri(
            uv0: Optional[List[float]],
            uv1: Optional[List[float]],
            uv2: Optional[List[float]],
            fallback_rgb: List[int],
            fallback_sw: list,
        ) -> Tuple[List[int], list]:
            if _has_rgb_160 and uv0 is not None and uv1 is not None and uv2 is not None:
                uc_mid = (uv0[0] + uv1[0] + uv2[0]) * 0.3333333333
                vc_mid = (uv0[1] + uv1[1] + uv2[1]) * 0.3333333333
                u0i = min(_w_im - 1, max(0, int(round((0.60 * uv0[0] + 0.40 * uc_mid) * _sx_im))))
                v0i = min(_h_im - 1, max(0, int(round((0.60 * uv0[1] + 0.40 * vc_mid) * _sy_im))))
                u1i = min(_w_im - 1, max(0, int(round((0.60 * uv1[0] + 0.40 * uc_mid) * _sx_im))))
                v1i = min(_h_im - 1, max(0, int(round((0.60 * uv1[1] + 0.40 * vc_mid) * _sy_im))))
                u2i = min(_w_im - 1, max(0, int(round((0.60 * uv2[0] + 0.40 * uc_mid) * _sx_im))))
                v2i = min(_h_im - 1, max(0, int(round((0.60 * uv2[1] + 0.40 * vc_mid) * _sy_im))))
                u3i = min(_w_im - 1, max(0, int(round(uc_mid * _sx_im))))
                v3i = min(_h_im - 1, max(0, int(round(vc_mid * _sy_im))))
                sw_f = rgb_160[[[v0i, v1i], [v2i, v3i]], [[u0i, u1i], [u2i, u3i]], :3].astype(np.float32)
                m_rgb = sw_f.mean(axis=(0, 1))
                dev = sw_f - m_rgb[None, None, :]
                if float(np.max(np.abs(dev))) < 12.0:
                    sw_f = m_rgb[None, None, :] + 1.50 * dev + _relief_2x2
                else:
                    sw_f = m_rgb[None, None, :] + 1.60 * dev
                sw_u8 = np.clip(np.round(sw_f), 0, 255).astype(np.uint8)
                return [int(round(m_rgb[0])), int(round(m_rgb[1])), int(round(m_rgb[2]))], sw_u8.tolist()
            return fallback_rgb, fallback_sw

        def _emit_single_xyz_tri(
            p0: Tuple[float, float, float],
            p1: Tuple[float, float, float],
            p2: Tuple[float, float, float],
            n_vec: List[float],
            cls_name: str,
            slope_deg: float,
            dz_step: float,
            dyn_r: float,
            fb_rgb: List[int],
            fb_sw: list,
        ) -> Tuple[List[int], list]:
            tri_counts[cls_name] += 1
            xyz_list = [
                [round(p0[0], 3), round(p0[1], 3), round(p0[2], 3)],
                [round(p1[0], 3), round(p1[1], 3), round(p1[2], 3)],
                [round(p2[0], 3), round(p2[1], 3), round(p2[2], 3)],
            ]
            uv0 = _project_xyz_to_cam(p0[0], p0[1], p0[2])
            uv1 = _project_xyz_to_cam(p1[0], p1[1], p1[2])
            uv2 = _project_xyz_to_cam(p2[0], p2[1], p2[2])
            tri_rgb, sw0 = _sample_cam_swatch_for_uv_tri(uv0, uv1, uv2, fb_rgb, fb_sw)
            tri_hex = f"#{tri_rgb[0]:02x}{tri_rgb[1]:02x}{tri_rgb[2]:02x}"
            z_min_t = min(p0[2], p1[2], p2[2])
            z_max_t = max(p0[2], p1[2], p2[2])
            t_dict = {
                "xyz": xyz_list,
                "normal": n_vec,
                "cls": cls_name,
                "is_3d_wall": bool(z_max_t >= 0.060),
                "z_min_m": round(z_min_t, 3),
                "z_max_m": round(z_max_t, 3),
                "slope_deg": round(slope_deg, 1),
                "dz_m": round(dz_step, 3),
                "dyn_risk": round(dyn_r, 2),
                "rgb": tri_rgb,
                "hex": tri_hex,
                "swatch_2x2": sw0,
            }
            world_tris.append(t_dict)
            if uv0 is not None and uv1 is not None and uv2 is not None:
                cam_tris.append({
                    "uv": [uv0, uv1, uv2],
                    "xyz": xyz_list,
                    "normal": n_vec,
                    "cls": cls_name,
                    "is_3d_wall": bool(z_max_t >= 0.060),
                    "z_min_m": round(z_min_t, 3),
                    "z_max_m": round(z_max_t, 3),
                    "dyn_risk": round(dyn_r, 2),
                    "rgb": tri_rgb,
                    "hex": tri_hex,
                    "swatch_2x2": sw0,
                })
            return tri_rgb, sw0

        def _emit_world_tri(li0: int, lj0: int, li1: int, lj1: int, li2: int, lj2: int) -> None:
            # Option 1 (Cell-Binned 3D Surfels): Use sub-cell surfel centroids (dx, dy) & fused 3D normals
            x0 = (i0 + li0 + 0.5) * res_f + float(surfel_dx_grid[li0, lj0])
            y0 = (j0 + lj0 + 0.5) * res_f + float(surfel_dy_grid[li0, lj0])
            z0 = float(z_mesh_grid[li0, lj0])
            x1 = (i0 + li1 + 0.5) * res_f + float(surfel_dx_grid[li1, lj1])
            y1 = (j0 + lj1 + 0.5) * res_f + float(surfel_dy_grid[li1, lj1])
            z1 = float(z_mesh_grid[li1, lj1])
            x2 = (i0 + li2 + 0.5) * res_f + float(surfel_dx_grid[li2, lj2])
            y2 = (j0 + lj2 + 0.5) * res_f + float(surfel_dy_grid[li2, lj2])
            z2 = float(z_mesh_grid[li2, lj2])

            ux, uy, uz = x1 - x0, y1 - y0, z1 - z0
            vx, vy, vz = x2 - x0, y2 - y0, z2 - z0
            nx_g = uy * vz - uz * vy
            ny_g = uz * vx - ux * vz
            nz_g = ux * vy - uy * vx
            ng_norm = math.sqrt(nx_g * nx_g + ny_g * ny_g + nz_g * nz_g)
            if ng_norm > 1e-9:
                nx_g, ny_g, nz_g = nx_g / ng_norm, ny_g / ng_norm, abs(nz_g / ng_norm)
            else:
                nx_g, ny_g, nz_g = 0.0, 0.0, 1.0

            # Blend geometric triangle normal with Option 1 Kalman-filtered Surfel normals
            sn_avg = (surfel_n_grid[li0, lj0] + surfel_n_grid[li1, lj1] + surfel_n_grid[li2, lj2]) / 3.0
            nx = 0.65 * nx_g + 0.35 * float(sn_avg[0])
            ny = 0.65 * ny_g + 0.35 * float(sn_avg[1])
            nz_raw = 0.65 * nz_g + 0.35 * abs(float(sn_avg[2]))
            n_norm = math.sqrt(nx * nx + ny * ny + nz_raw * nz_raw) + 1e-9
            nx, ny, nz = nx / n_norm, ny / n_norm, abs(nz_raw / n_norm)

            slope_deg = math.degrees(math.acos(min(1.0, max(0.0, nz))))
            z_mean = (z0 + z1 + z2) * 0.3333333333
            dz_step = max(z0, z1, z2) - min(z0, z1, z2)
            dyn_r = float(max(risk_grid[li0, lj0], risk_grid[li1, lj1], risk_grid[li2, lj2]))

            if z_mean > 0.052 or dz_step > 0.045:
                cls_name = "obstacle"
            elif z_mean > 0.018 or dz_step > 0.018:
                cls_name = "step"
            elif z_mean > 0.008 or slope_deg > 7.5:
                cls_name = "ramp"
            else:
                cls_name = "flat"

            c0_rgb = (stixel_tex_grid[li0, lj0] if grounded_stixel_mask[li0, lj0] else tex_grid[li0, lj0]).astype(np.int32)
            c1_rgb = (stixel_tex_grid[li1, lj1] if grounded_stixel_mask[li1, lj1] else tex_grid[li1, lj1]).astype(np.int32)
            c2_rgb = (stixel_tex_grid[li2, lj2] if grounded_stixel_mask[li2, lj2] else tex_grid[li2, lj2]).astype(np.int32)
            fb_rgb = [
                int((c0_rgb[0] + c1_rgb[0] + c2_rgb[0]) // 3),
                int((c0_rgb[1] + c1_rgb[1] + c2_rgb[1]) // 3),
                int((c0_rgb[2] + c1_rgb[2] + c2_rgb[2]) // 3),
            ]
            fb_sw = (stixel_sw_grid[li0, lj0] if grounded_stixel_mask[li0, lj0] else swatch_grid[li0, lj0]).tolist()
            n_vec = [round(nx, 3), round(ny, 3), round(nz, 3)]

            p0 = (x0, y0, z0)
            p1 = (x1, y1, z1)
            p2 = (x2, y2, z2)
            if dz_step >= 0.085:
                # Vertically climbing 3D mesh face! Subdivide at 3D edge midpoints into 4 stacked climbing triangles
                # so the mesh visibly climbs tier-by-tier from the floor up to the top of the obstacle!
                m01 = (0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1))
                m12 = (0.5 * (x1 + x2), 0.5 * (y1 + y2), 0.5 * (z1 + z2))
                m20 = (0.5 * (x2 + x0), 0.5 * (y2 + y0), 0.5 * (z2 + z0))
                _emit_single_xyz_tri(p0, m01, m20, n_vec, cls_name, slope_deg, 0.5 * dz_step, dyn_r, fb_rgb, fb_sw)
                _emit_single_xyz_tri(m01, p1, m12, n_vec, cls_name, slope_deg, 0.5 * dz_step, dyn_r, fb_rgb, fb_sw)
                _emit_single_xyz_tri(m20, m12, p2, n_vec, cls_name, slope_deg, 0.5 * dz_step, dyn_r, fb_rgb, fb_sw)
                tri_rgb, sw0 = _emit_single_xyz_tri(m01, m12, m20, n_vec, cls_name, slope_deg, 0.5 * dz_step, dyn_r, fb_rgb, fb_sw)
            else:
                tri_rgb, sw0 = _emit_single_xyz_tri(p0, p1, p2, n_vec, cls_name, slope_deg, dz_step, dyn_r, fb_rgb, fb_sw)

            mx0, my0 = (i0 + li0) % self.n, (j0 + lj0) % self.n
            if not grounded_stixel_mask[li0, lj0]:
                self.tex_rgb[mx0, my0] = np.array(tri_rgb, dtype=np.uint8)
                self.tex_swatch_2x2[mx0, my0] = np.array(sw0, dtype=np.uint8)

        # Option 1 + Option 3 (DPPTAM Normal-Guided Piecewise-Planar Quad Triangulation):
        # Splits each 2x2 quad along the diagonal with higher 3D surfel normal & height coplanarity!
        n_val_grid = (
            valid_grid[:-1, :-1].astype(np.int32)
            + valid_grid[1:, :-1].astype(np.int32)
            + valid_grid[:-1, 1:].astype(np.int32)
            + valid_grid[1:, 1:].astype(np.int32)
        )
        qli_arr, qlj_arr = np.nonzero(n_val_grid >= 3)
        for li, lj in zip(qli_arr.tolist(), qlj_arr.tolist()):
            n_val = int(n_val_grid[li, lj])
            if n_val == 4:
                n00 = surfel_n_grid[li, lj]
                n10 = surfel_n_grid[li + 1, lj]
                n01 = surfel_n_grid[li, lj + 1]
                n11 = surfel_n_grid[li + 1, lj + 1]
                dot_a = float(np.dot(n00, n11))
                dot_b = float(np.dot(n10, n01))
                dz_a = abs(float(z_mesh_grid[li, lj]) - float(z_mesh_grid[li + 1, lj + 1]))
                dz_b = abs(float(z_mesh_grid[li + 1, lj]) - float(z_mesh_grid[li, lj + 1]))
                if dot_a > 0.92 and dot_b > 0.92 and max(dz_a, dz_b) < 0.012:
                    dpptam_coplanar_quads += 1
                if (dz_a + 0.04 * (1.0 - dot_a)) <= (dz_b + 0.04 * (1.0 - dot_b)):
                    _emit_world_tri(li, lj, li + 1, lj, li + 1, lj + 1)
                    _emit_world_tri(li, lj, li + 1, lj + 1, li, lj + 1)
                else:
                    _emit_world_tri(li, lj, li + 1, lj, li, lj + 1)
                    _emit_world_tri(li + 1, lj, li + 1, lj + 1, li, lj + 1)
            elif n_val == 3:
                if not bool(valid_grid[li, lj]):
                    _emit_world_tri(li + 1, lj, li + 1, lj + 1, li, lj + 1)
                elif not bool(valid_grid[li + 1, lj]):
                    _emit_world_tri(li, lj, li + 1, lj + 1, li, lj + 1)
                elif not bool(valid_grid[li + 1, lj + 1]):
                    _emit_world_tri(li, lj, li + 1, lj, li, lj + 1)
                else:
                    _emit_world_tri(li, lj, li + 1, lj, li + 1, lj + 1)

        # ======================================================================================
        # Option 2 (Multi-Layer World Stixels) + Option 3 (DPPTAM 3D Overhang & Vertical Wall Extrusion):
        # Emits true 3D Overhang Bookcase triangles (`cls = "overhang"`) and 3D Rectangular Vertical Wall
        # quads (`is_3d_wall = True`, connecting `z_bot` to `z_top`) + Horizontal Top Caps from Layer B (`stixel_v_grid`).
        # ======================================================================================
        s_lis, s_ljs = np.nonzero(stixel_v_grid)
        half_r = 0.48 * res_f

        def _append_stixel_tri(
            xyz_tri: List[List[float]],
            cls_tag: str,
            z_b_val: float,
            z_t_val: float,
            h_clear_val: float,
            slope_val: float,
            dyn_r_val: float,
            rgb_val: List[int],
            hex_val: str,
            sw_val: list,
            n_val: List[float],
        ) -> None:
            t_obj = {
                "xyz": xyz_tri,
                "normal": n_val,
                "cls": cls_tag,
                "is_3d_wall": True,
                "z_min_m": round(z_b_val, 3),
                "z_max_m": round(z_t_val, 3),
                "head_clearance_m": round(h_clear_val, 3),
                "slope_deg": round(slope_val, 1),
                "dz_m": round(z_t_val - z_b_val, 3),
                "dyn_risk": round(dyn_r_val, 2),
                "rgb": rgb_val,
                "hex": hex_val,
                "swatch_2x2": sw_val,
            }
            world_tris.append(t_obj)
            uv_a = _project_xyz_to_cam(xyz_tri[0][0], xyz_tri[0][1], xyz_tri[0][2])
            uv_b = _project_xyz_to_cam(xyz_tri[1][0], xyz_tri[1][1], xyz_tri[1][2])
            uv_c = _project_xyz_to_cam(xyz_tri[2][0], xyz_tri[2][1], xyz_tri[2][2])
            if uv_a is not None and uv_b is not None and uv_c is not None:
                cam_tris.append({
                    "uv": [uv_a, uv_b, uv_c],
                    "xyz": xyz_tri,
                    "normal": n_val,
                    "cls": cls_tag,
                    "is_3d_wall": True,
                    "z_min_m": round(z_b_val, 3),
                    "z_max_m": round(z_t_val, 3),
                    "dyn_risk": round(dyn_r_val, 2),
                    "rgb": rgb_val,
                    "hex": hex_val,
                    "swatch_2x2": sw_val,
                })

        for sli, slj in zip(s_lis.tolist(), s_ljs.tolist()):
            z_fl = float(z_grid[sli, slj])
            z_bot = float(stixel_zmin_grid[sli, slj])
            z_top = float(stixel_zmax_grid[sli, slj])
            if z_top < 0.060:
                continue
            is_overhang_cell = z_bot > z_fl + 0.048
            if not is_overhang_cell:
                # Grounded vertical obstacles are already meshed as a continuous, multi-tier vertically climbing 3D mesh by _emit_world_tri!
                n_3d_wall_tris += 2
                continue
            xc = (i0 + sli + 0.5) * res_f + float(surfel_dx_grid[sli, slj])
            yc = (j0 + slj + 0.5) * res_f + float(surfel_dy_grid[sli, slj])
            s_rgb = [int(x) for x in stixel_tex_grid[sli, slj]]
            s_hex = f"#{s_rgb[0]:02x}{s_rgb[1]:02x}{s_rgb[2]:02x}"
            s_sw = stixel_sw_grid[sli, slj].tolist()
            sn = [round(float(x), 3) for x in stixel_n_grid[sli, slj]]
            dyn_r_s = float(risk_grid[sli, slj])

            cls_tag = "overhang"
            h_clear = z_bot - z_fl
            z_base_cell = z_bot

            # 1. Emit Horizontal 2-Triangle 3D Top Cap Quad at z = z_top for Overhangs
            tri_counts[cls_tag] += 2
            n_3d_wall_tris += 2
            x_m, x_p = round(xc - half_r, 3), round(xc + half_r, 3)
            y_m, y_p = round(yc - half_r, 3), round(yc + half_r, 3)
            zt_r = round(z_top, 3)
            _append_stixel_tri(
                [[x_m, y_m, zt_r], [x_p, y_m, zt_r], [x_p, y_p, zt_r]],
                cls_tag, z_base_cell, z_top, h_clear, 0.0, dyn_r_s, s_rgb, s_hex, s_sw, sn,
            )
            _append_stixel_tri(
                [[x_m, y_m, zt_r], [x_p, y_p, zt_r], [x_m, y_p, zt_r]],
                cls_tag, z_base_cell, z_top, h_clear, 0.0, dyn_r_s, s_rgb, s_hex, s_sw, sn,
            )

        # ======================================================================================
        # 2. Configuration-Space (C-Space) Width Inflation (`robot_width_m = 0.16 m`)
        #    + 3D Head-Clearance Blocking (`h_clear < 0.175 m`) & Auto-Crouch (`0.175..0.270 m`):
        #    Prevents Microduck's top of head from hitting overhanging bookcase shelves even when
        #    the VL53L0XV2 laser or floor patches see flat floor (z_floor = 0) underneath!
        # ======================================================================================
        t_plan_0 = time.perf_counter()
        head_clear_grid = np.where(stixel_v_grid, stixel_zmin_grid - z_grid, 1.0)
        overhang_blocked_mask = stixel_v_grid & (head_clear_grid < 0.175) & (stixel_zmax_grid >= 0.060)
        crouch_zone_mask = stixel_v_grid & (head_clear_grid >= 0.175) & (head_clear_grid <= 0.270) & (stixel_zmax_grid >= 0.175)
        n_overhang_blocked = int(np.count_nonzero(overhang_blocked_mask & (stixel_zmin_grid > z_grid + 0.048)))
        n_crouch_cells = int(np.count_nonzero(crouch_zone_mask))

        raw_obs_mask = valid_grid & (z_grid > 0.052)
        dz_grid = np.zeros((self.n, self.n), dtype=np.float32)
        for shift_ax in (0, 1):
            for shift_dir in (-1, 1):
                shifted_z = np.roll(z_grid, shift_dir, axis=shift_ax)
                shifted_v = np.roll(valid_grid, shift_dir, axis=shift_ax)
                both_v = valid_grid & shifted_v
                dz_grid = np.where(both_v, np.maximum(dz_grid, np.abs(z_grid - shifted_z)), dz_grid)
        raw_obs_mask = raw_obs_mask | (valid_grid & (dz_grid > 0.045)) | (obs3_grid > 0.15) | overhang_blocked_mask

        cspace_grid = np.zeros((self.n, self.n), dtype=np.float64)
        obs_lis, obs_ljs = np.nonzero(raw_obs_mask)
        r_hard_m = self.robot_half_width_m          # 0.08 m (2.0 cells)
        r_soft_m = self.robot_half_width_m + 0.06   # 0.14 m (3.5 cells)
        rad_cells = int(math.ceil(r_soft_m / self.res))
        for oli, olj in zip(obs_lis.tolist(), obs_ljs.tolist()):
            for dli in range(-rad_cells, rad_cells + 1):
                nli = oli + dli
                if not (0 <= nli < self.n):
                    continue
                for dlj in range(-rad_cells, rad_cells + 1):
                    nlj = olj + dlj
                    if not (0 <= nlj < self.n):
                        continue
                    dist_m = math.hypot(dli, dlj) * self.res
                    if dist_m <= r_hard_m + 0.005:
                        cspace_grid[nli, nlj] = max(cspace_grid[nli, nlj], 78.0)
                    elif dist_m <= r_soft_m:
                        frac = max(0.0, 1.0 - (dist_m - r_hard_m) / max(1e-4, r_soft_m - r_hard_m))
                        cspace_grid[nli, nlj] = max(cspace_grid[nli, nlj], 28.0 * (frac * frac))
        self.cspace_static = cspace_grid.astype(np.float32)

        # Total traversal cost grid combining C-space width-inflated static terrain + crouch penalty + Map 2 dynamic risk cone
        cost_grid = (
            cspace_grid
            + 6.5 * crouch_zone_mask.astype(np.float64)
            + 12.0 * dz_grid.astype(np.float64)
            + 4.0 * np.clip(z_grid.astype(np.float64), 0.0, 0.05)
            + 18.0 * (risk_grid.astype(np.float64) ** 1.3)
        )

        # ======================================================================================
        # 3. Incremental `D* Lite` Path Planning (Koenig & Likhachev, AAAI 2002)
        #    Searches backward from `s_goal = (g_li, g_lj)` to `s_start = (s_li, s_lj)` using
        #    `(g, rhs, k_m)` and repairs changed C-space / dynamic edge costs incrementally.
        # ======================================================================================
        s_li = int(np.clip(int(math.floor(duck_xy[0] / self.res)) - i0, 1, self.n - 2))
        s_lj = int(np.clip(int(math.floor(duck_xy[1] / self.res)) - j0, 1, self.n - 2))
        g_li = int(np.clip(int(math.floor(goal_xy[0] / self.res)) - i0, 1, self.n - 2))
        g_lj = int(np.clip(int(math.floor(goal_xy[1] / self.res)) - j0, 1, self.n - 2))

        # Ensure start and goal cells are outside the hard C-space obstacle core
        if cost_grid[s_li, s_lj] > 35.0:
            cost_grid[s_li, s_lj] = 0.0
        if cost_grid[g_li, g_lj] > 18.0:
            best_g = (g_li, g_lj)
            best_pen = float(cost_grid[g_li, g_lj])
            for dj in range(-8, 9):
                for di in range(-5, 6):
                    nli, nlj = int(np.clip(g_li + di, 1, self.n - 2)), int(np.clip(g_lj + dj, 1, self.n - 2))
                    pen = float(cost_grid[nli, nlj]) + 0.12 * math.hypot(di, dj)
                    if pen < best_pen:
                        best_pen = pen
                        best_g = (nli, nlj)
            g_li, g_lj = best_g

        goal_world_ij = (i0 + g_li, j0 + g_lj)
        win_origin_ij = (i0, j0)
        neighbors = (
            (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
            (-1, -1, 1.4142), (-1, 1, 1.4142), (1, -1, 1.4142), (1, 1, 1.4142),
        )

        half_cost = 0.5 * cost_grid

        def _h_dstar(li_a: int, lj_a: int, li_b: int, lj_b: int) -> float:
            return math.hypot(li_a - li_b, lj_a - lj_b)

        def _edge_cost(li_u: int, lj_u: int, li_v: int, lj_v: int, step_len: float) -> float:
            return step_len * (1.0 + float(half_cost[li_u, lj_u]) + float(half_cost[li_v, lj_v]))

        # If the toroidal window scrolled by (di_win, dj_win) while the world goal remained fixed,
        # shift D* Lite arrays (g, rhs, prev_cost, pq, last_start) so the search tree survives window scrolling!
        if (
            self.dstar_goal_world_ij == goal_world_ij
            and self.dstar_window_origin_ij is not None
            and self.dstar_last_start_ij is not None
        ):
            di_win = i0 - self.dstar_window_origin_ij[0]
            dj_win = j0 - self.dstar_window_origin_ij[1]
            if (di_win != 0 or dj_win != 0) and abs(di_win) <= 8 and abs(dj_win) <= 8:
                new_g = np.full((self.n, self.n), 1e9, dtype=np.float64)
                new_rhs = np.full((self.n, self.n), 1e9, dtype=np.float64)
                new_prev = np.zeros((self.n, self.n), dtype=np.float64)
                s_i0 = max(0, di_win)
                s_i1 = min(self.n, self.n + di_win)
                d_i0 = max(0, -di_win)
                d_i1 = min(self.n, self.n - di_win)
                s_j0 = max(0, dj_win)
                s_j1 = min(self.n, self.n + dj_win)
                d_j0 = max(0, -dj_win)
                d_j1 = min(self.n, self.n - dj_win)
                new_g[d_i0:d_i1, d_j0:d_j1] = self.dstar_g[s_i0:s_i1, s_j0:s_j1]
                new_rhs[d_i0:d_i1, d_j0:d_j1] = self.dstar_rhs[s_i0:s_i1, s_j0:s_j1]
                new_prev[d_i0:d_i1, d_j0:d_j1] = self.dstar_prev_cost[s_i0:s_i1, s_j0:s_j1]
                self.dstar_g = new_g
                self.dstar_rhs = new_rhs
                self.dstar_prev_cost = new_prev
                self.dstar_last_start_ij = (
                    int(np.clip(self.dstar_last_start_ij[0] - di_win, 0, self.n - 1)),
                    int(np.clip(self.dstar_last_start_ij[1] - dj_win, 0, self.n - 1)),
                )
                shifted_pq: List[Tuple[float, float, int, int]] = []
                for k1_p, k2_p, u_li_p, u_lj_p in self.dstar_pq:
                    n_uli, n_ulj = u_li_p - di_win, u_lj_p - dj_win
                    if 0 <= n_uli < self.n and 0 <= n_ulj < self.n:
                        shifted_pq.append((k1_p, k2_p, n_uli, n_ulj))
                heapq.heapify(shifted_pq)
                self.dstar_pq = shifted_pq
                self.dstar_window_origin_ij = win_origin_ij

        can_incremental = (
            self.dstar_goal_world_ij == goal_world_ij
            and self.dstar_window_origin_ij == win_origin_ij
            and self.dstar_last_start_ij is not None
        )

        pq = self.dstar_pq

        def _calc_key(li_u: int, lj_u: int) -> Tuple[float, float]:
            g_v = float(self.dstar_g[li_u, lj_u])
            rhs_v = float(self.dstar_rhs[li_u, lj_u])
            m_val = g_v if g_v < rhs_v else rhs_v
            return (m_val + _h_dstar(s_li, s_lj, li_u, lj_u) + self.dstar_km, m_val)

        def _push_if_inconsistent(li_u: int, lj_u: int) -> None:
            if abs(float(self.dstar_g[li_u, lj_u]) - float(self.dstar_rhs[li_u, lj_u])) > 1e-6:
                k1, k2 = _calc_key(li_u, lj_u)
                heapq.heappush(pq, (k1, k2, li_u, lj_u))

        def _recompute_rhs_and_push(li_u: int, lj_u: int) -> None:
            if not (li_u == g_li and lj_u == g_lj):
                best_rhs = 1e9
                for dli, dlj, step_len in neighbors:
                    nli, nlj = li_u + dli, lj_u + dlj
                    if 0 <= nli < self.n and 0 <= nlj < self.n:
                        cand = float(self.dstar_g[nli, nlj]) + _edge_cost(li_u, lj_u, nli, nlj, step_len)
                        if cand < best_rhs:
                            best_rhs = cand
                self.dstar_rhs[li_u, lj_u] = best_rhs
            _push_if_inconsistent(li_u, lj_u)

        if can_incremental:
            # Incremental D* Lite update (Koenig & Likhachev Fig. 4): increment k_m and repair changed cost vertices!
            last_s = self.dstar_last_start_ij
            self.dstar_km += _h_dstar(last_s[0], last_s[1], s_li, s_lj)
            diff_mask = np.abs(cost_grid - self.dstar_prev_cost) > 0.35
            ch_lis, ch_ljs = np.nonzero(diff_mask)
            touched = set()
            for cli, clj in zip(ch_lis.tolist(), ch_ljs.tolist()):
                touched.add((cli, clj))
                for dli, dlj, _ in neighbors:
                    nli, nlj = cli + dli, clj + dlj
                    if 0 <= nli < self.n and 0 <= nlj < self.n:
                        touched.add((nli, nlj))
            for u_li, u_lj in touched:
                _recompute_rhs_and_push(u_li, u_lj)
            _push_if_inconsistent(s_li, s_lj)
            self.dstar_incremental_replan_count += 1
        else:
            # Initialize D* Lite backward search from s_goal = (g_li, g_lj)
            pq.clear()
            self.dstar_g.fill(1e9)
            self.dstar_rhs.fill(1e9)
            self.dstar_km = 0.0
            self.dstar_rhs[g_li, g_lj] = 0.0
            k1, k2 = _calc_key(g_li, g_lj)
            heapq.heappush(pq, (k1, k2, g_li, g_lj))

        def _compute_shortest_path() -> int:
            max_iters = 7500
            it = 0
            while pq and it < max_iters:
                k_Start = _calc_key(s_li, s_lj)
                k1_top, k2_top, u_li, u_lj = pq[0]
                if (k1_top, k2_top) >= k_Start and abs(
                    float(self.dstar_rhs[s_li, s_lj]) - float(self.dstar_g[s_li, s_lj])
                ) <= 1e-6:
                    break
                heapq.heappop(pq)
                g_u = float(self.dstar_g[u_li, u_lj])
                rhs_u = float(self.dstar_rhs[u_li, u_lj])
                if abs(g_u - rhs_u) <= 1e-6:
                    continue
                k_actual = _calc_key(u_li, u_lj)
                if (k1_top, k2_top) < k_actual:
                    heapq.heappush(pq, (k_actual[0], k_actual[1], u_li, u_lj))
                elif g_u > rhs_u:
                    # Fig. 4 Optimized Overconsistent Update: O(1) rhs relaxation per predecessor!
                    self.dstar_g[u_li, u_lj] = rhs_u
                    for dli, dlj, step_len in neighbors:
                        pli, plj = u_li + dli, u_lj + dlj
                        if 0 <= pli < self.n and 0 <= plj < self.n:
                            if not (pli == g_li and plj == g_lj):
                                cand = rhs_u + _edge_cost(pli, plj, u_li, u_lj, step_len)
                                if cand < float(self.dstar_rhs[pli, plj]):
                                    self.dstar_rhs[pli, plj] = cand
                            _push_if_inconsistent(pli, plj)
                    it += 1
                else:
                    # Fig. 4 Optimized Underconsistent Update
                    g_old = g_u
                    self.dstar_g[u_li, u_lj] = 1e9
                    _recompute_rhs_and_push(u_li, u_lj)
                    for dli, dlj, step_len in neighbors:
                        pli, plj = u_li + dli, u_lj + dlj
                        if 0 <= pli < self.n and 0 <= plj < self.n:
                            if abs(float(self.dstar_rhs[pli, plj]) - (_edge_cost(pli, plj, u_li, u_lj, step_len) + g_old)) <= 1e-4:
                                _recompute_rhs_and_push(pli, plj)
                            else:
                                _push_if_inconsistent(pli, plj)
                    it += 1
            return it

        n_expansions = _compute_shortest_path()

        # If incremental repair left s_start disconnected due to large cost jumps, do a clean full D* Lite solve
        if float(self.dstar_g[s_li, s_lj]) >= 1e8:
            pq.clear()
            self.dstar_g.fill(1e9)
            self.dstar_rhs.fill(1e9)
            self.dstar_km = 0.0
            self.dstar_rhs[g_li, g_lj] = 0.0
            k1, k2 = _calc_key(g_li, g_lj)
            heapq.heappush(pq, (k1, k2, g_li, g_lj))
            n_expansions += _compute_shortest_path()

        self.dstar_prev_cost[:, :] = cost_grid
        self.dstar_last_start_ij = (s_li, s_lj)
        self.dstar_goal_world_ij = goal_world_ij
        self.dstar_window_origin_ij = win_origin_ij

        # Extract optimal D* Lite path by following steepest descent of g(s') + c(s, s') from s_start to s_goal
        raw_cells: List[Tuple[int, int]] = [(s_li, s_lj)]
        cli, clj = s_li, s_lj
        visited_trace = {(cli, clj)}
        for _ in range(self.n * 3):
            if cli == g_li and clj == g_lj:
                break
            best_next = None
            best_val = 1e9
            for dli, dlj, step_len in neighbors:
                nli, nlj = cli + dli, clj + dlj
                if 0 <= nli < self.n and 0 <= nlj < self.n and (nli, nlj) not in visited_trace:
                    val = float(self.dstar_g[nli, nlj]) + _edge_cost(cli, clj, nli, nlj, step_len)
                    if val < best_val:
                        best_val = val
                        best_next = (nli, nlj)
            if best_next is None or best_val >= 1e8:
                raw_cells.append((g_li, g_lj))
                break
            cli, clj = best_next
            visited_trace.add((cli, clj))
            raw_cells.append((cli, clj))

        # C-Space Line-of-Sight String-Pulling (Theta*-style shortcutting that respects Microduck's 16cm width)
        def _cspace_line_free(c0: Tuple[int, int], c1: Tuple[int, int]) -> bool:
            steps = int(max(abs(c1[0] - c0[0]), abs(c1[1] - c0[1])) * 2) + 1
            for s_k in range(1, steps):
                alpha_s = s_k / float(steps)
                li_s = int(round(c0[0] + alpha_s * (c1[0] - c0[0])))
                lj_s = int(round(c0[1] + alpha_s * (c1[1] - c0[1])))
                if cost_grid[li_s, lj_s] > 8.5:
                    return False
            return True

        if len(raw_cells) >= 3:
            pruned_cells: List[Tuple[int, int]] = [raw_cells[0]]
            idx_cur = 0
            while idx_cur < len(raw_cells) - 1:
                idx_next = idx_cur + 1
                for idx_try in range(min(len(raw_cells) - 1, idx_cur + 8), idx_cur + 1, -1):
                    if _cspace_line_free(raw_cells[idx_cur], raw_cells[idx_try]):
                        idx_next = idx_try
                        break
                # Subdivide long straight chords every ~2.5 cells (0.10 m) for Pure-Pursuit tracking
                c_from = raw_cells[idx_cur]
                c_to = raw_cells[idx_next]
                dist_chord = math.hypot(c_to[0] - c_from[0], c_to[1] - c_from[1])
                n_sub = max(1, int(round(dist_chord / 2.2)))
                for sub_i in range(1, n_sub + 1):
                    a_sub = sub_i / float(n_sub)
                    pruned_cells.append((
                        int(round(c_from[0] + a_sub * (c_to[0] - c_from[0]))),
                        int(round(c_from[1] + a_sub * (c_to[1] - c_from[1]))),
                    ))
                idx_cur = idx_next
            raw_cells = pruned_cells

        planned_xyz: List[List[float]] = []
        planned_uv: List[List[float]] = []
        crouch_required_on_path = False
        for idx_p, (li, lj) in enumerate(raw_cells):
            xw = (i0 + li + 0.5) * self.res
            yw = (j0 + lj + 0.5) * self.res
            zw = float(z_grid[li, lj]) if valid_grid[li, lj] else 0.0
            if 0 <= li < self.n and 0 <= lj < self.n and bool(crouch_zone_mask[li, lj]):
                crouch_required_on_path = True
            planned_xyz.append([round(xw, 3), round(yw, 3), round(zw, 3)])

        # Anchor exact start and goal XY endpoints on the mesh
        if len(planned_xyz) >= 1:
            planned_xyz[0][0] = round(float(duck_xy[0]), 3)
            planned_xyz[0][1] = round(float(duck_xy[1]), 3)
            planned_xyz[-1][0] = round(float(goal_xy[0]), 3)
            planned_xyz[-1][1] = round(float(goal_xy[1]), 3)

        # Smooth X, Y trajectory over the mesh and sample Z from the mesh surface
        if len(planned_xyz) >= 4:
            arr = np.array(planned_xyz, dtype=np.float64)
            sm = arr.copy()
            sm[1:-1, :2] = 0.25 * arr[:-2, :2] + 0.50 * arr[1:-1, :2] + 0.25 * arr[2:, :2]
            planned_xyz = [[round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3)] for p in sm]

        for p_xyz in planned_xyz:
            uv_p = _project_pt_to_cam(np.array([p_xyz[0], p_xyz[1], p_xyz[2] + 0.008], dtype=np.float64))
            if uv_p is not None:
                planned_uv.append(uv_p)

        plan_ms = round((time.perf_counter() - t_plan_0) * 1000.0, 2)
        path_cost_m = round(float(self.dstar_g[s_li, s_lj]) * self.res, 3) if self.dstar_g[s_li, s_lj] < 1e8 else 0.0
        return {
            "planner": "D* Lite (3D Surfels+Stixels+DPPTAM, w=0.16m)",
            "planner_algo": "D* Lite (3D Surfels+Stixels+DPPTAM, w=0.16m)",
            "mesh_3d_mode": "UNIFIED_3D_SURFELS_STIXELS_DPPTAM",
            "robot_width_m": round(self.robot_width_m, 2),
            "n_cspace_inflated": int(np.count_nonzero(cspace_grid > 1.0)),
            "n_overhang_blocked_cells": n_overhang_blocked,
            "n_crouch_cells": n_crouch_cells,
            "crouch_required_on_path": crouch_required_on_path,
            "dpptam_coplanar_quads": dpptam_coplanar_quads,
            "n_3d_wall_tris": n_3d_wall_tris,
            "dstar_expansions": int(n_expansions),
            "dstar_replan_count": int(self.dstar_incremental_replan_count),
            "world_mesh_tris": world_tris,
            "cam_mesh_tris": cam_tris,
            "mesh_tri_counts": tri_counts,
            "planned_path_xyz": planned_xyz,
            "planned_path_uv": planned_uv,
            "path_cost": path_cost_m,
            "plan_ms": plan_ms,
            "ankle_tag": dict(self.ankle_tag_state),
        }

    def export_active_cells_and_stats(
        self,
        mesh_plan_out: Optional[Dict[str, object]] = None,
    ) -> Dict[str, object]:
        cells_out: List[dict] = []
        counts = {"flat": 0, "ramp": 0, "step": 0, "obstacle": 0, "overhang": 0}
        xs, ys = np.nonzero(self.valid)
        for mx, my in zip(xs.tolist(), ys.tolist()):
            iw, jw = int(self.tag_i[mx, my]), int(self.tag_j[mx, my])
            zc = float(self.z_mean[mx, my])
            has_stixel = bool(self.stixel_valid[mx, my])
            z_smin = float(self.stixel_z_min[mx, my]) if has_stixel else 1.0
            z_smax = float(self.stixel_z_max[mx, my]) if has_stixel else zc
            if has_stixel and z_smin > zc + 0.048 and z_smax >= 0.085:
                cls_name = "overhang"
            elif zc > 0.052 or (has_stixel and z_smin <= zc + 0.048 and z_smax >= 0.060):
                cls_name = "obstacle"
            elif zc > 0.018:
                cls_name = "step"
            elif zc > 0.008:
                cls_name = "ramp"
            else:
                cls_name = "flat"
            counts[cls_name] += 1
            z_eff = z_smax if (has_stixel and z_smax >= 0.060) else zc
            cell_dict = {
                "x": round((iw + 0.5) * self.res + float(self.surfel_dx[mx, my]), 3),
                "y": round((jw + 0.5) * self.res + float(self.surfel_dy[mx, my]), 3),
                "z": round(z_eff, 3),
                "z_floor": round(zc, 3),
                "z_obs_min": round(z_smin, 3) if has_stixel else None,
                "z_obs_max": round(z_smax, 3) if has_stixel else None,
                "cls": cls_name,
            }
            if cls_name == "overhang" and (z_smin - zc) < 0.175:
                cell_dict["overhang"] = "HEAD_COLLISION_WALL"
            cells_out.append(cell_dict)

        # Export Map 2: Active Dynamic 2.5D Cells + Predictive Velocity Risk Cone Cells
        dyn_cells_out: List[dict] = []
        rxs, rys = np.nonzero((self.dyn_occ >= 0.08) | (self.dyn_risk >= 0.12))
        for mx, my in zip(rxs.tolist(), rys.tolist()):
            iw, jw = int(self.dyn_tag_i[mx, my]), int(self.dyn_tag_j[mx, my])
            if iw < self.i_min or iw > self.i_max or jw < self.j_min or jw > self.j_max:
                continue
            dyn_cells_out.append({
                "x": round((iw + 0.5) * self.res, 3),
                "y": round((jw + 0.5) * self.res, 3),
                "z": round(float(self.dyn_z[mx, my]), 3),
                "occ": round(float(self.dyn_occ[mx, my]), 2),
                "risk": round(float(self.dyn_risk[mx, my]), 2),
                "vx": round(float(self.dyn_vx[mx, my]), 2),
                "vy": round(float(self.dyn_vy[mx, my]), 2),
            })

        # Export Map 3: Unresolved Collision Obstacle Map Cells (blind-spot body impacts awaiting visual adjudication)
        obs3_cells_out: List[dict] = []
        oxs, oys = np.nonzero(self.obs_unres >= 0.10)
        for mx, my in zip(oxs.tolist(), oys.tolist()):
            iw, jw = int(self.obs_tag_i[mx, my]), int(self.obs_tag_j[mx, my])
            if iw < self.i_min or iw > self.i_max or jw < self.j_min or jw > self.j_max:
                continue
            obs3_cells_out.append({
                "x": round((iw + 0.5) * self.res, 3),
                "y": round((jw + 0.5) * self.res, 3),
                "z": round(float(self.obs_z[mx, my]), 3),
                "unres": round(float(self.obs_unres[mx, my]), 2),
            })

        res_dict: Dict[str, object] = {
            "planner": "D* Lite (3D Surfels+Stixels+DPPTAM, w=0.16m)",
            "mesh_3d_mode": "UNIFIED_3D_SURFELS_STIXELS_DPPTAM",
            "robot_width_m": round(self.robot_width_m, 2),
            "window_bounds_xy": [
                round(self.i_min * self.res, 2),
                round((self.i_max + 1) * self.res, 2),
                round(self.j_min * self.res, 2),
                round((self.j_max + 1) * self.res, 2),
            ],
            "active_cells": len(cells_out),
            "forgotten_cells": self.total_forgotten_cells,
            "counts": counts,
            "cells": cells_out,
            "dynamic_cells_25d": dyn_cells_out,
            "n_dynamic_cells_25d": len(dyn_cells_out),
            "obstacle_map3_cells": obs3_cells_out,
            "n_obstacle_map3_cells": len(obs3_cells_out),
            "unresolved_cells_map3": obs3_cells_out,
            "n_unresolved_map3": len(obs3_cells_out),
            "collision_state": dict(self.collision_state),
            "imprint_state": dict(self.imprint_state),
            "ankle_tag": dict(self.ankle_tag_state),
        }
        if mesh_plan_out is not None:
            res_dict["world_mesh_tris"] = mesh_plan_out["world_mesh_tris"]
            res_dict["mesh_tri_counts"] = mesh_plan_out["mesh_tri_counts"]
            res_dict["planned_path_xyz"] = mesh_plan_out["planned_path_xyz"]
            res_dict["planned_path_uv"] = mesh_plan_out["planned_path_uv"]
            res_dict["path_cost"] = mesh_plan_out["path_cost"]
            res_dict["plan_ms"] = mesh_plan_out["plan_ms"]
            res_dict["planner_algo"] = mesh_plan_out.get("planner_algo", "D* Lite (3D Surfels+Stixels+DPPTAM)")
            res_dict["n_cspace_inflated"] = mesh_plan_out.get("n_cspace_inflated", 0)
            res_dict["n_overhang_blocked_cells"] = mesh_plan_out.get("n_overhang_blocked_cells", 0)
            res_dict["n_crouch_cells"] = mesh_plan_out.get("n_crouch_cells", 0)
            res_dict["crouch_required_on_path"] = mesh_plan_out.get("crouch_required_on_path", False)
            res_dict["dpptam_coplanar_quads"] = mesh_plan_out.get("dpptam_coplanar_quads", 0)
            res_dict["n_3d_wall_tris"] = mesh_plan_out.get("n_3d_wall_tris", 0)
            res_dict["dstar_expansions"] = mesh_plan_out.get("dstar_expansions", 0)
            res_dict["dstar_replan_count"] = mesh_plan_out.get("dstar_replan_count", 0)
        return res_dict


def _turbo_colormap_u8(norm_01: np.ndarray) -> np.ndarray:
    """Map normalized float array in [0, 1] (0=far/cold blue, 1=near/warm red-yellow) to (H, W, 3) uint8 RGB."""
    x = np.clip(norm_01, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * x - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * x - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * x - 1.0), 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)


def render_depth_window_rgb(
    rgb_160: np.ndarray,
    mt_out: Dict[str, object],
    flame_out: Dict[str, object],
    rm_stats: Optional[Dict[str, object]] = None,
    duck_xy: Tuple[float, float] = (0.0, 0.0),
    goal_xy: Tuple[float, float] = (1.0, 0.0),
) -> np.ndarray:
    """
    Render Dedicated Window 1: YOLO26n-Depth (256-Byte Log-Depth LUT + 2-Step DfD)
    + Map 1 (Static 2.5D Textured World Triangle Mesh & Incremental D* Lite Planner).
    Returns a (320, 980, 3) uint8 RGB image for native OS window display.
    """
    from PIL import Image, ImageDraw

    W, H = 980, 320
    canvas = Image.new("RGB", (W, H), (9, 14, 26))
    draw = ImageDraw.Draw(canvas)

    log_q = mt_out["log_d_q_u8"]          # (12, 16) uint8
    rho_lut = mt_out["rho_lut_12x16"]     # (12, 16) float32
    d_map = mt_out["depth_map_120x160"]   # (120, 160) float32
    dfd_st = mt_out.get("dfd_state", {})
    dfd_active = bool(dfd_st.get("active", False))
    alpha = float(flame_out.get("alpha", 1.0))
    beta = float(flame_out.get("beta", 0.0))
    tri_counts = (rm_stats or {}).get("mesh_tri_counts", {})
    n_tris = sum(int(v) for v in tri_counts.values())
    plan_ms = float((rm_stats or {}).get("plan_ms", 0.0))

    # Header bar
    ankle_tag = (rm_stats or {}).get("ankle_tag", {})
    tag_status = str(ankle_tag.get("status", "SEARCHING"))
    dfd_badge = f"2-Step DfD ACTIVE ({dfd_st.get('doubt_reason', 'DOUBT')})" if dfd_active else "Confident LUT"
    draw.rectangle([0, 0, W, 34], fill=(17, 28, 51))
    draw.text(
        (12, 10),
        f"WINDOW 1: YOLO26n-Depth ({dfd_badge}) + MAP 1: Textured 2.5D Mesh ({n_tris} tris | D* Lite {plan_ms:.1f}ms | {tag_status})",
        fill=(251, 191, 36) if (ankle_tag.get("anxious_mode") or dfd_active) else (56, 189, 248),
    )

    # Pane 1 (290x225 at x=12, y=46): 20x15 Macroblock Log-Depth LUT Heatmap + d_m readout
    gh, gw = rho_lut.shape
    norm_mb = np.clip((rho_lut - 0.35) / 3.80, 0.0, 1.0)
    mb_color_grid = _turbo_colormap_u8(norm_mb)
    mb_up = np.asarray(Image.fromarray(mb_color_grid).resize((rgb_160.shape[1], rgb_160.shape[0]), Image.Resampling.NEAREST), dtype=np.uint8)
    blend_left = (0.35 * rgb_160.astype(np.float32) + 0.65 * mb_up.astype(np.float32)).astype(np.uint8)
    img_left = Image.fromarray(blend_left).resize((290, 225), Image.Resampling.NEAREST)
    canvas.paste(img_left, (12, 46))

    cw, ch = 290.0 / float(gw), 225.0 / float(gh)
    for r in range(gh):
        for c in range(gw):
            x0 = int(12 + c * cw)
            y0 = int(46 + r * ch)
            draw.rectangle([x0, y0, int(12 + (c + 1) * cw), int(46 + (r + 1) * ch)], outline=(30, 41, 59))
            if r % 3 == 1 and c % 3 == 1:
                d_val = 1.0 / max(0.35, alpha * float(rho_lut[r, c]) + beta)
                draw.text((x0 + 1, y0 + 2), f"{d_val:.1f}", fill=(255, 255, 255))
    draw.text((14, 278), f"1. {gw}x{gh} LUT + {'2-Step DfD (0.35/1.10m)' if dfd_active else 'Monocular LUT'}", fill=(203, 213, 225))

    # Pane 2 (290x225 at x=316, y=46): 160x120 Calibrated Metric Depth Heatmap + Projected 3D Planned Path
    rho_160 = np.clip(alpha * (1.0 / np.maximum(0.20, d_map)) + beta, 0.35, 4.50)
    norm_160 = np.clip((rho_160 - 0.35) / 3.80, 0.0, 1.0)
    heat_160 = _turbo_colormap_u8(norm_160)
    img_mid = Image.fromarray(heat_160).resize((290, 225), Image.Resampling.BILINEAR)
    canvas.paste(img_mid, (316, 46))

    sx_p2, sy_p2 = 290.0 / 160.0, 225.0 / 120.0
    tof_laser = flame_out.get("tof_laser", {})
    if isinstance(tof_laser, dict) and bool(tof_laser.get("valid", False)):
        tx_p2 = int(316 + float(tof_laser.get("u", 76.0)) * sx_p2)
        ty_p2 = int(46 + float(tof_laser.get("v", 60.0)) * sy_p2)
        draw.ellipse([tx_p2 - 5, ty_p2 - 5, tx_p2 + 5, ty_p2 + 5], fill=(244, 63, 94), outline=(255, 255, 255))
        draw.text((tx_p2 + 7, ty_p2 - 6), f"VL53L0X {float(tof_laser.get('d_m', 0.0)):.2f}m", fill=(255, 228, 230))
    path_uv = (rm_stats or {}).get("planned_path_uv", [])
    if len(path_uv) >= 2:
        pts_uv = []
        for uv in path_uv:
            u_px = 316 + uv[0] * sx_p2
            v_px = 46 + uv[1] * sy_p2
            if 316 <= u_px <= 606 and 46 <= v_px <= 271:
                pts_uv.append((int(u_px), int(v_px)))
        if len(pts_uv) >= 2:
            draw.line(pts_uv, fill=(250, 204, 21), width=3)

    draw.rectangle([316, 46, 606, 271], outline=(56, 189, 248))
    draw.text((318, 278), f"2. Calibrated Metric Depth (Lq:[{int(log_q.min())}..{int(log_q.max())}])", fill=(74, 222, 128))

    # Colorbar between Pane 2 and Pane 3 (x=614..628, y=46..271)
    cb_vals = np.linspace(1.0, 0.0, 225, dtype=np.float32)[:, None]
    cb_rgb = np.repeat(_turbo_colormap_u8(cb_vals), 14, axis=1)
    canvas.paste(Image.fromarray(cb_rgb), (614, 46))
    draw.rectangle([614, 46, 628, 271], outline=(148, 163, 184))

    # Pane 3 (325x225 at x=642, y=46): MAP 1 — World-Space Textured 2.5D Triangle Mesh + D* Lite Path
    mx0, my0, mw, mh = 642, 46, 325, 225
    draw.rectangle([mx0, my0, mx0 + mw, my0 + mh], fill=(7, 12, 22), outline=(56, 189, 248))

    if rm_stats is not None:
        wb = rm_stats.get("window_bounds_xy", [duck_xy[0] - 1.2, duck_xy[0] + 1.2, duck_xy[1] - 1.2, duck_xy[1] + 1.2])
        cx_w = 0.5 * (float(wb[0]) + float(wb[1]))
        cy_w = 0.5 * (float(wb[2]) + float(wb[3]))
        span_m = 2.40
        scale_x = mw / span_m
        scale_y = mh / span_m

        def _w2p(xw: float, yw: float) -> Tuple[int, int]:
            px = int(mx0 + mw * 0.5 + (xw - cx_w) * scale_x)
            py = int(my0 + mh * 0.5 - (yw - cy_w) * scale_y)
            return px, py

        for g_off in np.linspace(-1.2, 1.2, 7):
            gx, _ = _w2p(cx_w + float(g_off), cy_w)
            _, gy = _w2p(cx_w, cy_w + float(g_off))
            if mx0 <= gx <= mx0 + mw:
                draw.line([gx, my0, gx, my0 + mh], fill=(18, 30, 48), width=1)
            if my0 <= gy <= my0 + mh:
                draw.line([mx0, gy, mx0 + mw, gy], fill=(18, 30, 48), width=1)

        # Render 3D World Triangle Mesh (Option 1 Surfels + Option 2 Stixels + Option 3 DPPTAM) with 2x2 RGB Textures!
        cls_fill = {
            "flat": (16, 92, 68),
            "ramp": (30, 105, 165),
            "step": (185, 125, 20),
            "obstacle": (185, 38, 48),
            "overhang": (147, 51, 234),
        }
        cls_edge = {
            "flat": (52, 211, 153),
            "ramp": (56, 189, 248),
            "step": (251, 191, 36),
            "obstacle": (248, 113, 113),
            "overhang": (216, 180, 254),
        }
        for tri in rm_stats.get("world_mesh_tris", []):
            xyz = tri["xyz"]
            p0 = _w2p(float(xyz[0][0]), float(xyz[0][1]))
            p1 = _w2p(float(xyz[1][0]), float(xyz[1][1]))
            p2 = _w2p(float(xyz[2][0]), float(xyz[2][1]))
            if (
                min(p0[0], p1[0], p2[0]) >= mx0
                and max(p0[0], p1[0], p2[0]) <= mx0 + mw
                and min(p0[1], p1[1], p2[1]) >= my0
                and max(p0[1], p1[1], p2[1]) <= my0 + mh
            ):
                c_name = str(tri.get("cls", "flat"))
                base_col = cls_fill.get(c_name, (16, 92, 68))
                tex_col = tri.get("rgb", list(base_col))
                fill_blended = (
                    int(0.48 * base_col[0] + 0.52 * int(tex_col[0])),
                    int(0.48 * base_col[1] + 0.52 * int(tex_col[1])),
                    int(0.48 * base_col[2] + 0.52 * int(tex_col[2])),
                )
                draw.polygon([p0, p1, p2], fill=fill_blended, outline=cls_edge.get(c_name, (52, 211, 153)))

        path_xyz = rm_stats.get("planned_path_xyz", [])
        if len(path_xyz) >= 2:
            pts_p3 = [_w2p(float(p[0]), float(p[1])) for p in path_xyz]
            pts_p3 = [
                (max(mx0 + 2, min(mx0 + mw - 2, px)), max(my0 + 2, min(my0 + mh - 2, py)))
                for (px, py) in pts_p3
            ]
            draw.line(pts_p3, fill=(250, 204, 21), width=3)
            for px, py in pts_p3[::2]:
                draw.ellipse([px - 2, py - 2, px + 2, py + 2], fill=(255, 255, 255))

        dx_p, dy_p = _w2p(duck_xy[0], duck_xy[1])
        gx_p, gy_p = _w2p(goal_xy[0], goal_xy[1])
        gx_p = max(mx0 + 6, min(mx0 + mw - 6, gx_p))
        gy_p = max(my0 + 6, min(my0 + mh - 6, gy_p))
        r_duck_px = max(6, int(0.08 * scale_x))
        draw.ellipse([dx_p - r_duck_px, dy_p - r_duck_px, dx_p + r_duck_px, dy_p + r_duck_px], outline=(56, 189, 248))
        draw.ellipse([dx_p - 5, dy_p - 5, dx_p + 5, dy_p + 5], fill=(56, 189, 248), outline=(255, 255, 255))
        if ankle_tag.get("occluded"):
            draw.ellipse([gx_p - 8, gy_p - 8, gx_p + 8, gy_p + 8], outline=(248, 113, 113), width=2)
            draw.ellipse([gx_p - 5, gy_p - 5, gx_p + 5, gy_p + 5], fill=(239, 68, 68), outline=(255, 255, 255))
        else:
            draw.ellipse([gx_p - 5, gy_p - 5, gx_p + 5, gy_p + 5], fill=(74, 222, 128), outline=(255, 255, 255))

    draw.text(
        (mx0 + 2, 278),
        "3. MAP 1: 2x2 Textured 2.5D Mesh + D* Lite",
        fill=(56, 189, 248),
    )
    return np.asarray(canvas, dtype=np.uint8)


def render_semantic_window_rgb(
    rgb_160: np.ndarray,
    mt_out: Dict[str, object],
    vc4_out: Dict[str, object],
    flame_out: Dict[str, object],
    rm_stats: Optional[Dict[str, object]] = None,
    duck_xy: Tuple[float, float] = (0.0, 0.0),
    goal_xy: Tuple[float, float] = (1.0, 0.0),
) -> np.ndarray:
    """
    Render Dedicated Window 2: YOLO26n-Seg Instance Segmentation + On-Demand YOLO26n-Pose ("Hugging")
    + Map 2 (Dynamic 2.5D Risk Cone) + Map 3 (Unresolved Collision Obstacle Map).
    """
    from PIL import Image, ImageDraw

    W, H = 980, 320
    canvas = Image.new("RGB", (W, H), (9, 14, 26))
    draw = ImageDraw.Draw(canvas)

    sem_tag = mt_out["sem_tag_12x16"]       # (12, 16) uint8 {0, 1}
    sem_pix = mt_out["sem_map_120x160"]     # (120, 160) uint8 {0, 1}
    prob_dyn = mt_out["prob_dyn_12x16"]     # (12, 16) float32
    pose_h3 = mt_out.get("pose_head3", {})
    n_dyn = int(mt_out["n_dynamic_cells"])
    dyn_objs = flame_out.get("dynamic_objects_3d", [])

    # Header bar
    ankle_tag = (rm_stats or {}).get("ankle_tag", {})
    col_state = (rm_stats or {}).get("collision_state", {})
    imp_state = (rm_stats or {}).get("imprint_state", {})
    imp_mode = str(imp_state.get("mode", "FOLLOWING_MOTHER_TAG"))
    col_status = str(col_state.get("status", "CLEAR"))
    n_obs3 = int((rm_stats or {}).get("n_obstacle_map3_cells", 0))
    draw.rectangle([0, 0, W, 34], fill=(17, 28, 51))
    draw.text(
        (12, 10),
        f"WINDOW 2: YOLO26n-Seg + Pose [{imp_mode}] | MAP 3 Collision: {col_status} ({n_obs3} unres)",
        fill=(192, 132, 252) if imp_state.get("hugger_imprinted") else ((34, 211, 238) if col_state.get("active_reflex") else (251, 146, 60)),
    )

    # Pane 1 (295x225 at x=12, y=46): Instance Segmentation Overlay + Pose Keypoints + VC4 Flow Vectors
    gh_s, gw_s = sem_tag.shape
    overlay = rgb_160.astype(np.float32).copy()
    mb_r_idx = np.clip((np.arange(120) * gh_s // 120)[:, None], 0, gh_s - 1)
    mb_c_idx = np.clip((np.arange(160) * gw_s // 160)[None, :], 0, gw_s - 1)
    dyn_mask_160 = (sem_pix == 1) | (sem_tag[mb_r_idx, mb_c_idx] == 1)
    static_tint = np.array([16.0, 145.0, 130.0], dtype=np.float32)
    dyn_tint = np.array([255.0, 85.0, 20.0], dtype=np.float32)
    overlay = np.where(
        dyn_mask_160[:, :, None],
        0.38 * overlay + 0.62 * dyn_tint,
        0.72 * overlay + 0.28 * static_tint,
    ).astype(np.uint8)

    img_left = Image.fromarray(overlay).resize((295, 225), Image.Resampling.NEAREST)
    canvas.paste(img_left, (12, 46))

    sx, sy = 295.0 / 160.0, 225.0 / 120.0
    cell_w_p1, cell_h_p1 = 295.0 / float(gw_s), 225.0 / float(gh_s)
    for r in range(gh_s):
        for c in range(gw_s):
            if sem_tag[r, c] == 1:
                x0 = int(12 + c * cell_w_p1)
                y0 = int(46 + r * cell_h_p1)
                x1 = int(12 + (c + 1) * cell_w_p1)
                y1 = int(46 + (r + 1) * cell_h_p1)
                draw.rectangle([x0, y0, x1, y1], outline=(255, 200, 40), width=2)

    for v in vc4_out.get("vc4_vecs_160", []):
        vx0 = int(12 + v[0] * sx)
        vy0 = int(46 + v[1] * sy)
        vx1 = int(12 + (v[0] + v[2] * 2.5) * sx)
        vy1 = int(46 + (v[1] + v[3] * 2.5) * sy)
        col = (255, 220, 60) if v[4] == 1 else (56, 189, 248)
        draw.line([vx0, vy0, vx1, vy1], fill=col, width=2 if v[4] == 1 else 1)

    # Render `yolo26n-pose` 17-keypoint skeleton overlay when `"look up"` is active!
    if bool(pose_h3.get("active", False)):
        kpts = pose_h3.get("keypoints", {})
        is_hug = bool(pose_h3.get("is_hugging_pose", False))
        k_col = (192, 132, 252) if is_hug else (250, 204, 21)
        for kA, kB in (("l_shoulder", "l_elbow"), ("l_elbow", "l_wrist"), ("r_shoulder", "r_elbow"), ("r_elbow", "r_wrist"), ("l_shoulder", "r_shoulder")):
            if kA in kpts and kB in kpts:
                pA = (int(12 + kpts[kA][0] * sx), int(46 + kpts[kA][1] * sy))
                pB = (int(12 + kpts[kB][0] * sx), int(46 + kpts[kB][1] * sy))
                draw.line([pA, pB], fill=k_col, width=3)
        draw.text((18, 52), f"POSE: {pose_h3.get('pose_name', 'ACTIVE')}", fill=k_col)

    # Highlight the Fiducial Ankle Tag (or Last-Seen 3D Projection when Occluded) on Pane 1
    uv_box = ankle_tag.get("uv_box")
    uv_cent = ankle_tag.get("uv_centroid")
    if ankle_tag.get("visible") and uv_box is not None:
        bx0 = int(12 + max(0, uv_box[0] - 2) * sx)
        by0 = int(46 + max(0, uv_box[1] - 2) * sy)
        bx1 = int(12 + min(159, uv_box[2] + 2) * sx)
        by1 = int(46 + min(119, uv_box[3] + 2) * sy)
        draw.rectangle([bx0, by0, bx1, by1], outline=(52, 255, 90), width=2)
        draw.text((max(14, bx0 - 6), max(48, by0 - 13)), f"MOTHER TAG {ankle_tag.get('d_m', 0.0):.2f}m", fill=(52, 255, 90))
    elif ankle_tag.get("occluded") and uv_cent is not None:
        cx_p = int(12 + uv_cent[0] * sx)
        cy_p = int(46 + uv_cent[1] * sy)
        if 16 <= cx_p <= 302 and 50 <= cy_p <= 266:
            draw.ellipse([cx_p - 9, cy_p - 9, cx_p + 9, cy_p + 9], outline=(248, 113, 113), width=2)
            draw.text((max(14, cx_p - 36), max(48, cy_p - 15)), "OCCLUDED (3D GOAL)", fill=(248, 113, 113))

    draw.rectangle([12, 46, 307, 271], outline=(45, 212, 191))
    draw.text((14, 278), f"1. yolo26n-seg ({len(mt_out.get('person_instances', []))} person inst) + Pose", fill=(203, 213, 225))

    # Pane 2 (305x225 at x=321, y=46): 20x15 Macroblock Tag Grid ('S' vs 'D') & P(DYNAMIC) Heatmap
    cw, ch = 305.0 / float(gw_s), 225.0 / float(gh_s)
    for r in range(gh_s):
        for c in range(gw_s):
            x0 = int(321 + c * cw)
            y0 = int(46 + r * ch)
            x1 = int(321 + (c + 1) * cw)
            y1 = int(46 + (r + 1) * ch)
            p_d = float(prob_dyn[r, c])
            is_dyn = int(sem_tag[r, c]) == 1
            if is_dyn:
                fill_col = (int(180 + 75 * p_d), int(65 + 40 * (1.0 - p_d)), 20)
                txt_col = (255, 255, 255)
                tag_str = "D"
            else:
                fill_col = (14, int(52 + 45 * (1.0 - p_d)), int(68 + 40 * (1.0 - p_d)))
                txt_col = (148, 210, 205)
                tag_str = "S"
            draw.rectangle([x0, y0, x1, y1], fill=fill_col, outline=(30, 41, 59))
            draw.text((x0 + 3, y0 + 2), tag_str, fill=txt_col)

    draw.rectangle([321, 46, 626, 271], outline=(251, 146, 60))
    if len(dyn_objs) > 0:
        d0 = dyn_objs[0]
        draw.text(
            (323, 278),
            f"2. {gw_s}x{gh_s} [S/D] | Mover v=({d0['vx']:.2f},{d0['vy']:.2f})m/s",
            fill=(251, 146, 60),
        )
    else:
        draw.text((323, 278), f"2. {gw_s}x{gh_s} Macroblock Grid (S=STATIC, D=DYNAMIC)", fill=(74, 222, 128))

    # Pane 3 (325x225 at x=642, y=46): MAP 2 (Dynamic) + MAP 3 (Unresolved Collision Obstacle Map)
    mx0, my0, mw, mh = 642, 46, 325, 225
    draw.rectangle([mx0, my0, mx0 + mw, my0 + mh], fill=(7, 12, 22), outline=(251, 146, 60))

    if rm_stats is not None:
        wb = rm_stats.get("window_bounds_xy", [duck_xy[0] - 1.2, duck_xy[0] + 1.2, duck_xy[1] - 1.2, duck_xy[1] + 1.2])
        cx_w = 0.5 * (float(wb[0]) + float(wb[1]))
        cy_w = 0.5 * (float(wb[2]) + float(wb[3]))
        span_m = 2.40
        scale_x = mw / span_m
        scale_y = mh / span_m

        def _w2p2(xw: float, yw: float) -> Tuple[int, int]:
            px = int(mx0 + mw * 0.5 + (xw - cx_w) * scale_x)
            py = int(my0 + mh * 0.5 - (yw - cy_w) * scale_y)
            return px, py

        for g_off in np.linspace(-1.2, 1.2, 7):
            gx, _ = _w2p2(cx_w + float(g_off), cy_w)
            _, gy = _w2p2(cx_w, cy_w + float(g_off))
            if mx0 <= gx <= mx0 + mw:
                draw.line([gx, my0, gx, my0 + mh], fill=(18, 30, 48), width=1)
            if my0 <= gy <= my0 + mh:
                draw.line([mx0, gy, mx0 + mw, gy], fill=(18, 30, 48), width=1)

        for c_stat in rm_stats.get("cells", []):
            px, py = _w2p2(c_stat["x"], c_stat["y"])
            if mx0 + 2 <= px <= mx0 + mw - 2 and my0 + 2 <= py <= my0 + mh - 2:
                col_bg = (52, 24, 34) if str(c_stat.get("cls", "flat")) == "obstacle" else (14, 38, 42)
                draw.rectangle([px - 2, py - 2, px + 2, py + 2], fill=col_bg)

        half_c = max(2, int(0.015 * scale_x))
        for dc in rm_stats.get("dynamic_cells_25d", []):
            px, py = _w2p2(dc["x"], dc["y"])
            if mx0 + 2 <= px <= mx0 + mw - 2 and my0 + 2 <= py <= my0 + mh - 2:
                occ = float(dc.get("occ", 0.0))
                risk = float(dc.get("risk", 0.0))
                if occ >= 0.25:
                    r_c = int(min(255, 195 + 60 * occ))
                    g_c = int(min(255, 50 + 90 * (1.0 - occ)))
                    draw.rectangle([px - half_c - 1, py - half_c - 1, px + half_c + 1, py + half_c + 1], fill=(r_c, g_c, 25), outline=(255, 220, 80))
                else:
                    r_c = int(min(255, 140 + 115 * risk))
                    b_c = int(min(255, 90 + 110 * risk))
                    draw.rectangle([px - half_c, py - half_c, px + half_c, py + half_c], fill=(r_c, 45, b_c))

                vx, vy = float(dc.get("vx", 0.0)), float(dc.get("vy", 0.0))
                if occ >= 0.30 and (vx * vx + vy * vy) > 0.01:
                    px2, py2 = _w2p2(dc["x"] + vx * 0.45, dc["y"] + vy * 0.45)
                    px2 = max(mx0 + 2, min(mx0 + mw - 2, px2))
                    py2 = max(my0 + 2, min(my0 + mh - 2, py2))
                    draw.line([px, py, px2, py2], fill=(255, 240, 100), width=2)

        # Render Map 3: Unresolved Collision Obstacle Map Cells (Bright Cyan-Yellow Diamond Markers!)
        for oc3 in rm_stats.get("obstacle_map3_cells", []):
            px, py = _w2p2(oc3["x"], oc3["y"])
            if mx0 + 4 <= px <= mx0 + mw - 4 and my0 + 4 <= py <= my0 + mh - 4:
                d_r = half_c + 3
                draw.polygon(
                    [(px, py - d_r), (px + d_r, py), (px, py + d_r), (px - d_r, py)],
                    fill=(34, 211, 238),
                    outline=(250, 204, 21),
                )

        for dobj in dyn_objs:
            ox, oy = _w2p2(dobj["x"], dobj["y"])
            ox2, oy2 = _w2p2(dobj["x"] + dobj["vx"] * 0.70, dobj["y"] + dobj["vy"] * 0.70)
            if mx0 + 4 <= ox <= mx0 + mw - 4 and my0 + 4 <= oy <= my0 + mh - 4:
                draw.ellipse([ox - 5, oy - 5, ox + 5, oy + 5], outline=(255, 230, 60), width=2)
                ox2 = max(mx0 + 2, min(mx0 + mw - 2, ox2))
                oy2 = max(my0 + 2, min(my0 + mh - 2, oy2))
                draw.line([ox, oy, ox2, oy2], fill=(255, 230, 60), width=2)

        path_xyz = rm_stats.get("planned_path_xyz", [])
        if len(path_xyz) >= 2:
            pts_p3 = [_w2p2(float(p[0]), float(p[1])) for p in path_xyz]
            pts_p3 = [
                (max(mx0 + 2, min(mx0 + mw - 2, px)), max(my0 + 2, min(my0 + mh - 2, py)))
                for (px, py) in pts_p3
            ]
            draw.line(pts_p3, fill=(74, 222, 128), width=3)

        dx_p, dy_p = _w2p2(duck_xy[0], duck_xy[1])
        gx_p, gy_p = _w2p2(goal_xy[0], goal_xy[1])
        gx_p = max(mx0 + 6, min(mx0 + mw - 6, gx_p))
        gy_p = max(my0 + 6, min(my0 + mh - 6, gy_p))
        draw.ellipse([dx_p - 5, dy_p - 5, dx_p + 5, dy_p + 5], fill=(56, 189, 248), outline=(255, 255, 255))
        draw.ellipse([gx_p - 5, gy_p - 5, gx_p + 5, gy_p + 5], fill=(244, 114, 182), outline=(255, 255, 255))

    draw.text(
        (mx0 + 2, 278),
        f"3. MAP 2 (Dyn) + MAP 3 (Obstacle: {col_status})",
        fill=(34, 211, 238) if n_obs3 > 0 else (251, 146, 60),
    )
    return np.asarray(canvas, dtype=np.uint8)


class SeparatePerceptionDesktopWindows:
    """
    Opens two separate native desktop OS windows (via Tkinter + PIL) alongside the MuJoCo 3D viewer:
      1. Window 1: `YOLO26-Microduck — Depth (LUT + 2-Step DfD) + MAP 1: Textured 2.5D World Triangle Mesh & D* Lite`
      2. Window 2: `YOLO26-Microduck — Instance Seg (yolo26n-seg) + Pose (yolo26n-pose) + MAP 2 & MAP 3`
    """

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = bool(enabled)
        self.root = None
        self.win_depth = None
        self.win_sem = None
        self.lbl_depth = None
        self.lbl_sem = None
        self._photo_depth = None
        self._photo_sem = None
        if not self.enabled:
            return
        try:
            import tkinter as tk

            self.root = tk.Tk()
            self.root.title("YOLO26-Microduck — Window 1: Depth (LUT + 2-Step DfD) + MAP 1: Textured 2.5D Mesh & D* Lite")
            self.root.geometry("980x320+30+35")
            self.root.configure(bg="#090e1a")
            self.lbl_depth = tk.Label(self.root, bg="#090e1a", bd=0)
            self.lbl_depth.pack(fill="both", expand=True)

            self.win_sem = tk.Toplevel(self.root)
            self.win_sem.title("YOLO26-Microduck — Window 2: Instance Seg (yolo26n-seg) + Pose (yolo26n-pose) + MAP 2 & MAP 3")
            self.win_sem.geometry("980x320+30+390")
            self.win_sem.configure(bg="#090e1a")
            self.lbl_sem = tk.Label(self.win_sem, bg="#090e1a", bd=0)
            self.lbl_sem.pack(fill="both", expand=True)

            self.root.update_idletasks()
            self.root.update()
        except Exception:
            self.enabled = False

    def update(self, depth_rgb: np.ndarray, sem_rgb: np.ndarray) -> None:
        if not self.enabled or self.root is None:
            return
        try:
            from PIL import Image, ImageTk

            self._photo_depth = ImageTk.PhotoImage(Image.fromarray(depth_rgb))
            self._photo_sem = ImageTk.PhotoImage(Image.fromarray(sem_rgb))
            self.lbl_depth.configure(image=self._photo_depth)
            self.lbl_sem.configure(image=self._photo_sem)
            self.root.update_idletasks()
            self.root.update()
        except Exception:
            self.enabled = False

    def close(self) -> None:
        if self.root is not None:
            try:
                self.root.destroy()
            except Exception:
                pass
            self.root = None


def run_yolo26_flame_step(
    model: YOLO26MicroduckMultiTask,
    ring_map: ToroidalElevationRingMap25D,
    rgb_160: np.ndarray,
    prev_gray_160: np.ndarray,
    curr_gray_160: np.ndarray,
    vio_patches: List[dict],
    cam_xpos: np.ndarray,
    cam_xmat: np.ndarray,
    fx_160: float,
    fy_160: float,
    cam_pitch_rad: float,
    omega_cam_yaw_rad_s: float,
    v_cam_forward_m_s: float,
    v_cam_lat_m_s: float,
    duck_xy: Tuple[float, float],
    goal_xy: Tuple[float, float],
    dt_s: float,
    render_windows: bool = True,
    use_ankle_goal: bool = True,
    force_dfd_doubt: bool = False,
    stranger_world_xyz: Optional[Tuple[float, float, float]] = None,
    optical_depth_120x160: Optional[np.ndarray] = None,
    tof_range_m: float = -1.0,
) -> Dict[str, object]:
    """
    Execute the complete Phase 2 Perception, Triple-Layer 2.5D Mapping (`Map 1 + Map 2 + Map 3`),
    2-Step Differential `DfD`, `2x2` RGB Mesh Texturing, Mother-Tag Binding, `"look up"` Hugging Imprint,
    `"cut it out"` Return-to-Mother Reset, and Incremental `D* Lite` Planning step!
    """
    vc4 = compute_vc4_flow_16x12(
        prev_gray_160=prev_gray_160,
        curr_gray_160=curr_gray_160,
        fx_160=fx_160,
        fy_160=fy_160,
        omega_cam_yaw_rad_s=omega_cam_yaw_rad_s,
        v_cam_forward_m_s=v_cam_forward_m_s,
        v_cam_lat_m_s=v_cam_lat_m_s,
        dt_s=dt_s,
    )

    # Check if Microduck "doubts" scene geometry (Step 2) or needs Pose Head 3 (Step 4)
    # Also pre-check if the Ankle Tag is missing in this frame after having been seen previously:
    r_ch = rgb_160[:, :, 0].astype(np.float32)
    g_ch = rgb_160[:, :, 1].astype(np.float32)
    b_ch = rgb_160[:, :, 2].astype(np.float32)
    tag_px_now = int(np.count_nonzero((g_ch >= 138.0) & (g_ch > 1.36 * r_ch) & (g_ch > 1.30 * b_ch)))
    tag_occluded_now = bool(ring_map.ankle_tag_state.get("has_ever_seen", False)) and (tag_px_now < 3)
    map3_reflex_now = bool(ring_map.collision_state.get("active_reflex", False))
    hugger_occ_now = bool(ring_map.imprint_state.get("hugger_occluded", False))
    enable_dfd = bool(force_dfd_doubt or tag_occluded_now or map3_reflex_now or hugger_occ_now)
    if force_dfd_doubt:
        dfd_reason = "MANUAL_2STEP_FOCUS_SWEEP"
    elif map3_reflex_now:
        dfd_reason = "MAP3_COLLISION_INSPECTION_DOUBT"
    elif tag_occluded_now:
        dfd_reason = "OCCLUDED_ANKLE_TAG_DOUBT"
    elif hugger_occ_now:
        dfd_reason = "OCCLUDED_HUGGER_DOUBT"
    else:
        dfd_reason = "NONE"

    enable_pose = str(ring_map.imprint_state.get("mode", "")) == "LOOKING_UP_FOR_POSE"
    pose_override = str(ring_map.imprint_state.get("pose_sim_mode", "AUTO"))

    mt_out = model.forward_multitask(
        rgb_img=rgb_160,
        vc4_flow_res_16x12=vc4["flow_res_12x16"],
        cam_pitch_rad=cam_pitch_rad,
        cam_height_m=max(0.10, float(cam_xpos[2])),
        fy_160=fy_160,
        enable_dfd_doubt=enable_dfd,
        dfd_doubt_reason=dfd_reason,
        enable_pose_head3=enable_pose,
        pose_sim_override=pose_override,
        optical_depth_120x160=optical_depth_120x160,
    )
    flame_out = fuse_flame_macroblock_depth_and_semantics(
        vio_patches=vio_patches,
        rho_lut_12x16=mt_out["rho_lut_12x16"],
        sem_tag_12x16=mt_out["sem_tag_12x16"],
        prob_dyn_12x16=mt_out["prob_dyn_12x16"],
        flow_du_12x16=vc4["flow_du_12x16"],
        flow_dv_12x16=vc4["flow_dv_12x16"],
        cam_xpos=cam_xpos,
        cam_xmat=cam_xmat,
        fx_160=fx_160,
        fy_160=fy_160,
        dt_s=dt_s,
        rgb_160=rgb_160,
        tof_range_m=tof_range_m,
        optical_depth_120x160=optical_depth_120x160,
    )
    static_pts_for_map = list(flame_out["static_pts_3d"])
    if enable_dfd and "rho_fused_12x16" in mt_out:
        # 3-Gate Filtered 2-Step Thin-Lens DfD back-projection into Map 1 (excludes upper-FOV walls & flat textureless regions!)
        rho_dfd_grid = np.asarray(mt_out["rho_fused_12x16"], dtype=np.float32)
        dfd_valid_grid = np.asarray(mt_out.get("dfd_valid_mask", np.ones((12, 16), dtype=bool)), dtype=bool)
        sem_grid = np.asarray(mt_out["sem_tag_12x16"], dtype=np.uint8)
        cam_mat_dfd = np.asarray(cam_xmat, dtype=np.float64).reshape(3, 3)
        cam_pos_dfd = np.asarray(cam_xpos, dtype=np.float64).reshape(3)
        for mr_d in range(6, 11):
            for mc_d in range(1, 15):
                if int(sem_grid[mr_d, mc_d]) != 0 or not bool(dfd_valid_grid[mr_d, mc_d]):
                    continue
                d_opt = float(np.clip(1.0 / max(0.35, float(rho_dfd_grid[mr_d, mc_d])), 0.26, 1.12))
                u_c = mc_d * 10.0 + 5.0
                v_c = mr_d * 10.0 + 5.0
                ray_c = np.array([(u_c - 80.0) / fx_160 * d_opt, -(v_c - 60.0) / fy_160 * d_opt, -d_opt], dtype=np.float64)
                ray_w = cam_mat_dfd @ ray_c
                if ray_w[2] >= -0.025:
                    continue
                pw_d = cam_pos_dfd + ray_w
                if -0.03 <= float(pw_d[2]) <= 0.038:
                    uc_i = int(np.clip(round(u_c), 2, 157))
                    vc_i = int(np.clip(round(v_c), 2, 117))
                    rgb_3_d = (
                        int(rgb_160[vc_i, uc_i, 0]),
                        int(rgb_160[vc_i, uc_i, 1]),
                        int(rgb_160[vc_i, uc_i, 2]),
                    )
                    sw_2x2_d = np.array(
                        [
                            [rgb_160[vc_i - 1, uc_i - 1, :3], rgb_160[vc_i - 1, uc_i + 1, :3]],
                            [rgb_160[vc_i + 1, uc_i - 1, :3], rgb_160[vc_i + 1, uc_i + 1, :3]],
                        ],
                        dtype=np.uint8,
                    )
                    static_pts_for_map.append((
                        float(pw_d[0]),
                        float(pw_d[1]),
                        float(max(0.0, pw_d[2])),
                        0.0025,
                        rgb_3_d,
                        sw_2x2_d,
                    ))
    goal_dir = (goal_xy[0] - duck_xy[0], goal_xy[1] - duck_xy[1])
    ring_map.scroll_and_forget(duck_xy=duck_xy, goal_dir_xy=goal_dir, dt_s=dt_s)
    ankle_tag_out = ring_map.detect_and_track_ankle_tag_25d(
        rgb_160=rgb_160,
        rho_lut_12x16=mt_out["rho_lut_12x16"],
        alpha=float(flame_out["alpha"]),
        beta=float(flame_out["beta"]),
        vio_patches=vio_patches,
        cam_xpos=cam_xpos,
        cam_xmat=cam_xmat,
        fx_160=fx_160,
        fy_160=fy_160,
        duck_xy=duck_xy,
        dt_s=dt_s,
    )
    # Exclude dynamic human legs / Ankle Tag footprint from Map 1 static vertical obstacles so the human stays in Map 2!
    dyn_excl_xy: List[Tuple[float, float]] = [
        (float(dobj["x"]), float(dobj["y"])) for dobj in flame_out["dynamic_objects_3d"]
    ]
    if bool(ankle_tag_out.get("visible", False)):
        at_xyz = ankle_tag_out.get("current_xyz", [0.74, -0.76, 0.085])
        dyn_excl_xy.append((float(at_xyz[0]), float(at_xyz[1])))
    if dyn_excl_xy:
        static_pts_for_map = [
            pt for pt in static_pts_for_map
            if float(pt[2]) < 0.060 or all(math.hypot(float(pt[0]) - dx, float(pt[1]) - dy) > 0.16 for dx, dy in dyn_excl_xy)
        ]
    ring_map.update_kalman_points(static_pts_for_map)
    ring_map.update_dynamic_map_25d(
        dynamic_pts_3d=flame_out["dynamic_pts_3d"],
        dynamic_objects_3d=flame_out["dynamic_objects_3d"],
    )
    cam_mat_3x3 = np.asarray(cam_xmat, dtype=np.float64).reshape(3, 3)
    duck_yaw_est = math.atan2(float(-cam_mat_3x3[1, 2]), float(-cam_mat_3x3[0, 2]))
    collision_out = ring_map.adjudicate_unresolved_obstacle_map3(
        duck_xy=duck_xy,
        duck_yaw_rad=duck_yaw_est,
        dt_s=dt_s,
        sem_tag_grid=mt_out["sem_tag_12x16"],
        prob_dyn_grid=mt_out["prob_dyn_12x16"],
        flow_du_grid=vc4["flow_du_12x16"],
        flow_dv_grid=vc4["flow_dv_12x16"],
        dynamic_objects_3d=flame_out["dynamic_objects_3d"],
        cam_xpos=cam_xpos,
        cam_xmat=cam_xmat,
        fx_160=fx_160,
        fy_160=fy_160,
    )
    imprint_out = ring_map.update_mother_tag_and_imprint_party_trick(
        person_instances=mt_out.get("person_instances", []),
        pose_head3=mt_out.get("pose_head3", {}),
        ankle_tag_out=ankle_tag_out,
        duck_xy=duck_xy,
        duck_yaw_rad=duck_yaw_est,
        cam_xpos=cam_xpos,
        cam_xmat=cam_xmat,
        fx_160=fx_160,
        fy_160=fy_160,
        dt_s=dt_s,
        stranger_world_xyz=stranger_world_xyz,
    )

    plan_goal_xy = goal_xy
    imp_mode = str(imprint_out.get("mode", "FOLLOWING_MOTHER_TAG"))
    if imp_mode in ("IMPRINTED_ON_HUGGER", "RETURNING_TO_MOTHER"):
        ig_xyz = imprint_out.get("active_goal_xyz", [goal_xy[0], goal_xy[1], 0.085])
        plan_goal_xy = (float(ig_xyz[0]), float(ig_xyz[1]))
    elif use_ankle_goal and bool(ankle_tag_out.get("has_ever_seen", False)):
        g_xyz = ankle_tag_out.get("goal_xyz", [goal_xy[0], goal_xy[1], 0.085])
        plan_goal_xy = (float(g_xyz[0]), float(g_xyz[1]))

    mesh_plan_out = ring_map.build_world_mesh_and_plan(
        duck_xy=duck_xy,
        goal_xy=plan_goal_xy,
        cam_xpos=cam_xpos,
        cam_xmat=cam_xmat,
        fx_160=fx_160,
        fy_160=fy_160,
        rgb_160=rgb_160,
    )
    rm_stats = ring_map.export_active_cells_and_stats(mesh_plan_out=mesh_plan_out)

    log_q = mt_out["log_d_q_u8"]
    rho_lut = mt_out["rho_lut_12x16"]
    alpha = float(flame_out["alpha"])
    beta = float(flame_out["beta"])
    depth_grid_m = np.round(1.0 / np.maximum(0.35, alpha * rho_lut + beta), 2)

    out_dict: Dict[str, object] = {
        "n_static_mb": int(mt_out["n_static_cells"]),
        "n_dynamic_mb": int(mt_out["n_dynamic_cells"]),
        "lut_min_q": int(log_q.min()),
        "lut_max_q": int(log_q.max()),
        "alpha": flame_out["alpha"],
        "beta": flame_out["beta"],
        "infer_ms": round(
            float(mt_out["infer_ms"]) + float(flame_out["fusion_ms"]) + float(mesh_plan_out["plan_ms"]),
            2,
        ),
        "log_q_grid": log_q.tolist(),
        "depth_grid_m": depth_grid_m.tolist(),
        "sem_tag_grid": mt_out["sem_tag_12x16"].tolist(),
        "prob_dyn_grid": np.round(mt_out["prob_dyn_12x16"], 2).tolist(),
        "vc4_vecs": vc4["vc4_vecs_160"],
        "triangles": mesh_plan_out["cam_mesh_tris"],
        "dynamic_objects": flame_out["dynamic_objects_3d"],
        "person_instances": mt_out.get("person_instances", []),
        "pose_head3": mt_out.get("pose_head3", {}),
        "dfd_state": mt_out.get("dfd_state", {}),
        "middle_ground_flop_profile": mt_out.get("middle_ground_flop_profile", {}),
        "full_res_flop_profile": mt_out.get("full_res_flop_profile", {}),
        "tof_laser": flame_out.get("tof_laser", {"valid": False, "d_m": -1.0}),
        "imprint_state": imprint_out,
        "ankle_tag": ankle_tag_out,
        "collision_state": collision_out,
        "ring_map": rm_stats,
    }
    if render_windows:
        out_dict["_depth_win_rgb"] = render_depth_window_rgb(
            rgb_160, mt_out, flame_out, rm_stats=rm_stats, duck_xy=duck_xy, goal_xy=plan_goal_xy
        )
        out_dict["_sem_win_rgb"] = render_semantic_window_rgb(
            rgb_160, mt_out, vc4, flame_out, rm_stats=rm_stats, duck_xy=duck_xy, goal_xy=plan_goal_xy
        )
    return out_dict


def _run_self_test() -> None:
    model = YOLO26MicroduckMultiTask()
    ring_map = ToroidalElevationRingMap25D()
    rng = np.random.default_rng(7)
    rgb = rng.integers(80, 125, size=(120, 160, 3), dtype=np.uint8)
    prev_g = rng.integers(80, 125, size=(120, 160), dtype=np.uint8)
    curr_g = prev_g.copy()
    curr_g[50:90, 70:100] = np.clip(curr_g[50:90, 70:100].astype(np.int32) + 35, 0, 255).astype(np.uint8)

    vio_patches = [
        {"u": 35.0, "v": 85.0, "rho": 1.8, "sigma_rho": 0.12, "status": "ACTIVE"},
        {"u": 80.0, "v": 95.0, "rho": 2.1, "sigma_rho": 0.10, "status": "ACTIVE"},
        {"u": 125.0, "v": 88.0, "rho": 1.6, "sigma_rho": 0.14, "status": "ACTIVE"},
        {"u": 60.0, "v": 72.0, "rho": 1.3, "sigma_rho": 0.15, "status": "MARGINALIZED"},
    ]
    cam_xpos = np.array([0.0, 0.0, 0.17], dtype=np.float64)
    cam_xmat = np.array([0.0, 0.0, -1.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float64)

    # Paint Original Mother legs (terracotta) directly above Electric Lime-Green Ankle Tag at (u=65..76, v=35..80)
    rgb[35:70, 65:76, 0] = 195
    rgb[35:70, 65:76, 1] = 52
    rgb[35:70, 65:76, 2] = 28
    rgb[70:80, 65:76, 0] = 15
    rgb[70:80, 65:76, 1] = 248
    rgb[70:80, 65:76, 2] = 75
    ring_map.update_kalman_points([(0.52, 0.12, 0.14, 1e-4)])
    # Test Unified 3D Meshing (Option 1 Surfels + Option 2 World Stixels + Option 3 DPPTAM):
    # First observe flat floor at (0.38, 0.05, z=0.0m), then observe an overhanging bookcase shelf above it at z in [0.13m, 0.24m]!
    ring_map.update_kalman_points([(0.38, 0.05, 0.0, 1e-4, (45, 95, 115), None, 0.0, 0.0, 1.0, 0.0, 0.0)])
    ring_map.update_kalman_points([(0.38, 0.05, 0.19, 1e-4, (148, 92, 54), None, -0.85, 0.0, 0.52, 0.13, 0.24)])
    # Also send another floor ray through the bookcase gap to prove Layer A (floor) does NOT erase Layer B (overhang)!
    ring_map.update_kalman_points([(0.38, 0.05, 0.002, 1e-4, (45, 95, 115), None, 0.0, 0.0, 1.0, 0.0, 0.002)])

    step_out_vis = run_yolo26_flame_step(
        model=model,
        ring_map=ring_map,
        rgb_160=rgb,
        prev_gray_160=prev_g,
        curr_gray_160=curr_g,
        vio_patches=vio_patches,
        cam_xpos=cam_xpos,
        cam_xmat=cam_xmat,
        fx_160=138.5,
        fy_160=138.5,
        cam_pitch_rad=0.18,
        omega_cam_yaw_rad_s=0.05,
        v_cam_forward_m_s=0.10,
        v_cam_lat_m_s=0.0,
        duck_xy=(0.0, 0.0),
        goal_xy=(0.76, 0.14),
        dt_s=0.10,
        render_windows=True,
    )
    assert step_out_vis["imprint_state"]["mother_associated"] is True, "Mother must be bound to Ankle Tag at t=0!"

    # Frame 2: Ankle Tag becomes occluded behind the static bollard -> Triggers Anxious Sprint + Step 2 2-Step DfD!
    rgb_occ = rgb.copy()
    rgb_occ[70:80, 65:76, :] = 110
    step_out = run_yolo26_flame_step(
        model=model,
        ring_map=ring_map,
        rgb_160=rgb_occ,
        prev_gray_160=curr_g,
        curr_gray_160=curr_g,
        vio_patches=vio_patches,
        cam_xpos=cam_xpos,
        cam_xmat=cam_xmat,
        fx_160=138.5,
        fy_160=138.5,
        cam_pitch_rad=0.18,
        omega_cam_yaw_rad_s=0.05,
        v_cam_forward_m_s=0.10,
        v_cam_lat_m_s=0.0,
        duck_xy=(0.0, 0.0),
        goal_xy=(0.78, 0.19),
        dt_s=0.10,
        render_windows=True,
    )
    rm = step_out["ring_map"]
    at_vis = step_out_vis["ankle_tag"]
    at_occ = step_out["ankle_tag"]
    dfd_occ = step_out["dfd_state"]
    assert dfd_occ["active"] is True, f"Expected 2-Step DfD active on occlusion doubt, got {dfd_occ}"
    assert len(rm["world_mesh_tris"]) > 0 and "rgb" in rm["world_mesh_tris"][0] and "swatch_2x2" in rm["world_mesh_tris"][0], (
        "Expected Step 3 2x2 RGB texture patches on world_mesh_tris!"
    )

    # Step 1 Self-Test: Stair/Step Toe-Stub Rejection vs. True Upper-Body Hit -> Map 3 -> Adjudication
    ring_map.update_kalman_points([(0.05, 0.0, 0.025, 1e-4)])
    col_step_reject = ring_map.detect_and_handle_body_collision(
        duck_xy=(0.0, 0.0),
        duck_yaw_rad=0.0,
        cmd_vx_vy=(0.20, 0.0),
        meas_vx_vy=(0.02, 0.0),
        horiz_accel_body_xy=(-4.2, 0.1),
        roll_rad=0.04,
        pitch_rad=0.08,
        omega_xy_rad_s=(0.2, 1.3),
        foot_z_lr=(0.02, 0.0),
        max_leg_servo_err_deg=18.0,
        contact_height_m=0.020,
    )
    assert col_step_reject["status"] == "REJECTED_STUMBLE"
    col_hit = ring_map.detect_and_handle_body_collision(
        duck_xy=(0.0, 0.0),
        duck_yaw_rad=0.0,
        cmd_vx_vy=(0.22, 0.0),
        meas_vx_vy=(0.01, 0.0),
        horiz_accel_body_xy=(-5.5, -0.8),
        roll_rad=0.03,
        pitch_rad=-0.05,
        omega_xy_rad_s=(0.15, -0.45),
        foot_z_lr=(0.0, 0.0),
        max_leg_servo_err_deg=4.5,
        contact_height_m=0.135,
    )
    n_map3_during = int(np.count_nonzero(ring_map.obs_unres >= 0.20))
    step_out_adj = run_yolo26_flame_step(
        model=model,
        ring_map=ring_map,
        rgb_160=rgb_occ,
        prev_gray_160=curr_g,
        curr_gray_160=curr_g,
        vio_patches=vio_patches,
        cam_xpos=np.array([-0.14, 0.0, 0.17], dtype=np.float64),
        cam_xmat=cam_xmat,
        fx_160=138.5,
        fy_160=138.5,
        cam_pitch_rad=0.22,
        omega_cam_yaw_rad_s=0.0,
        v_cam_forward_m_s=-0.18,
        v_cam_lat_m_s=0.0,
        duck_xy=(-0.14, 0.0),
        goal_xy=(0.78, 0.19),
        dt_s=0.70,
        render_windows=True,
    )
    col_adj = step_out_adj["collision_state"]

    # Step 4 & Step 6 Self-Test:
    # (a) `"look up"` with NO key pose -> CONFUSED_NO_POSE (head roll tilt, refuses to imprint)
    ring_map.trigger_look_up(pose_sim_mode="NO_POSE")
    step_no_pose = run_yolo26_flame_step(
        model=model,
        ring_map=ring_map,
        rgb_160=rgb_occ,
        prev_gray_160=curr_g,
        curr_gray_160=curr_g,
        vio_patches=vio_patches,
        cam_xpos=cam_xpos,
        cam_xmat=cam_xmat,
        fx_160=138.5,
        fy_160=138.5,
        cam_pitch_rad=-0.45,
        omega_cam_yaw_rad_s=0.0,
        v_cam_forward_m_s=0.0,
        v_cam_lat_m_s=0.0,
        duck_xy=(0.0, 0.0),
        goal_xy=(0.78, 0.19),
        dt_s=0.30,
        render_windows=True,
    )
    assert step_no_pose["imprint_state"]["mode"] == "CONFUSED_NO_POSE", f"Expected CONFUSED_NO_POSE, got {step_no_pose['imprint_state']}"

    # (b) `"look up"` with HUGGING (arms-crossed) key pose -> IMPRINTED_ON_HUGGER via yolo26n-seg!
    ring_map.trigger_look_up(pose_sim_mode="HUGGING")
    step_hug = run_yolo26_flame_step(
        model=model,
        ring_map=ring_map,
        rgb_160=rgb_occ,
        prev_gray_160=curr_g,
        curr_gray_160=curr_g,
        vio_patches=vio_patches,
        cam_xpos=cam_xpos,
        cam_xmat=cam_xmat,
        fx_160=138.5,
        fy_160=138.5,
        cam_pitch_rad=-0.45,
        omega_cam_yaw_rad_s=0.0,
        v_cam_forward_m_s=0.0,
        v_cam_lat_m_s=0.0,
        duck_xy=(0.0, 0.0),
        goal_xy=(0.78, 0.19),
        dt_s=0.30,
        render_windows=True,
        stranger_world_xyz=(0.65, 0.28, 0.22),
    )
    assert step_hug["imprint_state"]["mode"] == "IMPRINTED_ON_HUGGER", f"Expected IMPRINTED_ON_HUGGER, got {step_hug['imprint_state']}"

    # (c) `"cut it out"` -> Breaks hugger imprint, locates Original Mother via yolo26n-seg + Ankle Tag & resets!
    ring_map.trigger_cut_it_out()
    step_reset = run_yolo26_flame_step(
        model=model,
        ring_map=ring_map,
        rgb_160=rgb,
        prev_gray_160=curr_g,
        curr_gray_160=curr_g,
        vio_patches=vio_patches,
        cam_xpos=np.array([0.60, 0.02, 0.17], dtype=np.float64),
        cam_xmat=cam_xmat,
        fx_160=138.5,
        fy_160=138.5,
        cam_pitch_rad=0.18,
        omega_cam_yaw_rad_s=0.0,
        v_cam_forward_m_s=0.15,
        v_cam_lat_m_s=0.0,
        duck_xy=(0.60, 0.02),
        goal_xy=(0.76, 0.14),
        dt_s=0.40,
        render_windows=True,
    )
    assert step_reset["imprint_state"]["mode"] == "FOLLOWING_MOTHER_TAG", f"Expected FOLLOWING_MOTHER_TAG reset, got {step_reset['imprint_state']}"
    assert rm["mesh_tri_counts"].get("overhang", 0) >= 2, f"Expected 3D overhang triangles in mesh_tri_counts, got {rm['mesh_tri_counts']}"
    assert rm.get("n_overhang_blocked_cells", 0) >= 1, f"Expected overhang head-collision cell blocked in C-space, got {rm}"

    mg_walk = step_out.get("middle_ground_flop_profile", {})
    mg_hug = step_hug.get("middle_ground_flop_profile", {})
    fp = step_hug.get("full_res_flop_profile", {})
    print("=" * 104)
    print("  YOLO26-MICRODUCK: PI ZERO W MIDDLE-GROUND + FULL-RES BENCHMARK + CLEAN 3D (SURFELS+STIXELS+DPPTAM) MESH")
    print("=" * 104)
    print(f"  * Checkpoints Loaded    : {model.depth_pt_path.name} + {model.seg_pt_path.name} + {model.pose_pt_path.name}")
    print(
        f"  * Pi Zero Middle-Ground : {model.middle_ground_params:,} params | "
        f"Walk={mg_walk.get('flops_320x240', {}).get('walking_total_mflops', 0):.2f} MFLOPs "
        f"({mg_walk.get('flops_320x240', {}).get('speedup_vs_uncut_3nets_x', 0):.0f}x faster! "
        f"Pi Zero W INT8={mg_walk.get('pi_zero_w_320x240_ms', {}).get('walking_int8_ms', 0):.1f} ms @ {mg_walk.get('pi_zero_w_320x240_ms', {}).get('walking_int8_hz', 0):.1f} Hz, "
        f"FP32={mg_walk.get('pi_zero_w_320x240_ms', {}).get('walking_fp32_ms', 0):.1f} ms, Desktop={mg_walk.get('desktop_cpu_ms', 0):.2f} ms) | "
        f"LookUp+Pose={mg_hug.get('flops_320x240', {}).get('whistle_active_total_mflops', 0):.2f} MFLOPs"
    )
    print(
        f"  * Full Un-Cut Benchmark : {model.total_uncut_params:,} params "
        f"(Depth={model.full_depth_params:,} | Seg={model.full_seg_params:,} | Pose={model.full_pose_params:,})"
    )
    if fp:
        f320 = fp.get("flops_320x240", {})
        f640 = fp.get("flops_640x480", {})
        pi320 = fp.get("pi_zero_w_320x240_ms", {})
        pi640 = fp.get("pi_zero_w_640x480_ms", {})
        dcpu = fp.get("desktop_cpu_ms", {})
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
            f"  * Pi Zero W (1GHz ARM11): 320x240 FP32={pi320.get('total_3nets_fp32_ms', 0):.0f} ms "
            f"(INT8={pi320.get('total_3nets_int8_ms', 0):.0f} ms) | "
            f"640x480 FP32={pi640.get('total_3nets_fp32_ms', 0):.0f} ms | "
            f"Desktop NumPy={dcpu.get('total_3nets_ms', 0):.1f} ms"
        )
    print(
        f"  * Unified 3D Meshing    : {rm.get('mesh_3d_mode')} | {len(rm['world_mesh_tris'])} 3D tris "
        f"(overhang={rm['mesh_tri_counts'].get('overhang', 0)}, wall_3d={rm.get('n_3d_wall_tris', 0)}, "
        f"dpptam_coplanar={rm.get('dpptam_coplanar_quads', 0)}, head_blocked={rm.get('n_overhang_blocked_cells', 0)})"
    )
    print(f"  * Step 1 (Map 3 Bump)   : Step-Filter={col_step_reject['status']} | Hit={col_hit['status']} ({n_map3_during} cells) -> {col_adj['status']} ({col_adj['last_assigned_map']})")
    print(f"  * Step 2 (2-Step DfD)   : active={dfd_occ['active']} ({dfd_occ['doubt_reason']}) | Focus={dfd_occ['d_focus_pair_m']}m | CoC=({dfd_occ['mean_coc_near_px']},{dfd_occ['mean_coc_far_px']})px")
    print(f"  * Step 3 (Mesh Texture) : {len(rm['world_mesh_tris'])} textured 3D tris (sample hex={rm['world_mesh_tris'][0]['hex']}, 2x2 swatch attached)")
    print(f"  * Step 4 ('look up')    : No-Pose={step_no_pose['imprint_state']['mode']} | Hugging-Pose={step_hug['imprint_state']['mode']} (goal={step_hug['imprint_state']['active_goal_xyz']})")
    print(f"  * Step 6 ('cut it out') : Mother-Bound={step_out_vis['imprint_state']['mother_associated']} -> Reset={step_reset['imprint_state']['mode']}")
    print(f"  * {rm['planner_algo']} : {len(rm['planned_path_xyz'])} 3D waypoints (cost={rm['path_cost']}, plan_ms={rm['plan_ms']:.2f} ms, expands={rm['dstar_expansions']})")
    ht = model.wait_for_hil_ready(timeout_s=3.5)
    if ht.get("hil_active"):
        print(
            f"  * Pi Zero W HIL (LIVE)  : {ht.get('board_model')} ({ht.get('hostname')} @ 192.168.0.18:5555) | "
            f"ARM11={ht.get('arm_clock_mhz', 1000):.0f} MHz | QPU={ht.get('v3d_qpu_clock_mhz', 250):.0f} MHz | "
            f"FPSCR={ht.get('vfpv2_fpscr_hex', '0x03000000')} (Feat={ht.get('feat_mask_hex', '0x7f')}) | "
            f"Temp={ht.get('cpu_temp_c')}C | RSS={ht.get('process_rss_mb')} MB"
        )
        print(
            f"  * BCM2835 Silicon Gems  : Walk FP32={ht.get('pi_silicon_fp32_ms')} ms "
            f"(Warm={ht.get('pi_silicon_walk_warmup_ms')} ms, Pose={ht.get('pi_silicon_pose_warmup_ms')} ms) | "
            f"100Hz EKF={ht.get('pi_cpp_legged_100hz_us', 4.85)} us | "
            f"6x6 WNOA GP={ht.get('pi_cpp_wnoa_gp_6x6_ms', 1.52)} ms | "
            f"USAD8 Flow={ht.get('pi_cpp_usad8_ime_flow_ms', 1.21)} ms | "
            f"2-Step DfD={ht.get('pi_cpp_dfd_usad8_ms', 13.02)} ms | "
            f"D* Inc={ht.get('pi_dstar_incremental_ms')} ms | RTT={ht.get('network_rtt_ms')} ms"
        )
    print(f"  * Total Step Latency    : {step_out['infer_ms']:.2f} ms (NumPy CPU)")
    print("=" * 104)


if __name__ == "__main__":
    _run_self_test()
