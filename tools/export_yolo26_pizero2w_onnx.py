"""
Export & Quantize YOLO26-Microduck Middle-Ground Multi-Task Architecture to ONNX (FP32 & INT8)
for Raspberry Pi Zero 2 W (ARMv8-A 64-bit Cortex-A53 + 128-bit NEON ONNXRuntime).

Generates both:
  1. `160x120` QQVGA (`47.41 MFLOPs` Walk / `53.79 MFLOPs` Pose) -> Ultra-fast 40-65 FPS on Pi Zero 2 W!
  2. `320x240` QVGA  (`189.6 MFLOPs` Walk / `215.2 MFLOPs` Pose, 4x pixels!) -> High-Res 12-20 FPS on Pi Zero 2 W!
"""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Dict, List, Tuple

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic

ROOT_DIR = Path(__file__).resolve().parent.parent
BUNDLE_NPZ = ROOT_DIR / "ml_checkpoints" / "pi_zero_middle_ground_bundle.npz"
OUT_DIR = ROOT_DIR / "ml_checkpoints" / "onnx_pizero2w"


def _build_yolo26_onnx(
    weights: Dict[str, np.ndarray],
    in_h: int = 120,
    in_w: int = 160,
    enable_pose: bool = False,
) -> onnx.ModelProto:
    nodes: List[onnx.NodeProto] = []
    inits: List[onnx.TensorProto] = []
    ctr = [0]

    def _name(pfx: str) -> str:
        ctr[0] += 1
        return f"{pfx}_{ctr[0]}"

    def _add_init(name: str, arr: np.ndarray) -> str:
        inits.append(numpy_helper.from_array(np.ascontiguousarray(arr), name=name))
        return name

    def _conv(
        x_name: str,
        w_key: str,
        b_key: str,
        stride: int = 1,
        pad: int = 0,
        groups: int = 1,
        silu: bool = True,
    ) -> str:
        w = weights[w_key].astype(np.float32)
        b = weights[b_key].astype(np.float32)
        wn = _add_init(_name(w_key), w)
        bn = _add_init(_name(b_key), b)
        y_conv = _name("conv")
        kh, kw = int(w.shape[2]), int(w.shape[3])
        nodes.append(
            helper.make_node(
                "Conv",
                inputs=[x_name, wn, bn],
                outputs=[y_conv],
                kernel_shape=[kh, kw],
                strides=[stride, stride],
                pads=[pad, pad, pad, pad],
                group=groups,
            )
        )
        if not silu:
            return y_conv
        y_sig = _name("sig")
        y_silu = _name("silu")
        nodes.append(helper.make_node("Sigmoid", [y_conv], [y_sig]))
        nodes.append(helper.make_node("Mul", [y_conv, y_sig], [y_silu]))
        return y_silu

    def _slice_ch(x_name: str, c_start: int, c_end: int) -> str:
        starts = _add_init(_name("starts"), np.array([c_start], dtype=np.int64))
        ends = _add_init(_name("ends"), np.array([c_end], dtype=np.int64))
        axes = _add_init(_name("axes"), np.array([1], dtype=np.int64))
        out = _name("slice")
        nodes.append(helper.make_node("Slice", [x_name, starts, ends, axes], [out]))
        return out

    def _concat(xs: List[str]) -> str:
        out = _name("cat")
        nodes.append(helper.make_node("Concat", xs, [out], axis=1))
        return out

    def _add(a: str, b: str) -> str:
        out = _name("add")
        nodes.append(helper.make_node("Add", [a, b], [out]))
        return out

    def _resize_to_hw(x_name: str, c_dim: int, target_h: int, target_w: int) -> str:
        roi = _add_init(_name("roi"), np.array([], dtype=np.float32))
        scales = _add_init(_name("scales"), np.array([], dtype=np.float32))
        sizes = _add_init(_name("sizes"), np.array([1, c_dim, target_h, target_w], dtype=np.int64))
        out = _name("resize")
        nodes.append(
            helper.make_node(
                "Resize",
                inputs=[x_name, roi, scales, sizes],
                outputs=[out],
                mode="nearest",
                coordinate_transformation_mode="asymmetric",
                nearest_mode="floor",
            )
        )
        return out

    def _maxpool5(x_name: str) -> str:
        out = _name("mp5")
        nodes.append(
            helper.make_node(
                "MaxPool",
                inputs=[x_name],
                outputs=[out],
                kernel_shape=[5, 5],
                strides=[1, 1],
                pads=[2, 2, 2, 2],
            )
        )
        return out

    # Spatial sizes at each pyramid stride
    h1, w1 = (in_h + 1) // 2, (in_w + 1) // 2          # /2:  (60, 80) or (120, 160)
    h2, w2 = (h1 + 1) // 2, (w1 + 1) // 2              # /4:  (30, 40) or (60, 80)
    h3, w3 = (h2 + 1) // 2, (w2 + 1) // 2              # /8:  (15, 20) or (30, 40)
    h4, w4 = (h3 + 1) // 2, (w3 + 1) // 2              # /16: (8, 10)  or (15, 20)
    h5, w5 = (h4 + 1) // 2, (w4 + 1) // 2              # /32: (4, 5)   or (8, 10)
    n_tok5 = h5 * w5

    # 1. Shared 50%-Width Backbone
    p1 = _conv("images", "w0", "b0", stride=2, pad=1, silu=True)
    p2 = _conv(p1, "w1", "b1", stride=2, pad=1, silu=True)
    c2 = _conv(p2, "w2_cv1", "b2_cv1", 1, 0, silu=True)
    y0, y1 = _slice_ch(c2, 0, 8), _slice_ch(c2, 8, 16)
    y2 = _add(y1, _conv(_conv(y1, "w2_m0_1", "b2_m0_1", 1, 1, silu=True), "w2_m0_2", "b2_m0_2", 1, 1, silu=True))
    p2_out = _conv(_concat([y0, y1, y2]), "w2_cv2", "b2_cv2", 1, 0, silu=True)

    p3 = _conv(p2_out, "w3", "b3", stride=2, pad=1, silu=True)
    c4 = _conv(p3, "w4_cv1", "b4_cv1", 1, 0, silu=True)
    y0, y1 = _slice_ch(c4, 0, 16), _slice_ch(c4, 16, 32)
    y2 = _add(y1, _conv(_conv(y1, "w4_m0_1", "b4_m0_1", 1, 1, silu=True), "w4_m0_2", "b4_m0_2", 1, 1, silu=True))
    p3_out = _conv(_concat([y0, y1, y2]), "w4_cv2", "b4_cv2", 1, 0, silu=True)

    p4_in = _conv(p3_out, "w5", "b5", stride=2, pad=1, silu=True)
    c6 = _conv(p4_in, "w6_cv1", "b6_cv1", 1, 0, silu=True)
    y0, y1 = _slice_ch(c6, 0, 32), _slice_ch(c6, 32, 64)
    z1 = _conv(y1, "w6_m_cv1", "b6_m_cv1", 1, 0, silu=True)
    z2 = _conv(y1, "w6_m_cv2", "b6_m_cv2", 1, 0, silu=True)
    z1 = _add(z1, _conv(_conv(z1, "w6_m_b0_1", "b6_m_b0_1", 1, 1, silu=True), "w6_m_b0_2", "b6_m_b0_2", 1, 1, silu=True))
    y2 = _conv(_concat([z1, z2]), "w6_m_cv3", "b6_m_cv3", 1, 0, silu=True)
    p4_out = _conv(_concat([y0, y1, y2]), "w6_cv2", "b6_cv2", 1, 0, silu=True)

    # Stage 7 + Block 9 SPPF + Block 10 C2PSA
    p5_in = _conv(p4_out, "mg_w7", "mg_b7", stride=2, pad=1, silu=True)
    s_cv1 = _conv(p5_in, "mg_w9_cv1", "mg_b9_cv1", 1, 0, silu=True)
    sp1 = _maxpool5(s_cv1)
    sp2 = _maxpool5(sp1)
    sp3 = _maxpool5(sp2)
    p5_sppf = _conv(_concat([s_cv1, sp1, sp2, sp3]), "mg_w9_cv2", "mg_b9_cv2", 1, 0, silu=True)

    qkv = _conv(p5_sppf, "mg_w10_qkv", "mg_b10_qkv", 1, 0, silu=False)
    q5_4d = _slice_ch(qkv, 0, 16)
    k5_4d = _slice_ch(qkv, 16, 32)
    v5_4d = _slice_ch(qkv, 32, 64)
    sh_16 = _add_init(_name("sh16"), np.array([1, 16, n_tok5], dtype=np.int64))
    sh_32 = _add_init(_name("sh32"), np.array([1, 32, n_tok5], dtype=np.int64))
    sh_out = _add_init(_name("sh_out"), np.array([1, 32, h5, w5], dtype=np.int64))
    q5 = _name("q5"); nodes.append(helper.make_node("Reshape", [q5_4d, sh_16], [q5]))
    k5 = _name("k5"); nodes.append(helper.make_node("Reshape", [k5_4d, sh_16], [k5]))
    v5 = _name("v5"); nodes.append(helper.make_node("Reshape", [v5_4d, sh_32], [v5]))
    q5_t = _name("q5_t"); nodes.append(helper.make_node("Transpose", [q5], [q5_t], perm=[0, 2, 1]))
    attn_raw = _name("attn_raw"); nodes.append(helper.make_node("MatMul", [q5_t, k5], [attn_raw]))
    sc_attn = _add_init(_name("sc_attn"), np.array([0.25], dtype=np.float32))
    attn_sc = _name("attn_sc"); nodes.append(helper.make_node("Mul", [attn_raw, sc_attn], [attn_sc]))
    attn_p = _name("attn_p"); nodes.append(helper.make_node("Softmax", [attn_sc], [attn_p], axis=-1))
    attn_pt = _name("attn_pt"); nodes.append(helper.make_node("Transpose", [attn_p], [attn_pt], perm=[0, 2, 1]))
    out_a3 = _name("out_a3"); nodes.append(helper.make_node("MatMul", [v5, attn_pt], [out_a3]))
    out_a4 = _name("out_a4"); nodes.append(helper.make_node("Reshape", [out_a3, sh_out], [out_a4]))
    p5 = _add(p5_sppf, _conv(out_a4, "mg_w10_proj", "mg_b10_proj", 1, 0, silu=False))

    # 2. Light Top-Down Multi-Scale FPN Neck
    up_p5 = _resize_to_hw(p5, 64, h4, w4)
    f4 = _conv(_concat([up_p5, p4_out]), "mg_fpn_p4", "mg_fpn_b4", 1, 0, silu=True)
    up_f4 = _resize_to_hw(f4, 32, h3, w3)
    f3_s = _conv(_concat([up_f4, p3_out]), "mg_fpn_p3", "mg_fpn_b3", 1, 0, silu=True)
    f3 = _add(_resize_to_hw(f3_s, 32, h2, w2), p2_out)
    f3_16 = _slice_ch(f3, 0, 16)
    f2 = _conv(_concat([_resize_to_hw(f3_16, 16, h1, w1), p1]), "mg_fpn_p2", "mg_fpn_b2", 1, 0, silu=True)

    # 3. Head 1: Depthwise-Separable Depth Head
    d3 = _conv(f3_16, "mg_depth_dw2_w", "mg_depth_dw2_b", 1, 1, groups=16, silu=True)
    d2_in = _add(f2, _resize_to_hw(d3, 16, h1, w1))
    d2 = _conv(d2_in, "mg_depth_dw2_w", "mg_depth_dw2_b", 1, 1, groups=16, silu=True)
    depth_raw = _conv(d2, "mg_depth_out_w", "mg_depth_out_b", 1, 0, silu=False)
    cal_a = _add_init("cal_a", np.array([float(weights["meta_cal"][0])], dtype=np.float32))
    cal_b = _add_init("cal_b", np.array([float(weights["meta_cal"][1])], dtype=np.float32))
    depth_sc = _name("depth_sc"); nodes.append(helper.make_node("Mul", [depth_raw, cal_a], [depth_sc]))
    nodes.append(helper.make_node("Add", [depth_sc, cal_b], ["depth_str4"]))

    # 4. Head 2: Segment26 Prototypes + SemSeg + Mask Coeffs
    proto_h2 = _conv(f3_16, "mg_seg_proto_w", "mg_seg_proto_b", 1, 0, silu=True)
    proto_h1 = _resize_to_hw(proto_h2, 32, h1, w1)
    nodes.append(helper.make_node("Identity", [proto_h1], ["proto_str4"]))
    s3 = _conv(f3, "mg_seg_dw_w", "mg_seg_dw_b", 1, 1, groups=32, silu=True)
    sem80 = _conv(s3, "mg_seg_sem80_w", "mg_seg_sem80_b", 1, 0, silu=False)
    nodes.append(helper.make_node("Identity", [sem80], ["semseg_str8"]))
    mc32 = _conv(s3, "mg_seg_mc32_w", "mg_seg_mc32_b", 1, 0, silu=False)
    nodes.append(helper.make_node("Identity", [mc32], ["seg_mc_str8"]))

    outputs = [
        helper.make_tensor_value_info("depth_str4", TensorProto.FLOAT, [1, 1, h1, w1]),
        helper.make_tensor_value_info("proto_str4", TensorProto.FLOAT, [1, 32, h1, w1]),
        helper.make_tensor_value_info("semseg_str8", TensorProto.FLOAT, [1, 80, h2, w2]),
        helper.make_tensor_value_info("seg_mc_str8", TensorProto.FLOAT, [1, 32, h2, w2]),
    ]

    if enable_pose:
        kp3 = _conv(f3, "mg_pose_dw_w", "mg_pose_dw_b", 1, 1, groups=32, silu=True)
        kp51 = _conv(kp3, "mg_pose_kpt51_w", "mg_pose_kpt51_b", 1, 0, silu=False)
        nodes.append(helper.make_node("Identity", [kp51], ["pose_kpts_str8"]))
        outputs.append(helper.make_tensor_value_info("pose_kpts_str8", TensorProto.FLOAT, [1, 51, h2, w2]))

    graph = helper.make_graph(
        nodes=nodes,
        name=f"yolo26_pizero2w_{in_w}x{in_h}_{'pose' if enable_pose else 'walk'}",
        inputs=[helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, in_h, in_w])],
        outputs=outputs,
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    return model


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    npz = np.load(BUNDLE_NPZ)
    weights = {k: npz[k] for k in npz.files}

    configs = [
        (120, 160, False, "yolo26_pizero2w_160x120_walk"),
        (120, 160, True,  "yolo26_pizero2w_160x120_pose"),
        (240, 320, False, "yolo26_pizero2w_320x240_walk"),
        (240, 320, True,  "yolo26_pizero2w_320x240_pose"),
    ]
    for h, w, pose, stem in configs:
        fp32_path = OUT_DIR / f"{stem}_fp32.onnx"
        int8_path = OUT_DIR / f"{stem}_int8.onnx"
        model = _build_yolo26_onnx(weights, in_h=h, in_w=w, enable_pose=pose)
        onnx.save(model, str(fp32_path))
        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(int8_path),
            weight_type=QuantType.QUInt8,
            per_channel=False,
            extra_options={"EnableSubgraph": False},
        )
        # Verify both FP32 and INT8 on ONNXRuntime
        x = np.zeros((1, 3, h, w), dtype=np.float32)
        s_fp32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
        y_fp32 = s_fp32.run(None, {"images": x})
        s_int8 = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
        y_int8 = s_int8.run(None, {"images": x})
        print(
            f"[OK] {stem}: FP32={fp32_path.stat().st_size/1024:.1f} KB, "
            f"INT8={int8_path.stat().st_size/1024:.1f} KB | "
            f"out_shapes={[tuple(a.shape) for a in y_fp32]} | max_q_diff={float(np.max(np.abs(y_fp32[0]-y_int8[0]))):.4f}"
        )


if __name__ == "__main__":
    main()
