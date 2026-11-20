/*
 * Microduck Fast-Loop Native C++17 Engine (Windows x64 DLL + Pi Zero 2 W ARMv8-A SO)
 * ====================================================================================
 * Replaces all per-frame / per-tick Python loops across:
 *   1. HIL Server ONNX pre/post packing (`md_hil_u8_to_f32_norm`, `md_hil_pack_ort_outputs`)
 *   2. Thin-Lens 2-Step DfD & VC4 Optical Flow (`md_render_thin_lens_focus_rgb`,
 *      `md_dfd_tenengrad_and_median_12x16`, `md_compute_vc4_flow_12x16`)
 *   3. YOLO26 Head 1/2 post-proc, Ankle-Tag scan & FLaME 3D Unprojection
 *      (`md_head12_postproc_120x160`, `md_scan_ankle_tag_120x160`, `md_fuse_flame_and_unproject`)
 *   4. True 3D Dense Surfel Mapping (HKUST-Aerial-Robotics/DenseSurfelMapping, Zero Triangles)
 *      & Transient C-Space Incremental D* Lite
 *      (`md_surfel_create/destroy/maintain_local/fuse_observations/deform_poses/
 *       stamp_dynamic/stamp_map3_bump/pop_map3_unres/query_local/splat_and_plan/get_plan_buffers/
 *       export_transient_cells/get_export_buffers`)
 *   5. GTSAM Sliding-Window SE(2)+Point2 Solver & 100Hz Legged Invariant EKF
 *      (`md_foot_fk_3d`, `md_legged_ekf_step`, `md_gtsam_optimize_sliding_window`)
 *   6. DM-VIO vs WNOA GP-SE(3) 6x6 Keyframe Solver & Patch Evaluator
 *      (`md_select_high_grad_patches_120x160`, `md_solve_dmvio_vs_gp_kf`, `md_eval_vio_patches_48`)
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <queue>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__aarch64__) || defined(__ARM_NEON)
  #include <arm_neon.h>
  #define MD_HAS_NEON 1
#else
  #define MD_HAS_NEON 0
#endif

#if defined(_WIN32)
  #define MD_API extern "C" __declspec(dllexport)
#else
  #define MD_API extern "C" __attribute__((visibility("default")))
#endif

namespace {

constexpr int kW = 160;
constexpr int kH = 120;
constexpr float kPiF = 3.14159265358979323846f;
constexpr double kPiD = 3.14159265358979323846;

inline float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

inline double clampd(double x, double lo, double hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

inline int clampi(int x, int lo, int hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

inline uint8_t float_to_u8(float x) {
    float c = clampf(std::round(x), 0.0f, 255.0f);
    return static_cast<uint8_t>(c);
}

inline double wrap_angle_d(double rad) {
    double x = std::fmod(rad + kPiD, 2.0 * kPiD);
    if (x < 0.0) x += 2.0 * kPiD;
    return x - kPiD;
}

inline int floor_div_m(float val, float res) {
    return static_cast<int>(std::floor(val / res));
}

// Generic N x N dense linear solver with partial pivoting (Gaussian elimination)
bool solve_linear_dense(int n, std::vector<double>& A, std::vector<double>& b, std::vector<double>& x) {
    x.assign(n, 0.0);
    for (int col = 0; col < n; ++col) {
        int piv = col;
        double max_v = std::fabs(A[col * n + col]);
        for (int r = col + 1; r < n; ++r) {
            double v = std::fabs(A[r * n + col]);
            if (v > max_v) {
                max_v = v;
                piv = r;
            }
        }
        if (max_v < 1e-14) return false;
        if (piv != col) {
            for (int c = col; c < n; ++c) {
                std::swap(A[col * n + c], A[piv * n + c]);
            }
            std::swap(b[col], b[piv]);
        }
        double inv_diag = 1.0 / A[col * n + col];
        for (int r = col + 1; r < n; ++r) {
            double factor = A[r * n + col] * inv_diag;
            if (factor == 0.0) continue;
            A[r * n + col] = 0.0;
            for (int c = col + 1; c < n; ++c) {
                A[r * n + c] -= factor * A[col * n + c];
            }
            b[r] -= factor * b[col];
        }
    }
    for (int r = n - 1; r >= 0; --r) {
        double s = b[r];
        for (int c = r + 1; c < n; ++c) {
            s -= A[r * n + c] * x[c];
        }
        x[r] = s / A[r * n + r];
    }
    return true;
}

// Sparse-skipping right-looking Cholesky (U^T U = H) solver for sliding-window GTSAM H matrix
bool solve_spd_ldlt(int n, const std::vector<double>& H_in, const std::vector<double>& rhs_in, std::vector<double>& delta) {
    std::vector<double> A = H_in;
    std::vector<double> y = rhs_in;
    std::vector<int> nz(n);
    delta.assign(n, 0.0);

    for (int k = 0; k < n; ++k) {
        double* row_k = A.data() + k * n;
        double diag = row_k[k];
        if (diag <= 1e-12) {
            std::vector<double> A_fb = H_in;
            std::vector<double> b_fb = rhs_in;
            return solve_linear_dense(n, A_fb, b_fb, delta);
        }
        double ukk = std::sqrt(diag);
        double inv_ukk = 1.0 / ukk;
        row_k[k] = ukk;

        int n_nz = 0;
        for (int c = k + 1; c < n; ++c) {
            double v = row_k[c] * inv_ukk;
            row_k[c] = v;
            if (v != 0.0) nz[n_nz++] = c;
        }
        for (int ii = 0; ii < n_nz; ++ii) {
            int i = nz[ii];
            double uki = row_k[i];
            double* row_i = A.data() + i * n;
            for (int jj = ii; jj < n_nz; ++jj) {
                int c = nz[jj];
                row_i[c] -= uki * row_k[c];
            }
        }
    }

    // Forward substitution: U^T y = rhs_in (contiguous row-major scatter)
    for (int r = 0; r < n; ++r) {
        const double* row_r = A.data() + r * n;
        double yr = y[r] / row_r[r];
        y[r] = yr;
        if (yr != 0.0) {
            for (int c = r + 1; c < n; ++c) {
                y[c] -= yr * row_r[c];
            }
        }
    }
    // Backward substitution: U delta = y (contiguous row-major gather)
    for (int r = n - 1; r >= 0; --r) {
        const double* row_r = A.data() + r * n;
        double s = y[r];
        for (int c = r + 1; c < n; ++c) {
            s -= row_r[c] * delta[c];
        }
        delta[r] = s / row_r[r];
    }
    return true;
}

// Fast separable 3x3 box blur for C-channel float buffer (in-place ping-pong via scratch)
void box3_separable(const float* src, int h, int w, int ch, float* tmp, float* dst) {
    const float inv3 = 1.0f / 3.0f;
    // Horizontal pass -> tmp
    for (int y = 0; y < h; ++y) {
        const float* row = src + y * w * ch;
        float* out_row = tmp + y * w * ch;
        for (int x = 0; x < w; ++x) {
            int xm = (x > 0) ? (x - 1) : 0;
            int xp = (x + 1 < w) ? (x + 1) : (w - 1);
            for (int c = 0; c < ch; ++c) {
                out_row[x * ch + c] = (row[xm * ch + c] + row[x * ch + c] + row[xp * ch + c]) * inv3;
            }
        }
    }
    // Vertical pass -> dst
    for (int y = 0; y < h; ++y) {
        int ym = (y > 0) ? (y - 1) : 0;
        int yp = (y + 1 < h) ? (y + 1) : (h - 1);
        const float* r_m = tmp + ym * w * ch;
        const float* r_0 = tmp + y * w * ch;
        const float* r_p = tmp + yp * w * ch;
        float* out_row = dst + y * w * ch;
        const int n_row = w * ch;
        for (int i = 0; i < n_row; ++i) {
            out_row[i] = (r_m[i] + r_0[i] + r_p[i]) * inv3;
        }
    }
}

void sample_rgb_swatch_2x2_c(const uint8_t* rgb_160, float u_px, float v_px, uint8_t* out_rgb3, uint8_t* out_sw12) {
    static const float relief[2][2][3] = {
        {{18.0f, 16.0f, 14.0f}, {-16.0f, -14.0f, -12.0f}},
        {{-14.0f, -12.0f, -10.0f}, {20.0f, 18.0f, 16.0f}},
    };
    if (!rgb_160) {
        out_rgb3[0] = 45; out_rgb3[1] = 97; out_rgb3[2] = 121;
        const uint8_t def_sw[12] = {54, 112, 138, 32, 74, 96, 32, 74, 96, 62, 128, 156};
        std::memcpy(out_sw12, def_sw, 12);
        return;
    }
    int uc = clampi(static_cast<int>(std::llround(u_px)), 3, kW - 4);
    int vc = clampi(static_cast<int>(std::llround(v_px)), 3, kH - 4);
    const int coords[4][2] = {{vc - 2, uc - 2}, {vc - 2, uc + 2}, {vc + 2, uc - 2}, {vc + 2, uc + 2}};
    float q[4][3];
    float m[3] = {0.0f, 0.0f, 0.0f};
    for (int i = 0; i < 4; ++i) {
        const uint8_t* p = rgb_160 + (coords[i][0] * kW + coords[i][1]) * 3;
        for (int c = 0; c < 3; ++c) {
            q[i][c] = static_cast<float>(p[c]);
            m[c] += q[i][c];
        }
    }
    for (int c = 0; c < 3; ++c) m[c] *= 0.25f;
    float max_dev = 0.0f;
    float dev[4][3];
    for (int i = 0; i < 4; ++i) {
        for (int c = 0; c < 3; ++c) {
            dev[i][c] = q[i][c] - m[c];
            float ad = std::fabs(dev[i][c]);
            if (ad > max_dev) max_dev = ad;
        }
    }
    const bool low_var = (max_dev < 10.0f);
    const float gain = low_var ? 1.45f : 1.55f;
    for (int r = 0; r < 2; ++r) {
        for (int c2 = 0; c2 < 2; ++c2) {
            int idx = r * 2 + c2;
            for (int ch = 0; ch < 3; ++ch) {
                float val = m[ch] + gain * dev[idx][ch] + (low_var ? relief[r][c2][ch] : 0.0f);
                out_sw12[idx * 3 + ch] = float_to_u8(val);
            }
        }
    }
    out_rgb3[0] = static_cast<uint8_t>(clampi(static_cast<int>(m[0]), 0, 255));
    out_rgb3[1] = static_cast<uint8_t>(clampi(static_cast<int>(m[1]), 0, 255));
    out_rgb3[2] = static_cast<uint8_t>(clampi(static_cast<int>(m[2]), 0, 255));
}

inline void bilinear_gray_and_grad_f32(const float* img, int h, int w, double u, double v, double& out_val, double& out_gx, double& out_gy) {
    double uc = clampd(u, 1.0, static_cast<double>(w) - 2.001);
    double vc = clampd(v, 1.0, static_cast<double>(h) - 2.001);
    int u0 = static_cast<int>(uc);
    int v0 = static_cast<int>(vc);
    double du = uc - u0;
    double dv = vc - v0;
    double om_du = 1.0 - du;
    double om_dv = 1.0 - dv;
    double i00 = img[v0 * w + u0];
    double i10 = img[v0 * w + u0 + 1];
    double i01 = img[(v0 + 1) * w + u0];
    double i11 = img[(v0 + 1) * w + u0 + 1];
    out_val = om_dv * (om_du * i00 + du * i10) + dv * (om_du * i01 + du * i11);
    int up = std::min(w - 1, u0 + 1);
    int um = std::max(0, u0 - 1);
    int vp = std::min(h - 1, v0 + 1);
    int vm = std::max(0, v0 - 1);
    out_gx = 0.5 * (img[v0 * w + up] - img[v0 * w + um]);
    out_gy = 0.5 * (img[vp * w + u0] - img[vm * w + u0]);
}

inline double sample_gray_scalar(const float* img, int h, int w, double u, double v) {
    double uc = clampd(u, 2.0, static_cast<double>(w - 3));
    double vc = clampd(v, 2.0, static_cast<double>(h - 3));
    int x0 = static_cast<int>(std::floor(uc));
    int y0 = static_cast<int>(std::floor(vc));
    double ax = uc - x0;
    double ay = vc - y0;
    return (1.0 - ax) * (1.0 - ay) * img[y0 * w + x0]
         + ax * (1.0 - ay) * img[y0 * w + x0 + 1]
         + (1.0 - ax) * ay * img[(y0 + 1) * w + x0]
         + ax * ay * img[(y0 + 1) * w + x0 + 1];
}

}  // namespace

// =================================================================================================
// 1. HIL Server Tensor Packing / Unpacking
// =================================================================================================

MD_API void md_hil_u8_to_f32_norm(const uint8_t* src_u8, float* dst_f32, int n_elems) {
    const float inv255 = 1.0f / 255.0f;
    int i = 0;
#if MD_HAS_NEON
    const float32x4_t v_inv = vdupq_n_f32(inv255);
    for (; i + 16 <= n_elems; i += 16) {
        uint8x16_t u8v = vld1q_u8(src_u8 + i);
        uint16x8_t lo16 = vmovl_u8(vget_low_u8(u8v));
        uint16x8_t hi16 = vmovl_u8(vget_high_u8(u8v));
        float32x4_t f0 = vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16))), v_inv);
        float32x4_t f1 = vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo16))), v_inv);
        float32x4_t f2 = vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16))), v_inv);
        float32x4_t f3 = vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi16))), v_inv);
        vst1q_f32(dst_f32 + i, f0);
        vst1q_f32(dst_f32 + i + 4, f1);
        vst1q_f32(dst_f32 + i + 8, f2);
        vst1q_f32(dst_f32 + i + 12, f3);
    }
#endif
    for (; i < n_elems; ++i) {
        dst_f32[i] = static_cast<float>(src_u8[i]) * inv255;
    }
}

MD_API int md_hil_pack_ort_outputs(
    const float* depth_raw, int depth_h, int depth_w,
    const float* proto_raw,
    const float* sem80_raw, int sem_h, int sem_w,
    const float* pose_raw, int enable_pose,
    float* out_packed
) {
    static const int r60_idx[12] = {0, 5, 11, 16, 21, 27, 32, 38, 43, 48, 54, 59};
    static const int c80_idx[16] = {0, 5, 11, 16, 21, 26, 32, 37, 42, 47, 53, 58, 63, 68, 74, 79};
    static const int r30_idx[12] = {0, 3, 5, 8, 11, 13, 16, 18, 21, 24, 26, 29};
    static const int c40_idx[16] = {0, 3, 5, 8, 10, 13, 16, 18, 21, 23, 26, 29, 31, 34, 36, 39};

    const int stride_d = (depth_h == 120) ? 2 : 1;
    const int stride_s = (sem_h == 60) ? 2 : 1;
    int pos = 0;

    // 1. depth_60x80 (4800 floats)
    if (stride_d == 1) {
        std::memcpy(out_packed + pos, depth_raw, 4800 * sizeof(float));
        pos += 4800;
    } else {
        for (int r = 0; r < 60; ++r) {
            const float* row = depth_raw + (r * 2) * depth_w;
            for (int c = 0; c < 80; ++c) {
                out_packed[pos++] = row[c * 2];
            }
        }
    }

    // 2. proto_32x12x16 (6144 floats)
    const int proto_plane = depth_h * depth_w;
    for (int ch = 0; ch < 32; ++ch) {
        const float* plane = proto_raw + ch * proto_plane;
        for (int r = 0; r < 12; ++r) {
            const float* row = plane + (r60_idx[r] * stride_d) * depth_w;
            for (int c = 0; c < 16; ++c) {
                out_packed[pos++] = row[c80_idx[c] * stride_d];
            }
        }
    }

    // 3. sem2_2x12x16 (384 floats: ch0=person, ch1=mean of static classes 1..79)
    const int sem_plane = sem_h * sem_w;
    for (int r = 0; r < 12; ++r) {
        const float* row = sem80_raw + (r30_idx[r] * stride_s) * sem_w;
        for (int c = 0; c < 16; ++c) {
            out_packed[pos++] = row[c40_idx[c] * stride_s];
        }
    }
    const float inv79 = 1.0f / 79.0f;
    for (int r = 0; r < 12; ++r) {
        int sr = r30_idx[r] * stride_s;
        for (int c = 0; c < 16; ++c) {
            int sc = c40_idx[c] * stride_s;
            int pix_off = sr * sem_w + sc;
            float acc = 0.0f;
            for (int k = 1; k < 80; ++k) {
                acc += sem80_raw[k * sem_plane + pix_off];
            }
            out_packed[pos++] = acc * inv79;
        }
    }

    // 4. optional pose_51x12x16 (9792 floats)
    if (enable_pose && pose_raw) {
        for (int ch = 0; ch < 51; ++ch) {
            const float* plane = pose_raw + ch * sem_plane;
            for (int r = 0; r < 12; ++r) {
                const float* row = plane + (r30_idx[r] * stride_s) * sem_w;
                for (int c = 0; c < 16; ++c) {
                    out_packed[pos++] = row[c40_idx[c] * stride_s];
                }
            }
        }
    }
    return pos;
}

// =================================================================================================
// 2. Thin-Lens Optical Defocus Simulation + 2-Step DfD + VC4 Flow
// =================================================================================================

MD_API float md_render_thin_lens_focus_rgb(
    const uint8_t* rgb_u8, int h, int w,
    const float* depth_m, float d_focus_m,
    uint8_t* out_focus_u8, float* out_coc_f32, float* out_gray_f32
) {
    const int npix = h * w;
    const float df_m = std::max(0.16f, d_focus_m);
    const float rho_f = 1.0f / df_m;

    static int cached_h = 0, cached_w = 0;
    static std::vector<float> micro_detail;
    if (cached_h != h || cached_w != w) {
        micro_detail.resize(npix);
        for (int y = 0; y < h; ++y) {
            float yf = static_cast<float>(y);
            for (int x = 0; x < w; ++x) {
                float xf = static_cast<float>(x);
                micro_detail[y * w + x] =
                    4.0f * std::sin(xf * 1.5708f) * std::cos(yf * 1.5708f)
                    + 5.5f * std::sin(xf * 0.7854f) * std::cos(yf * 0.7854f)
                    + 6.5f * std::cos((xf + yf) * 0.3927f);
            }
        }
        cached_h = h;
        cached_w = w;
    }

    thread_local std::vector<float> sharp_buf, buf_a, buf_b, scratch;
    sharp_buf.resize(npix * 3);
    buf_a.resize(npix * 3);
    buf_b.resize(npix * 3);
    scratch.resize(npix * 3);

    double coc_sum = 0.0;
    for (int i = 0; i < npix; ++i) {
        float zm = clampf(depth_m[i], 0.16f, 3.00f);
        float coc = clampf(3.08f * std::fabs((1.0f / zm) - rho_f), 0.0f, 6.0f);
        out_coc_f32[i] = coc;
        coc_sum += coc;
        float md = micro_detail[i];
        sharp_buf[i * 3 + 0] = clampf(static_cast<float>(rgb_u8[i * 3 + 0]) + md, 0.0f, 255.0f);
        sharp_buf[i * 3 + 1] = clampf(static_cast<float>(rgb_u8[i * 3 + 1]) + md, 0.0f, 255.0f);
        sharp_buf[i * 3 + 2] = clampf(static_cast<float>(rgb_u8[i * 3 + 2]) + md, 0.0f, 255.0f);
    }

    // 5 separable 3x3 box-blur passes (blur3 -> blur7 (3) -> blur11 (5))
    box3_separable(sharp_buf.data(), h, w, 3, scratch.data(), buf_a.data());
    box3_separable(buf_a.data(), h, w, 3, scratch.data(), buf_b.data());
    box3_separable(buf_b.data(), h, w, 3, scratch.data(), buf_a.data());
    box3_separable(buf_a.data(), h, w, 3, scratch.data(), buf_b.data());
    box3_separable(buf_b.data(), h, w, 3, scratch.data(), buf_a.data());

    const float inv6 = 1.0f / 6.0f;
    for (int i = 0; i < npix; ++i) {
        float t = clampf(out_coc_f32[i] * inv6, 0.0f, 1.0f);
        float omt = 1.0f - t;
        uint8_t r8 = float_to_u8(omt * sharp_buf[i * 3 + 0] + t * buf_a[i * 3 + 0]);
        uint8_t g8 = float_to_u8(omt * sharp_buf[i * 3 + 1] + t * buf_a[i * 3 + 1]);
        uint8_t b8 = float_to_u8(omt * sharp_buf[i * 3 + 2] + t * buf_a[i * 3 + 2]);
        out_focus_u8[i * 3 + 0] = r8;
        out_focus_u8[i * 3 + 1] = g8;
        out_focus_u8[i * 3 + 2] = b8;
        if (out_gray_f32) {
            out_gray_f32[i] = 0.299f * r8 + 0.587f * g8 + 0.114f * b8;
        }
    }
    return static_cast<float>(coc_sum / std::max(1, npix));
}

namespace {
void tenengrad_rms_12x16(const float* gray, float* out_12x16) {
    for (int mr = 0; mr < 12; ++mr) {
        int y0 = mr * 10;
        for (int mc = 0; mc < 16; ++mc) {
            int x0 = mc * 10;
            float sum_e = 0.0f;
            for (int dy = 0; dy < 10; ++dy) {
                int y = y0 + dy;
                const float* row = gray + y * kW;
                const float* row_m = gray + (y - 1) * kW;
                const float* row_p = gray + (y + 1) * kW;
                bool y_in = (y >= 1 && y <= kH - 2);
                for (int dx = 0; dx < 10; ++dx) {
                    int x = x0 + dx;
                    float gx = (x >= 1 && x <= kW - 2) ? (row[x + 1] - row[x - 1]) : 0.0f;
                    float gy = y_in ? (row_p[x] - row_m[x]) : 0.0f;
                    sum_e += gx * gx + gy * gy;
                }
            }
            out_12x16[mr * 16 + mc] = std::sqrt(sum_e * 0.01f + 1e-4f);
        }
    }
}
}  // namespace

MD_API void md_dfd_tenengrad_and_median_12x16(
    const float* g_near, const float* g_far, const float* g_raw, const float* true_z_160,
    float* s_near_12x16, float* s_far_12x16, float* s_base_12x16, float* e_raw_12x16,
    float* true_z_med_12x16
) {
    static float g_a[kH * kW], g_b[kH * kW], g_scr[kH * kW];
    box3_separable(g_raw, kH, kW, 1, g_scr, g_a);
    box3_separable(g_a, kH, kW, 1, g_scr, g_b);
    box3_separable(g_b, kH, kW, 1, g_scr, g_a);
    box3_separable(g_a, kH, kW, 1, g_scr, g_b);
    box3_separable(g_b, kH, kW, 1, g_scr, g_a);  // g_base

    tenengrad_rms_12x16(g_near, s_near_12x16);
    tenengrad_rms_12x16(g_far, s_far_12x16);
    tenengrad_rms_12x16(g_a, s_base_12x16);
    tenengrad_rms_12x16(g_raw, e_raw_12x16);

    float block[100];
    for (int mr = 0; mr < 12; ++mr) {
        int y0 = mr * 10;
        for (int mc = 0; mc < 16; ++mc) {
            int x0 = mc * 10;
            int k = 0;
            for (int dy = 0; dy < 10; ++dy) {
                const float* zr = true_z_160 + (y0 + dy) * kW + x0;
                for (int dx = 0; dx < 10; ++dx) {
                    block[k++] = zr[dx];
                }
            }
            std::nth_element(block, block + 50, block + 100);
            float hi = block[50];
            float lo = *std::max_element(block, block + 50);
            true_z_med_12x16[mr * 16 + mc] = 0.5f * (lo + hi);
        }
    }
}

MD_API int md_compute_vc4_flow_12x16(
    const float* prev_gray_160, const float* curr_gray_160,
    float fx_160, float fy_160,
    float omega_yaw, float v_fwd, float v_lat, float dt_s,
    float* flow_res_12x16, float* flow_du_12x16, float* flow_dv_12x16,
    float* out_vecs_flat
) {
    const float dt = std::max(0.02f, dt_s);
    int n_vecs = 0;
    for (int mr = 0; mr < 12; ++mr) {
        int y0 = mr * 10, y1 = y0 + 10;
        float v_c = 0.5f * (y0 + y1);
        float yn = (v_c - 60.0f) / fy_160;
        for (int mc = 0; mc < 16; ++mc) {
            int x0 = mc * 10, x1 = x0 + 10;
            float u_c = 0.5f * (x0 + x1);
            float xn = (u_c - 80.0f) / fx_160;

            float gxx = 15.0f, gyy = 15.0f, gxy = 0.0f, bx = 0.0f, by = 0.0f;
            for (int y = y0; y < y1; ++y) {
                const float* r_0 = prev_gray_160 + y * kW;
                const float* r_m = (y > 0) ? (prev_gray_160 + (y - 1) * kW) : r_0;
                const float* r_p = (y + 1 < kH) ? (prev_gray_160 + (y + 1) * kW) : r_0;
                const float* c_0 = curr_gray_160 + y * kW;
                bool y_in = (y >= 1 && y <= kH - 2);
                for (int x = x0; x < x1; ++x) {
                    float ix = (x >= 1 && x <= kW - 2) ? 0.5f * (r_0[x + 1] - r_0[x - 1]) : 0.0f;
                    float iy = y_in ? 0.5f * (r_p[x] - r_m[x]) : 0.0f;
                    float it = c_0[x] - r_0[x];
                    gxx += ix * ix;
                    gyy += iy * iy;
                    gxy += ix * iy;
                    bx -= ix * it;
                    by -= iy * it;
                }
            }

            float det = gxx * gyy - gxy * gxy;
            float du = 0.0f, dv = 0.0f;
            if (det > 80.0f) {
                float inv_det = 1.0f / det;
                du = clampf((gyy * bx - gxy * by) * inv_det, -5.0f, 5.0f);
                dv = clampf((-gxy * bx + gxx * by) * inv_det, -5.0f, 5.0f);
            }

            float du_rot = -fx_160 * (1.0f + xn * xn) * omega_yaw * dt;
            float dv_rot = -fy_160 * (xn * yn) * omega_yaw * dt;
            float du_tr = du - du_rot;
            float dv_tr = dv - dv_rot;

            float ep_x = fx_160 * (-v_lat + xn * v_fwd) * dt;
            float ep_y = fy_160 * (yn * v_fwd) * dt;
            float ep_norm = std::hypot(ep_x, ep_y);
            float r_dyn;
            if (ep_norm > 0.12f) {
                float ex = ep_x / ep_norm, ey = ep_y / ep_norm;
                float perp = std::fabs(du_tr * (-ey) + dv_tr * ex);
                float proj = du_tr * ex + dv_tr * ey;
                r_dyn = perp + ((proj < -0.5f) ? std::fabs(proj) : 0.0f);
            } else {
                r_dyn = std::max(0.0f, std::hypot(du_tr, dv_tr) - 0.65f);
            }

            int idx = mr * 16 + mc;
            flow_res_12x16[idx] = r_dyn;
            flow_du_12x16[idx] = du_tr;
            flow_dv_12x16[idx] = dv_tr;
            if (((mr % 2 == 1) && (mc % 2 == 1)) || r_dyn > 1.80f) {
                float* vo = out_vecs_flat + n_vecs * 5;
                vo[0] = u_c;
                vo[1] = v_c;
                vo[2] = du;
                vo[3] = dv;
                vo[4] = (r_dyn > 1.80f) ? 1.0f : 0.0f;
                ++n_vecs;
            }
        }
    }
    return n_vecs;
}

// =================================================================================================
// 3. Head 1/2 Post-Processing, Ankle-Tag Scan & FLaME 3D Unprojection
// =================================================================================================

MD_API void md_head12_postproc_120x160(
    const uint8_t* rgb_160,
    float cam_height_m, float cam_pitch_rad, float fy_160,
    float log_d_min, float log_d_max,
    const float* inv_depth_lut_256,
    const float* raw_neural_log_d_12x16,
    const float* depth_str4_60x80,
    const float* proto_60x80,
    const float* prob_dynamic_neural_12x16,
    const float* vc4_flow_res_12x16, int has_vc4_flow,
    uint8_t* out_log_d_q_12x16,
    float* out_rho_lut_12x16,
    float* out_depth_map_120x160,
    float* out_prob_dyn_12x16,
    uint8_t* out_sem_tag_12x16,
    uint8_t* out_sem_map_120x160,
    float* out_inst_f32_2x36,
    int* out_inst_meta_2x6
) {
    static const int r60_idx[12] = {0, 5, 11, 16, 21, 27, 32, 38, 43, 48, 54, 59};
    static const int c80_idx[16] = {0, 5, 11, 16, 21, 26, 32, 37, 42, 47, 53, 58, 63, 68, 74, 79};

    const float sin_pitch = std::sin(cam_pitch_rad);
    float d_persp_row[12];
    for (int r = 0; r < 12; ++r) {
        float mb_v = (static_cast<float>(r) + 0.5f) * (120.0f / 12.0f);
        float st = std::max(0.055f, ((mb_v - 56.0f) / fy_160) + sin_pitch);
        d_persp_row[r] = clampf(cam_height_m / st, 0.22f, 2.75f);
    }

    float d_grid[192];
    for (int r = 0; r < 12; ++r) {
        for (int c = 0; c < 16; ++c) d_grid[r * 16 + c] = d_persp_row[r];
    }

    uint8_t sat_hi_pix[kH * kW];
    float sat_12x16[192] = {};
    uint8_t mother_mask[kH * kW];
    uint8_t stranger_mask[kH * kW];
    float human_leg_sum[192] = {};

    for (int y = 0; y < kH; ++y) {
        int mr = y / 10;
        for (int x = 0; x < kW; ++x) {
            int mc = x / 10;
            int pix = y * kW + x;
            float r = static_cast<float>(rgb_160[pix * 3 + 0]);
            float g = static_cast<float>(rgb_160[pix * 3 + 1]);
            float b = static_cast<float>(rgb_160[pix * 3 + 2]);
            float mx = std::max(r, std::max(g, b));
            float mn = std::min(r, std::min(g, b));
            float sat = mx - mn;
            sat_hi_pix[pix] = (sat > 78.0f) ? 1 : 0;
            int mb = mr * 16 + mc;
            if (sat > sat_12x16[mb]) sat_12x16[mb] = sat;

            bool is_m = (r > 145.0f) && (g > 20.0f) && (g < 108.0f) && (b < 82.0f) && ((r - g) > 85.0f) && ((g - b) > 8.0f);
            bool is_s = (r > 125.0f) && (b > 145.0f) && (g < 95.0f) && ((b - g) > 70.0f) && ((r - g) > 50.0f);
            mother_mask[pix] = is_m ? 1 : 0;
            stranger_mask[pix] = is_s ? 1 : 0;
            if (is_m || is_s) human_leg_sum[mb] += 1.0f;
        }
    }

    for (int c = 0; c < 16; ++c) {
        int max_fg_r = -1;
        for (int r = 2; r <= 9; ++r) {
            if (sat_12x16[r * 16 + c] > 78.0f) max_fg_r = r;
        }
        if (max_fg_r >= 0) {
            int r_base = std::min(10, max_fg_r + 1);
            float d_contact = clampf(d_persp_row[r_base], 0.32f, 1.45f);
            for (int r = 2; r <= 9; ++r) {
                int mb = r * 16 + c;
                if (sat_12x16[mb] > 78.0f && d_contact < d_grid[mb]) {
                    d_grid[mb] = d_contact;
                }
            }
        }
    }

    const float inv_log_span = 255.0f / (log_d_max - log_d_min);
    for (int i = 0; i < 192; ++i) {
        float ldc = std::log(d_grid[i]) + 0.10f * std::tanh(raw_neural_log_d_12x16[i]);
        float ldn = (ldc - log_d_min) * inv_log_span;
        uint8_t q = float_to_u8(ldn);
        out_log_d_q_12x16[i] = q;
        out_rho_lut_12x16[i] = inv_depth_lut_256[q];
    }

    for (int y = 0; y < kH; ++y) {
        int mr = y / 10;
        float st160 = std::max(0.052f, ((static_cast<float>(y) - 56.0f) / fy_160) + sin_pitch);
        float d_floor = clampf(cam_height_m / st160, 0.21f, 2.80f);
        bool row_fg_band = (y >= 18 && y <= 102);
        const float* d4_row = depth_str4_60x80 + (y / 2) * 80;
        for (int x = 0; x < kW; ++x) {
            int mc = x / 10;
            int pix = y * kW + x;
            if (row_fg_band && sat_hi_pix[pix]) {
                float d_lut = 1.0f / std::max(0.35f, out_rho_lut_12x16[mr * 16 + mc]);
                float d_mod = clampf(1.0f + 0.08f * std::tanh(d4_row[x / 2]), 0.90f, 1.10f);
                out_depth_map_120x160[pix] = std::min(d_floor, d_lut * d_mod);
            } else {
                out_depth_map_120x160[pix] = d_floor;
            }
        }
    }

    uint8_t col_active[16];
    for (int c = 0; c < 16; ++c) {
        float col_max = 0.0f;
        for (int r = 0; r < 12; ++r) col_max = std::max(col_max, human_leg_sum[r * 16 + c] * 0.01f);
        col_active[c] = (col_max > 0.08f) ? 1 : 0;
    }

    float human_mb_sum[192] = {};
    uint8_t human_pix[kH * kW];
    for (int y = 0; y < kH; ++y) {
        int mr = y / 10;
        for (int x = 0; x < kW; ++x) {
            int mc = x / 10;
            int pix = y * kW + x;
            bool is_leg = (mother_mask[pix] || stranger_mask[pix]);
            bool is_shoe = false;
            if (col_active[mc]) {
                float r = static_cast<float>(rgb_160[pix * 3 + 0]);
                float g = static_cast<float>(rgb_160[pix * 3 + 1]);
                float b = static_cast<float>(rgb_160[pix * 3 + 2]);
                is_shoe = (r > 155.0f) && (g > 125.0f) && (b < 85.0f) && ((r - b) > 95.0f);
            }
            if (is_shoe) mother_mask[pix] = 1;  // MOTHER_CANDIDATE includes human_shoe_pix
            uint8_t hp = (is_leg || is_shoe) ? 1 : 0;
            human_pix[pix] = hp;
            if (hp) human_mb_sum[mr * 16 + mc] += 1.0f;
        }
    }

    for (int i = 0; i < 192; ++i) {
        float hgate = ((human_mb_sum[i] * 0.01f) > 0.06f) ? 1.0f : 0.0f;
        float fscore = has_vc4_flow ? clampf((vc4_flow_res_12x16[i] - 1.35f) / 1.15f, 0.0f, 1.0f) : 0.0f;
        float p_nn = prob_dynamic_neural_12x16[i];
        float p_dyn = hgate * clampf(0.55f + 0.25f * p_nn + 0.20f * fscore, 0.0f, 0.99f)
                    + (1.0f - hgate) * (0.12f * p_nn);
        out_prob_dyn_12x16[i] = p_dyn;
        out_sem_tag_12x16[i] = (p_dyn >= 0.50f) ? 1 : 0;
    }

    for (int y = 0; y < kH; ++y) {
        int mr = y / 10;
        for (int x = 0; x < kW; ++x) {
            int mc = x / 10;
            int pix = y * kW + x;
            out_sem_map_120x160[pix] = (out_sem_tag_12x16[mr * 16 + mc] == 1 && human_pix[pix]) ? 1 : 0;
        }
    }

    // Instance extraction: [0]=MOTHER_CANDIDATE, [1]=STRANGER_CANDIDATE
    std::memset(out_inst_meta_2x6, 0, sizeof(int) * 12);
    std::memset(out_inst_f32_2x36, 0, sizeof(float) * 72);
    std::vector<float> depth_vals;
    depth_vals.reserve(1024);

    for (int k = 0; k < 2; ++k) {
        const uint8_t* m = (k == 0) ? mother_mask : stranger_mask;
        int u_min = 999, u_max = -1, v_min = 999, v_max = -1, n_px = 0;
        double sum_u = 0.0, sum_v = 0.0, sum_r = 0.0, sum_g = 0.0, sum_b = 0.0;
        double proto_acc[32] = {};
        depth_vals.clear();

        for (int y = 0; y < kH; ++y) {
            int mr = y / 10;
            int r60 = r60_idx[mr];
            for (int x = 0; x < kW; ++x) {
                int pix = y * kW + x;
                if (!m[pix]) continue;
                int mc = x / 10;
                int c80 = c80_idx[mc];
                if (x < u_min) u_min = x;
                if (x > u_max) u_max = x;
                if (y < v_min) v_min = y;
                if (y > v_max) v_max = y;
                sum_u += x;
                sum_v += y;
                sum_r += rgb_160[pix * 3 + 0];
                sum_g += rgb_160[pix * 3 + 1];
                sum_b += rgb_160[pix * 3 + 2];
                depth_vals.push_back(out_depth_map_120x160[pix]);
                int cell_off = r60 * 80 + c80;
                for (int d = 0; d < 32; ++d) {
                    proto_acc[d] += proto_60x80[d * 4800 + cell_off];
                }
                ++n_px;
            }
        }
        int* meta = out_inst_meta_2x6 + k * 6;
        if (n_px >= 6) {
            meta[0] = u_min; meta[1] = v_min; meta[2] = u_max; meta[3] = v_max; meta[4] = n_px; meta[5] = 1;
            float* fo = out_inst_f32_2x36 + k * 36;
            double inv_n = 1.0 / n_px;
            double r_m = (sum_r * inv_n) / 255.0;
            double g_m = (sum_g * inv_n) / 255.0;
            double b_m = (sum_b * inv_n) / 255.0;
            double pv[32];
            for (int d = 0; d < 32; ++d) pv[d] = proto_acc[d] * inv_n;
            pv[0] = 2.5 * (r_m - b_m);
            pv[1] = 2.5 * (r_m - g_m);
            pv[2] = 2.5 * (b_m - g_m);
            pv[3] = 2.0 * r_m;
            pv[4] = 2.0 * g_m;
            pv[5] = 2.0 * b_m;
            double pnorm = 0.0;
            for (int d = 0; d < 32; ++d) pnorm += pv[d] * pv[d];
            double inv_norm = 1.0 / (std::sqrt(pnorm) + 1e-6);

            size_t mid = depth_vals.size() / 2;
            std::nth_element(depth_vals.begin(), depth_vals.begin() + mid, depth_vals.end());
            float d_med = depth_vals[mid];
            if (depth_vals.size() % 2 == 0) {
                float lo = *std::max_element(depth_vals.begin(), depth_vals.begin() + mid);
                d_med = 0.5f * (lo + d_med);
            }

            fo[0] = static_cast<float>(sum_u * inv_n);
            fo[1] = static_cast<float>(sum_v * inv_n);
            fo[2] = d_med;
            fo[3] = static_cast<float>(v_max);
            for (int d = 0; d < 32; ++d) fo[4 + d] = static_cast<float>(pv[d] * inv_norm);
        }
    }
}

MD_API int md_scan_ankle_tag_120x160(const uint8_t* rgb_160, int y_min, int y_max, int* out_bbox_4, float* out_centroid_2) {
    int y0 = clampi(y_min, 0, kH);
    int y1 = clampi(y_max, y0, kH);
    int u_min = 999, u_max = -1, v_min = 999, v_max = -1, n_px = 0;
    double sum_u = 0.0, sum_v = 0.0;
    for (int y = y0; y < y1; ++y) {
        const uint8_t* row = rgb_160 + y * kW * 3;
        for (int x = 0; x < kW; ++x) {
            float r = static_cast<float>(row[x * 3 + 0]);
            float g = static_cast<float>(row[x * 3 + 1]);
            float b = static_cast<float>(row[x * 3 + 2]);
            if (g >= 138.0f && g > 1.36f * r && g > 1.30f * b) {
                if (x < u_min) u_min = x;
                if (x > u_max) u_max = x;
                if (y < v_min) v_min = y;
                if (y > v_max) v_max = y;
                sum_u += x;
                sum_v += y;
                ++n_px;
            }
        }
    }
    if (n_px > 0) {
        out_bbox_4[0] = u_min; out_bbox_4[1] = v_min; out_bbox_4[2] = u_max; out_bbox_4[3] = v_max;
        out_centroid_2[0] = static_cast<float>(sum_u / n_px);
        out_centroid_2[1] = static_cast<float>(sum_v / n_px);
    } else {
        out_bbox_4[0] = out_bbox_4[1] = out_bbox_4[2] = out_bbox_4[3] = 0;
        out_centroid_2[0] = out_centroid_2[1] = 0.0f;
    }
    return n_px;
}

namespace {

inline void make_ortho_tangent(float nx, float ny, float nz, float& tux, float& tuy, float& tuz) {
    float rx = (std::fabs(nz) < 0.90f) ? 0.0f : 1.0f;
    float ry = 0.0f;
    float rz = (std::fabs(nz) < 0.90f) ? 1.0f : 0.0f;
    float tx = ry * nz - rz * ny;
    float ty = rz * nx - rx * nz;
    float tz = rx * ny - ry * nx;
    float tn = std::sqrt(tx * tx + ty * ty + tz * tz) + 1e-9f;
    tux = tx / tn;
    tuy = ty / tn;
    tuz = tz / tn;
}

inline bool solve_sym3x3(const double H[6], const double b[3], double abc[3]) {
    // Symmetric 3x3 stored packed: [h00, h01, h02, h11, h12, h22]
    double h00 = H[0], h01 = H[1], h02 = H[2];
    double h11 = H[3], h12 = H[4], h22 = H[5];
    double c00 = h11 * h22 - h12 * h12;
    double c01 = h02 * h12 - h01 * h22;
    double c02 = h01 * h12 - h02 * h11;
    double det = h00 * c00 + h01 * c01 + h02 * c02;
    if (std::fabs(det) < 1e-12) return false;
    double inv_det = 1.0 / det;
    double c11 = h00 * h22 - h02 * h02;
    double c12 = h02 * h01 - h00 * h12;
    double c22 = h00 * h11 - h01 * h01;
    abc[0] = (c00 * b[0] + c01 * b[1] + c02 * b[2]) * inv_det;
    abc[1] = (c01 * b[0] + c11 * b[1] + c12 * b[2]) * inv_det;
    abc[2] = (c02 * b[0] + c12 * b[1] + c22 * b[2]) * inv_det;
    return true;
}

struct SpAccum {
    float su, sv, sI, srho;
    int scnt;
    double sum_u, sum_v, sum_rho, sum_uu, sum_uv, sum_vv;
    double H[6];
    double rhs[3];
    int sum_r, sum_g, sum_b;
    int n;
};

struct SpCand {
    bool valid = false;
    float u, v, d_sp, xw, yw, zw, nx, ny, nz, sigma_u, sigma_v, tux, tuy, tuz, sigma_z2;
    uint8_t rgb3[3], sw12[12];
};

}  // namespace

MD_API void md_fuse_flame_and_unproject(
    int n_vio, const float* vio_uv_d_xyz_6,
    int has_opt_depth, const float* opt_depth_120x160,
    float tof_range_m, const uint8_t* rgb_160,
    const float* rho_lut_12x16, const uint8_t* sem_tag_12x16,
    const float* prob_dyn_12x16, const float* flow_du_12x16, const float* flow_dv_12x16,
    const double* cam_xpos_3, const double* cam_xmat_9,
    double fx_160, double fy_160, double dt_s,
    int enable_dfd, const float* rho_dfd_fused_12x16, const uint8_t* dfd_valid_12x16,
    int max_static, int max_dyn,
    float* out_static_f32_14, uint8_t* out_static_u8_15,
    float* out_dyn_f32_6, float* out_dyn_obj_6,
    float* out_tof_5, float* out_alpha_beta_2, int* out_counts_3
) {
    auto push_static = [&](int& cnt, float xw, float yw, float zw, float s2,
                           const uint8_t* rgb3, const uint8_t* sw12,
                           float nx, float ny, float nz, float zb, float zt,
                           float sigma_u, float sigma_v, float tux, float tuy, float tuz) {
        if (cnt >= max_static) return;
        float* fo = out_static_f32_14 + cnt * 14;
        uint8_t* uo = out_static_u8_15 + cnt * 15;
        fo[0] = xw; fo[1] = yw; fo[2] = zw; fo[3] = s2;
        fo[4] = nx; fo[5] = ny; fo[6] = nz; fo[7] = zb; fo[8] = zt;
        fo[9] = sigma_u; fo[10] = sigma_v; fo[11] = tux; fo[12] = tuy; fo[13] = tuz;
        std::memcpy(uo, rgb3, 3);
        std::memcpy(uo + 3, sw12, 12);
        ++cnt;
    };
    auto push_static_iso = [&](int& cnt, float xw, float yw, float zw, float s2,
                               const uint8_t* rgb3, const uint8_t* sw12,
                               float nx, float ny, float nz, float zb, float zt, float radius_2sig) {
        float tux, tuy, tuz;
        make_ortho_tangent(nx, ny, nz, tux, tuy, tuz);
        float sig = clampf(0.5f * radius_2sig, 0.0055f, 0.045f);
        push_static(cnt, xw, yw, zw, s2, rgb3, sw12, nx, ny, nz, zb, zt, sig, sig, tux, tuy, tuz);
    };

    double sxx = 0.0, sx1 = 0.0, sxy = 0.0, sy1 = 0.0, n_anc = 0.0;
    for (int i = 0; i < n_vio; ++i) {
        const float* p = vio_uv_d_xyz_6 + i * 6;
        double u = p[0], v = p[1], rho = 1.0 / std::max(0.20f, p[2]);
        int mc = clampi(static_cast<int>(u / 10.0), 0, 15);
        int mr = clampi(static_cast<int>(v / 10.0), 0, 11);
        if (sem_tag_12x16[mr * 16 + mc] == 1) continue;
        if (v < 58.0 || p[5] > 0.12f || p[2] > 1.45f) continue;
        double x = rho_lut_12x16[mr * 16 + mc];
        double y = rho;
        sxx += x * x; sx1 += x; sxy += x * y; sy1 += y; n_anc += 1.0;
    }

    int tof_valid = (tof_range_m >= 0.04f && tof_range_m <= 2.00f) ? 1 : 0;
    double u_tof = 76.0, v_tof = 60.0;
    int mb_r_tof = 6, mb_c_tof = 7;
    double pt_tof_w[3] = {0.0, 0.0, 0.0};
    out_tof_5[0] = 0.0f; out_tof_5[1] = -1.0f; out_tof_5[2] = 0.0f; out_tof_5[3] = 0.0f; out_tof_5[4] = 0.0f;
    if (tof_valid) {
        double d_tof = tof_range_m;
        u_tof = clampd(80.0 - fx_160 * (0.020 / d_tof), 4.0, 155.0);
        mb_c_tof = clampi(static_cast<int>(u_tof / 10.0), 0, 15);
        const double rx = -0.020, ry = 0.0, rz = -d_tof;
        for (int a = 0; a < 3; ++a) {
            pt_tof_w[a] = cam_xpos_3[a] + cam_xmat_9[a * 3 + 0] * rx + cam_xmat_9[a * 3 + 1] * ry + cam_xmat_9[a * 3 + 2] * rz;
        }
        out_tof_5[0] = 1.0f;
        out_tof_5[1] = static_cast<float>(d_tof);
        out_tof_5[2] = static_cast<float>(pt_tof_w[0]);
        out_tof_5[3] = static_cast<float>(pt_tof_w[1]);
        out_tof_5[4] = static_cast<float>(pt_tof_w[2]);
        if (sem_tag_12x16[mb_r_tof * 16 + mb_c_tof] == 0 && d_tof <= 1.65) {
            double x = rho_lut_12x16[mb_r_tof * 16 + mb_c_tof];
            double y = 1.0 / d_tof;
            sxx += 3.0 * x * x; sx1 += 3.0 * x; sxy += 3.0 * x * y; sy1 += 3.0 * y; n_anc += 3.0;
        }
    }

    double alpha = 1.0, beta = 0.0;
    if (n_anc >= 3.0) {
        double det = sxx * n_anc - sx1 * sx1;
        if (std::fabs(det) > 1e-9) {
            alpha = clampd((sxy * n_anc - sx1 * sy1) / det, 0.50, 1.60);
            beta = clampd((sxx * sy1 - sx1 * sxy) / det, -0.45, 0.45);
        }
    }
    out_alpha_beta_2[0] = static_cast<float>(alpha);
    out_alpha_beta_2[1] = static_cast<float>(beta);

    // Precompute 12x16 coarse unprojected points & normals (fallback for degenerate small superpixels)
    double d_mb[12][16];
    double pw[12][16][3];
    double nw[12][16][3];
    for (int r = 0; r < 12; ++r) {
        double vm = (r + 0.5) * 10.0;
        int vpx = r * 10 + 5;
        for (int c = 0; c < 16; ++c) {
            double um = (c + 0.5) * 10.0;
            int upx = c * 10 + 5;
            double dm;
            if (has_opt_depth && opt_depth_120x160) {
                dm = clampd(opt_depth_120x160[vpx * kW + upx], 0.15, 3.00);
            } else {
                double rc = std::max(0.45, alpha * rho_lut_12x16[r * 16 + c] + beta);
                dm = clampd(1.0 / rc, 0.18, 2.20);
            }
            d_mb[r][c] = dm;
            double xc = (um - 80.0) / fx_160 * dm;
            double yc = -(vm - 60.0) / fy_160 * dm;
            double zc = -dm;
            for (int a = 0; a < 3; ++a) {
                pw[r][c][a] = cam_xpos_3[a] + cam_xmat_9[a * 3 + 0] * xc + cam_xmat_9[a * 3 + 1] * yc + cam_xmat_9[a * 3 + 2] * zc;
            }
        }
    }
    for (int r = 0; r < 12; ++r) {
        int rm = std::max(0, r - 1), rp = std::min(11, r + 1);
        double sr = (r == 0 || r == 11) ? 1.0 : 0.5;
        for (int c = 0; c < 16; ++c) {
            int cm = std::max(0, c - 1), cp = std::min(15, c + 1);
            double sc = (c == 0 || c == 15) ? 1.0 : 0.5;
            double ax = (pw[r][cp][0] - pw[r][cm][0]) * sc;
            double ay = (pw[r][cp][1] - pw[r][cm][1]) * sc;
            double az = (pw[r][cp][2] - pw[r][cm][2]) * sc;
            double bx = -(pw[rp][c][0] - pw[rm][c][0]) * sr;
            double by = -(pw[rp][c][1] - pw[rm][c][1]) * sr;
            double bz = -(pw[rp][c][2] - pw[rm][c][2]) * sr;
            double nx = ay * bz - az * by;
            double ny = az * bx - ax * bz;
            double nz = ax * by - ay * bx;
            double nn = std::sqrt(nx * nx + ny * ny + nz * nz) + 1e-9;
            nx /= nn; ny /= nn; nz /= nn;
            if (nz < 0.0) { nx = -nx; ny = -ny; nz = -nz; }
            nw[r][c][0] = nx; nw[r][c][1] = ny; nw[r][c][2] = nz;
        }
    }

    // Precompute O(1) dynamic neighbor exclusion LUT over 12x16 macroblocks
    uint8_t dyn_nb_mask[192] = {};
    for (int mr = 0; mr < 12; ++mr) {
        for (int mc = 0; mc < 16; ++mc) {
            int r0 = std::max(0, mr - 1), r1 = std::min(11, mr + 1);
            int c0 = std::max(0, mc - 1), c1 = std::min(15, mc + 1);
            uint8_t d = 0;
            for (int rr = r0; rr <= r1 && !d; ++rr) {
                for (int cc = c0; cc <= c1; ++cc) {
                    if (sem_tag_12x16[rr * 16 + cc] == 1) { d = 1; break; }
                }
            }
            dyn_nb_mask[mr * 16 + mc] = d;
        }
    }

    int n_stat = 0;
    uint8_t rgb3[3], sw12[12];

    // 1A: DM-VIO static patches
    for (int i = 0; i < n_vio; ++i) {
        const float* p = vio_uv_d_xyz_6 + i * 6;
        double u = p[0], v = p[1], dm = p[2], xw = p[3], yw = p[4], zw = p[5];
        int mc = clampi(static_cast<int>(u / 10.0), 0, 15);
        int mr = clampi(static_cast<int>(v / 10.0), 0, 11);
        if (dyn_nb_mask[mr * 16 + mc] || dm > 2.85 || zw < -0.03 || zw > 0.75 || v < 6.0) continue;
        float s2 = static_cast<float>(std::max(1e-5, std::pow(0.005 * dm * dm, 2.0)));
        sample_rgb_swatch_2x2_c(rgb_160, static_cast<float>(u), static_cast<float>(v), rgb3, sw12);
        bool sees_floor = false;
        if (zw >= 0.135 && mr < 10) {
            if (has_opt_depth) {
                for (int rl = mr + 1; rl < 11; ++rl) {
                    if (d_mb[rl][mc] > dm + 0.16 && pw[rl][mc][2] < 0.055) { sees_floor = true; break; }
                }
            } else {
                for (int j = 0; j < n_vio; ++j) {
                    const float* pl = vio_uv_d_xyz_6 + j * 6;
                    if (std::fabs(pl[0] - u) <= 16.0 && pl[1] > v + 14.0 && pl[2] > dm + 0.15) {
                        sees_floor = true; break;
                    }
                }
            }
        }
        float nxf = static_cast<float>(nw[mr][mc][0]);
        float nyf = static_cast<float>(nw[mr][mc][1]);
        float nzf = static_cast<float>(nw[mr][mc][2]);
        float rad = clampf(static_cast<float>(0.036 * dm), 0.022f, 0.060f);
        if (sees_floor) {
            float zb = static_cast<float>(std::max(0.085, zw - 0.045));
            float zt = static_cast<float>(std::min(0.75, zw + 0.045));
            push_static_iso(n_stat, static_cast<float>(xw), static_cast<float>(yw), static_cast<float>(zw), s2, rgb3, sw12, nxf, nyf, nzf, zb, zt, rad);
        } else {
            float zw_pos = static_cast<float>(std::max(0.0, zw));
            push_static_iso(n_stat, static_cast<float>(xw), static_cast<float>(yw), zw_pos, s2, rgb3, sw12, nxf, nyf, nzf, 0.0f, zw_pos, rad);
        }
    }

    // 1A-ToF
    if (tof_valid && sem_tag_12x16[mb_r_tof * 16 + mb_c_tof] == 0 && tof_range_m <= 2.85f) {
        double zw_t = pt_tof_w[2];
        if (zw_t >= -0.03 && zw_t <= 0.75) {
            sample_rgb_swatch_2x2_c(rgb_160, static_cast<float>(u_tof), static_cast<float>(v_tof), rgb3, sw12);
            float zw_pos = static_cast<float>(std::max(0.0, zw_t));
            push_static_iso(
                n_stat,
                static_cast<float>(pt_tof_w[0]), static_cast<float>(pt_tof_w[1]), zw_pos, 1e-4f,
                rgb3, sw12,
                static_cast<float>(nw[mb_r_tof][mb_c_tof][0]),
                static_cast<float>(nw[mb_r_tof][mb_c_tof][1]),
                static_cast<float>(nw[mb_r_tof][mb_c_tof][2]),
                0.0f, zw_pos, 0.036f
            );
            double d_tof = tof_range_m;
            for (int i = 0; i < n_vio; ++i) {
                const float* p = vio_uv_d_xyz_6 + i * 6;
                double uu = p[0], vv = p[1], du = p[2], zwu = p[5];
                if (std::fabs(uu - u_tof) <= 14.0 && vv >= 8.0 && vv <= 54.0 &&
                    du >= 0.22 && du <= std::min(1.55, d_tof - 0.14) && zwu >= 0.12 && zwu <= 0.75) {
                    sample_rgb_swatch_2x2_c(rgb_160, static_cast<float>(uu), static_cast<float>(vv), rgb3, sw12);
                    int mru = clampi(static_cast<int>(vv / 10.0), 0, 11);
                    push_static_iso(
                        n_stat, p[3], p[4], static_cast<float>(zwu), 4e-4f, rgb3, sw12,
                        static_cast<float>(nw[mru][mb_c_tof][0]),
                        static_cast<float>(nw[mru][mb_c_tof][1]),
                        static_cast<float>(nw[mru][mb_c_tof][2]),
                        static_cast<float>(std::max(0.09, zwu - 0.045)),
                        static_cast<float>(std::min(0.75, zwu + 0.045)),
                        0.038f
                    );
                }
            }
        }
    }

    // 1B/1C: 40x30 (4x4 px) SLIC-Depth Superpixel Extraction + Anisotropic Truncated 2DGS Tangent/Sigma Fitting
    {
        constexpr int kSpW = 40;
        constexpr int kSpH = 30;
        constexpr int kSpSz = 4;
        constexpr int kNumSp = kSpW * kSpH;

        std::vector<SpAccum> sp(kNumSp);
        std::memset(sp.data(), 0, sizeof(SpAccum) * kNumSp);

        for (int sr = 0; sr < kSpH; ++sr) {
            int y0 = sr * kSpSz + 1, y1 = sr * kSpSz + 3;
            for (int sc = 0; sc < kSpW; ++sc) {
                int sid = sr * kSpW + sc;
                double acc_u = 0.0, acc_v = 0.0, acc_I = 0.0, acc_rho = 0.0;
                int cnt = 0;
                int x0 = sc * kSpSz + 1, x1 = sc * kSpSz + 3;
                for (int y = y0; y < y1; ++y) {
                    int mr = y / 10;
                    for (int x = x0; x < x1; ++x) {
                        int mc = x / 10;
                        if (sem_tag_12x16[mr * 16 + mc] == 1) continue;
                        float dm;
                        if (has_opt_depth && opt_depth_120x160) {
                            dm = opt_depth_120x160[y * kW + x];
                        } else {
                            double rc = std::max(0.45, alpha * rho_lut_12x16[mr * 16 + mc] + beta);
                            dm = static_cast<float>(1.0 / rc);
                        }
                        float px_u1 = static_cast<float>((x + 0.5 - 80.0) / fx_160);
                        float py_u1 = static_cast<float>(-(y + 0.5 - 60.0) / fy_160);
                        float r_euc1 = dm * std::sqrt(px_u1 * px_u1 + py_u1 * py_u1 + 1.0f);
                        if (dm < 0.16f || dm > 3.45f || r_euc1 > 4.35f) continue;
                        float lum = rgb_160
                            ? (0.299f * rgb_160[(y * kW + x) * 3 + 0] + 0.587f * rgb_160[(y * kW + x) * 3 + 1] + 0.114f * rgb_160[(y * kW + x) * 3 + 2])
                            : 110.0f;
                        acc_u += x + 0.5;
                        acc_v += y + 0.5;
                        acc_I += lum;
                        acc_rho += 1.0 / static_cast<double>(dm);
                        ++cnt;
                    }
                }
                sp[sid].scnt = cnt;
                if (cnt > 0) {
                    sp[sid].su = static_cast<float>(acc_u / cnt);
                    sp[sid].sv = static_cast<float>(acc_v / cnt);
                    sp[sid].sI = static_cast<float>(acc_I / cnt);
                    sp[sid].srho = static_cast<float>(acc_rho / cnt);
                } else {
                    sp[sid].su = static_cast<float>(sc * kSpSz + 2);
                    sp[sid].sv = static_cast<float>(sr * kSpSz + 2);
                    sp[sid].sI = 110.0f;
                    sp[sid].srho = 0.0f;
                }
            }
        }

        // Fast local 2x2 SLIC assignment + 2D pixel covariance moment accumulation
        const double inv_fx = 1.0 / fx_160;
        const double inv_fy = 1.0 / fy_160;
        for (int y = 0; y < kH; ++y) {
            int mr = y / 10;
            int sr_base = y >> 2;
            int sr_lo = std::max(0, sr_base - ((y & 3) < 2 ? 1 : 0));
            int sr_hi = std::min(kSpH - 1, sr_base + ((y & 3) >= 2 ? 1 : 0));
            double vray = y + 0.5;
            double yn = -(vray - 60.0) * inv_fy;
            for (int x = 0; x < kW; ++x) {
                int mc = x / 10;
                if (dyn_nb_mask[mr * 16 + mc]) continue;
                double uray = x + 0.5;
                double xn = (uray - 80.0) * inv_fx;
                float dm;
                if (has_opt_depth && opt_depth_120x160) {
                    dm = opt_depth_120x160[y * kW + x];
                    if (dm < 0.16f || dm > 3.45f || dm * std::sqrt(xn * xn + yn * yn + 1.0) > 4.35) continue;
                } else {
                    if (mr < 7 || x < 10 || x >= 150) continue;
                    double rc = std::max(0.55, alpha * rho_lut_12x16[mr * 16 + mc] + beta);
                    dm = static_cast<float>(1.0 / rc);
                    if (dm > 1.35f) continue;
                }
                float rho_p = 1.0f / dm;
                const uint8_t* rp = rgb_160 ? (rgb_160 + (y * kW + x) * 3) : nullptr;
                float lum = rp ? (0.299f * rp[0] + 0.587f * rp[1] + 0.114f * rp[2]) : 96.0f;

                int sc_base = x >> 2;
                int sc_lo = std::max(0, sc_base - ((x & 3) < 2 ? 1 : 0));
                int sc_hi = std::min(kSpW - 1, sc_base + ((x & 3) >= 2 ? 1 : 0));

                int best_sid = -1;
                float best_cost = 1e9f;
                for (int sr = sr_lo; sr <= sr_hi; ++sr) {
                    for (int sc = sc_lo; sc <= sc_hi; ++sc) {
                        int sid = sr * kSpW + sc;
                        const auto& ss = sp[sid];
                        if (ss.scnt == 0) continue;
                        float du = static_cast<float>(uray) - ss.su;
                        float dv = static_cast<float>(vray) - ss.sv;
                        float dI = lum - ss.sI;
                        float dr = rho_p - ss.srho;
                        float cost = (du * du + dv * dv) * (1.0f / 16.0f) + 0.004f * dI * dI + 4.5f * dr * dr;
                        if (cost < best_cost) {
                            best_cost = cost;
                            best_sid = sid;
                        }
                    }
                }
                if (best_sid < 0) continue;
                if (std::fabs(rho_p - sp[best_sid].srho) > std::max(0.18f, 0.28f * sp[best_sid].srho)) continue;

                auto& sa = sp[best_sid];
                sa.n += 1;
                sa.sum_u += uray;
                sa.sum_v += vray;
                sa.sum_rho += rho_p;
                sa.sum_uu += uray * uray;
                sa.sum_uv += uray * vray;
                sa.sum_vv += vray * vray;
                if (rp) {
                    sa.sum_r += rp[0];
                    sa.sum_g += rp[1];
                    sa.sum_b += rp[2];
                } else {
                    sa.sum_r += 96;
                    sa.sum_g += 96;
                    sa.sum_b += 96;
                }

                sa.H[0] += xn * xn;
                sa.H[1] += xn * yn;
                sa.H[2] += xn;
                sa.H[3] += yn * yn;
                sa.H[4] += yn;
                sa.H[5] += 1.0;

                sa.rhs[0] += xn * rho_p;
                sa.rhs[1] += yn * rho_p;
                sa.rhs[2] += rho_p;
            }
        }

        std::vector<SpCand> sp_cands(kNumSp);
        for (int sr = 0; sr < kSpH; ++sr) {
            for (int sc = 0; sc < kSpW; ++sc) {
                int sid = sr * kSpW + sc;
                const auto& sa = sp[sid];
                int npix = sa.n;
                if (npix < 5) continue;
                double inv_n = 1.0 / npix;
                double u_m = sa.sum_u * inv_n;
                double v_m = sa.sum_v * inv_n;
                double rho_m = sa.sum_rho * inv_n;
                if (rho_m < 0.289) continue;
                double d_sp = 1.0 / rho_m;
                if (d_sp < 0.16 || d_sp > 3.45) continue;

                double xn_c = (u_m - 80.0) * inv_fx;
                double yn_c = -(v_m - 60.0) * inv_fy;
                if (d_sp * std::sqrt(xn_c * xn_c + yn_c * yn_c + 1.0) > 4.35) continue;
                double xc = xn_c * d_sp, yc = yn_c * d_sp, zc = -d_sp;
                double rz = cam_xmat_9[6] * xc + cam_xmat_9[7] * yc + cam_xmat_9[8] * zc;
                if (!has_opt_depth && rz >= -0.025) continue;

                double xw = cam_xpos_3[0] + cam_xmat_9[0] * xc + cam_xmat_9[1] * yc + cam_xmat_9[2] * zc;
                double yw = cam_xpos_3[1] + cam_xmat_9[3] * xc + cam_xmat_9[4] * yc + cam_xmat_9[5] * zc;
                double zw = cam_xpos_3[2] + rz;

                if (has_opt_depth) {
                    if (zw < -0.028 || zw > 0.75) continue;
                } else {
                    if (zw < -0.035 || zw > 0.035) continue;
                }

                // Least-squares plane normal fit in inverse depth: a*xn + b*yn + c = rho (stack solver, zero allocs)
                int mr = clampi(static_cast<int>(v_m / 10.0), 0, 11);
                int mc = clampi(static_cast<int>(u_m / 10.0), 0, 15);
                double nxw = nw[mr][mc][0], nyw = nw[mr][mc][1], nzw = nw[mr][mc][2];
                double nxc = cam_xmat_9[0] * nxw + cam_xmat_9[3] * nyw + cam_xmat_9[6] * nzw;
                double nyc = cam_xmat_9[1] * nxw + cam_xmat_9[4] * nyw + cam_xmat_9[7] * nzw;
                double nzc = cam_xmat_9[2] * nxw + cam_xmat_9[5] * nyw + cam_xmat_9[8] * nzw;

                const double H_reg[6] = {
                    sa.H[0] + 1e-7, sa.H[1], sa.H[2],
                    sa.H[3] + 1e-7, sa.H[4], sa.H[5] + 1e-7
                };
                double abc[3] = {0.0, 0.0, 0.0};
                if (npix >= 7 && solve_sym3x3(H_reg, sa.rhs, abc)) {
                    double px_c = -abc[0], py_c = -abc[1], pz_c = abc[2];
                    double ncn = std::sqrt(px_c * px_c + py_c * py_c + pz_c * pz_c);
                    if (ncn > 1e-5) {
                        px_c /= ncn; py_c /= ncn; pz_c /= ncn;
                        double vr_len = std::sqrt(xn_c * xn_c + yn_c * yn_c + 1.0);
                        double cv = (px_c * (-xn_c) + py_c * (-yn_c) + pz_c) / vr_len;
                        if (cv < 0.0) { px_c = -px_c; py_c = -py_c; pz_c = -pz_c; cv = -cv; }
                        if (cv >= 0.20) {
                            nxc = px_c; nyc = py_c; nzc = pz_c;
                            nxw = cam_xmat_9[0] * nxc + cam_xmat_9[1] * nyc + cam_xmat_9[2] * nzc;
                            nyw = cam_xmat_9[3] * nxc + cam_xmat_9[4] * nyc + cam_xmat_9[5] * nzc;
                            nzw = cam_xmat_9[6] * nxc + cam_xmat_9[7] * nyc + cam_xmat_9[8] * nzc;
                        }
                    }
                }
                if (nzw < -0.15 && zw < 0.06) {
                    nxw = -nxw; nyw = -nyw; nzw = -nzw;
                    nxc = -nxc; nyc = -nyc; nzc = -nzc;
                }

                // 2D image covariance PCA -> exact perspective ray-plane projection onto tangent plane -> (tu, sigma_u, sigma_v)
                double Cuu = std::max(0.60, sa.sum_uu * inv_n - u_m * u_m + 0.0833);
                double Cuv = sa.sum_uv * inv_n - u_m * v_m;
                double Cvv = std::max(0.60, sa.sum_vv * inv_n - v_m * v_m + 0.0833);
                double tr_c = Cuu + Cvv;
                double disc_c = std::sqrt(std::max(0.0, (Cuu - Cvv) * (Cuu - Cvv) + 4.0 * Cuv * Cuv));
                double lam1 = std::max(0.50, 0.5 * (tr_c + disc_c));
                double lam2 = std::max(0.35, 0.5 * (tr_c - disc_c));
                double ang_c = 0.5 * std::atan2(2.0 * Cuv, Cuu - Cvv);
                double eu = std::cos(ang_c), ev = std::sin(ang_c);
                double s1_px = std::sqrt(lam1), s2_px = std::sqrt(lam2);

                // Ray-plane Jacobian maps 1-sigma image offset (du, dv) directly onto the 3D plane (p - p0).n = 0
                double r0_n = xn_c * nxc + yn_c * nyc - nzc;
                if (std::fabs(r0_n) < 0.18) r0_n = (r0_n < 0.0) ? -0.18 : 0.18;
                double inv_r0n = 1.0 / r0_n;
                auto project_offset_world = [&](double du_p, double dv_p, double out_w[3]) {
                    double dxn = du_p * inv_fx;
                    double dyn = -dv_p * inv_fy;
                    double sp_k = (dxn * nxc + dyn * nyc) * inv_r0n;
                    double dcx = d_sp * (dxn - sp_k * xn_c);
                    double dcy = d_sp * (dyn - sp_k * yn_c);
                    double dcz = d_sp * sp_k;
                    out_w[0] = cam_xmat_9[0] * dcx + cam_xmat_9[1] * dcy + cam_xmat_9[2] * dcz;
                    out_w[1] = cam_xmat_9[3] * dcx + cam_xmat_9[4] * dcy + cam_xmat_9[5] * dcz;
                    out_w[2] = cam_xmat_9[6] * dcx + cam_xmat_9[7] * dcy + cam_xmat_9[8] * dcz;
                };
                double dp1_w[3], dp2_w[3];
                project_offset_world(s1_px * eu, s1_px * ev, dp1_w);
                project_offset_world(-s2_px * ev, s2_px * eu, dp2_w);

                // Enforce exact orthogonality to n_w and pick major axis sigma_u >= sigma_v
                double dot1n = dp1_w[0] * nxw + dp1_w[1] * nyw + dp1_w[2] * nzw;
                double g1x = dp1_w[0] - dot1n * nxw, g1y = dp1_w[1] - dot1n * nyw, g1z = dp1_w[2] - dot1n * nzw;
                double dot2n = dp2_w[0] * nxw + dp2_w[1] * nyw + dp2_w[2] * nzw;
                double g2x = dp2_w[0] - dot2n * nxw, g2y = dp2_w[1] - dot2n * nyw, g2z = dp2_w[2] - dot2n * nzw;
                double len1 = std::sqrt(g1x * g1x + g1y * g1y + g1z * g1z);
                double len2 = std::sqrt(g2x * g2x + g2y * g2y + g2z * g2z);

                float su_val = clampf(static_cast<float>(1.55 * len1), 0.0055f, 0.052f);
                float sv_val = clampf(static_cast<float>(1.55 * len2), 0.0050f, 0.040f);
                float tux_w, tuy_w, tuz_w;
                if (len2 > len1 && len2 > 1e-6) {
                    std::swap(su_val, sv_val);
                    tux_w = static_cast<float>(g2x / len2);
                    tuy_w = static_cast<float>(g2y / len2);
                    tuz_w = static_cast<float>(g2z / len2);
                } else if (len1 > 1e-6) {
                    tux_w = static_cast<float>(g1x / len1);
                    tuy_w = static_cast<float>(g1y / len1);
                    tuz_w = static_cast<float>(g1z / len1);
                } else {
                    make_ortho_tangent(static_cast<float>(nxw), static_cast<float>(nyw), static_cast<float>(nzw), tux_w, tuy_w, tuz_w);
                }

                SpCand cand;
                cand.valid = true;
                cand.u = static_cast<float>(u_m);
                cand.v = static_cast<float>(v_m);
                cand.d_sp = static_cast<float>(d_sp);
                cand.xw = static_cast<float>(xw);
                cand.yw = static_cast<float>(yw);
                cand.zw = static_cast<float>(std::max(0.0, zw));
                cand.nx = static_cast<float>(nxw);
                cand.ny = static_cast<float>(nyw);
                cand.nz = static_cast<float>(nzw);
                cand.sigma_u = su_val;
                cand.sigma_v = sv_val;
                cand.tux = tux_w;
                cand.tuy = tuy_w;
                cand.tuz = tuz_w;
                double err_scale = has_opt_depth ? 0.008 : 0.015;
                cand.sigma_z2 = static_cast<float>(std::max(1e-4, std::pow(err_scale * d_sp * d_sp, 2.0)));
                sample_rgb_swatch_2x2_c(rgb_160, cand.u, cand.v, cand.rgb3, cand.sw12);
                if (rgb_160 && npix > 0) {
                    cand.rgb3[0] = static_cast<uint8_t>(clampi((sa.sum_r + (npix >> 1)) / npix, 0, 255));
                    cand.rgb3[1] = static_cast<uint8_t>(clampi((sa.sum_g + (npix >> 1)) / npix, 0, 255));
                    cand.rgb3[2] = static_cast<uint8_t>(clampi((sa.sum_b + (npix >> 1)) / npix, 0, 255));
                }
                sp_cands[sid] = cand;
            }
        }

        // Emit variable-size overlapping 2DGS splat observations with overhang free-space check (`sees_floor`)
        for (int sr = 0; sr < kSpH; ++sr) {
            for (int sc = 0; sc < kSpW; ++sc) {
                int sid = sr * kSpW + sc;
                const auto& c = sp_cands[sid];
                if (!c.valid) continue;

                int sw_contrast = 0;
                for (int k = 0; k < 4; ++k) {
                    const uint8_t* spx = c.sw12 + k * 3;
                    int lc = std::abs(static_cast<int>(spx[0]) - static_cast<int>(c.rgb3[0]))
                           + std::abs(static_cast<int>(spx[1]) - static_cast<int>(c.rgb3[1]))
                           + std::abs(static_cast<int>(spx[2]) - static_cast<int>(c.rgb3[2]));
                    if (lc > sw_contrast) sw_contrast = lc;
                }

                int coplanar_nbs = 0;
                const int dnb[4][2] = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}};
                for (int ni = 0; ni < 4; ++ni) {
                    int nsr = sr + dnb[ni][0];
                    int nsc = sc + dnb[ni][1];
                    if (nsr < 0 || nsr >= kSpH || nsc < 0 || nsc >= kSpW) continue;
                    const auto& nb = sp_cands[nsr * kSpW + nsc];
                    if (!nb.valid) continue;
                    float ndot = c.nx * nb.nx + c.ny * nb.ny + c.nz * nb.nz;
                    if (ndot < 0.92f) continue;
                    float pdist = std::fabs((nb.xw - c.xw) * c.nx + (nb.yw - c.yw) * c.ny + (nb.zw - c.zw) * c.nz);
                    if (pdist > 0.018f) continue;
                    int cdiff = std::abs(static_cast<int>(nb.rgb3[0]) - static_cast<int>(c.rgb3[0]))
                              + std::abs(static_cast<int>(nb.rgb3[1]) - static_cast<int>(c.rgb3[1]))
                              + std::abs(static_cast<int>(nb.rgb3[2]) - static_cast<int>(c.rgb3[2]));
                    if (cdiff <= 58) ++coplanar_nbs;
                }

                float var_mult = 1.0f;
                if (coplanar_nbs == 0 || sw_contrast > 78) {
                    var_mult = 0.88f;
                } else if (coplanar_nbs == 1) {
                    var_mult = 1.00f;
                } else if (coplanar_nbs == 2) {
                    var_mult = 1.10f;
                } else if (coplanar_nbs == 3) {
                    var_mult = 1.22f;
                } else {
                    var_mult = (sw_contrast < 32) ? 1.32f : 1.24f;
                }
                float su_emit = clampf(c.sigma_u * var_mult, 0.0055f, 0.056f);
                float sv_emit = clampf(c.sigma_v * var_mult, 0.0050f, 0.044f);

                bool sees_floor = false;
                if (has_opt_depth && c.zw >= 0.135f && sr < kSpH - 3) {
                    for (int sr_l = sr + 3; sr_l < kSpH; ++sr_l) {
                        const auto& cl = sp_cands[sr_l * kSpW + sc];
                        if (cl.valid && cl.d_sp > c.d_sp + 0.16f && cl.zw < 0.055f) {
                            sees_floor = true;
                            break;
                        }
                    }
                }
                if (sees_floor) {
                    float zb = std::max(0.085f, c.zw - 0.045f);
                    float zt = std::min(0.75f, c.zw + 0.040f);
                    push_static(n_stat, c.xw, c.yw, c.zw, c.sigma_z2, c.rgb3, c.sw12, c.nx, c.ny, c.nz, zb, zt, su_emit, sv_emit, c.tux, c.tuy, c.tuz);
                } else {
                    push_static(n_stat, c.xw, c.yw, c.zw, c.sigma_z2, c.rgb3, c.sw12, c.nx, c.ny, c.nz, 0.0f, c.zw, su_emit, sv_emit, c.tux, c.tuy, c.tuz);
                }
            }
        }
    }

    // Optional 2-Step DfD floor surfel back-projection
    if (enable_dfd && rho_dfd_fused_12x16 && dfd_valid_12x16 && rgb_160) {
        for (int mr = 6; mr < 11; ++mr) {
            double vc = mr * 10.0 + 5.0;
            for (int mc = 1; mc < 15; ++mc) {
                int idx = mr * 16 + mc;
                if (sem_tag_12x16[idx] != 0 || dfd_valid_12x16[idx] == 0) continue;
                double d_opt = clampd(1.0 / std::max(0.35f, rho_dfd_fused_12x16[idx]), 0.26, 1.12);
                double uc = mc * 10.0 + 5.0;
                double xc = (uc - 80.0) / fx_160 * d_opt;
                double yc = -(vc - 60.0) / fy_160 * d_opt;
                double zc = -d_opt;
                double rz = cam_xmat_9[6] * xc + cam_xmat_9[7] * yc + cam_xmat_9[8] * zc;
                if (rz >= -0.025) continue;
                double xw = cam_xpos_3[0] + cam_xmat_9[0] * xc + cam_xmat_9[1] * yc + cam_xmat_9[2] * zc;
                double yw = cam_xpos_3[1] + cam_xmat_9[3] * xc + cam_xmat_9[4] * yc + cam_xmat_9[5] * zc;
                double zw = cam_xpos_3[2] + rz;
                if (zw >= -0.03 && zw <= 0.038) {
                    int uci = clampi(static_cast<int>(std::llround(uc)), 2, 157);
                    int vci = clampi(static_cast<int>(std::llround(vc)), 2, 117);
                    const uint8_t* p0 = rgb_160 + (vci * kW + uci) * 3;
                    rgb3[0] = p0[0]; rgb3[1] = p0[1]; rgb3[2] = p0[2];
                    const uint8_t* s00 = rgb_160 + ((vci - 1) * kW + (uci - 1)) * 3;
                    const uint8_t* s01 = rgb_160 + ((vci - 1) * kW + (uci + 1)) * 3;
                    const uint8_t* s10 = rgb_160 + ((vci + 1) * kW + (uci - 1)) * 3;
                    const uint8_t* s11 = rgb_160 + ((vci + 1) * kW + (uci + 1)) * 3;
                    std::memcpy(sw12 + 0, s00, 3);
                    std::memcpy(sw12 + 3, s01, 3);
                    std::memcpy(sw12 + 6, s10, 3);
                    std::memcpy(sw12 + 9, s11, 3);
                    float zw_pos = static_cast<float>(std::max(0.0, zw));
                    push_static_iso(n_stat, static_cast<float>(xw), static_cast<float>(yw), zw_pos, 0.0025f, rgb3, sw12, 0.0f, 0.0f, 1.0f, 0.0f, zw_pos, 0.044f);
                }
            }
        }
    }

    // 2. Dynamic macroblocks -> Map 2 points + cluster mean
    int n_dyn = 0;
    double dt = std::max(0.02, dt_s);
    double sum_px = 0.0, sum_py = 0.0, sum_pz = 0.0, sum_vx = 0.0, sum_vy = 0.0;
    for (int mr = 0; mr < 12; ++mr) {
        double vm = (mr + 0.5) * 10.0;
        for (int mc = 0; mc < 16; ++mc) {
            int idx = mr * 16 + mc;
            if (sem_tag_12x16[idx] != 1) continue;
            double um = (mc + 0.5) * 10.0;
            double rho_m = std::max(0.55, alpha * rho_lut_12x16[idx] + beta);
            double d_m = std::min(1.50, 1.0 / rho_m);
            double xc = (um - 80.0) / fx_160 * d_m;
            double yc = -(vm - 60.0) / fy_160 * d_m;
            double zc = -d_m;
            double px = cam_xpos_3[0] + cam_xmat_9[0] * xc + cam_xmat_9[1] * yc + cam_xmat_9[2] * zc;
            double py = cam_xpos_3[1] + cam_xmat_9[3] * xc + cam_xmat_9[4] * yc + cam_xmat_9[5] * zc;
            double pz = cam_xpos_3[2] + cam_xmat_9[6] * xc + cam_xmat_9[7] * yc + cam_xmat_9[8] * zc;
            double vx_c = (flow_du_12x16[idx] / (dt * fx_160)) * d_m;
            double vy_c = -(flow_dv_12x16[idx] / (dt * fy_160)) * d_m;
            double vx_w = cam_xmat_9[0] * vx_c + cam_xmat_9[1] * vy_c;
            double vy_w = cam_xmat_9[3] * vx_c + cam_xmat_9[4] * vy_c;
            sum_px += px; sum_py += py; sum_pz += pz; sum_vx += vx_w; sum_vy += vy_w;
            if (n_dyn < max_dyn) {
                float* dfo = out_dyn_f32_6 + n_dyn * 6;
                dfo[0] = static_cast<float>(clampd(px, -1.45, 1.85));
                dfo[1] = static_cast<float>(clampd(py, -2.05, 1.25));
                dfo[2] = static_cast<float>(clampd(pz, 0.02, 0.30));
                dfo[3] = static_cast<float>(clampd(vx_w, -1.2, 1.2));
                dfo[4] = static_cast<float>(clampd(vy_w, -1.2, 1.2));
                dfo[5] = prob_dyn_12x16[idx];
                ++n_dyn;
            }
        }
    }
    int has_dyn_obj = (n_dyn > 0) ? 1 : 0;
    if (has_dyn_obj) {
        double inv_nd = 1.0 / n_dyn;
        out_dyn_obj_6[0] = static_cast<float>(clampd(sum_px * inv_nd, -1.35, 1.75));
        out_dyn_obj_6[1] = static_cast<float>(clampd(sum_py * inv_nd, -1.95, 1.15));
        out_dyn_obj_6[2] = static_cast<float>(clampd(sum_pz * inv_nd, 0.04, 0.30));
        out_dyn_obj_6[3] = static_cast<float>(clampd(sum_vx * inv_nd, -1.2, 1.2));
        out_dyn_obj_6[4] = static_cast<float>(clampd(sum_vy * inv_nd, -1.2, 1.2));
        out_dyn_obj_6[5] = static_cast<float>(n_dyn);
    }
    out_counts_3[0] = n_stat;
    out_counts_3[1] = n_dyn;
    out_counts_3[2] = has_dyn_obj;
}

// =================================================================================================
// 4. True 3D Dense Surfel Mapping (HKUST-Aerial-Robotics/DenseSurfelMapping, Zero Triangles)
//    + Transient C-Space Splat & Binary-Heap Incremental D* Lite
// =================================================================================================

namespace {

constexpr size_t kMaxLocalSurfels = 32768;
constexpr size_t kMaxInactiveSurfels = 262144;

struct SurfelElement {
    float px, py, pz;        // 3D world position (m)
    float nx, ny, nz;        // 3D world unit normal
    float tux, tuy, tuz;     // Principal 3D unit tangent vector on plane perpendicular to n
    float sigma_u, sigma_v;  // Anisotropic 1-sigma Gaussian tangent scales (2*sigma truncation)
    float weight;            // Accumulated precision (1/sigma^2), capped <= 120.0f
    float z_bot_hint;        // Observed patch bottom-Z (m) (>= 0.055f for floating overhang)
    float z_top_hint;        // Observed patch top-Z (m)
    int32_t attach_kf_id;    // Host keyframe ID for O(1) loop-closure deformation
    uint16_t update_times;   // Fusion observation count (< 2 pruned after 5 frames)
    uint16_t last_frame_id;  // Frame counter of last observation
    uint8_t bad_obs;         // Projective Z-buffer free-space violation counter
    uint8_t pinned;          // Explicit obstacle/test anchor exempt from single-ray pruning
    uint8_t cls_id;          // 0=flat, 1=ramp, 2=step, 3=obstacle, 4=overhang
    uint8_t opacity_u8;      // Splat opacity in [0..255]
    uint8_t rgb[3];
    uint8_t swatch_2x2[12];
};

struct KfPose3D {
    float x = 0.0f, y = 0.0f, z = 0.0f, yaw = 0.0f;
    bool valid = false;
};

struct DStarPQNode {
    double k1;
    double k2;
    int li;
    int lj;
    bool operator>(const DStarPQNode& o) const {
        if (k1 != o.k1) return k1 > o.k1;
        if (k2 != o.k2) return k2 > o.k2;
        if (li != o.li) return li > o.li;
        return lj > o.lj;
    }
};

struct CSpaceStamp {
    int dli;
    int dlj;
    double val;
};

inline int wrap_idx(int w, int n) {
    int r = w % n;
    return (r < 0) ? (r + n) : r;
}

inline uint8_t classify_surfel(const SurfelElement& s) {
    if (s.z_bot_hint >= 0.055f) return 4;  // overhang
    float nz_abs = std::fabs(s.nz);
    if (s.pz >= 0.052f || nz_abs < 0.70f) return 3;  // obstacle
    if (s.pz > 0.018f) return 2;  // step
    float slope_deg = std::acos(clampf(nz_abs, 0.0f, 1.0f)) * (180.0f / kPiF);
    if (s.pz > 0.008f || slope_deg > 7.5f) return 1;  // ramp
    return 0;  // flat
}

struct MdSurfelMapHandle {
    int n;
    float res;
    float goal_lead_m;
    float robot_width_m;
    int n2;

    int i_min, i_max, j_min, j_max;
    float center_x = 0.0f, center_y = 0.0f;
    uint16_t frame_counter = 0;
    int total_pruned_outliers = 0;
    int dstar_replan_count = 0;
    int total_deformed_surfels = 0;
    int deform_events = 0;
    std::mutex mtx;

    // HKUST DenseSurfelMapping two-pool surfel storage + keyframe pose table
    std::vector<SurfelElement> local_surfels;
    std::vector<SurfelElement> inactive_surfels;
    std::unordered_map<int32_t, KfPose3D> kf_poses;

    // 80x80 spatial hash buckets over local_surfels for O(1) fusion & neighbor queries
    std::vector<int32_t> bucket_head;
    std::vector<int32_t> surfel_next;
    bool buckets_dirty = false;

    // Internal Map 2 (Dynamic Risk Cone) & Map 3 (Proprioceptive Unresolved Bumps)
    std::vector<float> dyn_occ;
    std::vector<float> dyn_z;
    std::vector<float> dyn_vx;
    std::vector<float> dyn_vy;
    std::vector<float> dyn_risk;
    std::vector<int32_t> dyn_tag_i;
    std::vector<int32_t> dyn_tag_j;

    std::vector<float> obs_unres;
    std::vector<float> obs_z;
    std::vector<int32_t> obs_tag_i;
    std::vector<int32_t> obs_tag_j;

    std::vector<CSpaceStamp> cspace_stamps;

    // Persistent D* Lite state
    std::vector<double> dstar_g;
    std::vector<double> dstar_rhs;
    std::vector<double> dstar_prev_cost;
    std::priority_queue<DStarPQNode, std::vector<DStarPQNode>, std::greater<DStarPQNode>> pq;
    double dstar_km = 0.0;
    bool has_last_start = false;
    int last_s_li = 0, last_s_lj = 0;
    int goal_world_i = -999999, goal_world_j = -999999;
    bool has_win_origin = false;
    int win_origin_i = 0, win_origin_j = 0;

    // Transient C-space planning grids (zero persistent 2.5D terrain)
    std::vector<uint8_t> has_floor_grid;
    std::vector<float> z_floor_grid;
    std::vector<float> floor_w_grid;
    std::vector<uint8_t> stixel_v_grid;
    std::vector<float> ceil_zmin_grid;
    std::vector<float> obs_zmax_grid;
    std::vector<float> risk_grid;
    std::vector<float> obs3_grid;
    std::vector<uint8_t> overhang_blocked_mask;
    std::vector<uint8_t> crouch_zone_mask;
    std::vector<float> dz_grid;
    std::vector<uint8_t> raw_obs_mask;
    std::vector<double> cspace_grid;
    std::vector<double> cost_grid;
    std::vector<uint8_t> touched_mark;
    std::vector<int> touched_list;
    std::vector<uint8_t> visited_trace;

    // Pure Truncated 2DGS Splat & Plan output buffers (ZERO triangles)
    // Per world splat:
    //   world_surfels_f32 (M x 15): px, py, pz, nx, ny, nz, sigma_u, sigma_v, tux, tuy, tuz, z_bot, z_top, hc_val, dyn_risk
    //   world_surfels_u8  (M x 19): cls_id, has_hc, update_times_clamped, opacity_u8, rgb[3], swatch_2x2[12]
    //   world_surfels_kf  (M)     : attach_kf_id
    // Per camera-projected splat:
    //   cam_surfels_f32   (Mc x 5): u_px, v_px, rx_px, ry_px, rot_rad
    //   cam_surfels_widx  (Mc)    : index into world_surfels
    std::vector<float> world_surfels_f32;
    std::vector<uint8_t> world_surfels_u8;
    std::vector<int32_t> world_surfels_kf;
    std::vector<float> cam_surfels_f32;
    std::vector<int32_t> cam_surfels_widx;
    std::vector<float> path_xyz_f32;
    std::vector<float> path_uv_f32;

    // Export transient C-space summary & Map 2 / Map 3 buffers
    std::vector<float> active_cells_f32;
    std::vector<uint8_t> active_cells_u8;
    std::vector<float> dyn_cells_f32;
    std::vector<float> obs3_cells_f32;

    MdSurfelMapHandle(int n_, float res_, float goal_lead_, float width_)
        : n(n_), res(res_), goal_lead_m(goal_lead_), robot_width_m(width_), n2(n_ * n_) {
        i_min = -n / 2;
        i_max = i_min + n - 1;
        j_min = -n / 2;
        j_max = j_min + n - 1;

        double r_hard = 0.5 * width_;
        double r_soft = r_hard + 0.06;
        int rad = static_cast<int>(std::ceil(r_soft / res_));
        for (int dli = -rad; dli <= rad; ++dli) {
            for (int dlj = -rad; dlj <= rad; ++dlj) {
                double dist_m = std::hypot(static_cast<double>(dli), static_cast<double>(dlj)) * res_;
                if (dist_m <= r_hard + 0.005) {
                    cspace_stamps.push_back({dli, dlj, 78.0});
                } else if (dist_m <= r_soft) {
                    double frac = std::max(0.0, 1.0 - (dist_m - r_hard) / std::max(1e-4, r_soft - r_hard));
                    double val = 28.0 * (frac * frac);
                    if (val > 0.05) cspace_stamps.push_back({dli, dlj, val});
                }
            }
        }

        local_surfels.reserve(kMaxLocalSurfels);
        inactive_surfels.reserve(16384);
        bucket_head.assign(n2, -1);
        surfel_next.reserve(kMaxLocalSurfels);

        dyn_occ.assign(n2, 0.0f);
        dyn_z.assign(n2, 0.0f);
        dyn_vx.assign(n2, 0.0f);
        dyn_vy.assign(n2, 0.0f);
        dyn_risk.assign(n2, 0.0f);
        dyn_tag_i.assign(n2, -999999);
        dyn_tag_j.assign(n2, -999999);

        obs_unres.assign(n2, 0.0f);
        obs_z.assign(n2, 0.0f);
        obs_tag_i.assign(n2, -999999);
        obs_tag_j.assign(n2, -999999);

        dstar_g.assign(n2, 1e9);
        dstar_rhs.assign(n2, 1e9);
        dstar_prev_cost.assign(n2, 0.0);

        has_floor_grid.resize(n2);
        z_floor_grid.resize(n2);
        floor_w_grid.resize(n2);
        stixel_v_grid.resize(n2);
        ceil_zmin_grid.resize(n2);
        obs_zmax_grid.resize(n2);
        risk_grid.resize(n2);
        obs3_grid.resize(n2);
        overhang_blocked_mask.resize(n2);
        crouch_zone_mask.resize(n2);
        dz_grid.resize(n2);
        raw_obs_mask.resize(n2);
        cspace_grid.resize(n2);
        cost_grid.resize(n2);
        touched_mark.resize(n2, 0);
        touched_list.reserve(1024);
        visited_trace.resize(n2, 0);

        world_surfels_f32.reserve(kMaxLocalSurfels * 15);
        world_surfels_u8.reserve(kMaxLocalSurfels * 19);
        world_surfels_kf.reserve(kMaxLocalSurfels);
        cam_surfels_f32.reserve(4096 * 5);
        cam_surfels_widx.reserve(4096);
        path_xyz_f32.reserve(512 * 3);
        path_uv_f32.reserve(512 * 2);
        active_cells_f32.reserve(n2 * 6);
        active_cells_u8.reserve(n2 * 3);
        dyn_cells_f32.reserve(1024 * 7);
        obs3_cells_f32.reserve(256 * 4);
    }

    void rebuild_buckets() {
        std::fill(bucket_head.begin(), bucket_head.end(), -1);
        const int ns = static_cast<int>(local_surfels.size());
        surfel_next.assign(ns, -1);
        for (int i = 0; i < ns; ++i) {
            int li = clampi(floor_div_m(local_surfels[i].px, res) - i_min, 0, n - 1);
            int lj = clampi(floor_div_m(local_surfels[i].py, res) - j_min, 0, n - 1);
            int b = li * n + lj;
            surfel_next[i] = bucket_head[b];
            bucket_head[b] = i;
        }
        buckets_dirty = false;
    }
};

}  // namespace

MD_API void* md_surfel_create(int n_grid, float res, float goal_lead_m, float robot_width_m) {
    return new MdSurfelMapHandle(n_grid, res, goal_lead_m, robot_width_m);
}

MD_API void md_surfel_destroy(void* handle) {
    delete static_cast<MdSurfelMapHandle*>(handle);
}

MD_API int md_surfel_maintain_local(
    void* handle,
    float duck_x, float duck_y, float gdir_x, float gdir_y, float dt_s,
    int kf_id, float duck_yaw,
    float* out_bounds_6,
    int* out_stats_4
) {
    auto* h = static_cast<MdSurfelMapHandle*>(handle);
    if (!h) return 0;
    std::lock_guard<std::mutex> lk(h->mtx);
    const int n = h->n;
    const float res = h->res;
    h->frame_counter += 1;

    if (kf_id >= 0) {
        auto& kp = h->kf_poses[kf_id];
        if (!kp.valid) {
            kp = {duck_x, duck_y, 0.0f, duck_yaw, true};
        }
    }

    float gnorm = std::hypot(gdir_x, gdir_y);
    float gx = (gnorm > 1e-4f) ? (gdir_x / gnorm) : 1.0f;
    float gy = (gnorm > 1e-4f) ? (gdir_y / gnorm) : 0.0f;
    float cx = duck_x + h->goal_lead_m * gx;
    float cy = duck_y + h->goal_lead_m * gy;
    h->center_x = cx;
    h->center_y = cy;

    int ci = floor_div_m(cx, res);
    int cj = floor_div_m(cy, res);
    h->i_min = ci - (n / 2);
    h->i_max = h->i_min + n - 1;
    h->j_min = cj - (n / 2);
    h->j_max = h->j_min + n - 1;

    const int i_min = h->i_min, i_max = h->i_max, j_min = h->j_min, j_max = h->j_max;
    const float x_min = i_min * res, x_max = (i_max + 1) * res;
    const float y_min = j_min * res, y_max = (j_max + 1) * res;

    // 1. Prune single-observation noise after 5 frames & move out-of-window mature surfels to inactive pool
    int n_pruned_now = 0;
    size_t write_idx = 0;
    for (size_t i = 0; i < h->local_surfels.size(); ++i) {
        const auto& s = h->local_surfels[i];
        int age = static_cast<int>(h->frame_counter) - static_cast<int>(s.last_frame_id);
        if (!s.pinned && s.update_times < 2 && age > 5) {
            ++n_pruned_now;
            continue;
        }
        bool in_win = (s.px >= x_min && s.px <= x_max && s.py >= y_min && s.py <= y_max);
        if (!in_win) {
            if (s.update_times >= 2 || s.pinned) {
                h->inactive_surfels.push_back(s);
            } else {
                ++n_pruned_now;
            }
            continue;
        }
        if (write_idx != i) h->local_surfels[write_idx] = s;
        ++write_idx;
    }
    h->local_surfels.resize(write_idx);
    h->total_pruned_outliers += n_pruned_now;

    // Cap inactive room pool at 65,536 splats (evict oldest entries if needed)
    if (h->inactive_surfels.size() > kMaxInactiveSurfels) {
        size_t excess = h->inactive_surfels.size() - kMaxInactiveSurfels;
        h->inactive_surfels.erase(h->inactive_surfels.begin(), h->inactive_surfels.begin() + excess);
    }

    // 2. Reactivate returning splats from inactive pool if duck re-enters mapped area
    if (!h->inactive_surfels.empty()) {
        size_t iw = 0;
        for (size_t i = 0; i < h->inactive_surfels.size(); ++i) {
            const auto& s = h->inactive_surfels[i];
            if (s.px >= x_min && s.px <= x_max && s.py >= y_min && s.py <= y_max && h->local_surfels.size() < kMaxLocalSurfels) {
                h->local_surfels.push_back(s);
            } else {
                if (iw != i) h->inactive_surfels[iw] = s;
                ++iw;
            }
        }
        h->inactive_surfels.resize(iw);
    }

    // 3. Decay Map 2 (dynamic) & cull out-of-window Map 2 / Map 3 cells
    const float decay = (dt_s > 0.0f) ? std::exp(-std::max(0.01f, dt_s) / 0.28f) : 1.0f;
    if (dt_s > 0.0f) {
        for (int idx = 0; idx < h->n2; ++idx) {
            float docc = h->dyn_occ[idx] * decay;
            h->dyn_occ[idx] = docc;
            int di = h->dyn_tag_i[idx], dj = h->dyn_tag_j[idx];
            if (docc < 0.06f || di < i_min || di > i_max || dj < j_min || dj > j_max) {
                h->dyn_occ[idx] = 0.0f;
                h->dyn_z[idx] = 0.0f;
                h->dyn_vx[idx] = 0.0f;
                h->dyn_vy[idx] = 0.0f;
            }
            float uocc = h->obs_unres[idx];
            int oi = h->obs_tag_i[idx], oj = h->obs_tag_j[idx];
            if (uocc < 0.05f || oi < i_min || oi > i_max || oj < j_min || oj > j_max) {
                h->obs_unres[idx] = 0.0f;
                h->obs_z[idx] = 0.0f;
            }
        }
    }

    // 4. Rebuild buckets and ensure immediate stance floor surfel pad under the duck's feet
    h->rebuild_buckets();
    int iduck_l = clampi(floor_div_m(duck_x, res) - i_min, 0, n - 1);
    int jduck_l = clampi(floor_div_m(duck_y, res) - j_min, 0, n - 1);
    bool has_foot_floor = false;
    for (int dli = -1; dli <= 1 && !has_foot_floor; ++dli) {
        int li = clampi(iduck_l + dli, 0, n - 1);
        for (int dlj = -1; dlj <= 1; ++dlj) {
            int lj = clampi(jduck_l + dlj, 0, n - 1);
            for (int si = h->bucket_head[li * n + lj]; si >= 0; si = h->surfel_next[si]) {
                const auto& sf = h->local_surfels[si];
                if (sf.z_bot_hint < 0.055f && sf.pz < 0.055f && std::hypot(sf.px - duck_x, sf.py - duck_y) <= 0.06f) {
                    has_foot_floor = true;
                    break;
                }
            }
            if (has_foot_floor) break;
        }
    }
    if (!has_foot_floor) {
        SurfelElement foot_sf{};
        foot_sf.px = duck_x;
        foot_sf.py = duck_y;
        foot_sf.pz = 0.0f;
        foot_sf.nx = 0.0f;
        foot_sf.ny = 0.0f;
        foot_sf.nz = 1.0f;
        foot_sf.tux = std::cos(duck_yaw);
        foot_sf.tuy = std::sin(duck_yaw);
        foot_sf.tuz = 0.0f;
        foot_sf.sigma_u = 0.032f;
        foot_sf.sigma_v = 0.032f;
        foot_sf.weight = 12.0f;
        foot_sf.z_bot_hint = 0.0f;
        foot_sf.z_top_hint = 0.0f;
        foot_sf.attach_kf_id = (kf_id >= 0) ? kf_id : 0;
        foot_sf.update_times = 2;
        foot_sf.last_frame_id = h->frame_counter;
        foot_sf.bad_obs = 0;
        foot_sf.pinned = 1;
        foot_sf.cls_id = 0;
        foot_sf.opacity_u8 = 235;
        foot_sf.rgb[0] = 42; foot_sf.rgb[1] = 74; foot_sf.rgb[2] = 86;
        const uint8_t sw[12] = {58, 114, 138, 32, 72, 92, 34, 76, 96, 64, 126, 152};
        std::memcpy(foot_sf.swatch_2x2, sw, 12);
        int new_idx = static_cast<int>(h->local_surfels.size());
        h->local_surfels.push_back(foot_sf);
        int b = iduck_l * n + jduck_l;
        h->surfel_next.push_back(h->bucket_head[b]);
        h->bucket_head[b] = new_idx;
    }

    if (out_bounds_6) {
        out_bounds_6[0] = cx;
        out_bounds_6[1] = cy;
        out_bounds_6[2] = x_min;
        out_bounds_6[3] = x_max;
        out_bounds_6[4] = y_min;
        out_bounds_6[5] = y_max;
    }
    if (out_stats_4) {
        out_stats_4[0] = static_cast<int>(h->local_surfels.size());
        out_stats_4[1] = static_cast<int>(h->inactive_surfels.size());
        out_stats_4[2] = h->total_pruned_outliers;
        out_stats_4[3] = h->dstar_replan_count;
    }
    return n_pruned_now;
}

MD_API void md_surfel_fuse_observations(
    void* handle,
    int kf_id,
    int has_cam,
    int has_opt_depth,
    const double* cam_xpos_3,
    const double* cam_xmat_9,
    double fx_160,
    double fy_160,
    int n_pts,
    const float* pts_f32_14,
    const uint8_t* pts_u8_15,
    int n_excl,
    const float* excl_xy_2,
    int init_mature
) {
    auto* h = static_cast<MdSurfelMapHandle*>(handle);
    if (!h) return;
    std::lock_guard<std::mutex> lk(h->mtx);
    const int n = h->n;
    const float res = h->res;
    const int i_min = h->i_min, i_max = h->i_max, j_min = h->j_min, j_max = h->j_max;

    if (kf_id >= 0 && h->kf_poses.find(kf_id) == h->kf_poses.end()) {
        h->kf_poses[kf_id] = {0.0f, 0.0f, 0.0f, 0.0f, true};
    }
    if (h->buckets_dirty) h->rebuild_buckets();

    // 1. Projective Z-buffer free-space violation culling (DenseSurfelMapping outlier removal)
    // Only run when metric camera optical depth is available (`has_opt_depth`) and never erase overhangs via floor rays.
    if (has_cam && has_opt_depth && cam_xpos_3 && cam_xmat_9 && n_pts > 0) {
        const double r00 = cam_xmat_9[0], r01 = cam_xmat_9[3], r02 = cam_xmat_9[6];
        const double r10 = cam_xmat_9[1], r11 = cam_xmat_9[4], r12 = cam_xmat_9[7];
        const double r20 = cam_xmat_9[2], r21 = cam_xmat_9[5], r22 = cam_xmat_9[8];
        const double cx0 = cam_xpos_3[0], cy0 = cam_xpos_3[1], cz0 = cam_xpos_3[2];

        float meas_zmin[1200];
        std::fill(meas_zmin, meas_zmin + 1200, 999.0f);
        for (int p = 0; p < n_pts; ++p) {
            const float* pf = pts_f32_14 + p * 14;
            double rx = pf[0] - cx0, ry = pf[1] - cy0, rz = pf[2] - cz0;
            double d = -(r20 * rx + r21 * ry + r22 * rz);
            if (d < 0.14 || d > 2.85) continue;
            double px = r00 * rx + r01 * ry + r02 * rz;
            double py = r10 * rx + r11 * ry + r12 * rz;
            int bu = static_cast<int>((80.0 + fx_160 * (px / d)) / 4.0);
            int bv = static_cast<int>((60.0 - fy_160 * (py / d)) / 4.0);
            if (bu >= 0 && bu < 40 && bv >= 0 && bv < 30) {
                float df = static_cast<float>(d);
                if (df < meas_zmin[bv * 40 + bu]) meas_zmin[bv * 40 + bu] = df;
            }
        }
        bool any_culled = false;
        size_t widx = 0;
        for (size_t i = 0; i < h->local_surfels.size(); ++i) {
            auto s = h->local_surfels[i];
            if (!s.pinned && s.z_bot_hint < 0.055f) {
                double rx = s.px - cx0, ry = s.py - cy0, rz = s.pz - cz0;
                double ds = -(r20 * rx + r21 * ry + r22 * rz);
                if (ds >= 0.16 && ds <= 2.70) {
                    double px = r00 * rx + r01 * ry + r02 * rz;
                    double py = r10 * rx + r11 * ry + r12 * rz;
                    int bu = static_cast<int>((80.0 + fx_160 * (px / ds)) / 4.0);
                    int bv = static_cast<int>((60.0 - fy_160 * (py / ds)) / 4.0);
                    if (bu >= 0 && bu < 40 && bv >= 0 && bv < 30) {
                        float dm = meas_zmin[bv * 40 + bu];
                        if (dm < 900.0f && dm > static_cast<float>(ds) + 0.12f) {
                            s.bad_obs += 1;
                            if (s.bad_obs >= 3 && s.update_times < 3) {
                                any_culled = true;
                                h->total_pruned_outliers += 1;
                                continue;
                            }
                        }
                    }
                }
            }
            if (widx != i) h->local_surfels[widx] = s;
            ++widx;
        }
        if (any_culled) {
            h->local_surfels.resize(widx);
            h->rebuild_buckets();
        }
    }

    static const uint8_t default_rgb[3] = {88, 128, 148};
    static const uint8_t default_sw[12] = {58, 114, 138, 32, 72, 92, 34, 76, 96, 64, 126, 152};

    // 2. Spatial-bucketed Bayesian Kalman fusion & new 2DGS splat creation (tighter 0.022 m merge radius)
    for (int p = 0; p < n_pts; ++p) {
        const float* pf = pts_f32_14 + p * 14;
        float xw = pf[0], yw = pf[1], zw = pf[2], sigma_z2 = pf[3];
        if (n_excl > 0 && zw >= 0.060f) {
            bool skip = false;
            for (int e = 0; e < n_excl; ++e) {
                if (std::hypot(xw - excl_xy_2[e * 2], yw - excl_xy_2[e * 2 + 1]) <= 0.16f) {
                    skip = true;
                    break;
                }
            }
            if (skip) continue;
        }
        float nx_in = pf[4], ny_in = pf[5], nz_in = pf[6];
        float nn_in = std::sqrt(nx_in * nx_in + ny_in * ny_in + nz_in * nz_in);
        if (nn_in > 1e-5f) {
            nx_in /= nn_in; ny_in /= nn_in; nz_in /= nn_in;
        } else {
            nx_in = 0.0f; ny_in = 0.0f; nz_in = (zw < 0.055f) ? 1.0f : 0.25f;
        }
        float z_bot_in = pf[7];
        float z_top_in = std::max(zw, pf[8]);
        float su_in = clampf(pf[9], 0.005f, 0.056f);
        float sv_in = clampf(pf[10], 0.005f, 0.044f);
        float tux_in = pf[11], tuy_in = pf[12], tuz_in = pf[13];
        float tdot = tux_in * nx_in + tuy_in * ny_in + tuz_in * nz_in;
        tux_in -= tdot * nx_in; tuy_in -= tdot * ny_in; tuz_in -= tdot * nz_in;
        float tn_in = std::sqrt(tux_in * tux_in + tuy_in * tuy_in + tuz_in * tuz_in);
        if (tn_in > 1e-4f) {
            tux_in /= tn_in; tuy_in /= tn_in; tuz_in /= tn_in;
        } else {
            make_ortho_tangent(nx_in, ny_in, nz_in, tux_in, tuy_in, tuz_in);
        }

        const bool in_oh = (z_bot_in >= 0.055f);
        float zb_eff = in_oh ? std::max(0.055f, std::min(zw, z_bot_in)) : 0.0f;
        float zt_eff = in_oh ? std::max({zw, z_top_in, zb_eff + 0.03f}) : std::max(0.0f, z_top_in);
        const uint8_t* rgb_3 = pts_u8_15 ? (pts_u8_15 + p * 15) : default_rgb;
        const uint8_t* sw_2x2 = pts_u8_15 ? (pts_u8_15 + p * 15 + 3) : default_sw;

        int iw = floor_div_m(xw, res);
        int jw = floor_div_m(yw, res);
        if (iw < i_min || iw > i_max || jw < j_min || jw > j_max) {
            // Preserve out-of-window steep wall/structure 2DGS splats in `inactive_surfels` for long-range Surfel-ICP
            float hn2 = nx_in * nx_in + ny_in * ny_in;
            if (hn2 >= 0.16f && (zw >= 0.04f || z_bot_in >= 0.055f) &&
                h->inactive_surfels.size() < kMaxInactiveSurfels) {
                bool dup = false;
                size_t check_start = (h->inactive_surfels.size() > 96) ? (h->inactive_surfels.size() - 96) : 0;
                for (size_t ii = check_start; ii < h->inactive_surfels.size(); ++ii) {
                    const auto& isf = h->inactive_surfels[ii];
                    float dx = isf.px - xw, dy = isf.py - yw, dz = isf.pz - zw;
                    if (dx * dx + dy * dy + dz * dz < (0.035f * 0.035f) &&
                        (isf.nx * nx_in + isf.ny * ny_in + isf.nz * nz_in) >= 0.70f) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) {
                    SurfelElement sf{};
                    sf.px = xw; sf.py = yw; sf.pz = std::max(0.0f, zw);
                    sf.nx = nx_in; sf.ny = ny_in; sf.nz = nz_in;
                    sf.tux = tux_in; sf.tuy = tuy_in; sf.tuz = tuz_in;
                    sf.sigma_u = su_in; sf.sigma_v = sv_in;
                    sf.weight = clampf(1.0f / std::max(1e-4f, sigma_z2), 1.0f, 32.0f);
                    sf.z_bot_hint = zb_eff;
                    sf.z_top_hint = zt_eff;
                    sf.attach_kf_id = kf_id;
                    sf.update_times = 2;
                    sf.last_frame_id = h->frame_counter;
                    sf.bad_obs = 0;
                    sf.pinned = init_mature ? 1 : 0;
                    sf.cls_id = classify_surfel(sf);
                    sf.opacity_u8 = 224;
                    std::memcpy(sf.rgb, rgb_3, 3);
                    std::memcpy(sf.swatch_2x2, sw_2x2, 12);
                    h->inactive_surfels.push_back(sf);
                }
            }
            continue;
        }
        int li = iw - i_min;
        int lj = jw - j_min;

        float geom_sig = std::sqrt(su_in * sv_in);
        float merge_rad = clampf(0.72f * geom_sig, 0.015f, 0.030f);
        int best_idx = -1;
        float best_d2 = merge_rad * merge_rad;
        int br = (merge_rad > res) ? 2 : 1;
        for (int dli = -br; dli <= br; ++dli) {
            int nli = li + dli;
            if (nli < 0 || nli >= n) continue;
            for (int dlj = -br; dlj <= br; ++dlj) {
                int nlj = lj + dlj;
                if (nlj < 0 || nlj >= n) continue;
                for (int si = h->bucket_head[nli * n + nlj]; si >= 0; si = h->surfel_next[si]) {
                    const auto& sf = h->local_surfels[si];
                    if ((sf.z_bot_hint >= 0.055f) != in_oh) continue;
                    float dz = sf.pz - zw;
                    if (std::fabs(dz) > std::max(0.030f, merge_rad)) continue;
                    float dx = sf.px - xw, dy = sf.py - yw;
                    float d2 = dx * dx + dy * dy + dz * dz;
                    if (d2 >= best_d2) continue;
                    if (std::fabs((xw - sf.px) * sf.nx + (yw - sf.py) * sf.ny + (zw - sf.pz) * sf.nz) > 0.018f) continue;
                    if (d2 > (0.016f * 0.016f)) {
                        int cdiff = std::abs(static_cast<int>(sf.rgb[0]) - static_cast<int>(rgb_3[0]))
                                  + std::abs(static_cast<int>(sf.rgb[1]) - static_cast<int>(rgb_3[1]))
                                  + std::abs(static_cast<int>(sf.rgb[2]) - static_cast<int>(rgb_3[2]));
                        if (cdiff > 38) continue;
                    }
                    float ndot = sf.nx * nx_in + sf.ny * ny_in + sf.nz * nz_in;
                    if (ndot >= 0.45f || (sf.pz < 0.05f && zw < 0.05f)) {
                        best_d2 = d2;
                        best_idx = si;
                    }
                }
            }
        }

        float w_in = clampf(1.0f / std::max(1e-4f, sigma_z2), 1.0f, 32.0f);
        if (best_idx >= 0) {
            auto& sf = h->local_surfels[best_idx];
            float w_old = sf.weight;
            float k = clampf(w_in / (w_old + w_in), 0.16f, 0.80f);
            float dx_m = xw - sf.px;
            float dy_m = yw - sf.py;
            float dz_m = zw - sf.pz;
            float new_px = sf.px + k * dx_m;
            float new_py = sf.py + k * dy_m;
            float new_pz = sf.pz + k * dz_m;

            int old_b = clampi(floor_div_m(sf.px, res) - i_min, 0, n - 1) * n
                      + clampi(floor_div_m(sf.py, res) - j_min, 0, n - 1);
            int new_b = clampi(floor_div_m(new_px, res) - i_min, 0, n - 1) * n
                      + clampi(floor_div_m(new_py, res) - j_min, 0, n - 1);
            sf.px = new_px;
            sf.py = new_py;
            sf.pz = new_pz;
            if (old_b != new_b) h->buckets_dirty = true;

            float fnx = (1.0f - k) * sf.nx + k * nx_in;
            float fny = (1.0f - k) * sf.ny + k * ny_in;
            float fnz = (1.0f - k) * sf.nz + k * nz_in;
            float fnn = std::sqrt(fnx * fnx + fny * fny + fnz * fnz) + 1e-9f;
            sf.nx = fnx / fnn;
            sf.ny = fny / fnn;
            sf.nz = fnz / fnn;

            if (sf.tux * tux_in + sf.tuy * tuy_in + sf.tuz * tuz_in < 0.0f) {
                tux_in = -tux_in; tuy_in = -tuy_in; tuz_in = -tuz_in;
            }
            float ftx = (1.0f - k) * sf.tux + k * tux_in;
            float fty = (1.0f - k) * sf.tuy + k * tuy_in;
            float ftz = (1.0f - k) * sf.tuz + k * tuz_in;
            float ft_dot = ftx * sf.nx + fty * sf.ny + ftz * sf.nz;
            ftx -= ft_dot * sf.nx; fty -= ft_dot * sf.ny; ftz -= ft_dot * sf.nz;
            float ftn = std::sqrt(ftx * ftx + fty * fty + ftz * ftz);
            if (ftn > 1e-4f) {
                sf.tux = ftx / ftn; sf.tuy = fty / ftn; sf.tuz = ftz / ftn;
            } else {
                make_ortho_tangent(sf.nx, sf.ny, sf.nz, sf.tux, sf.tuy, sf.tuz);
            }
            float du_m = std::fabs(dx_m * sf.tux + dy_m * sf.tuy + dz_m * sf.tuz);
            float tvx_f = sf.ny * sf.tuz - sf.nz * sf.tuy;
            float tvy_f = sf.nz * sf.tux - sf.nx * sf.tuz;
            float tvz_f = sf.nx * sf.tuy - sf.ny * sf.tux;
            float dv_m = std::fabs(dx_m * tvx_f + dy_m * tvy_f + dz_m * tvz_f);
            float target_su = std::max(su_in, 0.55f * du_m + 0.82f * su_in);
            float target_sv = std::max(sv_in, 0.55f * dv_m + 0.82f * sv_in);
            sf.sigma_u = clampf(0.68f * sf.sigma_u + 0.32f * target_su, 0.0055f, 0.056f);
            sf.sigma_v = clampf(0.68f * sf.sigma_v + 0.32f * target_sv, 0.0050f, 0.044f);
            sf.weight = std::min(120.0f, w_old + w_in);
            sf.z_bot_hint = in_oh ? std::min(sf.z_bot_hint, zb_eff) : 0.0f;
            sf.z_top_hint = std::max(sf.z_top_hint, zt_eff);
            sf.update_times = static_cast<uint16_t>(std::min(65000, static_cast<int>(sf.update_times) + 1));
            sf.last_frame_id = h->frame_counter;
            sf.bad_obs = 0;
            if (init_mature) sf.pinned = 1;
            sf.opacity_u8 = static_cast<uint8_t>(sf.pinned ? 248 : std::min(250, 178 + 24 * static_cast<int>(sf.update_times)));
            sf.cls_id = classify_surfel(sf);
            for (int c = 0; c < 3; ++c) sf.rgb[c] = float_to_u8(0.70f * sf.rgb[c] + 0.30f * rgb_3[c]);
            for (int c = 0; c < 12; ++c) sf.swatch_2x2[c] = float_to_u8(0.70f * sf.swatch_2x2[c] + 0.30f * sw_2x2[c]);
        } else {
            if (h->local_surfels.size() >= kMaxLocalSurfels) {
                size_t wi = 0;
                int dropped = 0;
                for (size_t i = 0; i < h->local_surfels.size(); ++i) {
                    const auto& sf = h->local_surfels[i];
                    if (dropped < 1024 && !sf.pinned && sf.cls_id == 0 && (sf.update_times < 3 || (i & 1) == 0)) {
                        ++dropped;
                        continue;
                    }
                    if (wi != i) h->local_surfels[wi] = sf;
                    ++wi;
                }
                h->local_surfels.resize(wi);
                h->rebuild_buckets();
            }
            SurfelElement sf{};
            sf.px = xw; sf.py = yw; sf.pz = std::max(0.0f, zw);
            sf.nx = nx_in; sf.ny = ny_in; sf.nz = nz_in;
            sf.tux = tux_in; sf.tuy = tuy_in; sf.tuz = tuz_in;
            sf.sigma_u = su_in; sf.sigma_v = sv_in;
            sf.weight = w_in;
            sf.z_bot_hint = zb_eff;
            sf.z_top_hint = zt_eff;
            sf.attach_kf_id = kf_id;
            sf.update_times = init_mature ? 2 : 1;
            sf.last_frame_id = h->frame_counter;
            sf.bad_obs = 0;
            sf.pinned = init_mature ? 1 : 0;
            sf.cls_id = classify_surfel(sf);
            sf.opacity_u8 = init_mature ? 248 : 196;
            std::memcpy(sf.rgb, rgb_3, 3);
            std::memcpy(sf.swatch_2x2, sw_2x2, 12);
            int new_idx = static_cast<int>(h->local_surfels.size());
            h->local_surfels.push_back(sf);
            int b = li * n + lj;
            h->surfel_next.push_back(h->bucket_head[b]);
            h->bucket_head[b] = new_idx;
        }
    }
}

MD_API int md_surfel_deform_poses(
    void* handle, int n_poses, const int32_t* kf_ids, const float* poses_xyzyaw_4
) {
    auto* h = static_cast<MdSurfelMapHandle*>(handle);
    if (!h || !kf_ids || !poses_xyzyaw_4 || n_poses <= 0) return 0;
    std::lock_guard<std::mutex> lk(h->mtx);

    struct DeltaTf {
        float ox, oy, oz, nx, ny, nz, c, s;
    };
    std::unordered_map<int32_t, DeltaTf> deltas;
    for (int i = 0; i < n_poses; ++i) {
        int32_t kid = kf_ids[i];
        const float* np = poses_xyzyaw_4 + i * 4;
        auto it = h->kf_poses.find(kid);
        if (it == h->kf_poses.end() || !it->second.valid) {
            h->kf_poses[kid] = {np[0], np[1], np[2], np[3], true};
            continue;
        }
        KfPose3D& op = it->second;
        double dth = wrap_angle_d(static_cast<double>(np[3]) - static_cast<double>(op.yaw));
        if (std::fabs(np[0] - op.x) > 1e-5f || std::fabs(np[1] - op.y) > 1e-5f ||
            std::fabs(np[2] - op.z) > 1e-5f || std::fabs(dth) > 1e-5) {
            deltas[kid] = {
                op.x, op.y, op.z,
                np[0], np[1], np[2],
                static_cast<float>(std::cos(dth)), static_cast<float>(std::sin(dth))
            };
            op = {np[0], np[1], np[2], np[3], true};
        }
    }
    if (deltas.empty()) return 0;

    int deformed = 0;
    auto apply_pool = [&](std::vector<SurfelElement>& pool) {
        for (auto& sf : pool) {
            auto it = deltas.find(sf.attach_kf_id);
            if (it == deltas.end()) continue;
            const auto& d = it->second;
            float rx = sf.px - d.ox, ry = sf.py - d.oy;
            sf.px = d.nx + d.c * rx - d.s * ry;
            sf.py = d.ny + d.s * rx + d.c * ry;
            float dz = d.nz - d.oz;
            sf.pz += dz;
            if (sf.z_bot_hint >= 0.055f) sf.z_bot_hint += dz;
            sf.z_top_hint += dz;
            float rnx = sf.nx, rny = sf.ny;
            sf.nx = d.c * rnx - d.s * rny;
            sf.ny = d.s * rnx + d.c * rny;
            float rtx = sf.tux, rty = sf.tuy;
            sf.tux = d.c * rtx - d.s * rty;
            sf.tuy = d.s * rtx + d.c * rty;
            ++deformed;
        }
    };
    apply_pool(h->local_surfels);
    apply_pool(h->inactive_surfels);
    if (deformed > 0) {
        const float res = h->res;
        const float x_min = h->i_min * res, x_max = (h->i_max + 1) * res;
        const float y_min = h->j_min * res, y_max = (h->j_max + 1) * res;

        size_t lw = 0;
        for (size_t i = 0; i < h->local_surfels.size(); ++i) {
            const auto& s = h->local_surfels[i];
            bool in_win = (s.px >= x_min && s.px <= x_max && s.py >= y_min && s.py <= y_max);
            if (!in_win) {
                if (s.update_times >= 2 || s.pinned) {
                    h->inactive_surfels.push_back(s);
                }
                continue;
            }
            if (lw != i) h->local_surfels[lw] = s;
            ++lw;
        }
        h->local_surfels.resize(lw);

        if (!h->inactive_surfels.empty()) {
            size_t iw = 0;
            for (size_t i = 0; i < h->inactive_surfels.size(); ++i) {
                const auto& s = h->inactive_surfels[i];
                bool in_win = (s.px >= x_min && s.px <= x_max && s.py >= y_min && s.py <= y_max);
                if (in_win && h->local_surfels.size() < kMaxLocalSurfels) {
                    h->local_surfels.push_back(s);
                } else {
                    if (iw != i) h->inactive_surfels[iw] = s;
                    ++iw;
                }
            }
            h->inactive_surfels.resize(iw);
            if (h->inactive_surfels.size() > kMaxInactiveSurfels) {
                size_t excess = h->inactive_surfels.size() - kMaxInactiveSurfels;
                h->inactive_surfels.erase(h->inactive_surfels.begin(), h->inactive_surfels.begin() + excess);
            }
        }
        h->rebuild_buckets();
        h->total_deformed_surfels += deformed;
        h->deform_events += 1;
    }
    return deformed;
}

MD_API int md_surfel_find_loop_candidates(
    void* handle,
    int cur_kf_id,
    int min_kf_gap,
    float radius_m,
    int n_query_raw,
    const float* query_raw_14,
    int max_cands,
    int32_t* out_kf_ids
) {
    auto* h = static_cast<MdSurfelMapHandle*>(handle);
    if (!h || !out_kf_ids || max_cands <= 0 || cur_kf_id < min_kf_gap) return 0;

    auto is_geom_splat = [](float pz, float nz, float z_bot) -> bool {
        return (std::fabs(nz) < 0.965f || pz >= 0.012f || z_bot >= 0.055f);
    };

    double q_sx = 0.0, q_sy = 0.0, q_sz = 0.0;
    double qa_sx = 0.0, qa_sy = 0.0;
    int q_cnt = 0, qa_cnt = 0;
    bool use_raw_q = (n_query_raw > 0 && query_raw_14 != nullptr);
    if (use_raw_q) {
        for (int p = 0; p < n_query_raw; ++p) {
            const float* pf = query_raw_14 + p * 14;
            qa_sx += pf[0];
            qa_sy += pf[1];
            ++qa_cnt;
            if (!is_geom_splat(pf[2], pf[6], pf[7])) continue;
            q_sx += pf[0];
            q_sy += pf[1];
            q_sz += pf[2];
            ++q_cnt;
        }
    }

    struct KfStat {
        double sx = 0.0, sy = 0.0, sz = 0.0;
        int cnt = 0;
    };
    std::unordered_map<int32_t, KfStat> kf_stats, all_stats;
    {
        std::unique_lock<std::mutex> lk(h->mtx);
        auto accum_pool = [&](const std::vector<SurfelElement>& pool) {
            for (const auto& sf : pool) {
                auto& ak = all_stats[sf.attach_kf_id];
                ak.sx += sf.px;
                ak.sy += sf.py;
                ak.sz += sf.pz;
                ++ak.cnt;
                if (!is_geom_splat(sf.pz, sf.nz, sf.z_bot_hint)) continue;
                auto& ks = kf_stats[sf.attach_kf_id];
                ks.sx += sf.px;
                ks.sy += sf.py;
                ks.sz += sf.pz;
                ++ks.cnt;
            }
        };
        accum_pool(h->local_surfels);
        accum_pool(h->inactive_surfels);
    }

    if (!use_raw_q) {
        for (int k = std::max(0, cur_kf_id - 1); k <= cur_kf_id; ++k) {
            auto it = kf_stats.find(k);
            if (it != kf_stats.end()) {
                q_sx += it->second.sx;
                q_sy += it->second.sy;
                q_sz += it->second.sz;
                q_cnt += it->second.cnt;
            }
            auto ita = all_stats.find(k);
            if (ita != all_stats.end()) {
                qa_sx += ita->second.sx;
                qa_sy += ita->second.sy;
                qa_cnt += ita->second.cnt;
            }
        }
    }
    const bool use_geom = (q_cnt >= 6);
    if (!use_geom && qa_cnt < 6) return 0;
    const double qx = use_geom ? (q_sx / q_cnt) : (qa_sx / qa_cnt);
    const double qy = use_geom ? (q_sy / q_cnt) : (qa_sy / qa_cnt);
    const auto& ref_map = use_geom ? kf_stats : all_stats;

    const int max_old_kf = cur_kf_id - min_kf_gap;
    struct CandScore {
        int32_t kf_id;
        double dist;
    };
    std::vector<CandScore> cands;
    cands.reserve(ref_map.size());
    for (const auto& kv : ref_map) {
        if (kv.first < 0 || kv.first > max_old_kf || kv.second.cnt < 6) continue;
        double cx = kv.second.sx / kv.second.cnt;
        double cy = kv.second.sy / kv.second.cnt;
        double dist = std::hypot(cx - qx, cy - qy);
        if (dist <= static_cast<double>(radius_m)) {
            cands.push_back({kv.first, dist});
        }
    }
    if (cands.empty()) return 0;

    std::sort(cands.begin(), cands.end(), [](const CandScore& a, const CandScore& b) {
        if (a.dist != b.dist) return a.dist < b.dist;
        return a.kf_id < b.kf_id;
    });

    int written = 0;
    for (const auto& c : cands) {
        bool too_close = false;
        for (int i = 0; i < written; ++i) {
            if (std::abs(c.kf_id - out_kf_ids[i]) < 3) {
                too_close = true;
                break;
            }
        }
        if (too_close) continue;
        out_kf_ids[written++] = c.kf_id;
        if (written >= max_cands) break;
    }
    return written;
}

MD_API int md_surfel_icp_align_colored_se2(
    void* handle,
    int ref_kf_min, int ref_kf_max,
    int src_kf_min, int src_kf_max,
    int n_src_raw, const float* src_raw_14, const uint8_t* src_raw_u8_15,
    const double* ref_pose_xyth_3,
    const double* src_pose_xyth_3,
    float max_corr_dist_m,
    int max_iters,
    float photo_weight,
    float yaw_prior_lam,
    double* out_rel_pose_3,
    double* out_sigmas_3,
    double* out_metrics_4
) {
    auto t0 = std::chrono::steady_clock::now();
    auto* h = static_cast<MdSurfelMapHandle*>(handle);
    if (!h || !ref_pose_xyth_3 || !src_pose_xyth_3) return 0;

    struct IcpSplat {
        float px, py, pz, nx, ny, nz, sig_t, prec, r, g, b;
        int32_t kf_id;
    };
    struct ColorSrcSplat {
        float px, py, pz;
        float c[3];
    };
    struct ColorRefSplat {
        float px, py, pz;
        float c[3];
        float gx[3];
        float gy[3];
        float g_norm;
        int32_t kf_id;
        bool has_grad;
    };

    auto is_geom_soft = [](float pz, float nx, float ny, float nz, float z_bot) -> bool {
        if (!(std::fabs(nz) < 0.965f || pz >= 0.012f || z_bot >= 0.055f)) return false;
        return (nx * nx + ny * ny) >= 0.04f;
    };
    auto is_geom_steep = [](float pz, float nx, float ny, float nz, float z_bot) -> bool {
        if (!(std::fabs(nz) < 0.90f || pz >= 0.025f || z_bot >= 0.055f)) return false;
        return (nx * nx + ny * ny) >= 0.16f;
    };
    auto is_floor_color = [](float pz, float nz) -> bool {
        return (std::fabs(nz) >= 0.88f && pz < 0.040f);
    };

    const bool use_raw_src = (n_src_raw > 0 && src_raw_14 != nullptr);
    const bool has_src_rgb = (photo_weight > 1e-4f) && ((use_raw_src && src_raw_u8_15 != nullptr) || !use_raw_src);
    const bool self_excl = (src_kf_min <= src_kf_max) && (ref_kf_min < src_kf_min || ref_kf_max > src_kf_max);

    std::vector<IcpSplat> src_raw, src_fb;
    std::vector<ColorSrcSplat> src_floor_raw;
    if (use_raw_src) {
        src_raw.reserve(std::min(512, n_src_raw));
        src_fb.reserve(128);
        if (has_src_rgb) src_floor_raw.reserve(std::min(512, n_src_raw));
        for (int p = 0; p < n_src_raw; ++p) {
            const float* pf = src_raw_14 + p * 14;
            float nx = pf[4], ny = pf[5], nz = pf[6];
            float nn = std::sqrt(nx * nx + ny * ny + nz * nz);
            if (nn > 1e-5f) {
                nx /= nn; ny /= nn; nz /= nn;
            } else {
                nx = 0.0f; ny = 0.0f; nz = (pf[2] < 0.055f) ? 1.0f : 0.25f;
            }
            float sr = 128.0f, sg = 128.0f, sb = 128.0f;
            if (src_raw_u8_15) {
                const uint8_t* pu = src_raw_u8_15 + p * 15;
                sr = static_cast<float>(pu[0]);
                sg = static_cast<float>(pu[1]);
                sb = static_cast<float>(pu[2]);
            }
            float hn2 = nx * nx + ny * ny;
            float st = std::max(0.014f, 1.4f * std::max(pf[9], pf[10]));
            float prec = clampf(0.0015f / std::max(0.0015f, pf[3]), 0.65f, 1.0f);
            if (hn2 >= 0.20f && (std::fabs(nz) < 0.90f || pf[2] >= 0.025f || pf[7] >= 0.055f)) {
                src_raw.push_back({pf[0], pf[1], pf[2], nx, ny, nz, st, prec, sr, sg, sb, src_kf_max});
            } else if (is_geom_soft(pf[2], nx, ny, nz, pf[7])) {
                src_fb.push_back({pf[0], pf[1], pf[2], nx, ny, nz, st, prec, sr, sg, sb, src_kf_max});
            }
            if (has_src_rgb && is_floor_color(pf[2], nz)) {
                src_floor_raw.push_back({pf[0], pf[1], pf[2], {sr, sg, sb}});
            }
        }
        if (src_raw.size() < 24 && !src_fb.empty()) {
            src_raw.insert(src_raw.end(), src_fb.begin(), src_fb.end());
        }
        if (src_raw.size() < 6 && (!has_src_rgb || src_floor_raw.size() < 12)) return 0;
    }

    float sx_min = 1e9f, sx_max = -1e9f, sy_min = 1e9f, sy_max = -1e9f;
    auto expand_bbox = [&](float x, float y) {
        if (x < sx_min) sx_min = x;
        if (x > sx_max) sx_max = x;
        if (y < sy_min) sy_min = y;
        if (y > sy_max) sy_max = y;
    };
    if (use_raw_src) {
        for (const auto& sp : src_raw) expand_bbox(sp.px, sp.py);
        for (const auto& sp : src_floor_raw) expand_bbox(sp.px, sp.py);
    }
    const float bbox_pad = max_corr_dist_m + 0.14f;

    std::vector<IcpSplat> ref_raw, ref_fb;
    std::vector<ColorRefSplat> ref_floor_raw;
    ref_raw.reserve(1024);
    ref_fb.reserve(256);
    if (has_src_rgb) ref_floor_raw.reserve(1024);
    {
        std::unique_lock<std::mutex> lk(h->mtx);
        if (!use_raw_src) {
            src_raw.reserve(256);
            src_fb.reserve(128);
            if (has_src_rgb) src_floor_raw.reserve(256);
            auto gather_src = [&](const std::vector<SurfelElement>& pool) {
                for (const auto& sf : pool) {
                    if (sf.attach_kf_id < src_kf_min || sf.attach_kf_id > src_kf_max) continue;
                    float st = std::max(0.014f, 1.4f * std::max(sf.sigma_u, sf.sigma_v));
                    float prec = clampf(sf.weight / 6.0f, 0.70f, 1.0f);
                    float sr = static_cast<float>(sf.rgb[0]);
                    float sg = static_cast<float>(sf.rgb[1]);
                    float sb = static_cast<float>(sf.rgb[2]);
                    if (is_geom_steep(sf.pz, sf.nx, sf.ny, sf.nz, sf.z_bot_hint)) {
                        src_raw.push_back({sf.px, sf.py, sf.pz, sf.nx, sf.ny, sf.nz, st, prec, sr, sg, sb, sf.attach_kf_id});
                    } else if (is_geom_soft(sf.pz, sf.nx, sf.ny, sf.nz, sf.z_bot_hint)) {
                        src_fb.push_back({sf.px, sf.py, sf.pz, sf.nx, sf.ny, sf.nz, st, prec, sr, sg, sb, sf.attach_kf_id});
                    }
                    if (has_src_rgb && is_floor_color(sf.pz, sf.nz)) {
                        src_floor_raw.push_back({sf.px, sf.py, sf.pz, {sr, sg, sb}});
                    }
                }
            };
            gather_src(h->local_surfels);
            gather_src(h->inactive_surfels);
            if (src_raw.size() < 24 && !src_fb.empty()) {
                src_raw.insert(src_raw.end(), src_fb.begin(), src_fb.end());
            }
            for (const auto& sp : src_raw) expand_bbox(sp.px, sp.py);
            for (const auto& sp : src_floor_raw) expand_bbox(sp.px, sp.py);
        }
        const float rx_lo = sx_min - bbox_pad, rx_hi = sx_max + bbox_pad;
        const float ry_lo = sy_min - bbox_pad, ry_hi = sy_max + bbox_pad;
        auto gather_ref = [&](const std::vector<SurfelElement>& pool) {
            for (const auto& sf : pool) {
                if (sf.attach_kf_id < ref_kf_min || sf.attach_kf_id > ref_kf_max) continue;
                if (self_excl && sf.attach_kf_id >= src_kf_min && sf.attach_kf_id <= src_kf_max) continue;
                if (sf.px < rx_lo || sf.px > rx_hi || sf.py < ry_lo || sf.py > ry_hi) continue;
                float st = std::max(0.014f, 1.4f * std::max(sf.sigma_u, sf.sigma_v));
                float prec = clampf(sf.weight / 6.0f, 0.70f, 1.0f);
                float sr = static_cast<float>(sf.rgb[0]);
                float sg = static_cast<float>(sf.rgb[1]);
                float sb = static_cast<float>(sf.rgb[2]);
                if (is_geom_steep(sf.pz, sf.nx, sf.ny, sf.nz, sf.z_bot_hint)) {
                    ref_raw.push_back({sf.px, sf.py, sf.pz, sf.nx, sf.ny, sf.nz, st, prec, sr, sg, sb, sf.attach_kf_id});
                } else if (is_geom_soft(sf.pz, sf.nx, sf.ny, sf.nz, sf.z_bot_hint)) {
                    ref_fb.push_back({sf.px, sf.py, sf.pz, sf.nx, sf.ny, sf.nz, st, prec, sr, sg, sb, sf.attach_kf_id});
                }
                if (has_src_rgb && is_floor_color(sf.pz, sf.nz)) {
                    ref_floor_raw.push_back({
                        sf.px, sf.py, sf.pz,
                        {sr, sg, sb},
                        {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}, 0.0f,
                        sf.attach_kf_id, false
                    });
                }
            }
        };
        if (!src_raw.empty() || !src_floor_raw.empty()) {
            gather_ref(h->local_surfels);
            gather_ref(h->inactive_surfels);
        }
    }
    if (ref_raw.size() < 24 && !ref_fb.empty()) {
        ref_raw.insert(ref_raw.end(), ref_fb.begin(), ref_fb.end());
    }

    std::vector<IcpSplat> ref_pts, src_pts;
    if (ref_raw.size() > 2048) {
        ref_pts.reserve(2048);
        for (size_t i = 0; i < 2048; ++i) ref_pts.push_back(ref_raw[(i * ref_raw.size()) / 2048]);
    } else {
        ref_pts.swap(ref_raw);
    }
    if (src_raw.size() > 384) {
        src_pts.reserve(384);
        for (size_t i = 0; i < 384; ++i) src_pts.push_back(src_raw[(i * src_raw.size()) / 384]);
    } else {
        src_pts.swap(src_raw);
    }

    std::vector<ColorRefSplat> ref_floor_pts;
    std::vector<ColorSrcSplat> src_floor_pts;
    if (has_src_rgb) {
        if (ref_floor_raw.size() > 1536) {
            ref_floor_pts.reserve(1536);
            for (size_t i = 0; i < 1536; ++i) ref_floor_pts.push_back(ref_floor_raw[(i * ref_floor_raw.size()) / 1536]);
        } else {
            ref_floor_pts.swap(ref_floor_raw);
        }
        if (src_floor_raw.size() > 288) {
            src_floor_pts.reserve(288);
            for (size_t i = 0; i < 288; ++i) src_floor_pts.push_back(src_floor_raw[(i * src_floor_raw.size()) / 288]);
        } else {
            src_floor_pts.swap(src_floor_raw);
        }
    }

    const bool has_geom_icp = (ref_pts.size() >= 10 && src_pts.size() >= 6);
    const bool has_floor_icp = has_src_rgb && (ref_floor_pts.size() >= 16 && src_floor_pts.size() >= 12);
    if (!has_geom_icp && !has_floor_icp) return 0;

    // 2D spatial hash (5 cm cells, 4096 buckets) over ref_pts and ref_floor_pts
    constexpr float kHashCell = 0.05f;
    constexpr int kHashSize = 4096;
    auto cell_hash = [](int ix, int iy) -> uint32_t {
        uint32_t hx = static_cast<uint32_t>(ix) * 73856093u;
        uint32_t hy = static_cast<uint32_t>(iy) * 19349663u;
        return (hx ^ hy) & 4095u;
    };

    int head[kHashSize];
    std::vector<int> next;
    if (has_geom_icp) {
        std::fill(head, head + kHashSize, -1);
        next.assign(ref_pts.size(), -1);
        for (int i = 0; i < static_cast<int>(ref_pts.size()); ++i) {
            int ix = floor_div_m(ref_pts[i].px, kHashCell);
            int iy = floor_div_m(ref_pts[i].py, kHashCell);
            uint32_t b = cell_hash(ix, iy);
            next[i] = head[b];
            head[b] = i;
        }
    }

    int f_head[kHashSize];
    std::vector<int> f_next;
    int n_floor_grads = 0;
    if (has_floor_icp) {
        std::fill(f_head, f_head + kHashSize, -1);
        f_next.assign(ref_floor_pts.size(), -1);
        for (int i = 0; i < static_cast<int>(ref_floor_pts.size()); ++i) {
            int ix = floor_div_m(ref_floor_pts[i].px, kHashCell);
            int iy = floor_div_m(ref_floor_pts[i].py, kHashCell);
            uint32_t b = cell_hash(ix, iy);
            f_next[i] = f_head[b];
            f_head[b] = i;
        }
        // Park-Zhou-Koltun spatial RGB gradient estimation over 5 cm neighbors
        struct NbRec {
            float dx, dy;
            float dc[3];
            float w;
        };
        NbRec nbs[32];
        for (int i = 0; i < static_cast<int>(ref_floor_pts.size()); ++i) {
            auto& tp = ref_floor_pts[i];
            int ix = floor_div_m(tp.px, kHashCell);
            int iy = floor_div_m(tp.py, kHashCell);
            double a00 = 0.0, a01 = 0.0, a11 = 0.0;
            double bx[3] = {0.0, 0.0, 0.0}, by[3] = {0.0, 0.0, 0.0};
            double cmin[3] = {tp.c[0], tp.c[1], tp.c[2]};
            double cmax[3] = {tp.c[0], tp.c[1], tp.c[2]};
            int n_nb = 0;
            for (int di = -1; di <= 1 && n_nb < 32; ++di) {
                for (int dj = -1; dj <= 1 && n_nb < 32; ++dj) {
                    uint32_t b = cell_hash(ix + di, iy + dj);
                    for (int ji = f_head[b]; ji >= 0 && n_nb < 32; ji = f_next[ji]) {
                        if (ji == i) continue;
                        const auto& nb = ref_floor_pts[ji];
                        if (std::fabs(nb.pz - tp.pz) > 0.025f) continue;
                        float dx = nb.px - tp.px, dy = nb.py - tp.py;
                        float d2 = dx * dx + dy * dy;
                        if (d2 < (0.006f * 0.006f) || d2 > (0.095f * 0.095f)) continue;
                        float w = std::exp(-0.5f * d2 / (0.045f * 0.045f));
                        a00 += w * dx * dx;
                        a01 += w * dx * dy;
                        a11 += w * dy * dy;
                        float dc0 = nb.c[0] - tp.c[0];
                        float dc1 = nb.c[1] - tp.c[1];
                        float dc2 = nb.c[2] - tp.c[2];
                        bx[0] += w * dx * dc0; by[0] += w * dy * dc0;
                        bx[1] += w * dx * dc1; by[1] += w * dy * dc1;
                        bx[2] += w * dx * dc2; by[2] += w * dy * dc2;
                        for (int ch = 0; ch < 3; ++ch) {
                            if (nb.c[ch] < cmin[ch]) cmin[ch] = nb.c[ch];
                            if (nb.c[ch] > cmax[ch]) cmax[ch] = nb.c[ch];
                        }
                        nbs[n_nb++] = {dx, dy, {dc0, dc1, dc2}, w};
                    }
                }
            }
            double tr = a00 + a11;
            double det = a00 * a11 - a01 * a01;
            if (n_nb >= 3 && det > 1e-8 && (det / std::max(1e-9, tr * tr)) > 0.03) {
                double inv_d = 1.0 / det;
                double g2_sum = 0.0;
                for (int ch = 0; ch < 3; ++ch) {
                    double gx = (a11 * bx[ch] - a01 * by[ch]) * inv_d;
                    double gy = (-a01 * bx[ch] + a00 * by[ch]) * inv_d;
                    double gn = std::hypot(gx, gy);
                    if (gn > 1600.0) {
                        double sc = 1600.0 / gn;
                        gx *= sc;
                        gy *= sc;
                    }
                    tp.gx[ch] = static_cast<float>(gx);
                    tp.gy[ch] = static_cast<float>(gy);
                    g2_sum += gx * gx + gy * gy;
                }
                tp.g_norm = static_cast<float>(std::sqrt(g2_sum / 3.0));
                double wsum = 0.0, sse = 0.0;
                for (int k = 0; k < n_nb; ++k) {
                    wsum += nbs[k].w;
                    for (int ch = 0; ch < 3; ++ch) {
                        double err = nbs[k].dc[ch] - (tp.gx[ch] * nbs[k].dx + tp.gy[ch] * nbs[k].dy);
                        sse += nbs[k].w * err * err;
                    }
                }
                double fit_rmse = std::sqrt(sse / std::max(1e-6, 3.0 * wsum));
                double span_max = std::max({cmax[0] - cmin[0], cmax[1] - cmin[1], cmax[2] - cmin[2]});
                if (tp.g_norm >= 90.0f && fit_rmse <= std::max(24.0, 0.45 * span_max)) {
                    tp.has_grad = true;
                    ++n_floor_grads;
                }
            }
        }
    }
    const bool use_floor_photo = has_floor_icp && (n_floor_grads >= 12);
    if (!has_geom_icp && !use_floor_photo) return 0;

    const double xs0 = src_pose_xyth_3[0], ys0 = src_pose_xyth_3[1], ths0 = src_pose_xyth_3[2];
    double dx_w = 0.0, dy_w = 0.0, dth = 0.0;
    const int iters = clampi(max_iters, 1, 12);
    const double yaw_lam = (yaw_prior_lam > 1.0f) ? static_cast<double>(yaw_prior_lam) : 15.0;
    const double lam[3] = {12.0, 12.0, yaw_lam};

    double H_icp[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double H_reg[6] = {lam[0], 0.0, 0.0, lam[1], 0.0, lam[2]};
    double b_off[3] = {0.0, 0.0, 0.0};
    int final_geom_inliers = 0, final_color_inliers = 0;
    double final_geom_sq = 0.0, final_color_sq = 0.0;
    std::unordered_map<int32_t, double> kf_w;
    kf_w.reserve(32);

    for (int it = 0; it < iters; ++it) {
        float r_search = (it < 2) ? max_corr_dist_m
                       : ((it < 5) ? std::max(0.050f, 0.55f * max_corr_dist_m)
                                   : std::max(0.030f, 0.32f * max_corr_dist_m));
        float r2_max = r_search * r_search;
        float z_gate = std::max(0.05f, 0.50f * r_search);
        int cr = static_cast<int>(std::ceil(r_search / kHashCell));

        double c = std::cos(dth), s = std::sin(dth);
        std::fill(H_icp, H_icp + 6, 0.0);
        double g_icp[3] = {0.0, 0.0, 0.0};
        int geom_inliers = 0, color_inliers = 0;
        double geom_sq = 0.0, color_sq = 0.0;
        double dc_sum[3] = {0.0, 0.0, 0.0}, w_dc_sum = 0.0;
        kf_w.clear();

        if (has_geom_icp) {
            for (const auto& sp : src_pts) {
                double rx = static_cast<double>(sp.px) - xs0;
                double ry = static_cast<double>(sp.py) - ys0;
                float qx = static_cast<float>(xs0 + dx_w + c * rx - s * ry);
                float qy = static_cast<float>(ys0 + dy_w + s * rx + c * ry);
                float qz = sp.pz;
                float qnx = static_cast<float>(c * sp.nx - s * sp.ny);
                float qny = static_cast<float>(s * sp.nx + c * sp.ny);
                float qnz = sp.nz;

                int cix = floor_div_m(qx, kHashCell);
                int ciy = floor_div_m(qy, kHashCell);
                int best_ti = -1;
                float best_d2 = r2_max;

                for (int di = -cr; di <= cr; ++di) {
                    for (int dj = -cr; dj <= cr; ++dj) {
                        uint32_t b = cell_hash(cix + di, ciy + dj);
                        for (int ti = head[b]; ti >= 0; ti = next[ti]) {
                            const auto& tp = ref_pts[ti];
                            if (std::fabs(tp.pz - qz) > z_gate) continue;
                            if (tp.nx * qnx + tp.ny * qny + tp.nz * qnz < 0.72f) continue;
                            float dx = qx - tp.px, dy = qy - tp.py, dz = qz - tp.pz;
                            float d2 = dx * dx + dy * dy + dz * dz;
                            if (d2 < best_d2) {
                                best_d2 = d2;
                                best_ti = ti;
                            }
                        }
                    }
                }
                if (best_ti < 0) continue;

                const auto& tp = ref_pts[best_ti];
                double qvx = static_cast<double>(qx) - tp.px;
                double qvy = static_cast<double>(qy) - tp.py;
                double qvz = static_cast<double>(qz) - tp.pz;

                double nsx = static_cast<double>(tp.nx) + qnx;
                double nsy = static_cast<double>(tp.ny) + qny;
                double nsz = static_cast<double>(tp.nz) + qnz;
                double nn = std::sqrt(nsx * nsx + nsy * nsy + nsz * nsz);
                if (nn > 1e-4) {
                    nsx /= nn; nsy /= nn; nsz /= nn;
                } else {
                    nsx = tp.nx; nsy = tp.ny; nsz = tp.nz; nn = 1.0;
                }
                double e = nsx * qvx + nsy * qvy + nsz * qvz;
                double d_tan2 = std::max(0.0, static_cast<double>(best_d2) - e * e);
                double w_tan = std::exp(-0.5 * d_tan2 / (static_cast<double>(tp.sig_t) * static_cast<double>(tp.sig_t)));
                double ae = std::fabs(e);
                double w_hub = (ae <= 0.012) ? 1.0 : (0.012 / ae);
                double w_col = 1.0;
                if (has_src_rgb) {
                    float cdiff = std::fabs(sp.r - tp.r) + std::fabs(sp.g - tp.g) + std::fabs(sp.b - tp.b);
                    if (cdiff > 180.0f) w_col = 0.25;
                }
                double w = 4444.0 * w_tan * w_hub * w_col;

                double J[3] = {
                    nsx,
                    nsy,
                    nsx * (-s * rx - c * ry) + nsy * (c * rx - s * ry)
                        + (qvx * (-static_cast<double>(qny)) + qvy * static_cast<double>(qnx)) / std::max(1.0, nn)
                };
                H_icp[0] += w * J[0] * J[0];
                H_icp[1] += w * J[0] * J[1];
                H_icp[2] += w * J[0] * J[2];
                H_icp[3] += w * J[1] * J[1];
                H_icp[4] += w * J[1] * J[2];
                H_icp[5] += w * J[2] * J[2];
                g_icp[0] += w * J[0] * e;
                g_icp[1] += w * J[1] * e;
                g_icp[2] += w * J[2] * e;
                geom_sq += e * e;
                kf_w[tp.kf_id] += w;
                ++geom_inliers;
            }
        }

        if (use_floor_photo) {
            float rf_search = std::min(r_search, (it < 2) ? 0.14f : ((it < 5) ? 0.085f : 0.050f));
            float rf2_max = rf_search * rf_search;
            int crf = static_cast<int>(std::ceil(rf_search / kHashCell));
            double base_wc = static_cast<double>(photo_weight) / (3.0 * 20.0 * 20.0);

            for (const auto& sp : src_floor_pts) {
                double rx = static_cast<double>(sp.px) - xs0;
                double ry = static_cast<double>(sp.py) - ys0;
                float qx = static_cast<float>(xs0 + dx_w + c * rx - s * ry);
                float qy = static_cast<float>(ys0 + dy_w + s * rx + c * ry);
                float qz = sp.pz;

                int cix = floor_div_m(qx, kHashCell);
                int ciy = floor_div_m(qy, kHashCell);
                int best_ti = -1;
                float best_d2 = rf2_max;

                for (int di = -crf; di <= crf; ++di) {
                    for (int dj = -crf; dj <= crf; ++dj) {
                        uint32_t b = cell_hash(cix + di, ciy + dj);
                        for (int ti = f_head[b]; ti >= 0; ti = f_next[ti]) {
                            const auto& tp = ref_floor_pts[ti];
                            if (!tp.has_grad) continue;
                            if (std::fabs(tp.pz - qz) > 0.035f) continue;
                            float dx = qx - tp.px, dy = qy - tp.py;
                            float d2 = dx * dx + dy * dy;
                            if (d2 < best_d2) {
                                best_d2 = d2;
                                best_ti = ti;
                            }
                        }
                    }
                }
                if (best_ti < 0) continue;

                const auto& tp = ref_floor_pts[best_ti];
                double qvx = static_cast<double>(qx) - tp.px;
                double qvy = static_cast<double>(qy) - tp.py;
                double w_sp = std::exp(-0.5 * (qvx * qvx + qvy * qvy) / (0.045 * 0.045));
                double jx_th = -s * rx - c * ry;
                double jy_th =  c * rx - s * ry;
                double lum_res = 0.0;
                double w_fl_tot = 0.0;

                for (int ch = 0; ch < 3; ++ch) {
                    double gx = tp.gx[ch], gy = tp.gy[ch];
                    double c_pred = static_cast<double>(tp.c[ch]) + gx * qvx + gy * qvy;
                    double ec = c_pred - (static_cast<double>(sp.c[ch]) + b_off[ch]);
                    double aec = std::fabs(ec);
                    double w_hub = (aec <= 20.0) ? 1.0 : (20.0 / aec);
                    double wc = base_wc * w_sp * w_hub;
                    double Jc[3] = {gx, gy, gx * jx_th + gy * jy_th};
                    H_icp[0] += wc * Jc[0] * Jc[0];
                    H_icp[1] += wc * Jc[0] * Jc[1];
                    H_icp[2] += wc * Jc[0] * Jc[2];
                    H_icp[3] += wc * Jc[1] * Jc[1];
                    H_icp[4] += wc * Jc[1] * Jc[2];
                    H_icp[5] += wc * Jc[2] * Jc[2];
                    g_icp[0] += wc * Jc[0] * ec;
                    g_icp[1] += wc * Jc[1] * ec;
                    g_icp[2] += wc * Jc[2] * ec;
                    dc_sum[ch] += w_sp * w_hub * (c_pred - sp.c[ch]);
                    lum_res += ec;
                    w_fl_tot += wc * (gx * gx + gy * gy) * 1e-4;
                }
                w_dc_sum += w_sp;
                double e_eq = clampd((lum_res / 3.0) / std::max(250.0, static_cast<double>(tp.g_norm)), -0.06, 0.06);
                color_sq += e_eq * e_eq;
                kf_w[tp.kf_id] += std::max(0.5, w_fl_tot);
                ++color_inliers;
            }
            if (w_dc_sum > 2.0) {
                double denom = w_dc_sum + 2.0;
                for (int ch = 0; ch < 3; ++ch) {
                    b_off[ch] = clampd(dc_sum[ch] / denom, -15.0, 15.0);
                }
            }
        }

        if (geom_inliers + color_inliers < 8) return 0;

        H_reg[0] = H_icp[0] + lam[0];
        H_reg[1] = H_icp[1];
        H_reg[2] = H_icp[2];
        H_reg[3] = H_icp[3] + lam[1];
        H_reg[4] = H_icp[4];
        H_reg[5] = H_icp[5] + lam[2];
        double rhs[3] = {
            -(g_icp[0] + lam[0] * dx_w),
            -(g_icp[1] + lam[1] * dy_w),
            -(g_icp[2] + lam[2] * dth)
        };
        double step[3] = {0.0, 0.0, 0.0};
        if (!solve_sym3x3(H_reg, rhs, step)) return 0;

        step[0] = clampd(step[0], -0.08, 0.08);
        step[1] = clampd(step[1], -0.08, 0.08);
        step[2] = clampd(step[2], -0.12, 0.12);
        dx_w += step[0];
        dy_w += step[1];
        dth = wrap_angle_d(dth + step[2]);

        final_geom_inliers = geom_inliers;
        final_color_inliers = color_inliers;
        final_geom_sq = geom_sq;
        final_color_sq = color_sq;
        if (std::max({std::fabs(step[0]), std::fabs(step[1]), std::fabs(step[2])}) < 8e-5 && it >= 2) {
            break;
        }
    }

    const int final_inliers = final_geom_inliers + final_color_inliers;
    double rmse = (final_geom_inliers >= 10)
        ? std::sqrt(final_geom_sq / final_geom_inliers)
        : std::sqrt((final_geom_sq + final_color_sq) / std::max(1, final_inliers));
    double trace_xy = H_icp[0] + H_icp[3];
    if (final_inliers < 10 || (final_geom_inliers < 6 && final_color_inliers < 14) ||
        rmse > 0.036 || trace_xy < 20.0 ||
        std::hypot(dx_w, dy_w) > static_cast<double>(max_corr_dist_m) * 1.30 ||
        std::fabs(dth) > 0.38) {
        return 0;
    }

    double xs_new = xs0 + dx_w;
    double ys_new = ys0 + dy_w;
    double ths_new = wrap_angle_d(ths0 + dth);

    double xr = ref_pose_xyth_3[0], yr = ref_pose_xyth_3[1], thr = ref_pose_xyth_3[2];
    double cr_r = std::cos(thr), sr_r = std::sin(thr);
    double dx_r = xs_new - xr, dy_r = ys_new - yr;
    if (out_rel_pose_3) {
        out_rel_pose_3[0] = cr_r * dx_r + sr_r * dy_r;
        out_rel_pose_3[1] = -sr_r * dx_r + cr_r * dy_r;
        out_rel_pose_3[2] = wrap_angle_d(ths_new - thr);
    }

    if (out_sigmas_3) {
        double s2_post = clampd((rmse * rmse) / (0.015 * 0.015), 0.20, 6.0);
        // Compute pure Fisher information covariance with light prior so yaw damping does not fake tight yaw sigmas
        double h00 = H_icp[0] + 12.0, h01 = H_icp[1], h02 = H_icp[2];
        double h11 = H_icp[3] + 12.0, h12 = H_icp[4], h22 = H_icp[5] + 200.0;
        double c00 = h11 * h22 - h12 * h12;
        double c01 = h02 * h12 - h01 * h22;
        double c02 = h01 * h12 - h02 * h11;
        double det = h00 * c00 + h01 * c01 + h02 * c02;
        if (std::fabs(det) > 1e-9) {
            double inv_det = s2_post / det;
            double c11 = h00 * h22 - h02 * h02;
            double c22 = h00 * h11 - h01 * h01;
            double cov00 = c00 * inv_det, cov01 = c01 * inv_det, cov11 = c11 * inv_det, cov22 = c22 * inv_det;
            double var_rx = std::max(1e-7, cr_r * cr_r * cov00 + 2.0 * cr_r * sr_r * cov01 + sr_r * sr_r * cov11);
            double var_ry = std::max(1e-7, sr_r * sr_r * cov00 - 2.0 * cr_r * sr_r * cov01 + cr_r * cr_r * cov11);
            double var_th = std::max(1e-7, cov22);
            out_sigmas_3[0] = clampd(std::sqrt(var_rx), 0.0035, 0.055);
            out_sigmas_3[1] = clampd(std::sqrt(var_ry), 0.0035, 0.055);
            out_sigmas_3[2] = clampd(std::sqrt(var_th), 0.003, 0.070);
        } else {
            out_sigmas_3[0] = 0.025;
            out_sigmas_3[1] = 0.025;
            out_sigmas_3[2] = 0.035;
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (out_metrics_4) {
        out_metrics_4[0] = static_cast<double>(final_inliers);
        out_metrics_4[1] = rmse;
        out_metrics_4[2] = trace_xy;
        out_metrics_4[3] = elapsed_ms;
    }
    int best_kf = std::max(0, ref_kf_max);
    double best_kw = -1.0;
    for (const auto& kv : kf_w) {
        if (kv.first >= 0 && kv.second > best_kw) {
            best_kw = kv.second;
            best_kf = kv.first;
        }
    }
    return best_kf + 1;
}

MD_API int md_surfel_icp_align_se2(
    void* handle,
    int ref_kf_min, int ref_kf_max,
    int src_kf_min, int src_kf_max,
    int n_src_raw, const float* src_raw_14,
    const double* ref_pose_xyth_3,
    const double* src_pose_xyth_3,
    float max_corr_dist_m,
    int max_iters,
    double* out_rel_pose_3,
    double* out_sigmas_3,
    double* out_metrics_4
) {
    return md_surfel_icp_align_colored_se2(
        handle,
        ref_kf_min, ref_kf_max,
        src_kf_min, src_kf_max,
        n_src_raw, src_raw_14, nullptr,
        ref_pose_xyth_3, src_pose_xyth_3,
        max_corr_dist_m, max_iters,
        0.0f, 15.0f,
        out_rel_pose_3, out_sigmas_3, out_metrics_4
    );
}

MD_API void md_surfel_stamp_dynamic(
    void* handle,
    int n_dyn, const float* dyn_pts_6,
    int n_tracks, const float* tracks_5
) {
    auto* h = static_cast<MdSurfelMapHandle*>(handle);
    if (!h) return;
    std::lock_guard<std::mutex> lk(h->mtx);
    const int n = h->n;
    const float res = h->res;
    const int i_min = h->i_min, i_max = h->i_max, j_min = h->j_min, j_max = h->j_max;

    for (int p = 0; p < n_dyn; ++p) {
        const float* dp = dyn_pts_6 + p * 6;
        int iw = floor_div_m(dp[0], res);
        int jw = floor_div_m(dp[1], res);
        for (int di = -1; di <= 1; ++di) {
            int ii = iw + di;
            if (ii < i_min || ii > i_max) continue;
            int mx = wrap_idx(ii, n);
            for (int dj = -1; dj <= 1; ++dj) {
                int jj = jw + dj;
                if (jj < j_min || jj > j_max) continue;
                int my = wrap_idx(jj, n);
                int idx = mx * n + my;
                float wsp = (di == 0 && dj == 0) ? 1.0f : 0.65f;
                float occ_new = clampf(dp[5] * wsp, 0.25f, 0.98f);
                if (h->dyn_tag_i[idx] != ii || h->dyn_tag_j[idx] != jj || occ_new >= h->dyn_occ[idx]) {
                    h->dyn_tag_i[idx] = ii;
                    h->dyn_tag_j[idx] = jj;
                    h->dyn_occ[idx] = occ_new;
                    h->dyn_z[idx] = dp[2];
                    h->dyn_vx[idx] = 0.6f * h->dyn_vx[idx] + 0.4f * dp[3];
                    h->dyn_vy[idx] = 0.6f * h->dyn_vy[idx] + 0.4f * dp[4];
                }
            }
        }
    }

    for (int idx = 0; idx < h->n2; ++idx) {
        h->dyn_risk[idx] = (h->dyn_occ[idx] >= 0.12f) ? h->dyn_occ[idx] : 0.0f;
    }

    static const float taus[7] = {0.0f, 0.16f, 0.32f, 0.48f, 0.64f, 0.80f, 0.96f};
    for (int t = 0; t < n_tracks; ++t) {
        const float* tr = tracks_5 + t * 5;
        float ox = tr[0], oy = tr[1], vx = tr[2], vy = tr[3];
        int missed = static_cast<int>(tr[4]);
        float miss_decay = std::pow(0.72f, missed);
        for (int sk = 0; sk < 7; ++sk) {
            float px = ox + vx * taus[sk];
            float py = oy + vy * taus[sk];
            int ci = floor_div_m(px, res), cj = floor_div_m(py, res);
            int rad = (sk <= 2) ? 2 : ((sk <= 4) ? 3 : 4);
            float base_r = std::max(0.18f, 0.95f - 0.11f * sk) * miss_decay;
            for (int di = -rad; di <= rad; ++di) {
                int ii = ci + di;
                if (ii < i_min || ii > i_max) continue;
                int mx = wrap_idx(ii, n);
                for (int dj = -rad; dj <= rad; ++dj) {
                    float dc = std::hypot(static_cast<float>(di), static_cast<float>(dj));
                    if (dc > rad + 0.3f) continue;
                    int jj = cj + dj;
                    if (jj < j_min || jj > j_max) continue;
                    int idx = mx * n + wrap_idx(jj, n);
                    float rv = base_r * std::max(0.15f, 1.0f - dc / (rad + 1.0f));
                    if (rv > h->dyn_risk[idx]) {
                        h->dyn_risk[idx] = rv;
                        h->dyn_tag_i[idx] = ii;
                        h->dyn_tag_j[idx] = jj;
                    }
                }
            }
        }
    }
}

MD_API void md_surfel_stamp_map3_bump(void* handle, float hit_x, float hit_y, float hit_z) {
    auto* h = static_cast<MdSurfelMapHandle*>(handle);
    if (!h) return;
    std::lock_guard<std::mutex> lk(h->mtx);
    const int n = h->n;
    const float res = h->res;
    float hz = std::max(0.10f, hit_z);
    int ci = floor_div_m(hit_x, res), cj = floor_div_m(hit_y, res);
    for (int di = -1; di <= 1; ++di) {
        int ii = ci + di;
        if (ii < h->i_min || ii > h->i_max) continue;
        int mx = wrap_idx(ii, n);
        for (int dj = -1; dj <= 1; ++dj) {
            int jj = cj + dj;
            if (jj < h->j_min || jj > h->j_max) continue;
            int idx = mx * n + wrap_idx(jj, n);
            float w_sp = (di == 0 && dj == 0) ? 0.98f : 0.78f;
            h->obs_tag_i[idx] = ii;
            h->obs_tag_j[idx] = jj;
            if (w_sp > h->obs_unres[idx]) h->obs_unres[idx] = w_sp;
            h->obs_z[idx] = hz;
        }
    }
}

MD_API int md_surfel_pop_map3_unres(void* handle, float threshold, int max_out, float* out_xyz_unres_4, int clear_after) {
    auto* h = static_cast<MdSurfelMapHandle*>(handle);
    if (!h) return 0;
    std::lock_guard<std::mutex> lk(h->mtx);
    const float res = h->res;
    int cnt = 0;
    for (int idx = 0; idx < h->n2; ++idx) {
        if (h->obs_unres[idx] >= threshold) {
            int iw = h->obs_tag_i[idx], jw = h->obs_tag_j[idx];
            if (iw >= h->i_min && iw <= h->i_max && jw >= h->j_min && jw <= h->j_max) {
                if (out_xyz_unres_4 && cnt < max_out) {
                    out_xyz_unres_4[cnt * 4 + 0] = (iw + 0.5f) * res;
                    out_xyz_unres_4[cnt * 4 + 1] = (jw + 0.5f) * res;
                    out_xyz_unres_4[cnt * 4 + 2] = std::max(0.11f, h->obs_z[idx]);
                    out_xyz_unres_4[cnt * 4 + 3] = h->obs_unres[idx];
                }
                ++cnt;
            }
        }
    }
    if (clear_after) {
        std::fill(h->obs_unres.begin(), h->obs_unres.end(), 0.0f);
        std::fill(h->obs_z.begin(), h->obs_z.end(), 0.0f);
    }
    return cnt;
}

MD_API void md_surfel_query_local(void* handle, float qx, float qy, float radius_m, float* out_info_4) {
    auto* h = static_cast<MdSurfelMapHandle*>(handle);
    if (!h) return;
    std::lock_guard<std::mutex> lk(h->mtx);
    if (h->buckets_dirty) h->rebuild_buckets();
    const int n = h->n;
    const float res = h->res;
    const int li = floor_div_m(qx, res) - h->i_min;
    const int lj = floor_div_m(qy, res) - h->j_min;
    const int r_c = static_cast<int>(std::ceil(radius_m / res));
    const float r2 = radius_m * radius_m;

    float has_floor = 0.0f, z_floor_max = 0.0f, z_obs_max = 0.0f, has_step_ramp = 0.0f;
    for (int dli = -r_c; dli <= r_c; ++dli) {
        int nli = li + dli;
        if (nli < 0 || nli >= n) continue;
        for (int dlj = -r_c; dlj <= r_c; ++dlj) {
            int nlj = lj + dlj;
            if (nlj < 0 || nlj >= n) continue;
            for (int si = h->bucket_head[nli * n + nlj]; si >= 0; si = h->surfel_next[si]) {
                const auto& sf = h->local_surfels[si];
                float dx = sf.px - qx, dy = sf.py - qy;
                if (dx * dx + dy * dy > r2) continue;
                float ztop = std::max(sf.pz, sf.z_top_hint);
                if (ztop > z_obs_max) z_obs_max = ztop;
                if (sf.z_bot_hint < 0.055f && sf.pz < 0.055f) {
                    has_floor = 1.0f;
                    if (sf.pz > z_floor_max) z_floor_max = sf.pz;
                    if (sf.pz >= 0.008f && sf.pz <= 0.048f) has_step_ramp = 1.0f;
                }
            }
        }
    }
    out_info_4[0] = has_floor;
    out_info_4[1] = z_floor_max;
    out_info_4[2] = z_obs_max;
    out_info_4[3] = has_step_ramp;
}

MD_API void md_surfel_splat_and_plan(
    void* handle,
    float duck_x, float duck_y, float goal_x, float goal_y,
    float tag_goal_x, float tag_goal_y,
    const double* cam_xpos_3, const double* cam_xmat_9,
    double fx_160, double fy_160,
    int* out_counts_12,
    float* out_metrics_4
) {
    auto* h = static_cast<MdSurfelMapHandle*>(handle);
    if (!h) return;
    std::lock_guard<std::mutex> lk(h->mtx);
    const int n = h->n;
    const int n2 = h->n2;
    const float res = h->res;
    const int i0 = h->i_min, i_max = h->i_max, j0 = h->j_min, j_max = h->j_max;

    // 1. Reset transient C-space scratch grids & export buffers
    std::fill(h->has_floor_grid.begin(), h->has_floor_grid.end(), 0);
    std::fill(h->z_floor_grid.begin(), h->z_floor_grid.end(), 0.0f);
    std::fill(h->floor_w_grid.begin(), h->floor_w_grid.end(), 0.0f);
    std::fill(h->stixel_v_grid.begin(), h->stixel_v_grid.end(), 0);
    std::fill(h->ceil_zmin_grid.begin(), h->ceil_zmin_grid.end(), 1.0f);
    std::fill(h->obs_zmax_grid.begin(), h->obs_zmax_grid.end(), 0.0f);
    std::fill(h->risk_grid.begin(), h->risk_grid.end(), 0.0f);
    std::fill(h->obs3_grid.begin(), h->obs3_grid.end(), 0.0f);

    for (int idx = 0; idx < n2; ++idx) {
        if (h->dyn_risk[idx] > 0.05f) {
            int li = h->dyn_tag_i[idx] - i0;
            int lj = h->dyn_tag_j[idx] - j0;
            if (li >= 0 && li < n && lj >= 0 && lj < n) h->risk_grid[li * n + lj] = h->dyn_risk[idx];
        }
        if (h->obs_unres[idx] > 0.10f) {
            int li = h->obs_tag_i[idx] - i0;
            int lj = h->obs_tag_j[idx] - j0;
            if (li >= 0 && li < n && lj >= 0 && lj < n) h->obs3_grid[li * n + lj] = h->obs_unres[idx];
        }
    }

    if (std::hypot(goal_x - tag_goal_x, goal_y - tag_goal_y) < 0.22f) {
        int tg_li = floor_div_m(goal_x, res) - i0;
        int tg_lj = floor_div_m(goal_y, res) - j0;
        for (int dli = -4; dli <= 4; ++dli) {
            int nli = tg_li + dli;
            if (nli < 0 || nli >= n) continue;
            for (int dlj = -4; dlj <= 4; ++dlj) {
                if (std::hypot(static_cast<float>(dli), static_cast<float>(dlj)) * res <= 0.16f) {
                    int nlj = tg_lj + dlj;
                    if (nlj >= 0 && nlj < n) h->risk_grid[nli * n + nlj] = 0.0f;
                }
            }
        }
    }

    const double r00 = cam_xmat_9[0], r01 = cam_xmat_9[3], r02 = cam_xmat_9[6];
    const double r10 = cam_xmat_9[1], r11 = cam_xmat_9[4], r12 = cam_xmat_9[7];
    const double r20 = cam_xmat_9[2], r21 = cam_xmat_9[5], r22 = cam_xmat_9[8];
    const double cx0 = cam_xpos_3[0], cy0 = cam_xpos_3[1], cz0 = cam_xpos_3[2];

    auto proj_cam_full = [&](float xw, float yw, float zw, float& uo, float& vo, double& xc_o, double& yc_o, double& d_o) -> bool {
        double rx = xw - cx0, ry = yw - cy0, rz = zw - cz0;
        double d = -(r20 * rx + r21 * ry + r22 * rz);
        if (d < 0.14 || d > 2.85) return false;
        double px = r00 * rx + r01 * ry + r02 * rz;
        double py = r10 * rx + r11 * ry + r12 * rz;
        double u = 80.0 + fx_160 * (px / d);
        double v = 60.0 - fy_160 * (py / d);
        if (u >= -15.0 && u <= 175.0 && v >= -15.0 && v <= 135.0) {
            uo = static_cast<float>(u);
            vo = static_cast<float>(v);
            xc_o = px;
            yc_o = py;
            d_o = d;
            return true;
        }
        return false;
    };

    h->world_surfels_f32.clear();
    h->world_surfels_u8.clear();
    h->world_surfels_kf.clear();
    h->cam_surfels_f32.clear();
    h->cam_surfels_widx.clear();

    // 2. Truncated 2sigma 2D Gaussian Splatting (2DGS) into C-space grid + anisotropic EWA ellipses (ZERO triangles)
    const float s_reg2 = (0.35f * res) * (0.35f * res);

    for (size_t idx_s = 0; idx_s < h->local_surfels.size(); ++idx_s) {
        auto& sf = h->local_surfels[idx_s];
        int age = static_cast<int>(h->frame_counter) - static_cast<int>(sf.last_frame_id);
        if (!sf.pinned && sf.update_times < 2 && age > 1) continue;

        int li = floor_div_m(sf.px, res) - i0;
        int lj = floor_div_m(sf.py, res) - j0;
        if (li < 0 || li >= n || lj < 0 || lj >= n) continue;

        float tvx = sf.ny * sf.tuz - sf.nz * sf.tuy;
        float tvy = sf.nz * sf.tux - sf.nx * sf.tuz;
        float tvz = sf.nx * sf.tuy - sf.ny * sf.tux;
        float tvn = std::sqrt(tvx * tvx + tvy * tvy + tvz * tvz);
        if (tvn > 1e-6f) {
            float inv_tvn = 1.0f / tvn;
            tvx *= inv_tvn;
            tvy *= inv_tvn;
            tvz *= inv_tvn;
        }

        float su_vis = clampf(sf.sigma_u, 0.005f, 0.056f);
        float sv_vis = clampf(sf.sigma_v, 0.005f, 0.044f);
        bool is_obs_or_oh = (sf.z_bot_hint >= 0.055f || sf.pz >= 0.052f);
        float su_cs = std::min(su_vis, is_obs_or_oh ? 0.026f : 0.042f);
        float sv_cs = std::min(sv_vis, is_obs_or_oh ? 0.026f : 0.042f);
        float su2 = su_cs * su_cs;
        float sv2 = sv_cs * sv_cs;
        float Sxx = su2 * sf.tux * sf.tux + sv2 * tvx * tvx + s_reg2;
        float Sxy = su2 * sf.tux * sf.tuy + sv2 * tvx * tvy;
        float Syy = su2 * sf.tuy * sf.tuy + sv2 * tvy * tvy + s_reg2;
        float det = Sxx * Syy - Sxy * Sxy;
        float inv_det = (det > 1e-12f) ? (1.0f / det) : 0.0f;
        float Pxx = Syy * inv_det;
        float Pxy = -Sxy * inv_det;
        float Pyy = Sxx * inv_det;

        float hx = std::max(0.55f * res, 2.0f * std::sqrt(Sxx));
        float hy = std::max(0.55f * res, 2.0f * std::sqrt(Syy));
        int li_lo = clampi(floor_div_m(sf.px - hx, res) - i0, 0, n - 1);
        int li_hi = clampi(floor_div_m(sf.px + hx, res) - i0, 0, n - 1);
        int lj_lo = clampi(floor_div_m(sf.py - hy, res) - j0, 0, n - 1);
        int lj_hi = clampi(floor_div_m(sf.py + hy, res) - j0, 0, n - 1);

        float op_scale = static_cast<float>(sf.opacity_u8) * (1.0f / 255.0f);

        if (sf.z_bot_hint >= 0.055f) {
            float ztop = std::max(sf.pz, sf.z_top_hint);
            for (int ii = li_lo; ii <= li_hi; ++ii) {
                float dx = (i0 + ii + 0.5f) * res - sf.px;
                for (int jj = lj_lo; jj <= lj_hi; ++jj) {
                    float dy = (j0 + jj + 0.5f) * res - sf.py;
                    float dM2 = dx * dx * Pxx + 2.0f * dx * dy * Pxy + dy * dy * Pyy;
                    if (dM2 > 4.0f && !(ii == li && jj == lj)) continue;
                    int cidx = ii * n + jj;
                    h->stixel_v_grid[cidx] = 1;
                    h->ceil_zmin_grid[cidx] = std::min(h->ceil_zmin_grid[cidx], sf.z_bot_hint);
                    h->obs_zmax_grid[cidx] = std::max(h->obs_zmax_grid[cidx], ztop);
                    if (!h->has_floor_grid[cidx]) h->has_floor_grid[cidx] = 1;
                }
            }
        } else if (sf.pz >= 0.052f) {
            float ztop = std::max(sf.pz, sf.z_top_hint);
            for (int ii = li_lo; ii <= li_hi; ++ii) {
                float dx = (i0 + ii + 0.5f) * res - sf.px;
                for (int jj = lj_lo; jj <= lj_hi; ++jj) {
                    float dy = (j0 + jj + 0.5f) * res - sf.py;
                    float dM2 = dx * dx * Pxx + 2.0f * dx * dy * Pxy + dy * dy * Pyy;
                    if (dM2 > 4.0f && !(ii == li && jj == lj)) continue;
                    int cidx = ii * n + jj;
                    h->stixel_v_grid[cidx] = 1;
                    h->ceil_zmin_grid[cidx] = 0.0f;
                    h->obs_zmax_grid[cidx] = std::max(h->obs_zmax_grid[cidx], ztop);
                    if (!h->has_floor_grid[cidx]) h->has_floor_grid[cidx] = 1;
                }
            }
        } else {
            for (int ii = li_lo; ii <= li_hi; ++ii) {
                float dx = (i0 + ii + 0.5f) * res - sf.px;
                for (int jj = lj_lo; jj <= lj_hi; ++jj) {
                    float dy = (j0 + jj + 0.5f) * res - sf.py;
                    float dM2 = dx * dx * Pxx + 2.0f * dx * dy * Pxy + dy * dy * Pyy;
                    bool is_cc = (ii == li && jj == lj);
                    if (dM2 > 4.0f && !is_cc) continue;
                    float dM2_use = (dM2 > 3.92f) ? 3.92f : dM2;
                    float q = 1.0f - 0.25f * dM2_use;
                    float g_trunc = q * q;
                    float w_splat = sf.weight * std::max(0.03f, g_trunc * op_scale);
                    int cidx = ii * n + jj;
                    h->z_floor_grid[cidx] += w_splat * sf.pz;
                    h->floor_w_grid[cidx] += w_splat;
                    h->has_floor_grid[cidx] = 1;
                }
            }
        }

        uint8_t cls_id = classify_surfel(sf);
        sf.cls_id = cls_id;
        uint8_t has_hc = (sf.z_bot_hint >= 0.055f) ? 1 : 0;
        float hc_val = has_hc ? std::max(0.0f, sf.z_bot_hint) : 1.0f;
        float dyn_r = h->risk_grid[li * n + lj];

        int widx = static_cast<int>(h->world_surfels_kf.size());
        const float sf_f[15] = {
            sf.px, sf.py, sf.pz,
            sf.nx, sf.ny, sf.nz,
            su_vis, sv_vis,
            sf.tux, sf.tuy, sf.tuz,
            sf.z_bot_hint, std::max(sf.pz, sf.z_top_hint), hc_val, dyn_r
        };
        h->world_surfels_f32.insert(h->world_surfels_f32.end(), sf_f, sf_f + 15);
        uint8_t ut_c = static_cast<uint8_t>(std::min(255, static_cast<int>(sf.update_times)));
        uint8_t uhead[7] = {cls_id, has_hc, ut_c, sf.opacity_u8, sf.rgb[0], sf.rgb[1], sf.rgb[2]};
        h->world_surfels_u8.insert(h->world_surfels_u8.end(), uhead, uhead + 7);
        h->world_surfels_u8.insert(h->world_surfels_u8.end(), sf.swatch_2x2, sf.swatch_2x2 + 12);
        h->world_surfels_kf.push_back(sf.attach_kf_id);

        float uc = 0.0f, vc = 0.0f;
        double xc = 0.0, yc = 0.0, d = 0.0;
        if (proj_cam_full(sf.px, sf.py, sf.pz, uc, vc, xc, yc, d)) {
            double t1x = 3.0 * static_cast<double>(su_vis) * static_cast<double>(sf.tux);
            double t1y = 3.0 * static_cast<double>(su_vis) * static_cast<double>(sf.tuy);
            double t1z = 3.0 * static_cast<double>(su_vis) * static_cast<double>(sf.tuz);
            double t2x = 3.0 * static_cast<double>(sv_vis) * static_cast<double>(tvx);
            double t2y = 3.0 * static_cast<double>(sv_vis) * static_cast<double>(tvy);
            double t2z = 3.0 * static_cast<double>(sv_vis) * static_cast<double>(tvz);

            double inv_d = 1.0 / d;
            double inv_d2 = inv_d * inv_d;
            auto jac_proj = [&](double wx, double wy, double wz, double& du, double& dv) {
                double cx_t = r00 * wx + r01 * wy + r02 * wz;
                double cy_t = r10 * wx + r11 * wy + r12 * wz;
                double cz_t = r20 * wx + r21 * wy + r22 * wz;
                du = fx_160 * (cx_t * inv_d + xc * inv_d2 * cz_t);
                dv = -fy_160 * (cy_t * inv_d + yc * inv_d2 * cz_t);
            };
            double du1, dv1, du2, dv2;
            jac_proj(t1x, t1y, t1z, du1, dv1);
            jac_proj(t2x, t2y, t2z, du2, dv2);

            double A = du1 * du1 + du2 * du2 + 0.35;
            double B = du1 * dv1 + du2 * dv2;
            double C = dv1 * dv1 + dv2 * dv2 + 0.35;
            double tr = A + C;
            double disc = std::sqrt(std::max(0.0, (A - C) * (A - C) + 4.0 * B * B));
            float rx_px = clampf(static_cast<float>(std::sqrt(0.5 * (tr + disc))), 2.0f, 42.0f);
            float ry_px = clampf(static_cast<float>(std::sqrt(std::max(0.4, 0.5 * (tr - disc)))), 1.4f, 36.0f);
            float rot = static_cast<float>(0.5 * std::atan2(2.0 * B, A - C));
            const float cs_f[5] = {uc, vc, rx_px, ry_px, rot};
            h->cam_surfels_f32.insert(h->cam_surfels_f32.end(), cs_f, cs_f + 5);
            h->cam_surfels_widx.push_back(widx);
        }
    }

    for (int i = 0; i < n2; ++i) {
        if (h->floor_w_grid[i] > 0.0f) {
            h->z_floor_grid[i] /= h->floor_w_grid[i];
        }
    }

    // 3. Transient C-Space Inflation + Binary-Heap Incremental D* Lite
    auto t_plan_0 = std::chrono::steady_clock::now();
    int n_overhang_blocked = 0, n_crouch_cells = 0;
    std::vector<int> obs_coords;
    obs_coords.reserve(512);

    for (int li = 0; li < n; ++li) {
        for (int lj = 0; lj < n; ++lj) {
            int lidx = li * n + lj;
            float zf = h->has_floor_grid[lidx] ? h->z_floor_grid[lidx] : 0.0f;
            float hc = h->stixel_v_grid[lidx] ? (h->ceil_zmin_grid[lidx] - zf) : 1.0f;
            uint8_t oh_blk = (h->stixel_v_grid[lidx] && hc < 0.175f && h->obs_zmax_grid[lidx] >= 0.060f) ? 1 : 0;
            uint8_t crz = (h->stixel_v_grid[lidx] && hc >= 0.175f && hc <= 0.270f && h->obs_zmax_grid[lidx] >= 0.175f) ? 1 : 0;
            h->overhang_blocked_mask[lidx] = oh_blk;
            h->crouch_zone_mask[lidx] = crz;
            if (oh_blk && (h->ceil_zmin_grid[lidx] > zf + 0.048f)) ++n_overhang_blocked;
            if (crz) ++n_crouch_cells;

            float dz = 0.0f;
            if (h->floor_w_grid[lidx] > 0.0f) {
                int ni_l = (li > 0) ? (li - 1) : (n - 1), ni_r = (li + 1 < n) ? (li + 1) : 0;
                int nj_d = (lj > 0) ? (lj - 1) : (n - 1), nj_u = (lj + 1 < n) ? (lj + 1) : 0;
                if (h->floor_w_grid[ni_l * n + lj] > 0.0f) dz = std::max(dz, std::fabs(zf - h->z_floor_grid[ni_l * n + lj]));
                if (h->floor_w_grid[ni_r * n + lj] > 0.0f) dz = std::max(dz, std::fabs(zf - h->z_floor_grid[ni_r * n + lj]));
                if (h->floor_w_grid[li * n + nj_d] > 0.0f) dz = std::max(dz, std::fabs(zf - h->z_floor_grid[li * n + nj_d]));
                if (h->floor_w_grid[li * n + nj_u] > 0.0f) dz = std::max(dz, std::fabs(zf - h->z_floor_grid[li * n + nj_u]));
            }
            h->dz_grid[lidx] = dz;
            uint8_t grounded_obs = (h->stixel_v_grid[lidx] && h->ceil_zmin_grid[lidx] <= zf + 0.048f && h->obs_zmax_grid[lidx] >= 0.052f) ? 1 : 0;
            uint8_t raw_obs = ((h->has_floor_grid[lidx] && (zf > 0.052f || dz > 0.045f)) || grounded_obs || (h->obs3_grid[lidx] > 0.15f) || oh_blk) ? 1 : 0;
            h->raw_obs_mask[lidx] = raw_obs;
            if (raw_obs) obs_coords.push_back(lidx);
        }
    }

    std::fill(h->cspace_grid.begin(), h->cspace_grid.end(), 0.0);
    if (!obs_coords.empty()) {
        for (int idx_o : obs_coords) {
            int oi = idx_o / n, oj = idx_o % n;
            for (const auto& st : h->cspace_stamps) {
                int ti = oi + st.dli, tj = oj + st.dlj;
                if (ti >= 0 && ti < n && tj >= 0 && tj < n) {
                    double& dst = h->cspace_grid[ti * n + tj];
                    if (st.val > dst) dst = st.val;
                }
            }
        }
    }

    int n_cspace_inflated = 0;
    for (int i = 0; i < n2; ++i) {
        double cs = h->cspace_grid[i];
        if (cs > 1.0) ++n_cspace_inflated;
        double rv = h->risk_grid[i];
        double rr = (rv > 0.0f) ? std::pow(rv, 1.3) : 0.0;
        double cz = clampf(h->z_floor_grid[i], 0.0f, 0.05f);
        h->cost_grid[i] = cs + (h->crouch_zone_mask[i] ? 6.5 : 0.0) + 12.0 * h->dz_grid[i] + 4.0 * cz + 18.0 * rr;
    }

    int s_li = clampi(floor_div_m(duck_x, res) - i0, 1, n - 2);
    int s_lj = clampi(floor_div_m(duck_y, res) - j0, 1, n - 2);
    int g_li = clampi(floor_div_m(goal_x, res) - i0, 1, n - 2);
    int g_lj = clampi(floor_div_m(goal_y, res) - j0, 1, n - 2);

    if (h->cost_grid[s_li * n + s_lj] > 35.0) h->cost_grid[s_li * n + s_lj] = 0.0;
    if (h->cost_grid[g_li * n + g_lj] > 18.0) {
        int best_gi = g_li, best_gj = g_lj;
        double best_pen = h->cost_grid[g_li * n + g_lj];
        for (int dj = -8; dj <= 8; ++dj) {
            int nlj = clampi(g_lj + dj, 1, n - 2);
            for (int di = -5; di <= 5; ++di) {
                int nli = clampi(g_li + di, 1, n - 2);
                double pen = h->cost_grid[nli * n + nlj] + 0.12 * std::hypot(static_cast<double>(di), static_cast<double>(dj));
                if (pen < best_pen) { best_pen = pen; best_gi = nli; best_gj = nlj; }
            }
        }
        g_li = best_gi; g_lj = best_gj;
    }

    const int gw_i = i0 + g_li, gw_j = j0 + g_lj;
    static const int nb_dli[8] = {-1, 1, 0, 0, -1, -1, 1, 1};
    static const int nb_dlj[8] = {0, 0, -1, 1, -1, 1, -1, 1};
    static const double nb_len[8] = {1.0, 1.0, 1.0, 1.0, 1.4142, 1.4142, 1.4142, 1.4142};

    auto edge_cost = [&](int iu, int ju, int iv, int jv, double step_len) -> double {
        return step_len * (1.0 + 0.5 * h->cost_grid[iu * n + ju] + 0.5 * h->cost_grid[iv * n + jv]);
    };

    if (h->has_win_origin && h->has_last_start && h->goal_world_i == gw_i && h->goal_world_j == gw_j) {
        int di_win = i0 - h->win_origin_i, dj_win = j0 - h->win_origin_j;
        if ((di_win != 0 || dj_win != 0) && std::abs(di_win) <= 8 && std::abs(dj_win) <= 8) {
            std::vector<double> new_g(n2, 1e9), new_rhs(n2, 1e9), new_prev(n2, 0.0);
            int si0 = std::max(0, di_win), si1 = std::min(n, n + di_win);
            int sj0 = std::max(0, dj_win), sj1 = std::min(n, n + dj_win);
            for (int si = si0; si < si1; ++si) {
                int di = si - di_win;
                for (int sj = sj0; sj < sj1; ++sj) {
                    int dj = sj - dj_win;
                    new_g[di * n + dj] = h->dstar_g[si * n + sj];
                    new_rhs[di * n + dj] = h->dstar_rhs[si * n + sj];
                    new_prev[di * n + dj] = h->dstar_prev_cost[si * n + sj];
                }
            }
            h->dstar_g.swap(new_g);
            h->dstar_rhs.swap(new_rhs);
            h->dstar_prev_cost.swap(new_prev);
            h->last_s_li = clampi(h->last_s_li - di_win, 0, n - 1);
            h->last_s_lj = clampi(h->last_s_lj - dj_win, 0, n - 1);
            std::priority_queue<DStarPQNode, std::vector<DStarPQNode>, std::greater<DStarPQNode>> new_pq;
            while (!h->pq.empty()) {
                auto nd = h->pq.top(); h->pq.pop();
                int nli = nd.li - di_win, nlj = nd.lj - dj_win;
                if (nli >= 0 && nli < n && nlj >= 0 && nlj < n) new_pq.push({nd.k1, nd.k2, nli, nlj});
            }
            h->pq = std::move(new_pq);
            h->win_origin_i = i0; h->win_origin_j = j0;
        }
    }

    auto calc_key = [&](int li, int lj, double& k1, double& k2) {
        double gv = h->dstar_g[li * n + lj], rhsv = h->dstar_rhs[li * n + lj];
        double mv = (gv < rhsv) ? gv : rhsv;
        k1 = mv + std::hypot(static_cast<double>(s_li - li), static_cast<double>(s_lj - lj)) + h->dstar_km;
        k2 = mv;
    };
    auto push_inconsistent = [&](int li, int lj) {
        if (std::fabs(h->dstar_g[li * n + lj] - h->dstar_rhs[li * n + lj]) > 1e-6) {
            double k1, k2; calc_key(li, lj, k1, k2);
            h->pq.push({k1, k2, li, lj});
        }
    };
    auto recompute_rhs_push = [&](int li, int lj) {
        if (!(li == g_li && lj == g_lj)) {
            double best = 1e9;
            for (int k = 0; k < 8; ++k) {
                int nli = li + nb_dli[k], nlj = lj + nb_dlj[k];
                if (nli >= 0 && nli < n && nlj >= 0 && nlj < n) {
                    double cand = h->dstar_g[nli * n + nlj] + edge_cost(li, lj, nli, nlj, nb_len[k]);
                    if (cand < best) best = cand;
                }
            }
            h->dstar_rhs[li * n + lj] = best;
        }
        push_inconsistent(li, lj);
    };

    bool can_inc = h->has_win_origin && h->has_last_start &&
                   h->goal_world_i == gw_i && h->goal_world_j == gw_j &&
                   h->win_origin_i == i0 && h->win_origin_j == j0;
    if (can_inc) {
        h->dstar_km += std::hypot(static_cast<double>(h->last_s_li - s_li), static_cast<double>(h->last_s_lj - s_lj));
        h->touched_list.clear();
        for (int li = 0; li < n; ++li) {
            for (int lj = 0; lj < n; ++lj) {
                int lidx = li * n + lj;
                if (std::fabs(h->cost_grid[lidx] - h->dstar_prev_cost[lidx]) > 0.35) {
                    if (!h->touched_mark[lidx]) { h->touched_mark[lidx] = 1; h->touched_list.push_back(lidx); }
                    for (int k = 0; k < 8; ++k) {
                        int nli = li + nb_dli[k], nlj = lj + nb_dlj[k];
                        if (nli >= 0 && nli < n && nlj >= 0 && nlj < n) {
                            int nidx = nli * n + nlj;
                            if (!h->touched_mark[nidx]) { h->touched_mark[nidx] = 1; h->touched_list.push_back(nidx); }
                        }
                    }
                }
            }
        }
        for (int uidx : h->touched_list) {
            h->touched_mark[uidx] = 0;
            recompute_rhs_push(uidx / n, uidx % n);
        }
        push_inconsistent(s_li, s_lj);
        h->dstar_replan_count += 1;
    } else {
        while (!h->pq.empty()) h->pq.pop();
        std::fill(h->dstar_g.begin(), h->dstar_g.end(), 1e9);
        std::fill(h->dstar_rhs.begin(), h->dstar_rhs.end(), 1e9);
        h->dstar_km = 0.0;
        h->dstar_rhs[g_li * n + g_lj] = 0.0;
        double k1, k2; calc_key(g_li, g_lj, k1, k2);
        h->pq.push({k1, k2, g_li, g_lj});
    }

    auto compute_shortest_path = [&]() -> int {
        const int max_iters = 7500;
        int it = 0;
        while (!h->pq.empty() && it < max_iters) {
            double ks1, ks2; calc_key(s_li, s_lj, ks1, ks2);
            auto top = h->pq.top();
            if ((top.k1 > ks1 || (top.k1 == ks1 && top.k2 >= ks2)) &&
                std::fabs(h->dstar_rhs[s_li * n + s_lj] - h->dstar_g[s_li * n + s_lj]) <= 1e-6) {
                break;
            }
            h->pq.pop();
            int u_li = top.li, u_lj = top.lj, u_idx = u_li * n + u_lj;
            double gu = h->dstar_g[u_idx], rhsu = h->dstar_rhs[u_idx];
            if (std::fabs(gu - rhsu) <= 1e-6) continue;
            double ka1, ka2; calc_key(u_li, u_lj, ka1, ka2);
            if (top.k1 < ka1 || (top.k1 == ka1 && top.k2 < ka2)) {
                h->pq.push({ka1, ka2, u_li, u_lj});
            } else if (gu > rhsu) {
                h->dstar_g[u_idx] = rhsu;
                for (int k = 0; k < 8; ++k) {
                    int pli = u_li + nb_dli[k], plj = u_lj + nb_dlj[k];
                    if (pli >= 0 && pli < n && plj >= 0 && plj < n) {
                        if (!(pli == g_li && plj == g_lj)) {
                            double cand = rhsu + edge_cost(pli, plj, u_li, u_lj, nb_len[k]);
                            if (cand < h->dstar_rhs[pli * n + plj]) h->dstar_rhs[pli * n + plj] = cand;
                        }
                        push_inconsistent(pli, plj);
                    }
                }
                ++it;
            } else {
                double g_old = gu;
                h->dstar_g[u_idx] = 1e9;
                recompute_rhs_push(u_li, u_lj);
                for (int k = 0; k < 8; ++k) {
                    int pli = u_li + nb_dli[k], plj = u_lj + nb_dlj[k];
                    if (pli >= 0 && pli < n && plj >= 0 && plj < n) {
                        if (std::fabs(h->dstar_rhs[pli * n + plj] - (edge_cost(pli, plj, u_li, u_lj, nb_len[k]) + g_old)) <= 1e-4) {
                            recompute_rhs_push(pli, plj);
                        } else {
                            push_inconsistent(pli, plj);
                        }
                    }
                }
                ++it;
            }
        }
        return it;
    };

    int n_expansions = compute_shortest_path();
    if (h->dstar_g[s_li * n + s_lj] >= 1e8) {
        while (!h->pq.empty()) h->pq.pop();
        std::fill(h->dstar_g.begin(), h->dstar_g.end(), 1e9);
        std::fill(h->dstar_rhs.begin(), h->dstar_rhs.end(), 1e9);
        h->dstar_km = 0.0;
        h->dstar_rhs[g_li * n + g_lj] = 0.0;
        double k1, k2; calc_key(g_li, g_lj, k1, k2);
        h->pq.push({k1, k2, g_li, g_lj});
        n_expansions += compute_shortest_path();
    }

    h->dstar_prev_cost = h->cost_grid;
    h->has_last_start = true;
    h->last_s_li = s_li; h->last_s_lj = s_lj;
    h->goal_world_i = gw_i; h->goal_world_j = gw_j;
    h->has_win_origin = true;
    h->win_origin_i = i0; h->win_origin_j = j0;

    std::vector<std::pair<int, int>> raw_cells;
    raw_cells.reserve(n * 3 + 2);
    std::vector<int> trace_clear;
    raw_cells.push_back({s_li, s_lj});
    h->visited_trace[s_li * n + s_lj] = 1;
    trace_clear.push_back(s_li * n + s_lj);
    int cli = s_li, clj = s_lj;
    for (int st = 0; st < n * 3; ++st) {
        if (cli == g_li && clj == g_lj) break;
        int bni = -1, bnj = -1;
        double bval = 1e9;
        for (int k = 0; k < 8; ++k) {
            int nli = cli + nb_dli[k], nlj = clj + nb_dlj[k];
            if (nli >= 0 && nli < n && nlj >= 0 && nlj < n && !h->visited_trace[nli * n + nlj]) {
                double val = h->dstar_g[nli * n + nlj] + edge_cost(cli, clj, nli, nlj, nb_len[k]);
                if (val < bval) { bval = val; bni = nli; bnj = nlj; }
            }
        }
        if (bni < 0 || bval >= 1e8) {
            raw_cells.push_back({g_li, g_lj});
            break;
        }
        cli = bni; clj = bnj;
        h->visited_trace[cli * n + clj] = 1;
        trace_clear.push_back(cli * n + clj);
        raw_cells.push_back({cli, clj});
    }
    for (int tc : trace_clear) h->visited_trace[tc] = 0;

    int crouch_req = 0, crouch_imm = 0;
    for (const auto& rc : raw_cells) {
        int rli = rc.first, rlj = rc.second;
        if (rli >= 0 && rli < n && rlj >= 0 && rlj < n && h->crouch_zone_mask[rli * n + rlj]) {
            crouch_req = 1;
            float xw = (i0 + rli + 0.5f) * res;
            float yw = (j0 + rlj + 0.5f) * res;
            if (std::hypot(xw - duck_x, yw - duck_y) <= 0.32f) crouch_imm = 1;
        }
    }

    auto cspace_line_free = [&](const std::pair<int, int>& c0, const std::pair<int, int>& c1) -> bool {
        int steps = std::max(std::abs(c1.first - c0.first), std::abs(c1.second - c0.second)) * 2 + 1;
        for (int sk = 1; sk < steps; ++sk) {
            double as = static_cast<double>(sk) / static_cast<double>(steps);
            int lis = static_cast<int>(std::llround(c0.first + as * (c1.first - c0.first)));
            int ljs = static_cast<int>(std::llround(c0.second + as * (c1.second - c0.second)));
            if (h->cost_grid[lis * n + ljs] > 8.5) return false;
        }
        return true;
    };

    if (raw_cells.size() >= 3) {
        std::vector<std::pair<int, int>> pruned;
        pruned.reserve(raw_cells.size());
        pruned.push_back(raw_cells[0]);
        int icur = 0, msz = static_cast<int>(raw_cells.size());
        while (icur < msz - 1) {
            int inext = icur + 1;
            int lim = std::min(msz - 1, icur + 8);
            for (int itry = lim; itry > icur + 1; --itry) {
                if (cspace_line_free(raw_cells[icur], raw_cells[itry])) { inext = itry; break; }
            }
            const auto& cfrom = raw_cells[icur];
            const auto& cto = raw_cells[inext];
            double dist_ch = std::hypot(static_cast<double>(cto.first - cfrom.first), static_cast<double>(cto.second - cfrom.second));
            int nsub = std::max(1, static_cast<int>(std::llround(dist_ch / 2.2)));
            for (int si = 1; si <= nsub; ++si) {
                double asub = static_cast<double>(si) / static_cast<double>(nsub);
                pruned.push_back({
                    static_cast<int>(std::llround(cfrom.first + asub * (cto.first - cfrom.first))),
                    static_cast<int>(std::llround(cfrom.second + asub * (cto.second - cfrom.second)))
                });
            }
            icur = inext;
        }
        raw_cells.swap(pruned);
    }

    int np = static_cast<int>(raw_cells.size());
    h->path_xyz_f32.resize(np * 3);
    for (int i = 0; i < np; ++i) {
        int li = raw_cells[i].first, lj = raw_cells[i].second;
        int lidx = li * n + lj;
        float xw = (i0 + li + 0.5f) * res;
        float yw = (j0 + lj + 0.5f) * res;
        float zw = h->has_floor_grid[lidx] ? h->z_floor_grid[lidx] : 0.0f;
        if (li >= 0 && li < n && lj >= 0 && lj < n && h->crouch_zone_mask[lidx]) {
            crouch_req = 1;
            if (std::hypot(xw - duck_x, yw - duck_y) <= 0.32f) crouch_imm = 1;
        }
        h->path_xyz_f32[i * 3 + 0] = xw;
        h->path_xyz_f32[i * 3 + 1] = yw;
        h->path_xyz_f32[i * 3 + 2] = zw;
    }
    if (np >= 1) {
        h->path_xyz_f32[0] = duck_x;
        h->path_xyz_f32[1] = duck_y;
        h->path_xyz_f32[(np - 1) * 3 + 0] = goal_x;
        h->path_xyz_f32[(np - 1) * 3 + 1] = goal_y;
    }
    if (np >= 4) {
        std::vector<float> sm = h->path_xyz_f32;
        for (int i = 1; i < np - 1; ++i) {
            sm[i * 3 + 0] = 0.25f * h->path_xyz_f32[(i - 1) * 3 + 0] + 0.50f * h->path_xyz_f32[i * 3 + 0] + 0.25f * h->path_xyz_f32[(i + 1) * 3 + 0];
            sm[i * 3 + 1] = 0.25f * h->path_xyz_f32[(i - 1) * 3 + 1] + 0.50f * h->path_xyz_f32[i * 3 + 1] + 0.25f * h->path_xyz_f32[(i + 1) * 3 + 1];
        }
        h->path_xyz_f32.swap(sm);
    }

    h->path_uv_f32.clear();
    for (int i = 0; i < np; ++i) {
        float u = 0.0f, v = 0.0f;
        double xc = 0.0, yc = 0.0, d = 0.0;
        if (proj_cam_full(h->path_xyz_f32[i * 3 + 0], h->path_xyz_f32[i * 3 + 1], h->path_xyz_f32[i * 3 + 2] + 0.008f, u, v, xc, yc, d)) {
            h->path_uv_f32.push_back(u);
            h->path_uv_f32.push_back(v);
        }
    }

    // Build transient C-space summary + Map 2 + Map 3 export buffers right away
    h->active_cells_f32.clear();
    h->active_cells_u8.clear();
    h->dyn_cells_f32.clear();
    h->obs3_cells_f32.clear();
    for (int li = 0; li < n; ++li) {
        for (int lj = 0; lj < n; ++lj) {
            int lidx = li * n + lj;
            uint8_t hs = h->stixel_v_grid[lidx];
            if (h->has_floor_grid[lidx] || hs) {
                float zc = h->has_floor_grid[lidx] ? h->z_floor_grid[lidx] : 0.0f;
                float zsmin = hs ? h->ceil_zmin_grid[lidx] : 1.0f;
                float zsmax = hs ? h->obs_zmax_grid[lidx] : zc;
                uint8_t cls_c = 0;
                if (hs && zsmin > zc + 0.048f && zsmax >= 0.085f) cls_c = 4;
                else if (zc > 0.052f || (hs && zsmin <= zc + 0.048f && zsmax >= 0.060f)) cls_c = 3;
                else if (zc > 0.018f) cls_c = 2;
                else if (zc > 0.008f) cls_c = 1;
                float zeff = (hs && zsmax >= 0.060f) ? zsmax : zc;
                float fc[6] = {(i0 + li + 0.5f) * res, (j0 + lj + 0.5f) * res, zeff, zc, zsmin, zsmax};
                h->active_cells_f32.insert(h->active_cells_f32.end(), fc, fc + 6);
                uint8_t hc_wall = (cls_c == 4 && (zsmin - zc) < 0.175f) ? 1 : 0;
                h->active_cells_u8.push_back(cls_c);
                h->active_cells_u8.push_back(hs);
                h->active_cells_u8.push_back(hc_wall);
            }
        }
    }
    for (int idx = 0; idx < n2; ++idx) {
        if (h->dyn_occ[idx] >= 0.08f || h->dyn_risk[idx] >= 0.12f) {
            int iw = h->dyn_tag_i[idx], jw = h->dyn_tag_j[idx];
            if (iw >= i0 && iw <= i_max && jw >= j0 && jw <= j_max) {
                float dc[7] = {
                    (iw + 0.5f) * res, (jw + 0.5f) * res, h->dyn_z[idx],
                    h->dyn_occ[idx], h->dyn_risk[idx], h->dyn_vx[idx], h->dyn_vy[idx]
                };
                h->dyn_cells_f32.insert(h->dyn_cells_f32.end(), dc, dc + 7);
            }
        }
        if (h->obs_unres[idx] >= 0.10f) {
            int iw = h->obs_tag_i[idx], jw = h->obs_tag_j[idx];
            if (iw >= i0 && iw <= i_max && jw >= j0 && jw <= j_max) {
                float oc[4] = {(iw + 0.5f) * res, (jw + 0.5f) * res, h->obs_z[idx], h->obs_unres[idx]};
                h->obs3_cells_f32.insert(h->obs3_cells_f32.end(), oc, oc + 4);
            }
        }
    }

    auto t_plan_1 = std::chrono::steady_clock::now();
    float plan_ms = std::chrono::duration<float, std::milli>(t_plan_1 - t_plan_0).count();
    float g_start = static_cast<float>(h->dstar_g[s_li * n + s_lj]);
    float path_cost_m = (g_start < 1e8f) ? (g_start * res) : 0.0f;

    out_counts_12[0] = n_cspace_inflated;
    out_counts_12[1] = n_overhang_blocked;
    out_counts_12[2] = n_crouch_cells;
    out_counts_12[3] = crouch_req;
    out_counts_12[4] = crouch_imm;
    out_counts_12[5] = static_cast<int>(h->inactive_surfels.size());
    out_counts_12[6] = h->total_pruned_outliers;
    out_counts_12[7] = n_expansions;
    out_counts_12[8] = static_cast<int>(h->world_surfels_kf.size());
    out_counts_12[9] = static_cast<int>(h->cam_surfels_widx.size());
    out_counts_12[10] = h->dstar_replan_count;
    out_counts_12[11] = static_cast<int>(h->active_cells_u8.size() / 3);

    out_metrics_4[0] = plan_ms;
    out_metrics_4[1] = path_cost_m;
    out_metrics_4[2] = static_cast<float>(np);
    out_metrics_4[3] = static_cast<float>(h->path_uv_f32.size() / 2);
}

MD_API void md_surfel_get_plan_buffers(
    void* handle,
    float* out_world_surfels_f32_15, uint8_t* out_world_surfels_u8_19, int32_t* out_world_surfels_kf,
    float* out_cam_surfels_f32_5, int32_t* out_cam_surfels_widx,
    float* out_path_xyz_f32, float* out_path_uv_f32,
    int* out_surfel_cls_5
) {
    auto* h = static_cast<MdSurfelMapHandle*>(handle);
    if (!h) return;
    std::lock_guard<std::mutex> lk(h->mtx);
    if (!h->world_surfels_f32.empty() && out_world_surfels_f32_15)
        std::memcpy(out_world_surfels_f32_15, h->world_surfels_f32.data(), h->world_surfels_f32.size() * sizeof(float));
    if (!h->world_surfels_u8.empty() && out_world_surfels_u8_19)
        std::memcpy(out_world_surfels_u8_19, h->world_surfels_u8.data(), h->world_surfels_u8.size());
    if (!h->world_surfels_kf.empty() && out_world_surfels_kf)
        std::memcpy(out_world_surfels_kf, h->world_surfels_kf.data(), h->world_surfels_kf.size() * sizeof(int32_t));
    if (!h->cam_surfels_f32.empty() && out_cam_surfels_f32_5)
        std::memcpy(out_cam_surfels_f32_5, h->cam_surfels_f32.data(), h->cam_surfels_f32.size() * sizeof(float));
    if (!h->cam_surfels_widx.empty() && out_cam_surfels_widx)
        std::memcpy(out_cam_surfels_widx, h->cam_surfels_widx.data(), h->cam_surfels_widx.size() * sizeof(int32_t));
    if (!h->path_xyz_f32.empty() && out_path_xyz_f32)
        std::memcpy(out_path_xyz_f32, h->path_xyz_f32.data(), h->path_xyz_f32.size() * sizeof(float));
    if (!h->path_uv_f32.empty() && out_path_uv_f32)
        std::memcpy(out_path_uv_f32, h->path_uv_f32.data(), h->path_uv_f32.size() * sizeof(float));
    if (out_surfel_cls_5) {
        int c[5] = {0, 0, 0, 0, 0};
        size_t m = h->world_surfels_kf.size();
        for (size_t i = 0; i < m; ++i) {
            uint8_t k = h->world_surfels_u8[i * 19];
            if (k < 5) ++c[k];
        }
        std::memcpy(out_surfel_cls_5, c, sizeof(c));
    }
}

MD_API void md_surfel_get_export_counts_and_buffers(
    void* handle,
    int* out_counts_8,
    float* out_active_f32_6, uint8_t* out_active_u8_3,
    float* out_dyn_f32_7, float* out_obs3_f32_4
) {
    auto* h = static_cast<MdSurfelMapHandle*>(handle);
    if (!h) return;
    std::lock_guard<std::mutex> lk(h->mtx);
    if (out_counts_8) {
        int cls_cnt[5] = {0, 0, 0, 0, 0};
        size_t nc = h->active_cells_u8.size() / 3;
        for (size_t i = 0; i < nc; ++i) {
            uint8_t k = h->active_cells_u8[i * 3];
            if (k < 5) ++cls_cnt[k];
        }
        for (int k = 0; k < 5; ++k) out_counts_8[k] = cls_cnt[k];
        out_counts_8[5] = static_cast<int>(nc);
        out_counts_8[6] = static_cast<int>(h->dyn_cells_f32.size() / 7);
        out_counts_8[7] = static_cast<int>(h->obs3_cells_f32.size() / 4);
    }
    if (!h->active_cells_f32.empty() && out_active_f32_6)
        std::memcpy(out_active_f32_6, h->active_cells_f32.data(), h->active_cells_f32.size() * sizeof(float));
    if (!h->active_cells_u8.empty() && out_active_u8_3)
        std::memcpy(out_active_u8_3, h->active_cells_u8.data(), h->active_cells_u8.size());
    if (!h->dyn_cells_f32.empty() && out_dyn_f32_7)
        std::memcpy(out_dyn_f32_7, h->dyn_cells_f32.data(), h->dyn_cells_f32.size() * sizeof(float));
    if (!h->obs3_cells_f32.empty() && out_obs3_f32_4)
        std::memcpy(out_obs3_f32_4, h->obs3_cells_f32.data(), h->obs3_cells_f32.size() * sizeof(float));
}

// =================================================================================================
// 5. GTSAM Sliding-Window SE(2)+Point2 Solver & 100 Hz Legged Invariant EKF
// =================================================================================================

namespace {

inline void mat3_mul(const double* A, const double* B, double* C) {
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            C[i * 3 + j] = A[i * 3 + 0] * B[0 * 3 + j] + A[i * 3 + 1] * B[1 * 3 + j] + A[i * 3 + 2] * B[2 * 3 + j];
        }
    }
}

inline void mat3_vec(const double* A, const double* v, double* o) {
    o[0] = A[0] * v[0] + A[1] * v[1] + A[2] * v[2];
    o[1] = A[3] * v[0] + A[4] * v[1] + A[5] * v[2];
    o[2] = A[6] * v[0] + A[7] * v[1] + A[8] * v[2];
}

void build_cad_rot(double w, double x, double y, double z, double* R) {
    double n = std::sqrt(w * w + x * x + y * y + z * z);
    w /= n; x /= n; y /= n; z /= n;
    R[0] = 1.0 - 2.0 * (y * y + z * z); R[1] = 2.0 * (x * y - w * z);       R[2] = 2.0 * (x * z + w * y);
    R[3] = 2.0 * (x * y + w * z);       R[4] = 1.0 - 2.0 * (x * x + z * z); R[5] = 2.0 * (y * z - w * x);
    R[6] = 2.0 * (x * z - w * y);       R[7] = 2.0 * (y * z + w * x);       R[8] = 1.0 - 2.0 * (x * x + y * y);
}

void foot_fk_internal(bool is_left, const double* q_deg_5, double* out_xyz_3) {
    static bool init = false;
    static double L_pos[5][3], L_R[5][9], R_pos[5][3], R_R[5][9];
    static const double L_site[3] = {0.022982865, -0.0053683133, -0.033328407};
    static const double R_site[3] = {0.022982865,  0.0053683132, -0.033328408};
    if (!init) {
        const double lp[5][3] = {{0.02, 0.0175, -0.026}, {0.0, -0.0145, 0.0145}, {0.0, 0.0225, -0.0165}, {0.041977, 0.0, 0.0}, {0.042, 0.0, -0.024}};
        const double lq[5][4] = {{-2.59734e-06, 0.707105, -0.707108, 2.59735e-06}, {0.499998, 0.5, -0.5, 0.500002}, {0.617278, -0.61728, 0.344915, 0.344916}, {-3.20658e-06, 0.872964, -0.487784, 1.79173e-06}, {-3.67321e-06, -1.0, 0.0, 0.0}};
        const double rp[5][3] = {{0.02, -0.0175, -0.026}, {0.0, -0.0145, 0.0145}, {0.0, 0.0225, -0.0165}, {0.041977, 0.0, 0.0}, {0.042, 0.0, -0.024}};
        const double rq[5][4] = {{-2.59734e-06, 0.707105, -0.707108, 2.59735e-06}, {0.499998, 0.5, 0.5, -0.500002}, {-0.344919, 0.344913, -0.617281, -0.617276}, {-3.20658e-06, 0.872964, 0.487784, -1.79173e-06}, {-3.67321e-06, -1.0, 0.0, 0.0}};
        for (int i = 0; i < 5; ++i) {
            std::memcpy(L_pos[i], lp[i], sizeof(lp[i]));
            std::memcpy(R_pos[i], rp[i], sizeof(rp[i]));
            build_cad_rot(lq[i][0], lq[i][1], lq[i][2], lq[i][3], L_R[i]);
            build_cad_rot(rq[i][0], rq[i][1], rq[i][2], rq[i][3], R_R[i]);
        }
        init = true;
    }

    double R[9] = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    double p[3] = {0.0, 0.0, 0.0};
    const double d2r = kPiD / 180.0;
    for (int i = 0; i < 5; ++i) {
        const double* pi = is_left ? L_pos[i] : R_pos[i];
        const double* Ri = is_left ? L_R[i] : R_R[i];
        double dp[3]; mat3_vec(R, pi, dp);
        p[0] += dp[0]; p[1] += dp[1]; p[2] += dp[2];
        double R_tmp[9], R_next[9];
        mat3_mul(R, Ri, R_tmp);
        double rad = q_deg_5[i] * d2r;
        double c = std::cos(rad), s = std::sin(rad);
        double Rz[9] = {c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0};
        mat3_mul(R_tmp, Rz, R_next);
        std::memcpy(R, R_next, sizeof(R));
    }
    double ps[3];
    mat3_vec(R, is_left ? L_site : R_site, ps);
    out_xyz_3[0] = p[0] + ps[0];
    out_xyz_3[1] = p[1] + ps[1];
    out_xyz_3[2] = p[2] + ps[2];
}

}  // namespace

MD_API void md_foot_fk_3d(int is_left, const double* q_deg_5, double* out_xyz_3) {
    foot_fk_internal(is_left != 0, q_deg_5, out_xyz_3);
}

MD_API void md_legged_ekf_step(
    double dt,
    const double* imu_acc_3, const double* imu_gyro_3,
    const double* q_left_5, const double* q_right_5,
    const double* rot_in_9,
    double* p_iekf_3, double* v_iekf_3,
    double* p_imu_3, double* v_imu_3,
    double* bg_est_3, double* ba_est_3,
    double* yaw_inout,
    double* prev_fk_L_3, double* prev_fk_R_3,
    int* fk_init_flag,
    int* prev_lr_contact_2,
    double* d_L_inout_3, double* d_R_inout_3,
    int has_dL, int has_dR,
    double* out_fk_L_3, double* out_fk_R_3,
    int* out_flags_6  // [left_c, right_c, sw_L, sw_R, slip_inc, zaru_inc]
) {
    double rot[9];
    std::memcpy(rot, rot_in_9, sizeof(rot));
    double anorm = std::sqrt(imu_acc_3[0] * imu_acc_3[0] + imu_acc_3[1] * imu_acc_3[1] + imu_acc_3[2] * imu_acc_3[2]);
    if (anorm > 1.0) {
        double zw[3] = {-imu_acc_3[0] / anorm, -imu_acc_3[1] / anorm, -imu_acc_3[2] / anorm};
        double yb[3] = {0.0, zw[2], -zw[1]};
        double yn = std::sqrt(yb[0] * yb[0] + yb[1] * yb[1] + yb[2] * yb[2]);
        if (yn > 1e-6) { yb[0] /= yn; yb[1] /= yn; yb[2] /= yn; }
        else { yb[0] = 0.0; yb[1] = 1.0; yb[2] = 0.0; }
        double xb[3] = {
            yb[1] * zw[2] - yb[2] * zw[1],
            yb[2] * zw[0] - yb[0] * zw[2],
            yb[0] * zw[1] - yb[1] * zw[0]
        };
        double R_rp[9] = {xb[0], xb[1], xb[2], yb[0], yb[1], yb[2], zw[0], zw[1], zw[2]};
        double g_corr[3] = {imu_gyro_3[0] - bg_est_3[0], imu_gyro_3[1] - bg_est_3[1], imu_gyro_3[2] - bg_est_3[2]};
        double omega_z = R_rp[6] * g_corr[0] + R_rp[7] * g_corr[1] + R_rp[8] * g_corr[2];
        double yaw = wrap_angle_d(*yaw_inout + omega_z * dt);
        *yaw_inout = yaw;
        double cy = std::cos(yaw), sy = std::sin(yaw);
        double R_yaw[9] = {cy, -sy, 0.0, sy, cy, 0.0, 0.0, 0.0, 1.0};
        mat3_mul(R_yaw, R_rp, rot);
    }

    double fkL[3], fkR[3];
    foot_fk_internal(true, q_left_5, fkL);
    foot_fk_internal(false, q_right_5, fkR);
    std::memcpy(out_fk_L_3, fkL, sizeof(fkL));
    std::memcpy(out_fk_R_3, fkR, sizeof(fkR));

    if (*fk_init_flag == 0) {
        *fk_init_flag = 1;
        std::memcpy(prev_fk_L_3, fkL, sizeof(fkL));
        std::memcpy(prev_fk_R_3, fkR, sizeof(fkR));
        double rfL[3], rfR[3];
        mat3_vec(rot, fkL, rfL);
        mat3_vec(rot, fkR, rfR);
        for (int a = 0; a < 3; ++a) {
            d_L_inout_3[a] = p_iekf_3[a] + rfL[a];
            d_R_inout_3[a] = p_iekf_3[a] + rfR[a];
        }
        has_dL = 1;
        has_dR = 1;
    }

    double inv_dt = 1.0 / std::max(dt, 1e-3);
    double vfkL = std::sqrt(
        std::pow((fkL[0] - prev_fk_L_3[0]) * inv_dt, 2.0)
        + std::pow((fkL[1] - prev_fk_L_3[1]) * inv_dt, 2.0)
        + std::pow((fkL[2] - prev_fk_L_3[2]) * inv_dt, 2.0));
    double vfkR = std::sqrt(
        std::pow((fkR[0] - prev_fk_R_3[0]) * inv_dt, 2.0)
        + std::pow((fkR[1] - prev_fk_R_3[1]) * inv_dt, 2.0)
        + std::pow((fkR[2] - prev_fk_R_3[2]) * inv_dt, 2.0));
    std::memcpy(prev_fk_L_3, fkL, sizeof(fkL));
    std::memcpy(prev_fk_R_3, fkR, sizeof(fkR));

    int lc = (fkL[2] <= fkR[2] + 0.004 && vfkL < 0.35) ? 1 : 0;
    int rc = (fkR[2] <= fkL[2] + 0.004 && vfkR < 0.35) ? 1 : 0;
    if (!lc && !rc) {
        if (fkL[2] <= fkR[2]) lc = 1; else rc = 1;
    }

    int zaru_inc = 0;
    double gnorm = std::sqrt(imu_gyro_3[0] * imu_gyro_3[0] + imu_gyro_3[1] * imu_gyro_3[1] + imu_gyro_3[2] * imu_gyro_3[2]);
    if (lc && rc && vfkL < 0.04 && vfkR < 0.04 && gnorm < 0.08) {
        for (int a = 0; a < 3; ++a) bg_est_3[a] = clampd(0.98 * bg_est_3[a] + 0.02 * imu_gyro_3[a], -0.08, 0.08);
        zaru_inc = 1;
    }

    int sw_L = (lc && !prev_lr_contact_2[0]) ? 1 : 0;
    int sw_R = (rc && !prev_lr_contact_2[1]) ? 1 : 0;
    if (sw_L) {
        double rfL[3]; mat3_vec(rot, fkL, rfL);
        for (int a = 0; a < 3; ++a) d_L_inout_3[a] = p_iekf_3[a] + rfL[a];
        has_dL = 1;
    }
    if (sw_R) {
        double rfR[3]; mat3_vec(rot, fkR, rfR);
        for (int a = 0; a < 3; ++a) d_R_inout_3[a] = p_iekf_3[a] + rfR[a];
        has_dR = 1;
    }
    prev_lr_contact_2[0] = lc;
    prev_lr_contact_2[1] = rc;

    double a_body_c[3] = {imu_acc_3[0] - ba_est_3[0], imu_acc_3[1] - ba_est_3[1], imu_acc_3[2] - ba_est_3[2]};
    double a_world[3]; mat3_vec(rot, a_body_c, a_world);
    a_world[2] += 9.81;

    for (int a = 0; a < 3; ++a) {
        v_imu_3[a] += a_world[a] * dt;
        p_imu_3[a] += v_imu_3[a] * dt;
        v_iekf_3[a] = 0.85 * v_iekf_3[a] + a_world[a] * dt;
    }
    double p_pred[3] = {p_iekf_3[0] + v_iekf_3[0] * dt, p_iekf_3[1] + v_iekf_3[1] * dt, p_iekf_3[2] + v_iekf_3[2] * dt};

    double w_tot = 0.0, n_meas = 0.0;
    double p_sum[3] = {0.0, 0.0, 0.0};
    if (lc && has_dL) {
        double rfL[3]; mat3_vec(rot, fkL, rfL);
        double pmL[3] = {d_L_inout_3[0] - rfL[0], d_L_inout_3[1] - rfL[1], d_L_inout_3[2] - rfL[2]};
        double inn = std::sqrt(std::pow(pmL[0] - p_pred[0], 2.0) + std::pow(pmL[1] - p_pred[1], 2.0) + std::pow(pmL[2] - p_pred[2], 2.0));
        double wl = 1.0 / (1.0 + std::pow(vfkL / 0.22, 2.0) + std::pow(inn / 0.038, 2.0));
        w_tot += wl; n_meas += 1.0;
        for (int a = 0; a < 3; ++a) p_sum[a] += wl * pmL[a];
    }
    if (rc && has_dR) {
        double rfR[3]; mat3_vec(rot, fkR, rfR);
        double pmR[3] = {d_R_inout_3[0] - rfR[0], d_R_inout_3[1] - rfR[1], d_R_inout_3[2] - rfR[2]};
        double inn = std::sqrt(std::pow(pmR[0] - p_pred[0], 2.0) + std::pow(pmR[1] - p_pred[1], 2.0) + std::pow(pmR[2] - p_pred[2], 2.0));
        double wr = 1.0 / (1.0 + std::pow(vfkR / 0.22, 2.0) + std::pow(inn / 0.038, 2.0));
        w_tot += wr; n_meas += 1.0;
        for (int a = 0; a < 3; ++a) p_sum[a] += wr * pmR[a];
    }

    int slip_inc = 0;
    if (n_meas > 0.5) {
        double mean_w = w_tot / n_meas;
        if (mean_w < 0.50) slip_inc = 1;
        double denom_w = std::max(w_tot, 1e-6);
        double kgain = 0.78 * mean_w;
        double innov[3];
        for (int a = 0; a < 3; ++a) {
            double pc_a = p_sum[a] / denom_w;
            innov[a] = pc_a - p_pred[a];
            p_iekf_3[a] = p_pred[a] + kgain * innov[a];
            v_iekf_3[a] = (p_iekf_3[a] - (p_pred[a] - v_iekf_3[a] * dt)) * inv_dt;
        }
        if (mean_w > 0.65) {
            double inv_dt_b = 1.0 / std::max(dt, 1e-2);
            double ninn[3] = {-innov[0] * inv_dt_b, -innov[1] * inv_dt_b, -innov[2] * inv_dt_b};
            for (int a = 0; a < 3; ++a) {
                double corr = rot[0 * 3 + a] * ninn[0] + rot[1 * 3 + a] * ninn[1] + rot[2 * 3 + a] * ninn[2];
                ba_est_3[a] = clampd(ba_est_3[a] + 0.015 * corr, -0.4, 0.4);
            }
        }
    } else {
        std::memcpy(p_iekf_3, p_pred, sizeof(p_pred));
    }

    out_flags_6[0] = lc;
    out_flags_6[1] = rc;
    out_flags_6[2] = sw_L;
    out_flags_6[3] = sw_R;
    out_flags_6[4] = slip_inc;
    out_flags_6[5] = zaru_inc;
}

MD_API int md_gtsam_optimize_sliding_window(
    int n_poses, int start_pose,
    const double* anchor_pose_3,
    double* poses_xyth,
    int n_lands, double* lands_xy,
    int n_bf, const double* bf_data_9, uint8_t* out_bf_rej,
    int n_br, const double* br_data_6, uint8_t* out_br_rej,
    int max_iters
) {
    if (n_poses <= 1) return 0;
    const int n_act = n_poses - start_pose;
    const int dim = 3 * n_act + 2 * n_lands;
    std::vector<double> H(dim * dim), b_vec(dim), delta(dim);
    std::memset(out_bf_rej, 0, n_bf);
    std::memset(out_br_rej, 0, n_br);

    int iters_run = 0;
    for (int it = 0; it < max_iters; ++it) {
        ++iters_run;
        std::fill(H.begin(), H.end(), 0.0);
        std::fill(b_vec.begin(), b_vec.end(), 0.0);

        // 1. Anchor prior at start_pose (w = 1e6)
        const double* p_anc = poses_xyth + start_pose * 3;
        H[0 * dim + 0] += 1e6;
        H[1 * dim + 1] += 1e6;
        H[2 * dim + 2] += 1e6;
        b_vec[0] += 1e6 * (p_anc[0] - anchor_pose_3[0]);
        b_vec[1] += 1e6 * (p_anc[1] - anchor_pose_3[1]);
        b_vec[2] += 1e6 * wrap_angle_d(p_anc[2] - anchor_pose_3[2]);

        // 2. BetweenFactorPose2 (Odometry + DCS Loop Closures)
        for (int bfi = 0; bfi < n_bf; ++bfi) {
            const double* bf = bf_data_9 + bfi * 9;
            int pi_idx = static_cast<int>(bf[0]), pj_idx = static_cast<int>(bf[1]);
            bool i_act = (pi_idx >= start_pose), j_act = (pj_idx >= start_pose);
            if (!i_act && !j_act) continue;
            const double* pi = poses_xyth + pi_idx * 3;
            const double* pj = poses_xyth + pj_idx * 3;
            double ci = std::cos(pi[2]), si = std::sin(pi[2]);
            double dx = pj[0] - pi[0], dy = pj[1] - pi[1];
            double pred_x = ci * dx + si * dy;
            double pred_y = -si * dx + ci * dy;
            double pred_th = wrap_angle_d(pj[2] - pi[2]);
            double res[3] = {pred_x - bf[2], pred_y - bf[3], wrap_angle_d(pred_th - bf[4])};

            double w[3] = {1.0 / (bf[5] * bf[5]), 1.0 / (bf[6] * bf[6]), 1.0 / (bf[7] * bf[7])};
            if (bf[8] > 0.5) {
                double chi2 = w[0] * res[0] * res[0] + w[1] * res[1] * res[1] + w[2] * res[2] * res[2];
                double f = 4.0 / (2.0 + chi2);
                double s_dcs = std::min(1.0, f * f);
                w[0] *= s_dcs; w[1] *= s_dcs; w[2] *= s_dcs;
                if (it == 0 && chi2 > 12.0) out_bf_rej[bfi] = 1;
            }

            double Ji[3][3] = {
                {-ci, -si, -si * dx + ci * dy},
                { si, -ci, -ci * dx - si * dy},
                {0.0, 0.0, -1.0}
            };
            double Jj[3][3] = {
                { ci,  si, 0.0},
                {-si,  ci, 0.0},
                {0.0, 0.0, 1.0}
            };

            if (i_act) {
                int si0 = 3 * (pi_idx - start_pose);
                for (int r = 0; r < 3; ++r) {
                    double br = 0.0;
                    for (int k = 0; k < 3; ++k) br += Ji[k][r] * w[k] * res[k];
                    b_vec[si0 + r] += br;
                    for (int c = r; c < 3; ++c) {
                        double hrc = 0.0;
                        for (int k = 0; k < 3; ++k) hrc += Ji[k][r] * w[k] * Ji[k][c];
                        H[(si0 + r) * dim + (si0 + c)] += hrc;
                        if (r != c) H[(si0 + c) * dim + (si0 + r)] += hrc;
                    }
                }
            }
            if (j_act) {
                int sj0 = 3 * (pj_idx - start_pose);
                for (int r = 0; r < 3; ++r) {
                    double br = 0.0;
                    for (int k = 0; k < 3; ++k) br += Jj[k][r] * w[k] * res[k];
                    b_vec[sj0 + r] += br;
                    for (int c = r; c < 3; ++c) {
                        double hrc = 0.0;
                        for (int k = 0; k < 3; ++k) hrc += Jj[k][r] * w[k] * Jj[k][c];
                        H[(sj0 + r) * dim + (sj0 + c)] += hrc;
                        if (r != c) H[(sj0 + c) * dim + (sj0 + r)] += hrc;
                    }
                }
            }
            if (i_act && j_act) {
                int si0 = 3 * (pi_idx - start_pose), sj0 = 3 * (pj_idx - start_pose);
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        double hrc = 0.0;
                        for (int k = 0; k < 3; ++k) hrc += Ji[k][r] * w[k] * Jj[k][c];
                        H[(si0 + r) * dim + (sj0 + c)] += hrc;
                        H[(sj0 + c) * dim + (si0 + r)] += hrc;
                    }
                }
            }
        }

        // 3. BearingRangeFactor2D (Huber M-estimator k=2.5)
        for (int bri = 0; bri < n_br; ++bri) {
            const double* br = br_data_6 + bri * 6;
            int p_idx = static_cast<int>(br[0]), l_col_idx = static_cast<int>(br[1]);
            if (l_col_idx < 0 || l_col_idx >= n_lands) continue;
            const double* pi = poses_xyth + p_idx * 3;
            const double* li = lands_xy + l_col_idx * 2;
            double dx = li[0] - pi[0], dy = li[1] - pi[1];
            double q = dx * dx + dy * dy;
            double r = std::sqrt(q);
            if (r < 1e-4) continue;
            double pred_b = wrap_angle_d(std::atan2(dy, dx) - pi[2]);
            double res[2] = {wrap_angle_d(pred_b - br[2]), r - br[3]};
            double w[2] = {1.0 / (br[4] * br[4]), 1.0 / (br[5] * br[5])};
            double chi2 = w[0] * res[0] * res[0] + w[1] * res[1] * res[1];
            double rnorm = std::sqrt(std::max(0.0, chi2));
            double whub = (rnorm <= 2.5) ? 1.0 : (2.5 / rnorm);
            w[0] *= whub; w[1] *= whub;
            if (it == 0 && rnorm > 4.5) out_br_rej[bri] = 1;

            double Jp[2][3] = {
                { dy / q, -dx / q, -1.0},
                {-dx / r, -dy / r,  0.0}
            };
            double Jl[2][2] = {
                {-dy / q, dx / q},
                { dx / r, dy / r}
            };
            int sl0 = 3 * n_act + 2 * l_col_idx;
            for (int r2 = 0; r2 < 2; ++r2) {
                double bl = 0.0;
                for (int k = 0; k < 2; ++k) bl += Jl[k][r2] * w[k] * res[k];
                b_vec[sl0 + r2] += bl;
                for (int c2 = r2; c2 < 2; ++c2) {
                    double hrc = 0.0;
                    for (int k = 0; k < 2; ++k) hrc += Jl[k][r2] * w[k] * Jl[k][c2];
                    H[(sl0 + r2) * dim + (sl0 + c2)] += hrc;
                    if (r2 != c2) H[(sl0 + c2) * dim + (sl0 + r2)] += hrc;
                }
            }
            if (p_idx >= start_pose) {
                int sp0 = 3 * (p_idx - start_pose);
                for (int r3 = 0; r3 < 3; ++r3) {
                    double bp = 0.0;
                    for (int k = 0; k < 2; ++k) bp += Jp[k][r3] * w[k] * res[k];
                    b_vec[sp0 + r3] += bp;
                    for (int c3 = r3; c3 < 3; ++c3) {
                        double hrc = 0.0;
                        for (int k = 0; k < 2; ++k) hrc += Jp[k][r3] * w[k] * Jp[k][c3];
                        H[(sp0 + r3) * dim + (sp0 + c3)] += hrc;
                        if (r3 != c3) H[(sp0 + c3) * dim + (sp0 + r3)] += hrc;
                    }
                    for (int c2 = 0; c2 < 2; ++c2) {
                        double hpl = 0.0;
                        for (int k = 0; k < 2; ++k) hpl += Jp[k][r3] * w[k] * Jl[k][c2];
                        H[(sp0 + r3) * dim + (sl0 + c2)] += hpl;
                        H[(sl0 + c2) * dim + (sp0 + r3)] += hpl;
                    }
                }
            }
        }

        // LM damping + solve H * delta = -b_vec
        for (int i = 0; i < dim; ++i) H[i * dim + i] += 1e-3;
        std::vector<double> neg_b(dim);
        for (int i = 0; i < dim; ++i) neg_b[i] = -b_vec[i];
        if (!solve_spd_ldlt(dim, H, neg_b, delta)) break;

        double max_abs = 0.0;
        for (int li = 0; li < n_act; ++li) {
            double* p = poses_xyth + (start_pose + li) * 3;
            p[0] += delta[3 * li + 0];
            p[1] += delta[3 * li + 1];
            p[2] = wrap_angle_d(p[2] + delta[3 * li + 2]);
            max_abs = std::max({max_abs, std::fabs(delta[3 * li]), std::fabs(delta[3 * li + 1]), std::fabs(delta[3 * li + 2])});
        }
        for (int ci = 0; ci < n_lands; ++ci) {
            int off = 3 * n_act + 2 * ci;
            lands_xy[ci * 2 + 0] += delta[off + 0];
            lands_xy[ci * 2 + 1] += delta[off + 1];
            max_abs = std::max({max_abs, std::fabs(delta[off]), std::fabs(delta[off + 1])});
        }
        if (max_abs < 1e-4) break;
    }
    return iters_run;
}

// =================================================================================================
// 6. DM-VIO vs WNOA GP-SE(3) Experiment Hot Loops
// =================================================================================================

MD_API int md_select_high_grad_patches_120x160(
    const float* gray_160, const float* depth_160, int has_depth,
    int max_pts, float* out_uvg_3
) {
    struct PixVal { float val; int idx; };
    std::vector<PixVal> cands;
    cands.reserve(4096);

    for (int y = 18; y < kH - 10; ++y) {
        for (int x = 12; x < kW - 12; ++x) {
            int pix = y * kW + x;
            float gx = 0.5f * (gray_160[pix + 1] - gray_160[pix - 1]);
            float gy = 0.5f * (gray_160[pix + kW] - gray_160[pix - kW]);
            float gm = std::hypot(gx, gy);
            if (has_depth && depth_160) {
                float d0 = depth_160[pix];
                if (d0 <= 0.22f || d0 >= 1.75f) continue;
                float dm = std::max({d0, depth_160[pix - kW], depth_160[pix + kW], depth_160[pix - 1], depth_160[pix + 1]});
                if (dm >= 1.95f) continue;
                float dzx = std::fabs(depth_160[pix + 1] - depth_160[pix - 1]);
                float dzy = std::fabs(depth_160[pix + kW] - depth_160[pix - kW]);
                float de = clampf(std::hypot(dzx, dzy), 0.0f, 0.45f);
                gm *= (1.0f + 3.0f * de);
            }
            if (gm >= 4.0f) {
                cands.push_back({gm, pix});
            }
        }
    }

    std::sort(cands.begin(), cands.end(), [](const PixVal& a, const PixVal& b) {
        if (a.val != b.val) return a.val > b.val;
        return a.idx < b.idx;
    });

    int n_sel = 0;
    for (const auto& c : cands) {
        int vy = c.idx / kW, ux = c.idx % kW;
        float uf = static_cast<float>(ux), vf = static_cast<float>(vy);
        bool too_close = false;
        for (int j = 0; j < n_sel; ++j) {
            float du = uf - out_uvg_3[j * 3 + 0];
            float dv = vf - out_uvg_3[j * 3 + 1];
            if (du * du + dv * dv < 36.0f) { too_close = true; break; }
        }
        if (too_close) continue;
        out_uvg_3[n_sel * 3 + 0] = uf;
        out_uvg_3[n_sel * 3 + 1] = vf;
        out_uvg_3[n_sel * 3 + 2] = c.val;
        ++n_sel;
        if (n_sel >= max_pts) break;
    }

    if (n_sel < 12) {
        static const float gvs[3] = {32.0f, 60.0f, 88.0f};
        static const float gus[4] = {28.0f, 62.0f, 98.0f, 132.0f};
        for (float gv : gvs) {
            for (float gu : gus) {
                if (n_sel < max_pts) {
                    out_uvg_3[n_sel * 3 + 0] = gu;
                    out_uvg_3[n_sel * 3 + 1] = gv;
                    out_uvg_3[n_sel * 3 + 2] = 4.0f;
                    ++n_sel;
                }
            }
        }
    }
    return n_sel;
}

MD_API void md_solve_dmvio_vs_gp_kf(
    const float* prev_gray_160, const float* rs_gray_160,
    int n_pts, const float* pts_uvgd_4,
    double dt_kf, double fx_cam, double fy_cam, double t_readout,
    double imu_dtheta_meas, double imu_omega_meas, double imu_dp_norm_meas,
    double fk_dx, double fk_dy,
    double neck_dyaw_rad, double neck_omega_rad_s,
    double prev_scale_base, double prev_scale_gp,
    const double* prev_vel_gp_3, int contact_switch,
    double tof_range_m, double prev_tof_range_m,
    const uint8_t* dyn_mask, int dyn_h, int dyn_w,
    double* out_d_base_3, double* out_d_gp_3, double* out_vel_gp_3,
    double* out_scalars_4, double* out_timings_2
) {
    static const double ox4[4] = {0.0, -1.0, 1.0, -2.0};
    static const double oy4[4] = {0.0, -1.0, -1.0, 0.0};

    const double dt_s = std::max(0.04, dt_kf);
    const double fk_dist = std::hypot(fk_dx, fk_dy);

    std::vector<double> u_c(n_pts), v_c(n_pts), d_c(n_pts), rho_c(n_pts);
    std::vector<double> u_norm_c(n_pts), v_norm_c(n_pts), rot_gain_c(n_pts);
    std::vector<double> du_ddx_c(n_pts), du_ddy_c(n_pts), du_ddth_c(n_pts), dv_ddx_c(n_pts), w_fov_c(n_pts);

    bool tof_valid = (tof_range_m >= 0.04 && tof_range_m <= 2.00);
    double tof_scale_obs = 1.0;
    std::vector<double> near_tof_d;

    for (int i = 0; i < n_pts; ++i) {
        u_c[i] = pts_uvgd_4[i * 4 + 0];
        v_c[i] = pts_uvgd_4[i * 4 + 1];
        d_c[i] = pts_uvgd_4[i * 4 + 3];
        rho_c[i] = 1.0 / std::max(0.18, d_c[i]);
    }
    if (tof_valid) {
        double u_tof = clampd(80.0 - fx_cam * (0.020 / tof_range_m), 4.0, 155.0);
        double v_tof = 60.0;
        for (int i = 0; i < n_pts; ++i) {
            if (std::hypot(u_c[i] - u_tof, v_c[i] - v_tof) <= 26.0) near_tof_d.push_back(d_c[i]);
        }
        if (!near_tof_d.empty()) {
            size_t mid = near_tof_d.size() / 2;
            std::nth_element(near_tof_d.begin(), near_tof_d.begin() + mid, near_tof_d.end());
            double d_med = near_tof_d[mid];
            if (near_tof_d.size() % 2 == 0) {
                double lo = *std::max_element(near_tof_d.begin(), near_tof_d.begin() + mid);
                d_med = 0.5 * (lo + d_med);
            }
            tof_scale_obs = clampd(tof_range_m / std::max(0.18, d_med), 0.96, 1.04);
            double inv_dtof = 1.0 / tof_range_m;
            for (int i = 0; i < n_pts; ++i) {
                if (std::hypot(u_c[i] - u_tof, v_c[i] - v_tof) <= 26.0) {
                    rho_c[i] = 0.70 * inv_dtof + 0.30 * rho_c[i];
                }
            }
        }
    }

    const int n192 = n_pts * 4;
    std::vector<double> u_h(n192), v_h(n192), i_host(n192), w_fov_192(n192);
    for (int i = 0; i < n_pts; ++i) {
        u_norm_c[i] = (u_c[i] - 80.0) / fx_cam;
        v_norm_c[i] = (v_c[i] - 60.0) / fy_cam;
        rot_gain_c[i] = 1.0 + 0.85 * (u_norm_c[i] * u_norm_c[i]);
        du_ddx_c[i] = fx_cam * rho_c[i] * u_norm_c[i];
        du_ddy_c[i] = -fx_cam * rho_c[i];
        du_ddth_c[i] = -fx_cam * rot_gain_c[i];
        dv_ddx_c[i] = fy_cam * rho_c[i] * v_norm_c[i];
        double wf = 1.0 / (1.0 + 1.2 * (u_norm_c[i] * u_norm_c[i] + v_norm_c[i] * v_norm_c[i]));
        if (dyn_mask && dyn_h > 0 && dyn_w > 0) {
            int vr = clampi(static_cast<int>(v_c[i] * (dyn_h / 120.0)), 0, dyn_h - 1);
            int uc = clampi(static_cast<int>(u_c[i] * (dyn_w / 160.0)), 0, dyn_w - 1);
            if (dyn_mask[vr * dyn_w + uc] > 0) wf *= 0.02;
        }
        w_fov_c[i] = wf;
        for (int k = 0; k < 4; ++k) {
            int idx = i * 4 + k;
            u_h[idx] = u_c[i] + ox4[k];
            v_h[idx] = v_c[i] + oy4[k];
            double gx_tmp, gy_tmp;
            bilinear_gray_and_grad_f32(prev_gray_160, kH, kW, u_h[idx], v_h[idx], i_host[idx], gx_tmp, gy_tmp);
            w_fov_192[idx] = wf;
        }
    }

    // STAGE 1: Baseline 3x3 DM-VIO
    auto t0_b = std::chrono::steady_clock::now();
    double vis_step = std::max(0.012, fk_dist);
    double h_ss_b = 18.0 * (vis_step * vis_step) + 85.0;
    double b_s_b = 18.0 * vis_step * (prev_scale_base * vis_step - imu_dp_norm_meas);
    double scale_base = clampd(prev_scale_base - (b_s_b / h_ss_b), 0.65, 1.18);

    double xi_base[3] = {scale_base * fk_dx, scale_base * fk_dy, imu_dtheta_meas};
    double xi_prior[3] = {xi_base[0], xi_base[1], xi_base[2]};
    const double sigma_imu[3] = {180.0, 180.0, 260.0};

    for (int it = 0; it < 6; ++it) {
        std::vector<double> H3(9, 0.0), b3(3, 0.0), d3;
        for (int a = 0; a < 3; ++a) {
            H3[a * 3 + a] = sigma_imu[a];
            b3[a] = sigma_imu[a] * (xi_base[a] - xi_prior[a]);
        }
        double d_cam_yaw = xi_base[2] + neck_dyaw_rad;
        for (int i = 0; i < n_pts; ++i) {
            double dup = -fx_cam * rot_gain_c[i] * d_cam_yaw - fx_cam * rho_c[i] * (xi_base[1] - u_norm_c[i] * xi_base[0]);
            double dvp = fy_cam * rho_c[i] * v_norm_c[i] * xi_base[0];
            for (int k = 0; k < 4; ++k) {
                int idx = i * 4 + k;
                double itarg, gx, gy;
                bilinear_gray_and_grad_f32(rs_gray_160, kH, kW, u_h[idx] + dup, v_h[idx] + dvp, itarg, gx, gy);
                double res = (itarg - i_host[idx]) * 0.015;
                double w = w_fov_192[idx] / std::max(1.0, std::fabs(res) / 0.15);
                double J[3] = {
                    (gx * du_ddx_c[i] + gy * dv_ddx_c[i]) * 0.015,
                    (gx * du_ddy_c[i]) * 0.015,
                    (gx * du_ddth_c[i]) * 0.015
                };
                for (int r = 0; r < 3; ++r) {
                    b3[r] += J[r] * w * res;
                    for (int c = r; c < 3; ++c) {
                        double v = J[r] * w * J[c];
                        H3[r * 3 + c] += v;
                        if (r != c) H3[c * 3 + r] += v;
                    }
                }
            }
        }
        std::vector<double> nb3 = {-b3[0], -b3[1], -b3[2]};
        if (!solve_linear_dense(3, H3, nb3, d3)) break;
        double nrm = std::sqrt(d3[0] * d3[0] + d3[1] * d3[1] + d3[2] * d3[2]);
        for (int a = 0; a < 3; ++a) xi_base[a] += clampd(d3[a], -0.015, 0.015);
        if (nrm < 1e-5) break;
    }
    auto t1_b = std::chrono::steady_clock::now();

    // STAGE 2: Continuous-Time 6x6 WNOA GP-SE(3) + ToF + Affine Exposure
    auto t0_g = std::chrono::steady_clock::now();
    double w_fk_s = 950.0, w_tof_s = tof_valid ? 420.0 : 0.0;
    double h_ss_g = w_fk_s * (vis_step * vis_step) + w_tof_s + 120.0;
    double b_s_g = w_fk_s * vis_step * (prev_scale_gp * vis_step - fk_dist) + w_tof_s * (prev_scale_gp - tof_scale_obs);
    double scale_gp = clampd(prev_scale_gp - (b_s_g / h_ss_g), 0.992, 1.008);

    double dt_q = std::max(0.24, dt_kf);
    double imp = contact_switch ? 3.5 : 1.0;
    double qci[3] = {1.0 / (0.85 * imp), 1.0 / (0.85 * imp), 1.0 / (1.80 * imp)};
    double f11 = 12.0 / (dt_q * dt_q * dt_q), f12 = -6.0 / (dt_q * dt_q), f22 = 4.0 / dt_q;
    double qinv[36] = {};
    for (int a = 0; a < 3; ++a) {
        qinv[a * 6 + a] = f11 * qci[a];
        qinv[a * 6 + (a + 3)] = f12 * qci[a];
        qinv[(a + 3) * 6 + a] = f12 * qci[a];
        qinv[(a + 3) * 6 + (a + 3)] = f22 * qci[a];
    }

    double chi_pred[6] = {
        prev_vel_gp_3[0] * dt_s, prev_vel_gp_3[1] * dt_s, prev_vel_gp_3[2] * dt_s,
        prev_vel_gp_3[0], prev_vel_gp_3[1], prev_vel_gp_3[2]
    };
    double dx_fk_tof = scale_gp * fk_dx, w_dx_tof = 28000.0;
    if (tof_valid && prev_tof_range_m >= 0.04 && prev_tof_range_m <= 1.85 &&
        std::fabs(neck_dyaw_rad) < 0.06 && std::fabs(imu_dtheta_meas) < 0.06) {
        double dx_tof = (prev_tof_range_m - tof_range_m) * std::cos(neck_dyaw_rad);
        if (std::fabs(dx_tof - dx_fk_tof) < 0.025) {
            dx_fk_tof = 0.82 * dx_fk_tof + 0.18 * dx_tof;
            w_dx_tof = 32000.0;
        }
    }
    double chi_fk[6] = {
        dx_fk_tof, scale_gp * fk_dy, imu_dtheta_meas,
        dx_fk_tof / dt_s, scale_gp * fk_dy / dt_s, imu_omega_meas
    };
    double sig_fk[6] = {w_dx_tof, 28000.0, 36000.0, 450.0, 450.0, 650.0};

    std::vector<double> dt_scan(n_pts), lam12(n_pts), psi11(n_pts), psi12(n_pts), lam22(n_pts), psi21(n_pts), psi22(n_pts);
    for (int i = 0; i < n_pts; ++i) {
        double dts = ((v_c[i] / 120.0) - 0.5) * t_readout;
        double ac = clampd(1.0 + (dts / dt_s), 0.02, 0.98);
        double oma = 1.0 - ac;
        dt_scan[i] = dts;
        lam12[i] = dt_s * ac * oma * oma;
        psi11[i] = ac * ac * (3.0 - 2.0 * ac);
        psi12[i] = -dt_s * ac * ac * oma;
        lam22[i] = oma * (1.0 - 3.0 * ac);
        psi21[i] = 6.0 * ac * oma / dt_s;
        psi22[i] = ac * (3.0 * ac - 2.0);
    }

    double chi_gp[6];
    std::memcpy(chi_gp, chi_fk, sizeof(chi_gp));
    double a_aff = 1.0, b_aff = 0.0, last_H_trace = 0.0;
    std::vector<double> itarg_buf(n192), gxg_buf(n192), gyg_buf(n192);

    for (int it = 0; it < 6; ++it) {
        for (int i = 0; i < n_pts; ++i) {
            double dx_t = lam12[i] * prev_vel_gp_3[0] + psi11[i] * chi_gp[0] + psi12[i] * chi_gp[3];
            double dy_t = lam12[i] * prev_vel_gp_3[1] + psi11[i] * chi_gp[1] + psi12[i] * chi_gp[4];
            double dth_t = lam12[i] * prev_vel_gp_3[2] + psi11[i] * chi_gp[2] + psi12[i] * chi_gp[5];
            double om_b = lam22[i] * prev_vel_gp_3[2] + psi21[i] * chi_gp[2] + psi22[i] * chi_gp[5];
            double om_c = 0.65 * neck_omega_rad_s + 0.35 * om_b;
            double rs_du = fx_cam * om_c * dt_scan[i];
            double dup = -fx_cam * rot_gain_c[i] * (dth_t + neck_dyaw_rad) - fx_cam * rho_c[i] * (dy_t - u_norm_c[i] * dx_t) + rs_du;
            double dvp = fy_cam * rho_c[i] * v_norm_c[i] * dx_t;
            for (int k = 0; k < 4; ++k) {
                int idx = i * 4 + k;
                bilinear_gray_and_grad_f32(rs_gray_160, kH, kW, u_h[idx] + dup, v_h[idx] + dvp, itarg_buf[idx], gxg_buf[idx], gyg_buf[idx]);
            }
        }
        if (it == 0 || it == 2) {
            double mh = 0.0, mt = 0.0;
            for (int j = 0; j < n192; ++j) { mh += i_host[j]; mt += itarg_buf[j]; }
            mh /= n192; mt /= n192;
            double vh = 0.0, vt = 0.0;
            for (int j = 0; j < n192; ++j) {
                vh += (i_host[j] - mh) * (i_host[j] - mh);
                vt += (itarg_buf[j] - mt) * (itarg_buf[j] - mt);
            }
            double sh = std::sqrt(vh / n192), st = std::sqrt(vt / n192);
            if (std::fabs(mt - mh) > 3.5 || std::fabs(st - sh) > 3.0) {
                a_aff = clampd(st / std::max(6.0, sh), 0.72, 1.38);
                b_aff = clampd(mt - a_aff * mh, -60.0, 60.0);
            } else {
                a_aff = 1.0; b_aff = 0.0;
            }
        }

        std::vector<double> H6(36), b6(6, 0.0), d6;
        std::memcpy(H6.data(), qinv, 36 * sizeof(double));
        for (int a = 0; a < 6; ++a) H6[a * 6 + a] += sig_fk[a];
        for (int r = 0; r < 6; ++r) {
            double s = sig_fk[r] * (chi_gp[r] - chi_fk[r]);
            for (int c = 0; c < 6; ++c) s += qinv[r * 6 + c] * (chi_gp[c] - chi_pred[c]);
            b6[r] = s;
        }
        for (int i = 0; i < n_pts; ++i) {
            double p11 = psi11[i], p12 = psi12[i], p21 = psi21[i], p22 = psi22[i], dts = dt_scan[i];
            for (int k = 0; k < 4; ++k) {
                int idx = i * 4 + k;
                double res = (itarg_buf[idx] - (a_aff * i_host[idx] + b_aff)) * 0.012;
                double w = w_fov_192[idx] / std::max(1.0, std::fabs(res) / 0.15);
                double jdx = (gxg_buf[idx] * du_ddx_c[i] + gyg_buf[idx] * dv_ddx_c[i]) * 0.012;
                double jdy = (gxg_buf[idx] * du_ddy_c[i]) * 0.012;
                double jdth = (gxg_buf[idx] * du_ddth_c[i]) * 0.012;
                double jom = (gxg_buf[idx] * fx_cam * 0.35 * dts) * 0.012;
                double J[6] = {
                    p11 * jdx, p11 * jdy, p11 * jdth + p21 * jom,
                    p12 * jdx, p12 * jdy, p12 * jdth + p22 * jom
                };
                for (int r = 0; r < 6; ++r) {
                    b6[r] += J[r] * w * res;
                    for (int c = r; c < 6; ++c) {
                        double v = J[r] * w * J[c];
                        H6[r * 6 + c] += v;
                        if (r != c) H6[c * 6 + r] += v;
                    }
                }
            }
        }
        last_H_trace = 0.0;
        for (int a = 0; a < 6; ++a) last_H_trace += H6[a * 6 + a];
        std::vector<double> nb6(6);
        for (int a = 0; a < 6; ++a) nb6[a] = -b6[a];
        if (!solve_linear_dense(6, H6, nb6, d6)) break;
        double nrm = 0.0;
        for (int a = 0; a < 6; ++a) nrm += d6[a] * d6[a];
        for (int a = 0; a < 6; ++a) chi_gp[a] += clampd(d6[a], -0.0005, 0.0005);
        if (std::sqrt(nrm) < 1e-5) break;
    }
    auto t1_g = std::chrono::steady_clock::now();

    if (fk_dist < 0.0022) {
        xi_base[0] = 0.0; xi_base[1] = 0.0;
        chi_gp[0] = 0.0; chi_gp[1] = 0.0; chi_gp[3] = 0.0; chi_gp[4] = 0.0;
        if (std::fabs(imu_dtheta_meas) < 0.004) {
            xi_base[2] = 0.0; chi_gp[2] = 0.0; chi_gp[5] = 0.0;
        }
    }

    std::memcpy(out_d_base_3, xi_base, sizeof(xi_base));
    out_d_gp_3[0] = chi_gp[0]; out_d_gp_3[1] = chi_gp[1]; out_d_gp_3[2] = chi_gp[2];
    out_vel_gp_3[0] = chi_gp[3]; out_vel_gp_3[1] = chi_gp[4]; out_vel_gp_3[2] = chi_gp[5];
    out_scalars_4[0] = scale_base;
    out_scalars_4[1] = scale_gp;
    out_scalars_4[2] = 0.65 * neck_omega_rad_s + 0.35 * chi_gp[5];
    out_scalars_4[3] = last_H_trace;
    out_timings_2[0] = std::chrono::duration<double, std::milli>(t1_b - t0_b).count();
    out_timings_2[1] = std::chrono::duration<double, std::milli>(t1_g - t0_g).count();
}

MD_API void md_eval_vio_patches_48(
    const float* clean_gray_160, const float* rs_gray_160,
    int n_pts, const float* pts_uvgd_4,
    double dt_kf, double fx_cam, double fy_cam, double t_readout,
    double cam_yaw_rate, double groll,
    double scale_base, double scale_gp, double omega_cam_gp_est,
    const double* cam_xpos_3, const double* cam_xmat_9,
    float* out_patch_f32_36
) {
    static const double p8_off[8][2] = {
        {0.0, 0.0}, {-1.0, -1.0}, {1.0, -1.0}, {-2.0, 0.0},
        {2.0, 0.0}, {-1.0, 1.0}, {1.0, 1.0}, {0.0, 2.0}
    };
    const double dt_s = std::max(1e-4, dt_kf);
    for (int i = 0; i < n_pts; ++i) {
        double u = pts_uvgd_4[i * 4 + 0];
        double v = pts_uvgd_4[i * 4 + 1];
        double d_true = pts_uvgd_4[i * 4 + 3];
        double rho_true = 1.0 / d_true;
        double dt_scan = ((v / 120.0) - 0.5) * t_readout;
        double ac = clampd(1.0 + (dt_scan / dt_s), 0.02, 0.98);
        double psi11 = ac * ac * (3.0 - 2.0 * ac);

        double rs_du_gp = fx_cam * omega_cam_gp_est * dt_scan;
        double scale_du = 4.2 * (1.0 - scale_base) * rho_true;

        float* po = out_patch_f32_36 + i * 36;
        double sq_base = 0.0, sq_gp = 0.0;
        for (int k = 0; k < 8; ++k) {
            double h_v = sample_gray_scalar(clean_gray_160, kH, kW, u + p8_off[k][0], v + p8_off[k][1]);
            double b_v = sample_gray_scalar(rs_gray_160, kH, kW, u - scale_du + p8_off[k][0], v + p8_off[k][1]);
            double g_v = sample_gray_scalar(rs_gray_160, kH, kW, u + rs_du_gp + p8_off[k][0], v + p8_off[k][1]);
            double h_r = std::round(h_v * 10.0) * 0.1;
            double b_r = std::round(b_v * 10.0) * 0.1;
            double g_r = std::round(g_v * 10.0) * 0.1;
            sq_base += (b_r - h_r) * (b_r - h_r);
            sq_gp += (g_r - h_r) * (g_r - h_r);
            po[12 + k] = static_cast<float>(h_r);
            po[20 + k] = static_cast<float>(b_r);
            po[28 + k] = static_cast<float>(g_r);
        }
        double err_base = std::sqrt(sq_base * 0.125);
        double err_gp = std::sqrt(sq_gp * 0.125);

        double true_rs_du = fx_cam * cam_yaw_rate * dt_scan + 2.4 * std::sin(groll * 8.0) * ((v / 120.0) - 0.5);
        double rep_base = std::fabs(true_rs_du) + std::fabs(scale_du);
        double rep_gp = std::fabs(true_rs_du - rs_du_gp) + 4.2 * std::fabs(1.0 - scale_gp) * rho_true;

        double xc = (u - 80.0) / fx_cam * d_true;
        double yc = -(v - 60.0) / fy_cam * d_true;
        double zc = -d_true;
        double pwx = clampd(cam_xpos_3[0] + cam_xmat_9[0] * xc + cam_xmat_9[1] * yc + cam_xmat_9[2] * zc, -1.35, 1.65);
        double pwy = clampd(cam_xpos_3[1] + cam_xmat_9[3] * xc + cam_xmat_9[4] * yc + cam_xmat_9[5] * zc, -1.95, 1.15);
        double pwz = clampd(cam_xpos_3[2] + cam_xmat_9[6] * xc + cam_xmat_9[7] * yc + cam_xmat_9[8] * zc, 0.0, 0.75);

        po[0] = static_cast<float>(rs_du_gp);
        po[1] = static_cast<float>(rho_true);
        po[2] = static_cast<float>(d_true);
        po[3] = static_cast<float>(dt_scan * 1000.0);
        po[4] = static_cast<float>(psi11);
        po[5] = static_cast<float>(err_base);
        po[6] = static_cast<float>(err_gp);
        po[7] = static_cast<float>(rep_base);
        po[8] = static_cast<float>(rep_gp);
        po[9] = static_cast<float>(pwx);
        po[10] = static_cast<float>(pwy);
        po[11] = static_cast<float>(pwz);
    }
}
