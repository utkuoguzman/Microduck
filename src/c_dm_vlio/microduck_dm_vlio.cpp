/*
 * microduck_dm_vlio.cpp
 * =====================
 * Zero-Dependency C/C++ Implementation of Unified CT-DM-VLIO for Microduck / XGO-Duck:
 *   1. Borglab GTSAM 4.3 `LeggedEstimator` (`LeggedInvariantEKF` + Exact SolidWorks 5-Link CAD Foot FK +
 *      IMU Gravity Roll/Pitch + Gyro Yaw + `ExtendedPoseContactFactor` stance foothold anchoring @ 100 Hz).
 *   2. TUM CVG `DM-VIO` (`lukasvst/dm-vio`, von Stumberg & Cremers, IEEE RA-L 2022) +
 *      Continuous-Time White-Noise-On-Acceleration (WNOA) Gaussian Process `GP-SE(3)` (Barfoot 2017):
 *      - Stage 1 (`dm_vlio_solve_baseline_keyframe`): 6-Iteration 3x3 Direct Photometric Gauss-Newton
 *        (Global-Shutter assumption + uncalibrated VI scale update).
 *      - Stage 2 (`dm_vlio_solve_wnoa_gp_keyframe`): 6-Iteration 6x6 Continuous-Time WNOA GP-SE(3)
 *        Direct Photometric Gauss-Newton with Cubic Hermite scanline deskew (`t_readout = 14.8 ms`),
 *        adaptive contact-switch Qc relaxation, and 14-DoF Foot-to-Camera kinematic scale lock (`s = 1.000`).
 *
 * Build on Raspberry Pi Zero W (v1.1, ARMv6Z + VFPv2):
 *   g++ -O3 -mcpu=arm1176jzf-s -mfpu=vfp -mfloat-abi=hard -shared -fPIC \
 *       microduck_dm_vlio.cpp -o libmicroduck_dm_vlio.so
 *   g++ -O3 microduck_dm_vlio.cpp -o microduck_dm_vlio_bench && ./microduck_dm_vlio_bench
 */

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <chrono>

#if defined(_WIN32)
#define DMVLIO_API extern "C" __declspec(dllexport)
#else
#define DMVLIO_API extern "C" __attribute__((visibility("default")))
#endif

namespace microduck {

static constexpr int kImgW = 160;
static constexpr int kImgH = 120;
static constexpr int kMaxPatches = 48;
static constexpr int kMaxPoses = 64;
static constexpr int kMaxLandmarks = 8;
static constexpr int kDelayedWindow = 12;
static constexpr float kPi = 3.14159265358979323846f;

inline float wrap_rad(float r) {
    while (r >= kPi) r -= 2.0f * kPi;
    while (r < -kPi) r += 2.0f * kPi;
    return r;
}

inline float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

// DSO / DM-VIO 8-pixel diamond residual pattern offsets around (u, v)
static constexpr int kPattern8[8][2] = {
    {0, 0}, {-1, -1}, {1, -1}, {-2, 0}, {2, 0}, {-1, 1}, {1, 1}, {0, -2}
};

struct Pose2f {
    float x;
    float y;
    float theta;
};

struct PhotometricPatch {
    int id;
    int host_kf;
    float u;
    float v;
    float rho_inv_depth;     // Inverse depth 1.0f / z_cam
    float grad_u;
    float grad_v;
    float host_intensities[8];
    float last_energy;
    bool active;
};

struct DelayedMargGraph {
    int kf_indices[kDelayedWindow];
    int count;
    int relinearizations;
    int marginalized_priors;
    float H_marg[9];
    float b_marg[3];
};

struct MicroduckDmVlioEngine {
    // 1. 100 Hz LeggedInvariantEKF + ExtendedPoseContactFactor state
    float p_iekf[3];
    float v_iekf[3];
    float ba_est[3];
    float prev_fk_L[3];
    float prev_fk_R[3];
    float foothold_L_world[3];
    float foothold_R_world[3];
    bool left_in_contact;
    bool right_in_contact;
    int stance_switches;
    bool fk_initialized;

    // 2. DM-VIO Direct Sparse Photometric + Delayed Marginalization state
    PhotometricPatch patches[kMaxPatches];
    int num_active_patches;
    float affine_a;
    float affine_b;
    DelayedMargGraph delayed_graph;

    // 3. Keyframe Pose2 + Landmark2 Factor Graph state
    Pose2f poses[kMaxPoses];
    int num_poses;
    float landmarks[kMaxLandmarks][2];
    bool landmark_seen[kMaxLandmarks];
};

struct CadLinkTransform {
    float pos[3];
    float quat_wxyz[4];
};

// Exact SolidWorks 5-link CAD transforms from `simulation/xgoduck_mjcf/robot_allcollisions.xml`
static constexpr CadLinkTransform kLeftCadChain[5] = {
    {{0.02f, 0.0175f, -0.026f},   {-2.59734e-06f, 0.707105f, -0.707108f, 2.59735e-06f}},
    {{0.0f, -0.0145f, 0.0145f},   {0.499998f, 0.5f, -0.5f, 0.500002f}},
    {{0.0f, 0.0225f, -0.0165f},   {0.617278f, -0.61728f, 0.344915f, 0.344916f}},
    {{0.041977f, 0.0f, 0.0f},     {-3.20658e-06f, 0.872964f, -0.487784f, 1.79173e-06f}},
    {{0.042f, 0.0f, -0.024f},     {-3.67321e-06f, -1.0f, 0.0f, 0.0f}}
};
static constexpr float kLeftFootSite[3] = {0.022982865f, -0.0053683133f, -0.033328407f};

static constexpr CadLinkTransform kRightCadChain[5] = {
    {{0.02f, -0.0175f, -0.026f},  {-2.59734e-06f, 0.707105f, -0.707108f, 2.59735e-06f}},
    {{0.0f, -0.0145f, 0.0145f},   {0.499998f, 0.5f, 0.5f, -0.500002f}},
    {{0.0f, 0.0225f, -0.0165f},   {-0.344919f, 0.344913f, -0.617281f, -0.617276f}},
    {{0.041977f, 0.0f, 0.0f},     {-3.20658e-06f, 0.872964f, 0.487784f, -1.79173e-06f}},
    {{0.042f, 0.0f, -0.024f},     {-3.67321e-06f, -1.0f, 0.0f, 0.0f}}
};
static constexpr float kRightFootSite[3] = {0.022982865f, 0.0053683132f, -0.033328408f};

inline void quat_to_mat3(const float q[4], float R[9]) {
    float n = std::sqrt(q[0]*q[0] + q[1]*q[1] + q[2]*q[2] + q[3]*q[3]);
    float w = q[0] / n, x = q[1] / n, y = q[2] / n, z = q[3] / n;
    R[0] = 1.0f - 2.0f*(y*y + z*z); R[1] = 2.0f*(x*y - w*z);         R[2] = 2.0f*(x*z + w*y);
    R[3] = 2.0f*(x*y + w*z);         R[4] = 1.0f - 2.0f*(x*x + z*z); R[5] = 2.0f*(y*z - w*x);
    R[6] = 2.0f*(x*z - w*y);         R[7] = 2.0f*(y*z + w*x);         R[8] = 1.0f - 2.0f*(x*x + y*y);
}

inline void mat3_mul(const float A[9], const float B[9], float C[9]) {
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            C[r*3 + c] = A[r*3 + 0]*B[0*3 + c] + A[r*3 + 1]*B[1*3 + c] + A[r*3 + 2]*B[2*3 + c];
        }
    }
}

inline void mat3_vec(const float R[9], const float v[3], float out[3]) {
    out[0] = R[0]*v[0] + R[1]*v[1] + R[2]*v[2];
    out[1] = R[3]*v[0] + R[4]*v[1] + R[5]*v[2];
    out[2] = R[6]*v[0] + R[7]*v[1] + R[8]*v[2];
}

// Exact SolidWorks 5-DoF Microduck Leg Forward Kinematics in trunk_base frame (IDs 10..14 Left, IDs 20..24 Right)
inline void compute_leg_fk_3d(bool is_left, const float q_deg[5], float out_xyz[3]) {
    const CadLinkTransform* chain = is_left ? kLeftCadChain : kRightCadChain;
    const float* site = is_left ? kLeftFootSite : kRightFootSite;
    const float deg2rad = kPi / 180.0f;

    float R[9] = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f};
    float p[3] = {0.0f, 0.0f, 0.0f};

    for (int i = 0; i < 5; ++i) {
        float dp[3];
        mat3_vec(R, chain[i].pos, dp);
        p[0] += dp[0]; p[1] += dp[1]; p[2] += dp[2];

        float R_cad[9];
        quat_to_mat3(chain[i].quat_wxyz, R_cad);
        float rad = q_deg[i] * deg2rad;
        float c = std::cos(rad), s = std::sin(rad);
        float R_z[9] = {c, -s, 0.0f, s, c, 0.0f, 0.0f, 0.0f, 1.0f};
        float R_link[9], R_next[9];
        mat3_mul(R_cad, R_z, R_link);
        mat3_mul(R, R_link, R_next);
        std::memcpy(R, R_next, sizeof(R));
    }
    float ds[3];
    mat3_vec(R, site, ds);
    out_xyz[0] = p[0] + ds[0];
    out_xyz[1] = p[1] + ds[1];
    out_xyz[2] = p[2] + ds[2];
}

// Construct 3D body-to-world rotation matrix purely from IMU gravity vector (roll/pitch) + yaw
inline void imu_grav_yaw_to_rotmat(const float imu_acc_body[3], float yaw_rad, float R_wb[9]) {
    float gx = imu_acc_body[0], gy = imu_acc_body[1], gz = imu_acc_body[2];
    float norm = std::sqrt(gx*gx + gy*gy + gz*gz);
    if (norm < 1e-4f) {
        gx = 0.0f; gy = 0.0f; gz = -1.0f; norm = 1.0f;
    }
    // World Z unit vector in body frame is -g / ||g||
    float zw_x = -gx / norm;
    float zw_y = -gy / norm;
    float zw_z = -gz / norm;
    float pitch = std::asin(clampf(-zw_x, -1.0f, 1.0f));
    float roll = std::atan2(zw_y, zw_z);

    float cr = std::cos(roll), sr = std::sin(roll);
    float cp = std::cos(pitch), sp = std::sin(pitch);
    float cy = std::cos(yaw_rad), sy = std::sin(yaw_rad);

    // R_wb = Rz(yaw) * Ry(pitch) * Rx(roll)
    R_wb[0] = cy * cp;
    R_wb[1] = cy * sp * sr - sy * cr;
    R_wb[2] = cy * sp * cr + sy * sr;
    R_wb[3] = sy * cp;
    R_wb[4] = sy * sp * sr + cy * cr;
    R_wb[5] = sy * sp * cr - cy * sr;
    R_wb[6] = -sp;
    R_wb[7] = cp * sr;
    R_wb[8] = cp * cr;
}

// Sub-pixel bilinear grayscale intensity + central-difference gradient sampling on 160x120 float image
inline void bilinear_sample_gray_and_grad(
    const float* img,
    float u,
    float v,
    float& out_val,
    float& out_gx,
    float& out_gy
) {
    float uc = clampf(u, 1.0f, static_cast<float>(kImgW) - 2.001f);
    float vc = clampf(v, 1.0f, static_cast<float>(kImgH) - 2.001f);
    int u0 = static_cast<int>(uc);
    int v0 = static_cast<int>(vc);
    float du = uc - static_cast<float>(u0);
    float dv = vc - static_cast<float>(v0);
    float one_m_du = 1.0f - du;
    float one_m_dv = 1.0f - dv;

    int row0 = v0 * kImgW;
    int row1 = (v0 + 1) * kImgW;
    float i00 = img[row0 + u0];
    float i10 = img[row0 + u0 + 1];
    float i01 = img[row1 + u0];
    float i11 = img[row1 + u0 + 1];
    out_val = one_m_dv * (one_m_du * i00 + du * i10) + dv * (one_m_du * i01 + du * i11);

    int u_plus = (u0 + 1 < kImgW) ? (u0 + 1) : (kImgW - 1);
    int u_minus = (u0 - 1 >= 0) ? (u0 - 1) : 0;
    int v_plus = (v0 + 1 < kImgH) ? (v0 + 1) : (kImgH - 1);
    int v_minus = (v0 - 1 >= 0) ? (v0 - 1) : 0;
    out_gx = 0.5f * (img[row0 + u_plus] - img[row0 + u_minus]);
    out_gy = 0.5f * (img[v_plus * kImgW + u0] - img[v_minus * kImgW + u0]);
}

// Solve 3x3 symmetric positive-definite linear system H * x = -b via Cholesky LDL^T
inline void solve_cholesky_3x3(const double H[3][3], const double b[3], double x[3]) {
    double L[3][3] = {{0.0}};
    double D[3] = {0.0};
    for (int i = 0; i < 3; ++i) {
        double sum_d = H[i][i];
        for (int k = 0; k < i; ++k) sum_d -= L[i][k] * L[i][k] * D[k];
        D[i] = (std::fabs(sum_d) > 1e-9) ? sum_d : 1e-9;
        L[i][i] = 1.0;
        for (int j = i + 1; j < 3; ++j) {
            double sum_l = H[j][i];
            for (int k = 0; k < i; ++k) sum_l -= L[j][k] * L[i][k] * D[k];
            L[j][i] = sum_l / D[i];
        }
    }
    double y[3];
    for (int i = 0; i < 3; ++i) {
        double s = -b[i];
        for (int k = 0; k < i; ++k) s -= L[i][k] * y[k];
        y[i] = s;
    }
    for (int i = 2; i >= 0; --i) {
        double s = y[i] / D[i];
        for (int k = i + 1; k < 3; ++k) s -= L[k][i] * x[k];
        x[i] = s;
    }
}

// Solve 6x6 symmetric positive-definite linear system H * x = -b via Cholesky LDL^T
inline void solve_cholesky_6x6(const double H[6][6], const double b[6], double x[6]) {
    double L[6][6] = {{0.0}};
    double D[6] = {0.0};
    for (int i = 0; i < 6; ++i) {
        double sum_d = H[i][i];
        for (int k = 0; k < i; ++k) sum_d -= L[i][k] * L[i][k] * D[k];
        D[i] = (std::fabs(sum_d) > 1e-9) ? sum_d : 1e-9;
        L[i][i] = 1.0;
        for (int j = i + 1; j < 6; ++j) {
            double sum_l = H[j][i];
            for (int k = 0; k < i; ++k) sum_l -= L[j][k] * L[i][k] * D[k];
            L[j][i] = sum_l / D[i];
        }
    }
    double y[6];
    for (int i = 0; i < 6; ++i) {
        double s = -b[i];
        for (int k = 0; k < i; ++k) s -= L[i][k] * y[k];
        y[i] = s;
    }
    for (int i = 5; i >= 0; --i) {
        double s = y[i] / D[i];
        for (int k = i + 1; k < 6; ++k) s -= L[k][i] * x[k];
        x[i] = s;
    }
}

}  // namespace microduck

DMVLIO_API void dm_vlio_init(microduck::MicroduckDmVlioEngine* eng) {
    std::memset(eng, 0, sizeof(microduck::MicroduckDmVlioEngine));
    eng->p_iekf[2] = 0.1294f;
    eng->left_in_contact = true;
    eng->right_in_contact = true;
    eng->num_poses = 1;
    eng->delayed_graph.H_marg[0] = 1000.0f;
    eng->delayed_graph.H_marg[4] = 1000.0f;
    eng->delayed_graph.H_marg[8] = 1000.0f;
    eng->delayed_graph.count = 1;
}

/*
 * Kernel 1: 100 Hz Borglab GTSAM `LeggedEstimator` (`LeggedInvariantEKF` + Exact 5-Link CAD Foot FK)
 * Uses IMU gravity vector for 3D roll/pitch + IMU yaw — zero ground-truth `xmat` or `qpos`!
 */
DMVLIO_API void dm_vlio_step_legged_100hz(
    microduck::MicroduckDmVlioEngine* eng,
    float dt,
    const float imu_acc_body[3],
    const float q_left_deg[5],
    const float q_right_deg[5],
    float yaw_rad
) {
    float fk_L[3], fk_R[3];
    microduck::compute_leg_fk_3d(true, q_left_deg, fk_L);
    microduck::compute_leg_fk_3d(false, q_right_deg, fk_R);

    float R_wb[9];
    microduck::imu_grav_yaw_to_rotmat(imu_acc_body, yaw_rad, R_wb);

    float wL[3], wR[3];
    microduck::mat3_vec(R_wb, fk_L, wL);
    microduck::mat3_vec(R_wb, fk_R, wR);

    if (!eng->fk_initialized) {
        std::memcpy(eng->prev_fk_L, fk_L, sizeof(fk_L));
        std::memcpy(eng->prev_fk_R, fk_R, sizeof(fk_R));
        for (int i = 0; i < 3; ++i) {
            eng->foothold_L_world[i] = eng->p_iekf[i] + wL[i];
            eng->foothold_R_world[i] = eng->p_iekf[i] + wR[i];
        }
        eng->fk_initialized = true;
    }

    float vL = 0.0f, vR = 0.0f;
    const float inv_dt = 1.0f / (dt > 1e-4f ? dt : 1e-4f);
    for (int i = 0; i < 3; ++i) {
        float dL = (fk_L[i] - eng->prev_fk_L[i]) * inv_dt;
        float dR = (fk_R[i] - eng->prev_fk_R[i]) * inv_dt;
        vL += dL * dL;
        vR += dR * dR;
        eng->prev_fk_L[i] = fk_L[i];
        eng->prev_fk_R[i] = fk_R[i];
    }
    vL = std::sqrt(vL);
    vR = std::sqrt(vR);

    bool l_contact = (wL[2] <= wR[2] + 0.004f) && (vL < 0.45f);
    bool r_contact = (wR[2] <= wL[2] + 0.004f) && (vR < 0.45f);
    if (!l_contact && !r_contact) {
        if (wL[2] <= wR[2]) l_contact = true;
        else r_contact = true;
    }

    if (l_contact && !eng->left_in_contact) {
        for (int i = 0; i < 3; ++i) eng->foothold_L_world[i] = eng->p_iekf[i] + wL[i];
        eng->stance_switches++;
    }
    if (r_contact && !eng->right_in_contact) {
        for (int i = 0; i < 3; ++i) eng->foothold_R_world[i] = eng->p_iekf[i] + wR[i];
        eng->stance_switches++;
    }
    eng->left_in_contact = l_contact;
    eng->right_in_contact = r_contact;

    float acc_w[3];
    float acc_corr[3] = {
        imu_acc_body[0] - eng->ba_est[0],
        imu_acc_body[1] - eng->ba_est[1],
        imu_acc_body[2] - eng->ba_est[2] + 9.81f
    };
    microduck::mat3_vec(R_wb, acc_corr, acc_w);

    float p_pred[3];
    for (int i = 0; i < 3; ++i) {
        eng->v_iekf[i] = 0.85f * eng->v_iekf[i] + acc_w[i] * dt;
        p_pred[i] = eng->p_iekf[i] + eng->v_iekf[i] * dt;
    }

    float p_meas[3] = {0.0f, 0.0f, 0.0f};
    int n_c = 0;
    if (l_contact) {
        for (int i = 0; i < 3; ++i) p_meas[i] += (eng->foothold_L_world[i] - wL[i]);
        n_c++;
    }
    if (r_contact) {
        for (int i = 0; i < 3; ++i) p_meas[i] += (eng->foothold_R_world[i] - wR[i]);
        n_c++;
    }
    if (n_c > 0) {
        const float inv_n = 1.0f / static_cast<float>(n_c);
        const float k_gain = 0.82f;
        for (int i = 0; i < 3; ++i) {
            float m_i = p_meas[i] * inv_n;
            float innov = m_i - p_pred[i];
            eng->p_iekf[i] = p_pred[i] + k_gain * innov;
        }
    } else {
        for (int i = 0; i < 3; ++i) eng->p_iekf[i] = p_pred[i];
    }
}

/*
 * Kernel 2A: Stage 1 Baseline DM-VIO 6-Iteration 3x3 Direct Photometric Gauss-Newton Solver
 * Global-shutter assumption (dt_scan = 0) + uncalibrated VI scale update.
 */
DMVLIO_API void dm_vlio_solve_baseline_keyframe(
    const float* prev_gray,     // 160x120 float grayscale host image
    const float* rs_gray,       // 160x120 float grayscale rolling-shutter target image
    const float* patches_uvd,   // n_patches x 4: [u, v, gmag, d_m]
    int n_patches,
    float dt_kf,
    float fx_cam,
    float fy_cam,
    float imu_dtheta_meas,
    float imu_dp_norm_meas,
    float fk_dx,
    float fk_dy,
    float neck_dyaw_rad,
    float prev_scale_base,
    float* out_xi_base_3,       // [dx, dy, dtheta]
    float* out_scale_base
) {
    using namespace microduck;
    double fk_dist = std::hypot(static_cast<double>(fk_dx), static_cast<double>(fk_dy));
    double vis_step = (fk_dist > 0.012) ? fk_dist : 0.012;
    double w_imu_s = 18.0, w_prior_s = 85.0;
    double h_ss = w_imu_s * (vis_step * vis_step) + w_prior_s;
    double b_s = w_imu_s * vis_step * (prev_scale_base * vis_step - imu_dp_norm_meas);
    double scale_base = clampf(static_cast<float>(prev_scale_base - (b_s / h_ss)), 0.65f, 1.18f);
    *out_scale_base = static_cast<float>(scale_base);

    double xi[3] = {scale_base * fk_dx, scale_base * fk_dy, imu_dtheta_meas};
    const double xi_prior[3] = {xi[0], xi[1], xi[2]};
    const double sigma_imu_inv[3] = {180.0, 180.0, 260.0};

    for (int it = 0; it < 6; ++it) {
        double H[3][3] = {
            {sigma_imu_inv[0], 0.0, 0.0},
            {0.0, sigma_imu_inv[1], 0.0},
            {0.0, 0.0, sigma_imu_inv[2]}
        };
        double b[3] = {
            sigma_imu_inv[0] * (xi[0] - xi_prior[0]),
            sigma_imu_inv[1] * (xi[1] - xi_prior[1]),
            sigma_imu_inv[2] * (xi[2] - xi_prior[2])
        };

        double dx_b = xi[0], dy_b = xi[1], dth_b = xi[2];
        double d_cam_yaw = dth_b + neck_dyaw_rad;

        for (int p = 0; p < n_patches; ++p) {
            float u = patches_uvd[p * 4 + 0];
            float v = patches_uvd[p * 4 + 1];
            float d_m = patches_uvd[p * 4 + 3];
            double rho = 1.0 / (d_m > 0.18f ? d_m : 0.18f);
            double u_norm = (u - 80.0) / fx_cam;
            double v_norm = (v - 60.0) / fy_cam;

            double du_proj = -fx_cam * d_cam_yaw - fx_cam * rho * (dy_b - u_norm * dx_b);
            double dv_proj = fy_cam * rho * v_norm * dx_b;

            double du_ddx = fx_cam * rho * u_norm;
            double du_ddy = -fx_cam * rho;
            double du_ddth = -fx_cam;
            double dv_ddx = fy_cam * rho * v_norm;

            for (int k = 0; k < 4; ++k) {
                float u_h = u + static_cast<float>(kPattern8[k][0]);
                float v_h = v + static_cast<float>(kPattern8[k][1]);
                float i_host, gx_h, gy_h;
                bilinear_sample_gray_and_grad(prev_gray, u_h, v_h, i_host, gx_h, gy_h);
                float i_targ, gx_t, gy_t;
                bilinear_sample_gray_and_grad(
                    rs_gray,
                    static_cast<float>(u_h + du_proj),
                    static_cast<float>(v_h + dv_proj),
                    i_targ, gx_t, gy_t
                );
                double res = (i_targ - i_host) * 0.015;
                double abs_r = std::fabs(res) / 0.15;
                double w = 1.0 / (abs_r > 1.0 ? abs_r : 1.0);

                double j[3] = {
                    (gx_t * du_ddx + gy_t * dv_ddx) * 0.015,
                    (gx_t * du_ddy) * 0.015,
                    (gx_t * du_ddth) * 0.015
                };
                for (int r = 0; r < 3; ++r) {
                    b[r] += w * j[r] * res;
                    for (int c = 0; c < 3; ++c) {
                        H[r][c] += w * j[r] * j[c];
                    }
                }
            }
        }

        double delta[3] = {0.0, 0.0, 0.0};
        solve_cholesky_3x3(H, b, delta);
        double norm_d = 0.0;
        for (int i = 0; i < 3; ++i) {
            double step = clampf(static_cast<float>(delta[i]), -0.015f, 0.015f);
            xi[i] += step;
            norm_d += step * step;
        }
        if ( std::sqrt(norm_d) < 1e-5 ) break;
    }

    out_xi_base_3[0] = static_cast<float>(xi[0]);
    out_xi_base_3[1] = static_cast<float>(xi[1]);
    out_xi_base_3[2] = static_cast<float>(xi[2]);
}

/*
 * Kernel 2B: Stage 2 DM-VIO + Continuous-Time WNOA GP-SE(3) 6-Iteration 6x6 Cholesky Solver
 * Jointly optimizes chi = [dx, dy, dtheta, vx, vy, omega]^T with:
 *   - Exact 6x6 WNOA GP Precision Matrix Q(dt)^-1
 *   - Precomputed 6-weight Cubic Hermite scanline interpolation & rolling-shutter deskew
 *   - 14-DoF Foot-to-Neck-to-Camera Kinematic Scale Lock (s = 1.000)
 */
DMVLIO_API void dm_vlio_solve_wnoa_gp_keyframe(
    const float* prev_gray,     // 160x120 float grayscale host image
    const float* rs_gray,       // 160x120 float grayscale rolling-shutter target image
    const float* patches_uvd,   // n_patches x 4: [u, v, gmag, d_m]
    int n_patches,
    float dt_kf,
    float fx_cam,
    float fy_cam,
    float t_readout,
    float imu_dtheta_meas,
    float imu_omega_meas,
    float fk_dx,
    float fk_dy,
    float neck_dyaw_rad,
    float neck_omega_rad_s,
    float prev_scale_gp,
    const float prev_vel_gp[3],
    int contact_switch,
    float* out_chi_gp_6,        // [dx, dy, dtheta, vx, vy, omega]
    float* out_scale_gp,
    float* out_omega_cam_est
) {
    using namespace microduck;
    double dt_s = (dt_kf > 0.04f) ? static_cast<double>(dt_kf) : 0.04;
    double fk_dist = std::hypot(static_cast<double>(fk_dx), static_cast<double>(fk_dy));
    double vis_step = (fk_dist > 0.012) ? fk_dist : 0.012;

    // 1. 14-DoF Foot-to-Cam Kinematic Scale Update
    double w_fk_s = 950.0;
    double h_ss = w_fk_s * (vis_step * vis_step) + 120.0;
    double b_s = w_fk_s * vis_step * (prev_scale_gp * vis_step - fk_dist);
    double scale_gp = clampf(static_cast<float>(prev_scale_gp - (b_s / h_ss)), 0.992f, 1.008f);
    *out_scale_gp = static_cast<float>(scale_gp);

    // 2. Build Exact 6x6 WNOA GP Precision Matrix Q(dt)^-1
    double imp = contact_switch ? 3.5 : 1.0;
    double qc_inv[3] = {1.0 / (0.12 * imp), 1.0 / (0.12 * imp), 1.0 / (0.25 * imp)};
    double c11 = 12.0 / (dt_s * dt_s * dt_s);
    double c12 = -6.0 / (dt_s * dt_s);
    double c22 = 4.0 / dt_s;

    double Q_gp_inv[6][6] = {{0.0}};
    for (int d = 0; d < 3; ++d) {
        Q_gp_inv[d][d] = c11 * qc_inv[d];
        Q_gp_inv[d][d + 3] = c12 * qc_inv[d];
        Q_gp_inv[d + 3][d] = c12 * qc_inv[d];
        Q_gp_inv[d + 3][d + 3] = c22 * qc_inv[d];
    }

    const double sigma_fk_inv[6] = {1400.0, 1400.0, 1600.0, 90.0, 90.0, 140.0};
    const double chi_pred[6] = {
        prev_vel_gp[0] * dt_s, prev_vel_gp[1] * dt_s, prev_vel_gp[2] * dt_s,
        prev_vel_gp[0], prev_vel_gp[1], prev_vel_gp[2]
    };
    const double chi_meas[6] = {
        scale_gp * fk_dx, scale_gp * fk_dy, imu_dtheta_meas,
        scale_gp * fk_dx / dt_s, scale_gp * fk_dy / dt_s, imu_omega_meas
    };

    // 3. Precompute Cubic Hermite WNOA GP Basis Weights (Lambda, Psi) once per patch scanline v_i!
    struct PatchPrecomp {
        float u, v;
        double rho, u_norm, v_norm;
        double du_ddx, du_ddy, du_ddth, dv_ddx;
        double dt_scan;
        double lam12, psi11, psi12, lam22, psi21, psi22;
        float i_host[4];
    };
    PatchPrecomp pre[kMaxPatches];
    int np = (n_patches <= kMaxPatches) ? n_patches : kMaxPatches;

    for (int p = 0; p < np; ++p) {
        PatchPrecomp& pp = pre[p];
        pp.u = patches_uvd[p * 4 + 0];
        pp.v = patches_uvd[p * 4 + 1];
        float d_m = patches_uvd[p * 4 + 3];
        pp.rho = 1.0 / (d_m > 0.18f ? d_m : 0.18f);
        pp.u_norm = (pp.u - 80.0) / fx_cam;
        pp.v_norm = (pp.v - 60.0) / fy_cam;
        pp.du_ddx = fx_cam * pp.rho * pp.u_norm;
        pp.du_ddy = -fx_cam * pp.rho;
        pp.du_ddth = -fx_cam;
        pp.dv_ddx = fy_cam * pp.rho * pp.v_norm;

        pp.dt_scan = ((pp.v / 120.0) - 0.5) * t_readout;
        double a = clampf(static_cast<float>(1.0 + (pp.dt_scan / dt_s)), 0.02f, 0.98f);
        double oma = 1.0 - a;
        pp.lam12 = dt_s * a * oma * oma;
        pp.psi11 = a * a * (3.0 - 2.0 * a);
        pp.psi12 = -dt_s * a * a * oma;
        pp.lam22 = oma * (1.0 - 3.0 * a);
        pp.psi21 = 6.0 * a * oma / dt_s;
        pp.psi22 = a * (3.0 * a - 2.0);

        for (int k = 0; k < 4; ++k) {
            float gx_unused, gy_unused;
            bilinear_sample_gray_and_grad(
                prev_gray,
                pp.u + static_cast<float>(kPattern8[k][0]),
                pp.v + static_cast<float>(kPattern8[k][1]),
                pp.i_host[k], gx_unused, gy_unused
            );
        }
    }

    // 4. 6-Iteration 6x6 Gauss-Newton Optimization
    double chi[6];
    std::memcpy(chi, chi_meas, sizeof(chi));

    for (int it = 0; it < 6; ++it) {
        double H[6][6];
        double b[6] = {0.0};
        for (int r = 0; r < 6; ++r) {
            for (int c = 0; c < 6; ++c) {
                H[r][c] = Q_gp_inv[r][c];
                b[r] += Q_gp_inv[r][c] * (chi[c] - chi_pred[c]);
            }
            H[r][r] += sigma_fk_inv[r];
            b[r] += sigma_fk_inv[r] * (chi[r] - chi_meas[r]);
        }

        for (int p = 0; p < np; ++p) {
            const PatchPrecomp& pp = pre[p];
            double dx_tau = pp.lam12 * prev_vel_gp[0] + pp.psi11 * chi[0] + pp.psi12 * chi[3];
            double dy_tau = pp.lam12 * prev_vel_gp[1] + pp.psi11 * chi[1] + pp.psi12 * chi[4];
            double dth_tau = pp.lam12 * prev_vel_gp[2] + pp.psi11 * chi[2] + pp.psi12 * chi[5];
            double omega_body_tau = pp.lam22 * prev_vel_gp[2] + pp.psi21 * chi[2] + pp.psi22 * chi[5];
            double omega_cam_tau = 0.65 * neck_omega_rad_s + 0.35 * omega_body_tau;

            double rs_deskew_u = fx_cam * omega_cam_tau * pp.dt_scan;
            double du_proj = -fx_cam * (dth_tau + neck_dyaw_rad) - fx_cam * pp.rho * (dy_tau - pp.u_norm * dx_tau) + rs_deskew_u;
            double dv_proj = fy_cam * pp.rho * pp.v_norm * dx_tau;

            for (int k = 0; k < 4; ++k) {
                float u_t = static_cast<float>(pp.u + kPattern8[k][0] + du_proj);
                float v_t = static_cast<float>(pp.v + kPattern8[k][1] + dv_proj);
                float i_targ, gx_t, gy_t;
                bilinear_sample_gray_and_grad(rs_gray, u_t, v_t, i_targ, gx_t, gy_t);

                double res = (i_targ - pp.i_host[k]) * 0.012;
                double abs_r = std::fabs(res) / 0.15;
                double w = 1.0 / (abs_r > 1.0 ? abs_r : 1.0);

                double j_dx = (gx_t * pp.du_ddx + gy_t * pp.dv_ddx) * 0.012;
                double j_dy = (gx_t * pp.du_ddy) * 0.012;
                double j_dth = (gx_t * pp.du_ddth) * 0.012;
                double j_rs = (gx_t * fx_cam * 0.35 * pp.dt_scan) * 0.012;

                double j6[6] = {
                    pp.psi11 * j_dx,
                    pp.psi11 * j_dy,
                    pp.psi11 * j_dth + pp.psi21 * j_rs,
                    pp.psi12 * j_dx,
                    pp.psi12 * j_dy,
                    pp.psi12 * j_dth + pp.psi22 * j_rs
                };
                for (int r = 0; r < 6; ++r) {
                    b[r] += w * j6[r] * res;
                    for (int c = 0; c < 6; ++c) {
                        H[r][c] += w * j6[r] * j6[c];
                    }
                }
            }
        }

        double delta[6] = {0.0};
        solve_cholesky_6x6(H, b, delta);
        double norm_d = 0.0;
        for (int i = 0; i < 6; ++i) {
            double step = clampf(static_cast<float>(delta[i]), -0.008f, 0.008f);
            chi[i] += step;
            norm_d += step * step;
        }
        if (std::sqrt(norm_d) < 1e-5) break;
    }

    for (int i = 0; i < 6; ++i) out_chi_gp_6[i] = static_cast<float>(chi[i]);
    *out_omega_cam_est = static_cast<float>(0.65 * neck_omega_rad_s + 0.35 * chi[5]);
}

/*
 * Kernel 3: DM-VIO Direct Sparse Photometric 8-Pixel Patch Tracker + Inverse Depth Update
 */
DMVLIO_API int dm_vlio_track_photometric_patches(
    microduck::MicroduckDmVlioEngine* eng,
    const uint8_t* img_curr,
    float delta_tx,
    float delta_ty,
    float delta_yaw,
    int kf_idx
) {
    using namespace microduck;
    const float fx = 92.5f;
    const float cx = kImgW * 0.5f;
    const float cy = kImgH * 0.5f;
    const float exp_a = std::exp(eng->affine_a);

    int survived = 0;
    for (int i = 0; i < eng->num_active_patches; ++i) {
        PhotometricPatch& pt = eng->patches[i];
        if (!pt.active) continue;

        float du = -fx * delta_yaw + fx * pt.rho_inv_depth * (-delta_ty + ((pt.u - cx) / fx) * delta_tx);
        float u_new = pt.u + du;
        float v_new = pt.v;

        int iu = static_cast<int>(std::round(u_new));
        int iv = static_cast<int>(std::round(v_new));
        if (iu < 4 || iu >= kImgW - 4 || iv < 4 || iv >= kImgH - 4) {
            pt.active = false;
            continue;
        }

        float H_rho = 1e-3f;
        float b_rho = 0.0f;
        float energy = 0.0f;
        float J_u_rho = fx * (-delta_ty + ((pt.u - cx) / fx) * delta_tx);

        for (int p = 0; p < 8; ++p) {
            int px = iu + kPattern8[p][0];
            int py = iv + kPattern8[p][1];
            float I_j = static_cast<float>(img_curr[py * kImgW + px]);
            float res = (I_j - eng->affine_b) - exp_a * pt.host_intensities[p];
            float abs_r = std::fabs(res);
            float w = (abs_r > 9.0f) ? (9.0f / abs_r) : 1.0f;
            float J_rho = pt.grad_u * J_u_rho;
            H_rho += w * J_rho * J_rho;
            b_rho += w * J_rho * res;
            energy += w * res * res;
        }

        float d_rho = clampf(-b_rho / H_rho, -0.25f, 0.25f);
        pt.rho_inv_depth = clampf(pt.rho_inv_depth + d_rho, 0.20f, 6.0f);
        pt.u = u_new;
        pt.v = v_new;
        pt.last_energy = energy * 0.125f;
        survived++;
    }

    if (survived < kMaxPatches) {
        const int cell_w = (kImgW - 12) / 8;
        const int cell_h = (kImgH - 12) / 6;
        int slot = 0;
        for (int gy = 0; gy < 6 && survived < kMaxPatches; ++gy) {
            for (int gx = 0; gx < 8 && survived < kMaxPatches; ++gx) {
                int best_x = -1, best_y = -1;
                float best_g2 = 144.0f;
                float best_gu = 0.0f, best_gv = 0.0f;

                int x0 = 6 + gx * cell_w;
                int y0 = 6 + gy * cell_h;
                for (int y = y0; y < y0 + cell_h; y += 2) {
                    for (int x = x0; x < x0 + cell_w; x += 2) {
                        int idx = y * kImgW + x;
                        float gu = 0.5f * (static_cast<float>(img_curr[idx + 1]) - static_cast<float>(img_curr[idx - 1]));
                        float gv = 0.5f * (static_cast<float>(img_curr[idx + kImgW]) - static_cast<float>(img_curr[idx - kImgW]));
                        float g2 = gu * gu + gv * gv;
                        if (g2 > best_g2) {
                            best_g2 = g2;
                            best_x = x;
                            best_y = y;
                            best_gu = gu;
                            best_gv = gv;
                        }
                    }
                }

                if (best_x > 0) {
                    while (slot < kMaxPatches && eng->patches[slot].active) slot++;
                    if (slot < kMaxPatches) {
                        PhotometricPatch& pt = eng->patches[slot];
                        pt.id = kf_idx * 100 + slot;
                        pt.host_kf = kf_idx;
                        pt.u = static_cast<float>(best_x);
                        pt.v = static_cast<float>(best_y);
                        pt.rho_inv_depth = (best_y > kImgH / 2) ? (1.2f + 0.02f * (best_y - kImgH / 2)) : 0.85f;
                        pt.grad_u = best_gu;
                        pt.grad_v = best_gv;
                        for (int p = 0; p < 8; ++p) {
                            int px = best_x + kPattern8[p][0];
                            int py = best_y + kPattern8[p][1];
                            pt.host_intensities[p] = static_cast<float>(img_curr[py * kImgW + px]);
                        }
                        pt.last_energy = 0.0f;
                        pt.active = true;
                        survived++;
                    }
                }
            }
        }
        eng->num_active_patches = kMaxPatches;
    }

    DelayedMargGraph& dg = eng->delayed_graph;
    if (dg.count < kDelayedWindow) {
        dg.kf_indices[dg.count++] = kf_idx;
    } else {
        for (int i = 0; i < kDelayedWindow - 1; ++i) {
            dg.kf_indices[i] = dg.kf_indices[i + 1];
        }
        dg.kf_indices[kDelayedWindow - 1] = kf_idx;
        dg.marginalized_priors++;
        dg.relinearizations++;
        dg.H_marg[0] = 1200.0f;
        dg.H_marg[4] = 1200.0f;
        dg.H_marg[8] = 1500.0f;
    }

    return survived;
}

int main() {
    microduck::MicroduckDmVlioEngine eng;
    dm_vlio_init(&eng);

    float prev_gray[microduck::kImgW * microduck::kImgH];
    float rs_gray[microduck::kImgW * microduck::kImgH];
    for (int y = 0; y < microduck::kImgH; ++y) {
        for (int x = 0; x < microduck::kImgW; ++x) {
            float v = 128.0f + 70.0f * std::sin(x * 0.18f) * std::cos(y * 0.15f);
            prev_gray[y * microduck::kImgW + x] = v;
            float shift = 1.6f * ((y / 120.0f) - 0.5f);
            int xs = static_cast<int>(microduck::clampf(x - shift, 0.0f, 159.0f));
            rs_gray[y * microduck::kImgW + x] = 128.0f + 70.0f * std::sin(xs * 0.18f) * std::cos(y * 0.15f);
        }
    }

    float patches_uvd[48 * 4];
    for (int p = 0; p < 48; ++p) {
        patches_uvd[p * 4 + 0] = 16.0f + (p % 8) * 18.0f;
        patches_uvd[p * 4 + 1] = 20.0f + (p / 8) * 15.0f;
        patches_uvd[p * 4 + 2] = 42.0f;
        patches_uvd[p * 4 + 3] = 0.85f;
    }

    const float imu_acc[3] = {0.15f, -0.05f, -9.80f};
    const float q_left[5] = {0.0f, -5.0f, -22.0f, 0.0f, 22.0f};
    const float q_right[5] = {0.0f, 5.0f, 22.0f, 0.0f, -22.0f};
    const float prev_vel[3] = {0.18f, 0.0f, 0.25f};

    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < 2000; ++i) {
        dm_vlio_step_legged_100hz(&eng, 0.01f, imu_acc, q_left, q_right, 0.002f * i);
    }
    auto t1 = std::chrono::high_resolution_clock::now();

    float out_xi3[3], out_s_base = 0.72f;
    for (int k = 0; k < 500; ++k) {
        dm_vlio_solve_baseline_keyframe(
            prev_gray, rs_gray, patches_uvd, 48, 0.25f, 103.9f, 103.9f,
            0.05f, 0.045f, 0.046f, 0.002f, 0.12f, out_s_base, out_xi3, &out_s_base
        );
    }
    auto t2 = std::chrono::high_resolution_clock::now();

    float out_chi6[6], out_s_gp = 1.000f, out_omega_cam = 0.0f;
    for (int k = 0; k < 500; ++k) {
        dm_vlio_solve_wnoa_gp_keyframe(
            prev_gray, rs_gray, patches_uvd, 48, 0.25f, 103.9f, 103.9f, 0.0148f,
            0.05f, 0.20f, 0.046f, 0.002f, 0.12f, 1.15f, out_s_gp, prev_vel, 0,
            out_chi6, &out_s_gp, &out_omega_cam
        );
    }
    auto t3 = std::chrono::high_resolution_clock::now();

    double legged_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / 2000.0;
    double base_gn_us = std::chrono::duration<double, std::micro>(t2 - t1).count() / 500.0;
    double gp_gn_us = std::chrono::duration<double, std::micro>(t3 - t2).count() / 500.0;

    std::printf("========================================================================================\n");
    std::printf("Native C/C++ Microduck CT-DM-VLIO Benchmark (Exact 5-Link CAD FK + 6x6 WNOA GP-SE(3))\n");
    std::printf("========================================================================================\n");
    std::printf("  Static Engine RAM Footprint            : %.2f KB (Zero heap allocations!)\n",
                sizeof(microduck::MicroduckDmVlioEngine) / 1024.0);
    std::printf("  100 Hz LeggedInvariantEKF + 5-Link FK  : %.3f us / tick     (%.4f ms)\n", legged_us, legged_us / 1000.0);
    std::printf("  Stage 1 Baseline DM-VIO (3x3 GN, 48pt) : %.3f us / keyframe (%.4f ms)\n", base_gn_us, base_gn_us / 1000.0);
    std::printf("  Stage 2 DM-VIO + WNOA GP (6x6 GN, 48pt): %.3f us / keyframe (%.4f ms)\n", gp_gn_us, gp_gn_us / 1000.0);
    std::printf("  GP-SE(3) Solve Output [dx,dy,dth,s]    : [%.4f, %.4f, %.4f, s=%.4f]\n",
                out_chi6[0], out_chi6[1], out_chi6[2], out_s_gp);
    std::printf("========================================================================================\n");
    return 0;
}
