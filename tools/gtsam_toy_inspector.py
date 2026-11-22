"""GTSAM 4.3 Under-the-Hood Geometric & Matrix Toy Inspector for Microduck.

Runs 5 progressive toy factor graphs (using native `gtsam` or our analytical SE(2)/R^2
GTSAM-compatible sparse Jacobian/Hessian/Cholesky engine in `src/gtsam_slam.py`) and prints:
1. Initial perturbed `Values` vs. Optimized MAP `Values`,
2. Per-factor unwhitened residual vectors `r_i(x)` and Mahalanobis spring energy `0.5 * ||r_i||_Sigma^2`,
3. The sparse/dense Information (Stiffness) Matrix `H = J^T * Sigma^-1 * J`,
4. The Marginal Covariance matrices `Sigma_kk = (H^-1)_kk` (`1-sigma` uncertainty ellipses),
5. The Cholesky / `iSAM2` `BayesTree` clique elimination structure!

Usage:
    python tools/gtsam_toy_inspector.py
    python tools/gtsam_toy_inspector.py --rerun --save docs/gtsam_toy_inspector.rrd
"""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import sys
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from gtsam_slam import (
    BearingRangeFactor2D,
    BetweenFactorPose2,
    ExtendedPoseContactFactor,
    Pose2,
    wrap_angle,
)


def print_header(title: str) -> None:
    print("\n" + "=" * 98)
    print(f"  {title}")
    print("=" * 98)


class EducationalFactorGraph2D:
    """Explicit White-Box GTSAM Factor Graph that exposes every Jacobian J, Hessian H, Covariance H^-1, and Bayes Tree clique."""

    def __init__(self, var_names: List[str]) -> None:
        self.var_names = list(var_names)
        self.var_idx = {name: i for i, name in enumerate(self.var_names)}
        self.values: Dict[str, np.ndarray] = {name: np.zeros(2, dtype=np.float64) for name in self.var_names}
        self.factors: List[dict] = []

    def set_initial(self, name: str, x: float, y: float) -> None:
        self.values[name] = np.array([float(x), float(y)], dtype=np.float64)

    def add_prior(self, label: str, var: str, meas_xy: Tuple[float, float], sigmas: Tuple[float, float]) -> None:
        self.factors.append({
            "label": label,
            "type": "PriorFactor",
            "vars": [var],
            "meas": np.array(meas_xy, dtype=np.float64),
            "sigmas": np.array(sigmas, dtype=np.float64),
        })

    def add_between(self, label: str, v0: str, v1: str, meas_dxy: Tuple[float, float], sigmas: Tuple[float, float]) -> None:
        self.factors.append({
            "label": label,
            "type": "BetweenFactor",
            "vars": [v0, v1],
            "meas": np.array(meas_dxy, dtype=np.float64),
            "sigmas": np.array(sigmas, dtype=np.float64),
        })

    def add_gp_interpolated(
        self,
        label: str,
        knot0: str,
        knot1: str,
        landmark: str,
        alpha: float,
        meas_dxy: Tuple[float, float],
        sigmas: Tuple[float, float],
    ) -> None:
        psi11 = alpha * alpha * (3.0 - 2.0 * alpha)
        self.factors.append({
            "label": label,
            "type": "GP_WNOA_InterpolatedFactor",
            "vars": [knot0, knot1, landmark],
            "alpha": alpha,
            "w0": 1.0 - psi11,
            "w1": psi11,
            "meas": np.array(meas_dxy, dtype=np.float64),
            "sigmas": np.array(sigmas, dtype=np.float64),
        })

    def linearize(self) -> Tuple[np.ndarray, np.ndarray, float, List[Tuple[str, np.ndarray, float]]]:
        n_vars = len(self.var_names)
        dim = 2 * n_vars
        H = np.zeros((dim, dim), dtype=np.float64)
        g = np.zeros(dim, dtype=np.float64)
        total_energy = 0.0
        factor_reports = []

        for f in self.factors:
            w = 1.0 / np.square(f["sigmas"])
            W = np.diag(w)
            if f["type"] == "PriorFactor":
                i = self.var_idx[f["vars"][0]]
                r = self.values[f["vars"][0]] - f["meas"]
                e = float(0.5 * r.T @ W @ r)
                H[2 * i : 2 * i + 2, 2 * i : 2 * i + 2] += W
                g[2 * i : 2 * i + 2] += W @ r
            elif f["type"] == "BetweenFactor":
                i = self.var_idx[f["vars"][0]]
                j = self.var_idx[f["vars"][1]]
                r = (self.values[f["vars"][1]] - self.values[f["vars"][0]]) - f["meas"]
                e = float(0.5 * r.T @ W @ r)
                H[2 * i : 2 * i + 2, 2 * i : 2 * i + 2] += W
                H[2 * j : 2 * j + 2, 2 * j : 2 * j + 2] += W
                H[2 * i : 2 * i + 2, 2 * j : 2 * j + 2] -= W
                H[2 * j : 2 * j + 2, 2 * i : 2 * i + 2] -= W
                g[2 * i : 2 * i + 2] -= W @ r
                g[2 * j : 2 * j + 2] += W @ r
            elif f["type"] == "GP_WNOA_InterpolatedFactor":
                i0 = self.var_idx[f["vars"][0]]
                i1 = self.var_idx[f["vars"][1]]
                iL = self.var_idx[f["vars"][2]]
                w0, w1 = f["w0"], f["w1"]
                interp = w0 * self.values[f["vars"][0]] + w1 * self.values[f["vars"][1]]
                r = (self.values[f["vars"][2]] - interp) - f["meas"]
                e = float(0.5 * r.T @ W @ r)
                coeffs = [(i0, -w0), (i1, -w1), (iL, 1.0)]
                for ia, ca in coeffs:
                    g[2 * ia : 2 * ia + 2] += ca * (W @ r)
                    for ib, cb in coeffs:
                        H[2 * ia : 2 * ia + 2, 2 * ib : 2 * ib + 2] += (ca * cb) * W
            total_energy += e
            factor_reports.append((f["label"], r, e))

        return H, g, total_energy, factor_reports

    def inspect_and_solve(
        self,
        title: str,
        *,
        rerun_rec: Optional[object] = None,
        stage_idx: int = 0,
    ) -> None:
        print_header(title)
        init_copy = {k: v.copy() for k, v in self.values.items()}
        H0, g0, e0, rep0 = self.linearize()

        print(f"  1. Initial Total Spring Potential Energy E(x_init) = {e0:.4f}")
        print("     [Stretched Spring Residuals Before Gauss-Newton]:")
        for lbl, r, e in rep0:
            print(f"       - {lbl:<26}: residual r = ({r[0]:+.3f} m, {r[1]:+.3f} m) | Energy = {e:.4f}")

        # One exact Gauss-Newton step: dx = -H^-1 * g
        Sigma = np.linalg.inv(H0 + 1e-9 * np.eye(H0.shape[0]))
        dx = -Sigma @ g0
        for name, idx in self.var_idx.items():
            self.values[name] = self.values[name] + dx[2 * idx : 2 * idx + 2]

        H1, g1, e1, _ = self.linearize()
        print(f"\n  2. After Gauss-Newton Step (dx = -H^-1 * J^T * Sigma^-1 * r): Energy E(x_opt) = {e1:.6f}")
        print("     [Variable Pins: Initial Perturbed -> Optimized Equilibrium | 1-Sigma Marginal Uncertainty]:")
        sigmas_3d = []
        for name, idx in self.var_idx.items():
            p0 = init_copy[name]
            p1 = self.values[name]
            cov_block = Sigma[2 * idx : 2 * idx + 2, 2 * idx : 2 * idx + 2]
            sx = math.sqrt(max(0.0, cov_block[0, 0])) * 100.0
            sy = math.sqrt(max(0.0, cov_block[1, 1])) * 100.0
            sigmas_3d.append([max(0.005, sx / 100.0), max(0.005, sy / 100.0), 0.02])
            print(
                f"       - {name:<4}: init=({p0[0]:+.2f}m, {p0[1]:+.2f}m) "
                f"-> opt=({p1[0]:+.3f}m, {p1[1]:+.3f}m) "
                f"| 1-sigma ellipse = ({sx:4.1f} cm, {sy:4.1f} cm)"
            )

        # Show 1-number-per-variable block stiffness summary of H
        n_vars = len(self.var_names)
        block_H = np.zeros((n_vars, n_vars), dtype=np.float64)
        for r in range(n_vars):
            for c in range(n_vars):
                block_H[r, c] = 0.5 * (H1[2 * r, 2 * c] + H1[2 * r + 1, 2 * c + 1])

        print(f"\n  3. Block Information / Stiffness Matrix H = J^T * Sigma^-1 * J (Variables: {self.var_names}):")
        header_row = "          " + " ".join(f"{n:>8}" for n in self.var_names)
        print(header_row)
        for r, name in enumerate(self.var_names):
            row_str = " ".join(f"{block_H[r, c]:8.1f}" for c in range(n_vars))
            print(f"     {name:<4} [{row_str}]")

        # Cholesky R factor (Upper triangular Bayes Tree cliques)
        R = np.linalg.cholesky(H1 + 1e-9 * np.eye(H1.shape[0])).T
        print("\n  4. Variable Elimination -> Directed iSAM2 Bayes Tree Cliques:")
        cliques = []
        for r in range(n_vars - 1, -1, -1):
            sep = [self.var_names[c] for c in range(r + 1, n_vars) if abs(block_H[r, c]) > 1e-3]
            sep_str = (" : " + ", ".join(sep)) if sep else " (Root Clique)"
            cliques.append(f"P({self.var_names[r]}{sep_str})")
            print(f"       Clique P({self.var_names[r]}{sep_str})")

        if rerun_rec is not None:
            from rerun_visualizer import log_gtsam_toy_graph

            poses_xyz = np.array([[self.values[n][0], self.values[n][1], 0.0] for n in self.var_names], dtype=np.float32)
            edges: List[Tuple[int, int, bool]] = []
            for f in self.factors:
                vs = f.get("vars", [])
                is_loop = "loop" in str(f.get("label", "")).lower() or "gp" in str(f.get("type", "")).lower()
                if len(vs) >= 2:
                    edges.append((self.var_idx[vs[0]], self.var_idx[vs[-1]], is_loop))
            note = (
                f"- Initial Energy: `{e0:.4f}` -> Opt Energy: `{e1:.6f}`\n"
                f"- Cliques: `{' -> '.join(cliques)}`\n"
                f"- Vars: `{', '.join(self.var_names)}`"
            )
            log_gtsam_toy_graph(
                rerun_rec,  # type: ignore[arg-type]
                stage_idx=stage_idx,
                name=title,
                poses_xyz=poses_xyz,
                edges=edges,
                sigmas=np.array(sigmas_3d, dtype=np.float32),
                residual_norm=math.sqrt(max(0.0, e0)),
                note=note,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="GTSAM 4.3 Toy Factor-Graph Inspector")
    parser.add_argument("--rerun", action="store_true", help="Stream factor graphs & covariances to Rerun")
    parser.add_argument("--save", type=str, default=None, help="Optional .rrd output path (e.g. docs/gtsam_toy_inspector.rrd)")
    parser.add_argument("--no-spawn", action="store_true", help="Save .rrd without spawning the desktop GUI")
    args = parser.parse_args()

    rerun_rec = None
    if args.rerun or args.save:
        import rerun as rr
        import rerun.blueprint as rrb

        bp = rrb.Blueprint(
            rrb.Horizontal(
                rrb.Spatial3DView(name="Factor Graph & 1-Sigma Covariance Ellipsoids", origin="world"),
                rrb.Vertical(
                    rrb.TimeSeriesView(name="Initial Spring Energy Norm", origin="metrics"),
                    rrb.TextDocumentView(name="Bayes Tree & Factor Summary", origin="telemetry"),
                ),
                column_shares=[0.6, 0.4],
            )
        )
        rerun_rec = rr.RecordingStream("microduck_gtsam_toy_inspector")
        rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True, recording=rerun_rec)
        if args.save:
            out_rrd = Path(args.save)
            out_rrd.parent.mkdir(parents=True, exist_ok=True)
            rr.save(str(out_rrd), default_blueprint=bp, recording=rerun_rec)
        if args.rerun and not args.no_spawn and not args.save:
            rr.spawn(connect=True, hide_welcome_screen=True, default_blueprint=bp, recording=rerun_rec)
        elif args.rerun and not args.no_spawn and args.save:
            rr.spawn(connect=True, hide_welcome_screen=True, default_blueprint=bp, recording=rerun_rec)

    # Toy 1: 3-Pose Odometry Chain
    t1 = EducationalFactorGraph2D(["X0", "X1", "X2"])
    t1.set_initial("X0", 0.0, 0.0)
    t1.set_initial("X1", 0.65, 0.22)
    t1.set_initial("X2", 1.30, 0.48)
    t1.add_prior("Prior(X0)", "X0", (0.0, 0.0), (0.03, 0.03))
    t1.add_between("Odom(X0->X1)", "X0", "X1", (0.65, 0.0), (0.12, 0.16))
    t1.add_between("Odom(X1->X2)", "X1", "X2", (0.65, 0.0), (0.12, 0.20))
    t1.inspect_and_solve("TOY 1: 3-Pose Odometry Chain (Notice H is Tridiagonal & Uncertainty Ellipses Grow X0 < X1 < X2)", rerun_rec=rerun_rec, stage_idx=1)

    # Toy 2: 4-Pose Square Walk + Loop Closure
    t2 = EducationalFactorGraph2D(["X0", "X1", "X2", "X3"])
    t2.set_initial("X0", 0.0, 0.0)
    t2.set_initial("X1", 0.90, -0.12)
    t2.set_initial("X2", 1.08, 0.62)
    t2.set_initial("X3", 0.28, 0.92)
    t2.add_prior("Prior(X0)", "X0", (0.0, 0.0), (0.03, 0.03))
    t2.add_between("Odom(X0->X1)", "X0", "X1", (0.90, 0.0), (0.12, 0.12))
    t2.add_between("Odom(X1->X2)", "X1", "X2", (0.0, 0.70), (0.12, 0.12))
    t2.add_between("Odom(X2->X3)", "X2", "X3", (-0.90, 0.0), (0.12, 0.12))
    t2.add_between("LoopClosure(X0->X3)", "X0", "X3", (0.0, 0.70), (0.04, 0.04))
    t2.inspect_and_solve("TOY 2: Square Walk + Loop Closure (Notice Off-Diagonal Corner Block H[X0, X3] = -625.0!)", rerun_rec=rerun_rec, stage_idx=2)

    # Toy 3: Panning-Head Camera Triangulating Landmark L0
    t3 = EducationalFactorGraph2D(["X0", "X1", "L0"])
    t3.set_initial("X0", 0.0, -0.35)
    t3.set_initial("X1", 0.45, 0.40)
    t3.set_initial("L0", 1.35, 0.32)
    t3.add_prior("Prior(X0)", "X0", (0.0, -0.35), (0.03, 0.03))
    t3.add_between("LegFK(X0->X1)", "X0", "X1", (0.45, 0.75), (0.04, 0.04))
    t3.add_between("CamRay(X0->L0)", "X0", "L0", (1.05, 0.40), (0.22, 0.04))
    t3.add_between("CamRay(X1->L0)", "X1", "L0", (0.60, -0.35), (0.05, 0.08))
    t3.inspect_and_solve("TOY 3: Two Camera Views (X0, X1) Triangulating Landmark L0", rerun_rec=rerun_rec, stage_idx=3)

    # Toy 4: Borglab LeggedEstimator Stance Foot Anchor F0
    t4 = EducationalFactorGraph2D(["X0", "X1", "X2", "F0"])
    t4.set_initial("X0", 0.0, 0.15)
    t4.set_initial("X1", 0.52, 0.42)
    t4.set_initial("X2", 1.02, 0.55)
    t4.set_initial("F0", 0.40, -0.35)
    t4.add_prior("Prior(X0)", "X0", (0.0, 0.15), (0.03, 0.03))
    t4.add_between("IMU(X0->X1)", "X0", "X1", (0.40, 0.0), (0.18, 0.18))
    t4.add_between("IMU(X1->X2)", "X1", "X2", (0.40, 0.0), (0.18, 0.18))
    t4.add_prior("ZeroSlip(F0)", "F0", (0.40, -0.35), (0.02, 0.02))
    t4.add_between("LegFK(X0<->F0)", "X0", "F0", (0.40, -0.50), (0.04, 0.04))
    t4.add_between("LegFK(X1<->F0)", "X1", "F0", (0.00, -0.50), (0.04, 0.04))
    t4.add_between("LegFK(X2<->F0)", "X2", "F0", (-0.40, -0.50), (0.04, 0.04))
    t4.inspect_and_solve("TOY 4: Borglab LeggedEstimator Stance Foot Anchor F0 Locking Poses X0, X1, X2", rerun_rec=rerun_rec, stage_idx=4)

    # Toy 5: Continuous-Time WNOA GP-SE(3) Interpolated Camera Observation at tau in [t0, t1]
    t5 = EducationalFactorGraph2D(["X0", "X1", "L0"])
    t5.set_initial("X0", 0.0, 0.0)
    t5.set_initial("X1", 0.95, -0.32)
    t5.set_initial("L0", 0.45, 0.70)
    t5.add_prior("Prior(X0)", "X0", (0.0, 0.0), (0.03, 0.03))
    t5.add_between("GP_WNOA_Prior(X0,X1)", "X0", "X1", (0.85, 0.10), (0.14, 0.14))
    t5.add_prior("KnownLandmark(L0)", "L0", (0.45, 0.70), (0.03, 0.03))
    alpha = 0.35
    psi11 = alpha * alpha * (3.0 - 2.0 * alpha)
    exp_x = (1.0 - psi11) * 0.0 + psi11 * 0.85
    exp_y = (1.0 - psi11) * 0.0 + psi11 * 0.10
    t5.add_gp_interpolated(
        f"GP_Cam(tau, alpha={alpha:.2f})",
        "X0",
        "X1",
        "L0",
        alpha=alpha,
        meas_dxy=(0.45 - exp_x, 0.70 - exp_y),
        sigmas=(0.04, 0.04),
    )
    t5.inspect_and_solve("TOY 5: Continuous-Time WNOA GP Factor at tau (Pulling Both Knots X0 and X1 via Hermite Weights)", rerun_rec=rerun_rec, stage_idx=5)


if __name__ == "__main__":
    main()
