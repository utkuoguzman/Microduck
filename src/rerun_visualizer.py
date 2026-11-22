"""Native Rerun Desktop (0.43.x) & Desktop Control Deck visualizer for Microduck.

Replaces browser-based visualizations with native GPU-accelerated Rerun views:
- "4 Layers of the Map" (3D Truncated 2DGS GaussianSplats3D, 0 triangles, plus
  individually toggleable GT/Stage1/Stage2/Stage3/PureICP trajectories & 2.5D layers)
- Head Camera RGB + Depth + Segmentation + VIO patches + VC4 optic flow + pose skeleton
- YOLO26 Window 1 (Metric Depth + Map 1) & Window 2 (Semantic + Map 2/3 + Ankle)
- Clickable D* Lite 2.5D top-down waypoint & costmap Spatial2DView
- Clickable Interactive Controls Spatial2DView polled via ViewerClient.get_selection()
- Multi-tab TimeSeriesViews (ATE, Photometric/Reproj/Scale, IMU/Gait Contacts)
- Telemetry Markdown summary & Event TextLog
- Companion zero-browser Tkinter NativeMicroduckControlDeck (keyboard hold-to-drive,
  click-anywhere 2D waypoint/ankle map, and selector for all RL Policy Zoo skills)
- Shared helpers for xgoduck_sim_and_hil and gtsam_toy_inspector Rerun views.
"""

from __future__ import annotations

import base64
import io
import math
import queue
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw
import rerun as rr
import rerun.blueprint as rrb

try:
    import rerun.experimental as rre
except Exception:  # pragma: no cover - optional in offline environments
    rre = None  # type: ignore[assignment]


SEMANTIC_CLASSES: List[Tuple[int, str, Tuple[int, int, int]]] = [
    (0, "flat", (52, 211, 153)),
    (1, "curb", (251, 191, 36)),
    (2, "step", (56, 189, 248)),
    (3, "obstacle", (244, 63, 94)),
    (4, "overhang", (192, 132, 252)),
    (5, "person", (249, 115, 22)),
    (6, "ankle_tag", (236, 72, 153)),
]

TRAJECTORY_STYLES: List[Tuple[str, str, Tuple[int, int, int], float]] = [
    ("gt_white", "White = Ground Truth", (255, 255, 255), 0.0085),
    ("stage1_vio_base", "Stage 1: VIO Base (Amber)", (245, 158, 11), 0.0050),
    ("stage2_dmvio_gp", "Stage 2: DM-VIO + GP (Magenta)", (244, 114, 182), 0.0055),
    ("stage3_gtsam_icp", "Stage 3: +GTSAM 2DGS-ICP (Cyan)", (34, 211, 238), 0.0070),
    ("pure_2dgs_icp", "Pure 2DGS-ICP Zero-VI (Green)", (74, 222, 128), 0.0055),
]

CELL_COLORS_RGBA: Dict[str, Tuple[int, int, int, int]] = {
    "flat": (52, 211, 153, 85),
    "curb": (251, 191, 36, 145),
    "step": (56, 189, 248, 165),
    "obstacle": (244, 63, 94, 175),
    "overhang": (192, 132, 252, 185),
}

# Declarative button layout rendered on the 960x520 Rerun Controls Spatial2DView
# and exposed as individually selectable Boxes2D under controls/btn/<action_id>.
CONTROL_BUTTON_SPECS: List[Tuple[str, str, str, Tuple[int, int, int, int], Tuple[int, int, int]]] = [
    # Row 1: Playback & Mode
    ("toggle_play", "Play / Pause [P]", "Playback", (16, 46, 170, 88), (16, 185, 129)),
    ("mode_base", "Mode: VIO Base", "Playback", (178, 46, 318, 88), (245, 158, 11)),
    ("mode_gp", "Mode: GP Full", "Playback", (326, 46, 466, 88), (244, 114, 182)),
    ("mode_both", "Mode: Split/All", "Playback", (474, 46, 614, 88), (56, 189, 248)),
    ("toggle_patrol", "Auto Patrol [B]", "Playback", (622, 46, 782, 88), (99, 102, 241)),
    ("toggle_headscan", "Head Scan", "Playback", (790, 46, 944, 88), (14, 165, 233)),
    # Row 2: Teleop Drive (also continuous via Native Deck WASD/Arrows)
    ("drive_fwd", "W  +Fwd", "Drive", (16, 102, 124, 144), (34, 197, 94)),
    ("drive_back", "S  -Back", "Drive", (132, 102, 240, 144), (245, 158, 11)),
    ("drive_left", "A  +StrafeL", "Drive", (248, 102, 356, 144), (56, 189, 248)),
    ("drive_right", "D  -StrafeR", "Drive", (364, 102, 472, 144), (56, 189, 248)),
    ("turn_left", "Q  +YawL", "Drive", (480, 102, 588, 144), (168, 85, 247)),
    ("turn_right", "E  -YawR", "Drive", (596, 102, 704, 144), (168, 85, 247)),
    ("head_left", "J Head L", "Drive", (712, 102, 790, 144), (100, 116, 139)),
    ("head_right", "L Head R", "Drive", (798, 102, 872, 144), (100, 116, 139)),
    ("drive_stop", "SPACE Stop", "Drive", (880, 102, 944, 144), (239, 68, 68)),
    # Row 3: Waypoints, Ankle Mother Tag & Perception
    ("wp_goal", "WP: Goal (0.85,-0.70)", "Nav", (16, 158, 168, 200), (234, 179, 8)),
    ("wp_steps", "WP: Steps (0.82,-0.42)", "Nav", (176, 158, 328, 200), (56, 189, 248)),
    ("wp_home", "WP: Home (0.00,-0.70)", "Nav", (336, 158, 488, 200), (148, 163, 184)),
    ("toggle_follow_ankle", "Follow Ankle [F]", "Nav", (496, 158, 646, 200), (236, 72, 153)),
    ("toggle_ankle_walk", "Ankle Walk [V]", "Nav", (654, 158, 796, 200), (217, 70, 239)),
    ("ankle_visible", "Ankle Vis", "Nav", (804, 158, 872, 200), (16, 185, 129)),
    ("ankle_occlude", "Occlude", "Nav", (880, 158, 944, 200), (249, 115, 22)),
    # Row 4: Party Tricks, DfD, Map3 & Filament/Visual Toggles
    ("trigger_dfd", "2-Step DfD [U]", "Vision", (16, 214, 144, 256), (139, 92, 246)),
    ("bump_map3", "Map3 Bump [I]", "Vision", (152, 214, 280, 256), (244, 63, 94)),
    ("look_up_hug", "Hug Imprint", "Party", (288, 214, 412, 256), (236, 72, 153)),
    ("look_up_no_pose", "Stranger Alert", "Party", (420, 214, 548, 256), (249, 115, 22)),
    ("cut_it_out", "Cut It Out!", "Party", (556, 214, 672, 256), (16, 185, 129)),
    ("fil_shadows", "Shadows", "Visual", (680, 214, 742, 256), (71, 85, 105)),
    ("fil_reflect", "Reflect", "Visual", (750, 214, 812, 256), (71, 85, 105)),
    ("fil_postfx", "PostFX", "Visual", (820, 214, 880, 256), (71, 85, 105)),
    ("fil_haze", "Haze", "Visual", (888, 214, 944, 256), (71, 85, 105)),
    # Row 5: RL Policy Zoo Skills (first band)
    ("rl_xgoduck_walk", "RL: xgoduck_walk [C]", "RL", (16, 274, 186, 318), (6, 182, 212)),
    ("rl_getup", "RL: getup", "RL", (194, 274, 310, 318), (34, 197, 94)),
    ("rl_moonwalk", "RL: moonwalk", "RL", (318, 274, 444, 318), (168, 85, 247)),
    ("rl_groove_dance", "RL: groove_dance", "RL", (452, 274, 594, 318), (236, 72, 153)),
    ("rl_dance_120bpm", "RL: dance_120bpm", "RL", (602, 274, 746, 318), (244, 114, 182)),
    ("rl_happy_hop", "RL: happy_hop", "RL", (754, 274, 944, 318), (250, 204, 21)),
    # Row 6: RL Policy Zoo Skills (second band)
    ("rl_peck_seeds", "RL: peck_seeds", "RL", (16, 328, 174, 372), (245, 158, 11)),
    ("rl_play_dead", "RL: play_dead", "RL", (182, 328, 336, 372), (148, 163, 184)),
    ("rl_pick", "RL: pick", "RL", (344, 328, 474, 372), (56, 189, 248)),
    ("rl_ballkick_right", "RL: ballkick_right", "RL", (482, 328, 668, 372), (249, 115, 22)),
    ("rl_ballkick_left", "RL: ballkick_left", "RL", (676, 328, 852, 372), (249, 115, 22)),
    ("rl_clear", "RL: Idle/Clear", "RL", (860, 328, 944, 372), (100, 116, 139)),
]


def _rotmats_to_quat_xyzw(R: np.ndarray) -> np.ndarray:
    """Convert `(..., 3, 3)` right-handed rotation matrices to `[x, y, z, w]` quaternions."""
    Rm = np.asarray(R, dtype=np.float64)
    single = Rm.ndim == 2
    if single:
        Rm = Rm[None, :, :]
    n = Rm.shape[0]
    q = np.zeros((n, 4), dtype=np.float64)
    tr = Rm[:, 0, 0] + Rm[:, 1, 1] + Rm[:, 2, 2]

    m0 = tr > 0.0
    if np.any(m0):
        s = np.sqrt(np.maximum(1.0 + tr[m0], 1e-12)) * 2.0
        q[m0, 3] = 0.25 * s
        q[m0, 0] = (Rm[m0, 2, 1] - Rm[m0, 1, 2]) / s
        q[m0, 1] = (Rm[m0, 0, 2] - Rm[m0, 2, 0]) / s
        q[m0, 2] = (Rm[m0, 1, 0] - Rm[m0, 0, 1]) / s

    m1 = (~m0) & (Rm[:, 0, 0] > Rm[:, 1, 1]) & (Rm[:, 0, 0] > Rm[:, 2, 2])
    if np.any(m1):
        s = np.sqrt(np.maximum(1.0 + Rm[m1, 0, 0] - Rm[m1, 1, 1] - Rm[m1, 2, 2], 1e-12)) * 2.0
        q[m1, 3] = (Rm[m1, 2, 1] - Rm[m1, 1, 2]) / s
        q[m1, 0] = 0.25 * s
        q[m1, 1] = (Rm[m1, 0, 1] + Rm[m1, 1, 0]) / s
        q[m1, 2] = (Rm[m1, 0, 2] + Rm[m1, 2, 0]) / s

    m2 = (~m0) & (~m1) & (Rm[:, 1, 1] > Rm[:, 2, 2])
    if np.any(m2):
        s = np.sqrt(np.maximum(1.0 + Rm[m2, 1, 1] - Rm[m2, 0, 0] - Rm[m2, 2, 2], 1e-12)) * 2.0
        q[m2, 3] = (Rm[m2, 0, 2] - Rm[m2, 2, 0]) / s
        q[m2, 0] = (Rm[m2, 0, 1] + Rm[m2, 1, 0]) / s
        q[m2, 1] = 0.25 * s
        q[m2, 2] = (Rm[m2, 1, 2] + Rm[m2, 2, 1]) / s

    m3 = (~m0) & (~m1) & (~m2)
    if np.any(m3):
        s = np.sqrt(np.maximum(1.0 + Rm[m3, 2, 2] - Rm[m3, 0, 0] - Rm[m3, 1, 1], 1e-12)) * 2.0
        q[m3, 3] = (Rm[m3, 1, 0] - Rm[m3, 0, 1]) / s
        q[m3, 0] = (Rm[m3, 0, 2] + Rm[m3, 2, 0]) / s
        q[m3, 1] = (Rm[m3, 1, 2] + Rm[m3, 2, 1]) / s
        q[m3, 2] = 0.25 * s

    norms = np.linalg.norm(q, axis=1, keepdims=True)
    norms = np.where(norms < 1e-9, 1.0, norms)
    out = (q / norms).astype(np.float32)
    return out[0] if single else out


def _surfels_to_quaternions_xyzw(normals: np.ndarray, tangents_u: np.ndarray) -> np.ndarray:
    """Build `[x, y, z, w]` frame quaternions aligned to `(tangent_u, tangent_v, normal)`."""
    n = normals.shape[0]
    if n == 0:
        return np.zeros((0, 4), dtype=np.float32)

    u = np.asarray(tangents_u, dtype=np.float64)
    nv = np.asarray(normals, dtype=np.float64)

    n_norm = np.linalg.norm(nv, axis=1, keepdims=True)
    bad_n = n_norm[:, 0] < 1e-6
    if np.any(bad_n):
        nv[bad_n] = np.array([0.0, 0.0, 1.0])
        n_norm[bad_n] = 1.0
    nv = nv / n_norm

    # Gram-Schmidt orthogonalize u against n, falling back where nearly parallel.
    u = u - np.sum(u * nv, axis=1, keepdims=True) * nv
    u_norm = np.linalg.norm(u, axis=1, keepdims=True)
    bad_u = u_norm[:, 0] < 1e-5
    if np.any(bad_u):
        fallback = np.where(np.abs(nv[bad_u, 2:3]) < 0.85, np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]))
        u_fb = np.cross(nv[bad_u], fallback)
        u[bad_u] = u_fb
        u_norm[bad_u] = np.linalg.norm(u_fb, axis=1, keepdims=True)
    u = u / np.maximum(u_norm, 1e-9)
    v = np.cross(nv, u)

    R = np.stack([u, v, nv], axis=2)  # columns are local (x, y, z) -> (u, v, normal)
    return _rotmats_to_quat_xyzw(R)


def _decode_b64_rgb(b64_str: str) -> Optional[np.ndarray]:
    """Decode a base64 PNG/JPEG string into an `HxWx3 uint8` RGB array."""
    if not b64_str:
        return None
    raw = b64_str.split(",", 1)[1] if "," in b64_str else b64_str
    img = Image.open(io.BytesIO(base64.b64decode(raw))).convert("RGB")
    return np.asarray(img, dtype=np.uint8)


def _action_active(action_id: str, teleop_state: Dict[str, Any]) -> bool:
    """Return True when the given Rerun control button corresponds to an active toggle."""
    mode = str(teleop_state.get("view_mode", "both"))
    fil = teleop_state.get("filament_opts", {}) or {}
    rl_skill = str(teleop_state.get("rl_skill", ""))
    mapping = {
        "toggle_play": not bool(teleop_state.get("paused", False)),
        "mode_base": mode == "base",
        "mode_gp": mode == "gp",
        "mode_both": mode == "both",
        "toggle_patrol": bool(teleop_state.get("patrol", False)),
        "toggle_headscan": bool(teleop_state.get("auto_head", False)),
        "toggle_follow_ankle": bool(teleop_state.get("follow_ankle", False)),
        "toggle_ankle_walk": bool(teleop_state.get("ankle_auto_walk", False)),
        "fil_shadows": bool(fil.get("shadows", True)),
        "fil_reflect": bool(fil.get("reflections", True)),
        "fil_postfx": bool(fil.get("post_processing", fil.get("postfx", True))),
        "fil_haze": bool(fil.get("haze", False)),
    }
    if action_id in mapping:
        return mapping[action_id]
    if action_id.startswith("rl_") and action_id != "rl_clear":
        return rl_skill == action_id[3:]
    return False


class MicroduckRerunVisualizer:
    """Real-time Rerun 0.43.x visualizer + clickable control & waypoint poller."""

    GRID_N = 12
    SPAN_M = 2.40

    def __init__(
        self,
        app_id: str = "microduck_slam_v2",
        *,
        spawn: bool = True,
        port: int = 9876,
        save_rrd_path: Optional[Path] = None,
        on_action: Optional[Callable[[str, Optional[Dict[str, Any]]], None]] = None,
        recording_id: Optional[str] = None,
    ) -> None:
        self.app_id = app_id
        self.port = int(port)
        self.save_rrd_path = Path(save_rrd_path) if save_rrd_path else None
        self.on_action = on_action

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._client: Any = None
        self._clear_sel_cmd: Optional[str] = None
        self._last_selected_key: Optional[Tuple[str, Optional[int]]] = None
        self._last_teleop_sig: Optional[Tuple[Any, ...]] = None
        self._last_dstar_center: Tuple[float, float] = (0.0, -0.7)
        self._grid_boxes_logged = False
        self._controls_boxes_logged = False
        self._poller_thread: Optional[threading.Thread] = None

        self.trajectories: Dict[str, List[List[float]]] = {k: [] for k, _, _, _ in TRAJECTORY_STYLES}

        self.rec = rr.RecordingStream(app_id, recording_id=recording_id)
        self.blueprint = self.build_blueprint()

        if self.save_rrd_path is not None:
            self.save_rrd_path.parent.mkdir(parents=True, exist_ok=True)
            rr.save(str(self.save_rrd_path), default_blueprint=self.blueprint, recording=self.rec)

        if spawn:
            rr.spawn(
                port=self.port,
                connect=True,
                hide_welcome_screen=True,
                default_blueprint=self.blueprint,
                recording=self.rec,
            )
            self._init_viewer_client()

        self._log_static_setup()

    def reset_live_trajectories(self) -> None:
        """Clear accumulated trajectory polylines before streaming live MuJoCo frames."""
        with self._lock:
            self.trajectories = {k: [] for k, _, _, _ in TRAJECTORY_STYLES}

    def log_world_landmarks(self, landmarks: List[Dict[str, Any]]) -> None:
        """Log static 3D arena landmarks into `world/landmarks`."""
        if not landmarks:
            return
        centers, sizes, labels = [], [], []
        for lm in landmarks:
            lx = float(lm.get("x", 0.0))
            ly = float(lm.get("y", 0.0))
            zt = float(lm.get("z_top", 0.35))
            centers.append([lx, ly, 0.5 * zt])
            sizes.append([0.09, 0.09, zt])
            labels.append(str(lm.get("name", f"Landmark_{lm.get('id', '')}")))
        rr.log(
            "world/landmarks",
            rr.Boxes3D(
                centers=np.array(centers, dtype=np.float32),
                sizes=np.array(sizes, dtype=np.float32),
                labels=labels,
                colors=[[56, 189, 248, 160]],
                fill_mode="MajorWireframe",
            ),
            static=True,
            recording=self.rec,
        )

    @staticmethod
    def build_blueprint() -> rrb.Blueprint:
        """Construct the multi-panel Rerun Blueprint mirroring all Microduck views."""
        map_layers = rrb.Spatial3DView(
            name="4 Layers of the Map",
            origin="world",
            background=[8, 12, 22],
            line_grid=rrb.LineGrid3D(spacing=0.25, color=[42, 56, 82, 130]),
        )
        dstar_view = rrb.Spatial2DView(
            name="D* Lite 2.5D Costmap (Click Waypoint)",
            origin="dstar_grid",
            background=[7, 12, 22],
            visual_bounds=rrb.VisualBounds2D(x_range=[0.0, 480.0], y_range=[0.0, 480.0]),
        )
        ts_ate = rrb.TimeSeriesView(
            name="ATE Error (m)",
            origin="metrics/ate",
            axis_y=rrb.ScalarAxis(range=[0.0, 0.5]),
        )
        ts_vio = rrb.TimeSeriesView(
            name="VIO Scale, Photo & Reproj",
            origin="metrics/vio",
        )
        ts_imu = rrb.TimeSeriesView(
            name="IMU Yaw, Roll & Contacts",
            origin="metrics/imu",
        )
        ts_perc = rrb.TimeSeriesView(
            name="YOLO26, DfD & GTSAM",
            origin="metrics/perception",
        )
        head_cam = rrb.Spatial2DView(
            name="Head Camera + VIO / Flow / Depth / Sem",
            origin="camera",
            visual_bounds=rrb.VisualBounds2D(x_range=[0.0, 160.0], y_range=[0.0, 120.0]),
            overrides={
                "camera/rgb_rolling_shutter": rrb.EntityBehavior(visible=False),
                "camera/ewa_surfels": rrb.EntityBehavior(visible=False),
            },
        )
        win_depth = rrb.Spatial2DView(
            name="YOLO26 Win 1 (Depth + Map 1)",
            origin="windows/depth_win",
        )
        win_sem = rrb.Spatial2DView(
            name="YOLO26 Win 2 (Sem + Map 2/3 + Ankle)",
            origin="windows/sem_win",
        )
        controls_view = rrb.Spatial2DView(
            name="Interactive Controls (Click Tiles)",
            origin="controls",
            background=[11, 17, 30],
            visual_bounds=rrb.VisualBounds2D(x_range=[0.0, 960.0], y_range=[0.0, 450.0]),
        )
        summary_doc = rrb.TextDocumentView(
            name="Telemetry & Stage RMSE",
            origin="telemetry/summary",
        )
        event_log = rrb.TextLogView(
            name="Event & Action Log",
            origin="telemetry/log",
        )

        left_col = rrb.Vertical(
            rrb.Tabs(map_layers, dstar_view, name="Spatial Maps"),
            rrb.Tabs(ts_ate, ts_vio, ts_imu, ts_perc, name="Real-Time Telemetry Plots"),
            row_shares=[0.68, 0.32],
        )
        right_col = rrb.Vertical(
            rrb.Tabs(head_cam, win_depth, win_sem, name="Head Perception"),
            controls_view,
            rrb.Tabs(summary_doc, event_log, name="Status & Logs"),
            row_shares=[0.36, 0.38, 0.26],
        )
        return rrb.Blueprint(
            rrb.Horizontal(left_col, right_col, column_shares=[0.57, 0.43]),
            rrb.BlueprintPanel(expanded=True),
            rrb.SelectionPanel(expanded=False),
            rrb.TimePanel(expanded=True),
        )

    def _init_viewer_client(self) -> None:
        if rre is None or self.on_action is None:
            return
        self._poller_thread = threading.Thread(
            target=self._poll_viewer_selection_loop,
            name="rerun-selection-poller",
            daemon=True,
        )
        self._poller_thread.start()

    def _poll_viewer_selection_loop(self) -> None:
        url = f"rerun+http://127.0.0.1:{self.port}/proxy"
        deadline = time.perf_counter() + 15.0
        while not self._stop_event.is_set() and self._client is None:
            try:
                self._client = rre.ViewerClient.connect(url)
                # Confirm RPC readiness and discover optional selection-clearing command.
                cmds = self._client.list_commands()
                for c in cmds:
                    cid = str(getattr(c, "id", "")).lower()
                    if "clear" in cid and "select" in cid:
                        self._clear_sel_cmd = str(c.id)
                        break
            except Exception as exc:
                self._client = None
                if time.perf_counter() >= deadline:
                    self.log_event(f"ViewerClient connect timed out ({url}): {exc}", level="WARN")
                    return
                time.sleep(0.5)

        while not self._stop_event.is_set():
            try:
                if self._client is None:
                    break
                sel = self._client.get_selection()
                items = getattr(sel, "items", []) or []
                if items:
                    first = items[0]
                    ep = getattr(first, "entity_path", "")
                    inst = getattr(first, "instance", None)
                    ep_norm = "/" + str(ep).lstrip("/")
                    key = (ep_norm, inst)
                    if key != self._last_selected_key:
                        self._last_selected_key = key
                        dispatched = self._handle_entity_selection(ep_norm)
                        if dispatched and self._clear_sel_cmd is not None:
                            try:
                                self._client.run_command(self._clear_sel_cmd)
                                self._last_selected_key = None
                            except Exception:
                                pass
                else:
                    self._last_selected_key = None
            except Exception:
                pass
            time.sleep(0.08)

    def _handle_entity_selection(self, ep_norm: str) -> bool:
        if self.on_action is None:
            return False
        if ep_norm.startswith("/controls/btn/"):
            action_id = ep_norm[len("/controls/btn/") :]
            if action_id:
                self.log_event(f"Rerun click -> {action_id}", level="INFO")
                self.on_action(action_id, None)
                return True
        if ep_norm.startswith("/dstar_grid/waypoints/cell_"):
            tag = ep_norm[len("/dstar_grid/waypoints/cell_") :]
            parts = tag.split("_")
            if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                gx, gy = int(parts[0]), int(parts[1])
                cx, cy = self._last_dstar_center
                half = 0.5 * self.SPAN_M
                cell_m = self.SPAN_M / float(self.GRID_N)
                wx = cx - half + (gx + 0.5) * cell_m
                wy = cy + half - (gy + 0.5) * cell_m
                self.log_event(f"Rerun D* grid click -> goal=({wx:.2f}, {wy:.2f})", level="INFO")
                self.on_action("set_waypoint", {"x": round(wx, 3), "y": round(wy, 3)})
                return True
        return False

    def close(self) -> None:
        self._stop_event.set()
        if self._poller_thread is not None and self._poller_thread.is_alive():
            self._poller_thread.join(timeout=0.5)

    def _log_static_setup(self) -> None:
        rec = self.rec
        rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True, recording=rec)
        rr.log(
            "world/camera/rgb",
            rr.Pinhole(
                resolution=[160, 120],
                focal_length=[160.0, 160.0],
                principal_point=[80.0, 60.0],
                camera_xyz=rr.ViewCoordinates.RUB,
                image_plane_distance=0.14,
                color=[56, 189, 248],
                line_width=0.004,
            ),
            static=True,
            recording=rec,
        )
        rr.log(
            "camera",
            rr.AnnotationContext([rr.AnnotationInfo(id=cid, label=lbl, color=col) for cid, lbl, col in SEMANTIC_CLASSES]),
            static=True,
            recording=rec,
        )
        # Series styling for clean legend and line colors
        series_defs = [
            ("metrics/ate/gt_norm_m", [255, 255, 255], 1.5, "White GT ||p||"),
            ("metrics/ate/stage1_vio_base_m", [245, 158, 11], 2.0, "Stage 1 VIO Base"),
            ("metrics/ate/stage2_dmvio_gp_m", [244, 114, 182], 2.0, "Stage 2 DM-VIO+GP"),
            ("metrics/ate/stage3_gtsam_icp_m", [34, 211, 238], 2.6, "Stage 3 +GTSAM 2DGS-ICP"),
            ("metrics/ate/pure_2dgs_icp_m", [74, 222, 128], 2.0, "Pure 2DGS-ICP"),
            ("metrics/vio/scale_base", [245, 158, 11], 1.8, "Scale Base"),
            ("metrics/vio/scale_gp", [56, 189, 248], 2.2, "Scale GP"),
            ("metrics/vio/photo_rmse_base", [251, 146, 60], 1.6, "Photo RMSE Base"),
            ("metrics/vio/photo_rmse_gp", [244, 114, 182], 1.8, "Photo RMSE GP"),
            ("metrics/vio/reproj_px_base", [234, 179, 8], 1.6, "Reproj Base (px)"),
            ("metrics/vio/reproj_px_gp", [34, 211, 238], 1.8, "Reproj GP (px)"),
            ("metrics/imu/cam_yaw_deg", [56, 189, 248], 2.0, "Yaw (deg)"),
            ("metrics/imu/roll_deg", [251, 191, 36], 1.8, "Roll (deg)"),
            ("metrics/imu/left_contact", [52, 211, 153], 2.0, "Left Contact"),
            ("metrics/imu/right_contact", [236, 72, 153], 2.0, "Right Contact"),
            ("metrics/imu/fk_slip_mps", [244, 63, 94], 1.8, "FK Slip (m/s)"),
            ("metrics/perception/yolo26_infer_ms", [56, 189, 248], 2.0, "YOLO26 Infer (ms)"),
            ("metrics/perception/dstar_plan_ms", [250, 204, 21], 1.8, "D* Lite Plan (ms)"),
            ("metrics/perception/dfd_lut_mae_cm", [245, 158, 11], 1.8, "DfD LUT MAE (cm)"),
            ("metrics/perception/dfd_fused_mae_cm", [52, 211, 153], 2.2, "DfD Fused MAE (cm)"),
            ("metrics/perception/gtsam_icp_ms", [192, 132, 252], 1.8, "GTSAM ICP (ms)"),
        ]
        for path, col, w, name in series_defs:
            rr.log(path, rr.SeriesLines(colors=[col], widths=[w], names=[name]), static=True, recording=rec)

        self._log_static_controls_and_grid_boxes()
        self.update_controls_panel({})

    def _log_static_controls_and_grid_boxes(self) -> None:
        rec = self.rec
        if not self._controls_boxes_logged:
            for action_id, label, _cat, (x0, y0, x1, y1), col in CONTROL_BUTTON_SPECS:
                rr.log(
                    f"controls/btn/{action_id}",
                    rr.Boxes2D(
                        mins=[[float(x0), float(y0)]],
                        sizes=[[float(x1 - x0), float(y1 - y0)]],
                        colors=[[col[0], col[1], col[2], 140]],
                        labels=[label],
                        show_labels=False,
                        draw_order=10.0,
                    ),
                    static=True,
                    recording=rec,
                )
            self._controls_boxes_logged = True

        if not self._grid_boxes_logged:
            step = 480.0 / float(self.GRID_N)
            for gy in range(self.GRID_N):
                for gx in range(self.GRID_N):
                    rr.log(
                        f"dstar_grid/waypoints/cell_{gx}_{gy}",
                        rr.Boxes2D(
                            mins=[[gx * step + 1.0, gy * step + 1.0]],
                            sizes=[[step - 2.0, step - 2.0]],
                            colors=[[56, 189, 248, 28]],
                            show_labels=False,
                            draw_order=5.0,
                        ),
                        static=True,
                        recording=rec,
                    )
            self._grid_boxes_logged = True

    def log_event(self, text: str, level: str = "INFO") -> None:
        rr.log("telemetry/log", rr.TextLog(str(text), level=level), recording=self.rec)

    def update_controls_panel(self, teleop_state: Dict[str, Any], status_line: str = "") -> None:
        """Render the visual tile background underneath clickable controls/btn/* Boxes2D."""
        sig = (
            bool(teleop_state.get("paused", False)),
            str(teleop_state.get("view_mode", "both")),
            bool(teleop_state.get("patrol", False)),
            bool(teleop_state.get("auto_head", False)),
            bool(teleop_state.get("follow_ankle", False)),
            bool(teleop_state.get("ankle_auto_walk", False)),
            str(teleop_state.get("rl_skill", "")),
            tuple(sorted((teleop_state.get("filament_opts", {}) or {}).items())),
            round(float(teleop_state.get("vx", 0.0)), 2),
            round(float(teleop_state.get("vy", 0.0)), 2),
            round(float(teleop_state.get("wz", 0.0)), 2),
            status_line,
        )
        if sig == self._last_teleop_sig:
            return
        self._last_teleop_sig = sig

        W, H = 960, 450
        img = Image.new("RGB", (W, H), (11, 17, 30))
        draw = ImageDraw.Draw(img)
        draw.rectangle([0, 0, W, 34], fill=(17, 28, 51))
        draw.text(
            (14, 10),
            "MICRODUCK NATIVE RERUN CONTROLS  |  Click any tile below to fire action (or use Native Control Deck for WASD/31 RL skills)",
            fill=(56, 189, 248),
        )

        for action_id, label, _cat, (x0, y0, x1, y1), col in CONTROL_BUTTON_SPECS:
            active = _action_active(action_id, teleop_state)
            fill_col = (
                int(col[0] * 0.42 + 12),
                int(col[1] * 0.42 + 16),
                int(col[2] * 0.42 + 24),
            ) if active else (24, 34, 54)
            outline_col = (255, 255, 255) if active else col
            draw.rounded_rectangle([x0, y0, x1, y1], radius=6, fill=fill_col, outline=outline_col, width=2)
            draw.text((x0 + 8, y0 + 14), label, fill=(248, 250, 252) if active else (203, 213, 225))

        vx = float(teleop_state.get("vx", 0.0))
        vy = float(teleop_state.get("vy", 0.0))
        wz = float(teleop_state.get("wz", 0.0))
        hy = float(teleop_state.get("head_yaw", 0.0))
        wp_x = float(teleop_state.get("wp_x", 0.0))
        wp_y = float(teleop_state.get("wp_y", -0.70))
        ax = float(teleop_state.get("ankle_x", 0.74))
        ay = float(teleop_state.get("ankle_y", -0.78))
        rl = str(teleop_state.get("rl_skill", "")) or "idle"
        footer = (
            f"Cmd: vx={vx:+.2f} vy={vy:+.2f} wz={wz:+.2f} headYaw={hy:+.2f}  |  "
            f"WP=({wp_x:+.2f},{wp_y:+.2f})  |  Ankle=({ax:+.2f},{ay:+.2f})  |  RL={rl}"
        )
        draw.rectangle([16, 386, W - 16, 434], fill=(17, 25, 42), outline=(51, 65, 85))
        draw.text((26, 396), footer, fill=(148, 163, 184))
        if status_line:
            draw.text((26, 414), status_line[:120], fill=(74, 222, 128))

        rr.log("controls/panel_bg", rr.Image(np.asarray(img, dtype=np.uint8)), static=True, recording=self.rec)

    def _log_2dgs_surfels(self, surfels: List[Dict[str, Any]]) -> None:
        if not surfels:
            return
        n = len(surfels)
        centers = np.empty((n, 3), dtype=np.float32)
        normals = np.empty((n, 3), dtype=np.float32)
        tangents = np.empty((n, 3), dtype=np.float32)
        scales = np.empty((n, 3), dtype=np.float32)
        colors = np.empty((n, 4), dtype=np.uint8)

        for i, sf in enumerate(surfels):
            centers[i] = sf["xyz"]
            normals[i] = sf.get("normal", (0.0, 0.0, 1.0))
            tangents[i] = sf.get("tangent_u", (1.0, 0.0, 0.0))
            suv = sf.get("sigma_uv", (0.015, 0.015))
            su = max(0.004, min(0.085, float(suv[0])))
            sv = max(0.004, min(0.085, float(suv[1])))
            scales[i] = (su, sv, 0.0022)
            rgb = sf.get("rgb", (160, 175, 195))
            op = int(max(45, min(255, round(float(sf.get("opacity", 0.9)) * 255.0))))
            colors[i] = (int(rgb[0]), int(rgb[1]), int(rgb[2]), op)

        quats = _surfels_to_quaternions_xyzw(normals, tangents)
        rr.log(
            "world/map/surfels",
            rr.GaussianSplats3D(
                centers=centers,
                scales=scales,
                quaternions=quats,
                colors=colors,
            ),
            recording=self.rec,
        )

    def _log_ring_map_layers(self, rm: Dict[str, Any], kf_dict: Dict[str, Any]) -> None:
        cells = rm.get("cells", []) or []
        by_cls: Dict[str, List[Dict[str, Any]]] = {k: [] for k in CELL_COLORS_RGBA}
        overhang_pts: List[List[float]] = []
        for c in cells:
            cls = str(c.get("cls", "flat"))
            by_cls.setdefault(cls, []).append(c)
            if c.get("overhang"):
                z_oh = c["z_obs_max"] if c.get("z_obs_max") is not None else c["z"]
                overhang_pts.append([float(c["x"]), float(c["y"]), float(z_oh)])

        for cls, col_rgba in CELL_COLORS_RGBA.items():
            sub = by_cls.get(cls, [])
            if not sub:
                continue
            centers = np.array([[float(c["x"]), float(c["y"]), float(c["z"])] for c in sub], dtype=np.float32)
            sizes = np.array(
                [
                    [
                        0.075,
                        0.075,
                        max(
                            0.012,
                            float(c["z_obs_max"] if c.get("z_obs_max") is not None else c["z"])
                            - float(c["z_floor"] if c.get("z_floor") is not None else c["z"]),
                        ),
                    ]
                    for c in sub
                ],
                dtype=np.float32,
            )
            rr.log(
                f"world/map/cells_{cls}",
                rr.Boxes3D(centers=centers, sizes=sizes, colors=[col_rgba], fill_mode="MajorWireframe"),
                recording=self.rec,
            )

        if overhang_pts:
            rr.log(
                "world/map/overhang_clearance",
                rr.Points3D(positions=np.array(overhang_pts, dtype=np.float32), radii=0.018, colors=[[192, 132, 252, 220]]),
                recording=self.rec,
            )

        # Layer 2: Dynamic 2.5D Moving Obstacles
        dyn_cells = rm.get("dynamic_cells_25d", []) or []
        if dyn_cells:
            d_pos = np.array([[float(d["x"]), float(d["y"]), float(d["z"]) + 0.06] for d in dyn_cells], dtype=np.float32)
            d_vec = np.array([[float(d.get("vx", 0.0)) * 0.25, float(d.get("vy", 0.0)) * 0.25, 0.0] for d in dyn_cells], dtype=np.float32)
            rr.log(
                "world/map/dynamic_25d_cells",
                rr.Boxes3D(centers=d_pos, half_sizes=[[0.045, 0.045, 0.06]], colors=[[249, 115, 22, 185]]),
                recording=self.rec,
            )
            rr.log(
                "world/map/dynamic_25d_vel",
                rr.Arrows3D(origins=d_pos, vectors=d_vec, radii=0.005, colors=[[251, 146, 60]]),
                recording=self.rec,
            )

        # Layer 3: Obstacle Map 3 (Outlier / Ambiguous Unresolved Surfels)
        obs3 = rm.get("obstacle_map3_cells", []) or []
        if obs3:
            o_pos = np.array([[float(o["x"]), float(o["y"]), float(o["z"]) + 0.04] for o in obs3], dtype=np.float32)
            rr.log(
                "world/map/map3_unresolved",
                rr.Points3D(positions=o_pos, radii=0.016, colors=[[244, 63, 94, 210]]),
                recording=self.rec,
            )

        # Planned D* Lite 3D path
        path_xyz = rm.get("planned_path_xyz", []) or []
        if len(path_xyz) >= 2:
            rr.log(
                "world/trajectories/planned_path",
                rr.LineStrips3D([np.array(path_xyz, dtype=np.float32)], radii=0.007, colors=[[250, 204, 21]]),
                recording=self.rec,
            )

        # Dynamic 3D person / ankle tag detections
        dyn_objs = (kf_dict.get("yolo26_flame") or {}).get("dynamic_objects", []) or []
        if dyn_objs:
            obj_c, obj_s, obj_lbl = [], [], []
            for ob in dyn_objs:
                pos = ob.get("pos_xyz") or ob.get("xyz")
                sz = ob.get("size_xyz", [0.18, 0.18, 0.35])
                if pos:
                    obj_c.append([float(v) for v in pos])
                    obj_s.append([float(v) for v in sz])
                    obj_lbl.append(str(ob.get("cls", ob.get("label", "dyn"))))
            if obj_c:
                rr.log(
                    "world/dynamic_objects",
                    rr.Boxes3D(
                        centers=np.array(obj_c, dtype=np.float32),
                        sizes=np.array(obj_s, dtype=np.float32),
                        labels=obj_lbl,
                        colors=[[236, 72, 153, 210]],
                    ),
                    recording=self.rec,
                )

    def _log_dstar_2d_costmap(
        self,
        rm: Dict[str, Any],
        duck_xy: Sequence[float],
        teleop_state: Dict[str, Any],
    ) -> None:
        wb = rm.get("window_bounds_xy", [duck_xy[0] - 1.2, duck_xy[0] + 1.2, duck_xy[1] - 1.2, duck_xy[1] + 1.2])
        cx = 0.5 * (float(wb[0]) + float(wb[1]))
        cy = 0.5 * (float(wb[2]) + float(wb[3]))
        self._last_dstar_center = (cx, cy)

        S = 480
        half = 0.5 * self.SPAN_M
        scale = S / self.SPAN_M

        def w2p(wx: float, wy: float) -> Tuple[float, float]:
            px = (wx - (cx - half)) * scale
            py = ((cy + half) - wy) * scale
            return px, py

        img = Image.new("RGB", (S, S), (7, 12, 22))
        draw = ImageDraw.Draw(img)

        # Draw elevation/costmap cells
        for c in rm.get("cells", []) or []:
            px, py = w2p(float(c["x"]), float(c["y"]))
            cls = str(c.get("cls", "flat"))
            rgb = CELL_COLORS_RGBA.get(cls, (52, 211, 153, 85))[:3]
            r = 8
            draw.rectangle([px - r, py - r, px + r, py + r], fill=(rgb[0] // 2, rgb[1] // 2, rgb[2] // 2), outline=rgb)

        for d in rm.get("dynamic_cells_25d", []) or []:
            px, py = w2p(float(d["x"]), float(d["y"]))
            draw.ellipse([px - 9, py - 9, px + 9, py + 9], fill=(124, 45, 18), outline=(249, 115, 22))

        for o in rm.get("obstacle_map3_cells", []) or []:
            px, py = w2p(float(o["x"]), float(o["y"]))
            draw.rectangle([px - 6, py - 6, px + 6, py + 6], outline=(244, 63, 94), width=2)

        path_xyz = rm.get("planned_path_xyz", []) or []
        if len(path_xyz) >= 2:
            pts = [w2p(float(p[0]), float(p[1])) for p in path_xyz]
            draw.line(pts, fill=(250, 204, 21), width=4)

        dx, dy = w2p(float(duck_xy[0]), float(duck_xy[1]))
        draw.ellipse([dx - 10, dy - 10, dx + 10, dy + 10], fill=(34, 211, 238), outline=(255, 255, 255), width=2)

        wp_x = float(teleop_state.get("wp_x", cx))
        wp_y = float(teleop_state.get("wp_y", cy))
        gx, gy = w2p(wp_x, wp_y)
        draw.ellipse([gx - 8, gy - 8, gx + 8, gy + 8], fill=(250, 204, 21), outline=(255, 255, 255), width=2)

        ankle = rm.get("ankle_tag", {}) or {}
        if ankle.get("has_ever_seen", False):
            ap = ankle.get("last_world_xyz", [teleop_state.get("ankle_x", 0.74), teleop_state.get("ankle_y", -0.78), 0.1])
            ax, ay = w2p(float(ap[0]), float(ap[1]))
            draw.ellipse([ax - 8, ay - 8, ax + 8, ay + 8], fill=(236, 72, 153), outline=(255, 255, 255), width=2)

        draw.text((10, 8), f"D* Lite Costmap (center={cx:+.2f},{cy:+.2f}) | Click any cell to set Goal", fill=(203, 213, 225))
        rr.log("dstar_grid/costmap", rr.Image(np.asarray(img, dtype=np.uint8)), recording=self.rec)

    def _log_camera_and_perception(self, kf_dict: Dict[str, Any], y26: Dict[str, Any], rm: Dict[str, Any]) -> None:
        rec = self.rec
        img_clean = kf_dict.get("_rgb_array")
        if img_clean is None:
            img_clean = _decode_b64_rgb(str(kf_dict.get("img_clean_b64") or kf_dict.get("img_rs_b64") or ""))
        if img_clean is not None:
            img_u8 = np.asarray(img_clean, dtype=np.uint8)
            rr.log("camera/rgb", rr.Image(img_u8), recording=rec)
            rr.log("world/camera/rgb", rr.Image(img_u8), recording=rec)

        img_rs = kf_dict.get("_rs_rgb_array")
        if img_rs is None and kf_dict.get("img_rs_b64"):
            img_rs = _decode_b64_rgb(str(kf_dict.get("img_rs_b64")))
        if img_rs is not None:
            rr.log("camera/rgb_rolling_shutter", rr.Image(np.asarray(img_rs, dtype=np.uint8)), recording=rec)

        depth_grid = y26.get("depth_grid_m")
        if depth_grid:
            d_arr = np.asarray(depth_grid, dtype=np.float32)
            # Upsample 60x80 -> 120x160 smoothly so DepthImage overlays cleanly onto 160x120 RGB
            d_up = np.repeat(np.repeat(d_arr, 2, axis=0), 2, axis=1)
            rr.log("camera/depth", rr.DepthImage(d_up, meter=1.0, colormap="Turbo", depth_range=[0.18, 2.5]), recording=rec)

        sem_grid = y26.get("sem_tag_grid")
        if sem_grid:
            s_arr = np.asarray(sem_grid, dtype=np.uint8)
            s_up = np.repeat(np.repeat(s_arr, 2, axis=0), 2, axis=1)
            rr.log("camera/semantic", rr.SegmentationImage(s_up, opacity=0.45), recording=rec)

        # VIO feature patches (prefer Stage 3 SLAM patches if present)
        patches = kf_dict.get("patches") or []
        if patches:
            pts = np.array([[float(p["u"]), float(p["v"])] for p in patches], dtype=np.float32)
            cols = []
            lbls = []
            for p in patches:
                st = str(p.get("status", ""))
                cols.append([34, 211, 238] if st == "ACTIVE" else ([245, 158, 11] if st == "NEW" else [244, 63, 94]))
                lbls.append(f"rho={float(p.get('rho', 0.0)):.2f} d={float(p.get('d_m', 0.0)):.2f}m err={float(p.get('err_gp', 0.0)):.1f}")
            rr.log(
                "camera/vio_patches",
                rr.Points2D(pts, radii=2.2, colors=np.array(cols, dtype=np.uint8), labels=lbls, show_labels=False),
                recording=rec,
            )

        # Dynamic macroblocks (12x16 grid -> 160x120 px, cell size 10x10 px)
        prob_dyn = y26.get("prob_dyn_grid")
        log_q_grid = y26.get("log_q_grid")
        dyn_mins, dyn_sizes, dyn_lbls = [], [], []
        if prob_dyn:
            for r_i, row in enumerate(prob_dyn):
                for c_i, val in enumerate(row):
                    p_val = float(val)
                    if p_val >= 0.35:
                        lq = int(log_q_grid[r_i][c_i]) if (log_q_grid and r_i < len(log_q_grid) and c_i < len(log_q_grid[r_i])) else 0
                        dyn_mins.append([c_i * 10.0, r_i * 10.0])
                        dyn_sizes.append([10.0, 10.0])
                        dyn_lbls.append(f"p_dyn={p_val:.2f} Lq={lq}")
        if dyn_mins:
            rr.log(
                "camera/macroblock_dyn",
                rr.Boxes2D(
                    mins=np.array(dyn_mins, dtype=np.float32),
                    sizes=np.array(dyn_sizes, dtype=np.float32),
                    colors=[[249, 115, 22, 170]],
                    labels=dyn_lbls,
                    show_labels=False,
                ),
                recording=rec,
            )
        else:
            rr.log("camera/macroblock_dyn", rr.Boxes2D(mins=np.zeros((0, 2), dtype=np.float32), sizes=np.zeros((0, 2), dtype=np.float32)), recording=rec)

        # Projected EWA camera surfels (capped to 250 highest-opacity surfels)
        cam_surfels = y26.get("cam_surfels") or []
        if cam_surfels:
            top_cs = sorted(cam_surfels, key=lambda s: float(s.get("opacity", 0.0)), reverse=True)[:250]
            cs_c, cs_hs, cs_col = [], [], []
            for cs in top_cs:
                uv = cs.get("uv")
                if not uv:
                    continue
                cs_c.append([float(uv[0]), float(uv[1])])
                cs_hs.append([max(1.0, min(28.0, float(cs.get("rx_px", 2.0)))), max(1.0, min(28.0, float(cs.get("ry_px", 2.0))))])
                rgb = cs.get("rgb", (56, 189, 248))
                op = int(max(40, min(220, round(float(cs.get("opacity", 0.7)) * 200.0))))
                cs_col.append([int(rgb[0]), int(rgb[1]), int(rgb[2]), op])
            if cs_c:
                rr.log(
                    "camera/ewa_surfels",
                    rr.Boxes2D(centers=np.array(cs_c, dtype=np.float32), half_sizes=np.array(cs_hs, dtype=np.float32), colors=np.array(cs_col, dtype=np.uint8), show_labels=False),
                    recording=rec,
                )
            else:
                rr.log("camera/ewa_surfels", rr.Boxes2D(mins=np.zeros((0, 2), dtype=np.float32), sizes=np.zeros((0, 2), dtype=np.float32)), recording=rec)
        else:
            rr.log("camera/ewa_surfels", rr.Boxes2D(mins=np.zeros((0, 2), dtype=np.float32), sizes=np.zeros((0, 2), dtype=np.float32)), recording=rec)

        # YOLO26n-seg Person Instances
        persons = y26.get("person_instances") or []
        if persons:
            p_mins, p_sizes, p_cols, p_lbls = [], [], [], []
            for inst in persons:
                box = inst.get("uv_box")
                if not box or len(box) < 4:
                    continue
                u0, v0, u1, v1 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
                kind = str(inst.get("kind", "PERSON"))
                p_mins.append([u0, v0])
                p_sizes.append([max(2.0, u1 - u0), max(2.0, v1 - v0)])
                p_cols.append([52, 211, 153, 230] if kind == "MOTHER_CANDIDATE" else [249, 115, 22, 230])
                p_lbls.append(f"{kind} {float(inst.get('d_m', 0.0)):.2f}m")
            if p_mins:
                rr.log(
                    "camera/person_seg",
                    rr.Boxes2D(
                        mins=np.array(p_mins, dtype=np.float32),
                        sizes=np.array(p_sizes, dtype=np.float32),
                        colors=np.array(p_cols, dtype=np.uint8),
                        labels=p_lbls,
                        show_labels=True,
                    ),
                    recording=rec,
                )
            else:
                rr.log("camera/person_seg", rr.Boxes2D(mins=np.zeros((0, 2), dtype=np.float32), sizes=np.zeros((0, 2), dtype=np.float32)), recording=rec)
        else:
            rr.log("camera/person_seg", rr.Boxes2D(mins=np.zeros((0, 2), dtype=np.float32), sizes=np.zeros((0, 2), dtype=np.float32)), recording=rec)

        # YOLO26n-pose 7 upper-body keypoints + skeleton (on-demand Head 3)
        pose_h3 = y26.get("pose_head3") or {}
        kpts_d = pose_h3.get("keypoints") or {}
        if pose_h3.get("active") and kpts_d:
            k_names = ("nose", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist")
            k_pts = [[float(kpts_d[n][0]), float(kpts_d[n][1])] for n in k_names if n in kpts_d]
            k_lbl = [n for n in k_names if n in kpts_d]
            p_col = [236, 72, 153] if pose_h3.get("is_hugging_pose") else [251, 191, 36]
            if k_pts:
                rr.log(
                    "camera/pose_head3_kpts",
                    rr.Points2D(np.array(k_pts, dtype=np.float32), radii=3.0, colors=[p_col], labels=k_lbl, show_labels=False),
                    recording=rec,
                )
            bones = []
            arm_chain = [kpts_d[n][:2] for n in ("l_wrist", "l_elbow", "l_shoulder", "r_shoulder", "r_elbow", "r_wrist") if n in kpts_d]
            if len(arm_chain) >= 2:
                bones.append(np.array(arm_chain, dtype=np.float32))
            if "nose" in kpts_d and "l_shoulder" in kpts_d and "r_shoulder" in kpts_d:
                mid_sh = [0.5 * (float(kpts_d["l_shoulder"][0]) + float(kpts_d["r_shoulder"][0])), 0.5 * (float(kpts_d["l_shoulder"][1]) + float(kpts_d["r_shoulder"][1]))]
                bones.append(np.array([kpts_d["nose"][:2], mid_sh], dtype=np.float32))
            rr.log(
                "camera/pose_head3_skeleton",
                rr.LineStrips2D(bones, radii=1.4, colors=[p_col]) if bones else rr.LineStrips2D([]),
                recording=rec,
            )
        else:
            rr.log("camera/pose_head3_kpts", rr.Points2D(np.zeros((0, 2), dtype=np.float32)), recording=rec)
            rr.log("camera/pose_head3_skeleton", rr.LineStrips2D([]), recording=rec)

        # VC4 motion vectors (16x12 optic flow)
        vc4 = y26.get("vc4_vecs") or []
        if vc4:
            orig, vec = [], []
            for v in vc4:
                if isinstance(v, dict):
                    u0, v0 = float(v.get("u", 0.0)), float(v.get("v", 0.0))
                    du, dv = float(v.get("du", 0.0)), float(v.get("dv", 0.0))
                else:
                    u0, v0, du, dv = float(v[0]), float(v[1]), float(v[2]), float(v[3])
                orig.append([u0, v0])
                vec.append([du * 2.0, dv * 2.0])
            rr.log(
                "camera/vc4_flow",
                rr.Arrows2D(origins=np.array(orig, dtype=np.float32), vectors=np.array(vec, dtype=np.float32), radii=0.7, colors=[[56, 189, 248]]),
                recording=rec,
            )

        # Planned D* Lite projected UV path + VL53L0X ToF point
        path_uv = rm.get("planned_path_uv") or []
        if len(path_uv) >= 2:
            rr.log(
                "camera/planned_path_uv",
                rr.LineStrips2D([np.array(path_uv, dtype=np.float32)], radii=1.5, colors=[[250, 204, 21]]),
                recording=rec,
            )
        tof = y26.get("tof_laser") or {}
        if tof.get("valid", False):
            rr.log(
                "camera/tof_laser",
                rr.Points2D([[float(tof.get("u", 76.0)), float(tof.get("v", 60.0))]], radii=4.0, colors=[[244, 63, 94]], labels=[f"ToF {float(tof.get('d_m', 0.0)):.2f}m"]),
                recording=rec,
            )

        # Headless PIL perception windows (Window 1 Depth + Map1, Window 2 Sem + Map2/3 + Ankle)
        if "_depth_win_rgb" in y26 and y26["_depth_win_rgb"] is not None:
            rr.log("windows/depth_win", rr.Image(np.asarray(y26["_depth_win_rgb"], dtype=np.uint8)), recording=rec)
        if "_sem_win_rgb" in y26 and y26["_sem_win_rgb"] is not None:
            rr.log("windows/sem_win", rr.Image(np.asarray(y26["_sem_win_rgb"], dtype=np.uint8)), recording=rec)

    def _log_poses_and_trajectories(
        self,
        kf_dict: Dict[str, Any],
        y26: Dict[str, Any],
        teleop_state: Dict[str, Any],
    ) -> None:
        rec = self.rec
        cam_xpos = np.asarray(kf_dict.get("cam_xpos") or [0.0, 0.0, 0.16], dtype=np.float32)
        cam_xmat = np.asarray(kf_dict.get("cam_xmat") or [1, 0, 0, 0, 1, 0, 0, 0, 1], dtype=np.float32).reshape(3, 3)

        rr.log("world/camera", rr.Transform3D(translation=cam_xpos, mat3x3=cam_xmat), recording=rec)
        rr.log(
            "world/duck",
            rr.Boxes3D(
                centers=[[float(cam_xpos[0]), float(cam_xpos[1]), float(cam_xpos[2]) * 0.55]],
                half_sizes=[[0.075, 0.065, 0.085]],
                colors=[[34, 211, 238, 175]],
                labels=[f"KF {kf_dict.get('kf', 0)}"],
            ),
            recording=rec,
        )

        # Goal & Ankle beacons in 3D
        wp_x = float(teleop_state["wp_x"] if teleop_state.get("wp_x") is not None else kf_dict.get("wp_x", 0.0))
        wp_y = float(teleop_state["wp_y"] if teleop_state.get("wp_y") is not None else kf_dict.get("wp_y", -0.70))
        rr.log(
            "world/goal_marker",
            rr.Ellipsoids3D(centers=[[wp_x, wp_y, 0.06]], half_sizes=[[0.04, 0.04, 0.06]], colors=[[250, 204, 21, 220]], labels=["Goal"]),
            recording=rec,
        )
        rm = y26.get("ring_map") or {}
        ankle = rm.get("ankle_tag") or y26.get("ankle_tag") or {}
        ap = ankle.get("last_world_xyz") or [teleop_state.get("ankle_x", 0.74), teleop_state.get("ankle_y", -0.78), 0.10]
        rr.log(
            "world/ankle_beacon",
            rr.Ellipsoids3D(
                centers=[[float(ap[0]), float(ap[1]), float(ap[2])]],
                half_sizes=[[0.045, 0.045, 0.10]],
                colors=[[236, 72, 153, 210]],
                labels=[f"Ankle ({ankle.get('status') or 'TRACK'})"],
            ),
            recording=rec,
        )

        # Extract per-keyframe 3D positions for trajectories
        gt_p = kf_dict.get("gt_xyz") or cam_xpos.tolist()
        s1_p = kf_dict.get("stage1_xyz") or ((kf_dict.get("base_pose") or {}).get("xyz") or gt_p)
        s2_p = kf_dict.get("stage2_xyz") or ((kf_dict.get("gp_pose") or {}).get("xyz") or gt_p)
        gstep = y26.get("gtsam_surfel_slam") or {}
        s3_p = kf_dict.get("stage3_xyz") or gstep.get("xyz") or s2_p
        pure_p = kf_dict.get("pure_icp_xyz") or gstep.get("pure_icp_xyz")

        pt_map: Dict[str, Optional[List[float]]] = {
            "gt_white": [float(gt_p[0]), float(gt_p[1]), float(gt_p[2])],
            "stage1_vio_base": [float(s1_p[0]), float(s1_p[1]), float(s1_p[2])],
            "stage2_dmvio_gp": [float(s2_p[0]), float(s2_p[1]), float(s2_p[2])],
            "stage3_gtsam_icp": [float(s3_p[0]), float(s3_p[1]), float(s3_p[2])],
            "pure_2dgs_icp": [float(pure_p[0]), float(pure_p[1]), float(pure_p[2])] if pure_p is not None else None,
        }
        for key, _lbl, col, rad in TRAJECTORY_STYLES:
            pt = pt_map.get(key)
            if pt is None:
                continue
            self.trajectories[key].append(pt)
            pts = np.array(self.trajectories[key], dtype=np.float32)
            rr.log(
                f"world/trajectories/{key}",
                rr.LineStrips3D([pts], radii=rad, colors=[col]),
                recording=rec,
            )

        # GTSAM pose-graph nodes & loop closures
        nodes = kf_dict.get("gtsam_nodes_xyz") or self.trajectories.get("stage3_gtsam_icp") or []
        if nodes:
            node_arr = np.array([[float(p[0]), float(p[1]), float(p[2]) + 0.02] for p in nodes], dtype=np.float32)
            rr.log("world/gtsam_graph/nodes", rr.Points3D(node_arr, radii=0.012, colors=[[34, 211, 238]]), recording=rec)
            loops = kf_dict.get("loop_closure_links") or gstep.get("loop_closure_links") or []
            loop_strips = []
            for link in loops:
                if len(link) >= 2:
                    ia, ib = int(link[0]), int(link[1])
                    if 0 <= ia < len(node_arr) and 0 <= ib < len(node_arr):
                        loop_strips.append([node_arr[ia], node_arr[ib]])
            if loop_strips:
                rr.log("world/gtsam_graph/loop_closures", rr.LineStrips3D(loop_strips, radii=0.006, colors=[[74, 222, 128]]), recording=rec)

    def log_keyframe(
        self,
        kf_dict: Dict[str, Any],
        teleop_state: Optional[Dict[str, Any]] = None,
        summary_meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Log a complete Microduck keyframe snapshot (3D map, trajectories, cameras, metrics)."""
        teleop_state = teleop_state or {}
        rec = self.rec
        with self._lock:
            kf_idx = int(kf_dict.get("kf", 0))
            t_s = float(kf_dict.get("t_s", kf_idx * 0.1))
            rr.set_time("kf", sequence=kf_idx, recording=rec)
            rr.set_time("sim_time", duration=t_s, recording=rec)

            y26 = kf_dict.get("yolo26_flame") or {}
            rm = y26.get("ring_map") or {}
            surfels = rm.get("world_surfels") or []

            self._log_2dgs_surfels(surfels)
            self._log_ring_map_layers(rm, kf_dict)
            self._log_poses_and_trajectories(kf_dict, y26, teleop_state)
            cam_xpos = kf_dict.get("cam_xpos") or [0.0, 0.0, 0.16]
            self._log_dstar_2d_costmap(rm, [float(cam_xpos[0]), float(cam_xpos[1])], teleop_state)
            self._log_camera_and_perception(kf_dict, y26, rm)

            # Time-series scalars
            gstep = y26.get("gtsam_surfel_slam") or {}
            dfd = y26.get("dfd_state") or {}
            s1_ate = float(kf_dict.get("ate_m_base", 0.0))
            s2_ate = float(kf_dict.get("ate_m_gp", 0.0))
            s3_ate = float(kf_dict.get("ate_m_gtsam", gstep.get("ate_m", s2_ate)))
            pure_ate_raw = kf_dict.get("ate_m_pure_icp", gstep.get("pure_icp_ate_m"))

            rr.log("metrics/ate/stage1_vio_base_m", rr.Scalars([s1_ate]), recording=rec)
            rr.log("metrics/ate/stage2_dmvio_gp_m", rr.Scalars([s2_ate]), recording=rec)
            rr.log("metrics/ate/stage3_gtsam_icp_m", rr.Scalars([s3_ate]), recording=rec)
            if pure_ate_raw is not None:
                rr.log("metrics/ate/pure_2dgs_icp_m", rr.Scalars([float(pure_ate_raw)]), recording=rec)

            rr.log("metrics/vio/scale_base", rr.Scalars([float(kf_dict.get("scale_base", 1.0))]), recording=rec)
            rr.log("metrics/vio/scale_gp", rr.Scalars([float(kf_dict.get("scale_gp", 1.0))]), recording=rec)
            rr.log("metrics/vio/photo_rmse_base", rr.Scalars([float(kf_dict.get("photo_rmse_base", 0.0))]), recording=rec)
            rr.log("metrics/vio/photo_rmse_gp", rr.Scalars([float(kf_dict.get("photo_rmse_gp", 0.0))]), recording=rec)
            rr.log("metrics/vio/reproj_px_base", rr.Scalars([float(kf_dict.get("reproj_px_base", 0.0))]), recording=rec)
            rr.log("metrics/vio/reproj_px_gp", rr.Scalars([float(kf_dict.get("reproj_px_gp", 0.0))]), recording=rec)

            rr.log("metrics/imu/cam_yaw_deg", rr.Scalars([float(kf_dict.get("cam_yaw_deg", 0.0))]), recording=rec)
            rr.log("metrics/imu/roll_deg", rr.Scalars([float(kf_dict.get("roll_deg", 0.0))]), recording=rec)
            rr.log("metrics/imu/left_contact", rr.Scalars([float(kf_dict.get("left_contact", 0.0))]), recording=rec)
            rr.log("metrics/imu/right_contact", rr.Scalars([float(kf_dict.get("right_contact", 0.0))]), recording=rec)
            rr.log("metrics/imu/fk_slip_mps", rr.Scalars([float(gstep.get("fk_slip_mps", 0.0))]), recording=rec)

            rr.log("metrics/perception/yolo26_infer_ms", rr.Scalars([float(y26.get("infer_ms", 0.0))]), recording=rec)
            rr.log("metrics/perception/dstar_plan_ms", rr.Scalars([float(rm.get("plan_ms", 0.0))]), recording=rec)
            rr.log("metrics/perception/dfd_lut_mae_cm", rr.Scalars([float(dfd.get("lut_mae_cm", 0.0))]), recording=rec)
            rr.log("metrics/perception/dfd_fused_mae_cm", rr.Scalars([float(dfd.get("dfd_fused_mae_cm", 0.0))]), recording=rec)
            rr.log("metrics/perception/gtsam_icp_ms", rr.Scalars([float(gstep.get("last_icp_ms", 0.0))]), recording=rec)

            # Markdown telemetry & control status update
            meta = summary_meta or {}
            s1_r = float(meta.get("ate_base_rmse_m", meta.get("stage1_ate_rmse_m", s1_ate)))
            s2_r = float(meta.get("ate_gp_rmse_m", meta.get("stage2_ate_rmse_m", s2_ate)))
            s3_r = float(meta.get("ate_gtsam_rmse_m", meta.get("stage3_ate_rmse_m", s3_ate)))
            pure_ate_f = float(pure_ate_raw) if pure_ate_raw is not None else s3_ate
            pure_r = float(meta.get("pure_icp_ate_rmse_m", pure_ate_f))
            imp_st = rm.get("imprint_state") or y26.get("imprint_state") or {}
            col_st = rm.get("collision_state") or y26.get("collision_state") or {}
            pose_st = y26.get("pose_head3") or {}
            persons_n = len(y26.get("person_instances") or [])
            sc_cnts = rm.get("surfel_counts") or {}
            md = (
                f"### Microduck Real-Time 2DGS + GTSAM Telemetry (KF {kf_idx} | t={t_s:.2f}s)\n\n"
                f"| Stage | Instant ATE | Session RMSE | Map Representation |\n"
                f"|---|---|---|---|\n"
                f"| Stage 1 (VIO Base) | `{s1_ate:.4f} m` | `{s1_r:.4f} m` | Sparse VIO |\n"
                f"| Stage 2 (DM-VIO + GP) | `{s2_ate:.4f} m` | `{s2_r:.4f} m` | Semi-dense Photometric + GP |\n"
                f"| Stage 3 (+GTSAM 2DGS-ICP) | **`{s3_ate:.4f} m`** | **`{s3_r:.4f} m`** | {len(surfels)} Splats (0 Tris) |\n"
                f"| Pure 2DGS-ICP Zero-VI | `{pure_ate_f:.4f} m` | `{pure_r:.4f} m` | ICP Front-End |\n\n"
                f"- **Head 1 (Depth + DfD):** `{dfd.get('doubt_reason', 'CONFIDENT')}` | LUT `{dfd.get('lut_mae_cm', 0.0):.2f} cm` -> Fused `{dfd.get('dfd_fused_mae_cm', 0.0):.2f} cm`\n"
                f"- **Head 2 (Seg + Ankle):** `{persons_n}` person(s) | Ankle=`{rm.get('ankle_tag', {}).get('status', 'N/A')}`\n"
                f"- **Head 3 (Pose + Imprint):** `{pose_st.get('pose_name', 'INACTIVE')}` | Imprint=`{imp_st.get('mode', 'N/A')}` ({imp_st.get('last_event', '')})\n"
                f"- **Step 1 Bump / Map3:** `{col_st.get('status', 'CLEAR')}` | Map3 unresolved=`{rm.get('n_obstacle_map3_cells', 0)}` | Dyn 2.5D=`{rm.get('n_dynamic_cells_25d', 0)}`\n"
                f"- **Map 1 & D* Lite:** `flat={sc_cnts.get('flat', 0)}, curb={sc_cnts.get('curb', 0)}, overhang={sc_cnts.get('overhang', 0)}` | `{rm.get('plan_ms', 0.0):.2f} ms` | Loops=`{gstep.get('n_loop_closures', len(kf_dict.get('loop_closure_links') or []))}`"
            )
            rr.log("telemetry/summary", rr.TextDocument(md, media_type="text/markdown"), recording=rec)
            self.update_controls_panel(
                teleop_state,
                status_line=f"KF {kf_idx} | Surfels={len(surfels)} (0 tris) | S2={s2_ate:.4f}m | S3={s3_ate:.4f}m",
            )


class NativeMicroduckControlDeck:
    """Zero-browser companion Tkinter window for hold-to-drive WASD, continuous
    click-anywhere D* Lite waypoint/ankle placement, and all 31 RL Policy Zoo skills.
    """

    KEY_TO_ACTION = {
        "w": ("key_press", 87),
        "s": ("key_press", 83),
        "a": ("key_press", 65),
        "d": ("key_press", 68),
        "q": ("key_press", 81),
        "e": ("key_press", 69),
        "up": ("key_press", 265),
        "down": ("key_press", 264),
        "left": ("key_press", 263),
        "right": ("key_press", 262),
        "j": ("key_press", 74),
        "l": ("key_press", 76),
        "space": ("key_press", 32),
        "p": ("key_press", 80),
        "f": ("key_press", 70),
        "v": ("key_press", 86),
        "b": ("key_press", 66),
        "u": ("key_press", 85),
        "i": ("key_press", 73),
        "c": ("key_press", 67),
        "h": ("key_press", 72),
    }

    def __init__(
        self,
        on_action: Callable[[str, Optional[Dict[str, Any]]], None],
        policy_zoo_names: Optional[Sequence[str]] = None,
    ) -> None:
        self.on_action = on_action
        self.policy_names = list(policy_zoo_names or ["xgoduck_walk", "getup", "moonwalk", "groove_dance"])
        self._lock = threading.Lock()
        self._snapshot: Dict[str, Any] = {"wp_x": 0.0, "wp_y": -0.70, "ankle_x": 0.74, "ankle_y": -0.78, "duck_x": 0.0, "duck_y": 0.0}
        self._stop = False
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run_tk, name="microduck-native-deck", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop = True

    def update_state(self, state: Dict[str, Any]) -> None:
        with self._lock:
            self._snapshot.update(state)

    def _run_tk(self) -> None:
        try:
            import tkinter as tk
            from tkinter import ttk
        except Exception:
            return

        root = tk.Tk()
        root.title("Microduck Native Control Deck (Zero Browser)")
        root.configure(bg="#0b111e")
        root.geometry("540x700")

        lbl_info = tk.Label(
            root,
            text="Focus this window for WASD/Arrows/Q/E/J/L/Space/P/F/V/B/U/I/C\nLeft-click map = D* Waypoint  |  Shift/Right-click = Move Ankle",
            fg="#38bdf8",
            bg="#111c33",
            font=("Consolas", 9),
            pady=6,
        )
        lbl_info.pack(fill="x")

        status_var = tk.StringVar(value="Ready (Rerun Streaming)")
        tk.Label(root, textvariable=status_var, fg="#4ade80", bg="#0f172a", font=("Consolas", 9)).pack(fill="x")

        # Continuous Click-Anywhere 2.4m x 2.4m D* Lite Map Canvas
        S = 280
        canvas = tk.Canvas(root, width=S, height=S, bg="#070c16", highlightthickness=1, highlightbackground="#38bdf8")
        canvas.pack(pady=6)

        def canvas_to_world(cx_px: float, cy_px: float) -> Tuple[float, float]:
            with self._lock:
                dx = float(self._snapshot.get("duck_x", 0.0))
                dy = float(self._snapshot.get("duck_y", 0.0))
            wx = dx + (cx_px / S - 0.5) * 2.4
            wy = dy + (0.5 - cy_px / S) * 2.4
            return round(wx, 3), round(wy, 3)

        def on_map_wp(ev: Any) -> None:
            wx, wy = canvas_to_world(ev.x, ev.y)
            if ev.state & 0x0001:  # Shift held -> Ankle
                self.on_action("set_ankle", {"x": wx, "y": wy})
            else:
                self.on_action("set_waypoint", {"x": wx, "y": wy})

        def on_map_ankle(ev: Any) -> None:
            wx, wy = canvas_to_world(ev.x, ev.y)
            self.on_action("set_ankle", {"x": wx, "y": wy})

        canvas.bind("<Button-1>", on_map_wp)
        canvas.bind("<Button-3>", on_map_ankle)

        # Quick Action Grid mirroring all browser controls
        btn_frame = tk.Frame(root, bg="#0b111e")
        btn_frame.pack(fill="x", padx=8)
        rows = [
            [("Play/Pause", "toggle_play", "#10b981"), ("Base", "mode_base", "#f59e0b"), ("GP", "mode_gp", "#f472b6"), ("Both", "mode_both", "#38bdf8"), ("Patrol", "toggle_patrol", "#6366f1")],
            [("W +Fwd", "drive_fwd", "#22c55e"), ("S -Back", "drive_back", "#f59e0b"), ("A +Left", "drive_left", "#38bdf8"), ("D -Right", "drive_right", "#38bdf8"), ("STOP", "drive_stop", "#ef4444")],
            [("Q YawL", "turn_left", "#a855f7"), ("E YawR", "turn_right", "#a855f7"), ("J HeadL", "head_left", "#64748b"), ("L HeadR", "head_right", "#64748b"), ("HeadScan", "toggle_headscan", "#0ea5e9")],
            [("WP Goal", "wp_goal", "#eab308"), ("WP Steps", "wp_steps", "#38bdf8"), ("WP Home", "wp_home", "#94a3b8"), ("Ankle Follow", "toggle_follow_ankle", "#ec4899"), ("Ankle Walk", "toggle_ankle_walk", "#d946ef")],
            [("2-Step DfD", "trigger_dfd", "#8b5cf6"), ("Map3 Bump", "bump_map3", "#f43f5e"), ("Hug Imprint", "look_up_hug", "#ec4899"), ("Stranger", "look_up_no_pose", "#f97316"), ("Cut It Out", "cut_it_out", "#10b981")],
            [("Shadows", "fil_shadows", "#475569"), ("Reflect", "fil_reflect", "#475569"), ("PostFX", "fil_postfx", "#475569"), ("Haze", "fil_haze", "#475569"), ("Ankle Occ", "ankle_occlude", "#f97316")],
        ]
        for r_idx, row in enumerate(rows):
            for c_idx, (txt, act, col) in enumerate(row):
                tk.Button(
                    btn_frame,
                    text=txt,
                    command=lambda a=act: self.on_action(a, None),
                    bg="#1e293b",
                    fg="#f8fafc",
                    activebackground=col,
                    font=("Consolas", 8, "bold"),
                    width=11,
                    relief="groove",
                ).grid(row=r_idx, column=c_idx, padx=2, pady=2, sticky="ew")

        # Full 31 RL Policy Zoo dropdown + trigger
        rl_frame = tk.Frame(root, bg="#0b111e", pady=6)
        rl_frame.pack(fill="x", padx=8)
        tk.Label(rl_frame, text="RL Policy Zoo (All 31):", fg="#22d3ee", bg="#0b111e", font=("Consolas", 9, "bold")).pack(side="left")
        rl_var = tk.StringVar(value=self.policy_names[0] if self.policy_names else "xgoduck_walk")
        combo = ttk.Combobox(rl_frame, textvariable=rl_var, values=self.policy_names, width=22, state="readonly")
        combo.pack(side="left", padx=6)
        tk.Button(
            rl_frame,
            text="Run Skill",
            command=lambda: self.on_action(f"rl_{rl_var.get()}", None),
            bg="#0891b2",
            fg="#ffffff",
            font=("Consolas", 8, "bold"),
        ).pack(side="left", padx=3)
        tk.Button(
            rl_frame,
            text="Clear",
            command=lambda: self.on_action("rl_clear", None),
            bg="#475569",
            fg="#ffffff",
            font=("Consolas", 8, "bold"),
        ).pack(side="left", padx=3)

        def on_key(ev: Any) -> None:
            ks = str(getattr(ev, "keysym", "")).lower()
            if ks in self.KEY_TO_ACTION:
                act, code = self.KEY_TO_ACTION[ks]
                self.on_action(act, {"keycode": code})

        root.bind("<KeyPress>", on_key)

        def refresh() -> None:
            if self._stop:
                root.destroy()
                return
            with self._lock:
                snap = dict(self._snapshot)
            dx = float(snap.get("duck_x", 0.0))
            dy = float(snap.get("duck_y", 0.0))
            wx = float(snap.get("wp_x", 0.0))
            wy = float(snap.get("wp_y", -0.70))
            ax = float(snap.get("ankle_x", 0.74))
            ay = float(snap.get("ankle_y", -0.78))
            status_var.set(
                f"vx={float(snap.get('vx', 0.0)):+.2f} vy={float(snap.get('vy', 0.0)):+.2f} "
                f"wz={float(snap.get('wz', 0.0)):+.2f} | WP=({wx:+.2f},{wy:+.2f}) | RL={snap.get('rl_skill') or 'idle'}"
            )
            canvas.delete("all")
            for k in range(1, 4):
                p = S * k / 4.0
                canvas.create_line(p, 0, p, S, fill="#1e293b")
                canvas.create_line(0, p, S, p, fill="#1e293b")
            # Duck is center of 2.4m local canvas
            c = S * 0.5
            canvas.create_oval(c - 7, c - 7, c + 7, c + 7, fill="#22d3ee", outline="#ffffff")
            gpx = (0.5 + (wx - dx) / 2.4) * S
            gpy = (0.5 - (wy - dy) / 2.4) * S
            canvas.create_oval(gpx - 6, gpy - 6, gpx + 6, gpy + 6, fill="#facc15", outline="#ffffff")
            apx = (0.5 + (ax - dx) / 2.4) * S
            apy = (0.5 - (ay - dy) / 2.4) * S
            canvas.create_oval(apx - 6, apy - 6, apx + 6, apy + 6, fill="#ec4899", outline="#ffffff")
            root.after(80, refresh)

        root.after(80, refresh)
        try:
            root.mainloop()
        except Exception:
            pass


def log_xgoduck_sim_step(
    rec: rr.RecordingStream,
    *,
    step_idx: int,
    t_s: float,
    duck_pos: Sequence[float],
    duck_quat_wxyz: Sequence[float],
    vx: float,
    vy: float,
    wz: float,
    goal_xy: Sequence[float],
    rgb_img: Optional[np.ndarray] = None,
    traj_points: Optional[List[List[float]]] = None,
) -> None:
    """Log one simulation frame from `xgoduck_sim_and_hil.py` into Rerun."""
    rr.set_time("step", sequence=step_idx, recording=rec)
    rr.set_time("sim_time", duration=float(t_s), recording=rec)
    qw, qx, qy, qz = [float(v) for v in duck_quat_wxyz]
    rr.log(
        "world/duck",
        rr.Transform3D(translation=[float(v) for v in duck_pos], quaternion=[qx, qy, qz, qw]),
        recording=rec,
    )
    rr.log(
        "world/duck/body",
        rr.Boxes3D(centers=[[0.0, 0.0, 0.08]], half_sizes=[[0.075, 0.06, 0.08]], colors=[[34, 211, 238, 210]]),
        recording=rec,
    )
    rr.log(
        "world/goal",
        rr.Ellipsoids3D(centers=[[float(goal_xy[0]), float(goal_xy[1]), 0.05]], half_sizes=[[0.04, 0.04, 0.05]], colors=[[250, 204, 21, 220]]),
        recording=rec,
    )
    if traj_points:
        rr.log("world/trajectory", rr.LineStrips3D([np.array(traj_points, dtype=np.float32)], radii=0.006, colors=[[34, 211, 238]]), recording=rec)
    if rgb_img is not None:
        rr.log("camera/rgb", rr.Image(np.asarray(rgb_img, dtype=np.uint8)), recording=rec)
    rr.log("metrics/vel/vx_mps", rr.Scalars([float(vx)]), recording=rec)
    rr.log("metrics/vel/vy_mps", rr.Scalars([float(vy)]), recording=rec)
    rr.log("metrics/vel/wz_rps", rr.Scalars([float(wz)]), recording=rec)


def log_gtsam_toy_graph(
    rec: rr.RecordingStream,
    *,
    stage_idx: int,
    name: str,
    poses_xyz: np.ndarray,
    edges: List[Tuple[int, int, bool]],
    sigmas: Optional[np.ndarray] = None,
    residual_norm: float = 0.0,
    note: str = "",
) -> None:
    """Log one GTSAM toy factor graph stage (`poses + odom/loop edges + covariances`) to Rerun."""
    rr.set_time("stage", sequence=stage_idx, recording=rec)
    pts = np.asarray(poses_xyz, dtype=np.float32)
    rr.log("world/nodes", rr.Points3D(pts, radii=0.04, colors=[[56, 189, 248]]), recording=rec)
    if sigmas is not None and len(sigmas) == len(pts):
        rr.log(
            "world/covariances",
            rr.Ellipsoids3D(centers=pts, half_sizes=np.asarray(sigmas, dtype=np.float32), colors=[[34, 211, 238, 60]]),
            recording=rec,
        )
    odom_strips = [[pts[i], pts[j]] for i, j, is_loop in edges if not is_loop]
    loop_strips = [[pts[i], pts[j]] for i, j, is_loop in edges if is_loop]
    if odom_strips:
        rr.log("world/factors/odom", rr.LineStrips3D(odom_strips, radii=0.012, colors=[[148, 163, 184]]), recording=rec)
    if loop_strips:
        rr.log("world/factors/loop", rr.LineStrips3D(loop_strips, radii=0.018, colors=[[244, 63, 94]]), recording=rec)
    rr.log("metrics/residual_norm", rr.Scalars([float(residual_norm)]), recording=rec)
    rr.log("telemetry/graph_note", rr.TextDocument(f"### {name}\n\n{note}", media_type="text/markdown"), recording=rec)


def export_benchmark_to_rrd(
    bench_data: Dict[str, Any],
    rrd_path: Path,
    *,
    spawn: bool = False,
    port: int = 9876,
) -> Path:
    """Export all keyframes and summary metrics of a benchmark dictionary to an `.rrd` recording."""
    out_path = Path(rrd_path)
    vis = MicroduckRerunVisualizer(
        app_id="microduck_benchmark_2dgs",
        spawn=spawn,
        port=port,
        save_rrd_path=out_path,
    )
    summary = bench_data.get("summary", {}) or {}
    vis.log_world_landmarks(bench_data.get("world_landmarks", []) or [])
    loops = bench_data.get("loop_closure_links", []) or []
    gt_traj = bench_data.get("gt_traj", []) or []
    base_traj = bench_data.get("dmvio_only_traj") or bench_data.get("base_traj") or []
    gp_traj = bench_data.get("dmvio_gp_traj") or bench_data.get("gp_traj") or []
    gtsam_traj = bench_data.get("gtsam_icp_traj", []) or []
    pure_traj = bench_data.get("pure_icp_traj", []) or []
    kfs = bench_data.get("keyframes", []) or bench_data.get("keyframes_data", []) or []
    for i, kf in enumerate(kfs):
        enriched = dict(kf)
        if loops:
            enriched.setdefault("loop_closure_links", loops)
        if i < len(gt_traj):
            enriched.setdefault("gt_xyz", gt_traj[i][:3])
        if i < len(base_traj):
            enriched.setdefault("stage1_xyz", base_traj[i][:3])
        if i < len(gp_traj):
            enriched.setdefault("stage2_xyz", gp_traj[i][:3])
        if i < len(gtsam_traj):
            enriched.setdefault("stage3_xyz", gtsam_traj[i][:3])
        if i < len(pure_traj):
            enriched.setdefault("pure_icp_xyz", pure_traj[i][:3])
        vis.log_keyframe(enriched, teleop_state={"paused": True, "view_mode": "both"}, summary_meta=summary)
    vis.log_event(
        f"Saved {len(kfs)} benchmark KFs -> {out_path} | S2={summary.get('stage2_ate_rmse_m', summary.get('ate_gp_rmse_m', 'N/A'))} | S3={summary.get('stage3_ate_rmse_m', summary.get('ate_gtsam_rmse_m', 'N/A'))}"
    )
    vis.close()
    return out_path
