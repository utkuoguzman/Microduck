# Microduck Perception, Short-Term Memory, Dynamic Planning & Voice Brain Roadmap

> [!IMPORTANT]
> **Design Philosophy:** Build strictly bottom-up in verified, modular stages. Every layer preserves our zero-cheat, real-time `CT-DM-VLIO` (`DM-VIO + WNOA GP-SE(3) + 14-DoF Foot-FK`) metric odometry foundation (`ATE RMSE = 0.0567 m`, `0.03%` scale drift) in [run_dmvio_vs_gp_experiment.py](file:///d:/3D%20Prints/Microduck/tools/run_dmvio_vs_gp_experiment.py) and [microduck_dm_vlio.cpp](file:///d:/3D%20Prints/Microduck/src/c_dm_vlio/microduck_dm_vlio.cpp) while respecting the tight compute and memory envelope of the **Raspberry Pi Zero W (`BCM2835` / `VideoCore IV`, `~21.4%` CPU Load / `~78.6%` Free Headroom) + ESP32-C3 SuperMini (`ESP32-C3FN4` 160 MHz RISC-V, 100 Hz Bridge @ 19.5% CPU Load)** architecture.
>
> **Unified 3-Head `YOLO26-Microduck` Shared-Backbone Strategy (`depth` + `seg` + `pose` @ `320×240`):**
> - Direct inspection of our Ultralytics checkpoints [yolo26n-depth.pt](file:///d:/3D%20Prints/Microduck/ml_checkpoints/yolo26n-depth/yolo26n-depth.pt), [yolo26n-seg.pt](file:///d:/3D%20Prints/Microduck/ml_checkpoints/yolo26n-seg/yolo26n-seg.pt), and [yolo26n-pose.pt](file:///d:/3D%20Prints/Microduck/ml_checkpoints/yolo26n-pose/yolo26n-pose.pt) proves that **all 23 backbone + PANet neck blocks (`Blocks [0..22]`) are 100% architecturally identical** across all three checkpoints!
> - We retire `yolo26n-sem.pt` and unify `depth`, `seg`, and `pose` onto a **single shared `0.125`-width `C3k2` (`[8, 16, 32, 64]`) backbone** at native QVGA `320×240`:
>   1. **Head 1 (`Always-On @ 10 Hz` — Macroblock Log-Depth LUT + Active `DfD` Defocus Fusion):** Emits raw `uint8` log-depth on a Stride-16 $20\times 15$ ($300$-vertex) grid converted to $\hat{\rho} = \exp(-L)$ via a **256-Byte LUT**, fused with **2-Frame Depth-from-Defocus (`DfD`)** whenever the duck "doubts" scene geometry (e.g., when the Ankle Tag is occluded).
>   2. **Head 2 (`Always-On @ 10 Hz` — `yolo26n-seg` Instance Segmentation & Mother/Target Re-ID):** Replaces `yolo26n-sem.pt` from `t = 0`. Separates `0: STATIC_OBJECT` vs. `1: DYNAMIC_OBJECT (HUMAN ONLY)`, outputs per-person instance masks $M_m(u, v)$ + `32-D` prototype embeddings $\mathbf{e}_m \in \mathbb{R}^{32}$ (`model.23.one2one_cv4` + `proto`), and continuously associates the **Ankle Tag** with the segmented human directly above it (**"Original Mother"**).
>   3. **Head 3 (`On-Demand Only on "Look Up"` — `yolo26n-pose` 17-Keypoint Gesture Verifier):** Zero CPU cost during normal walking. When triggered by `"look up"` via **Cactus Whistle S2T**, reuses the already-computed shared backbone features (`< 0.35 ms` extra head cost) to check for the **"Hugging / Arms-Crossed" Key Pose** (`wrists 9,10` crossed toward opposite `shoulders 5,6`), imprinting onto the hugger until `"cut it out"` recalls the duck back to **Original Mother**!

---

## 1. End-to-End System Architecture Overview (Including Phase 2 Roadmap Upgrades)

```mermaid
flowchart TD
    subgraph S0["Stage 0: ESP32-C3 SuperMini 100 Hz Real-Time Bridge (19.5% RISC-V CPU Load, Wi-Fi OFF)"]
        C3_IMU["QMI8658A / MPU6050 Trunk IMU\n(400 kHz I2C on GPIO8 SDA / GPIO9 SCL)"]
        C3_SRV["15× Feetech HD-1910M Servo Bus\n(1 Mbps Half-Duplex UART1 on GPIO4 TX1 / GPIO5 RX1)"]
        C3_UART["Framed DQS1 (240B @ 100Hz) / DQC1 (80B @ 50Hz)\n(921,600 baud UART0 on GPIO20 RX0 / GPIO21 TX0 or USB-C)"]
        C3_IMU --> C3_UART
        C3_SRV <--> C3_UART
    end

    subgraph S1["Stage 1: Metric Odometry, Body Collision Filter, Avian VOR & Active Focus/Defocus Camera"]
        CAM["CSI / MuJoCo Thin-Lens Camera (320×240 QVGA, VCM Focus Distance d_focus)\nDoubt-Triggered 2-Frame Depth-from-Defocus (DfD) Sharpness Ratio"]
        IMU["100 Hz IMU + 14-DoF FK + Avian Double-Pendulum VOR\n+ Proprioceptive Body Collision Recognizer (Filters Out Stair Stumbles & Tumbles)"]
        VC4["Pi VideoCore IV H.264 Inline Motion Vectors (20×15 Macroblocks, 0% CPU)"]
        DMVIO["CT-DM-VLIO (DM-VIO + WNOA GP-SE(3) Deskew)\nPose T_WB(t), Scale s=1.000, 64 Metric Patches"]
        C3_UART --> IMU
        CAM --> DMVIO
        IMU --> DMVIO
        CAM --> VC4
        VC4 -->|"Static Flow Prior + Dynamic Residual Mask"| DMVIO
    end

    subgraph S23["Stage 2 & 3: Unified 3-Head Shared C3k2 Backbone (depth + seg + on-demand pose @ 320×240)"]
        BACKBONE["Shared 0.125-Width C3k2 Backbone + Neck (Blocks 0..22 Identical in depth, seg & pose!)\nRuns ONCE per Frame at 320×240 (20×15 = 300 Stride-16 Macroblocks)"]
        HEAD1["Head 1 (Always-On): yolo26n-depth Macroblock Log-Depth LUT\n+ Doubt-Triggered DfD Defocus Depth Refinement"]
        HEAD2["Head 2 (Always-On): yolo26n-seg Instance Segmentation (Replaces yolo26n-sem)\nPer-Person Mask M_m(u,v) + 32-D Prototype Embedding e_m\nAssociates Ankle Tag <-> 'Original Mother' & Tracks Imprinted Person"]
        HEAD3["Head 3 (On-Demand on 'Look Up' Only): yolo26n-pose 17-Keypoint Head\nDetects 'Hugging / Arms-Crossed' Key Pose -> Triggers Imprint or Confused Tilt"]
        CAM --> BACKBONE
        BACKBONE --> HEAD1
        BACKBONE --> HEAD2
        BACKBONE -.->|"Active Only in LOOK_UP State (<0.35 ms)"| HEAD3
    end

    subgraph MAP["Triple-Layer 80×80 (2.40m × 2.40m @ 3.0 cm) Textured 2.5D World Maps (Map 1 Static + Map 2 Dynamic + Map 3 Obstacle)"]
        MAP1["MAP 1: Static 2.5D Elevation Map & Textured 3D Triangle Mesh (80×80 @ 3 cm)\nKalman Elevation (z, σ_z) + Lightweight 2×2 RGB565 Swatch Texture per Triangle"]
        MAP2["MAP 2: Dynamic 2.5D Human Occupancy & 0.80s Velocity Risk Cone Map\nHuman Instances (τ=0.28s) + Forward Predictive Velocity Cone"]
        MAP3["MAP 3: Unresolved Collision Obstacle Map (obs_unres[80,80])\nHolds Blind-Spot Body Impacts -> Triggers Back-Off & Look-At\n-> Adjudicates & Transfers Cells into MAP 1 (Static) or MAP 2 (Dynamic)!"]
        HEAD1 --> MAP1
        HEAD2 --> MAP1
        HEAD2 --> MAP2
        IMU -->|"1. Confirmed Body Hit (Non-Stair/Non-Tumble)"| MAP3
        MAP3 -->|"2. Back-Off (-0.18 m/s) + Gaze Lock + YOLO26 Adjudication"| MAP1
        MAP3 -->|"2. Back-Off (-0.18 m/s) + Gaze Lock + YOLO26 Adjudication"| MAP2
    end

    subgraph S4["Stage 4: Social Imprinting State Machine, C-Space D* Lite Planner & 50 Hz RL Zoo"]
        SOCIAL["Social Target & Imprinting Tracker\n1. FOLLOWING_MOTHER (Ankle Tag <-> Mother Seg Instance)\n2. LOOK_UP_POSE_CHECK (Pose Hugging Check -> Confused or Imprint)\n3. FOLLOWING_IMPRINT (Gaze Lock + 2.5D Follow + DfD on Occlusion)\n4. RETURNING_TO_MOTHER ('Cut it out' -> Spin Scan for Mother Seg + Tag Reset)"]
        PLAN["Incremental D* Lite Mesh Planner (80×80 @ 3 cm, Width w=0.16m)\nRoutes Around Static Mesh, Dynamic Risk Cone & Body Collision Cells"]
        RL50["50 Hz RL Policy Zoo + 100 Hz Avian VOR Head Controller\nWalk (0.29 m/s) | Anxious Sprint (0.35 m/s) | Spin-in-Place (A/D) | Gaze Tracking"]
        HEAD2 --> SOCIAL
        HEAD3 --> SOCIAL
        SOCIAL -->|"Doubt / Occlusion Flag -> Sweep d_focus"| CAM
        SOCIAL -->|"Active 3D Goal (Mother Tag, Imprinted Person, or Mother Search)"| PLAN
        MAP1 --> PLAN
        MAP2 --> PLAN
        PLAN --> RL50
        RL50 --> C3_UART
    end

    subgraph S5["Stage 5: Voice-to-Action Cognitive Brain (Cactus Whistle S2T + Needle 3)"]
        PTT["Smartphone Web UI Push-to-Talk (🎙️ Hold to Speak)"]
        WHISTLE["Cactus Whistle S2T (whistle_d4.cact, 14.5 MB)"]
        NEEDLE["Cactus Needle 3 Polite Duck Brain (duck_4l.cact, 10.7 MB)\nRoutes: 'look up' -> Pose/Imprint | 'cut it out' -> Return to Mother | 30 RL Skills"]
        PTT --> WHISTLE --> NEEDLE --> SOCIAL
        NEEDLE --> RL50
    end
```

---

## 2. Phase 2 Roadmap: The 5 Final Engineering Upgrades & Design Trade-Offs

### Upgrade 1: Proprioceptive Body Collision Recognition (Anti-Stumble / Anti-Tumble Filtered)
- **The Problem:** The $110^\circ$ head camera cannot see obstacles that contact the duck's lower chest or flanks inside the minimum focus / below-FOV blind zone, nor a person/pet bumping the duck laterally. However, when the duck attempts to climb the `2 cm` step and stubs its toe or tumbles, we must **never** record a false obstacle in the map.
- **How We Separate a True Body Hit (`BODY_IMPACT`) from a Step Stumble or Tumble (`STEP_STUMBLE` / `TUMBLE`):**
  1. **Momentum Arrest + Horizontal Specific Force Impulse (`100 Hz` IMU + FK):**
     - While walking commands $\|\mathbf{v}_{\text{cmd}}\| > 0.12\text{ m/s}$, a body collision causes true `CT-DM-VLIO` velocity to drop ($\|\mathbf{v}_{\text{VIO}}\| < 0.35\,\|\mathbf{v}_{\text{cmd}}\|$) simultaneously with a horizontal acceleration spike $\Delta \mathbf{a}_{xy} = \mathbf{a}_{xy}^{\text{IMU}} - \mathbf{g}_{xy}(\phi, \theta)$ opposing the motion direction ($\|\Delta \mathbf{a}_{xy}\| > 2.8\text{ m/s}^2$).
  2. **The 3 Anti-False-Positive Gates (Stair Stumble & Tumble Rejection):**
     - **Gate A — Attitude Tumble Filter:** Reject if $|\phi_{\text{trunk}}| > 22^\circ$, $|\theta_{\text{trunk}}| > 22^\circ$, or $\|\boldsymbol{\omega}_{xy}\| > 3.5\text{ rad/s}$ (the duck is tumbling or recovering, not hitting a wall upright).
     - **Gate B — Known Terrain Step/Ramp Filter:** Query `Map 1` at the swing/stance foot coordinates $(X_{\text{foot}}, Y_{\text{foot}})$. If `Map 1` already has a step edge ($\Delta z \in [1.4, 4.5]\text{ cm}$) or ramp ($|\theta_{\text{slope}}| > 8^\circ$) under the feet, the horizontal deceleration is terrain resistance, **not** a body collision.
     - **Gate C — Swing-Foot Toe-Stub vs. Torso Impact Filter:** In a stair toe-stub, a single swing leg's ankle/knee joint error spikes ($|q_{\text{knee}}^{\text{cmd}} - q_{\text{knee}}^{\text{meas}}| > 18^\circ$) while the torso pitches *forward* ($\dot{\theta}_{\text{trunk}} > +1.5\text{ rad/s}$). In a true **body collision** above the legs, the torso pitches *backward* (opposing $\mathbf{v}_{\text{cmd}}$) while both feet are near ground level ($z_{\text{foot}} < 1.8\text{ cm}$).
  3. **`Map 3: Unresolved Collision Obstacle Map` + Back-Off, Look-At & Adjudication State Machine:**
     - Because a blind-spot body impact happens too close / outside the camera's FOV, Microduck does not yet know whether the object it hit is **Static (`Map 1`)** or **Dynamic (`Map 2`)**.
     - **Step A (`STAMP_MAP3`):** Stamps the contact arc at $\mathbf{p}_{\text{hit}}^W = \mathbf{p}_{\text{duck}}^W + r_{\text{duck}}\,\hat{\mathbf{d}}_{\text{impact}}$ into **`Map 3: Unresolved Collision Obstacle Map (`obs_unres[80,80]`)`** (which `D* Lite` immediately inflates by C-space width $W = 0.16\text{ m}$ so the planner never drives through it while unresolved).
     - **Step B (`BACK_OFF_AND_LOOK`):** Microduck automatically backs off (`vx = -0.18 m/s` away from $\mathbf{p}_{\text{hit}}^W$ for `~0.65 s` / `~14 cm`) while aiming its voluntary head gaze (`head_yaw`, `head_pitch`) directly at $\mathbf{p}_{\text{hit}}^W$ so the unknown object enters the camera view frustum.
     - **Step C (`INSPECT_AND_ASSIGN`):** Once $\mathbf{p}_{\text{hit}}^W$ is visible in the camera macroblocks $(u_m, v_m)$, Microduck inspects `Head 2` (`STATIC` vs. `DYNAMIC [HUMAN]`) + `VC4` optical flow:
       - If **Human (`DYNAMIC_OBJECT`)**: transfers the cells from **`Map 3` $\rightarrow$ `Map 2 (Dynamic Map)`** and clears `Map 3`.
       - If **Non-Human (`STATIC_OBJECT`)**: transfers the cells from **`Map 3` $\rightarrow$ `Map 1 (Static Elevation & Mesh Map)`** ($z = 0.12\text{ m}$) and clears `Map 3`!

---

### Upgrade 2: Active Depth Estimation via Focus / Defocus (`DfD`) When "In Doubt" (Occlusion / Ambiguity)
- **MuJoCo Optical Focus/Defocus Simulation (`Thin-Lens CoC Shader` on Hardware Z-Buffer):**
  - MuJoCo's `MjRenderer` supports simultaneous pinhole RGB rendering and hardware 32-bit metric depth buffer extraction (`renderer.enable_depth_rendering()`).
  - We model a physical **Voice-Coil Motor (`VCM`) Focus Actuator** with focus distance $d_{\text{focus}} \in [0.15\text{ m}, 3.00\text{ m}]$ ($f = 3.04\text{ mm}, N = f/2.0$). Every pixel $(u, v)$ at true metric depth $z(u,v)$ experiences a physical Circle-of-Confusion blur radius:
    $$r_{\text{CoC}}(u, v;\, d_{\text{focus}}) = \kappa_{\text{lens}} \frac{|z(u, v) - d_{\text{focus}}|}{z(u, v) \cdot d_{\text{focus}}}$$
    synthesized via a fast separable 3-tap/5-tap Gaussian pyramid interpolation so the simulated camera genuinely focuses and defocuses!
- **Doubt-Triggered 2-Frame Depth-from-Defocus (`DfD`):**
  - **When Triggered:** Activated automatically whenever Microduck "doubts" scene depth:
    1. **Ankle Tag / Imprinted Target Occluded (`occluded == True`)**,
    2. **High `FLaME` scale-lock residual or depth variance (`σ_z` spike)**, or
    3. **Immediately after a `BODY_IMPACT` event**.
  - **How `DfD` Estimates Metric Depth (`< 0.22 ms`):**
    - Shifts VCM focus between near focus $d_{f,1} = 0.40\text{ m}$ and far focus $d_{f,2} = 1.25\text{ m}$ across two consecutive frames and computes the $16\times 16$ macroblock Tenengrad gradient energy ratio $R_{\text{focus}}(u_m, v_m) = \log(E(I_{f,1}) / E(I_{f,2}))$.
    - Maps $R_{\text{focus}}(u_m, v_m) \mapsto \hat{\rho}_{\text{DfD}}(u_m, v_m)$ via a **256-Byte `DfD` Lookup Table** and fuses it via inverse-variance weighting with `Head 1` (`MacroblockLogDepthLUT`) to resolve foreground occluder boundaries!

---

### Upgrade 3: Lightweight Texture Patches on the `2.5D` World Triangle Mesh (`Map 1`)
- **Zero-Bloat Design (`2×2` RGB565 Micro-Swatch per `3.0 cm` Grid Cell):**
  - Each of the $80\times 80 = 6,400$ world cells in [`ToroidalElevationRingMap25D`](file:///d:/3D%20Prints/Microduck/src/yolo26_microduck_multitask.py#L769-L975) stores a tiny **$2\times 2$ RGB texel patch** (`51.2 KB` total RAM) sampled from the `320×240` camera frame whenever a cell is updated and unoccluded.
  - Each 3D triangle in `world_mesh_tris` carries its sampled surface texture patch (e.g., wood ramp grain, green step surface, checkerboard floor, obstacle post color) blended with a subtle semantic border tint (`flat` / `ramp` / `step` / `obstacle`), costing **`< 0.15 ms`** per keyframe.

---

### Upgrade 4 & Upgrade 6: Unified `YOLO26-Microduck` (`depth` + `seg` + `pose`) & The "Mother vs. Hugger Imprint" Party Trick
- **Why One Shared Backbone Runs Everything (`Blocks [0..22]` Identical):**
  - Because `yolo26n-depth.pt`, `yolo26n-seg.pt`, and `yolo26n-pose.pt` share the **exact same 23-block backbone + neck architecture**, the `0.125`-width `C3k2` backbone runs **once per frame (`12.5 ms` `NCNN INT8`)** and feeds:
    1. **`Head 1: yolo26n-depth` (`Always-On @ 10 Hz`):** Stride-16 `20×15` `uint8` Log-Depth LUT.
    2. **`Head 2: yolo26n-seg` (`Always-On @ 10 Hz`, replacing `yolo26n-sem` from `t = 0`):**
       - Uses `model.23.one2one_cv3` (class `0: person`), `model.23.one2one_cv4` (`32-D` mask coefficients $\mathbf{c}_m$), and `model.23.proto` (`32`-channel mask basis) to segment **each individual human instance $M_m(u,v)$** and extract a **`32-D` + color appearance instance embedding $\mathbf{e}_m$**.
       - **Continuous Mother-Tag Binding:** Whenever the **Ankle Tag** is visible at $(u_{\text{tag}}, v_{\text{tag}})$, Microduck associates it with the segmented person instance $M_m$ directly above the ankle (`u_person ≈ u_tag`, `v_person_bottom ≈ v_tag`) and locks $\mathbf{e}_{\text{mother}}^* = \mathbf{e}_m$.
    3. **`Head 3: yolo26n-pose` (`On-Demand Only During "Look Up"`, `< 0.35 ms`):**
       - Evaluates `model.23.one2one_cv4_kpts` (`17 × 3` keypoints) on the shared neck features.
- **Complete Interactive State Machine:**
  1. **`FOLLOWING_MOTHER` (Default from `t = 0`):** Tracks the Ankle Tag in `2.5D/3D` (`anxious_mode` + `DfD` focus sweep if occluded) while continuously associating the Ankle Tag with **Mother's `yolo26n-seg` instance above it**.
  2. **`LOOK_UP_POSE_CHECK` (Triggered by saying `"look up, please"` into Whistle S2T):**
     - Pitches camera upward (`theta_head_vol = -28°`) and runs **`Head 3 (yolo26n-pose)`**.
     - Checks keypoints `5,6` (`shoulders`), `7,8` (`elbows`), and `9,10` (`wrists`) for the **"Hugging / Arms-Crossed" Key Pose** (wrists crossed past chest midline toward opposite shoulders).
     - **If NO Hugging Pose:** Performs a **Confused Head Tilt (`head_roll = ±18°` + head shake)** and resumes `FOLLOWING_MOTHER`.
     - **If Hugging Pose Detected:** Triggers **`Head 2 (yolo26n-seg)` Instance Imprinting** on the person in front ($\mathbf{e}_{\text{imprint}}^*$), transitioning to `FOLLOWING_IMPRINT`.
  3. **`FOLLOWING_IMPRINT` (Imprinted on the Hugger):**
     - Keeps looking at the imprinted person (`gaze servoing` on $M_{\text{imprint}}$ centroid) and follows their 3D segmented instance in `2.5D` (`D* Lite` + `Anxious Sprint` + `DfD` focus on occlusion), ignoring the original ankle tag until told to stop!
  4. **`RETURNING_TO_MOTHER` (Triggered by saying `"cut it out, please"` into Whistle S2T):**
     - Clears $\mathbf{e}_{\text{imprint}}^*$, performs a **zero-radius spin scan (`vx = 0, wz = 1.35 rad/s`)** matching visible `yolo26n-seg` person instances against **Mother's stored embedding $\mathbf{e}_{\text{mother}}^*$** (and Mother's last known 3D position $\mathbf{p}_{\text{mother}}^W$), walks back to Mother, re-locks the **Ankle Tag**, and resets the party trick to `FOLLOWING_MOTHER`!

---

## 3. Updated Full-Stack CPU & RAM Headroom Budget (With All 5 New Upgrades)

| # | Subsystem on `Raspberry Pi Zero W` (`1 GHz ARM11` + `VideoCore IV`) | Rate | Latency (`C++` / `NCNN INT8`) | % of `1 GHz` ARM11 CPU | RAM Footprint |
| :-: | :--- | :---: | :---: | :---: | :---: |
| **1** | **100 Hz IMU 3D Euler + 14-DoF FK + Avian VOR Head Stabilizer + Body Collision Filter** | `100 Hz` | `0.055 ms` | **`0.55%`** | `4.8 KB` |
| **2** | **50 Hz RL Locomotion Policy (`xgoduck_walk.npz` + Anxious Sprint + Spin-in-Place)** | `50 Hz` | `0.42 ms` | **`2.10%`** | `148.0 KB` |
| **3** | **VideoCore IV $16\times 16$ Hardware Optical Flow (`20×15` H.264 Inline Vectors)** | `10 Hz` | `0.18 ms` (`0%` GPU) | **`0.18%`** | `3.8 KB` |
| **4** | **`CT-DM-VLIO` (`64`-Patch Direct Photometric + `WNOA GP-SE(3)` Deskew + FK Scale Lock)** | `10 Hz` | `0.48 ms` | **`0.48%`** | `14.6 KB` |
| **5** | **`YOLO26-Microduck` Shared `C3k2` Backbone + `Head 1 (depth)` + `Head 2 (yolo26n-seg)` @ `320×240`** | `10 Hz` | **`13.40 ms`** (`NCNN INT8`) | **`13.40%`** | `485.0 KB` |
| **6** | **`Head 3 (yolo26n-pose)` 17-Keypoint Head (Shared Backbone, On-Demand in `LOOK_UP` Only)** | On-Demand | `0.35 ms` (`0.0 ms` walking) | **`0.00%` Walking** (`0.35%` in `LOOK_UP`) | `42.0 KB` |
| **7** | **Doubt-Triggered 2-Frame Depth-from-Defocus (`DfD` Sharpness Ratio LUT)** | On-Doubt | `0.22 ms` | **`0.22%`** | `2.0 KB` |
| **8** | **FLaME-Lite Scale Lock + Dual $80\times 80$ (`3.0 cm`) Textured `2.5D` Maps (`2×2` RGB565 Swatches)** | `10 Hz` | `2.45 ms` | **`2.45%`** | `121.6 KB` |
| **9** | **Social Imprinting Tracker (`Mother Seg <-> Ankle Tag` + `Imprint Re-ID`) + `D* Lite` Planner** | `10 Hz` | `1.65 ms` | **`1.65%`** | `156.0 KB` |
| **10** | **Cactus Whistle S2T (`whistle_d4.cact`) + Cactus Needle 3 (`duck_4l.cact`) Voice Brain** | On-Demand PTT | `~98 ms` (`Zero 2 W`/PC) / `~310 ms` (`Zero W`) | **`0.00%` Idle** | `25.2 MB` (`.cact` mmap) |
| — | **Total Continuous Load & Free Headroom** | **`100/50/10 Hz`** | — | **`21.03%` Used / `78.97%` Free CPU Headroom!** | **`26.18 MB / 512 MB` (`94.9%` Free RAM!)** |
