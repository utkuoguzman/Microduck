# 🦆 Microduck / XGO-Duck Embodied AI Suite

<p align="center">
  <img src="docs/media/microduck_gifs/cad-exploded.gif" alt="Microduck Exploded CAD" width="48%">
  <img src="docs/media/microduck_gifs/real-walk.gif" alt="Microduck Walking" width="48%">
</p>

An end-to-end **Embodied AI, MuJoCo Physics Simulation, Visual-Legged-Inertial Odometry (`CT-DM-VLIO`), Dual-Head `YOLO26-Microduck` Perception, Dual `2.5D` World Mapping, `D* Lite` Path Planning, Hardware-in-the-Loop (HIL), Voice-to-Action, and Custom Electronics** repository for building and running the **15-DoF Microduck / XGO-Duck** bipedal robot using:

- **High-Level Compute:** **Raspberry Pi Zero W (v1.1 / Zero 2 W)** (`512 MB RAM`, runs all 29 RL policies in Pure-NumPy `.npz` at `50 Hz`, `100 Hz` Avian VOR Head Stabilizer, `64`-patch `CT-DM-VLIO` + `320×240` `YOLO26-Microduck` Dual-Head + `80×80` (`3.0 cm`) `D* Lite` at `10 Hz`, and `Cactus Whistle S2T` + `Needle 3` on-demand with **`80.1%` continuous CPU headroom**)
- **Real-Time MCU & Built-in Servo Programmer:** **ESP32-C3 SuperMini** (`ESP32-C3FN4`, `160 MHz` RISC-V, 16-pin `22.5×18 mm`, with hardware `UART0` + `UART1` + Native USB Serial/JTAG; only 6 signal pins wired, running at **`19.5%` CPU load** / **`80.5%` free headroom**!) driving 15× **Feetech HD-1910-C001 (`7.4V–8.4V`)** TTL serial bus servos at `1,000,000` baud + `100 Hz` 6-axis IMU (`QMI8658A` / `MPU6050`) + `GPIO0` battery voltage monitor
- **3-Hour Convention Power System:** **2× Hot-Swap `2S1P 18650 High-Drain Li-Ion` Packs** (`Sony/Murata VTC6` or `Molicel P30B`, `3,000 mAh 30A`, `7.4V`, `~98g` per pack = **`6,000 mAh` / `44.4 Wh` total** for `3+ hours` of convention walking while keeping robot weight nimble at `~520g`)
- **Wireless Smartphone Push-to-Talk & Voice-to-Action Brain (~98 ms latency):** **Option A Smartphone Web UI PTT (`🎙️ Hold to Speak` over 2.4 GHz Wi-Fi Hotspot — no onboard `INMP441` needed!)** $\rightarrow$ **Cactus Whistle S2T** (`whistle_d4.cact`, `14.5 MB`) speech-to-text + **Cactus Needle 3** (`duck_4l.cact`, `10.7 MB`) *"The Polite Duck"* function-calling brain (refuses and shakes its head `"NO"` if you don't say *"please"*!)
- **Unified `YOLO26-Microduck` Dual-Head Perception + Dual `2.5D` World Maps + `D* Lite` Ankle-Following + Avian VOR Head Stabilizer:**
  - **Shared `0.125`-Width `C3k2` Backbone (`320×240` $\rightarrow$ `20×15 = 300` Stride-16 Macroblocks, `72,536` params, `~0.090 GFLOPs`):** Built from the identical 17-block backbones of `yolo26n-depth.pt` and `yolo26n-sem.pt`, feeding **Head 1** (`uint8` Log-Depth $\rightarrow$ **256-Byte LUT** with zero `exp()` calls) and **Head 2** (Binary Semantics: `0: STATIC_OBJECT` vs. `1: DYNAMIC_OBJECT [HUMAN ONLY]`).
  - **Dual $80\times 80$ (`2.40 m × 2.40 m` @ `3.0 cm`, `6,400` Cells) `2.5D` World Maps:** Supports **`Object-Behind-Object`** world indexing across **Map 1** (`Static 2.5D Kalman Elevation & World Triangle Mesh`) and **Map 2** (`Dynamic 2.5D Human Occupancy & 0.80 s Predictive Velocity Risk Cone`).
  - **2.5D/3D Human Ankle Tag Tracker + Occlusion Anxious Sprint (`0.35 m/s`) + Width-Aware (`w = 0.16 m`) Incremental `D* Lite` Planner:** Tracks a human's fiducial Ankle Tag in 3D, locks the goal to the **3D position of the tag's last-seen location (`last_seen_xyz`)** when occluded behind an obstacle, and sprints around the obstacle at **`0.35 m/s`** using Koenig & Likhachev's incremental `D* Lite` planner with `16 cm` C-space robot width inflation.
  - **Zero-Radius Turn-in-Place (`A`/`D` Spin Around Body Position) + `100 Hz` Avian Double-Pendulum VOR Head Stabilizer:** Pressing `A` or `D` alone commands a pure zero-radius pivot (`vx = 0.0, wz = ±1.35 rad/s` $\approx 85^\circ/\text{s}$, `< 2.3 cm` drift), while the `100 Hz` Avian VOR stabilizer separates **voluntary** head commands from **stepping-consequential** lower-neck swing & trunk roll/pitch (`grav_b`, `gyro_b`), feeding active counter-inputs into `head_pitch` (`ID 31`) and `head_roll` (`ID 33`) to cut camera roll wobble by **`81.7%` (`1.27°` std)** and pitch wobble by **`86.3%` (`1.63°` std)**.
- **30-Skill RL Policy Zoo:** 29 distinct Reinforcement Learning neural networks covering omnidirectional walking (`0.29 m/s`), anxious occlusion sprint (`0.35 m/s`), roller-skating, somersault (`roulade`), **explosive backflips**, Michael Jackson moonwalk, groove/rave dances, headstands, one-legged flamingo balance, polite bow, and soccer kicks.

---

## 📐 Hardware Schematic

<p align="center">
  <img src="diagrams/Microduck_PiZeroW_ESP32_EasyEDA.png" alt="Microduck Hardware Schematic" width="100%">
</p>

- **Complete Build & Wiring Guide:** [`docs/BUILD_AND_WIRING_GUIDE.md`](docs/BUILD_AND_WIRING_GUIDE.md)
- **Perception, Mapping & `D* Lite` Planning Roadmap:** [`docs/PERCEPTION_AND_PLANNING_ROADMAP.md`](docs/PERCEPTION_AND_PLANNING_ROADMAP.md)

---

## 🗂️ Repository Directory Structure

```text
Microduck/
├── src/                                  # Core Python/C++ Runtime, Simulator, SLAM, YOLO26, D* Lite, S2T & Needle 3
│   ├── xgoduck_sim_and_hil.py            # Main MuJoCo Simulator + Web UI (:9527) + HIL UDP (:9528)
│   ├── yolo26_microduck_multitask.py     # YOLO26 Dual-Head (Depth LUT + Binary Sem) + Dual 2.5D Maps + C-Space D* Lite
│   ├── gtsam_slam.py                     # GTSAM 4.3 LeggedEstimator + TUM DM-VIO + iSAM2 Factor-Graph SLAM
│   ├── c_dm_vlio/                        # Bare-Metal C/C++17 DM-VLIO Engine (4.22 KB RAM, 0.114 µs/tick)
│   │   ├── microduck_dm_vlio.h           # Zero-malloc C/C++ header (SE(2)/SE(3), 5-DoF FK, 48-patch DM-VIO)
│   │   ├── microduck_dm_vlio.cpp         # C++17 implementation + ctypes DLL export + standalone benchmark
│   │   └── microduck_dm_vlio.dll         # Compiled native shared library loaded automatically by Python
│   ├── policy_zoo.py                     # 30-Skill RL Policy Zoo & Cactus Needle 3 Router
│   ├── whistle_stt.py                    # Cactus Whistle Speech-to-Text (S2T) Engine
│   ├── numpy_policy.py                   # Pure-NumPy MLP inference engine (0.08 ms PC / 1.8 ms Pi Zero W)
│   └── pi_zero_w_runtime/
│       └── pi_zero_client.py             # Standalone 50 Hz RL + HIL client for Raspberry Pi Zero W (v1.1)
│
├── firmware/                             # Microcontroller Flashes / Sketches
│   ├── esp32_rl_bridge/
│   │   └── esp32_rl_bridge.ino           # ESP32-C3 SuperMini 100 Hz DQS1/DQC1 Bridge (19.5% RISC-V CPU load)
│   ├── esp32_xgoduck_bridge/
│   │   └── esp32_xgoduck_bridge.ino      # Multi-ESP32 100 Hz Servo/IMU Bridge + Built-In Feetech Programmer
│   └── uno_q_reference/                  # Reference Arduino Uno Q Zephyr sketch & protocol headers
│
├── 3d_models/                            # 3D Printable STLs, TPU Parts & 3MF Plates
│   ├── xgoduck_v2_structure_stls/        # Official named XGO-Duck V2 STLs (body, head, legs, TPU feet/beak, tires)
│   ├── xgoduck_v2_numbered_stls/         # Numbered XGO-Duck V2 kit STL set
│   └── microduck_print_plate.3mf         # Multi-plate 3MF print project
│
├── ml_checkpoints/                       # Machine Learning Models & Weights
│   ├── yolo26n-depth/                    # YOLO26n-Depth checkpoint (yolo26n-depth.pt) + Multitask YAML
│   ├── yolo26n-sem/                      # YOLO26n-Semantic checkpoint (yolo26n-sem.pt, identical 17-block backbone)
│   ├── models_npz/                       # All 29 RL policies exported to lightweight Pure-NumPy (.npz)
│   ├── onnx_core/                        # Core XGO-Duck & Microduck ONNX policies (walk, getup, kick, roulade, etc.)
│   ├── hf_zoo/                           # 20 Hugging Face Community & Pollen Robotics RL ONNX policies
│   ├── cactus_needle/                    # Needle 3 Polite Duck tool-calling weights (duck_4l.cact, 10.7 MB)
│   └── cactus_whistle/                   # Cactus Whistle S2T weights (whistle_d4.cact, 14.5 MB & whistle.cact)
│
├── simulation/                           # MuJoCo MJCF Scenes, Collision Meshes & Actuator Physics
│   ├── xgoduck_mjcf/                     # XGO-Duck scene.xml (with steps, ramp, bollard & 3D Human Ankle Tag)
│   ├── microduck_mjcf/                   # Original Microduck MJCF & URDF models
│   └── bam_actuator/                     # BAM Feetech HD-1910M (1910_m6.json) Stribeck & voltage-drop model
│
├── diagrams/                             # Hardware Schematics & PCBA Layouts
│   ├── Microduck_PiZeroW_ESP32_EasyEDA.* # Pure-white A3 EasyEDA Schematic (PNG, SVG, JSON, HTML)
│   └── reference_pcba/                   # Official XGO-Duck PCBA schematics, BOM & silkscreen layouts
│
├── tools/                                # Build, Conversion, Schematic & Calibration Utilities
│   ├── run_dmvio_vs_gp_experiment.py     # Live MuJoCo + CT-DM-VLIO + YOLO26 + D* Lite + Ankle Tag Inspector (:9530)
│   ├── gtsam_toy_inspector.py            # White-box GTSAM 4.3 5-toy matrix, covariance & Bayes Tree CLI
│   ├── export_onnx_to_numpy.py           # Converts & verifies all 29 .onnx policies -> .npz
│   ├── generate_easyeda_schematic.py     # Generates the A3 EasyEDA schematic SVG/PNG/JSON/HTML
│   ├── bno08x_calibrate_ui.py            # IMU mounting orientation calibration tool
│   └── whistle_tools/                    # Cactus Whistle layer stripper (whistle_strip.py) & NumPy ref
│
├── results/                              # Verification Benchmarks & Test Reports
│   ├── whistle_needle_e2e_benchmark.md   # End-to-end Voice -> Whistle -> Needle 3 -> MuJoCo latency report
│   └── policy_export_verification.json   # Numerical accuracy & latency metrics for all 29 .npz models
│
├── docs/                                 # Documentation, Roadmaps, Visualizers, BOM & Media
│   ├── Microduck visualizer.html         # Interactive TUM DM-VIO Pangolin 3D + GTSAM GP + D* Lite Inspector
│   ├── PERCEPTION_AND_PLANNING_ROADMAP.md# Full-stack CT-DM-VLIO, YOLO26 Dual-Head, 2.5D Maps & D* Lite Roadmap
│   ├── BCM2835_PI_ZERO_HARDWARE_SECRETS.md# 10 Bare-Metal Pi Zero W (BCM2835) C/C++ Optimization Recipes
│   ├── BUILD_AND_WIRING_GUIDE.md         # Step-by-step Pi Zero W + ESP32-C3 + Feetech 1910 build guide
│   ├── Assembly_Guide.pdf                # Official visual mechanical assembly manual
│   ├── BOM.md / PRINTING.md / FAQ.md     # Hardware bill of materials, 3D print settings & troubleshooting
│   └── media/                            # Robot photos, print orientation reference & GIFs
│
└── vendor/                               # Cleanly Vendored Upstream Reference Packages
    ├── xgoduck_runtime_arduino/
    ├── xgoduck_rl/
    ├── needle-duck/
    ├── whistle-esp32/
    └── Microduck-build-tutorial/
```

---

## 🚀 Quickstart

### 1. Launch the Live MuJoCo 3D + `CT-DM-VLIO` + `YOLO26-Microduck` + `D* Lite` Ankle-Tag Inspector
```powershell
& ".venv\Scripts\python.exe" "tools\run_dmvio_vs_gp_experiment.py"
```
- **Live Browser Inspector (`http://127.0.0.1:9530/` & [`docs/Microduck visualizer.html`](docs/Microduck%20visualizer.html)):**
  - **Momentary Hold-to-Drive (`WASD` / `QE`):** Hold keys to walk aggressively (`0.29 m/s`); releasing any key immediately cuts velocity to `0.0` without waiting for `Space`.
  - **2.5D/3D Ankle Tag & Occlusion Anxious Sprint (`🦿 Follow Ankle Tag`, `👁️ Ankle Visible`, `🙈 Occlude Ankle (Anxious!)`, `🚶 Auto-Stroll Ankle`):** Tracks the human's 3D Ankle Tag, locks onto `last_seen_xyz` when occluded behind `lm_8_Occlusion_Bollard`, and sprints at **`0.35 m/s`** along the **C-Space Width-Inflated (`w = 0.16 m`) Incremental `D* Lite`** trajectory.
- **2 Native Desktop Perception Windows:** Opens dedicated real-time windows for `YOLO26n-Depth + Map 1 (Static 2.5D Mesh & D* Lite)` and `YOLO26n-Sem (HUMAN ONLY) + Map 2 (Dynamic 0.8s Risk Cone)`.

### 2. Launch the Unified MuJoCo 3D Simulator + Voice Control (`Whistle S2T` + `Needle 3`) + 30-Skill RL Zoo
Double-click [`run_simulator.bat`](run_simulator.bat) or run:
```powershell
& ".venv\Scripts\python.exe" "src\xgoduck_sim_and_hil.py" --numpy-policy
```
- **Web UI (`http://127.0.0.1:9527`):** Includes walk joysticks, skill buttons, **`🎙️ Hold to Speak` Whistle S2T voice button**, **30-Skill RL Policy Zoo**, and **Feetech 1910 Servo ID / Center Calibration Programmer**.
- **Terminal CLI:** Type natural language commands (`Please do a backflip`, `Please moonwalk`, `voice` to record from your microphone, or `zoo` to list all 30 RL policies).

### 3. Run the Automated Verification Suites
```powershell
# Verify YOLO26-Microduck Dual-Head + Dual 2.5D Maps + C-Space Width (w=0.16m) D* Lite + 3D Ankle Tag Occlusion
& ".venv\Scripts\python.exe" "src\yolo26_microduck_multitask.py"

# Verify Cactus Whistle S2T + Needle 3 Polite Gate + MuJoCo 50 Hz RL Zoo
& ".venv\Scripts\python.exe" "src\xgoduck_sim_and_hil.py" --whistle-test

# Verify GTSAM 4.3 LeggedEstimator + TUM DM-VIO + C++ DM-VLIO DLL in MuJoCo
& ".venv\Scripts\python.exe" "src\xgoduck_sim_and_hil.py" --slam-test --headless-test
```

---

## 🧭 Full-Stack Architecture: `CT-DM-VLIO` + `YOLO26-Microduck` Dual-Head + `D* Lite` + `Whistle S2T & Needle 3`

> - **📄 Complete Block-by-Block Architecture & Roadmap:** [`docs/PERCEPTION_AND_PLANNING_ROADMAP.md`](docs/PERCEPTION_AND_PLANNING_ROADMAP.md)
> - **🎛️ Interactive 3D Pangolin + GTSAM GP + `D* Lite` Visualizer:** [`docs/Microduck visualizer.html`](docs/Microduck%20visualizer.html)
> - **🍓 Raspberry Pi Zero W (`BCM2835`) Bare-Metal Optimization Reference:** [`docs/BCM2835_PI_ZERO_HARDWARE_SECRETS.md`](docs/BCM2835_PI_ZERO_HARDWARE_SECRETS.md)

```mermaid
flowchart TD
    subgraph S0["Stage 0: ESP32-C3 SuperMini 100 Hz Real-Time Bridge (19.5% RISC-V CPU Load, Wi-Fi OFF)"]
        C3_IMU["QMI8658A / MPU6050 Trunk IMU\n(400 kHz I2C on GPIO8 SDA / GPIO9 SCL)"]
        C3_SRV["15× Feetech HD-1910M Servo Bus\n(1 Mbps Half-Duplex UART1 on GPIO4 TX1 / GPIO5 RX1)"]
        C3_UART["Framed DQS1 (240B @ 100Hz) / DQC1 (80B @ 50Hz)\n(921,600 baud UART0 on GPIO20 RX0 / GPIO21 TX0 or USB-C)"]
        C3_IMU --> C3_UART
        C3_SRV <--> C3_UART
    end

    subgraph S1["Stage 1: Metric Odometry & Hardware Optical Flow on Pi Zero W (Always-On Core)"]
        CAM["CSI Head Camera (110° FOV, 320×240 Native -> 160×120)"]
        IMU["100 Hz IMU + 14-DoF Foot/Neck FK + Avian VOR Head Stabilizer"]
        VC4["Pi VideoCore IV H.264 Inline Motion Vectors (16×16 Macroblocks, 0% GPU Load)"]
        DMVIO["CT-DM-VLIO (DM-VIO + WNOA GP-SE(3) Rolling-Shutter Deskew)\nPose T_WB(t), Scale s=1.000, 64 Metric Patches"]
        C3_UART --> IMU
        CAM --> DMVIO
        IMU --> DMVIO
        CAM --> VC4
        VC4 -->|"Static Flow Prior + Dynamic Residual Mask"| DMVIO
    end

    subgraph S23["Stage 2: Unified Dual-Head YOLO26-Microduck C3k2 Backbone (320×240 -> 20×15=300 Macroblocks)"]
        BACKBONE["Micro-Scaled Shared C3k2 Backbone (Blocks 0..16 Identical in depth & sem)\n320×240 Input, Width=0.125 [8, 16, 32, 64], 72,536 Params (~0.090 GFLOPs)"]
        HEAD1["Head 1: Stride-16 Macroblock Log-Depth (from yolo26n-depth.pt)\n1×1 Conv -> Raw uint8 Log-Depth -> 256-Byte LUT ρ = exp(-L) (Zero exp() Overhead)"]
        HEAD2["Head 2: Stride-16 Binary Semantics (from yolo26n-sem.pt)\n1×1 Conv -> Collapses 19 Classes into 2 Macroblock Tags:\n0: STATIC_OBJECT | 1: DYNAMIC_OBJECT (HUMAN ONLY)"]
        CAM --> BACKBONE
        BACKBONE --> HEAD1
        BACKBONE --> HEAD2
    end

    subgraph MAP["Stage 3: Dual-Layer 80×80 (2.40m × 2.40m @ 3.0cm, 6,400 Cells) 2.5D World Maps (Object-Behind-Object)"]
        SCALE["FLaME-Lite Metric Scale Lock (α, β)\nLeast-Squares Fit of LUT Inverse Depth to 64 Static DM-VIO Anchors"]
        MAP1["MAP 1: Static 2.5D Elevation Map & World-Space Triangle Mesh\nKalman Elevation (z, σ_z) -> 2×2 World Grid-Quad Triangulation\n(flat / ramp / step / obstacle)"]
        MAP2["MAP 2: Dynamic 2.5D Human Occupancy & 0.80s Velocity Risk Cone\nFast Decay (τ=0.28s) + 0.80s Forward Predictive Velocity Risk Cone"]
        HEAD1 --> SCALE
        DMVIO -->|"64 Metric 3D Anchor Points"| SCALE
        HEAD2 -->|"0: STATIC_OBJECT"| SCALE --> MAP1
        HEAD2 -->|"1: DYNAMIC_OBJECT (HUMAN)"| MAP2
        VC4 -->|"2D Motion Vector (du, dv)"| MAP2
    end

    subgraph S4["Stage 4: 2.5D/3D Ankle Tag + C-Space Width (w=0.16m) D* Lite + Avian VOR Head Stabilizer"]
        TAG["2.5D/3D Human Ankle Tag Tracker\nVisible: Live 3D [X_tag, Y_tag, Z_tag] | Occluded: Goal = last_seen_xyz + Anxious Sprint (0.35 m/s)"]
        PLAN["Incremental D* Lite Mesh Planner (Koenig & Likhachev Fig. 4, 80×80 @ 3.0cm)\nC-Space Robot Width Inflation (w=0.16m, r_hard=0.08m, r_soft=0.14m)"]
        RL50["50 Hz RL Policy Zoo (29 .npz Models) + 100 Hz Avian VOR Head Counter-Stabilizer\nWalk (0.29 m/s) | Anxious Sprint (0.35 m/s) | Zero-Radius Spin-in-Place (A/D, ±1.35 rad/s)"]
        CAM --> TAG
        MAP1 -->|"Foreground Occluder Ray-Cast + C-Space Width Cost"| PLAN
        MAP2 -->|"Dynamic 2.5D Risk Cone Cost"| PLAN
        TAG -->|"3D Goal (current_xyz or last_seen_xyz) + Anxious Flag"| PLAN
        PLAN -->|"100 Hz Pure-Pursuit Twist [vx, vy, wz]"| RL50
        RL50 -->|"50 Hz DQC1 + 100 Hz Roll/Pitch Counter-Input"| C3_UART
    end

    subgraph S5["Stage 5: Voice-to-Action Cognitive Brain (Event-Driven PTT Worker)"]
        PTT["Smartphone Web UI Push-to-Talk (🎙️ Hold to Speak)\n16 kHz PCM Audio over 2.4 GHz Wi-Fi Hotspot (0% Idle CPU)"]
        WHISTLE["Cactus Whistle S2T (whistle_d4.cact, 14.5 MB)\n4-Layer Laddered Decoder + Hadamard/Monarch Kronecker MLPs (~44.6 ms)"]
        NEEDLE["Cactus Needle 3 Polite Duck Brain (duck_4l.cact, 10.7 MB)\nmHC Sinkhorn Residual Mixing + N-Gram Engram Tool Router (~53.0 ms)"]
        PTT --> WHISTLE -->|"Transcript + Polite Gate"| NEEDLE
        NEEDLE -->|"Tool Call: walk() / follow_ankle() / rl_zoo(30 skills) / shake_head()"| RL50
    end
```

---

## 📊 Full-Stack CPU & RAM Headroom Budget (`Raspberry Pi Zero W` + `ESP32-C3 SuperMini`)

### 1. Real-Time MCU: `ESP32-C3 SuperMini` (`160 MHz` RISC-V, `400 KB` SRAM, Wi-Fi OFF)

| Task on `ESP32-C3 SuperMini` | Rate | Execution Time | % of `160 MHz` RISC-V CPU | SRAM Footprint |
| :--- | :---: | :---: | :---: | :---: |
| `QMI8658A` / `MPU6050` 6-Axis IMU (`400 kHz` $\text{I}^2\text{C}$ on `GPIO8/9`) | `100 Hz` | `0.22 ms` | `2.20%` | `1.2 KB` |
| `15× Feetech HD-1910M` `SYNC_WRITE (0x83)` + Round-Robin Feedback (`1 Mbps` `UART1`) | `100 Hz` | `1.68 ms` | `16.80%` | `8.4 KB` |
| `DQS1` (`240 B`) / `DQC1` (`80 B`) Framing, CRC16 (`921.6 kbps` `UART0`) & `GPIO0` ADC | `100 Hz` | `0.05 ms` | `0.50%` | `8.4 KB` |
| **Total `ESP32-C3` Load & Free Headroom** | **`100 Hz`** | **`1.95 ms / 10.0 ms`** | **`19.50%` Used / `80.50%` Free Headroom** | **`18 KB / 400 KB` (`95.5%` Free)** |

### 2. High-Level Compute: `Raspberry Pi Zero W v1.1` (`1 GHz ARM1176JZF-S` + `VideoCore IV`, `512 MB RAM`)

| # | Subsystem on `Raspberry Pi Zero W` | Rate | Latency (Optimized C++ / `NCNN INT8`) | Latency (Pure-NumPy Fallback) | % of `1 GHz` ARM11 CPU (C++/INT8) | % of `1 GHz` ARM11 CPU (NumPy) | RAM Footprint |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **100 Hz IMU 3D Preintegration + 14-DoF Foot/Neck FK + Avian VOR Head Stabilizer** | `100 Hz` | `0.045 ms` | `0.14 ms` | **`0.45%`** | `1.40%` | `4.4 KB` |
| **2** | **50 Hz RL Locomotion Policy (`xgoduck_walk.npz` 3-Layer MLP + Zero-Radius Spin-in-Place)** | `50 Hz` | `0.42 ms` (`VFPv2 RunFast`) | `1.80 ms` | **`2.10%`** | `9.00%` | `148.0 KB` |
| **3** | **VideoCore IV $16\times 16$ Hardware Optical Flow (`H.264 IME` Inline Vectors + Rotation Cancel)** | `10 Hz` | `0.15 ms` (`0%` GPU IME) | `1.80 ms` | **`0.15%`** | `1.80%` | `2.4 KB` |
| **4** | **`CT-DM-VLIO` (`64`-Patch `USADA8` Direct Photometric + `WNOA GP-SE(3)` RS Deskew + FK Scale Lock)** | `10 Hz` | `0.48 ms` | `0.63 ms` | **`0.48%`** | `0.63%` | `14.6 KB` |
| **5** | **`YOLO26-Microduck` Dual-Head `C3k2` (`320×240` $\rightarrow$ `20×15=300` mb, `72,536` params: `Head 1` LUT + `Head 2` Sem)** | `10 Hz` | **`13.40 ms`** (`NCNN INT8`) | `17.50 ms` | **`13.40%`** | `17.50%` | `340.0 KB` |
| **6** | **FLaME-Lite Scale Lock ($\alpha, \beta$) + Dual $80\times 80$ (`3.0 cm`) `2.5D` World Maps (`Map 1` + `Map 2`)** | `10 Hz` | `1.65 ms` | `3.40 ms` | **`1.65%`** | `3.40%` | `70.4 KB` |
| **7** | **`2.5D/3D` Human Ankle Tag Tracker (`detect_and_track_ankle_tag_25d` + Occlusion Ray-Cast)** | `10 Hz` | `0.18 ms` | `0.45 ms` | **`0.18%`** | `0.45%` | `1.2 KB` |
| **8** | **C-Space Width (`w = 0.16 m`) + Incremental `D* Lite` Planner (`80×80` @ `3.0 cm`, Fig. 4 Optimized)** | `10 Hz` | **`1.45 ms`** | `2.38 ms` | **`1.45%`** | `2.38%` | `153.6 KB` |
| — | **Continuous Always-On Walking + Perception + Planning Subtotal** | **`100/50/10 Hz`** | — | — | **`19.86%` Used (`80.14%` Free!)** | **`36.56%` Used (`63.44%` Free!)** | **`~0.73 MB`** (`0.14%` of `512 MB`) |
| **9** | **Cactus Whistle S2T (`whistle_d4.cact`, 4-Layer Laddered Decoder + Hadamard/Monarch MLPs)** | **On-Demand PTT** | `~44.6 ms` (PC / Zero 2 W)<br>`~145 ms` (Pi Zero W v1.1) | — | **`0.00%` Idle**<br>*(Uses spare headroom during PTT)* | **`0.00%` Idle** | **`14.5 MB`** (`.cact` mmap) |
| **10** | **Cactus Needle 3 (`duck_4l.cact`, 4-Layer *"Polite Duck"* mHC + Engram Tool-Calling Brain)** | **On-Demand PTT** | `~53.0 ms` (PC / Zero 2 W)<br>`~165 ms` (Pi Zero W v1.1) | — | **`0.00%` Idle**<br>*(Uses spare headroom during PTT)* | **`0.00%` Idle** | **`10.7 MB`** (`.cact` mmap) |
| — | **Total System Memory & Continuous CPU Headroom (Including `Whistle S2T` + `Needle 3`)** | — | — | — | **`80.14%` Continuous CPU Headroom** | **`63.44%` Continuous CPU Headroom** | **`25.93 MB / 512 MB` (`94.9%` Free RAM!)** |

---

## 🔩 Servo ID Map (`Feetech HD-1910-C001` @ `1,000,000` Baud TTL)

> **No external `FE-URT-2` programmer needed!** Flash [`firmware/esp32_xgoduck_bridge/esp32_xgoduck_bridge.ino`](firmware/esp32_xgoduck_bridge/esp32_xgoduck_bridge.ino) onto your ESP32 and use the Web UI (`http://127.0.0.1:9527`) to assign IDs (`1 -> 10..34`) and electronically calibrate center (`2047`).

| Body Group | Qty | Servo IDs | Joint Names |
| :--- | :-: | :--- | :--- |
| **Left Leg** | 5 | `10, 11, 12, 13, 14` | `left_hip_yaw`, `left_hip_roll`, `left_hip_pitch`, `left_knee`, `left_ankle` |
| **Right Leg** | 5 | `20, 21, 22, 23, 24` | `right_hip_yaw`, `right_hip_roll`, `right_hip_pitch`, `right_knee`, `right_ankle` |
| **Neck & Head** | 4 | `30, 31, 32, 33` | `neck_pitch` (lower), `head_pitch` (upper), `head_roll`, `head_yaw` |
| **Beak / Mouth** | 1 *(Optional)* | `34` | `mouth` (motorized quacking jaw, `0°–30°`) |

---

## 📜 License & Acknowledgements
Licensed under the [Apache-2.0 License](LICENSE). Built upon the open-source work of **Pollen Robotics**, **LuwuDynamics**, **Antoine Pirrone**, **AI-FanGe**, and **Cactus Compute**.
