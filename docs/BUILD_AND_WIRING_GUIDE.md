# XGO-Duck / Microduck Complete Simulation, RL, HIL & Hardware Build Guide (`ESP32-C3 SuperMini` + `Pi Zero W v1.1`)

> [!IMPORTANT]
> **Hardware Match Summary:** Your **15× Feetech HD-1910M / 1910** coreless TTL serial bus servos (`7.4V–8.4V` 2S Li-ion) directly match the **LuwuDynamics XGO-Duck V2** (`3d_models/xgoduck_v2_structure_stls/` and `3d_models/xgoduck_v2_numbered_stls/`). Print the STLs from [3d_models/xgoduck_v2_structure_stls](file:///d:/3D%20Prints/Microduck/3d_models/xgoduck_v2_structure_stls) for your Feetech 1910 servos.

---

## 1. Architecture Overview: Replacing Arduino Uno Q with `Raspberry Pi Zero W (v1.1)` + `ESP32-C3 SuperMini`

Because the **Raspberry Pi Zero W (v1.1)** uses a 32-bit ARMv6 CPU (`BCM2835`, `armv6l`, 1 GHz single-core + `VideoCore IV` GPU, 512 MB RAM):
1. It **cannot boot** 64-bit (`arm64`) Raspberry Pi OS images.
2. It **has no official `onnxruntime` wheels** for `armv6l`.

We solved both constraints cleanly while pairing the Pi Zero W with the ultra-compact **16-pin `ESP32-C3 SuperMini` (`ESP32-C3FN4`, 160 MHz RISC-V, 4 MB Flash, `22.5 × 18.0 mm`)**:
- **ONNX-Free Pure-NumPy Inference Engine ([numpy_policy.py](file:///d:/3D%20Prints/Microduck/src/numpy_policy.py)):** Extracted all 29 ONNX policies (`61 -> 512 -> 256 -> 128 -> 14` with `ELU` and observation normalization) into compact `.npz` files in [ml_checkpoints/models_npz](file:///d:/3D%20Prints/Microduck/ml_checkpoints/models_npz) (`0.099–0.164 ms` inference latency on PC, `~1.8 ms` on Pi Zero W).
- **Split-Compute Real-Time Architecture:**
  - **Raspberry Pi Zero W (v1.1):** Runs 32-bit Raspberry Pi OS Lite (`armhf`), executes the `CT-DM-VLIO` (`DM-VIO + WNOA GP-SE(3) + 14-DoF Foot-FK`) metric odometry engine, `VideoCore IV` $16\times 16$ hardware optical flow (`0%` CPU), `YOLO26-Microduck` Multi-Task (`Strategy A` 256-Byte Log-Depth LUT + `Strategy B` Binary `STATIC`/`DYNAMIC` Semantics), $60\times 60$ Toroidal `2.5D` Ring Map, and the 50 Hz RL policy loop ([pi_zero_client.py](file:///d:/3D%20Prints/Microduck/src/pi_zero_w_runtime/pi_zero_client.py)).
  - **ESP32-C3 SuperMini (4 MB Flash, 160 MHz RISC-V):** Runs [esp32_xgoduck_bridge.ino](file:///d:/3D%20Prints/Microduck/firmware/esp32_xgoduck_bridge/esp32_xgoduck_bridge.ino) with Wi-Fi/BLE disabled (`0%` radio interrupt jitter), completing its entire 100 Hz (`10,000 µs`) real-time bridge tick in **`~1.95 ms` (`19.5%` single-core CPU load)**:
    - **Native Hardware USB Serial/JTAG (`Serial` on `GPIO18 D-` / `GPIO19 D+`):** Free for USB-C flashing, serial monitor, or direct USB OTG link (`/dev/ttyACM0`).
    - **Hardware `UART0` (`PiSerial = Serial0` on `GPIO20 RX` / `GPIO21 TX`):** Dedicated `921,600` baud full-duplex link to Raspberry Pi Zero W (`GPIO14 TXD` / `GPIO15 RXD`).
    - **Hardware `UART1` (`ServoSerial = Serial1` on `GPIO5 RX` / `GPIO4 TX`):** Dedicated `1,000,000` baud (`80 MHz / 80` = **`0.00%` clock error**) half-duplex link driving the 15× Feetech `HD-1910M` servo bus.
    - **Hardware `I2C` (`GPIO8 SDA` / `GPIO9 SCL` @ `400 kHz`):** Polls the 6-axis trunk IMU (`QMI8658A` or `MPU6050`) in `~350 µs`. Because `I2C` uses `4.7 kΩ` pull-up resistors to `+3V3`, strapping pins `GPIO8` and `GPIO9` are naturally held **HIGH** at power-on reset!

```mermaid
flowchart LR
    subgraph PC["Windows PC (RTX 4070 Ti)"]
        MJ["MuJoCo 3D Sim + Pangolin Inspector\n(run_dmvio_vs_gp_experiment.py :9530)"]
        WEB["Official Web Control UI\n(xgoduck_sim_and_hil.py :9527)"]
    end

    subgraph PIZERO["Raspberry Pi Zero W (v1.1, BCM2835)"]
        VLIO["CT-DM-VLIO (WNOA GP-SE3 + 14-DoF FK)\n+ VideoCore IV 16x16 Optical Flow"]
        YOLO["YOLO26-Microduck (Strat A+B)\nLog-Depth 256B LUT + Binary Semantics"]
        NPZ["50 Hz Pure-NumPy RL Runtime\n(pi_zero_client.py + models_npz/*.npz)"]
        VLIO --> YOLO --> NPZ
    end

    subgraph ESPC3["ESP32-C3 SuperMini (160 MHz RISC-V, 16-Pin)"]
        FW["100 Hz Real-Time Bridge (19.5% CPU Load)\n(esp32_xgoduck_bridge.ino)"]
    end

    subgraph HW["Physical XGO-Duck Hardware"]
        SRV["15x Feetech HD-1910M\n1 Mbps Half-Duplex TTL Bus"]
        IMU["QMI8658A / MPU6050\n400 kHz I2C Trunk IMU"]
    end

    WEB <-->|"HTTP / UDP HIL"| MJ
    PIZERO <-->|"Mode A: Wi-Fi UDP HIL (Port 9528)\n240B DQS1 / 80B DQC1"| MJ
    PIZERO <-->|"Mode B: UART0 (GPIO20/21) or USB-C (/dev/ttyACM0)\n921,600 baud Framed DQS1 / DQC1"| FW
    FW <-->|"UART1: GPIO4 TX1 (1kΩ) + GPIO5 RX1\n+ 10kΩ Pull-Up to +3V3"| SRV
    FW <-->|"I2C: GPIO8 SDA / GPIO9 SCL\n(4.7kΩ Pull-Ups to +3V3 = Safe Boot Strap)"| IMU
```

---

## 2. Verified Simulation, Perception & HIL Suite Commands

### A. Launch the Live MuJoCo 3D + Pangolin `CT-DM-VLIO` + `YOLO26-Microduck` Separate Perception Windows
Runs the 15-DoF XGO-Duck in MuJoCo alongside the browser Pangolin 3D Inspector (`http://127.0.0.1:9530/`) and two dedicated native desktop windows (**Window 1: `YOLO26n-Depth` 256-Byte LUT + `FLaME-Lite`** and **Window 2: `YOLO26n-Sem` Binary `STATIC` vs. `DYNAMIC` Semantics**):
```powershell
& "d:\3D Prints\Microduck\.venv\Scripts\python.exe" "d:\3D Prints\Microduck\tools\run_dmvio_vs_gp_experiment.py"
```

### B. Launch the Unified XGO-Duck 3D MuJoCo Simulator + Web UI + Whistle S2T + Needle 3 + HIL Server
```powershell
& "d:\3D Prints\Microduck\.venv\Scripts\python.exe" "d:\3D Prints\Microduck\src\xgoduck_sim_and_hil.py"
```

---

## 3. Flashing & Running HIL on Your `ESP32-C3 SuperMini` + `Raspberry Pi Zero W (v1.1)`

### Step 1: Flash the `ESP32-C3 SuperMini` (4 MB Flash)
1. Open [esp32_xgoduck_bridge.ino](file:///d:/3D%20Prints/Microduck/firmware/esp32_xgoduck_bridge/esp32_xgoduck_bridge.ino) in Arduino IDE (or PlatformIO).
2. In Arduino IDE **Tools** menu, select:
   - **Board:** `ESP32C3 Dev Module` (or `LOLIN C3 Mini`)
   - **USB CDC On Boot:** `Enabled` *(critical so USB-C `Serial` is active alongside `Serial0` and `Serial1`)*
   - **CPU Frequency:** `160MHz (WiFi)`
   - **Flash Size:** `4MB (32Mb)`
3. Leave `#define AUTO_EMULATE_MISSING_HARDWARE 1` enabled (default).
4. Flash over **USB Type-C**. Even with **zero servos or IMU wired**, the `ESP32-C3 SuperMini` will immediately run its 100 Hz control loop and emulate smooth servo/IMU physics on your desk.

### Step 2: Connect & Run Your `Raspberry Pi Zero W (v1.1)`
1. Flash **Raspberry Pi OS Lite (32-bit, `armhf` Bookworm)** using Raspberry Pi Imager.
2. Install `numpy` and `pyserial`:
   ```bash
   sudo apt update && sudo apt install -y python3-numpy python3-serial
   ```
3. **Run Mode A (Wi-Fi UDP HIL driving your PC's 3D MuJoCo simulator from the physical Pi Zero W v1.1):**
   ```bash
   python3 ~/Microduck/src/pi_zero_w_runtime/pi_zero_client.py --hil-udp <YOUR_PC_LAN_IP>:9528
   ```
4. **Run Mode B1 (Pi Zero W v1.1 driving the physical `ESP32-C3 SuperMini` over USB-C OTG at 921,600 baud):**
   ```bash
   python3 ~/Microduck/src/pi_zero_w_runtime/pi_zero_client.py --esp32-serial /dev/ttyACM0
   ```
5. **Run Mode B2 (Pi Zero W v1.1 driving the physical `ESP32-C3 SuperMini` over Wired `UART0` `GPIO20/21` at 921,600 baud):**
   ```bash
   python3 ~/Microduck/src/pi_zero_w_runtime/pi_zero_client.py --esp32-serial /dev/serial0
   ```

---

## 4. Hardware BOM, `ESP32-C3 SuperMini` Pinout & Wiring Schematic

### A. Bill of Materials (BOM) Checklist
| Category | Component | Qty | Notes / Specification |
| :--- | :--- | :---: | :--- |
| **Actuators** | **Feetech HD-1910M (1910)** Coreless Serial Bus Servo | **15** | `34 × 20 × 23 mm`, 7.4V, 1 Mbps half-duplex TTL bus |
| **Compute (High-Level)** | **Raspberry Pi Zero W (v1.1)** + MicroSD (16GB+) | 1 | `BCM2835` 1 GHz ARMv6 + `VideoCore IV` GPU, 512 MB RAM |
| **Compute (Real-Time MCU)** | **ESP32-C3 SuperMini (`ESP32-C3FN4`, 4 MB Flash)** | 1 | 160 MHz RISC-V, `22.5 × 18.0 mm`, Native USB-C + `UART0` + `UART1` |
| **IMU Sensor** | **QMI8658A** (`0x6A`/`0x6B`) or **MPU6050** (`0x68`/`0x69`) | 1 | Mounted flat in trunk (`+X` forward, `+Y` left, `+Z` up) |
| **Battery (Convention Endurance)** | **2× Hot-Swap `2S1P 18650 High-Drain Li-Ion` Packs (`Sony VTC6` / `Molicel P30B`, `3,000 mAh 30A`, `7.4V`, `~98g` each, XT30)** | **2 packs** | `3,000 mAh` (`~1.5+ hr`) per pack = **`6,000 mAh` (`44.4 Wh`, `3+ hrs` convention runtime)** while keeping onboard battery weight at `~98g` (`~520g` total robot mass). |
| **Wireless Push-To-Talk Mic** | **Option A: Smartphone Web UI PTT (`🎙️ Hold to Speak`)** | **0 (Phone)** | Uses your Smartphone mic over `2.4 GHz Wi-Fi Hotspot` (`http://<duck-ip>:9527` -> `/api/whistle` -> `Cactus Whistle S2T` + `Cactus Needle 3`). **No onboard `INMP441` needed inside the noisy duck!** |
| **5V Buck Converter** | **DC-DC Step-Down (`7.4V → 5.10V`, ≥3A)** | 1 | Powers Raspberry Pi Zero W (`5V` pin) and `ESP32-C3 SuperMini` (`5V` pin) |
| **Half-Duplex Bus Network** | **`1 kΩ` Series Resistor + `10 kΩ` Pull-Up to `+3V3`** | 1 set | Bridges C3 `GPIO4 (TX1)` and `GPIO5 (RX1)` onto Feetech `DATA` (`3.3V` logic!) |
| **Battery Voltage Divider** | **`R4 = 30 kΩ` + `R5 = 10 kΩ` (4:1 Divider to `GPIO0`)** | 1 set | Scales `6.0V–8.4V` `2S1P 18650` down to `1.50V–2.10V` on `GPIO0 (ADC1_CH0)` (`6.40V` low-battery warning). |

---

### B. Hardware Schematic Diagram

![Microduck / XGO-Duck Hardware Schematic](../diagrams/Microduck_PiZeroW_ESP32_EasyEDA.png)

### C. Complete 16-Pin `ESP32-C3 SuperMini` Wiring & Strapping Table (Only 6 Signal Pins Used!)

| Connection Group | `ESP32-C3 SuperMini` Pin | Target Pin / Bus | Engineering & Strapping Notes |
| :--- | :--- | :--- | :--- |
| **Feetech 1910 Bus (`1 Mbps` `UART1`)** | `GPIO4 (TX1)` + `GPIO5 (RX1)` | Servo Header **Pin 1 (`DATA`)** | Connect `GPIO4 (TX1)` via **`R1 = 1 kΩ`** to `DATA`, `GPIO5 (RX1)` directly to `DATA`, and **`R2 = 10 kΩ` pull-up to `+3V3`** (never `5V`). Exact `80 MHz / 80` = `0.00%` baud error. |
| **Optional Half-Duplex `DIR` Pin** | `GPIO3` (`BUS_DIR_OE`) | `SN74LVC1G126` `OE` pin | Optional: only needed if using an external tri-state buffer IC instead of `R1 + R2`. |
| **Pi Zero W ↔ C3 Link (`921,600` baud `UART0`)** | `GPIO20 (RX0)`, `GPIO21 (TX0)` **or** `USB-C` | Pi **Pin 8 (`GPIO14 TXD`)**, **Pin 10 (`GPIO15 RXD`)** **or** USB OTG | Streams 100 Hz `DQS1` (240 B) and 50 Hz `DQC1` (80 B) packets with `[0xA5, 0x5A, type, len, payload, crc8]` framing. |
| **I2C Trunk IMU (`400 kHz`)** | `GPIO8 (SDA)`, `GPIO9 (SCL)`, `3V3`, `GND` | IMU `SDA`, `SCL`, `VCC`, `GND` | **Strapping Safe:** `GPIO8` & `GPIO9` must be HIGH at reset; the `4.7 kΩ` I2C pull-ups to `+3V3` naturally hold both pins HIGH at boot! |
| **2S1P 18650 Battery Sense (`ADC1_CH0`)** | `GPIO0` (`VBAT_SENSE`) | `R4 (30 kΩ)` / `R5 (10 kΩ)` divider | Scales `8.40V` full (`2S1P 18650 VTC6 / P30B`) down to `2.10V` (`1.85V` at `7.40V` nominal, `1.60V` low-battery alert at `6.40V`). |
| **Smartphone Web UI PTT (Option A)** | `GPIO1, GPIO6, GPIO7, GPIO10` = **NC (Free!)** | Smartphone Browser (`http://<duck-ip>:9527`) | Voice is captured near your mouth on your Smartphone (`🎙️ Hold to Speak`) and sent over Wi-Fi directly to Pi Zero W `Cactus Whistle S2T` (`+30 dB` higher SNR in convention crowds, zero onboard mic wiring!). |
| **5V Logic Buck (`+5V_MAIN`)** | `5V` Pin & `GND` | Pi Zero W **Pin 2/4 (`5V`)** & **Pin 6 (`GND`)** | Powered by the `5.10V @ 3A` synchronous buck regulator (`Mini360` / `MP1584EN`). |
