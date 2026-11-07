"""Generate an A3 EasyEDA-Style Engineering Schematic for Microduck / XGO-Duck (ESP32-C3 SuperMini).

Features the exact physical 16-pin layout of the **ESP32-C3 SuperMini (`ESP32-C3FN4`, 160 MHz RISC-V, 4 MB Flash)**:
- Clean A3 white engineering sheet (`2200 x 1460`) with dot grid, double border, and title block.
- Centerpiece (`Section 2`): Full physical 16-pin `U2: ESP32-C3 SUPERMINI (ESP32-C3FN4 · 160MHz RISC-V · 4MB FLASH)`
  board diagram (Left 8 pins + Right 8 pins in exact physical order, 2.4 GHz ceramic chip antenna,
  `ESP32-C3FN4` QFN32 IC, `ME6211` 3.3V LDO, PWR/GPIO8 LEDs, RST/BOOT(GPIO9) tactile micro-buttons,
  Native Hardware USB-C Serial/JTAG `GPIO18 D- / GPIO19 D+`, and color-coded net flag chevrons).
- Left Column:
  - `1. POWER SUPPLY & BURN-PROOF 5V ISOLATION (2S LiPo 7.4V + Mini360/MP1584 5V 3A Buck)`
  - `3. HIGH-LEVEL BRAIN: RASPBERRY PI ZERO W (v1.1) (512MB RAM — RUNS YOLO26-MICRODUCK + CT-DM-VLIO + 30 RL POLICIES)`
  - Dark-header `ELECTRICAL SPECIFICATIONS, C3 SUPERMINI STRAPPING RULES & JST / MOLEX BUS MAP` card at bottom-left.
- Right Column:
  - `4. 1 Mbps HALF-DUPLEX SERVO BUS (UART1 GPIO4/GPIO5, 0.00% CLOCK ERROR) & 15x FEETECH HD-1910M CHAINS`
    with real schematic resistor network (`R1 1kΩ` series TX + `R2 10kΩ` pull-up to `+3V3` + RX echo flush).
  - `5. 6-DOF TRUNK IMU (I2C GPIO8 SDA / GPIO9 SCL) & CACTUS WHISTLE I2S VOICE MIC + PTT BUTTON`
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from xml.sax.saxutils import escape

OUT_DIR = Path(__file__).resolve().parent.parent / "diagrams"
ARTIFACT_DIR = Path(r"C:\Users\User\.gemini\antigravity\brain\6a56541a-cdb4-4053-95d4-f73e72964184")


def net_flag_left(
    x: float,
    y: float,
    label: str,
    fill: str,
    stroke: str,
    text_color: str = "#1e293b",
    width: float = 112,
    stub: float = 22,
) -> str:
    """Draw a net flag to the LEFT of a pin at (x, y), with a wire stub connecting to x."""
    fx_right = x - stub
    fx_left = fx_right - width
    h = 20
    hh = h / 2
    tip = 8
    pts = f"{fx_left},{y-hh} {fx_right-tip},{y-hh} {fx_right},{y} {fx_right-tip},{y+hh} {fx_left},{y+hh}"
    return f"""
    <g class="net-flag">
      <line x1="{fx_right}" y1="{y}" x2="{x}" y2="{y}" stroke="{stroke}" stroke-width="1.8"/>
      <polygon points="{pts}" fill="{fill}" stroke="{stroke}" stroke-width="1.4"/>
      <text x="{fx_left + (width - tip)/2}" y="{y + 3.5}" fill="{text_color}" font-size="9.5" font-weight="bold" text-anchor="middle">{escape(label)}</text>
    </g>"""


def net_flag_right(
    x: float,
    y: float,
    label: str,
    fill: str,
    stroke: str,
    text_color: str = "#1e293b",
    width: float = 112,
    stub: float = 22,
) -> str:
    """Draw a net flag to the RIGHT of a pin at (x, y), with a wire stub connecting to x."""
    fx_left = x + stub
    fx_right = fx_left + width
    h = 20
    hh = h / 2
    tip = 8
    pts = f"{fx_left+tip},{y-hh} {fx_right},{y-hh} {fx_right},{y+hh} {fx_left+tip},{y+hh} {fx_left},{y}"
    return f"""
    <g class="net-flag">
      <line x1="{x}" y1="{y}" x2="{fx_left}" y2="{y}" stroke="{stroke}" stroke-width="1.8"/>
      <polygon points="{pts}" fill="{fill}" stroke="{stroke}" stroke-width="1.4"/>
      <text x="{fx_left + tip + (width - tip)/2}" y="{y + 3.5}" fill="{text_color}" font-size="9.5" font-weight="bold" text-anchor="middle">{escape(label)}</text>
    </g>"""


def gnd_symbol(x: float, y: float, label: str = "GND") -> str:
    """Draw a standard IEEE schematic ground symbol with vertical drop from (x, y)."""
    return f"""
    <g class="sym-gnd">
      <line x1="{x}" y1="{y}" x2="{x}" y2="{y+11}" stroke="#334155" stroke-width="1.8"/>
      <line x1="{x-10}" y1="{y+11}" x2="{x+10}" y2="{y+11}" stroke="#0f172a" stroke-width="2.2"/>
      <line x1="{x-6.5}" y1="{y+15}" x2="{x+6.5}" y2="{y+15}" stroke="#0f172a" stroke-width="1.8"/>
      <line x1="{x-3}" y1="{y+19}" x2="{x+3}" y2="{y+19}" stroke="#0f172a" stroke-width="1.5"/>
      <text x="{x}" y="{y+29}" fill="#475569" font-size="8.5" font-weight="bold" text-anchor="middle">{escape(label)}</text>
    </g>"""


def section_box(x: float, y: float, w: float, h: float, title: str) -> str:
    """Draw a solid white engineering section container with dashed border and top-left pill header."""
    pill_w = max(250, int(len(title) * 6.8 + 26))
    return f"""
    <g class="section-container">
      <rect x="{x}" y="{y}" width="{w}" height="{h}" rx="4" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.5" stroke-dasharray="6,4"/>
      <rect x="{x+14}" y="{y-12}" width="{pill_w}" height="24" rx="3" fill="#ffffff" stroke="#94a3b8" stroke-width="1.2"/>
      <text x="{x+24}" y="{y+4}" fill="#334155" font-size="10" font-weight="bold">{escape(title)}</text>
    </g>"""


def build_svg_schematic() -> str:
    """Build the complete A3 (2200 x 1460) EasyEDA Standard engineering schematic SVG for ESP32-C3 SuperMini."""
    W, H = 2200, 1460

    # 16-Pin ESP32-C3 SuperMini definition (8 Left, 8 Right in physical header order)
    # Note: Option A (Smartphone Web UI PTT over Wi-Fi -> Pi Zero W) eliminates onboard INMP441 & SW2,
    # leaving GPIO6, GPIO7, GPIO10, and GPIO1 completely free (NC)!
    left_pins = [
        (1, "5V (+5.1V Regulated In)", "+5V_MAIN", "#fee2e2", "#dc2626", "#991b1b"),
        (2, "GND (Digital Ground)", "GND_LEFT", "", "", ""),
        (3, "3V3 (ME6211 3.3V LDO Out)", "+3V3", "#ffe4e6", "#e11d48", "#881337"),
        (4, "GPIO 4 (A4 / UART1_TX)", "SERVO_TX1", "#e0f2fe", "#0284c7", "#075985"),
        (5, "GPIO 5 (A5 / UART1_RX)", "SERVO_RX1", "#e0f2fe", "#0284c7", "#075985"),
        (6, "GPIO 6 (Free — No Onboard Mic)", None, "", "", ""),
        (7, "GPIO 7 (Free — No Onboard Mic)", None, "", "", ""),
        (8, "GPIO 8 (I2C_SDA / Strap H)", "IMU_SDA", "#dcfce7", "#16a34a", "#14532d"),
    ]

    right_pins = [
        (16, "GPIO 9 (I2C_SCL / BOOT H)", "IMU_SCL", "#dcfce7", "#16a34a", "#14532d"),
        (15, "GPIO 10 (Free — Phone PTT Used)", None, "", "", ""),
        (14, "GPIO 20 (RX0 / UART0_RX)", "PI_UART_TX", "#dcfce7", "#16a34a", "#14532d"),
        (13, "GPIO 21 (TX0 / UART0_TX)", "PI_UART_RX", "#ccfbf1", "#0d9488", "#115e59"),
        (12, "GPIO 0 (A0 / 2S1P 18650 ADC)", "VBAT_SENSE", "#fef3c7", "#d97706", "#92400e"),
        (11, "GPIO 1 (Free — Phone PTT Used)", None, "", "", ""),
        (10, "GPIO 2 (A2 / Strap HIGH)", None, "", "", ""),
        (9,  "GPIO 3 (A3 / BUS_DIR_OE)", "BUS_DIR_OE", "#e0f2fe", "#0284c7", "#075985"),
    ]

    # Center MCU Board Geometry
    mcu_x = 890
    mcu_y = 115
    mcu_w = 420
    mcu_h = 1200
    pin_y_start = 348
    pin_y_step = 90.0

    mcu_pins_svg = []
    for idx, (pnum, plabel, net, fill, stroke, tcol) in enumerate(left_pins):
        py = pin_y_start + idx * pin_y_step
        badge_fill = (
            "#7c3aed" if "MIC_" in (net or "")
            else "#15803d" if net == "IMU_SDA"
            else "#0369a1" if net in ("SERVO_TX1", "SERVO_RX1")
            else "#0f172a" if net == "GND_LEFT"
            else "#b91c1c" if net == "+5V_MAIN"
            else "#be123c" if net == "+3V3"
            else "#0284c7"
        )
        mcu_pins_svg.append(f"""
        <rect x="{mcu_x - 8}" y="{py - 9}" width="22" height="18" rx="2" fill="{badge_fill}"/>
        <text x="{mcu_x + 3}" y="{py + 3.5}" fill="#ffffff" font-size="9.5" font-weight="bold" text-anchor="middle">{pnum}</text>
        <text x="{mcu_x + 22}" y="{py + 3.5}" fill="{'#0f172a' if net else '#64748b'}" font-size="10" font-weight="{'bold' if net else 'normal'}">{escape(plabel)}</text>
        """)
        if net == "GND_LEFT":
            mcu_pins_svg.append(f"""
            <line x1="{mcu_x - 36}" y1="{py}" x2="{mcu_x - 8}" y2="{py}" stroke="#0f172a" stroke-width="2"/>
            {gnd_symbol(mcu_x - 36, py, "GND")}
            """)
        elif net:
            mcu_pins_svg.append(net_flag_left(mcu_x - 8, py, net, fill, stroke, tcol, width=106))
        else:
            short = f"IO{plabel.split()[1]}"
            mcu_pins_svg.append(f"""
            <line x1="{mcu_x - 24}" y1="{py}" x2="{mcu_x - 8}" y2="{py}" stroke="#cbd5e1" stroke-width="1.4"/>
            <line x1="{mcu_x - 27}" y1="{py - 3}" x2="{mcu_x - 21}" y2="{py + 3}" stroke="#94a3b8" stroke-width="1.4"/>
            <line x1="{mcu_x - 27}" y1="{py + 3}" x2="{mcu_x - 21}" y2="{py - 3}" stroke="#94a3b8" stroke-width="1.4"/>
            <text x="{mcu_x - 34}" y="{py + 3.5}" fill="#94a3b8" font-size="9" text-anchor="end">NC ({short})</text>
            """)

    for idx, (pnum, plabel, net, fill, stroke, tcol) in enumerate(right_pins):
        py = pin_y_start + idx * pin_y_step
        rx = mcu_x + mcu_w
        badge_fill = (
            "#15803d" if net in ("IMU_SCL", "PI_UART_TX")
            else "#0d9488" if net == "PI_UART_RX"
            else "#7c3aed" if net == "MIC_SD"
            else "#d97706" if net == "VBAT_SENSE"
            else "#ca8a04" if net == "BTN_PTT"
            else "#0369a1" if net == "BUS_DIR_OE"
            else "#64748b"
        )
        mcu_pins_svg.append(f"""
        <rect x="{rx - 14}" y="{py - 9}" width="22" height="18" rx="2" fill="{badge_fill}"/>
        <text x="{rx - 3}" y="{py + 3.5}" fill="#ffffff" font-size="9.5" font-weight="bold" text-anchor="middle">{pnum}</text>
        <text x="{rx - 22}" y="{py + 3.5}" fill="{'#0f172a' if net else '#64748b'}" font-size="10" font-weight="{'bold' if net else 'normal'}" text-anchor="end">{escape(plabel)}</text>
        """)
        if net:
            mcu_pins_svg.append(net_flag_right(rx + 8, py, net, fill, stroke, tcol, width=106))
        else:
            rshort = "Float HIGH" if "GPIO 2" in plabel else f"IO{plabel.split()[1]} Free"
            mcu_pins_svg.append(f"""
            <line x1="{rx + 8}" y1="{py}" x2="{rx + 24}" y2="{py}" stroke="#cbd5e1" stroke-width="1.4"/>
            <line x1="{rx + 21}" y1="{py - 3}" x2="{rx + 27}" y2="{py + 3}" stroke="#94a3b8" stroke-width="1.4"/>
            <line x1="{rx + 21}" y1="{py + 3}" x2="{rx + 27}" y2="{py - 3}" stroke="#94a3b8" stroke-width="1.4"/>
            <text x="{rx + 34}" y="{py + 3.5}" fill="#94a3b8" font-size="9" text-anchor="start">NC ({rshort})</text>
            """)

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" style="background:#ffffff;font-family:'Segoe UI',Arial,sans-serif;">
  <defs>
    <pattern id="dot-grid" width="20" height="20" patternUnits="userSpaceOnUse">
      <rect width="20" height="20" fill="#ffffff"/>
      <circle cx="10" cy="10" r="0.75" fill="#e2e8f0"/>
    </pattern>
    <pattern id="major-grid" width="100" height="100" patternUnits="userSpaceOnUse">
      <rect width="100" height="100" fill="url(#dot-grid)"/>
      <path d="M 100 0 L 0 0 0 100" fill="none" stroke="#f1f5f9" stroke-width="0.9"/>
    </pattern>
  </defs>

  <!-- Pure White Sheet Background & A3 Engineering Frame -->
  <rect width="{W}" height="{H}" fill="#ffffff"/>
  <rect x="18" y="18" width="{W-36}" height="{H-36}" fill="#ffffff" stroke="#334155" stroke-width="2.5"/>
  <rect x="26" y="26" width="{W-52}" height="{H-52}" fill="#ffffff" stroke="#64748b" stroke-width="1"/>

  <!-- ========================================================================================= -->
  <!-- SECTION 1 (TOP-LEFT): POWER SUPPLY, 2S1P 18650 LI-ION, FUSES & BURN-PROOF 5V ISOLATION    -->
  <!-- ========================================================================================= -->
  {section_box(48, 52, 650, 395, "1. POWER SUPPLY & BURN-PROOF 5V ISOLATION (2S1P 18650 3000mAh 30A + 5V 3A BUCK)")}

  <g transform="translate(48, 52)">
    <!-- BT1: 2S1P 18650 High-Drain Li-Ion Battery Symbol -->
    <text x="20" y="36" fill="#0f172a" font-size="10.2" font-weight="bold">BT1: 2S1P 18650 Li-Ion</text>
    <text x="20" y="50" fill="#15803d" font-size="8.8" font-weight="bold">Sony VTC6 / Molicel P30B</text>
    <text x="20" y="62" fill="#475569" font-size="8.5">3000mAh 30A XT30 (~98g)</text>
    <text x="20" y="74" fill="#64748b" font-size="8">2x Packs = 6000mAh (3h+)</text>

    <!-- Battery plates at y=102 -->
    <line x1="36" y1="102" x2="54" y2="102" stroke="#0f172a" stroke-width="2"/>
    <line x1="54" y1="86" x2="54" y2="118" stroke="#0f172a" stroke-width="2.5"/>
    <line x1="62" y1="93" x2="62" y2="111" stroke="#0f172a" stroke-width="4"/>
    <line x1="70" y1="86" x2="70" y2="118" stroke="#0f172a" stroke-width="2.5"/>
    <line x1="78" y1="93" x2="78" y2="111" stroke="#0f172a" stroke-width="4"/>
    <text x="45" y="84" fill="#dc2626" font-size="11" font-weight="bold">+</text>
    <text x="83" y="84" fill="#475569" font-size="11" font-weight="bold">-</text>

    <line x1="78" y1="102" x2="122" y2="102" stroke="#dc2626" stroke-width="2.2"/>

    <!-- F1: Resettable PTC Fuse Symbol -->
    <text x="155" y="70" fill="#15803d" font-size="10" font-weight="bold" text-anchor="middle">F1 (PTC)</text>
    <text x="155" y="83" fill="#16a34a" font-size="8.5" text-anchor="middle">3A x 3 Resettable</text>
    <rect x="122" y="92" width="66" height="20" rx="2" fill="#dcfce7" stroke="#16a34a" stroke-width="1.8"/>
    <line x1="128" y1="108" x2="162" y2="94" stroke="#15803d" stroke-width="1.6"/>
    <line x1="162" y1="94" x2="182" y2="94" stroke="#15803d" stroke-width="1.6"/>

    <!-- Wire F1 -> SW1 -->
    <line x1="188" y1="102" x2="238" y2="102" stroke="#dc2626" stroke-width="2.2"/>

    <!-- SW1: SPST Main Power Switch -->
    <text x="265" y="68" fill="#0f172a" font-size="10" font-weight="bold" text-anchor="middle">SW1</text>
    <text x="265" y="80" fill="#64748b" font-size="8.5" text-anchor="middle">Main Power Switch</text>
    <circle cx="242" cy="102" r="4" fill="#ffffff" stroke="#0f172a" stroke-width="2"/>
    <line x1="245" y1="100" x2="284" y2="84" stroke="#0f172a" stroke-width="2.4"/>
    <circle cx="288" cy="102" r="4" fill="#ffffff" stroke="#0f172a" stroke-width="2"/>
    <text x="242" y="118" fill="#64748b" font-size="8" text-anchor="middle">COM</text>
    <text x="288" y="118" fill="#64748b" font-size="8" text-anchor="middle">NO</text>

    <!-- Switched +7.4V_VBAT Node -->
    <line x1="292" y1="102" x2="345" y2="102" stroke="#dc2626" stroke-width="2.5"/>
    <circle cx="322" cy="102" r="4" fill="#dc2626"/>

    <!-- Branch 1: Direct High-Current +7.4V_SERVO Net Flag -->
    <line x1="322" y1="102" x2="322" y2="48" stroke="#dc2626" stroke-width="2.5"/>
    <line x1="322" y1="48" x2="352" y2="48" stroke="#dc2626" stroke-width="2.5"/>
    <polygon points="352,37 482,37 492,48 482,59 352,59" fill="#fee2e2" stroke="#dc2626" stroke-width="1.6"/>
    <text x="419" y="52" fill="#991b1b" font-size="9.5" font-weight="bold" text-anchor="middle">+7.4V_SERVO (BUS)</text>

    <!-- Burn-Proof Warning Box -->
    <rect x="368" y="72" width="262" height="62" rx="4" fill="#fef2f2" stroke="#ef4444" stroke-width="1.5"/>
    <text x="499" y="90" fill="#991b1b" font-size="9.5" font-weight="bold" text-anchor="middle">100% BURN-PROOF 5V &amp; 3.3V ISOLATION</text>
    <text x="499" y="106" fill="#b91c1c" font-size="9" text-anchor="middle">7.4V-8.4V LiPo NEVER touches C3 SuperMini or Pi Zero!</text>
    <text x="499" y="121" fill="#b91c1c" font-size="9" text-anchor="middle">C3 GPIOs are strictly 3.3V logic (R2 pull-up = +3V3).</text>

    <!-- Branch 2: Down into U1 Step-Down Buck IN+ -->
    <path d="M 322 102 L 322 145 L 155 145 L 155 215 L 185 215" fill="none" stroke="#dc2626" stroke-width="2.2"/>

    <!-- Battery (-) Return Path -->
    <path d="M 36 102 L 24 102 L 24 260 L 185 260" fill="none" stroke="#334155" stroke-width="1.8" stroke-dasharray="5,3"/>
    <rect x="36" y="156" width="96" height="32" rx="3" fill="#f8fafc" stroke="#475569" stroke-width="1.2"/>
    <text x="84" y="170" fill="#0f172a" font-size="8.5" font-weight="bold" text-anchor="middle">BATTERY (-)</text>
    <text x="84" y="182" fill="#dc2626" font-size="7.5" font-weight="bold" text-anchor="middle">COMMON RETURN</text>

    <!-- U1: MINI360 / MP1584EN / TPS566238 5V 3A STEP-DOWN MODULE -->
    <rect x="185" y="175" width="225" height="110" rx="5" fill="#f0f9ff" stroke="#0284c7" stroke-width="2"/>
    <text x="297" y="196" fill="#0369a1" font-size="10.5" font-weight="bold" text-anchor="middle">U1: MINI360 / MP1584 5V 3A BUCK</text>
    <text x="297" y="210" fill="#475569" font-size="8.5" text-anchor="middle">Synchronous Step-Down (Adjust to 5.10V)</text>
    <text x="195" y="228" fill="#0f172a" font-size="9.5" font-weight="bold">IN+ (7.4V)</text>
    <text x="195" y="264" fill="#0f172a" font-size="9.5" font-weight="bold">IN- (BAT-)</text>
    <text x="400" y="228" fill="#0f172a" font-size="9.5" font-weight="bold" text-anchor="end">OUT+ (+5.1V)</text>
    <text x="400" y="264" fill="#0f172a" font-size="9.5" font-weight="bold" text-anchor="end">OUT- (GND)</text>
    <line x1="205" y1="274" x2="390" y2="274" stroke="#64748b" stroke-width="1.2" stroke-dasharray="3,3"/>
    <text x="297" y="246" fill="#0369a1" font-size="8" font-weight="bold" text-anchor="middle">IN- &amp; OUT- share common ground plane</text>

    <!-- Buck OUT+ -> C1 Bulk Cap -> +5V_MAIN Net Flag -->
    <line x1="410" y1="224" x2="525" y2="224" stroke="#dc2626" stroke-width="2.4"/>
    <circle cx="468" cy="224" r="4" fill="#dc2626"/>

    <!-- C1: 1000uF 16V Electrolytic Filter Capacitor Symbol -->
    <text x="468" y="182" fill="#0f172a" font-size="9.5" font-weight="bold" text-anchor="middle">C1</text>
    <text x="468" y="194" fill="#475569" font-size="8.5" text-anchor="middle">1000uF 16V</text>
    <line x1="468" y1="224" x2="468" y2="244" stroke="#0f172a" stroke-width="1.8"/>
    <line x1="454" y1="244" x2="482" y2="244" stroke="#0f172a" stroke-width="2.5"/>
    <path d="M 454 252 Q 468 246 482 252" fill="none" stroke="#0f172a" stroke-width="2.2"/>
    <text x="448" y="241" fill="#dc2626" font-size="10" font-weight="bold">+</text>
    <line x1="468" y1="250" x2="468" y2="274" stroke="#0f172a" stroke-width="1.8"/>
    {gnd_symbol(468, 274, "GND")}

    <!-- Buck OUT- Ground -->
    <line x1="410" y1="260" x2="428" y2="260" stroke="#0f172a" stroke-width="1.8"/>
    {gnd_symbol(428, 260, "GND")}

    <!-- +5V_MAIN Net Flag -->
    <polygon points="525,213 625,213 635,224 625,235 525,235" fill="#fee2e2" stroke="#dc2626" stroke-width="1.6"/>
    <text x="577" y="228" fill="#991b1b" font-size="9.5" font-weight="bold" text-anchor="middle">+5V_MAIN</text>

    <!-- Bottom summary box inside Section 1 -->
    <rect x="24" y="318" width="606" height="62" rx="4" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2"/>
    <text x="36" y="338" fill="#dc2626" font-size="9.2" font-weight="bold">• High-Current +7.4V_SERVO Rail:</text>
    <text x="44" y="354" fill="#334155" font-size="8.8">Feeds 15x Feetech HD-1910M Pin 2 (VCC) via 3x 3A PTC Fuses + 3x 220uF 25V Caps</text>
    <text x="415" y="338" fill="#0284c7" font-size="9.2" font-weight="bold">• Regulated +5V_MAIN Rail:</text>
    <text x="423" y="354" fill="#334155" font-size="8.8">Feeds ESP32-C3 (5V Pin) &amp; Pi Zero W (Pins 2/4)</text>
    <text x="423" y="368" fill="#15803d" font-size="8.5" font-weight="bold">Zero brownouts during 15-servo flips!</text>
  </g>

  <!-- ========================================================================================= -->
  <!-- SECTION 3 (MIDDLE-LEFT): RASPBERRY PI ZERO W (v1.1) — HIGH-LEVEL BRAIN                     -->
  <!-- ========================================================================================= -->
  {section_box(48, 472, 650, 415, "3. HIGH-LEVEL BRAIN: RASPBERRY PI ZERO W (v1.1) (CT-DM-VLIO + YOLO26 + 30 RL ZOO)")}

  <g transform="translate(48, 472)">
    <!-- U3: Raspberry Pi Zero W v1.1 Module Card -->
    <rect x="195" y="30" width="435" height="225" rx="5" fill="#ffffff" stroke="#16a34a" stroke-width="2"/>
    <rect x="195" y="30" width="435" height="30" rx="4" fill="#15803d"/>
    <text x="412" y="49" fill="#ffffff" font-size="11" font-weight="bold" text-anchor="middle">U3: RASPBERRY PI ZERO W (v1.1) — 512MB RAM + 16GB+ MICROSD</text>
    <text x="412" y="75" fill="#166534" font-size="9" font-weight="bold" text-anchor="middle">BCM2835 1GHz ARMv6 · VideoCore IV Flow · YOLO26-Microduck + CT-DM-VLIO + 30 RL Policies!</text>

    <!-- Left side pins of U3 -->
    <text x="208" y="108" fill="#0f172a" font-size="9.5" font-weight="bold">J8 Pin 2 / 4 (5V_IN)</text>
    {net_flag_left(195, 104, "+5V_MAIN", "#fee2e2", "#dc2626", "#991b1b", width=106)}

    <text x="208" y="144" fill="#0f172a" font-size="9.5" font-weight="bold">J8 Pin 6 / 9 / 14 (GND)</text>
    <line x1="158" y1="140" x2="195" y2="140" stroke="#0f172a" stroke-width="1.8"/>
    {gnd_symbol(158, 140, "GND")}

    <text x="208" y="190" fill="#0f172a" font-size="9.5" font-weight="bold">J8 Pin 8 (GPIO14 / TXD0)</text>
    {net_flag_left(195, 186, "PI_UART_TX", "#dcfce7", "#16a34a", "#14532d", width=106)}

    <text x="208" y="230" fill="#0f172a" font-size="9.5" font-weight="bold">J8 Pin 10 (GPIO15 / RXD0)</text>
    {net_flag_left(195, 226, "PI_UART_RX", "#ccfbf1", "#0d9488", "#115e59", width=106)}

    <!-- Right side of U3: Memory & Compute Budget on Pi Zero W v1.1 + ESP32-C3 SuperMini -->
    <rect x="372" y="88" width="244" height="154" rx="4" fill="#f0fdf4" stroke="#86efac" stroke-width="1.2"/>
    <text x="494" y="106" fill="#166534" font-size="9.2" font-weight="bold" text-anchor="middle">PI ZERO W + C3 SUPERMINI BUDGET</text>
    <text x="382" y="122" fill="#334155" font-size="8.4">• CT-DM-VLIO (WNOA GP-SE3 + FK):   4.2 KB RAM (~0.35 ms)</text>
    <text x="382" y="136" fill="#334155" font-size="8.4">• YOLO26-Microduck (Strat A+B):    72.5k params (~0.058 GFLOPs)</text>
    <text x="382" y="150" fill="#334155" font-size="8.4">• Whistle S2T + Needle 3 + 30 RL:  41.3 MB SD / ~85 MB RAM</text>
    <text x="382" y="164" fill="#334155" font-size="8.4">• VideoCore IV 16x16 Optical Flow: 0% ARM CPU (Hardware IME)</text>
    <line x1="382" y1="173" x2="606" y2="173" stroke="#86efac" stroke-width="1"/>
    <text x="382" y="188" fill="#15803d" font-size="8.6" font-weight="bold">Pi Zero RAM : ~135 MB / 512 MB (377 MB Free!)</text>
    <text x="382" y="203" fill="#0369a1" font-size="8.6" font-weight="bold">C3 SuperMini CPU: ~1.95 ms / 10 ms tick (19.5% load)</text>
    <text x="382" y="218" fill="#0369a1" font-size="8.3" font-weight="bold">C3 SuperMini Flash: 298 KB / 4 MB (7.3% used)</text>
    <text x="382" y="233" fill="#475569" font-size="8">UART0 Link: GPIO20/21 @ 921,600 baud (DQS1 / DQC1)</text>

    <!-- Bottom callout inside Section 3 -->
    <rect x="24" y="268" width="606" height="130" rx="4" fill="#f0f9ff" stroke="#38bdf8" stroke-width="1.4"/>
    <text x="36" y="287" fill="#0369a1" font-size="9.5" font-weight="bold">HOW PI ZERO W (v1.1) + ESP32-C3 SUPERMINI DIVIDE THE WORKLOAD:</text>
    <text x="36" y="304" fill="#334155" font-size="8.8">1. ESP32-C3 SuperMini (160MHz RISC-V, Wi-Fi OFF): Deterministic 100Hz bridge — UART1 (GPIO4/5 @ 1Mbps) drives 15x</text>
    <text x="36" y="319" fill="#334155" font-size="8.8">   Feetech 1910 servos, I2C (GPIO8/9 @ 400kHz) polls IMU, UART0 (GPIO20/21 @ 921.6kbps) links to Pi Zero W.</text>
    <text x="36" y="335" fill="#334155" font-size="8.8">2. Raspberry Pi Zero W v1.1 (512MB RAM): Runs CT-DM-VLIO, VideoCore IV 16x16 flow, YOLO26-Microduck Depth+Sem,</text>
    <text x="36" y="350" fill="#334155" font-size="8.8">   60x60 Toroidal Ring Map, 50Hz Pure-NumPy RL policy (`pi_zero_client.py`), and Cactus Whistle + Needle 3!</text>
    <text x="36" y="368" fill="#0284c7" font-size="8.8" font-weight="bold">• Native USB-C Option: Connect Pi Zero W USB OTG directly to C3 SuperMini USB-C (`/dev/ttyACM0`) with zero UART wires!</text>
  </g>

  <!-- ========================================================================================= -->
  <!-- BOTTOM-LEFT SPEC CARD: ELECTRICAL SPECIFICATIONS & JST / MOLEX BUS MAP                    -->
  <!-- ========================================================================================= -->
  <g transform="translate(48, 908)">
    <rect width="650" height="510" rx="5" fill="#ffffff" stroke="#334155" stroke-width="1.8"/>
    <rect width="650" height="30" rx="4" fill="#0f172a"/>
    <text x="16" y="20" fill="#ffffff" font-size="10.5" font-weight="bold">ESP32-C3 SUPERMINI PINOUT, 2S1P 18650 POWER &amp; SMARTPHONE WEB UI PTT</text>

    <text x="16" y="50" fill="#d97706" font-size="9.5" font-weight="bold">16-PIN ESP32-C3 SUPERMINI ARCHITECTURE (ONLY 6 SIGNAL PINS USED — NO ONBOARD MIC!):</text>
    <text x="24" y="66" fill="#334155" font-size="8.7">• LEFT HEADER (Pins 1..8)  = Power (5V, GND, 3V3), Feetech 1Mbps UART1 (GPIO4 TX1, GPIO5 RX1), IMU_SDA (GPIO8). GPIO6/7 = NC.</text>
    <text x="24" y="80" fill="#334155" font-size="8.7">• RIGHT HEADER (Pins 9..16)= IMU_SCL (GPIO9), Pi UART0 (GPIO20 RX0, GPIO21 TX0), 2S1P 18650 ADC (GPIO0). GPIO1/2/10 = NC.</text>
    <text x="24" y="94" fill="#334155" font-size="8.7">• Strapping Pins Safe by Design: I2C 4.7kΩ pull-ups to +3V3 hold GPIO8 &amp; GPIO9 HIGH at reset; GPIO2 is left floating HIGH.</text>

    <text x="16" y="116" fill="#0284c7" font-size="9.5" font-weight="bold">POLARIZED CONNECTOR PINOUTS &amp; 3-HOUR CONVENTION BATTERY PACK:</text>
    <text x="24" y="132" fill="#334155" font-size="8.7">• CN1 [BATT_XT30]     (2-Pin): Pin 1 = +7.4V_VBAT (2S1P 18650 VTC6 / P30B, 3000mAh 30A, ~98g), Pin 2 = Battery GND (-)</text>
    <text x="24" y="146" fill="#334155" font-size="8.7">• P1  [LEFT_LEG_BUS]  (3-Pin): Pin 1 = FEETECH_DATA_1M, Pin 2 = +7.4V_SERVO (F1 3A), Pin 3 = GND --&gt; Servo IDs 10, 11, 12, 13, 14</text>
    <text x="24" y="160" fill="#334155" font-size="8.7">• P2  [RIGHT_LEG_BUS] (3-Pin): Pin 1 = FEETECH_DATA_1M, Pin 2 = +7.4V_SERVO (F2 3A), Pin 3 = GND --&gt; Servo IDs 20, 21, 22, 23, 24</text>
    <text x="24" y="174" fill="#334155" font-size="8.7">• P3  [HEAD_BEAK_BUS] (3-Pin): Pin 1 = FEETECH_DATA_1M, Pin 2 = +7.4V_SERVO (F3 3A), Pin 3 = GND --&gt; Servo IDs 30, 31, 32, 33, 34</text>
    <text x="24" y="188" fill="#334155" font-size="8.7">• J_IMU [TRUNK_IMU]   (4-Pin): Pin 1 = +3V3, Pin 2 = GND, Pin 3 = IMU_SDA (GPIO8), Pin 4 = IMU_SCL (GPIO9)</text>
    <text x="24" y="202" fill="#7c3aed" font-size="8.7" font-weight="bold">• OPTION A [PHONE PTT] (Wi-Fi): Smartphone Browser `🎙️ Hold to Speak` -&gt; 2.4GHz Wi-Fi -&gt; Pi Zero W Whistle S2T (No INMP441!)</text>

    <text x="16" y="224" fill="#16a34a" font-size="9.5" font-weight="bold">CIRCUIT PROTECTION, SERVO ID MAP &amp; 2S1P 18650 CONVENTION ENDURANCE:</text>
    <text x="24" y="240" fill="#334155" font-size="8.7">• Left Leg  (P1): ID 10 (hip_yaw, 0°), ID 11 (hip_roll, -5°), ID 12 (hip_pitch, -22°), ID 13 (knee, 0°), ID 14 (ankle, +22°)</text>
    <text x="24" y="254" fill="#334155" font-size="8.7">• Right Leg (P2): ID 20 (hip_yaw, 0°), ID 21 (hip_roll, +5°), ID 22 (hip_pitch, +22°), ID 23 (knee, 0°), ID 24 (ankle, -22°)</text>
    <text x="24" y="268" fill="#334155" font-size="8.7">• Head/Beak (P3): ID 30 (neck_pitch, +20°), ID 31 (head_pitch, +20°), ID 32 (head_yaw, 0°), ID 33 (head_roll, 0°), ID 34 (mouth, 0°..30°)</text>
    <text x="24" y="282" fill="#334155" font-size="8.7">• 2x Hot-Swap 2S1P 18650 Packs (Sony VTC6 / Molicel P30B): 3000mAh (~98g, 1.5h+ each) = 6000mAh (44.4Wh) for 3h+ convention walk!</text>
    <text x="24" y="296" fill="#334155" font-size="8.7">• Voltage Divider R4 (30kOhm) / R5 (10kOhm) to GPIO0 (ADC1_CH0): Scales 8.4V 2S18650 to 2.10V (low-batt warning at 6.40V).</text>

    <rect x="16" y="314" width="618" height="180" rx="4" fill="#fffbeb" stroke="#f59e0b" stroke-width="1.4"/>
    <text x="28" y="333" fill="#b45309" font-size="9.5" font-weight="bold">CRITICAL ESP32-C3 SUPERMINI ASSEMBLY &amp; CONVENTION OPERATING RULES:</text>
    <text x="28" y="350" fill="#78350f" font-size="8.7">1. ADJUST MINI360 / MP1584 FIRST: Before connecting C3 SuperMini or Pi Zero W, turn trimpot until OUT+ measures 5.10V DC.</text>
    <text x="28" y="366" fill="#78350f" font-size="8.7">2. ARDUINO IDE BOARD SETTINGS: Select &quot;ESP32C3 Dev Module&quot; and set &quot;USB CDC On Boot: Enabled&quot; so USB-C `Serial` works alongside</text>
    <text x="28" y="380" fill="#78350f" font-size="8.7">   `Serial0` (GPIO20/21 to Pi Zero W) and `Serial1` (GPIO4/5 to Feetech 1Mbps bus).</text>
    <text x="28" y="396" fill="#78350f" font-size="8.7">3. USE HIGH-DRAIN 18650 CELLS ONLY: Use Sony/Murata VTC6 (3000mAh 30A) or Molicel P30B/P28A in 2S1P (~98g) with XT30 plug.</text>
    <text x="28" y="412" fill="#78350f" font-size="8.7">4. SMARTPHONE WEB UI PTT (OPTION A): Connect Pi Zero W to your phone's 2.4GHz Hotspot, open `http://&lt;duck-ip&gt;:9527`, and hold</text>
    <text x="28" y="428" fill="#78350f" font-size="8.7">   `🎙️ Hold to Speak` to talk directly into your phone mic (+30dB higher SNR than an onboard mic in noisy convention halls!).</text>
    <text x="28" y="444" fill="#78350f" font-size="8.7">5. IMU ORIENTATION: Mount QMI8658A / MPU6050 flat in the trunk base (+X Forward, +Y Left, +Z Up) for accurate 50Hz gravity projection.</text>
  </g>

  <!-- ========================================================================================= -->
  <!-- SECTION 2 (CENTER): MCU — U2: ESP32-C3 SUPERMINI (16-PIN ULTRA-COMPACT FOOTPRINT)         -->
  <!-- ========================================================================================= -->
  {section_box(722, 52, 756, 1366, "2. MCU — U2: ESP32-C3 SUPERMINI (160MHz RISC-V · 2x HW UART + NATIVE USB-C)")}

  <!-- Top 2.4GHz Ceramic Chip Antenna Tab -->
  <rect x="{mcu_x + 150}" y="{mcu_y - 26}" width="120" height="26" rx="3" fill="#b91c1c" stroke="#7f1d1d" stroke-width="1.5"/>
  <rect x="{mcu_x + 165}" y="{mcu_y - 19}" width="36" height="12" rx="1.5" fill="#fef2f2" stroke="#f87171" stroke-width="1"/>
  <text x="{mcu_x + 236}" y="{mcu_y - 9}" fill="#ffffff" font-size="7.5" font-weight="bold" text-anchor="middle">2.4GHz CERAMIC</text>

  <!-- Main ESP32-C3 SuperMini Body -->
  <rect x="{mcu_x}" y="{mcu_y}" width="{mcu_w}" height="{mcu_h}" rx="6" fill="#ffffff" stroke="#1e293b" stroke-width="2.4"/>
  <rect x="{mcu_x}" y="{mcu_y}" width="{mcu_w}" height="38" rx="5" fill="#0284c7"/>
  <text x="{mcu_x + mcu_w/2}" y="{mcu_y + 24}" fill="#ffffff" font-size="12.5" font-weight="bold" text-anchor="middle">U2: ESP32-C3 SUPERMINI (ESP32-C3FN4 · 16-PIN)</text>

  <!-- Subheaders inside ESP32-C3 SuperMini -->
  <text x="{mcu_x + 18}" y="{mcu_y + 58}" fill="#0284c7" font-size="8.2" font-weight="bold">LEFT (PINS 1..8): PWR, UART1, SDA (IO6/7 NC)</text>
  <text x="{mcu_x + mcu_w - 18}" y="{mcu_y + 58}" fill="#0284c7" font-size="8.2" font-weight="bold" text-anchor="end">RIGHT (PINS 9..16): SCL, UART0, VBAT ADC</text>
  <line x1="{mcu_x + 18}" y1="{mcu_y + 64}" x2="{mcu_x + mcu_w - 18}" y2="{mcu_y + 64}" stroke="#cbd5e1" stroke-width="1"/>

  <!-- Internal ESP32-C3FN4 QFN32 IC Package -->
  <rect x="{mcu_x + 145}" y="{mcu_y + 78}" width="130" height="122" rx="5" fill="#0f172a" stroke="#475569" stroke-width="1.8"/>
  <circle cx="{mcu_x + 157}" cy="{mcu_y + 90}" r="3.5" fill="#94a3b8"/>
  <text x="{mcu_x + 210}" y="{mcu_y + 108}" fill="#38bdf8" font-size="10.5" font-weight="bold" text-anchor="middle">ESP32-C3FN4</text>
  <text x="{mcu_x + 210}" y="{mcu_y + 124}" fill="#e2e8f0" font-size="8.2" text-anchor="middle">160 MHz 32-Bit RISC-V</text>
  <text x="{mcu_x + 210}" y="{mcu_y + 140}" fill="#4ade80" font-size="8" font-weight="bold" text-anchor="middle">4 MB Embedded Flash</text>
  <text x="{mcu_x + 210}" y="{mcu_y + 156}" fill="#cbd5e1" font-size="8" text-anchor="middle">400 KB SRAM · GDMA</text>
  <text x="{mcu_x + 210}" y="{mcu_y + 172}" fill="#fbbf24" font-size="7.8" font-weight="bold" text-anchor="middle">Wi-Fi/BLE OFF = 0% Jitter</text>
  <text x="{mcu_x + 210}" y="{mcu_y + 188}" fill="#94a3b8" font-size="7.5" text-anchor="middle">22.5 x 18.0 mm SuperMini</text>

  <!-- All 16 Physical Pins & Net Flags -->
  {''.join(mcu_pins_svg)}

  <!-- Internal LDO (ME6211 3.3V), Native USB Serial/JTAG Block, LEDs, RST/BOOT Buttons & USB-C -->
  <circle cx="{mcu_x + 185}" cy="{mcu_y + 890}" r="4.5" fill="#ef4444"/>
  <text x="{mcu_x + 185}" y="{mcu_y + 905}" fill="#dc2626" font-size="7.5" font-weight="bold" text-anchor="middle">PWR</text>
  <circle cx="{mcu_x + 235}" cy="{mcu_y + 890}" r="4.5" fill="#3b82f6"/>
  <text x="{mcu_x + 235}" y="{mcu_y + 905}" fill="#2563eb" font-size="7.5" font-weight="bold" text-anchor="middle">GPIO8 LED</text>

  <rect x="{mcu_x + 165}" y="{mcu_y + 920}" width="90" height="42" rx="3" fill="#1e293b" stroke="#475569" stroke-width="1.2"/>
  <text x="{mcu_x + 210}" y="{mcu_y + 939}" fill="#e2e8f0" font-size="8.5" font-weight="bold" text-anchor="middle">ME6211C33</text>
  <text x="{mcu_x + 210}" y="{mcu_y + 952}" fill="#94a3b8" font-size="7.5" text-anchor="middle">3.3V 500mA LDO</text>

  <rect x="{mcu_x + 145}" y="{mcu_y + 975}" width="130" height="58" rx="3" fill="#0f172a" stroke="#38bdf8" stroke-width="1.4"/>
  <text x="{mcu_x + 210}" y="{mcu_y + 994}" fill="#38bdf8" font-size="8.5" font-weight="bold" text-anchor="middle">NATIVE USB SERIAL/JTAG</text>
  <text x="{mcu_x + 210}" y="{mcu_y + 1008}" fill="#e2e8f0" font-size="7.8" text-anchor="middle">GPIO18 (D-) / GPIO19 (D+)</text>
  <text x="{mcu_x + 210}" y="{mcu_y + 1022}" fill="#4ade80" font-size="7.5" font-weight="bold" text-anchor="middle">Frees UART0 &amp; UART1 100%!</text>

  <!-- Physical Correlation Box at bottom of ESP32-C3 SuperMini -->
  <rect x="{mcu_x + 22}" y="{mcu_y + 1085}" width="{mcu_w - 44}" height="52" rx="4" fill="#f1f5f9" stroke="#cbd5e1" stroke-width="1.2"/>
  <text x="{mcu_x + mcu_w/2}" y="{mcu_y + 1103}" fill="#334155" font-size="8.8" font-weight="bold" text-anchor="middle">ESP32-C3 SUPERMINI HARDWARE SERIAL &amp; CPU SUMMARY</text>
  <text x="{mcu_x + mcu_w/2}" y="{mcu_y + 1118}" fill="#0369a1" font-size="7.8" font-weight="bold" text-anchor="middle">USB-C = Serial (PC/HIL) | UART0 (GPIO20/21) = Pi Zero 921.6k | UART1 (GPIO4/5) = Servos 1M</text>
  <text x="{mcu_x + mcu_w/2}" y="{mcu_y + 1131}" fill="#15803d" font-size="7.8" font-weight="bold" text-anchor="middle">100Hz Bridge Load: ~1.95 ms / 10.0 ms tick (19.5% Single-Core RISC-V Utilization)</text>

  <!-- RST and BOOT (GPIO9) Tactile Micro-Buttons -->
  <rect x="{mcu_x + 138}" y="{mcu_y + 1150}" width="32" height="22" rx="3" fill="#ffffff" stroke="#475569" stroke-width="1.5"/>
  <circle cx="{mcu_x + 154}" cy="{mcu_y + 1161}" r="5" fill="#334155"/>
  <text x="{mcu_x + 154}" y="{mcu_y + 1184}" fill="#475569" font-size="8" font-weight="bold" text-anchor="middle">RST</text>

  <rect x="{mcu_x + 250}" y="{mcu_y + 1150}" width="32" height="22" rx="3" fill="#ffffff" stroke="#475569" stroke-width="1.5"/>
  <circle cx="{mcu_x + 266}" cy="{mcu_y + 1161}" r="5" fill="#334155"/>
  <text x="{mcu_x + 266}" y="{mcu_y + 1184}" fill="#475569" font-size="8" font-weight="bold" text-anchor="middle">BOOT (IO9)</text>

  <!-- Bottom USB Type-C Connector -->
  <rect x="{mcu_x + 168}" y="{mcu_y + mcu_h - 14}" width="84" height="26" rx="5" fill="#e2e8f0" stroke="#475569" stroke-width="1.8"/>
  <text x="{mcu_x + 210}" y="{mcu_y + mcu_h + 3}" fill="#1e293b" font-size="8" font-weight="bold" text-anchor="middle">USB TYPE-C</text>

  <!-- ========================================================================================= -->
  <!-- SECTION 4 (TOP-RIGHT): 1 Mbps HALF-DUPLEX TRANSCEIVER & 15x FEETECH HD-1910M SERVO BUS     -->
  <!-- ========================================================================================= -->
  {section_box(1502, 52, 650, 745, "4. 1 Mbps HALF-DUPLEX SERVO BUS (UART1 GPIO4/5) & 15x FEETECH HD-1910M CHAINS")}

  <g transform="translate(1502, 52)">
    <!-- 4A. Half-Duplex 1 Mbps Single-Wire UART1 Circuit -->
    <rect x="24" y="30" width="602" height="190" rx="5" fill="#f8fafc" stroke="#0284c7" stroke-width="1.6"/>
    <rect x="24" y="30" width="602" height="28" rx="4" fill="#0284c7"/>
    <text x="325" y="48" fill="#ffffff" font-size="10.2" font-weight="bold" text-anchor="middle">C3 UART1 HALF-DUPLEX 1,000,000 BAUD (80MHz/80 = 0.00% ERR · 2-RESISTOR OR SN74LVC1G126)</text>

    <!-- SERVO_TX1 Net Flag -> R1 (1kOhm Series Resistor) -> Node A -->
    {net_flag_left(160, 96, "SERVO_TX1", "#e0f2fe", "#0284c7", "#075985", width=102)}
    <line x1="160" y1="96" x2="210" y2="96" stroke="#0284c7" stroke-width="2"/>
    <rect x="210" y="86" width="58" height="20" fill="#ffffff" stroke="#0f172a" stroke-width="1.8"/>
    <text x="239" y="100" fill="#0f172a" font-size="9" font-weight="bold" text-anchor="middle">R1 1kΩ</text>
    <text x="239" y="80" fill="#64748b" font-size="8" text-anchor="middle">GPIO4 Series TX</text>
    <line x1="268" y1="96" x2="430" y2="96" stroke="#0284c7" stroke-width="2.4"/>

    <!-- SERVO_RX1 Net Flag -> Joins Bus directly at x=315 -->
    {net_flag_left(160, 152, "SERVO_RX1", "#e0f2fe", "#0284c7", "#075985", width=102)}
    <line x1="160" y1="152" x2="315" y2="152" stroke="#0284c7" stroke-width="2"/>
    <line x1="315" y1="152" x2="315" y2="96" stroke="#0284c7" stroke-width="2"/>
    <circle cx="315" cy="96" r="4" fill="#0284c7"/>

    <!-- R2 (10kOhm Pull-Up to +3V3) at x=375 -->
    <circle cx="375" cy="96" r="4" fill="#0284c7"/>
    <line x1="375" y1="96" x2="375" y2="118" stroke="#e11d48" stroke-width="1.8"/>
    <rect x="365" y="118" width="20" height="44" fill="#ffffff" stroke="#0f172a" stroke-width="1.8"/>
    <text x="375" y="144" fill="#0f172a" font-size="8" font-weight="bold" text-anchor="middle">10k</text>
    <line x1="375" y1="162" x2="375" y2="180" stroke="#e11d48" stroke-width="1.8"/>
    <polygon points="345,180 405,180 405,198 345,198" fill="#ffe4e6" stroke="#e11d48" stroke-width="1.4"/>
    <text x="375" y="193" fill="#881337" font-size="8.5" font-weight="bold" text-anchor="middle">+3V3 (R2)</text>

    <!-- Output Net Flag: FEETECH_DATA_1M -->
    <polygon points="430,84 595,84 607,96 595,108 430,108" fill="#bae6fd" stroke="#0284c7" stroke-width="1.8"/>
    <text x="515" y="100" fill="#075985" font-size="9.5" font-weight="bold" text-anchor="middle">FEETECH_DATA_1M</text>
    <text x="515" y="128" fill="#475569" font-size="8.5" text-anchor="middle">Single-Wire Half-Duplex Data Bus</text>
    <text x="515" y="142" fill="#64748b" font-size="8" text-anchor="middle">(128B C3 UART1 FIFO absorbs TX echo;</text>
    <text x="515" y="155" fill="#64748b" font-size="8" text-anchor="middle">or use SN74LVC1G126 w/ GPIO3 OE)</text>

    <!-- 4B. P1: LEFT LEG CHAIN (5x Feetech HD-1910M, IDs 10..14) -->
    <rect x="205" y="242" width="420" height="155" rx="5" fill="#ffffff" stroke="#16a34a" stroke-width="2"/>
    <rect x="205" y="242" width="420" height="28" rx="4" fill="#16a34a"/>
    <text x="415" y="260" fill="#ffffff" font-size="10.5" font-weight="bold" text-anchor="middle">P1: LEFT LEG SERVO DAISY-CHAIN (5x HD-1910M · F1=3A, C21=220uF)</text>

    <text x="218" y="294" fill="#0f172a" font-size="9.5" font-weight="bold">Pin 1: DATA (1Mbps)</text>
    {net_flag_left(205, 290, "FEETECH_DATA_1M", "#bae6fd", "#0284c7", "#075985", width=128)}
    <text x="218" y="328" fill="#0f172a" font-size="9.5" font-weight="bold">Pin 2: VCC (+7.4V)</text>
    {net_flag_left(205, 324, "+7.4V_SERVO", "#fee2e2", "#dc2626", "#991b1b", width=128)}
    <text x="218" y="362" fill="#0f172a" font-size="9.5" font-weight="bold">Pin 3: GND (Common)</text>
    <line x1="168" y1="358" x2="205" y2="358" stroke="#0f172a" stroke-width="1.8"/>
    {gnd_symbol(168, 358, "GND")}

    <line x1="365" y1="276" x2="365" y2="388" stroke="#e2e8f0" stroke-width="1.2"/>
    <text x="378" y="292" fill="#15803d" font-size="9" font-weight="bold">├─► ID 10 : left_hip_yaw    (Home   0.0°)</text>
    <text x="378" y="312" fill="#15803d" font-size="9" font-weight="bold">├─► ID 11 : left_hip_roll   (Home  -5.0°)</text>
    <text x="378" y="332" fill="#15803d" font-size="9" font-weight="bold">├─► ID 12 : left_hip_pitch  (Home -22.0°)</text>
    <text x="378" y="352" fill="#15803d" font-size="9" font-weight="bold">├─► ID 13 : left_knee       (Home   0.0°)</text>
    <text x="378" y="372" fill="#15803d" font-size="9" font-weight="bold">└─► ID 14 : left_ankle      (Home +22.0°)</text>

    <!-- 4C. P2: RIGHT LEG CHAIN (5x Feetech HD-1910M, IDs 20..24) -->
    <rect x="205" y="415" width="420" height="155" rx="5" fill="#ffffff" stroke="#0284c7" stroke-width="2"/>
    <rect x="205" y="415" width="420" height="28" rx="4" fill="#0284c7"/>
    <text x="415" y="433" fill="#ffffff" font-size="10.5" font-weight="bold" text-anchor="middle">P2: RIGHT LEG SERVO DAISY-CHAIN (5x HD-1910M · F2=3A, C23=220uF)</text>

    <text x="218" y="467" fill="#0f172a" font-size="9.5" font-weight="bold">Pin 1: DATA (1Mbps)</text>
    {net_flag_left(205, 463, "FEETECH_DATA_1M", "#bae6fd", "#0284c7", "#075985", width=128)}
    <text x="218" y="501" fill="#0f172a" font-size="9.5" font-weight="bold">Pin 2: VCC (+7.4V)</text>
    {net_flag_left(205, 497, "+7.4V_SERVO", "#fee2e2", "#dc2626", "#991b1b", width=128)}
    <text x="218" y="535" fill="#0f172a" font-size="9.5" font-weight="bold">Pin 3: GND (Common)</text>
    <line x1="168" y1="531" x2="205" y2="531" stroke="#0f172a" stroke-width="1.8"/>
    {gnd_symbol(168, 531, "GND")}

    <line x1="365" y1="449" x2="365" y2="561" stroke="#e2e8f0" stroke-width="1.2"/>
    <text x="378" y="465" fill="#0369a1" font-size="9" font-weight="bold">├─► ID 20 : right_hip_yaw   (Home   0.0°)</text>
    <text x="378" y="485" fill="#0369a1" font-size="9" font-weight="bold">├─► ID 21 : right_hip_roll  (Home  +5.0°)</text>
    <text x="378" y="505" fill="#0369a1" font-size="9" font-weight="bold">├─► ID 22 : right_hip_pitch (Home +22.0°)</text>
    <text x="378" y="525" fill="#0369a1" font-size="9" font-weight="bold">├─► ID 23 : right_knee      (Home   0.0°)</text>
    <text x="378" y="545" fill="#0369a1" font-size="9" font-weight="bold">└─► ID 24 : right_ankle     (Home -22.0°)</text>

    <!-- 4D. P3: HEAD, NECK & BEAK CHAIN (5x Feetech HD-1910M, IDs 30..34) -->
    <rect x="205" y="588" width="420" height="145" rx="5" fill="#ffffff" stroke="#d97706" stroke-width="2"/>
    <rect x="205" y="588" width="420" height="28" rx="4" fill="#d97706"/>
    <text x="415" y="606" fill="#ffffff" font-size="10.5" font-weight="bold" text-anchor="middle">P3: HEAD, NECK &amp; BEAK CHAIN (5x HD-1910M · F3=3A, C25=220uF)</text>

    <text x="218" y="638" fill="#0f172a" font-size="9.5" font-weight="bold">Pin 1: DATA (1Mbps)</text>
    {net_flag_left(205, 634, "FEETECH_DATA_1M", "#bae6fd", "#0284c7", "#075985", width=128)}
    <text x="218" y="670" fill="#0f172a" font-size="9.5" font-weight="bold">Pin 2: VCC (+7.4V)</text>
    {net_flag_left(205, 666, "+7.4V_SERVO", "#fee2e2", "#dc2626", "#991b1b", width=128)}
    <text x="218" y="702" fill="#0f172a" font-size="9.5" font-weight="bold">Pin 3: GND (Common)</text>
    <line x1="168" y1="698" x2="205" y2="698" stroke="#0f172a" stroke-width="1.8"/>
    {gnd_symbol(168, 698, "GND")}

    <line x1="365" y1="620" x2="365" y2="725" stroke="#e2e8f0" stroke-width="1.2"/>
    <text x="378" y="636" fill="#b45309" font-size="9" font-weight="bold">├─► ID 30 : neck_pitch      (Home +20.0°)</text>
    <text x="378" y="655" fill="#b45309" font-size="9" font-weight="bold">├─► ID 31 : head_pitch      (Home +20.0°)</text>
    <text x="378" y="674" fill="#b45309" font-size="9" font-weight="bold">├─► ID 32 : head_yaw        (Home   0.0°)</text>
    <text x="378" y="693" fill="#b45309" font-size="9" font-weight="bold">├─► ID 33 : head_roll       (Home   0.0°)</text>
    <text x="378" y="712" fill="#b45309" font-size="9" font-weight="bold">└─► ID 34 : mouth_beak      (0°..+30° Beak)</text>
  </g>

  <!-- ========================================================================================= -->
  <!-- SECTION 5 (BOTTOM-RIGHT): 6-DOF TRUNK IMU, 2S1P 18650 VBAT ADC & SMARTPHONE WEB UI PTT    -->
  <!-- ========================================================================================= -->
  {section_box(1502, 825, 650, 470, "5. 6-DOF TRUNK IMU (I2C GPIO8/9), 2S1P 18650 ADC & SMARTPHONE WEB UI PTT")}

  <g transform="translate(1502, 825)">
    <!-- U4: QMI8658A / MPU6050 6-DOF IMU -->
    <rect x="205" y="28" width="420" height="150" rx="5" fill="#ffffff" stroke="#16a34a" stroke-width="2"/>
    <rect x="205" y="28" width="420" height="28" rx="4" fill="#16a34a"/>
    <text x="415" y="46" fill="#ffffff" font-size="10.5" font-weight="bold" text-anchor="middle">U4: QMI8658A (0x6B) / MPU6050 (0x68) 6-DOF TRUNK IMU</text>

    <text x="218" y="78" fill="#0f172a" font-size="9.5" font-weight="bold">VCC (3.3V In)</text>
    {net_flag_left(205, 74, "+3V3", "#ffe4e6", "#e11d48", "#881337", width=110)}

    <text x="218" y="106" fill="#0f172a" font-size="9.5" font-weight="bold">GND (Ground)</text>
    <line x1="168" y1="102" x2="205" y2="102" stroke="#0f172a" stroke-width="1.8"/>
    {gnd_symbol(168, 102, "GND")}

    <text x="218" y="138" fill="#0f172a" font-size="9.5" font-weight="bold">SCL (GPIO9 / 400kHz)</text>
    {net_flag_left(205, 134, "IMU_SCL", "#dcfce7", "#16a34a", "#14532d", width=110)}

    <text x="218" y="166" fill="#0f172a" font-size="9.5" font-weight="bold">SDA (GPIO8 / 400kHz)</text>
    {net_flag_left(205, 162, "IMU_SDA", "#dcfce7", "#16a34a", "#14532d", width=110)}

    <rect x="375" y="68" width="232" height="96" rx="4" fill="#f0fdf4" stroke="#86efac" stroke-width="1.2"/>
    <text x="491" y="88" fill="#166534" font-size="9" font-weight="bold" text-anchor="middle">100 Hz Attitude &amp; Strapping Safe</text>
    <text x="491" y="104" fill="#334155" font-size="8.5" text-anchor="middle">• 4.7kΩ pull-ups hold IO8/IO9 HIGH</text>
    <text x="491" y="120" fill="#334155" font-size="8.5" text-anchor="middle">• Decoupling: C1=1uF, C2=100nF</text>
    <text x="491" y="136" fill="#334155" font-size="8.5" text-anchor="middle">• Auto-detected by C3 (~350 µs/tick)</text>
    <text x="491" y="152" fill="#15803d" font-size="8.2" font-weight="bold" text-anchor="middle">Feeds CT-DM-VLIO + 50Hz RL Obs</text>

    <!-- U5: Option A — Smartphone Web UI Push-to-Talk (Wi-Fi -> Pi Zero W Whistle S2T) -->
    <rect x="24" y="196" width="601" height="142" rx="5" fill="#faf5ff" stroke="#7c3aed" stroke-width="2"/>
    <rect x="24" y="196" width="601" height="28" rx="4" fill="#7c3aed"/>
    <text x="324" y="214" fill="#ffffff" font-size="10.2" font-weight="bold" text-anchor="middle">OPTION A: SMARTPHONE WEB UI PUSH-TO-TALK (WI-FI -&gt; PI ZERO W WHISTLE S2T · NO INMP441!)</text>

    <!-- Left Smartphone PTT Box -->
    <rect x="40" y="236" width="185" height="90" rx="4" fill="#ffffff" stroke="#9333ea" stroke-width="1.5"/>
    <text x="132" y="255" fill="#6b21a8" font-size="9.2" font-weight="bold" text-anchor="middle">📱 SMARTPHONE BROWSER</text>
    <text x="132" y="271" fill="#334155" font-size="8.3" text-anchor="middle">• Live `head_camera` FPV View</text>
    <text x="132" y="286" fill="#ec4899" font-size="8.5" font-weight="bold" text-anchor="middle">• Hold `🎙️ Hold to Speak`</text>
    <text x="132" y="301" fill="#334155" font-size="8.2" text-anchor="middle">• Near-mouth mic (+30dB SNR)</text>
    <text x="132" y="316" fill="#15803d" font-size="8" font-weight="bold" text-anchor="middle">Zero convention crowd/gear noise!</text>

    <!-- Wireless 2.4GHz Wi-Fi Link Arrow -->
    <line x1="225" y1="281" x2="345" y2="281" stroke="#9333ea" stroke-width="2.2" stroke-dasharray="5,3"/>
    <polygon points="345,281 335,276 335,286" fill="#9333ea"/>
    <text x="285" y="264" fill="#7c3aed" font-size="8.5" font-weight="bold" text-anchor="middle">2.4GHz Wi-Fi Hotspot</text>
    <text x="285" y="276" fill="#475569" font-size="8" text-anchor="middle">POST `/api/whistle`</text>
    <text x="285" y="297" fill="#64748b" font-size="7.8" text-anchor="middle">(16kHz 16-bit PCM WAV)</text>
    <text x="285" y="310" fill="#0284c7" font-size="7.8" font-weight="bold" text-anchor="middle">+ Live FPV Stream Back</text>

    <!-- Right Pi Zero W Whistle + Needle 3 Box -->
    <rect x="348" y="236" width="262" height="90" rx="4" fill="#ffffff" stroke="#16a34a" stroke-width="1.5"/>
    <text x="479" y="255" fill="#15803d" font-size="9.2" font-weight="bold" text-anchor="middle">🦆 U3: PI ZERO W VOICE BRAIN</text>
    <text x="479" y="271" fill="#334155" font-size="8.3" text-anchor="middle">1. Cactus Whistle (`whistle_d4.cact`, ~62ms)</text>
    <text x="479" y="286" fill="#334155" font-size="8.3" text-anchor="middle">2. Cactus Needle 3 (`duck_4l.cact`, ~36ms)</text>
    <text x="479" y="301" fill="#334155" font-size="8.3" text-anchor="middle">3. Triggers 30 RL Skills @ 50Hz over UART0</text>
    <text x="479" y="316" fill="#7c3aed" font-size="8" font-weight="bold" text-anchor="middle">Frees GPIO1, GPIO6, GPIO7, GPIO10 on C3!</text>

    <!-- 2S1P 18650 Battery Voltage Divider (R4=30kOhm / R5=10kOhm -> VBAT_SENSE on GPIO0) -->
    <rect x="24" y="352" width="601" height="104" rx="5" fill="#fffbeb" stroke="#d97706" stroke-width="1.6"/>
    <text x="36" y="372" fill="#92400e" font-size="9.5" font-weight="bold">2S1P 18650 HIGH-DRAIN LI-ION TELEMETRY DIVIDER (R4=30kΩ / R5=10kΩ -&gt; C3 GPIO0 ADC1_CH0):</text>

    {net_flag_left(148, 405, "+7.4V_SERVO", "#fee2e2", "#dc2626", "#991b1b", width=102, stub=16)}
    <line x1="148" y1="405" x2="180" y2="405" stroke="#dc2626" stroke-width="2"/>
    <rect x="180" y="395" width="56" height="20" fill="#ffffff" stroke="#0f172a" stroke-width="1.8"/>
    <text x="208" y="409" fill="#0f172a" font-size="8.8" font-weight="bold" text-anchor="middle">R4 30kΩ</text>
    <line x1="236" y1="405" x2="340" y2="405" stroke="#d97706" stroke-width="2"/>
    <circle cx="276" cy="405" r="4" fill="#d97706"/>
    <line x1="276" y1="405" x2="276" y2="424" stroke="#0f172a" stroke-width="1.8"/>
    <rect x="248" y="424" width="56" height="18" fill="#ffffff" stroke="#0f172a" stroke-width="1.6"/>
    <text x="276" y="436" fill="#0f172a" font-size="8.5" font-weight="bold" text-anchor="middle">R5 10kΩ</text>
    <line x1="304" y1="433" x2="326" y2="433" stroke="#0f172a" stroke-width="1.8"/>
    {gnd_symbol(326, 422, "GND")}
    {net_flag_right(340, 405, "VBAT_SENSE", "#fef3c7", "#d97706", "#92400e", width=102, stub=16)}
    <text x="468" y="396" fill="#78350f" font-size="8.0" font-weight="bold">• 8.40V Full -&gt; 2.10V (GPIO0)</text>
    <text x="468" y="411" fill="#78350f" font-size="8.0" font-weight="bold">• 7.40V Nom  -&gt; 1.85V (GPIO0)</text>
    <text x="468" y="426" fill="#dc2626" font-size="8.0" font-weight="bold">• 6.40V Warn -&gt; 1.60V (Swap!)</text>
  </g>

  <!-- ========================================================================================= -->
  <!-- ENGINEERING TITLE BLOCK (BOTTOM-RIGHT)                                                    -->
  <!-- ========================================================================================= -->
  <g transform="translate(1502, 1320)">
    <rect width="650" height="98" fill="#ffffff" stroke="#334155" stroke-width="2"/>
    <line x1="0" y1="34" x2="650" y2="34" stroke="#334155" stroke-width="1.5"/>
    <line x1="0" y1="66" x2="650" y2="66" stroke="#cbd5e1" stroke-width="1.2"/>
    <line x1="395" y1="34" x2="395" y2="98" stroke="#334155" stroke-width="1.2"/>
    <line x1="545" y1="66" x2="545" y2="98" stroke="#cbd5e1" stroke-width="1.2"/>

    <text x="14" y="22" fill="#0f172a" font-size="12.5" font-weight="bold">TITLE: MICRODUCK / XGO-DUCK — MAIN SYSTEM SCHEMATIC</text>
    <text x="14" y="54" fill="#475569" font-size="9.5">PROJECT: Microduck Embodied RL Robot (2S1P 18650 + Phone Web PTT)</text>
    <text x="405" y="54" fill="#0f172a" font-size="9.5" font-weight="bold">SYSTEM: ESP32-C3 SUPERMINI + PI ZERO W</text>
    <text x="14" y="85" fill="#475569" font-size="9">ENGINEER: Antigravity Pair-Programmer</text>
    <text x="245" y="85" fill="#64748b" font-size="9">DATE: 2026-11-07</text>
    <text x="405" y="85" fill="#475569" font-size="9">REV: 3.1 (2S18650 + PHONE PTT)</text>
    <text x="553" y="85" fill="#475569" font-size="9">SHEET: 1/1 (A3)</text>
  </g>
</svg>
"""
    return svg


def build_easyeda_standard_json() -> dict:
    """Build an importable EasyEDA Standard schematic JSON (`docType: 1`) for ESP32-C3 SuperMini."""
    shapes = [
        "T~L~120~70~0~#0f172a~~20pt~bold~~0~MICRODUCK / XGO-DUCK — MAIN SYSTEM SCHEMATIC (ESP32-C3 SUPERMINI + PI ZERO W v1.1 + 2S1P 18650 + PHONE PTT)~1~start~gge10~0~",
        "T~L~120~105~0~#475569~~11pt~~~0~1. 2S1P 18650 3000mAh 30A Power & 5V Isolation | 2. 16-Pin ESP32-C3 SuperMini | 3. Pi Zero W v1.1 | 4. 1Mbps Feetech Bus | 5. IMU + Smartphone Web UI PTT~1~start~gge11~0~",
        "R~120~150~~~360~200~#0284c7~2~0~#f0f9ff~gge100~0~",
        "T~L~140~180~0~#0369a1~~12pt~bold~~0~U1: MINI360 / MP1584 5V 3A STEP-DOWN (2S1P 18650 7.4V -> +5V_MAIN)~1~start~gge101~0~",
        "T~L~140~215~0~#dc2626~~10pt~bold~~0~BT1: 2S1P 18650 Li-Ion (Sony VTC6 / Molicel P30B 3000mAh 30A ~98g) -> F1 (PTC) -> SW1 -> +7.4V_SERVO~1~start~gge102~0~",
        "T~L~140~245~0~#0f172a~~10pt~~~0~U1 OUT+ (+5.1V) + C1 (1000uF 16V) -> +5V_MAIN (Feeds ESP32-C3 5V Pin & Pi Zero W Pins 2/4)~1~start~gge103~0~",
        "R~120~390~~~360~220~#16a34a~2~0~#f0fdf4~gge200~0~",
        "T~L~140~420~0~#15803d~~12pt~bold~~0~U3: RASPBERRY PI ZERO W (v1.1) (40-PIN J8 HEADER)~1~start~gge201~0~",
        "T~L~140~455~0~#0f172a~~10pt~~~0~J8 Pin 2/4: +5V_MAIN | J8 Pin 6/9/14: GND~1~start~gge202~0~",
        "T~L~140~485~0~#15803d~~10pt~bold~~0~J8 Pin 8 (GPIO14 TXD0) -> PI_UART_TX (to ESP32-C3 RX0 / GPIO20 @ 921600 baud)~1~start~gge203~0~",
        "T~L~140~515~0~#0d9488~~10pt~bold~~0~J8 Pin 10 (GPIO15 RXD0) <- PI_UART_RX (from ESP32-C3 TX0 / GPIO21 @ 921600 baud)~1~start~gge204~0~",
        "R~540~150~~~380~520~#1e293b~2~0~#f8fafc~gge300~0~",
        "T~L~560~180~0~#0284c7~~13pt~bold~~0~U2: ESP32-C3 SUPERMINI (ESP32-C3FN4 · 160MHz RISC-V · 16-PIN)~1~start~gge301~0~",
        "T~L~560~215~0~#0f172a~~10pt~bold~~0~LEFT HEADER (Pins 1..8):~1~start~gge302~0~",
        "T~L~560~240~0~#334155~~9pt~~~0~Pin 1 (5V) <- +5V_MAIN | Pin 2 (GND) <- GND | Pin 3 (3V3) -> +3V3~1~start~gge303~0~",
        "T~L~560~265~0~#0284c7~~9pt~bold~~0~Pin 4 (GPIO4 UART1_TX) -> SERVO_TX1 | Pin 5 (GPIO5 UART1_RX) <- SERVO_RX1 (1 Mbps)~1~start~gge304~0~",
        "T~L~560~290~0~#16a34a~~9pt~bold~~0~Pin 6 (GPIO6) -> NC | Pin 7 (GPIO7) -> NC | Pin 8 (GPIO8 SDA) <-> IMU_SDA~1~start~gge305~0~",
        "T~L~560~330~0~#0f172a~~10pt~bold~~0~RIGHT HEADER (Pins 9..16):~1~start~gge306~0~",
        "T~L~560~355~0~#16a34a~~9pt~bold~~0~Pin 16 (GPIO9 SCL) -> IMU_SCL | Pin 15 (GPIO10) -> NC (Phone PTT Used)~1~start~gge307~0~",
        "T~L~560~380~0~#0d9488~~9pt~bold~~0~Pin 14 (GPIO20 RX0) <- PI_UART_TX | Pin 13 (GPIO21 TX0) -> PI_UART_RX (921.6k)~1~start~gge308~0~",
        "T~L~560~405~0~#d97706~~9pt~bold~~0~Pin 12 (GPIO0 ADC1_0) <- VBAT_SENSE (R4=30k/R5=10k) | Pin 11 (GPIO1) -> NC~1~start~gge309~0~",
        "T~L~560~430~0~#0284c7~~9pt~bold~~0~Pin 10 (GPIO2 Strap) -> NC (Float HIGH) | Pin 9 (GPIO3) -> BUS_DIR_OE~1~start~gge310~0~",
        "R~980~150~~~440~320~#0284c7~2~0~#ffffff~gge400~0~",
        "T~L~1000~180~0~#0284c7~~12pt~bold~~0~4. 1 Mbps HALF-DUPLEX BUS (UART1) & 15x FEETECH HD-1910M SERVOS~1~start~gge401~0~",
        "T~L~1000~210~0~#0f172a~~10pt~~~0~SERVO_TX1 (GPIO4) --[R1 1kOhm]--+-- FEETECH_DATA_1M (+ R2 10kOhm to +3V3 + SERVO_RX1 GPIO5)~1~start~gge402~0~",
        "T~L~1000~245~0~#16a34a~~10pt~bold~~0~P1 (Left Leg, F1=3A, C21=220uF): IDs 10, 11, 12, 13, 14 (Pin1=DATA, Pin2=+7.4V_SERVO, Pin3=GND)~1~start~gge403~0~",
        "T~L~1000~275~0~#0284c7~~10pt~bold~~0~P2 (Right Leg, F2=3A, C23=220uF): IDs 20, 21, 22, 23, 24 (Pin1=DATA, Pin2=+7.4V_SERVO, Pin3=GND)~1~start~gge404~0~",
        "T~L~1000~305~0~#d97706~~10pt~bold~~0~P3 (Head/Beak, F3=3A, C25=220uF): IDs 30, 31, 32, 33, 34 (Pin1=DATA, Pin2=+7.4V_SERVO, Pin3=GND)~1~start~gge405~0~",
        "R~980~490~~~440~180~#7c3aed~2~0~#faf5ff~gge500~0~",
        "T~L~1000~520~0~#7c3aed~~12pt~bold~~0~5. U4: 6-DOF IMU (I2C), 2S1P 18650 ADC & OPTION A SMARTPHONE WEB UI PTT~1~start~gge501~0~",
        "T~L~1000~550~0~#16a34a~~10pt~~~0~U4 IMU (QMI8658A 0x6B / MPU6050 0x68): VCC=+3V3, GND, SDA=IMU_SDA (GPIO8), SCL=IMU_SCL (GPIO9)~1~start~gge502~0~",
        "T~L~1000~580~0~#7c3aed~~10pt~bold~~0~Option A Smartphone PTT: Browser Hold-to-Speak -> 2.4GHz Wi-Fi -> Pi Zero W Whistle S2T (No INMP441!)~1~start~gge503~0~",
        "T~L~1000~610~0~#d97706~~10pt~bold~~0~2S1P 18650 Divider: +7.4V_SERVO -> R4(30k)/R5(10k) -> VBAT_SENSE (GPIO0 ADC1_CH0)~1~start~gge504~0~",
    ]
    return {
        "head": {
            "docType": "1",
            "editorVersion": "6.5.40",
            "newgId": True,
            "c_para": {
                "Title": "Microduck / XGO-Duck Main System Schematic (ESP32-C3 SuperMini + Pi Zero W v1.1 + 15x Feetech 1910 + Whistle S2T)",
                "Company": "Microduck Embodied RL Suite",
                "Sheet": "1/1",
                "Author": "Antigravity Pair-Programmer",
            },
            "x": "0",
            "y": "0",
        },
        "canvas": "CA~2000~1400~#FFFFFF~yes~#E2E8F0~10~100~100~line~10~pixel~5~0~0",
        "shape": shapes,
        "BBox": {"x": 80, "y": 50, "width": 1400, "height": 680},
    }


def build_interactive_html(svg_content: str, json_content: str) -> str:
    """Wrap the schematic SVG in a clean, clutter-free full-page view (no top header, zoom buttons, or download bar)."""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>Microduck / XGO-Duck — Hardware Schematic (ESP32-C3 SuperMini)</title>
  <style>
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; background: #ffffff; color: #0f172a;
      font-family: system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    }}
    #viewport {{
      width: 100%; overflow: auto; display: flex; justify-content: center; align-items: flex-start;
      padding: 8px;
    }}
    #sheet-wrap {{
      background: #ffffff;
      width: 100%; max-width: 2200px;
    }}
    #sheet-wrap svg {{
      width: 100%; height: auto; display: block;
    }}
  </style>
</head>
<body>
  <div id="viewport">
    <div id="sheet-wrap">
      {svg_content}
    </div>
  </div>
</body>
</html>
"""


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    svg_str = build_svg_schematic()
    eda_dict = build_easyeda_standard_json()
    json_str = json.dumps(eda_dict, indent=2)
    html_str = build_interactive_html(svg_str, json_str)

    svg_path = OUT_DIR / "Microduck_PiZeroW_ESP32_EasyEDA.svg"
    json_path = OUT_DIR / "Microduck_PiZeroW_ESP32_EasyEDA.json"
    html_path = OUT_DIR / "Microduck_EasyEDA_Interactive.html"
    png_path = OUT_DIR / "Microduck_PiZeroW_ESP32_EasyEDA.png"

    svg_path.write_text(svg_str, encoding="utf-8")
    json_path.write_text(json_str, encoding="utf-8")
    html_path.write_text(html_str, encoding="utf-8")

    hw_sub = OUT_DIR / "hardware_schematic"
    if hw_sub.is_dir():
        (hw_sub / "Microduck_EasyEDA_Interactive.html").write_text(html_str, encoding="utf-8")
        (hw_sub / "Microduck_PiZeroW_ESP32_EasyEDA.svg").write_text(svg_str, encoding="utf-8")
        (hw_sub / "Microduck_PiZeroW_ESP32_EasyEDA.json").write_text(json_str, encoding="utf-8")

    try:
        import resvg_py

        png_bytes = resvg_py.svg_to_bytes(
            svg_string=svg_str,
            width=2200,
            height=1460,
            font_dirs=["C:/Windows/Fonts"],
        )
        png_path.write_bytes(png_bytes)
        print(f"Generated Crisp PNG    : {png_path} ({len(png_bytes)} bytes)")
    except Exception as exc:
        print(f"PNG render skipped: {exc}")

    if ARTIFACT_DIR.exists():
        try:
            shutil.copy2(svg_path, ARTIFACT_DIR / "Microduck_PiZeroW_ESP32_EasyEDA.svg")
            if png_path.exists():
                shutil.copy2(png_path, ARTIFACT_DIR / "Microduck_PiZeroW_ESP32_EasyEDA.png")
            print(f"Synced schematic SVG/PNG to artifact directory: {ARTIFACT_DIR}")
        except Exception as exc:
            print(f"Artifact sync skipped: {exc}")

    print(f"Generated EasyEDA JSON : {json_path} ({len(json_str)} bytes)")
    print(f"Generated Schematic SVG: {svg_path} ({len(svg_str)} bytes)")
    print(f"Generated Interactive  : {html_path} ({len(html_str)} bytes)")


if __name__ == "__main__":
    main()
