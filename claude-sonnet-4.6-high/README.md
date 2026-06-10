# ESP32-CAM Autonomous RC Car

Mono-camera autonomous driving using an ESP32-CAM, lane detection, and a PID steering controller.

```
┌──────────────────────────────────────────────────────────────┐
│              System Architecture                             │
│                                                              │
│  ┌──────────────┐  MJPEG stream   ┌────────────────────┐    │
│  │  ESP32-CAM   │ ──────────────► │  Python Server     │    │
│  │  (AI Thinker)│                 │                     │    │
│  │              │ ◄────────────── │  Lane Detection    │    │
│  │  OV2640 cam  │  /control?      │  PID Controller    │    │
│  │  L298N motor │  left=X&right=Y │  Flask Dashboard   │    │
│  └──────────────┘                 └─────────┬──────────┘    │
│                                             │                │
│                                   ┌─────────▼──────────┐    │
│                                   │   Browser :5000     │    │
│                                   │   Live video + UI   │    │
│                                   └────────────────────┘    │
└──────────────────────────────────────────────────────────────┘
```

---

## Hardware Requirements

| Item | Notes |
|------|-------|
| AI Thinker ESP32-CAM | Any clone works; ensure it has PSRAM for VGA |
| L298N Dual H-Bridge | Or TB6612FNG / DRV8833 (adjust wiring accordingly) |
| RC car chassis | Tank-style 2WD with independent left/right motors |
| FTDI USB-UART adapter | For uploading firmware (CP2102 / CH340 also fine) |
| 7–12V battery pack | External power for L298N; 3.3V from ESP32 for logic |
| Jumper wires | ~20 female-female |

---

## Wiring

### ESP32-CAM → L298N Motor Driver

```
ESP32-CAM GPIO  │  L298N Pin  │  Function
────────────────┼─────────────┼──────────────────────
GPIO 14         │  ENA        │  Left motor PWM speed
GPIO 13         │  IN1        │  Left motor forward
GPIO 12         │  IN2        │  Left motor backward
GPIO 15         │  ENB        │  Right motor PWM speed
GPIO 16         │  IN3        │  Right motor forward
GPIO  2         │  IN4        │  Right motor backward
GND             │  GND        │  Common ground
```

```
L298N           │  Motor / Power
────────────────┼───────────────────────────────────
OUT1, OUT2      │  Left motor terminals
OUT3, OUT4      │  Right motor terminals
12V / VIN       │  7–12V battery (+)
GND             │  Battery (−) + ESP32 GND
5V (if no JP)   │  ESP32 5V pin  ← only if L298N has 5V regulator
```

> ⚠️  **GPIO 12 boot note:**  GPIO 12 controls flash voltage strapping on
>     ESP32.  It must be LOW at power-on (our default is motors stopped = LOW,
>     so this is safe).  Do not add pull-up resistors to GPIO 12.

> ⚠️  **GPIO 2:**  Has an onboard LED; it will flicker slightly with motor PWM.
>     For a cleaner build swap to GPIO 16 or use an external motor driver.

### Camera Mounting
Mount the camera on the front of the car angled slightly downward (~10–20°)
so the lower 45% of the frame captures the road/track surface with lane markings.

---

## Software Setup

### 1 — Arduino Firmware (ESP32-CAM)

**Install board support:**
1. In Arduino IDE → Preferences → Additional Board URLs:
   ```
   https://raw.githubusercontent.com/espressif/arduino-esp32/gh-pages/package_esp32_index.json
   ```
2. Boards Manager → install **esp32** by Espressif

**Select board:**  `Tools → Board → AI Thinker ESP32-CAM`

**Configure `esp32cam_car.ino`:**
```cpp
#define WIFI_SSID     "YOUR_WIFI_SSID"
#define WIFI_PASSWORD "YOUR_WIFI_PASSWORD"
```

**Upload (FTDI method):**
1. Connect FTDI: TX→GPIO3, RX→GPIO1, GND→GND, 5V→5V
2. Pull GPIO 0 to GND (boot mode)
3. Press Reset on ESP32-CAM
4. Click Upload in Arduino IDE
5. After upload: remove GPIO 0 jumper, press Reset again

**Get the IP address** from Serial Monitor (115200 baud):
```
[wifi] Connected! IP: 192.168.1.xxx
```

---

### 2 — Python Server

**Requirements:**  Python 3.10+

```bash
cd server/
pip install -r requirements.txt
```

**Update `autonomous_server.py`** with the ESP32-CAM IP:
```python
ESP32_IP: str = "192.168.1.xxx"    # ← your ESP32-CAM IP here
```

**Run:**
```bash
python autonomous_server.py
```

**Open dashboard:**  http://localhost:5000

---

## Usage

### Dashboard Controls

| Control | Action |
|---------|--------|
| MANUAL / AUTO buttons | Switch drive mode |
| D-pad / WASD keys | Manual steering (hold to move) |
| Base Speed slider | Set autonomous cruise speed (60–220) |
| Kp / Ki / Kd sliders | Tune PID gains live |
| APPLY PID button | Push tuned values to running controller |
| ■ Stop button | Emergency stop |

### API Endpoints (direct access)

```
GET  /video_feed              MJPEG stream (processed with overlays)
GET  /api/status              JSON telemetry snapshot
POST /api/mode      {mode}    "manual" or "auto"
POST /api/control   {left, right}   Motor speeds −255…255
POST /api/pid       {kp, ki, kd, base_speed}
POST /api/stop                Emergency stop
```

---

## Vision Pipeline

```
Frame (320×240)
    │
    ▼ cv2.cvtColor → GRAY
    ▼ GaussianBlur (5×5)
    ▼ Canny edge detector  (low=50, high=150)
    │
    ▼ Trapezoidal ROI mask
      (keeps lower 45% of frame — the road ahead)
    │
    ▼ HoughLinesP  (threshold=50, minLen=40, maxGap=150)
    │
    ├── slope < −0.25  →  LEFT  lane candidates
    └── slope > +0.25  →  RIGHT lane candidates
    │
    ▼ Length-weighted average per side
    ▼ 5-frame temporal smoothing
    │
    ▼ Extrapolate to pixel coordinates
    ▼ Lane-center X = (left_bottom_x + right_bottom_x) / 2
    ▼ Error = lane_center_x − frame_center_x
    │
    ▼ PID(error) → steering correction
    ▼ Differential drive:
         left_speed  = base_speed − steering × TURN_SCALE
         right_speed = base_speed + steering × TURN_SCALE
    │
    ▼ HTTP GET /control?left=XXX&right=XXX  →  ESP32-CAM
```

---

## PID Tuning Guide

Start with all zeros except Kp, then increase each in order:

| Step | What to adjust | Target behavior |
|------|---------------|-----------------|
| 1    | Increase Kp   | Car steers toward center (may oscillate) |
| 2    | Increase Kd   | Dampen oscillation, smooth response |
| 3    | Small Ki      | Eliminate steady-state offset on curved tracks |

Typical starting values for a slow RC car:
```
Kp = 0.40,  Ki = 0.005,  Kd = 0.12,  base_speed = 150
```

---

## Troubleshooting

**Camera stream shows black:**
- Check PSRAM in `cameraInit()` — QVGA fallback if no PSRAM
- Verify all 14 camera GPIO connections

**Motors not responding:**
- Confirm L298N is getting 7–12V on VIN, not from ESP32 5V
- Check GPIO assignments match actual wiring

**OpenCV can't read stream:**
- The server uses a custom MJPEG byte reader, not `cv2.VideoCapture`
- Confirm the stream is reachable: `curl http://<ESP32_IP>:81/stream`

**Car veers to one side:**
- Increase Kp slightly, or tune Kd
- Check camera is mounted straight (not tilted left/right)
- Mark lane lines with higher-contrast tape (white/yellow on dark surface)

**High CPU usage on server:**
- Reduce `FRAME_W`/`FRAME_H` to 160×120 in Config
- Lower `MAX_CMD_RATE`
