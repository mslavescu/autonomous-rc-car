# Autonomous RC Car with ESP32-CAM

ESP32-CAM based RC car with video streaming to a Python server and autonomous driving using color-based MoCo-Care Vision Method (road-following via yellow lane detection).

## Hardware

| Component | Details |
|-----------|---------|
| MCU | ESP32-CAM (AI-Thinker) |
| Motor Driver | L298N |
| Motors | 2x DC Geared Motors |
| Chassis | 2WD/4WD RC Car Chassis |
| Power | 2S LiPo 7.4V or 4x AA (motors) + 5V (ESP32) |

## Wiring

### ESP32-CAM -> L298N

| ESP32-CAM Pin | L298N Pin |
|---------------|-----------|
| GPIO13 (D13) | IN1 |
| GPIO12 (D12) | IN2 |
| GPIO14 (D14) | IN3 |
| GPIO27 (D27) | IN4 |
| GND | GND |

| L298N Pin | To |
|-----------|-----|
| ENA | 5V (jumper: full speed) |
| ENB | 5V (jumper: full speed) |
| Motor A | Left wheels |
| Motor B | Right wheels |

### Power

- Motor batteries (7.4V) -> L298N VCC
- L298N 5V output -> ESP32-CAM 5V pin (or use AMS1117 5V regulator)

## Setup

1. Install ESP32 board in Arduino IDE: https://dl.espressif.com/dl/package_esp32_index.json
2. Install libraries:
   - **ESP32Servo** by Kevin Harrington (for ESP32 servo control, needed by ESP32Camera)
   - CameraWebServer example libraries come with ESP32 board package
3. Configure WiFi credentials and server IP in `esp32-firmware/ESP32CAM_RC_Car.ino`
4. Configure server IP in `server/config.yaml`
5. Flash firmware to ESP32-CAM
6. Install Python dependencies: `pip install -r server/requirements.txt`
7. Start server: `cd server && python server.py`
8. Open browser: http://<pi-ip>:5000

## How It Works (MoCo-Care Color Vision Method)

1. ESP32-CAM captures frames and streams via MJPEG HTTP POST
2. Python server receives stream, decodes frames
3. Vision pipeline:
   - Convert to HSV color space
   - Create yellow color mask (primary lane marker)
   - Fall back to white/gray road detection
   - Compute center of mass of lane pixels
   - Derive steering error (offset from frame center)
   - Detect lane edges for curvature awareness
4. PID controller converts error to steering commands
5. Motor commands sent back to ESP32-CAM via HTTP GET
6. Car adjusts speed/steering to follow lane

## Manual Control

Send manual commands via HTTP GET:
```
http://<esp32-ip>/control?cmd=F   # Forward
http://<esp32-ip>/control?cmd=B   # Backward
http://<esp32-ip>/control?cmd=L   # Left
http://<esp32-ip>/control?cmd=R   # Right
http://<esp32-ip>/control?cmd=S   # Stop
```

## Project Structure

```
rc-car-autonomous/
├── esp32-firmware/
│   └── ESP32CAM_RC_Car.ino
├── server/
│   ├── server.py
│   ├── config.yaml
│   └── requirements.txt
└── README.md
```
