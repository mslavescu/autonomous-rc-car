# ESP32-CAM Autonomous RC Car

Monocular vision-based autonomous RC car using ESP32-CAM for video streaming
and a Python server for AI-driven navigation.

## Architecture

```
[ESP32-CAM + RC Car] <--WiFi MJPEG stream--> [Python Server]
                                                   |
                                          [Monocular Vision]
                                          [Lane Detection]
                                          [Obstacle Avoidance]
                                                   |
                                          [PID Controller]
                                                   |
                                      <--HTTP commands--> [ESP32-CAM]
```

## Components

- ESP32-CAM module
- RC car chassis with 2WD or 4WD
- L298N or TB6612FNG motor driver
- 5V/2A power supply (separate from ESP32)
- Jumper wires

## Quick Start

1. Flash firmware: `firmware/esp32_car.ino` (Arduino IDE)
2. Install deps: `cd server && pip install -r requirements.txt`
3. Run server: `python server/main.py`
4. Open browser: `http://localhost:8080`

## Controls

- Autonomous mode: Vision-based lane following + obstacle avoidance
- Manual mode: Web joystick or keyboard (WASD)
- Switch: Press 'M' key or click button in web UI

## Directory Structure

- `firmware/` - Arduino sketch for ESP32-CAM
- `server/` - Python server with vision and control
  - `vision/` - Monocular vision pipeline
  - `controller/` - PID controller and state machine
  - `streaming/` - Video stream receiver
- `web/` - Manual control interface
