# Wiring Guide

## ESP32-CAM AI-Thinker Pinout

The ESP32-CAM has limited available GPIO pins since most are used by the camera.

### Available Pins for Motor Control

| GPIO | Function | Notes |
|------|----------|-------|
| GPIO 4 | LED (built-in) | Active LOW, use for status |
| GPIO 12 | Motor IN1 | Left motor forward |
| GPIO 13 | Motor IN2 | Left motor reverse |
| GPIO 14 | Motor IN3 | Right motor forward |
| GPIO 27 | Motor IN4 | Right motor reverse |
| GPIO 2 | Optional PWM ENA | Left motor speed |
| GPIO 15 | Optional PWM ENB | Right motor speed |

### L298N Motor Driver Connection

```
ESP32-CAM          L298N Motor Driver
─────────          ───────────────────
GPIO 12  ────────> IN1    (Left motor direction A)
GPIO 13  ────────> IN2    (Left motor direction B)
GPIO 14  ────────> IN3    (Right motor direction A)
GPIO 27  ────────> IN4    (Right motor direction B)
GPIO 2   ────────> ENA    (Left motor PWM - optional)
GPIO 15  ────────> ENB    (Right motor PWM - optional)
3.3V     ────────> GND    (MUST connect - common ground!)
5V       ────────> 12V    (External power for motors)
GND      ────────> GND    (External power ground)
```

### Power Requirements

- ESP32-CAM: 5V via USB or VIN pin (3.3V internally regulated)
- Motor driver: 7-12V external supply (separate from ESP32)
- **CRITICAL**: Common ground between ESP32 and motor driver

### Alternative: TB6612FNG (Recommended)

The TB6612FNG is more efficient than L298N and works with 3.3V logic:

```
ESP32-CAM          TB6612FNG
─────────          ─────────
GPIO 12  ────────> AIN1
GPIO 13  ────────> AIN2
GPIO 14  ────────> BIN1
GPIO 27  ────────> BIN2
GPIO 2   ────────> PWMA   (Left motor PWM)
GPIO 15  ────────> PWMB   (Right motor PWM)
3.3V     ────────> VM     (Motor power, 2.5-13.5V)
3.3V     ────────> VCC    (Logic, 2.3-5.5V)
GND      ────────> GND
```

### RC Car Integration

If using an existing RC car:
1. Remove the original receiver
2. Connect motor wires to motor driver outputs (OUT1/OUT2 for left, OUT3/OUT4 for right)
3. Power the motor driver from the RC car battery (if voltage compatible)
4. Power ESP32-CAM separately via USB or a 5V buck converter

### Safety Notes

- Always use common ground
- Never connect motors directly to ESP32 pins
- Use flyback diodes if not using a motor driver with built-in protection
- Test motor direction before autonomous mode - reverse wiring if needed
