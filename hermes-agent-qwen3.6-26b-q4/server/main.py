import sys
import os
import time
import threading
import json
import argparse
import cv2
import numpy as np
from io import BytesIO

from flask import Flask, Response, render_template, request, jsonify

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from server.streaming.camera import ESP32Camera
from server.vision.pipeline import VisionPipeline
from server.controller.car_controller import CarController


# ==================== CONFIGURATION ====================
DEFAULT_ESP32_IP = "192.168.1.100"
DEFAULT_SERVER_PORT = 8080
DEFAULT_CONTROL_FREQ = 20  # Hz


# ==================== FLASK APP ====================
app = Flask(__name__, template_folder="../web")

# Global state
camera = None
vision = None
controller = None
autonomous_mode = False
running = False


def init_system(esp32_ip, debug=False):
    """Initialize all system components."""
    global camera, vision, controller

    print(f"[System] Initializing with ESP32-CAM at {esp32_ip}")

    # Initialize camera
    camera = ESP32Camera(esp32_ip)

    # Initialize vision pipeline
    vision = VisionPipeline(debug=debug)

    # Initialize car controller
    controller = CarController(esp32_ip)

    # Check connection
    if controller.check_connection():
        print(f"[System] Connected to ESP32-CAM at {esp32_ip}")
    else:
        print(f"[System] WARNING: Cannot connect to {esp32_ip}")
        print(f"[System] Make sure the ESP32-CAM is powered and on the same network")

    # Start camera capture
    camera.start()

    # Wait for first frame
    for _ in range(50):
        frame = camera.get_frame()
        if frame is not None:
            print("[System] First frame received")
            break
        time.sleep(0.1)


def autonomous_loop():
    """Main autonomous driving loop."""
    global running, autonomous_mode

    print("[Autonomous] Starting autonomous driving loop")

    while running:
        if not autonomous_mode:
            time.sleep(0.05)
            continue

        try:
            # Get frame
            frame = camera.get_frame()
            if frame is None:
                time.sleep(0.05)
                continue

            # Process vision
            decision = vision.process(frame)

            # Send command
            controller.send_command(decision["action"], decision["speed"])

            # Log periodically
            if vision.frame_count % 30 == 0:
                stats = controller.get_command_stats()
                cam_status = camera.get_status()
                print(
                    f"[Autonomous] Frame {vision.frame_count} | "
                    f"Action: {decision['action']} | "
                    f"Speed: {decision['speed']} | "
                    f"Steering: {decision['steering']:.2f} | "
                    f"FPS: {cam_status['fps']} | "
                    f"Obstacle: {decision.get('obstacle_detected', False)}"
                )

        except Exception as e:
            print(f"[Autonomous] Error: {e}")
            controller.stop()

        # Control loop frequency
        time.sleep(1.0 / DEFAULT_CONTROL_FREQ)


# ==================== FLASK ROUTES ====================

@app.route("/")
def index():
    """Main control interface."""
    return render_template("index.html")


@app.route("/api/status")
def api_status():
    """Get system status."""
    status = {
        "autonomous": autonomous_mode,
        "running": running,
        "camera": camera.get_status() if camera else None,
        "controller": controller.get_command_stats() if controller else None,
    }
    return jsonify(status)


@app.route("/api/control", methods=["POST"])
def api_control():
    """Manual control endpoint."""
    global autonomous_mode

    data = request.json
    action = data.get("action", "stop")
    speed = data.get("speed", 200)

    if action == "toggle_autonomous":
        autonomous_mode = not autonomous_mode
        if not autonomous_mode:
            controller.stop()
        return jsonify({"autonomous": autonomous_mode})

    # Disable autonomous mode when manual control is used
    autonomous_mode = False

    if controller:
        success = controller.send_command(action, speed)
        return jsonify({"success": success, "action": action})

    return jsonify({"success": False, "error": "Controller not initialized"})


@app.route("/api/stream")
def video_stream():
    """MJPEG video stream from ESP32-CAM (re-broadcast)."""
    def generate():
        while running:
            frame = camera.get_frame()
            if frame is not None:
                # Add overlay info
                overlay = frame.copy()
                cv2.putText(
                    overlay,
                    "AUTO: " + ("ON" if autonomous_mode else "OFF"),
                    (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1
                )

                _, buffer = cv2.imencode(".jpg", overlay)
                frame_bytes = buffer.tobytes()

                yield (b"--frame\r\n"
                       b"Content-Type: image/jpeg\r\n"
                       b"Content-Length: " + str(len(frame_bytes)).encode()
                       b"\r\n\r\n" + frame_bytes + b"\r\n")
            time.sleep(0.06)

    return Response(
        generate(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/api/debug")
def debug_stream():
    """Debug video stream with vision overlay."""
    def generate():
        while running:
            frame = camera.get_frame()
            if frame is not None:
                decision = vision.process(frame)
                debug_img = decision.get("debug_image", frame)

                _, buffer = cv2.imencode(".jpg", debug_img)
                frame_bytes = buffer.tobytes()

                yield (b"--frame\r\n"
                       b"Content-Type: image/jpeg\r\n"
                       b"Content-Length: " + str(len(frame_bytes)).encode()
                       b"\r\n\r\n" + frame_bytes + b"\r\n")
            time.sleep(0.06)

    return Response(
        generate(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/api/esp32/status")
def esp32_status():
    """Get ESP32-CAM status."""
    if controller:
        status = controller.get_status()
        return jsonify(status or {"error": "Cannot reach ESP32-CAM"})
    return jsonify({"error": "Controller not initialized"})


# ==================== KEYBOARD CONTROL ====================

def keyboard_control():
    """Listen for keyboard input for manual control."""
    global autonomous_mode, running

    print("\n[Keyboard] Controls:")
    print("  W / Up    - Forward")
    print("  S / Down  - Backward")
    print("  A / Left  - Turn Left")
    print("  D / Right - Turn Right")
    print("  Space     - Stop")
    print("  M         - Toggle Autonomous Mode")
    print("  Q         - Quit")
    print()

    try:
        import msvcrt  # Windows
        has_getch = True
    except ImportError:
        try:
            import tty
            import termios
            has_getch = True
        except ImportError:
            has_getch = False

    if not has_getch:
        print("[Keyboard] Keyboard control not available on this platform")
        return

    # Map keys to actions
    key_map = {
        "w": "forward",
        "arrowup": "forward",
        "s": "backward",
        "arrowdown": "backward",
        "a": "left",
        "arrowleft": "left",
        "d": "right",
        "arrowright": "right",
    }

    while running:
        try:
            if os.name == "nt":
                if msvcrt.kbhit():
                    key = msvcrt.getch().decode().lower()
                    if key == "q":
                        break
                    elif key == "m":
                        autonomous_mode = not autonomous_mode
                        print(f"[Keyboard] Autonomous mode: {'ON' if autonomous_mode else 'OFF'}")
                    elif key in key_map:
                        autonomous_mode = False
                        controller.send_command(key_map[key])
                    elif key == " ":
                        controller.stop()
            else:
                import select
                if select.select([sys.stdin], [], [], 0.05)[0]:
                    key = sys.stdin.read(1).lower()
                    if key == "q":
                        break
                    elif key == "m":
                        autonomous_mode = not autonomous_mode
                        print(f"[Keyboard] Autonomous mode: {'ON' if autonomous_mode else 'OFF'}")
                    elif key in key_map:
                        autonomous_mode = False
                        controller.send_command(key_map[key])
                    elif key == "\x1b":  # Escape
                        # Read arrow key sequence
                        sys.stdin.read(2)  # [A
                        arrow = sys.stdin.read(1)
                        if arrow == "A":
                            autonomous_mode = False
                            controller.send_command("forward")
                        elif arrow == "B":
                            autonomous_mode = False
                            controller.send_command("backward")
                        elif arrow == "C":
                            autonomous_mode = False
                            controller.send_command("right")
                        elif arrow == "D":
                            autonomous_mode = False
                            controller.send_command("left")

        except KeyboardInterrupt:
            break

    print("[Keyboard] Exiting keyboard control")


# ==================== MAIN ====================

def main():
    global running

    parser = argparse.ArgumentParser(description="ESP32-CAM Autonomous Car Server")
    parser.add_argument("--ip", default=DEFAULT_ESP32_IP, help="ESP32-CAM IP address")
    parser.add_argument("--port", type=int, default=DEFAULT_SERVER_PORT, help="Web server port")
    parser.add_argument("--debug", action="store_true", help="Enable debug visualization")
    parser.add_argument("--auto", action="store_true", help="Start in autonomous mode")

    args = parser.parse_args()

    # Initialize system
    init_system(args.ip, debug=args.debug)

    if args.auto:
        global autonomous_mode
        autonomous_mode = True

    running = True

    # Start autonomous loop thread
    auto_thread = threading.Thread(target=autonomous_loop, daemon=True)
    auto_thread.start()

    # Start keyboard control thread
    kb_thread = threading.Thread(target=keyboard_control, daemon=True)
    kb_thread.start()

    print(f"\n[System] Web interface: http://localhost:{args.port}")
    print(f"[System] Video stream:  http://localhost:{args.port}/api/stream")
    print(f"[System] Debug stream:  http://localhost:{args.port}/api/debug")
    print(f"[System] Press Ctrl+C to stop\n")

    try:
        # Start Flask server
        app.run(
            host="0.0.0.0",
            port=args.port,
            debug=False,
            threaded=True
        )
    except KeyboardInterrupt:
        print("\n[System] Shutting down...")
    finally:
        running = False
        autonomous_mode = False
        if controller:
            controller.stop()
        if camera:
            camera.stop()
        print("[System] Goodbye!")


if __name__ == "__main__":
    main()
