import cv2
import numpy as np
import threading
import time
from io import BytesIO
from PIL import Image
import requests


class ESP32Camera:
    """Receives video frames from ESP32-CAM via HTTP."""

    def __init__(self, esp32_ip, snapshot_port=80):
        self.esp32_ip = esp32_ip
        self.base_url = f"http://{esp32_ip}:{snapshot_port}"
        self.snapshot_url = f"{self.base_url}/snapshot"
        self.stream_url = f"{self.base_url}/stream"

        self.latest_frame = None
        self.lock = threading.Lock()
        self.running = False
        self._thread = None

        self.fps = 0
        self.frame_count = 0
        self.last_fps_time = time.time()

    def start(self):
        """Start background frame capture thread."""
        self.running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        print(f"[Camera] Started capturing from {self.esp32_ip}")

    def stop(self):
        """Stop frame capture."""
        self.running = False
        if self._thread:
            self._thread.join(timeout=3)
        print("[Camera] Stopped")

    def _capture_loop(self):
        """Continuously fetch frames from ESP32-CAM."""
        session = requests.Session()
        session.headers.update({"Connection": "keep-alive"})

        while self.running:
            try:
                response = session.get(self.snapshot_url, timeout=2)
                if response.status_code == 200:
                    nparr = np.frombuffer(response.content, np.uint8)
                    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                    if frame is not None:
                        with self.lock:
                            self.latest_frame = frame

                        self.frame_count += 1
                        now = time.time()
                        elapsed = now - self.last_fps_time
                        if elapsed >= 1.0:
                            self.fps = self.frame_count / elapsed
                            self.frame_count = 0
                            self.last_fps_time = now

                # Control frame rate - ESP32-CAM QVGA can do ~15fps
                time.sleep(0.06)  # ~16fps target

            except requests.exceptions.ConnectionError:
                print(f"[Camera] Connection lost to {self.esp32_ip}")
                time.sleep(1)
            except Exception as e:
                print(f"[Camera] Error: {e}")
                time.sleep(0.5)

    def get_frame(self):
        """Get the latest captured frame."""
        with self.lock:
            return self.latest_frame.copy() if self.latest_frame is not None else None

    def get_status(self):
        """Get camera status info."""
        return {
            "ip": self.esp32_ip,
            "fps": round(self.fps, 1),
            "running": self.running,
        }
