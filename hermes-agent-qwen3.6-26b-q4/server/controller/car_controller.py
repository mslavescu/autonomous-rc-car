import requests
import time
import threading
from .pid import PIDController


class CarController:
    """
    Sends driving commands to the ESP32-CAM car.

    Features:
    - PID-smoothed steering commands
    - Command rate limiting
    - Connection health monitoring
    - Emergency stop capability
    """

    def __init__(self, esp32_ip, port=80):
        self.esp32_ip = esp32_ip
        self.base_url = f"http://{esp32_ip}:{port}"
        self.drive_url = f"{self.base_url}/drive"
        self.status_url = f"{self.base_url}/status"
        self.ping_url = f"{self.base_url}/ping"

        # PID controller for steering smoothing
        self.steering_pid = PIDController(kp=1.5, ki=0.05, kd=0.8)

        # State
        self.current_action = "stop"
        self.current_speed = 0
        self.connected = False
        self.last_command_time = 0
        self.min_command_interval = 0.05  # 50ms between commands (20Hz)

        # Command history for debugging
        self.command_history = []
        self.max_history = 100

    def send_command(self, action, speed=200):
        """
        Send a driving command to the ESP32-CAM.

        Args:
            action: 'forward' | 'backward' | 'left' | 'right' | 'stop'
            speed: 0-255 (PWM duty cycle)
        """
        now = time.time()
        if now - self.last_command_time < self.min_command_interval:
            return False

        # Same as current command - skip
        if action == self.current_action and abs(speed - self.current_speed) < 10:
            return False

        try:
            response = requests.post(
                self.drive_url,
                json={"action": action, "speed": speed},
                timeout=1
            )

            if response.status_code == 200:
                self.current_action = action
                self.current_speed = speed
                self.last_command_time = now
                self.connected = True

                # Log command
                self.command_history.append({
                    "time": now,
                    "action": action,
                    "speed": speed,
                })
                if len(self.command_history) > self.max_history:
                    self.command_history = self.command_history[-self.max_history:]

                return True
            else:
                self.connected = False
                return False

        except requests.exceptions.ConnectionError:
            self.connected = False
            print(f"[Controller] Connection lost to {self.esp32_ip}")
            return False
        except Exception as e:
            print(f"[Controller] Error sending command: {e}")
            return False

    def send_steering(self, steering_value, base_speed=200):
        """
        Send steering command with PID smoothing.

        Args:
            steering_value: -1.0 (full left) to 1.0 (full right)
            base_speed: Base forward speed
        """
        # Apply PID smoothing
        smoothed = self.steering_pid.update(0.0, steering_value)

        # Convert steering to action
        if abs(smoothed) < 0.05:
            action = "forward"
            speed = base_speed
        elif smoothed < -0.15:
            action = "left"
            speed = int(base_speed * 0.9)
        elif smoothed > 0.15:
            action = "right"
            speed = int(base_speed * 0.9)
        else:
            action = "forward"
            speed = base_speed

        return self.send_command(action, speed)

    def stop(self):
        """Emergency stop."""
        self.steering_pid.reset()
        self.send_command("stop", 0)
        print("[Controller] Emergency stop sent")

    def check_connection(self):
        """Check if ESP32-CAM is reachable."""
        try:
            response = requests.get(self.ping_url, timeout=2)
            self.connected = response.status_code == 200
            return self.connected
        except:
            self.connected = False
            return False

    def get_status(self):
        """Get car status from ESP32-CAM."""
        try:
            response = requests.get(self.status_url, timeout=2)
            if response.status_code == 200:
                return response.json()
        except:
            pass
        return None

    def get_command_stats(self):
        """Get command statistics."""
        if not self.command_history:
            return {"commands_per_sec": 0, "total_commands": 0}

        recent = [c for c in self.command_history
                  if time.time() - c["time"] < 1.0]

        return {
            "commands_per_sec": len(recent),
            "total_commands": len(self.command_history),
            "current_action": self.current_action,
            "current_speed": self.current_speed,
            "connected": self.connected,
        }
