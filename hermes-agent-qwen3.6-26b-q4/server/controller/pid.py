import time


class PIDController:
    """
    PID controller for smooth steering control.

    Used to convert vision-based steering targets into smooth
    motor commands that avoid oscillation.
    """

    def __init__(self, kp=1.0, ki=0.0, kd=0.5, output_min=-1.0, output_max=1.0):
        self.kp = kp
        self.ki = ki
        self.kd = kd

        self.output_min = output_min
        self.output_max = output_max

        self.integral = 0.0
        self.prev_error = 0.0
        self.prev_time = time.time()

        # Integral limits to prevent windup
        self.integral_max = 1.0

    def update(self, setpoint, measured_value):
        """
        Update PID controller.

        Args:
            setpoint: Target value (e.g., 0.0 for center lane)
            measured_value: Current measurement (e.g., lane offset)

        Returns:
            float: Control output (clipped to output_min/output_max)
        """
        error = setpoint - measured_value
        now = time.time()
        dt = now - self.prev_time

        if dt < 0.001:  # Prevent division by zero
            dt = 0.01

        # Proportional term
        p_term = self.kp * error

        # Integral term with anti-windup
        self.integral += error * dt
        self.integral = max(-self.integral_max, min(self.integral_max, self.integral))
        i_term = self.ki * self.integral

        # Derivative term
        derivative = (error - self.prev_error) / dt
        d_term = self.kd * derivative

        # Calculate output
        output = p_term + i_term + d_term
        output = max(self.output_min, min(self.output_max, output))

        # Update state
        self.prev_error = error
        self.prev_time = now

        return output

    def reset(self):
        """Reset controller state."""
        self.integral = 0.0
        self.prev_error = 0.0
        self.prev_time = time.time()

    def set_gains(self, kp=None, ki=None, kd=None):
        """Update PID gains."""
        if kp is not None:
            self.kp = kp
        if ki is not None:
            self.ki = ki
        if kd is not None:
            self.kd = kd
