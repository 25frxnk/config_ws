import numpy as np


class PIDController:
    def __init__(self, kp, ki, kd, windup_guard=20, output_min=-100, output_max=100):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.windup_guard = windup_guard
        self.output_min = output_min
        self.output_max = output_max
        
        self.prev_error = 0
        self.integral = 0

        self.clamping = True

        
    def compute(self, error):
        
        if self.clamping:
            self.integral += error
        
        if abs(error)<0.01:
            self.integral = 0
        # windup prevention
        self.integral = max(min(self.integral, self.windup_guard), -self.windup_guard)
        
        derivative = error - self.prev_error
        
        raw_control_output = self.kp * error + self.ki * self.integral + self.kd * derivative
        
        control_output = max(min(raw_control_output, self.output_max), self.output_min)

        sign_check = self.have_same_sign(error,raw_control_output)

        if raw_control_output == control_output:
            not_equal_check = False
        else:
            not_equal_check = True

        if sign_check and not_equal_check:
            self.clamping = True

        self.prev_error = error
        return control_output

    def have_same_sign(self, a, b):
        return (a >= 0 and b >= 0) or (a < 0 and b < 0)

class Motor:
    def __init__(self, num = 1, initial_velocity=0.0, time_constant=0.5):
        self.num = num
        
        self.current_velocity = np.full(num,initial_velocity)
        self.setpoint_velocity = np.full(num,0)

        self.current_position = np.full(num)
        self.time_constant = time_constant

    def update_velocity(self, dt=0.1):
        # Simple first-order lag 
        prev_velocity = self.current_velocity
        self.current_velocity += (self.setpoint_velocity - self.current_velocity) * dt / self.time_constant
        self.current_position += ((self.current_velocity+prev_velocity)/2 * dt)

    def set_velocity(self, velocity):
        self.setpoint_velocity = velocity

    def get_current_velocity(self):
        return self.current_velocity
    
    def get_current_position(self):
        return self.current_position
