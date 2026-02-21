"""
TM_controller.py
Traffic Manager control logic reproduction (using actual dt)

Reproduces CARLA Traffic Manager's MotionPlanStage, PIDController, Constants in Python
Reference: /home/hj/carla/LibCarla/source/carla/trafficmanager/

Note: TM uses fixed dt=0.05, but this version uses actual simulation tick interval
"""

import math
import numpy as np
from scipy.interpolate import CubicSpline
import carla


# ==============================================================================
# TMConstants: Traffic Manager Constants.h reproduction
# ==============================================================================
class TMConstants:
    """Reproduction of Traffic Manager's Constants.h"""

    # PID limits (Constants.h:149-160)
    MAX_THROTTLE = 0.85
    MAX_BRAKE = 0.7
    MAX_STEERING = 0.8
    MAX_STEERING_DIFF = 0.15  # Max steering change per frame

    # PID Gains (Constants.h:156-159)
    LONGITUDINAL_URBAN = [12.0, 0.05, 0.02]      # K_P, K_I, K_D
    LONGITUDINAL_HIGHWAY = [20.0, 0.05, 0.01]
    LATERAL_URBAN = [4.0, 0.02, 0.08]
    LATERAL_HIGHWAY = [2.0, 0.02, 0.04]

    # Waypoint selection (Constants.h:56-63)
    TARGET_WAYPOINT_TIME_HORIZON = 0.3  # 0.3 seconds ahead
    MIN_TARGET_WAYPOINT_DISTANCE = 3.0  # Minimum 3m

    # Speed threshold (Constants.h:40-44)
    HIGHWAY_SPEED = 60.0 / 3.6  # 16.67 m/s (60 km/h)

    # Motion plan physics (Constants.h:118-137)
    FRICTION = 0.2
    GRAVITY = 9.81
    PI = 3.1415927


# ==============================================================================
# StateEntry: PID state storage structure
# ==============================================================================
class StateEntry:
    """Reproduction of TM's StateEntry structure (DataStructures.h)"""

    def __init__(self, timestamp=0.0, angular_deviation=0.0, velocity_deviation=0.0, steer=0.0):
        self.timestamp = timestamp
        self.angular_deviation = angular_deviation
        self.velocity_deviation = velocity_deviation
        self.steer = steer


# ==============================================================================
# TMPID: Traffic Manager PID calculation logic
# ==============================================================================
class TMPID:
    """
    Reproduction of Traffic Manager's PIDController.h RunStep function
    Uses actual dt as parameter
    """

    @staticmethod
    def run_step(present_state: StateEntry, previous_state: StateEntry,
                 longitudinal_params: list, lateral_params: list, dt: float):
        """
        Reproduction of TM's PID::RunStep (PIDController.h:27-59)
        Uses actual simulation dt

        Args:
            present_state: Current state
            previous_state: Previous state
            longitudinal_params: [K_P, K_I, K_D] for longitudinal control
            lateral_params: [K_P, K_I, K_D] for lateral control
            dt: float - Actual simulation tick interval (seconds)

        Returns:
            tuple: (throttle, brake, steer)
        """
        inv_dt = 1.0 / dt if dt > 1e-6 else 0.0

        # Longitudinal PID calculation (PIDController.h:32-47)
        expr_v = (
            longitudinal_params[0] * present_state.velocity_deviation +
            longitudinal_params[1] * (present_state.velocity_deviation + previous_state.velocity_deviation) * dt +
            longitudinal_params[2] * (present_state.velocity_deviation - previous_state.velocity_deviation) * inv_dt
        )

        if expr_v > 0.0:
            throttle = min(expr_v, TMConstants.MAX_THROTTLE)
            brake = 0.0
        else:
            throttle = 0.0
            brake = min(abs(expr_v), TMConstants.MAX_BRAKE)

        # Lateral PID calculation (PIDController.h:49-56)
        steer = (
            lateral_params[0] * present_state.angular_deviation +
            lateral_params[1] * (present_state.angular_deviation + previous_state.angular_deviation) * dt +
            lateral_params[2] * (present_state.angular_deviation - previous_state.angular_deviation) * inv_dt
        )

        # Steering rate limit (PIDController.h:55)
        steer = max(previous_state.steer - TMConstants.MAX_STEERING_DIFF,
                    min(steer, previous_state.steer + TMConstants.MAX_STEERING_DIFF))
        # Steering absolute limit (PIDController.h:56)
        steer = max(-TMConstants.MAX_STEERING, min(steer, TMConstants.MAX_STEERING))

        return throttle, brake, steer


# ==============================================================================
# TMController: Traffic Manager MotionPlanStage control logic
# ==============================================================================
class TMController:
    """
    Reproduction of Traffic Manager's MotionPlanStage control logic
    Reference: MotionPlanStage.cpp, LocalizationUtils.cpp
    """

    def __init__(self, vehicle, dt):
        """
        Args:
            vehicle: carla.Vehicle - Vehicle to control
            dt: float - Simulation tick interval (seconds)
        """
        self.vehicle = vehicle
        self.dt = dt
        self.previous_state = StateEntry()

    def _get_vehicle_speed(self):
        """Get current speed (m/s)"""
        vel = self.vehicle.get_velocity()
        return math.sqrt(vel.x**2 + vel.y**2 + vel.z**2)

    def _get_vehicle_heading(self):
        """
        Get current heading vector (normalized)
        Returns: (x, y) normalized tuple
        """
        transform = self.vehicle.get_transform()
        fwd = transform.get_forward_vector()
        length = math.sqrt(fwd.x**2 + fwd.y**2)
        if length < 1e-6:
            return (1.0, 0.0)
        return (fwd.x / length, fwd.y / length)

    def _deviation_dot_product(self, vehicle_loc, heading, target_loc):
        """
        Reproduction of TM's DeviationDotProduct (LocalizationUtils.cpp:25-36)

        Args:
            vehicle_loc: carla.Location - Vehicle position
            heading: (x, y) tuple - Normalized heading vector
            target_loc: carla.Location - Target position

        Returns:
            float: 0.0 ~ 1.0 (clamped dot product)
        """
        dx = target_loc.x - vehicle_loc.x
        dy = target_loc.y - vehicle_loc.y
        length = math.sqrt(dx*dx + dy*dy)

        if length < 1e-6:
            return 1.0

        next_vec = (dx / length, dy / length)
        dot = heading[0] * next_vec[0] + heading[1] * next_vec[1]
        return max(0.0, min(dot, 1.0))

    def _deviation_cross_product(self, vehicle_loc, heading, target_loc):
        """
        Reproduction of TM's DeviationCrossProduct (LocalizationUtils.cpp:16-23)

        Args:
            vehicle_loc: carla.Location - Vehicle position
            heading: (x, y) tuple - Normalized heading vector
            target_loc: carla.Location - Target position

        Returns:
            float: Cross product z component (determines left/right direction)
        """
        dx = target_loc.x - vehicle_loc.x
        dy = target_loc.y - vehicle_loc.y
        length = math.sqrt(dx*dx + dy*dy)

        if length < 1e-6:
            return 0.0

        next_vec = (dx / length, dy / length)
        cross_z = heading[0] * next_vec[1] - heading[1] * next_vec[0]
        return cross_z

    def run_step(self, target_location, target_speed_mps, elapsed_time=0.0):
        """
        Reproduction of TM's MotionPlanStage::Update control logic (MotionPlanStage.cpp:63-268)

        Args:
            target_location: carla.Location - Target waypoint position
            target_speed_mps: float - Target speed (m/s)
            elapsed_time: float - Current simulation time

        Returns:
            carla.VehicleControl
        """
        vehicle_loc = self.vehicle.get_transform().location
        vehicle_speed = self._get_vehicle_speed()
        heading = self._get_vehicle_heading()

        # Calculate angular deviation (MotionPlanStage.cpp:168-174)
        dot_product = self._deviation_dot_product(vehicle_loc, heading, target_location)
        cross_product = self._deviation_cross_product(vehicle_loc, heading, target_location)

        # Normalize with acos / PI -> -1.0 ~ 1.0 range
        angular_deviation = math.acos(dot_product) / TMConstants.PI
        if cross_product < 0.0:
            angular_deviation *= -1.0

        # Calculate velocity deviation (MotionPlanStage.cpp:175)
        # TM method: (target - current) / target (normalized)
        if target_speed_mps > 0.01:
            velocity_deviation = (target_speed_mps - vehicle_speed) / target_speed_mps
        else:
            velocity_deviation = 0.0

        # Create current state
        current_state = StateEntry(
            timestamp=elapsed_time,
            angular_deviation=angular_deviation,
            velocity_deviation=velocity_deviation,
            steer=0.0
        )

        # Select PID gains based on speed (MotionPlanStage.cpp:187-195)
        if vehicle_speed > TMConstants.HIGHWAY_SPEED:
            longitudinal_params = TMConstants.LONGITUDINAL_HIGHWAY
            lateral_params = TMConstants.LATERAL_HIGHWAY
        else:
            longitudinal_params = TMConstants.LONGITUDINAL_URBAN
            lateral_params = TMConstants.LATERAL_URBAN

        # Execute PID (using actual dt)
        throttle, brake, steer = TMPID.run_step(
            current_state, self.previous_state,
            longitudinal_params, lateral_params,
            self.dt
        )

        # Update state
        current_state.steer = steer
        self.previous_state = current_state

        # Create VehicleControl
        control = carla.VehicleControl()
        control.throttle = throttle
        control.brake = brake
        control.steer = steer
        control.hand_brake = False
        control.manual_gear_shift = False

        return control


# ==============================================================================
# TMSurrogateAgent: Traffic Manager style SurrogateAgent
# ==============================================================================
class TMSurrogateAgent:
    """
    SurrogateAgent that mimics Traffic Manager behavior

    Usage:
        from TM_controller import TMSurrogateAgent
        agent = TMSurrogateAgent(vehicle, waypoints, dt=0.01, wp_dt=0.1)
        control = agent.get_action(tick_count, elapsed_time)
    """

    def __init__(self, vehicle, waypoints, dt, wp_dt=0.5, interp_dt=0.05, extend_duration=3.0):
        """
        Args:
            vehicle: carla.Vehicle - Vehicle to control
            waypoints: list[carla.Location] - Waypoint list to follow
            dt: float - Simulation tick interval (seconds)
            wp_dt: float - Original waypoint time interval (seconds)
            interp_dt: float - Interpolated waypoint time interval (seconds), smaller = more precise
            extend_duration: float - Path extension duration at the end (seconds)
        """
        self.vehicle = vehicle
        self.dt = dt
        self.interp_dt = interp_dt

        # Spline interpolation + path extension
        self.waypoints, self.speeds = self._interpolate_and_extend(
            waypoints, wp_dt, interp_dt, extend_duration
        )

        # TM controller (pass actual dt)
        self.controller = TMController(vehicle, dt)

    def _interpolate_and_extend(self, original_waypoints, wp_dt, interp_dt, extend_duration):
        """
        Refine path with spline interpolation + extend end portion

        Args:
            original_waypoints: list[carla.Location] - Original waypoint list
            wp_dt: float - Original waypoint time interval (seconds)
            interp_dt: float - Interpolated waypoint time interval (seconds)
            extend_duration: float - Path extension duration (seconds)

        Returns:
            tuple: (interpolated_waypoints, speeds)
                - interpolated_waypoints: list[carla.Location]
                - speeds: list[float] - Speed at each waypoint (m/s)
        """
        if len(original_waypoints) < 3:
            # Cannot interpolate, return original
            speeds = [0.0] * len(original_waypoints)
            return original_waypoints, speeds

        # Convert original waypoints to numpy arrays
        n_original = len(original_waypoints)
        x = np.array([wp.x for wp in original_waypoints])
        y = np.array([wp.y for wp in original_waypoints])
        z = np.array([wp.z for wp in original_waypoints])

        # Original time array
        t_original = np.arange(n_original) * wp_dt

        # Cubic Spline interpolation
        cs_x = CubicSpline(t_original, x)
        cs_y = CubicSpline(t_original, y)
        cs_z = CubicSpline(t_original, z)

        # Interpolated time array (original range)
        t_interp = np.arange(0, t_original[-1], interp_dt)

        # Interpolated coordinates
        x_interp = cs_x(t_interp)
        y_interp = cs_y(t_interp)
        z_interp = cs_z(t_interp)

        # Path extension: calculate heading from last two points
        last_x, last_y, last_z = x_interp[-1], y_interp[-1], z_interp[-1]
        prev_x, prev_y = x_interp[-2], y_interp[-2]

        # Heading vector (normalized)
        dx = last_x - prev_x
        dy = last_y - prev_y
        length = math.sqrt(dx*dx + dy*dy)
        if length > 1e-6:
            heading_x = dx / length
            heading_y = dy / length
        else:
            heading_x, heading_y = 1.0, 0.0

        # Number of extension points
        n_extend = int(extend_duration / interp_dt)

        # Estimate last speed (maintain last segment speed)
        last_speed = length / interp_dt

        # Generate extension waypoints
        extend_x = [last_x + heading_x * last_speed * interp_dt * (i + 1) for i in range(n_extend)]
        extend_y = [last_y + heading_y * last_speed * interp_dt * (i + 1) for i in range(n_extend)]
        extend_z = [last_z] * n_extend  # Keep z constant

        # Combine all coordinate arrays
        all_x = np.concatenate([x_interp, extend_x])
        all_y = np.concatenate([y_interp, extend_y])
        all_z = np.concatenate([z_interp, extend_z])

        # Convert to carla.Location list
        interpolated_waypoints = [
            carla.Location(x=float(all_x[i]), y=float(all_y[i]), z=float(all_z[i]))
            for i in range(len(all_x))
        ]

        # Calculate speed for each segment (distance between adjacent points / interp_dt)
        speeds = []
        for i in range(len(interpolated_waypoints) - 1):
            dist = math.sqrt(
                (all_x[i+1] - all_x[i])**2 +
                (all_y[i+1] - all_y[i])**2
            )
            speeds.append(dist / interp_dt)
        # Last point maintains previous speed
        speeds.append(speeds[-1] if speeds else 0.0)

        return interpolated_waypoints, speeds

    def _get_vehicle_speed(self):
        """Get current speed (m/s)"""
        vel = self.vehicle.get_velocity()
        return math.sqrt(vel.x**2 + vel.y**2 + vel.z**2)

    def _find_target_waypoint_by_distance(self, current_location, target_distance):
        """
        TM's GetTargetWaypoint method (LocalizationUtils.cpp:59-94)
        Find target waypoint + speed by distance (coupled)

        Args:
            current_location: carla.Location - Current vehicle position
            target_distance: float - Target distance (m)

        Returns:
            tuple: (waypoint, speed) - Target position and corresponding speed (m/s)
        """
        target_distance_sq = target_distance ** 2

        # Search from waypoints[0], return first waypoint at or beyond target_distance
        for i, wp in enumerate(self.waypoints):
            dist_sq = (wp.x - current_location.x)**2 + (wp.y - current_location.y)**2
            if dist_sq >= target_distance_sq:
                return wp, self.speeds[i]

        # If none found, return last waypoint
        last_idx = len(self.waypoints) - 1
        return self.waypoints[last_idx], self.speeds[last_idx]

    def get_action(self, tick_count: int, elapsed_time: float = 0.0):
        """
        Generate TM-style control command

        Args:
            tick_count: int - Current tick count (unused, kept for compatibility)
            elapsed_time: float - Current simulation elapsed time (seconds)

        Returns:
            carla.VehicleControl
        """
        vehicle_speed = self._get_vehicle_speed()
        current_location = self.vehicle.get_transform().location

        # TM method: speed-dependent look-ahead distance (MotionPlanStage.cpp:158-159)
        look_ahead_distance = max(
            vehicle_speed * TMConstants.TARGET_WAYPOINT_TIME_HORIZON,
            TMConstants.MIN_TARGET_WAYPOINT_DISTANCE
        )

        # Find target waypoint + speed (coupled)
        target_wp, target_speed_mps = self._find_target_waypoint_by_distance(
            current_location, look_ahead_distance
        )

        # Generate control command via TM controller
        control = self.controller.run_step(target_wp, target_speed_mps, elapsed_time)

        return control
