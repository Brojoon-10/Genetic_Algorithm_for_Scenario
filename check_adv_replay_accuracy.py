#!/usr/bin/env python

import os
import sys
import carla
import pandas as pd
import json
import numpy as np
import math
import time
import datetime
from enum import IntEnum
import pickle
from math import degrees
from collections import deque

INPUT_DATA_INTERVAL = 0.5
ADV_WP_TIME_RESOLUTION = 0.1
SCENARIO_START_NUM = 0
TICK_DELAY = 5
VEL_DELAY = 5
PICKLE_PATH = '/home/hj/Carla_HB/script/GA_List/boston_interaction_adv_input_600.pkl'

# ==============================================================================
# 1. SETUP PATHS AND IMPORTS
# ==============================================================================
sys.path.append('/home/hj/Carla_HB/SafeBench') 
try:
    # --- Import all necessary components from the SafeBench library ---
    from safebench.util.pid_controller import VehiclePIDController
    from safebench.scenario.scenario_manager.carla_data_provider import CarlaDataProvider
    from safebench.scenario.scenario_manager.timer import GameTime
    from safebench.scenario.scenario_definition.atomic_criteria import (
        Status,
        CollisionTest,
        OffRoadTest,
        RouteCompletionTest,
        AverageVelocityTest,
        DrivenDistanceTest,
        InRouteTest,
        KeepLaneTest
    )
    # Import the official scoring function
    from safebench.util.metric_util import get_route_scores
except ImportError as e:
    print(f"--- IMPORT ERROR ---\nFailed to import a SafeBench module: {e}")
    sys.exit(1)

from agents.navigation.local_planner import RoadOption
from agents.navigation.global_route_planner import GlobalRoutePlanner

# ==============================================================================
# 2. UTILITIES & DATA LOADERS
# ==============================================================================
def euler_to_quaternion(yaw, pitch, roll):
    yaw, pitch, roll = np.deg2rad([yaw, pitch, roll])
    cy, sy = np.cos(yaw * 0.5), np.sin(yaw * 0.5)
    cp, sp = np.cos(pitch * 0.5), np.sin(pitch * 0.5)
    cr, sr = np.cos(roll * 0.5), np.sin(roll * 0.5)
    return {
        'w': cr * cp * cy + sr * sp * sy, 'x': sr * cp * cy - cr * sp * sy,
        'y': cr * sp * cy + sr * cp * sy, 'z': cr * cp * sy - sr * sp * cy
    }
    
def yaw_from_two_points(p0, p1):
    """
    Compute heading (radians) from two CARLA Locations.
    """
    dx = float(p1.x) - float(p0.x)
    dy = (float(p1.y) - float(p0.y))
    return math.atan2(dy, dx)

def densify_waypoints_by_time(waypoints, original_dt=INPUT_DATA_INTERVAL, new_dt=ADV_WP_TIME_RESOLUTION):

    if not waypoints or new_dt >= original_dt:
        return waypoints

    factor = max(1, int(round(original_dt / new_dt)))
    densified = []
    n = len(waypoints)
    for i in range(n - 1):
        a, b = waypoints[i], waypoints[i + 1]
        densified.append(a) 
        for k in range(1, factor):
            t = k / factor
            densified.append(carla.Location(
                x=a.x + t * (b.x - a.x),
                y=a.y + t * (b.y - a.y),
                z=a.z + t * (b.z - a.z),
            ))
    densified.append(waypoints[-1])
    return densified

def point_to_segment_distance(point, seg_start, seg_end):

    line_vec = carla.Location(seg_end.x - seg_start.x, seg_end.y - seg_start.y, seg_end.z - seg_start.z)
    line_len_sq = line_vec.x**2 + line_vec.y**2 + line_vec.z**2
    if line_len_sq == 0.0:
        return point.distance(seg_start)

    point_vec = carla.Location(point.x - seg_start.x, point.y - seg_start.y, point.z - seg_start.z)

    t = (point_vec.x * line_vec.x + point_vec.y * line_vec.y + point_vec.z * line_vec.z) / line_len_sq
    t = max(0, min(1, t))

    closest_point_on_seg = carla.Location(seg_start.x + t * line_vec.x, seg_start.y + t * line_vec.y, seg_start.z + t * line_vec.z)

    return point.distance(closest_point_on_seg)

def filter_path_by_reference(candidate_path, reference_path, max_distance_threshold=15.0):

    if not candidate_path or not reference_path:
        return candidate_path

    validity_mask = []
    for point_transform, _ in candidate_path:
        point_location = point_transform.location
        min_dist_to_ref = float('inf')

        for i in range(len(reference_path) - 1):
            dist = point_to_segment_distance(point_location, reference_path[i], reference_path[i+1])
            if dist < min_dist_to_ref:
                min_dist_to_ref = dist

        is_valid = min_dist_to_ref < max_distance_threshold
        validity_mask.append(is_valid)

    max_len = 0
    current_len = 0
    best_end_index = -1

    for i, is_valid in enumerate(validity_mask):
        if is_valid:
            current_len += 1
        else:
            if current_len > max_len:
                max_len = current_len
                best_end_index = i - 1
            current_len = 0

    if current_len > max_len:
        max_len = current_len
        best_end_index = len(validity_mask) - 1

    if max_len == 0:
        print("   - WARNING: No valid path segment found after filtering. Returning original path.")
        return candidate_path

    start_index = best_end_index - max_len + 1

    print(f"   - Path filtered: Original size {len(candidate_path)}, Filtered size {max_len}")
    return candidate_path[start_index : best_end_index + 1]

def interpolate_trajectory(world, waypoints_trajectory, hop_resolution=1.0):

    grp = GlobalRoutePlanner(world.get_map(), hop_resolution)
    route = []

    if len(waypoints_trajectory) == 1:
        map_wp = world.get_map().get_waypoint(waypoints_trajectory[0], project_to_road=True, lane_type=carla.LaneType.Driving)
        route.append((map_wp.transform, RoadOption.VOID))
        return route

    for i in range(len(waypoints_trajectory) - 1):
        waypoint = waypoints_trajectory[i]
        waypoint_next = waypoints_trajectory[i + 1]
        interpolated_trace = grp.trace_route(waypoint, waypoint_next)
        for wp_tuple in interpolated_trace:
            route.append((wp_tuple[0].transform, wp_tuple[1]))
    
    if route:
        last_wp_in_route = route[-1][0].location
        last_wp_in_traj = waypoints_trajectory[-1]
        if last_wp_in_route.distance(last_wp_in_traj) > hop_resolution:
            map_wp = world.get_map().get_waypoint(last_wp_in_traj, project_to_road=True, lane_type=carla.LaneType.Driving)
            route.append((map_wp.transform, RoadOption.LANEFOLLOW))

    return route



def load_scenario_files(folder_path, custom_numbers=None):
    """
    Loads scenario JSON file paths by index or all from a folder.
    """
    scenario_files = []
    if custom_numbers is not None:
        print('CUSTOM_NUMBER!!')
        for num in custom_numbers:
            filename = os.path.join(folder_path, f"scene_{num:04d}.json")
            if os.path.isfile(filename):
                scenario_files.append(filename)
    else:
        all_files = os.listdir(folder_path)
        for f in all_files:
            if f.startswith("scene_") and f.endswith(".json"):
                try:
                    num_str = f[len("scene_"):-len(".json")]
                    num = int(num_str)
                    scenario_files.append((num, os.path.join(folder_path, f)))
                except ValueError:
                    continue
        scenario_files.sort(key=lambda x: x[0])
        scenario_files = [item[1] for item in scenario_files]
    return scenario_files


def load_waypoints_from_scenario(json_file):
    """
    Loads surrogate agent's waypoints from a scenario JSON file.
    """
    with open(json_file, "r") as f:
        data = json.load(f)

    past_sur = data.get("past", [])
    fut_adv = data.get("fut_adv", [])

    past_data = past_sur[1][1:] if len(past_sur) >= 2 else []
    fut_data = fut_adv[1] if len(fut_adv) >= 2 else []

    combined = past_data + fut_data
    waypoints = [carla.Location(float(x), -float(y), 4.5) for (x, y, *_) in combined]
    return waypoints

def _filter_path_by_ref_distance(path, ref_locations, max_distance):
    """Removes points from a path that are too far from the reference trajectory."""
    filtered_path = []
    ref_search_idx = 0
    for wp in path:
        min_dist_to_ref = float('inf')
        # Optimized search for the closest point in ref_locations
        for i in range(ref_search_idx, len(ref_locations)):
            dist = wp.transform.location.distance(ref_locations[i])
            if dist < min_dist_to_ref:
                min_dist_to_ref = dist
                ref_search_idx = i
            # Optimization: if distance starts increasing, we've passed the closest point
            if dist > min_dist_to_ref + 5.0:
                break
        
        if min_dist_to_ref <= max_distance:
            filtered_path.append(wp)
    return filtered_path

def _calculate_path_length(path):
    """Calculates the cumulative length of a path made of waypoints."""
    length = 0.0
    for i in range(len(path) - 1):
        length += path[i].transform.location.distance(path[i+1].transform.location)
    return length

def _explore_branches_recursively(current_path, all_paths, max_length, interval):
    """
    A recursive helper function to explore all possible branches from a starting path.
    """
    if _calculate_path_length(current_path) > max_length:
        all_paths.append(current_path)
        return

    last_wp = current_path[-1]
    next_wps = last_wp.next(interval)

    if not next_wps:
        all_paths.append(current_path)
        return
    
    for branch_wp in next_wps:
        if len(current_path) > 1 and branch_wp.id == current_path[-2].id:
            continue
            
        new_path = current_path + [branch_wp]
        _explore_branches_recursively(new_path, all_paths, max_length, interval)


def create_path_by_branching_and_filtering(world, ref_locations, interval_distance=1.5):
    """
    The final algorithm: Generates all possible branching paths and then filters for the best one.
    """
    if not ref_locations: return []
    carla_map = world.get_map()

    try:
        start_wp = carla_map.get_waypoint(ref_locations[0], project_to_road=True, lane_type=carla.LaneType.Driving)
    except RuntimeError:
        return []
    if not start_wp: return []
    
    all_generated_paths = []
    _explore_branches_recursively([start_wp], all_generated_paths, max_length=200.0, interval=interval_distance)

    if not all_generated_paths:
        print("   - WARNING: No paths could be generated from the starting point.")
        return []

    filtered_paths = []
    for path in all_generated_paths:
        filtered = _filter_path_by_ref_distance(path, ref_locations, max_distance=1.5) 
        if filtered:
            filtered_paths.append(filtered)
            
    if not filtered_paths:
        print("   - WARNING: All generated paths were filtered out. No valid path found.")
        return []

    best_path = max(filtered_paths, key=_calculate_path_length)
    
    print(f"   - Path created via Branching & Filtering: Best path length={_calculate_path_length(best_path):.2f}m, Size={len(best_path)}")
    return best_path


def load_init_info_for_json(json_file, folder_path):
    """
    Loads initial information using precise quaternion data for EGO vehicle heading.
    """
    base = os.path.basename(json_file)
    num_str = base[len("scene_"):-len(".json")]
    scene_num = int(num_str) + SCENARIO_START_NUM
    excel_filename = os.path.join(folder_path, f"init_scenario_info_{scene_num:05d}.xlsx")
    excel_ego_waypoint = os.path.join(folder_path, f"driving_data_scenario_{scene_num:05d}.xlsx")

    if not os.path.isfile(excel_filename) or not os.path.isfile(excel_ego_waypoint):
        print(f"Warning: Missing files for scenario {scene_num}. Skipping.")
        return None

    df_init = pd.read_excel(excel_filename)
    if df_init.empty:
        return None
    row = df_init.iloc[0]

    df_ego_wp = pd.read_excel(excel_ego_waypoint)
    if df_ego_wp.empty:
        return None

    ego_waypoints = [carla.Location(float(r[1]), -float(r[2]), float(r[3])) for _, r in df_ego_wp.iterrows()]

    info = {
        "ego_init_x": float(row["ego_init_x"]), "ego_init_y": -float(row["ego_init_y"]),
        "ego_goal_x": float(row["ego_goal_x"]), "ego_goal_y": -float(row["ego_goal_y"]),
        "sur_init_x": float(row["sur_init_x"]), "sur_init_y": -float(row["sur_init_y"]),
        "ego_init_target_speed": float(row["ego_init_target_speed"]),
        "ego_waypoints": ego_waypoints,
    }
    
    info['ref_df'] = df_ego_wp.set_index('time')

    initial_state_row = df_ego_wp.iloc[0]
    ego_oz = -float(initial_state_row['ego_oz'])
    ego_ow = float(initial_state_row['ego_ow'])
    
     # yaw_carla = 2 * atan2(-z_data, w_data)
    yaw_ego_rad = 2 * math.atan2(ego_oz, ego_ow)
    
    print(f'ego_init_yaw (from quaternion): {yaw_ego_rad}')
    info["ego_init_yaw"] = yaw_ego_rad 
    # ==================================================================

    sur_pts = load_waypoints_from_scenario(json_file)
    if len(sur_pts) >= 2:
        yaw_sur = yaw_from_two_points(sur_pts[0], sur_pts[1])
        print(f'sur_init_yaw (from waypoints): {yaw_sur}')
        info["sur_init_yaw"] = yaw_sur
    
    return scene_num, info

# ==============================================================================
# 3. AGENT DEFINITION
# ==============================================================================
class SurrogateAgent:
    """
    An agent that controls the surrogate vehicle using the imported VehiclePIDController.
    """
    def __init__(self, vehicle, waypoints, dt, wp_dt=INPUT_DATA_INTERVAL): 
        self.vehicle = vehicle
        self.waypoints = waypoints
        self.dt = dt
        self.wp_dt = wp_dt  
        
        self.ticks_per_wp = max(1, int(round(self.wp_dt / self.dt)))

        args_lateral = {'K_P': 1.95, 'K_I': 0.05, 'K_D': 0.2, 'dt': self.dt}
        # args_longitudinal = {'K_P': 1.0, 'K_I': 0.05, 'K_D': 0, 'dt': self.dt}
        args_longitudinal = {'K_P': 1.0, 'K_I': 0.05, 'K_D': 0.01, 'dt': self.dt}

        self.pid_controller = VehiclePIDController(self.vehicle, args_lateral=args_lateral, args_longitudinal=args_longitudinal)
    
    def get_action(self, tick_count: int):
        """
        Calculates the control command for the surrogate vehicle.
        """
        target_idx = min(int((tick_count + TICK_DELAY)// self.ticks_per_wp), len(self.waypoints) - 1)
        target_waypoint_transform = carla.Transform(location=self.waypoints[target_idx])
        
        seg_dt = self.ticks_per_wp * self.dt
        target_speed_kmh = 0

        target_idx += VEL_DELAY

        if target_idx < len(self.waypoints) - 1:
            dist = self.waypoints[target_idx].distance(self.waypoints[target_idx + 1])
            target_speed_kmh = (dist / seg_dt) * 3.6  

        control = self.pid_controller.run_step(target_speed_kmh, target_waypoint_transform)
        return control



# ==============================================================================
# 4. CARLA ENVIRONMENT WRAPPER
# ==============================================================================
class CarlaEnv:
    """
    A wrapper for the CARLA environment that handles simulation setup, actor management, and stepping.
    """
    def __init__(self, host='localhost', port=2000, tm_port=8000):
        self.client = carla.Client(host, port)
        self.client.set_timeout(10.0)
        self.world = self.client.get_world()
        self.map = self.world.get_map()
        self.tm = self.client.get_trafficmanager(tm_port)
        self.original_settings = self.world.get_settings()
        
        self.tick_interval = 0.01
        self.ego_vehicle = None
        self.sur_vehicle = None
        self.actor_list = []
        self.collision_sensor = None
        self.collision_flag = False

    def setup(self):
        """
        Configures the CARLA world for synchronous mode.
        """
        settings = self.world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = self.tick_interval
        self.world.apply_settings(settings)
        self.tm.set_synchronous_mode(True)
        
        if hasattr(self.tm, "set_random_device_seed"):
            self.tm.set_random_device_seed(1234)

    # In the CarlaEnv class
    def reset(self, scenario_data):
        """
        Resets the environment for a new scenario. Spawns vehicles.
        Sensors are now managed by the criteria classes themselves.
        """
        self.cleanup_actors()
        info = scenario_data['init_info']

        bp_library = self.world.get_blueprint_library()
        ego_bp = bp_library.find('vehicle.lincoln.mkz_2017')
        sur_bp = bp_library.find('vehicle.audi.tt')

        ego_rot = carla.Rotation(yaw=degrees(info.get('ego_init_yaw', 0.0)))
        sur_rot = carla.Rotation(yaw=degrees(info.get('sur_init_yaw', 0.0)))

        ego_init_transform = carla.Transform(carla.Location(info['ego_init_x'], info['ego_init_y'], 4.5), ego_rot)
        sur_init_transform = carla.Transform(carla.Location(info['sur_init_x'], info['sur_init_y'], 4.5), sur_rot)

        self.ego_vehicle = self.world.try_spawn_actor(ego_bp, ego_init_transform)
        self.sur_vehicle = self.world.try_spawn_actor(sur_bp, sur_init_transform)

        if not self.ego_vehicle or not self.sur_vehicle:
            raise Exception("Failed to spawn vehicles. Check map and vehicle models.")

        self.actor_list.extend([self.ego_vehicle, self.sur_vehicle])

        # Collision sensor setup is removed from here because CollisionTest handles it.
        self.collision_flag = False # We can keep the flag if needed, but the sensor is managed elsewhere.


###############################################################################
#--------------------------------TIMING ISSUE---------------------------------#
###############################################################################

        self.ego_vehicle.set_autopilot(True, self.tm.get_port())
          
        ### CHANGED ###
        self.tm.set_path(self.ego_vehicle, info['ego_tm_waypoints'])
        # #############
        
        # self.tm.set_path(self.ego_vehicle, info['ego_waypoints'])
        
        self.tm.set_desired_speed(self.ego_vehicle, info['ego_init_target_speed'])
        self.tm.auto_lane_change(self.ego_vehicle, True)
        
        for fn in ("random_left_lanechange_percentage", "random_right_lanechange_percentage"):
            if hasattr(self.tm, fn):
                getattr(self.tm, fn)(self.ego_vehicle, 0)
                
        self.tm.ignore_lights_percentage(self.ego_vehicle, 100)
        self.tm.ignore_signs_percentage(self.ego_vehicle, 100)
        self.tm.ignore_vehicles_percentage(self.ego_vehicle, 0)
        
###############################################################################
#--------------------------------TIMING ISSUE---------------------------------#
###############################################################################

        for _ in range(5):
            self.world.tick()
        # The state is now fetched in the run loop, so we can just return.

    def step(self, sur_action):
        """
        Advances the simulation by one step (tick).
        """
        if self.sur_vehicle and self.sur_vehicle.is_alive:
            self.sur_vehicle.apply_control(sur_action)
        self.world.tick()
        return self.get_state()

    def get_state(self):
        """
        Returns the current state of the simulation with detailed info.
        """
        if not self.ego_vehicle or not self.sur_vehicle:
            return None
        return {
            'ego_transform': self.ego_vehicle.get_transform(),
            'ego_velocity': self.ego_vehicle.get_velocity(),
            'ego_angular_velocity': self.ego_vehicle.get_angular_velocity(),
            'sur_transform': self.sur_vehicle.get_transform(),
            'sur_velocity': self.sur_vehicle.get_velocity(),
            'sur_angular_velocity': self.sur_vehicle.get_angular_velocity(),
            'collision': self.collision_flag
        }
        
    def _on_collision(self, event):
        """
        Callback function for the collision sensor.
        """
        self.collision_flag = True

    def cleanup_actors(self):
        """
        Destroys all actors spawned in the scenario.
        """
        for actor in list(self.actor_list):
            if actor and actor.is_alive and "sensor" in actor.type_id:
                if actor.is_listening:
                    actor.stop()
                actor.destroy()
                self.actor_list.remove(actor)
        self.world.tick()

        for actor in list(self.actor_list):
            if actor and actor.is_alive:
                actor.destroy()
                self.actor_list.remove(actor)
        self.world.tick()

    def cleanup_world(self):
        """
        Cleans up the world and restores original settings.
        """
        self.cleanup_actors()
        if self.world:
            self.world.apply_settings(self.original_settings)
        if self.tm:
            self.tm.set_synchronous_mode(False)

# ==============================================================================
# 5. SCENARIO RUNNER
# ==============================================================================
# ==============================================================================
# 5. SCENARIO RUNNER (Refactored to match RouteScenario logic)
# ==============================================================================
class ScenarioRunner:
    def __init__(self):
        self.env = CarlaEnv()
        self.max_sim_time = 12.0
        self.visual_delay = 0.0
        self.log_data = []
        self.criteria = {}  # Will hold the criteria instances for the current scenario
        
        self.running_record = []
        self.running_results = {}
        self.score_calc_freq = 50 

        d = datetime.datetime.now()
        timestamp = "%04d%02d%02d_%02d%02d" % (d.year, d.month, d.day, d.hour, d.minute)
        self.log_folder = f'tracked_traj/check_fidelity/check_adv_accuracy_{timestamp}/'
        os.makedirs(self.log_folder, exist_ok=True)
        print(f"Log save location: {self.log_folder}")
        
    def draw_waypoints_in_carla(self, waypoints, color=(0.0, 1.0, 0.0), life_time=15.0):

        for loc in waypoints:
            self.env.world.debug.draw_point(
                carla.Location(loc.x, loc.y, loc.z + 0.4), 
                size=0.2,
                color=carla.Color(
                    r=int(color[0] * 255),
                    g=int(color[1] * 255),
                    b=int(color[2] * 255)
                ),
                life_time=life_time
            )

    def _update_spectator_camera(self):
        if self.env.ego_vehicle:
            spectator = self.env.world.get_spectator()
            ego_trans = self.env.ego_vehicle.get_transform()
            offset = carla.Location(x=-10.0, z=8.0)
            camera_loc = ego_trans.transform(offset)
            camera_rot = carla.Rotation(pitch=-25.0, yaw=ego_trans.rotation.yaw)
            spectator.set_transform(carla.Transform(camera_loc, camera_rot))
    
    def _create_criteria(self, ego_vehicle, route_for_criteria):
            """
            Create the criteria dictionary with the CORRECT route format.
            """
            print("DEBUG: Starting to create criteria...")
            criteria = {}
            
            print("DEBUG: Route format converted successfully.")
            ###################################################################################
            # Instantiate criteria exactly as in the provided snippet, excluding traffic lights
            print("DEBUG: Instantiating DrivenDistanceTest...")
            criteria['driven_distance'] = DrivenDistanceTest(actor=ego_vehicle, distance_success=1e4, optional=True)
            
            print("DEBUG: Instantiating AverageVelocityTest...")
            criteria['average_velocity'] = AverageVelocityTest(actor=ego_vehicle, avg_velocity_success=1e4, optional=True)
            
            print("DEBUG: Instantiating KeepLaneTest...")
            criteria['lane_invasion'] = KeepLaneTest(actor=ego_vehicle, optional=True)
            
            print("DEBUG: Instantiating OffRoadTest...")
            criteria['off_road'] = OffRoadTest(actor=ego_vehicle, optional=True)
            
            print("DEBUG: Instantiating CollisionTest...")
            criteria['collision'] = CollisionTest(actor=ego_vehicle, terminate_on_failure=True)
            
            # Now, these criteria will receive the correct route format (list of Location tuples)
            print("DEBUG: Instantiating InRouteTest...")
            criteria['distance_to_route'] = InRouteTest(ego_vehicle, route=route_for_criteria, offroad_max=30)
            print("DEBUG: InRouteTest created.")
            
            print("DEBUG: Instantiating RouteCompletionTest...")
            criteria['route_complete'] = RouteCompletionTest(ego_vehicle, route=route_for_criteria)
            print("DEBUG: RouteCompletionTest created.")
            
            self.criteria = criteria
            print("DEBUG: Criteria creation finished.")

    def _cleanup_criteria(self):
        """
        Terminate all criteria to clean up their resources (e.g., sensors).
        """
        for criterion in self.criteria.values():
            criterion.terminate()
        self.criteria = {}
        
    def _get_running_status(self, elapsed_time):
        
        if elapsed_time is None:
            elapsed_time = GameTime.get_time()

        # Creates a record dictionary in the format required by get_route_scores
        ego_transform = CarlaDataProvider.get_transform(self.env.ego_vehicle)
        ego_accel = self.env.ego_vehicle.get_acceleration()
        record = {
            'ego_velocity': CarlaDataProvider.get_velocity(self.env.ego_vehicle),
            'ego_acceleration_x': ego_accel.x, 'ego_acceleration_y': ego_accel.y, 'ego_acceleration_z': ego_accel.z,
            'ego_x': ego_transform.location.x, 'ego_y': ego_transform.location.y, 'ego_z': ego_transform.location.z,
            'ego_roll': ego_transform.rotation.roll, 'ego_pitch': ego_transform.rotation.pitch, 'ego_yaw': ego_transform.rotation.yaw,
            'current_game_time': elapsed_time
        }
        for name, criterion in self.criteria.items():
            record[name] = criterion.update()
        return record

    def save_all_results(self, run_index, running_record):
        """
        Saves all result types (PKL and Excel) for a single completed scenario.
        """
        # --- Part 1: Save Scores and Raw Log to PKL files ---
        if not running_record:
            print(f"   - Run #{run_index}: No data recorded, skipping save.")
            return

        # Calculate scores for this single run
        record_dict = {run_index: running_record}
        scores = get_route_scores(record_dict)
        print("\n   --- Overall Score ---")
        for key, value in scores.items():
            print(f"     - {key}: {value}")
        print("   ---------------------------\n")

        # Save scores to pkl
        score_path = os.path.join(self.log_folder, f'overall_score_{run_index:05d}.pkl')
        with open(score_path, 'wb') as f:
            pickle.dump(scores, f)
        print(f"   - Scores saved to: {score_path}")

        # Save raw log to pkl
        log_path = os.path.join(self.log_folder, f'log_data_{run_index:05d}.pkl')
        with open(log_path, 'wb') as f:
            pickle.dump(running_record, f)
        print(f"   - Raw log saved to: {log_path}")
        
        if getattr(self, 'running_scores', None):
            running_scores_path = os.path.join(self.log_folder, f'running_scores_{run_index:05d}.pkl')
            with open(running_scores_path, 'wb') as f:
                pickle.dump(self.running_scores, f)
            print(f"   - Running scores saved to: {running_scores_path}")

        # --- Part 2: Call the Excel saving method ---
        self._save_excel_summary(run_index)


    def _save_excel_summary(self, run_index):
        """
        Saves the downsampled summary to an Excel file.
        (This is your original save_results logic, renamed for clarity)
        """
        if not self.log_data:
            return

        df = pd.DataFrame(self.log_data)
        # ... (the rest of your original Excel saving logic is exactly the same)
        df['time_slot'] = (df['time'] / INPUT_DATA_INTERVAL).round() * INPUT_DATA_INTERVAL
        closest_indices = df.groupby('time_slot')['time'].apply(lambda x: (x - x.name).abs().idxmin())
        df_downsampled = df.loc[closest_indices]
        df_final = df_downsampled.set_index('time_slot')
        df_final.index.name = 'time'
        df_final = df_final.drop(columns=['time'])
        column_order = [
            'ego_x', 'ego_y', 'ego_z', 'ego_ox', 'ego_oy', 'ego_oz', 'ego_ow', 'ego_tlx', 'ego_tly',
            'ego_tlz', 'ego_tax', 'ego_tay', 'ego_taz', 'sur_x', 'sur_y', 'sur_z', 'sur_ox', 'sur_oy',
            'sur_oz', 'sur_ow', 'sur_tlx', 'sur_tly', 'sur_tlz', 'sur_tax', 'sur_tay', 'sur_taz', 'is_col'
        ]
        df_final = df_final[df_final.columns.intersection(column_order)]
        output_path = os.path.join(self.log_folder, f'driving_data_scenario_{run_index:05d}.xlsx') 
        df_final.to_excel(output_path, sheet_name='driving_data')
        print(f"   - Excel summary saved to: {output_path}")
        
    def _load_pkl_ego_data_for_test(self):
        """
        Loads ONLY the EGO routes from the specified PKL file for testing purposes.
        """
        pkl_path = PICKLE_PATH
        print(f"\n[EGO TEST] Loading EGO waypoint data from PKL file: {pkl_path}")
        
        try:
            with open(pkl_path, 'rb') as f:
                combined_data = pickle.load(f)
            

            self.pkl_ego_routes = [
                [carla.Location(x, y, z) for (x, y, z) in entry[3]]
                for entry in combined_data
            ]
            print(f"[EGO TEST] Successfully loaded {len(self.pkl_ego_routes)} EGO routes from PKL file.")
        except Exception as e:
            print(f"[EGO TEST] FAILED to load PKL file: {e}")
            self.pkl_ego_routes = []
            
    def _compare_and_print_fidelity(self, current_time, live_state, ref_df_ego, ref_wps_sur_original, ref_wps_sur_densified, adv_wp_dt, tick_count):
            """
            Compares live state with reference data at 0.5s intervals.
            - EGO: Compares against the Excel log file.
            - SUR: Compares against the densified waypoints (SAME AS CONTROL).
            """
            if (ref_df_ego.empty and not ref_wps_sur_densified) or not live_state:
                return

            try:
                ref_row_ego = ref_df_ego.iloc[np.abs(ref_df_ego.index - current_time).argmin()]
                ref_ego_pos = carla.Location(x=ref_row_ego['ego_x'], y=ref_row_ego['ego_y'], z=ref_row_ego['ego_z'])
                ref_ego_vel = carla.Vector3D(x=ref_row_ego['ego_tlx'], y=ref_row_ego['ego_tly'], z=ref_row_ego['ego_tlz'])
            except (ValueError, IndexError):
                ref_ego_pos, ref_ego_vel = None, None

            live_ego_transform = live_state['ego_transform']
            live_ego_velocity = live_state['ego_velocity']
            live_ego_pos = carla.Location(x=live_ego_transform.location.x, y=-live_ego_transform.location.y, z=live_ego_transform.location.z)
            live_ego_vel = carla.Vector3D(x=live_ego_velocity.x, y=-live_ego_velocity.y, z=live_ego_velocity.z)

            ego_pos_error = live_ego_pos.distance(ref_ego_pos) if ref_ego_pos else -1
            ego_vel_error = live_ego_vel.length() - ref_ego_vel.length() if ref_ego_vel else -1
            ref_ego_speed_kmh = ref_ego_vel.length() * 3.6 if ref_ego_vel else -1


            # ==================================================================
            # SUR: Use EXACT same logic as SurrogateAgent.get_action()
            # ==================================================================
            dt = self.env.tick_interval  # 0.01
            ticks_per_wp = max(1, int(round(adv_wp_dt / dt)))  # 0.1 / 0.01 = 10

            # EXACT same target index calculation as control
            target_idx = min(int((tick_count) // ticks_per_wp), len(ref_wps_sur_densified) - 1)
            ref_sur_pos = ref_wps_sur_densified[target_idx]

            # EXACT same speed calculation as control
            seg_dt = ticks_per_wp * dt  # 10 * 0.01 = 0.1
            ref_sur_speed_kmh = 0
            if target_idx < len(ref_wps_sur_densified) - 1:
                dist = ref_wps_sur_densified[target_idx].distance(ref_wps_sur_densified[target_idx + 1])
                ref_sur_speed_kmh = (dist / seg_dt) * 3.6
            # ==================================================================

            live_sur_transform = live_state['sur_transform']
            live_sur_velocity = live_state['sur_velocity']
            live_sur_pos = carla.Location(x=live_sur_transform.location.x, y=live_sur_transform.location.y, z=live_sur_transform.location.z)
            live_sur_vel = carla.Vector3D(x=live_sur_velocity.x, y=live_sur_velocity.y, z=live_sur_velocity.z)

            sur_pos_error = live_sur_pos.distance(ref_sur_pos)
            sur_vel_error = (live_sur_vel.length() * 3.6) - ref_sur_speed_kmh

            print("="*60)
            print(f"| FIDELITY CHECK @ {current_time:.2f}s (Tick: {tick_count}, Target Idx: {target_idx})")
            print("-"*60)
            print(f"| VEHICLE | POS ERROR (m) | SPD ERROR (km/h)| LIVE SPD (km/h) | TARGET SPD (km/h) |")
            print("-"*60)
            print(f"| EGO     | {ego_pos_error:^13.2f} | {ego_vel_error*3.6:^15.2f} | {live_ego_vel.length()*3.6:^15.2f} | {ref_ego_speed_kmh:^14.2f} |")
            print(f"| SUR     | {sur_pos_error:^13.2f} | {sur_vel_error:^15.2f} | {live_sur_vel.length()*3.6:^15.2f} | {ref_sur_speed_kmh:^14.2f} |")
            print("="*60)

    def run(self):
        try:
            self.env.setup()
            self._load_pkl_ego_data_for_test()
            scenarios = self.load_scenarios_data()

            for run_index, scenario_data in enumerate(scenarios):
                print(f"\n>> Starting Scenario #{scenario_data['scene_num']} (Run #{run_index})")
                self.log_data = [] 
                self.running_record = [] # NEW: Reset running_record for each scenario
                self.running_scores = []
                
                SCENE_NUM = scenario_data['scene_num']

                try:
                    self.env.reset(scenario_data)
                    
                    ego_vehicle = self.env.ego_vehicle
                    sur_vehicle = self.env.sur_vehicle

                    CarlaDataProvider.set_world(self.env.world)
                    CarlaDataProvider.register_actor(ego_vehicle)
                    
                    self._create_criteria(ego_vehicle, scenario_data['init_info']['ego_criteria_route'])
                    
                    sur_agent = SurrogateAgent(sur_vehicle, scenario_data['adv_waypoints'], self.env.tick_interval,wp_dt=scenario_data.get('adv_wp_dt', INPUT_DATA_INTERVAL))
                    
                    
                    ###########################Auto Sur#############################
                    
                    # sur_vehicle.set_autopilot(True, self.env.tm.get_port())
                    # self.env.tm.set_desired_speed(sur_vehicle, 10.0)  # 10 km/h
                    # self.env.tm.auto_lane_change(sur_vehicle, True)
                    # self.env.tm.ignore_lights_percentage(sur_vehicle, 100)
                    # self.env.tm.ignore_signs_percentage(sur_vehicle, 100)
                    # self.env.tm.ignore_vehicles_percentage(sur_vehicle, 0)
                    
                    ###########################Auto Sur#############################
                    
                    ################################################################
                    # +++++++++++++++++++++++++ Auto Ego ++++++++++++++++++++++++++#
                    ################################################################
                    
                    ego_vehicle.set_autopilot(True, self.env.tm.get_port())
                    self.env.tm.set_path(ego_vehicle, scenario_data['init_info']['ego_tm_waypoints'])
                    self.env.tm.set_desired_speed(ego_vehicle, scenario_data['init_info']['ego_init_target_speed'])
                    self.env.tm.auto_lane_change(ego_vehicle, True)
                    
                    for fn in ("random_left_lanechange_percentage", "random_right_lanechange_percentage"):
                        if hasattr(self.env.tm, fn):
                            getattr(self.env.tm, fn)(ego_vehicle, 0)
                            
                    self.env.tm.ignore_lights_percentage(ego_vehicle, 100)
                    self.env.tm.ignore_signs_percentage(ego_vehicle, 100)
                    self.env.tm.ignore_vehicles_percentage(ego_vehicle, 0)
                    
                    ################################################################
                    # +++++++++++++++++++++++++ Auto Ego +++++++++++++++++++++++++ #
                    ################################################################
                    
                    start_time = self.env.world.get_snapshot().timestamp.elapsed_seconds
                                        
                    tick_count = 0 # NEW: Counter for periodic scoring
                    
                    while True:
                        
                        self._update_spectator_camera()
                        snapshot = self.env.world.get_snapshot()
                        GameTime.on_carla_tick(snapshot.timestamp)
                        CarlaDataProvider.on_carla_tick()
                        
                        elapsed_time = snapshot.timestamp.elapsed_seconds - start_time
                        
                        # print(elapsed_time)

                        record = self._get_running_status(elapsed_time)
                        self.running_record.append(record)

                        # Check for termination
                        stop = False

                        # 1. Collision with other objects
                        if record['collision'] == Status.FAILURE:
                            stop = True
                            print("   - Terminated: Collision detected!")

                        # 2. Out of the road detection
                        if record['off_road'] == Status.FAILURE:
                            stop = True
                            print("   - Terminated: Off-road detected!")

                        # 3. Route completed
                        if record['route_complete'] == 100.0:
                            stop = True
                            print("   - Terminated: Ego reached goal")

                        # 4. Timeout
                        if elapsed_time > self.max_sim_time:
                            stop = True
                            print("   - Terminated: Timeout")

                        if stop:
                            break

                        # Advance simulation and log data (for Excel)
                        
                        # sur_action = sur_agent.get_action(elapsed_time)
                        sur_action = sur_agent.get_action(tick_count)

                        
                        state = self.env.step(sur_action)
                        
                        # # ==========================================================
                        # if state and state['ego_transform']:
                        #     ego_loc = state['ego_transform'].location
                        #     print(f"Tick: {tick_count}, Elapsed Time: {elapsed_time:.2f}s, Ego Location: x={ego_loc.x:.2f}, y={ego_loc.y:.2f}, z={ego_loc.z:.2f}")
                        # # ==========================================================
                        
                        # state = self.env.step(carla.VehicleControl())
                        
                        self.log_tick_data(elapsed_time, state)

                        if tick_count > 0 and tick_count % self.score_calc_freq == 0:
                            
                            ego_path_to_draw = scenario_data['init_info']['ego_tm_waypoints']
                            self.draw_waypoints_in_carla(ego_path_to_draw, color=(0.0, 1.0, 0.0), life_time=0.55)
                            # self.draw_waypoints_in_carla(scenario_data['init_info']['ego_waypoints'], color=(0.0, 0.0, 1.0), life_time=0.55)
                            
                            # To calculate scores, get_route_scores needs a dictionary of records
                            
                            # temp_results = {run_index: self.running_record}
                            temp_results = {SCENE_NUM: self.running_record}

                            scores = get_route_scores(temp_results)
                            
                            
                            # +++++++++++++++++++++++++++++++++++++++++++++++++++++++
                            
                            self._compare_and_print_fidelity(
                                elapsed_time,
                                state,
                                scenario_data['init_info']['ref_df'],
                                scenario_data['init_info']['ref_sur_wps_original'],
                                scenario_data['init_info']['ref_sur_wps_densified'],
                                scenario_data['init_info']['adv_wp_dt'],
                                tick_count
                            )
                            # +++++++++++++++++++++++++++++++++++++++++++++++++++++++

                            
                            # print("   --------------------\n")
                            # print("   --------------------\n")
                            # print("   --------------------\n")
                            # print("   --------------------\n")
                            # print("   --------------------\n")
                            # print("   --------------------\n")
                            print("   --------------------\n")
                            print("   --------------------\n")
                            print(f"   - Intermediate Score at {elapsed_time:.2f}s: {scores.get('final_score', 'N/A')}")
                            print("   --------------------\n")
                            print("   --------------------\n")
                            # print("   --------------------\n")
                            # print("   --------------------\n")
                            # print("   --------------------\n")
                            # print("   --------------------\n")
                            # print("   --------------------\n")
                            # print("   --------------------\n")
                            
                            self.running_scores.append({
                                'time': elapsed_time,
                                'scores': scores
                            })
                                        

                        if self.visual_delay > 0:
                            time.sleep(self.visual_delay)
                            
                        tick_count += 1 

                    # --- FINAL SCORE CALCULATION (UNCHANGED logic) ---
                    
                    # self.save_all_results(run_index, self.running_record)
                    self.save_all_results(SCENE_NUM, self.running_record)

                except Exception as e:
                    print(f"   - An error occurred during scenario execution: {e}")
                finally:
                    self._cleanup_criteria()
                    self.env.cleanup_actors()
                    time.sleep(1.0)
        finally:
            print("\n>> All simulations finished. Restoring original world settings.")
            self.env.cleanup_world()
            
    def load_scenarios_data(self):
        """
        Loads scenario data from specified folders.
        """
        # scenario_folder = '/home/hj/Carla_HB/script/adv_scenario/boston_adv_500'
        scenario_folder = '/home/hj/Carla_HB/script/adv_scenario/test'
        init_info_folder = '/home/hj/Carla_HB/script/racing-scenarios/adv_input_data_for_gen_and_replay_600'
        # custom_numbers = [20, 20, 20, 30, 30, 30, 6, 6, 6] 
        # custom_numbers = [20, 30, 6, 20, 30, 6, 20, 30, 6] 
        # custom_numbers = [4,4,4,4] 
        
        custom_numbers = None
                
        json_files = load_scenario_files(scenario_folder, custom_numbers)
        loaded_scenarios = []
        for jf in json_files:
            result = load_init_info_for_json(jf, init_info_folder)
            if result:
                scene_num, info = result
                adv_waypoints_origin = load_waypoints_from_scenario(jf)

                info['ref_sur_wps_original'] = adv_waypoints_origin

                adv_wp_dt = ADV_WP_TIME_RESOLUTION
                adv_waypoints = densify_waypoints_by_time(adv_waypoints_origin, original_dt=INPUT_DATA_INTERVAL, new_dt=adv_wp_dt)

                # Store densified waypoints for accurate comparison
                info['ref_sur_wps_densified'] = adv_waypoints
                info['adv_wp_dt'] = adv_wp_dt
                

                
                coarse_ego_waypoints = info['ego_waypoints']
                
                # +++++++++++++++++++++++++++++++++++++++++++++++++++++++          
                
                print(f"   - Creating EGO route for scenario {scene_num} using Branching and Filtering...")
                carla_waypoints_path = create_path_by_branching_and_filtering(self.env.world, coarse_ego_waypoints, interval_distance=1.5)

                tm_route = [wp.transform.location for wp in carla_waypoints_path]
                criteria_route = [(wp.transform.location, RoadOption.LANEFOLLOW) for wp in carla_waypoints_path]
                
                info['ego_tm_waypoints'] = tm_route
                info['ego_criteria_route'] = criteria_route
                
                # +++++++++++++++++++++++++++++++++++++++++++++++++++++++
                
                # ++++++++++++++++ PICKLE OVERLAP ++++++++++++++++
 
                if hasattr(self, 'pkl_ego_routes') and self.pkl_ego_routes:
                    print(f"   -> [EGO TEST] OVERRIDING final path for scene_num {scene_num} with PKL data.")
                    

                    pkl_ego_route = self.pkl_ego_routes[scene_num]
                    
                    info['ego_tm_waypoints'] = pkl_ego_route
                    info['ego_criteria_route'] = [(loc, RoadOption.LANEFOLLOW) for loc in pkl_ego_route]
                # +++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++


                # del info['ego_waypoints']

                info['ego_goal_loc'] = carla.Location(x=info['ego_goal_x'], y=info['ego_goal_y'], z=4.5)
                loaded_scenarios.append({
                    'scene_num': scene_num,
                    'json_file': jf,
                    'init_info': info,
                    'adv_waypoints': adv_waypoints,
                    'adv_wp_dt': adv_wp_dt
                })
                
        print(f"Loaded {len(loaded_scenarios)} scenarios.")
        return loaded_scenarios

    def log_tick_data(self, elapsed_time, state):
        if not state:
            return

        ego_loc = state['ego_transform'].location
        ego_rot = state['ego_transform'].rotation
        ego_vel = state['ego_velocity']
        ego_ang_vel = state['ego_angular_velocity']
        ego_q = euler_to_quaternion(ego_rot.yaw, ego_rot.pitch, ego_rot.roll)

        sur_loc = state['sur_transform'].location
        sur_rot = state['sur_transform'].rotation
        sur_vel = state['sur_velocity']
        sur_ang_vel = state['sur_angular_velocity']
        sur_q = euler_to_quaternion(sur_rot.yaw, sur_rot.pitch, sur_rot.roll)
        
        # LHS to RHS

        log_entry = {
            'time': elapsed_time,
            # Ego Vehicle State (RHS)
            'ego_x': ego_loc.x, 'ego_y': -ego_loc.y, 'ego_z': ego_loc.z,
            'ego_ox':  ego_q['x'], 'ego_oy': -ego_q['y'], 'ego_oz': -ego_q['z'], 'ego_ow':  ego_q['w'],
            'ego_tlx': ego_vel.x, 'ego_tly': -ego_vel.y, 'ego_tlz': ego_vel.z,
            'ego_tax': math.radians(ego_ang_vel.x), 'ego_tay': -math.radians(ego_ang_vel.y), 'ego_taz': -math.radians(ego_ang_vel.z),

            # Surrounding Vehicle State (RHS)
            'sur_x': sur_loc.x, 'sur_y': -sur_loc.y, 'sur_z': sur_loc.z,
            'sur_ox':  sur_q['x'], 'sur_oy': -sur_q['y'], 'sur_oz': -sur_q['z'], 'sur_ow':  sur_q['w'],
            'sur_tlx': sur_vel.x, 'sur_tly': -sur_vel.y, 'sur_tlz': sur_vel.z,
            'sur_tax': math.radians(sur_ang_vel.x), 'sur_tay': -math.radians(sur_ang_vel.y), 'sur_taz': -math.radians(sur_ang_vel.z),
            
            'is_col': int(state['collision'])
        }
        # print(log_entry)
        self.log_data.append(log_entry)


# ==============================================================================
# 6. MAIN FUNCTION
# ==============================================================================
if __name__ == '__main__':
    runner = None
    try:
        runner = ScenarioRunner()
        runner.run()
    except KeyboardInterrupt:
        print("\nSimulation interrupted by user.")
    except Exception as e:
        print(f"\nA fatal error occurred: {e}")
    finally:
        if runner:
            runner.env.cleanup_world()