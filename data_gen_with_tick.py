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
from pt_GA import pt_GA
from math import degrees
import random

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

    yaw_rad = math.radians(yaw)
    pitch_rad = math.radians(pitch)
    roll_rad = math.radians(roll)

    cy = math.cos(yaw_rad * 0.5)
    sy = math.sin(yaw_rad * 0.5)
    cp = math.cos(pitch_rad * 0.5)
    sp = math.sin(pitch_rad * 0.5)
    cr = math.cos(roll_rad * 0.5)
    sr = math.sin(roll_rad * 0.5)

    return {
        'w': cr * cp * cy + sr * sp * sy,
        'x': sr * cp * cy - cr * sp * sy,
        'y': cr * sp * cy + sr * cp * sy,
        'z': cr * cp * sy - sr * sp * cy
    }

# def interpolate_trajectory(world, waypoints_trajectory, path_resolution=1.5): # 'Resolution' should be changed according to speed
#     """
#     Uses GlobalRoutePlanner to interpolate a smooth, drivable route between coarse waypoints.
#     """
#     grp = GlobalRoutePlanner(world.get_map(), path_resolution)
#     route = []

#     if len(waypoints_trajectory) < 2:
#         if len(waypoints_trajectory) == 1:
#             map_wp = world.get_map().get_waypoint(waypoints_trajectory[0], project_to_road=True, lane_type=carla.LaneType.Driving)
#             route.append((map_wp.transform, RoadOption.LANEFOLLOW))
#         return route

#     for i in range(len(waypoints_trajectory) - 1):
#         waypoint = waypoints_trajectory[i]
#         waypoint_next = waypoints_trajectory[i + 1]
#         interpolated_trace = grp.trace_route(waypoint, waypoint_next)
#         if interpolated_trace:
#             for wp_tuple in interpolated_trace:
#                 route.append((wp_tuple[0], wp_tuple[1]))
#     return route


def interpolate_trajectory(world, waypoints_trajectory, path_resolution=1.5):
    grp = GlobalRoutePlanner(world.get_map(), path_resolution)
    route = []

    if len(waypoints_trajectory) < 2:
        if len(waypoints_trajectory) == 1:
            map_wp = world.get_map().get_waypoint(waypoints_trajectory[0], project_to_road=True, lane_type=carla.LaneType.Driving)
            route.append((map_wp, RoadOption.LANEFOLLOW))
        return route

    for i in range(len(waypoints_trajectory) - 1):
        waypoint = waypoints_trajectory[i]
        waypoint_next = waypoints_trajectory[i + 1]
        interpolated_trace = grp.trace_route(waypoint, waypoint_next)
        if interpolated_trace:
            for wp_tuple in interpolated_trace:
                new_waypoint = wp_tuple[0]
                if not route or new_waypoint.transform.location.distance(route[-1][0].transform.location) > 0.1:
                    route.append(wp_tuple)

    if route:
        last_wp_in_route = route[-1][0].transform.location
        last_wp_in_traj = waypoints_trajectory[-1]
        if last_wp_in_route.distance(last_wp_in_traj) > path_resolution:
            map_wp = world.get_map().get_waypoint(last_wp_in_traj, project_to_road=True, lane_type=carla.LaneType.Driving)
            if not route or map_wp.transform.location.distance(route[-1][0].transform.location) > 0.1:
                route.append((map_wp, RoadOption.LANEFOLLOW))
            
    return route


def filter_path_by_reference(candidate_path, reference_path, max_distance_threshold=2.0):
    """
    Filters the candidate path to keep the longest contiguous segment that is close to the reference path.
    """
    if not candidate_path or not reference_path:
        return candidate_path

    validity_mask = []
    for point_transform, _ in candidate_path:
        point_location = point_transform.transform.location 
        min_dist_to_ref = float('inf')
        for i in range(len(reference_path) - 1):
            dist = point_to_segment_distance(point_location, reference_path[i], reference_path[i+1])
            if dist < min_dist_to_ref:
                min_dist_to_ref = dist
        is_valid = min_dist_to_ref < max_distance_threshold
        validity_mask.append(is_valid)

    max_len, current_len, best_end_index = 0, 0, -1
    for i, is_valid in enumerate(validity_mask):
        if is_valid:
            current_len += 1
        else:
            if current_len > max_len:
                max_len, best_end_index = current_len, i - 1
            current_len = 0
    if current_len > max_len:
        max_len, best_end_index = current_len, len(validity_mask) - 1

    if max_len == 0:
        return candidate_path  # No valid segment found

    start_index = best_end_index - max_len + 1
    return candidate_path[start_index : best_end_index + 1]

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


class CarlaEnv:
    """
    A wrapper for the CARLA environment that handles simulation setup, actor management, and stepping.
    """
    def __init__(self, host='localhost', port=2000, tm_port=8000, runner=None):
        self.client = carla.Client(host, port)
        self.client.set_timeout(10.0)
        self.world = self.client.get_world()
        self.map = self.world.get_map()
        self.tm = self.client.get_trafficmanager(tm_port)
        self.runner = runner 
        self.original_settings = self.world.get_settings()
        
        self.tick_interval = 0.05
        self.ego_vehicle = None
        self.sur_vehicle = None
        self.actor_list = []
        self.collision_sensor = None
        self.collision_flag = False
        
        self.ego_init_target_speed = 0.0
        self.sur_init_target_speed = 0.0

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

    # In Class CarlaEnv:

    def reset(self, soliter):
        """
        Resets the environment using the stored runner instance and scenario index.
        This is the FINAL CORRECT version based on the ROS code structure.
        """
        self.cleanup_actors()

        ego_idx = self.runner.sols[soliter][0]
        sur_idx = self.runner.sols[soliter][2]
        ego_pose_obj = self.runner.gp_lists_ego[soliter][ego_idx]
        sur_pose_obj = self.runner.gp_lists_sur[soliter][sur_idx]

        ego_data = ego_pose_obj.pt()
        sur_data = sur_pose_obj.pt()


        ego_init_loc = carla.Location(x=ego_data[0], y=-ego_data[1], z=4.5)
        sur_init_loc = carla.Location(x=sur_data[0], y=-sur_data[1], z=4.5)

        ego_z_quat = ego_data[3]
        ego_w_quat = ego_data[4]
        sur_z_quat = sur_data[3]
        sur_w_quat = sur_data[4]

        yaw_ego_rad = 2 * math.atan2(-ego_z_quat, ego_w_quat)
        yaw_sur_rad = 2 * math.atan2(-sur_z_quat, sur_w_quat)
        
        ego_rot = carla.Rotation(yaw=degrees(yaw_ego_rad))
        sur_rot = carla.Rotation(yaw=degrees(yaw_sur_rad))

        bp_library = self.world.get_blueprint_library()
        ego_bp = bp_library.find('vehicle.lincoln.mkz_2017')
        sur_bp = bp_library.find('vehicle.audi.tt')

        ego_transform = carla.Transform(ego_init_loc, ego_rot)
        sur_transform = carla.Transform(sur_init_loc, sur_rot)

        self.ego_vehicle = self.world.try_spawn_actor(ego_bp, ego_transform)
        self.sur_vehicle = self.world.try_spawn_actor(sur_bp, sur_transform)
        
        if not self.ego_vehicle or not self.sur_vehicle:
            raise Exception(f"Failed to spawn vehicles for scenario {soliter}.")
        self.actor_list.extend([self.ego_vehicle, self.sur_vehicle])

        # ego_route = self.runner.ego_carla_routes[soliter]
        # sur_route = self.runner.sur_carla_routes[soliter]
        
        raw_ego_route = self.runner.ego_carla_routes[soliter]
        raw_sur_route = self.runner.sur_carla_routes[soliter]

        print(f"   - Interpolating routes for scenario #{soliter}...")
        
        # interpolated_ego_route_tuples = interpolate_trajectory(self.world, raw_ego_route)
        # interpolated_sur_route_tuples = interpolate_trajectory(self.world, raw_sur_route)

        # filtered_ego_route_tuples = filter_path_by_reference(interpolated_ego_route_tuples, raw_ego_route)
        # filtered_sur_route_tuples = filter_path_by_reference(interpolated_sur_route_tuples, raw_sur_route)
        
        # self.final_ego_route = [wp.transform.location for wp, _ in filtered_ego_route_tuples]
        # self.final_sur_route = [wp.transform.location  for wp, _ in filtered_sur_route_tuples]
        
        # self.final_ego_route = [wp.transform.location for wp, _ in interpolated_ego_route_tuples]
        # self.final_sur_route = [wp.transform.location  for wp, _ in interpolated_sur_route_tuples]
        
        #----------------------------------Not Perfect GRP Path-----------------------------------
        self.final_ego_route = raw_ego_route
        self.final_sur_route = raw_sur_route
        #----------------------------------Not Perfect GRP Path-----------------------------------

        # self.ego_init_target_speed = random.uniform(24, 31)            
        # self.sur_init_target_speed = random.uniform(24, 31)   
        
        self.ego_init_target_speed = random.uniform(28, 34)            
        self.sur_init_target_speed = random.uniform(28, 34)           
        
        # self.ego_init_target_speed = random.uniform(35, 50)            
        # self.sur_init_target_speed = random.uniform(35, 50)              
        
        # self.ego_vehicle.set_autopilot(True, self.tm.get_port())
        # self.tm.set_path(self.ego_vehicle, ego_route)
        # self.tm.set_desired_speed(self.ego_vehicle, self.ego_init_target_speed)

        # self.sur_vehicle.set_autopilot(True, self.tm.get_port())
        # self.tm.set_path(self.sur_vehicle, sur_route)
        # self.tm.set_desired_speed(self.sur_vehicle, self.sur_init_target_speed)
        
        self.ego_vehicle.set_autopilot(True, self.tm.get_port())
        self.tm.set_path(self.ego_vehicle, self.final_ego_route)
        self.tm.set_desired_speed(self.ego_vehicle, self.ego_init_target_speed)

        self.sur_vehicle.set_autopilot(True, self.tm.get_port())
        self.tm.set_path(self.sur_vehicle, self.final_sur_route)
        self.tm.set_desired_speed(self.sur_vehicle, self.sur_init_target_speed)


        for _ in range(5):
            self.world.tick()

    def step(self): 
        """
        Advances the simulation by one step (tick).
        """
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

    # def cleanup_actors(self):
    #     """
    #     Destroys all actors spawned in the scenario.
    #     """
    #     for actor in list(self.actor_list):
    #         if actor and actor.is_alive and "sensor" in actor.type_id:
    #             if actor.is_listening:
    #                 actor.stop()
    #             actor.destroy()
    #             self.actor_list.remove(actor)
    #     self.world.tick()

    #     for actor in list(self.actor_list):
    #         if actor and actor.is_alive:
    #             actor.destroy()
    #             self.actor_list.remove(actor)
    #     self.world.tick()

    def cleanup_actors(self):
        """
        Destroys all actors spawned in the scenario by querying the server directly.
        This is a more robust method that cleans up actors created by external classes.
        """
        actor_list = self.world.get_actors()
        
        actors_to_destroy = []

        for actor in actor_list.filter('sensor.*'):
            if actor.is_listening:
                actor.stop()
            actors_to_destroy.append(actor)
            
        for actor in actor_list.filter('vehicle.*'):
            actors_to_destroy.append(actor)

        if actors_to_destroy:
            print(f"   - Cleaning up {len(actors_to_destroy)} actors from the world...")
            self.client.apply_batch_sync([carla.command.DestroyActor(x) for x in actors_to_destroy])
        
        self.actor_list = []
        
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
        self.env = CarlaEnv(runner=self) 
        self.max_sim_time = 14.0
        self.visual_delay = 0.0
        self.log_data = []
        self.criteria = {}  # Will hold the criteria instances for the current scenario
        self.log_interval = 0.5
        self.wp_viz_freq = 50 

        d = datetime.datetime.now()
        timestamp = "%04d%02d%02d_%02d%02d" % (d.year, d.month, d.day, d.hour, d.minute)
        
        # self.log_folder = f'racing-scenarios/tick_log_{timestamp}/'

        # self.log_folder = f'racing-scenarios/random_train_data_tick_log_{timestamp}/'
        self.log_folder = f'racing-scenarios/training_dataset_{timestamp}/'
        # self.log_folder = f'racing-scenarios/adv_input_data_tick_log_{timestamp}/'


        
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
            print("Starting to create criteria...")
            criteria = {}
            
            # print("DEBUG: Route format converted successfully.")
            ###################################################################################
            # Instantiate criteria exactly as in the provided snippet, excluding traffic lights
            # print("DEBUG: Instantiating DrivenDistanceTest...")
            criteria['driven_distance'] = DrivenDistanceTest(actor=ego_vehicle, distance_success=1e4, optional=True)
            
            # print("DEBUG: Instantiating AverageVelocityTest...")
            criteria['average_velocity'] = AverageVelocityTest(actor=ego_vehicle, avg_velocity_success=1e4, optional=True)
            
            # print("DEBUG: Instantiating KeepLaneTest...")
            criteria['lane_invasion'] = KeepLaneTest(actor=ego_vehicle, optional=True)
            
            # print("DEBUG: Instantiating OffRoadTest...")
            criteria['off_road'] = OffRoadTest(actor=ego_vehicle, optional=True)
            
            # print("DEBUG: Instantiating CollisionTest...")
            criteria['collision'] = CollisionTest(actor=ego_vehicle, terminate_on_failure=True)
            
            # Now, these criteria will receive the correct route format (list of Location tuples)
            # print("DEBUG: Instantiating InRouteTest...")
            criteria['distance_to_route'] = InRouteTest(ego_vehicle, route=route_for_criteria, offroad_max=30)
            # print("DEBUG: InRouteTest created.")
            
            # print("DEBUG: Instantiating RouteCompletionTest...")
            criteria['route_complete'] = RouteCompletionTest(ego_vehicle, route=route_for_criteria)
            # print("DEBUG: RouteCompletionTest created.")
            
            self.criteria = criteria
            # print("DEBUG: Criteria creation finished.")
            
            print("Criteria creation finished.")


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

    def _save_excel_summary(self, run_index):
        """
        Saves the downsampled summary to an Excel file.
        (This is your original save_results logic, renamed for clarity)
        """
        if not self.log_data:
            return

        df = pd.DataFrame(self.log_data)
        # ... (the rest of your original Excel saving logic is exactly the same)
        df['time_slot'] = (df['time'] / self.log_interval).round() * self.log_interval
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
        
        
    def _save_init_info(self, soliter, scene_info_data):
        """
        Saves the initial scenario information to a separate Excel file.
        """
        info_list = [
            'ego_init_x', 'ego_init_y', 'ego_goal_x', 'ego_goal_y', 
            'sur_init_x', 'sur_init_y', 'sur_goal_x', 'sur_goal_y', 
            'deo', 'sur_init_target_speed', 'ego_init_target_speed'
        ]
        
        df = pd.DataFrame([list(scene_info_data.values())], columns=info_list)
        
        output_path = os.path.join(self.log_folder, f'init_scenario_info_{soliter:05d}.xlsx')
        
        df.to_excel(output_path, sheet_name='init_scene_data', index=False)
        print(f"   - Initial info summary saved to: {output_path}")
        
        

    # In Class ScenarioRunner:

    def run(self):
        try:
            self.env.setup()
            self.load_combined_data()
            
            self.sols           = [entry[0] for entry in self.combined_data]
            self.gp_lists_ego   = [entry[1] for entry in self.combined_data]
            self.gp_lists_sur   = [entry[2] for entry in self.combined_data]
            self.ego_carla_routes = [
                [carla.Location(x, y, z) for (x, y, z) in entry[3]]
                for entry in self.combined_data
            ]
            self.sur_carla_routes = [
                [carla.Location(x, y, z) for (x, y, z) in entry[4]]
                for entry in self.combined_data
            ]
            
            for soliter in range(len(self.sols)):
                print(f"\n>> Starting Scenario #{soliter}")
                self.log_data = [] 


                try:
                    self.env.reset(soliter)
                    
                    ego_init_obj = self.gp_lists_ego[soliter][self.sols[soliter][0]]
                    sur_init_obj = self.gp_lists_sur[soliter][self.sols[soliter][2]]
                    ego_goal_obj = self.gp_lists_ego[soliter][self.sols[soliter][1]]
                    sur_goal_obj = self.gp_lists_sur[soliter][self.sols[soliter][3]]
                    
                    ego_init_data, sur_init_data = ego_init_obj.pt(), sur_init_obj.pt()
                    ego_goal_data, sur_goal_data = ego_goal_obj.pt(), sur_goal_obj.pt()

                    ego_init_x, ego_init_y = ego_init_data[0], ego_init_data[1]
                    sur_init_x, sur_init_y = sur_init_data[0], sur_init_data[1]
                    ego_goal_x, ego_goal_y = ego_goal_data[0], ego_goal_data[1]
                    sur_goal_x, sur_goal_y= sur_goal_data[0], sur_goal_data[1]

                    deo = math.sqrt((ego_init_x - sur_init_x)**2 + (ego_init_y - sur_init_y)**2)

                    scene_info_to_save = {
                        'ego_init_x': ego_init_x,
                        'ego_init_y': ego_init_y,
                        'ego_goal_x': ego_goal_x,
                        'ego_goal_y': ego_goal_y,
                        'sur_init_x': sur_init_x,
                        'sur_init_y': sur_init_y,
                        'sur_goal_x': sur_goal_x,
                        'sur_goal_y': sur_goal_y,
                        'deo': deo,
                        'sur_init_target_speed': self.env.sur_init_target_speed,
                        'ego_init_target_speed': self.env.ego_init_target_speed
                    }
                    
                    print("----------------------------------------------------")
                    print(f">> Starting Scenario #{soliter}")
                    print(f"  - EGO Init Pose : ({ego_init_x:.2f}, {ego_init_y:.2f})")
                    print(f"  - EGO Goal Pose : ({ego_goal_x:.2f}, {ego_goal_y:.2f})")
                    print(f"  - SUR Init Pose : ({sur_init_x:.2f}, {sur_init_y:.2f})")
                    print(f"  - SUR Goal Pose : ({sur_goal_x:.2f}, {sur_goal_y:.2f})")
                    print(f"  - Initial Relative Distance : {deo:.2f} m")
                    print(f"  - EGO Target Speed: {self.env.ego_init_target_speed:.2f} km/h")
                    print(f"  - SUR Target Speed: {self.env.sur_init_target_speed:.2f} km/h")
                    print("----------------------------------------------------")
                    

                                        
                    ego_vehicle = self.env.ego_vehicle
                    CarlaDataProvider.set_world(self.env.world)
                    CarlaDataProvider.register_actor(ego_vehicle)
                    
                    ego_route_for_criteria = self.ego_carla_routes[soliter]
                    criteria_route = [(loc, RoadOption.LANEFOLLOW) for loc in ego_route_for_criteria]
                    self._create_criteria(ego_vehicle, criteria_route)
                    
                    start_time = self.env.world.get_snapshot().timestamp.elapsed_seconds
                    tick_count = 0
                    
                    while True:
                        self._update_spectator_camera()
                        snapshot = self.env.world.get_snapshot()
                        GameTime.on_carla_tick(snapshot.timestamp)
                        CarlaDataProvider.on_carla_tick()
                        
                        elapsed_time = snapshot.timestamp.elapsed_seconds - start_time
                        record = self._get_running_status(elapsed_time)
                        tick_count += 1

                        stop = False
                        if record['collision'] == Status.FAILURE:
                            stop = True
                            print("   - Terminated: Collision detected!")
                        if record['off_road'] == Status.FAILURE:
                            stop = True
                            print("   - Terminated: Off-road detected!")
                        if record['route_complete'] == 100.0:
                            stop = True
                            print("   - Terminated: Ego reached goal")
                        if elapsed_time > self.max_sim_time:
                            stop = True
                            print("   - Terminated: Timeout")

                        if stop:
                            break
                                                      
                        state = self.env.step()
                        self.log_tick_data(elapsed_time, state)

                        if tick_count % self.wp_viz_freq == 0:
                            self.draw_waypoints_in_carla(self.env.final_ego_route, color=(0.0, 1.0, 0.0), life_time=0.55)
                            self.draw_waypoints_in_carla(self.env.final_sur_route, color=(1.0, 0.0, 0.0), life_time=0.55)

                        if self.visual_delay > 0:
                            time.sleep(self.visual_delay)

                    self._save_excel_summary(soliter)
                    self._save_init_info(soliter, scene_info_to_save)                 

                except Exception as e:
                    print(f"   - An error occurred during scenario execution: {e}")
                finally:
                    self._cleanup_criteria()
                    self.env.cleanup_actors()
                    time.sleep(1.0)
        finally:
            print("\n>> All simulations finished. Restoring original world settings.")
            self.env.cleanup_world()
                
            
    def load_combined_data(self):
        
        # pkl_path = '/home/hj/Carla_HB/script/GA_List/boston_random_for_train.pkl'
        # pkl_path = '/home/hj/Carla_HB/script/GA_List/boston_random_for_adv.pkl'
        # pkl_path = '/home/hj/Carla_HB/script/GA_List/boston_random_for_adv_real_random.pkl'
        pkl_path = '/home/hj/Carla_HB/script/GA_List/boston_various_4000.pkl'

        with open(pkl_path, 'rb') as f:
            self.combined_data = pickle.load(f)
        print(f"[✓] Loaded {len(self.combined_data)} scenarios from {pkl_path}")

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
            'ego_x': ego_loc.x, 'ego_y': -ego_loc.y, 'ego_z': ego_loc.z,
            'ego_ox':  ego_q['x'], 'ego_oy': -ego_q['y'], 'ego_oz': -ego_q['z'], 'ego_ow':  ego_q['w'],
            'ego_tlx': ego_vel.x, 'ego_tly': -ego_vel.y, 'ego_tlz': ego_vel.z,
            'ego_tax': math.radians(ego_ang_vel.x), 'ego_tay': -math.radians(ego_ang_vel.y), 'ego_taz': -math.radians(ego_ang_vel.z),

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
            print("\nCleaning up world...") 
            runner.env.cleanup_world()
            time.sleep(1) 
            print("Cleanup complete. Exiting.")