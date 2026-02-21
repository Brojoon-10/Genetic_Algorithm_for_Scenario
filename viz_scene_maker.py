#!/usr/bin/env python3
import sys
sys.path.append('/home/hj/venvs/carla_env/lib/python3.8/site-packages')

import carla
import math
import time
import os, datetime
import numpy as np
import json  # For JSON processing
import pandas as pd  # For reading Excel files
from pt_GA import pt_GA
import ros_compatibility as roscomp
from ros_compatibility.node import CompatibleNode
from ros_compatibility.qos import QoSProfile, DurabilityPolicy

# ROS message imports
from std_msgs.msg import Float64, Float32, Bool
from geometry_msgs.msg import Pose, PoseStamped
from nav_msgs.msg import Odometry, Path
from carla_msgs.msg import CarlaCollisionEvent  # Import collision message

# Lanelet2 imports for OSM reading
import lanelet2
from lanelet2.io import load, Origin
from lanelet2.routing import RoutingGraph, RoutingCostTravelTime

#############################################
# Helper Classes and Functions
#############################################

# PointWrapper: Stores point information (x, y, z, and computed orientation components)
class PointWrapper:
    def __init__(self, x, y, z, orient_z, orient_w):
        self.x = x
        self.y = y
        self.z = z
        self.orient_z = orient_z
        self.orient_w = orient_w

    def pt(self):
        # Returns [x, y, z, orient_z, orient_w]
        return [self.x, self.y, self.z, self.orient_z, self.orient_w]

# get_nearest_point_from_osm: Given an (x,y) coordinate, find the closest point on any lane centerline.
def get_nearest_point_from_osm(osm_map, x, y):
    min_dist = float('inf')
    best_point = None
    for lanelet in osm_map.laneletLayer:
        if lanelet.centerline is None:
            continue
        points = list(lanelet.centerline)
        for i, pt in enumerate(points):
            dx = pt.x - x
            dy = pt.y - y
            dist = math.sqrt(dx*dx + dy*dy)
            if dist < min_dist:
                min_dist = dist
                if i < len(points) - 1:
                    next_pt = points[i+1]
                    angle = math.atan2(next_pt.y - pt.y, next_pt.x - pt.x)
                elif i > 0:
                    prev_pt = points[i-1]
                    angle = math.atan2(pt.y - prev_pt.y, pt.x - prev_pt.x)
                else:
                    angle = 0.0
                qz = math.sin(angle/2.0)
                qw = math.cos(angle/2.0)
                best_point = PointWrapper(pt.x, pt.y, pt.z, qz, qw)
    return best_point

# load_scenario_files: Loads JSON scenario files from a folder.
def load_scenario_files(folder_path, custom_numbers=None):
    scenario_files = []
    if custom_numbers is not None:
        for num in custom_numbers:
            filename = os.path.join(folder_path, f"scene_{num:04d}.json")
            if os.path.isfile(filename):
                scenario_files.append(filename)
            else:
                print(f"File {filename} does not exist. Skipping.")
    else:
        all_files = os.listdir(folder_path)
        for f in all_files:
            if f.startswith("scene_") and f.endswith(".json"):
                try:
                    num_str = f[len("scene_"):-len(".json")]
                    num = int(num_str)
                    scenario_files.append((num, os.path.join(folder_path, f)))
                except ValueError:
                    print(f"Could not extract valid number from {f}.")
        scenario_files.sort(key=lambda x: x[0])
        scenario_files = [item[1] for item in scenario_files]
    return scenario_files

# load_waypoints_from_scenario: Loads advanced surrogate waypoints from a JSON file.
def load_waypoints_from_scenario(json_file):
    with open(json_file, "r") as f:
        data = json.load(f)
    past_sur = data.get("past", [])
    if len(past_sur) < 2:
        print(f"{json_file}: 'past' field missing second element.")
        past_sur_data = []
    else:
        past_sur_data = past_sur[1][1:]
    fut_adv = data.get("fut_adv", [])
    if len(fut_adv) < 2:
        print(f"{json_file}: 'fut_adv' field missing second element.")
        fut_adv_data = []
    else:
        fut_adv_data = fut_adv[1]
    return past_sur_data + fut_adv_data

# load_init_info_for_json: Loads initialization info from the corresponding Excel file.
def load_init_info_for_json(json_file, folder_path):
    base = os.path.basename(json_file)
    try:
        num_str = base[len("scene_"):-len(".json")]
        scene_num = int(num_str)
    except Exception as e:
        print(f"Error extracting scene number from {json_file}: {e}")
        return None
    excel_filename = os.path.join(folder_path, f"init_scenario_info_{scene_num:05d}.xlsx")
    if os.path.isfile(excel_filename):
        df = pd.read_excel(excel_filename)
        if len(df) > 0:
            row = df.iloc[0]
            info = {
                "sur_init_target_speed": float(row["sur_init_target_speed"]),
                "ego_init_target_speed": float(row["ego_init_target_speed"]),
                "ego_init_x": float(row["ego_init_x"]),
                "ego_init_y": float(row["ego_init_y"]),
                "ego_goal_x": float(row["ego_goal_x"]),
                "ego_goal_y": float(row["ego_goal_y"]),
                "sur_init_x": float(row["sur_init_x"]),
                "sur_init_y": float(row["sur_init_y"]),
                "sur_goal_x": float(row["sur_goal_x"]),
                "sur_goal_y": float(row["sur_goal_y"])
            }
            return scene_num, info
        else:
            print(f"No data in {excel_filename}.")
            return None
    else:
        print(f"Excel file {excel_filename} does not exist.")
        return None

# LaneFrenetConverter: Converts Cartesian coordinates to Frenet coordinates along a reference route.
class LaneFrenetConverter:
    def __init__(self, route_points):
        """
        route_points: List of (x, y, z) points along the reference lane.
        """
        self.route_points = route_points
        self.wpts = np.array([[pt[0], pt[1]] for pt in route_points])
        # Remove duplicate last point if the route is cyclic.
        if np.allclose(self.wpts[0], self.wpts[-1], atol=1e-6):
            self.wpts = self.wpts[:-1]
            self.route_points = self.route_points[:-1]
        self.s_arr = self._compute_s_array()
        self.total_length = self.s_arr[-1]

    def _compute_s_array(self):
        s_arr = [0.0]
        for i in range(1, len(self.wpts)):
            dx = self.wpts[i][0] - self.wpts[i-1][0]
            dy = self.wpts[i][1] - self.wpts[i-1][1]
            s_arr.append(s_arr[-1] + np.hypot(dx, dy))
        return np.array(s_arr)

    def get_frenet(self, x, y):
        """
        Given (x, y), returns the Frenet coordinates (s, d) on the reference route.
        """
        min_dist = float('inf')
        s_closest, d_closest = 0.0, 0.0
        for i in range(len(self.wpts)-1):
            x1, y1 = self.wpts[i]
            x2, y2 = self.wpts[i+1]
            seg_vec = np.array([x2 - x1, y2 - y1])
            seg_len = np.hypot(seg_vec[0], seg_vec[1])
            if seg_len == 0:
                continue
            seg_unit_vec = seg_vec / seg_len
            point_vec = np.array([x - x1, y - y1])
            proj_len = np.dot(point_vec, seg_unit_vec)
            proj_len_clamped = np.clip(proj_len, 0.0, seg_len)
            proj_point = np.array([x1, y1]) + proj_len_clamped * seg_unit_vec
            dist = np.hypot(x - proj_point[0], y - proj_point[1])
            if dist < min_dist:
                min_dist = dist
                s_closest = self.s_arr[i] + proj_len_clamped
                d_closest = np.cross(seg_unit_vec, point_vec)
        return s_closest, d_closest

    def get_point_from_s(self, s_target):
        # Wrap around if s_target exceeds total_length.
        if s_target > self.total_length:
            s_target = s_target - self.total_length
        for i in range(len(self.s_arr)-1):
            if self.s_arr[i] <= s_target <= self.s_arr[i+1]:
                ratio = (s_target - self.s_arr[i]) / (self.s_arr[i+1] - self.s_arr[i])
                pt1 = self.route_points[i]
                pt2 = self.route_points[i+1]
                x = pt1[0] + ratio * (pt2[0] - pt1[0])
                y = pt1[1] + ratio * (pt2[1] - pt1[1])
                z = pt1[2] + ratio * (pt2[2] - pt1[2])
                dx = pt2[0] - pt1[0]
                dy = pt2[1] - pt1[1]
                angle = math.atan2(dy, dx)
                qz = math.sin(angle/2)
                qw = math.cos(angle/2)
                return x, y, z, qz, qw
        last = self.route_points[-1]
        return last[0], last[1], last[2], 0.0, 1.0

#############################################
# ReplayScenarioManager: Executes scenarios sequentially using JSON & Excel data.
#############################################
class ReplayScenarioManager(CompatibleNode):
    def __init__(self):
        super(ReplayScenarioManager, self).__init__("replay_scenario_manager")
        
        d = datetime.datetime.now()
        timestamp = "%04d%02d%02d_%02d%02d" % (d.year, d.month, d.day, d.hour, d.minute)
        self.folder = '/home/hj/Carla_HB/script/tracked_traj/' + str(timestamp) + '/'
        os.makedirs(self.folder, exist_ok=True)

        
        # Load OSM map
        self.osm_filename = '/home/hj/Carla_HB/script/map/HMCL_Racing_Odom_shifted.osm'
        self.map = self.load_map()
        
        # Publishers for spawn/goal poses, target speeds, advanced waypoints, scene ready flag, and keep driving flag.
        self.spawn_ego_pub = self.new_publisher(Pose, '/carla/ego_vehicle/control/set_transform', qos_profile=10)
        self.spawn_sur_pub = self.new_publisher(Pose, '/carla/hero1/control/set_transform', qos_profile=10)
        self.goal_ego_pub = self.new_publisher(PoseStamped, '/carla/ego_vehicle/goal', qos_profile=10)
        self.goal_sur_pub = self.new_publisher(PoseStamped, '/carla/hero1/goal', qos_profile=10)
        self.target_speed_ego_pub = self.new_publisher(Float64, '/carla/ego_vehicle/target_speed', 
                                                         qos_profile=QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.target_speed_sur_pub = self.new_publisher(Float64, '/carla/hero1/target_speed', 
                                                         qos_profile=QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.adv_waypoint_pub = self.new_publisher(Path, '/adv_sur_waypoint', qos_profile=10)
        self.scene_ready_pub = self.new_publisher(Bool, '/scenario_ready_flag', qos_profile=10)
        self.keep_driving_sur_pub = self.new_publisher(Bool, '/keep_driving_sur', 
                                                        qos_profile=QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        
        # Subscriptions for collision, simulation time, waypoints, and surrogate pose.
        self.is_col_sub = self.new_subscription(CarlaCollisionEvent, "/carla/ego_vehicle/collision", self.is_col_callback, qos_profile=10)
        self.carla_sim_time_sub = self.new_subscription(Float64, '/carla/sim_time', self.carla_sim_time_callback, qos_profile=10)
        self.sur_waypoint_sub = self.new_subscription(Path, '/carla/hero1/waypoints', self.sur_waypoint_callback, qos_profile=10)
        self.ego_waypoint_sub = self.new_subscription(Path, '/carla/ego_vehicle/waypoints', self.ego_waypoint_callback, qos_profile=10)
        
        self.sur_pose_sub = self.new_subscription(Odometry, '/carla/hero1/odometry', self.sur_pose_callback, qos_profile=10)
        self.ego_pose_sub = self.new_subscription(Odometry, '/carla/ego_vehicle/odometry', self.ego_pose_callback, qos_profile=10)
        
        # Initialize state variables
        self.scenario_started = False
        self.collision = False
        self.is_col = 0
        self.goal_set = False
        self.spawn_check = False
        self.carla_sim_time = 0.0
        self.start = self.get_clock().now()
        self.now = 0.0
        self.dt = 0.0
        self.adv_sur_goal = Pose()
        self.keep_driving_sur = False
        self.initialization_done = False
        # Collision counter for stacking collisions
        self.collision_count = 0
        
        # Variables for surrogate current pose (updated in callback)
        self.sur_x = 0.0
        self.sur_y = 0.0
        self.sur_z = 0.0
        
        self.ego_x = 0.0
        self.ego_y = 0.0
        self.ego_z = 0.0
        
        self.iteration_num = 1
        
        # self.t_list = []
        # self.ego_x_list = []
        # self.ego_y_list = []
        # self.ego_z_list = []
        # self.ego_ox_list = []
        # self.ego_oy_list = []
        # self.ego_oz_list = []
        # self.ego_ow_list = []

        # self.sur_x_list = []
        # self.sur_y_list = []
        # self.sur_z_list = []
        # self.sur_ox_list = []
        # self.sur_oy_list = []
        # self.sur_oz_list = []
        # self.sur_ow_list = []
    
        # self.is_col_list = []
        # self.scene_info = []
        
        self.t_list = []
        self.ego_x_list = []
        self.ego_y_list = []
        self.ego_z_list = []
        self.ego_ox_list = []
        self.ego_oy_list = []
        self.ego_oz_list = []
        self.ego_ow_list = []
        self.ego_tlx_list = []
        self.ego_tly_list = []
        self.ego_tlz_list = []
        self.ego_tax_list = []
        self.ego_tay_list = []
        self.ego_taz_list = []
        self.sur_x_list = []
        self.sur_y_list = []
        self.sur_z_list = []
        self.sur_ox_list = []
        self.sur_oy_list = []
        self.sur_oz_list = []
        self.sur_ow_list = []
        self.sur_tlx_list = []
        self.sur_tly_list = []
        self.sur_tlz_list = []
        self.sur_tax_list = []
        self.sur_tay_list = []
        self.sur_taz_list = []
        self.is_col_list = []
        self.col_case = []
        self.scene_info = []
        
        
        # Variable to store the last advanced waypoint point (x, y)
        self.adv_last_point = None
        # List to store advanced surrogate waypoints (for extension)
        self.adv_waypoints_list = []
        
        self.sur_waypoint_loaded = False
        self.ego_waypoint_loaded = False
        self.both_waypoint_loaded = False
        
        self.max_sim_time = 12.0
        
        # Load scenario data from JSON and Excel
        self.scenarios = []
        self.scenario_folder = '/home/hj/Carla_HB/script/adv_scenario/20250214_1526_from_10_to_15'
        self.init_info_folder = '/home/hj/Carla_HB/script/racing-scenarios/20250214_1526_from_10_to_15'
        
        # self.scenario_folder = '/home/hj/Carla_HB/script/adv_scenario/20250214_1626_from_15_to_20'
        # self.init_info_folder = '/home/hj/Carla_HB/script/racing-scenarios/20250214_1626_from_15_to_20'
        
        # self.scenario_folder = '/home/hj/Carla_HB/script/adv_scenario/20250214_1643_from_20_to_25'
        # self.init_info_folder = '/home/hj/Carla_HB/script/racing-scenarios/20250214_1643_from_20_to_25'
        
        # self.scenario_folder = '/home/hj/Carla_HB/script/adv_scenario/20250214_2017_from_25_to_30'
        # self.init_info_folder = '/home/hj/Carla_HB/script/racing-scenarios/20250214_2017_from_25_to_30'
        
        # custom_numbers = None
        # custom_numbers = []
        
        # self.scenario_folder = '/home/hj/Carla_HB/script/racing-scenarios/20250214_1526_from_10_to_15'
        # self.init_info_folder = '/home/hj/Carla_HB/script/racing-scenarios/20250214_1526_from_10_to_15'
        
        same_scene = 78
        
        
        
        custom_numbers = [same_scene,same_scene,same_scene,same_scene,same_scene]
        
        json_files = load_scenario_files(self.scenario_folder, custom_numbers)
        for jf in json_files:
            result = load_init_info_for_json(jf, self.init_info_folder)
            if result is not None:
                scene_num, info = result
                adv_waypoints = load_waypoints_from_scenario(jf)
                self.scenarios.append({
                    'scene_num': scene_num,
                    'json_file': jf,
                    'init_info': info,
                    'adv_waypoints': adv_waypoints
                })
        self.scenarios.sort(key=lambda x: x['scene_num'])
        self.current_scenario_index = 0
        
        # Default target speeds (will be updated by init info)
        self.ego_target_speed = 0.0
        self.sur_target_speed = 0.0
        self.original_adv_waypoints_count = 0
        
        # Build global candidate point list from the reference route (relation 1->2 only)
        self.ref_frenet, self.point_list = self.build_point_list()

        # Timer for the scenario loop
        self.timer = self.create_timer(0.01, self.run_scenario)
        
        self.loginfo("ReplayScenarioManager initialized. Each scenario's init/goal and advanced waypoints will be published once.")
    
    def load_map(self):
        proj = lanelet2.projection.UtmProjector(Origin(35.6475476, 128.4026479))
        laneletmap = lanelet2.io.load(self.osm_filename, proj)
        return laneletmap
    
    def sur_waypoint_callback(self, msg):
        self.sur_waypoint_loaded = True
        
    def ego_waypoint_callback(self, msg):
        self.ego_waypoint_loaded = True
        
    def carla_sim_time_callback(self, msg):
        self.carla_sim_time = msg.data
        
    def sur_pose_callback(self, msg):
        
        # self.sur_x = msg.pose.pose.position.x
        # self.sur_y = msg.pose.pose.position.y
        # self.sur_z = msg.pose.pose.position.z
        # self.sur_ox = msg.pose.pose.orientation.x
        # self.sur_oy = msg.pose.pose.orientation.y
        # self.sur_oz = msg.pose.pose.orientation.z
        # self.sur_ow = msg.pose.pose.orientation.w
        
        self.ego_x = msg.pose.pose.position.x
        self.ego_y = msg.pose.pose.position.y
        self.ego_z = msg.pose.pose.position.z
        self.ego_ox = msg.pose.pose.orientation.x
        self.ego_oy = msg.pose.pose.orientation.y
        self.ego_oz = msg.pose.pose.orientation.z
        self.ego_ow = msg.pose.pose.orientation.w
        self.ego_tlx = msg.twist.twist.linear.x
        self.ego_tly = msg.twist.twist.linear.y
        self.ego_tlz = msg.twist.twist.linear.z
        self.ego_tax = msg.twist.twist.angular.x
        self.ego_tay = msg.twist.twist.angular.y
        self.ego_taz = msg.twist.twist.angular.z
        
    def ego_pose_callback(self, msg):
        
        # self.ego_x = msg.pose.pose.position.x
        # self.ego_y = msg.pose.pose.position.y
        # self.ego_z = msg.pose.pose.position.z
        # self.ego_ox = msg.pose.pose.orientation.x
        # self.ego_oy = msg.pose.pose.orientation.y
        # self.ego_oz = msg.pose.pose.orientation.z
        # self.ego_ow = msg.pose.pose.orientation.w
        
        self.sur_x = msg.pose.pose.position.x
        self.sur_y = msg.pose.pose.position.y
        self.sur_z = msg.pose.pose.position.z
        self.sur_ox = msg.pose.pose.orientation.x
        self.sur_oy = msg.pose.pose.orientation.y
        self.sur_oz = msg.pose.pose.orientation.z
        self.sur_ow = msg.pose.pose.orientation.w
        self.sur_tlx = msg.twist.twist.linear.x
        self.sur_tly = msg.twist.twist.linear.y
        self.sur_tlz = msg.twist.twist.linear.z
        self.sur_tax = msg.twist.twist.angular.x
        self.sur_tay = msg.twist.twist.angular.y
        self.sur_taz = msg.twist.twist.angular.z
        
    # Updated collision callback: Increase collision_count on each collision.
    def is_col_callback(self, msg):
        
        self.is_col = 1
        self.collision_count += 1
        self.loginfo(f"Collision detected! Count: {self.collision_count}")
    
    #############################################
    # build_point_list: Build a candidate point list from the reference route (relation 1->2)
    #############################################
    def build_point_list(self):

        ll = self.map.laneletLayer

        traffic_rules = lanelet2.traffic_rules.create(
            lanelet2.traffic_rules.Locations.Germany,
            lanelet2.traffic_rules.Participants.Vehicle
        )
        routing_cost = RoutingCostTravelTime(1.0, 0.0)
        routing_graph = RoutingGraph(self.map, traffic_rules, [routing_cost])

        init_id = 1
        target_id = [2, 4]
        naver_ll = [init_id, 3]
        in_ll = []
        out_ll = []

        for idx in range(2):
            tmp_list = []
            tmp_list.append(ll[naver_ll[idx]].id)
            successors = routing_graph.following(ll[naver_ll[idx]])
            tmp_list.append(successors[0].id)
            while successors[0].id != target_id[idx]:
                successors = routing_graph.following(ll[successors[0].id])
                tmp_list.append(successors[0].id)
            tmp_list.pop()  # Remove the last (target) lane id from the path
            if idx == 0:
                in_ll = tmp_list   # This is the relation 1→2 route (reference route)
            elif idx == 1:
                out_ll = tmp_list
                # This route (relation 3→4) is used only for init/goal

        ll_total = [in_ll, out_ll]
        in_cl = []
        out_cl = []
        cl_total = [in_cl, out_cl]

        print("ll_total:", ll_total)
        print("cl_total (empty):", cl_total)

        for ll_idx in range(len(ll_total)):
            for idx in ll_total[ll_idx]:
                cl = ll[idx].centerline
                for pt in cl:
                    cl_total[ll_idx].append([idx, pt.x, pt.y, pt.z])
            # Append the first point again to make the route cyclic  
            cl_total[ll_idx].append([
                ll_total[ll_idx][0],
                ll[ll_total[ll_idx][0]].centerline[0].x,
                ll[ll_total[ll_idx][0]].centerline[0].y,
                ll[ll_total[ll_idx][0]].centerline[0].z
            ])

        in_f = [cl_total[0][0]]  # Only for the reference route (relation 1→2)
        out_f = [cl_total[1][0]]
        f_total = [in_f, out_f]

        for f_idx in range(len(f_total)):
            for pt_idx in range(len(cl_total[f_idx]) - 1):
                l1 = cl_total[f_idx][pt_idx]
                l2 = cl_total[f_idx][(pt_idx + 1) % len(cl_total[f_idx])]
                p1 = np.array(l1[1:4])
                p2 = np.array(l2[1:4])
                d = np.linalg.norm(p2 - p1)
                if d > 0.01:
                    d_v = p2 - p1
                    d_v /= np.linalg.norm(d_v)
                    angle = np.arccos(np.dot(d_v, [1, 0, 0]))
                    axis = np.cross([1, 0, 0], d_v)
                    axis /= np.linalg.norm(axis)
                    ow = np.cos(angle / 2)
                    oz = axis[2] * np.sin(angle / 2)
                    l1.append(oz)
                    l1.append(ow)
                    if l1 not in f_total[f_idx]:
                        f_total[f_idx].append(l1)

        for f_idx in range(len(f_total)):
            del f_total[f_idx][0]

        # Build GA point list from both routes (first: reference, second: init/goal)
        point_list = []
        for f_idx in range(len(f_total)):
            mon_max = len(f_total[f_idx])
            ref_idx = 0
            mon_idx = 0
            point_list.append(
                pt_GA(
                    f_total[f_idx][0][1],  # x
                    f_total[f_idx][0][2],  # y
                    f_total[f_idx][0][3],  # z
                    f_total[f_idx][0][4],  # oz
                    f_total[f_idx][0][5],  # ow
                    f_total[f_idx][0][0]   # lane id
                )
            )
            while mon_idx < mon_max:
                l1 = f_total[f_idx][ref_idx]
                l2 = f_total[f_idx][mon_idx]
                p1 = np.array(l1[1:4])
                p2 = np.array(l2[1:4])
                d = np.linalg.norm(p2 - p1)
                if d > 5:
                    point_list.append(
                        pt_GA(
                            f_total[f_idx][mon_idx][1],
                            f_total[f_idx][mon_idx][2],
                            f_total[f_idx][mon_idx][3],
                            f_total[f_idx][mon_idx][4],
                            f_total[f_idx][mon_idx][5],
                            f_total[f_idx][mon_idx][0]
                        )
                    )
                    ref_idx = mon_idx
                else:
                    mon_idx += 1
                    
        ref_route_points = []
        for pt in f_total[0]:
            # Each pt: [lane id, x, y, z, oz, ow]
            ref_route_points.append((pt[1], pt[2], pt[3]))
        # Create a global reference Frenet converter for the relation 1->2 route
        ref_frenet = LaneFrenetConverter(ref_route_points)

        # Precompute Frenet coordinates for each GA point
        for pt in point_list:
            s_val, d_val = ref_frenet.get_frenet(pt.xyz()[0], pt.xyz()[1])
            pt.s_val = s_val
            pt.d_val = d_val

        return ref_frenet, point_list
                    
    #############################################
    # extend_adv_waypoints: Extend the advanced surrogate waypoint list by adding
    # additional waypoints along the lane for a 200m extension.
    #############################################
    def extend_adv_waypoints(self):
        if self.adv_last_point is None:
            return
        # Get the Frenet coordinates of the last adv waypoint
        s_adv, d_adv = self.ref_frenet.get_frenet(self.adv_last_point[0], self.adv_last_point[1])
        s_target = s_adv + 200.0  # Extend by 200 meters
        new_waypoints = []
        step = 1.0  # 1m interval between waypoints
        tolerance_s = 5.0  # Tolerance for s matching
        tolerance_d = 1.0  # Tolerance for d matching
        for s in np.arange(s_adv + step, s_target + step, step):
            candidate = None
            min_d_diff = float('inf')
            for pt in self.point_list:
                if abs(pt.s_val - s) < tolerance_s:
                    d_diff = abs(pt.d_val - d_adv)
                    if d_diff < min_d_diff and d_diff < tolerance_d:
                        min_d_diff = d_diff
                        candidate = pt
            if candidate is None:
                # If no candidate is found, interpolate from the reference route
                x, y, z, qz, qw = self.ref_frenet.get_point_from_s(s)
            else:
                x, y, z = candidate.xyz()
                _, _, _, qz, qw = self.ref_frenet.get_point_from_s(s)
            p = PoseStamped()
            p.header.stamp = self.get_clock().now().to_msg()
            p.header.frame_id = "map"
            p.pose.position.x = x
            p.pose.position.y = y
            p.pose.position.z = z + 0.3
            p.pose.orientation.x = 0.0
            p.pose.orientation.y = 0.0
            p.pose.orientation.z = qz
            p.pose.orientation.w = qw
            new_waypoints.append(p)
        # Extend the existing adv waypoint list with the new waypoints
        self.adv_waypoints_list.extend(new_waypoints)
        # Update the last adv waypoint
        last_wp = new_waypoints[-1]
        self.adv_last_point = (last_wp.pose.position.x, last_wp.pose.position.y)
    
    def set_initial_scenario(self):
        # Set up spawn/goal poses using Excel init info and publish advanced surrogate waypoints
        current = self.scenarios[self.current_scenario_index]
        info = current['init_info']
        
        ego_init_point = get_nearest_point_from_osm(self.map, info['ego_init_x'], info['ego_init_y'])
        ego_goal_point = get_nearest_point_from_osm(self.map, info['ego_goal_x'], info['ego_goal_y'])
        sur_init_point = get_nearest_point_from_osm(self.map, info['sur_init_x'], info['sur_init_y'])
        sur_goal_point = get_nearest_point_from_osm(self.map, info['sur_goal_x'], info['sur_goal_y'])
        
        # Publish advanced surrogate waypoints loaded from JSON
        adv_path = Path()
        adv_path.header.stamp = self.get_clock().now().to_msg()
        adv_path.header.frame_id = "map"
        for wp in current['adv_waypoints']:
            p = PoseStamped()
            p.header.stamp = self.get_clock().now().to_msg()
            p.header.frame_id = "map"
            p.pose.position.x = wp[0]
            p.pose.position.y = wp[1]
            p.pose.position.z = wp[2] + 0.3
            p.pose.orientation.x = 0.0
            p.pose.orientation.y = 0.0
            p.pose.orientation.z = 0.0
            p.pose.orientation.w = 1.0
            adv_path.poses.append(p)
        if adv_path.poses:
            last_pose = adv_path.poses[-1]
            self.adv_last_point = (last_pose.pose.position.x, last_pose.pose.position.y)
        # Save the original advanced waypoints count before extending
        self.adv_waypoints_list = adv_path.poses.copy()
        self.original_adv_waypoints_count = len(adv_path.poses)
        self.extend_adv_waypoints()  # Extend the route by 200m
        adv_path.poses = self.adv_waypoints_list
        self.adv_waypoint_pub.publish(adv_path)
                
        # Setup spawn and goal poses for ego and surrogate vehicles
        self.ego_init = Pose()
        self.ego_init.position.x = ego_init_point.pt()[0]
        self.ego_init.position.y = ego_init_point.pt()[1]
        self.ego_init.position.z = ego_init_point.pt()[2] + 0.3
        self.ego_init.orientation.x = 0.0
        self.ego_init.orientation.y = 0.0
        self.ego_init.orientation.z = ego_init_point.pt()[3]
        self.ego_init.orientation.w = ego_init_point.pt()[4]
        
        self.ego_goal = Pose()
        self.ego_goal.position.x = ego_goal_point.pt()[0]
        self.ego_goal.position.y = ego_goal_point.pt()[1]
        self.ego_goal.position.z = ego_goal_point.pt()[2] + 0.3
        self.ego_goal.orientation.x = 0.0
        self.ego_goal.orientation.y = 0.0
        self.ego_goal.orientation.z = ego_goal_point.pt()[3]
        self.ego_goal.orientation.w = ego_goal_point.pt()[4]
        
        self.sur_init = Pose()
        self.sur_init.position.x = sur_init_point.pt()[0]
        self.sur_init.position.y = sur_init_point.pt()[1]
        self.sur_init.position.z = sur_init_point.pt()[2] + 0.3
        self.sur_init.orientation.x = 0.0
        self.sur_init.orientation.y = 0.0
        self.sur_init.orientation.z = sur_init_point.pt()[3]
        self.sur_init.orientation.w = sur_init_point.pt()[4]
        
        self.sur_goal = Pose()
        self.sur_goal.position.x = sur_goal_point.pt()[0]
        self.sur_goal.position.y = sur_goal_point.pt()[1]
        self.sur_goal.position.z = sur_goal_point.pt()[2] + 0.3
        self.sur_goal.orientation.x = 0.0
        self.sur_goal.orientation.y = 0.0
        self.sur_goal.orientation.z = sur_goal_point.pt()[3]
        self.sur_goal.orientation.w = sur_goal_point.pt()[4]
        
        self.spawn_ego_pub.publish(self.ego_init)
        self.spawn_sur_pub.publish(self.sur_init)
        ego_goal_msg = PoseStamped()
        ego_goal_msg.header.stamp = self.get_clock().now().to_msg()
        ego_goal_msg.header.frame_id = "map"
        ego_goal_msg.pose = self.ego_goal
        self.goal_ego_pub.publish(ego_goal_msg)
        sur_goal_msg = PoseStamped()
        sur_goal_msg.header.stamp = self.get_clock().now().to_msg()
        sur_goal_msg.header.frame_id = "map"
        sur_goal_msg.pose = self.sur_goal
        
        keep_driving_sur_msg = Bool()
        keep_driving_sur_msg.data = self.keep_driving_sur
        self.keep_driving_sur_pub.publish(keep_driving_sur_msg)
        self.goal_sur_pub.publish(sur_goal_msg)
        
        self.ego_target_speed = info['ego_init_target_speed']
        self.sur_target_speed = info['sur_init_target_speed']
        
        self.spawn_check = True
        self.goal_set = True
        
        self.is_col = 0
        
        time.sleep(2.0)
        

    def publish_target_speed(self):
        """
        Publish target speeds for ego and surrogate vehicles.
        For the surrogate:
        - For the original advanced waypoints, calculate the instantaneous speed based on
            the Euclidean distance between consecutive waypoints (assuming a 0.5-second interval).
        - For the extended waypoints appended later, use a fixed speed.
        """
        ego_speed_msg = Float64()
        sur_speed_msg = Float64()
        
        # Stop vehicles if scenario hasn't started, a collision occurred, or max simulation time exceeded
        if (not self.scenario_started) or self.collision or (self.now > self.max_sim_time):
            ego_speed_msg.data = 0.0
            sur_speed_msg.data = 0.0
        else:
            # Use predefined target speed for the ego vehicle
            ego_speed_msg.data = self.ego_target_speed
            # Compute the index corresponding to the current simulation time (assuming 0.5 s intervals)
            idx = int(self.now / 0.5)
            if self.adv_waypoints_list and (idx < len(self.adv_waypoints_list) - 1):
                # For original advanced waypoints, calculate instantaneous speed
                if idx < self.original_adv_waypoints_count - 1:
                    current_wp = self.adv_waypoints_list[idx]
                    next_wp = self.adv_waypoints_list[idx + 1]
                    dx = next_wp.pose.position.x - current_wp.pose.position.x
                    dy = next_wp.pose.position.y - current_wp.pose.position.y
                    # Compute Euclidean distance between consecutive waypoints
                    distance = math.sqrt(dx * dx + dy * dy)
                    # Instantaneous speed (m/s) = distance / time interval (0.5 s)
                    instantaneous_speed = distance / 0.5
                    sur_speed_msg.data = instantaneous_speed
                else:
                    # For extended waypoints, use a fixed surrogate target speed
                    sur_speed_msg.data = self.sur_target_speed
            else:
                # Fallback: use the fixed surrogate target speed
                sur_speed_msg.data = self.sur_target_speed

        self.target_speed_ego_pub.publish(ego_speed_msg)
        self.target_speed_sur_pub.publish(sur_speed_msg)
        
    #############################################
    # run_scenario: Main loop that updates simulation time, checks conditions,
    # and publishes target speeds.
    #############################################
    # def run_scenario(self):
    #     # Wait for initialization to complete before processing

    #     if not self.goal_set:
    #         self.set_initial_scenario()
        
    #     if self.sur_waypoint_loaded and self.ego_waypoint_loaded:
    #         self.both_waypoint_loaded = True
    #     else:
    #         self.both_waypoint_loaded = False
            
    #     if not self.scenario_started and self.goal_set and self.both_waypoint_loaded and self.spawn_check:
    #         self.scenario_started = True
    #         self.start = self.carla_sim_time
        
    #     if self.scenario_started and self.both_waypoint_loaded:
    #         prev = self.now
    #         self.now = self.carla_sim_time - self.start
            
    #         if math.floor(prev/0.5) == math.floor(self.now/0.5):
    #             return
    #         else:
    #             pass
            
            
    #         self.publish_target_speed()
    #     else:
    #         ego_speed_msg = Float64()
    #         sur_speed_msg = Float64()
    #         ego_speed_msg.data = 0.0
    #         sur_speed_msg.data = 0.0
    #         self.target_speed_ego_pub.publish(ego_speed_msg)
    #         self.target_speed_sur_pub.publish(sur_speed_msg)
        
    #     ready_msg = Bool()
    #     ready_msg.data = self.goal_set
    #     self.scene_ready_pub.publish(ready_msg)
        
    #     if self.scenario_started:
            
    #         self.t_list.append(round(self.now,1))
    #         self.ego_x_list.append(self.ego_x)
    #         self.ego_y_list.append(self.ego_y)
    #         self.ego_z_list.append(self.ego_z)
    #         self.ego_ox_list.append(self.ego_ox)
    #         self.ego_oy_list.append(self.ego_oy)
    #         self.ego_oz_list.append(self.ego_oz)
    #         self.ego_ow_list.append(self.ego_ow)
    #         self.sur_x_list.append(self.sur_x)
    #         self.sur_y_list.append(self.sur_y)
    #         self.sur_z_list.append(self.sur_z)
    #         self.sur_ox_list.append(self.sur_ox)
    #         self.sur_oy_list.append(self.sur_oy)
    #         self.sur_oz_list.append(self.sur_oz)
    #         self.sur_ow_list.append(self.sur_ow)
    #         self.is_col_list.append(self.is_col)
            
    #         self.is_col = 0
            
        
    #     # If collision count is 3 or more, or timeout occurs, reset the scenario.
    #     # if (self.scenario_started and self.collision and self.collision_count >= 3) or (self.now > self.max_sim_time):
    #     if (self.scenario_started) and (self.now > self.max_sim_time):
    #         self.loginfo("Scenario finished. Resetting for next scenario.")
                

    #         if len(self.t_list) > 8:
    #             data = pd.DataFrame([self.ego_x_list, self.ego_y_list, self.ego_z_list, self.ego_ox_list, self.ego_oy_list, self.ego_oz_list, self.ego_ow_list, self.sur_x_list, self.sur_y_list, self.sur_z_list, self.sur_ox_list, self.sur_oy_list, self.sur_oz_list, self.sur_ow_list, self.is_col_list],
    #                                 index=['ego_x', 'ego_y', 'ego_z', 'ego_ox', 'ego_oy', 'ego_oz', 'ego_ow', 'sur_x', 'sur_y', 'sur_z', 'sur_ox', 'sur_oy', 'sur_oz', 'sur_ow', 'is_col'],
    #                                 columns=self.t_list)
    #             data = data.transpose()
    #             data.to_excel(self.folder+'tracked_traj_'+ '%05d'%(self.iteration_num)+'.xlsx', sheet_name = 'tracked_traj')
    #             self.iteration_num += 1 
                
    #         self.t_list = []
    #         self.ego_x_list = []
    #         self.ego_y_list = []
    #         self.ego_z_list = []
    #         self.ego_ox_list = []
    #         self.ego_oy_list = []
    #         self.ego_oz_list = []
    #         self.ego_ow_list = []
    #         self.sur_x_list = []
    #         self.sur_y_list = []
    #         self.sur_z_list = []
    #         self.sur_ox_list = []
    #         self.sur_oy_list = []
    #         self.sur_oz_list = []
    #         self.sur_ow_list = []
    #         self.is_col_list = []
            
    #         self.ego_waypoint_loaded = False
    #         self.sur_waypoint_loaded = False
    #         self.scenario_started = False
    #         self.goal_set = False
    #         self.spawn_check = False
    #         self.collision = False
    #         self.collision_count = 0  # Reset collision count
    #         self.now = 0.0
    #         self.is_col = 0
            
    #         self.current_scenario_index += 1
    #         if self.current_scenario_index >= len(self.scenarios):
    #             self.loginfo("All scenarios completed.")
    #             roscomp.shutdown()
    #         else:
    #             self.loginfo(f"Switching to scenario {self.scenarios[self.current_scenario_index]['scene_num']}.")
    #         time.sleep(1.5)
    
    def run_scenario(self):
        # Wait for initialization to complete before processing

        if not self.goal_set:
            self.set_initial_scenario()
        
        if self.sur_waypoint_loaded and self.ego_waypoint_loaded:
            self.both_waypoint_loaded = True
        else:
            self.both_waypoint_loaded = False
            
        if not self.scenario_started and self.goal_set and self.both_waypoint_loaded and self.spawn_check:
            self.scenario_started = True
            self.start = self.carla_sim_time
        
        if self.scenario_started and self.both_waypoint_loaded:
            prev = self.now
            self.now = self.carla_sim_time - self.start
            
            if math.floor(prev/0.5) == math.floor(self.now/0.5):
                return
            else:
                pass
            
            
            self.publish_target_speed()
        else:
            ego_speed_msg = Float64()
            sur_speed_msg = Float64()
            ego_speed_msg.data = 0.0
            sur_speed_msg.data = 0.0
            self.target_speed_ego_pub.publish(ego_speed_msg)
            self.target_speed_sur_pub.publish(sur_speed_msg)
        
        ready_msg = Bool()
        ready_msg.data = self.goal_set
        self.scene_ready_pub.publish(ready_msg)
        
        if self.scenario_started:
            
            self.t_list.append(round(self.now,1))
            self.ego_x_list.append(self.ego_x)
            self.ego_y_list.append(self.ego_y)
            self.ego_z_list.append(self.ego_z)
            self.ego_ox_list.append(self.ego_ox)
            self.ego_oy_list.append(self.ego_oy)
            self.ego_oz_list.append(self.ego_oz)
            self.ego_ow_list.append(self.ego_ow)
            self.ego_tlx_list.append(self.ego_tlx)
            self.ego_tly_list.append(self.ego_tly)
            self.ego_tlz_list.append(self.ego_tlz)
            self.ego_tax_list.append(self.ego_tax)
            self.ego_tay_list.append(self.ego_tay)
            self.ego_taz_list.append(self.ego_taz)
            self.sur_x_list.append(self.sur_x)
            self.sur_y_list.append(self.sur_y)
            self.sur_z_list.append(self.sur_z)
            self.sur_ox_list.append(self.sur_ox)
            self.sur_oy_list.append(self.sur_oy)
            self.sur_oz_list.append(self.sur_oz)
            self.sur_ow_list.append(self.sur_ow)
            self.sur_tlx_list.append(self.sur_tlx)
            self.sur_tly_list.append(self.sur_tly)
            self.sur_tlz_list.append(self.sur_tlz)
            self.sur_tax_list.append(self.sur_tax)
            self.sur_tay_list.append(self.sur_tay)
            self.sur_taz_list.append(self.sur_taz)
            self.is_col_list.append(self.is_col)
        
        # If collision count is 3 or more, or timeout occurs, reset the scenario.
        # if (self.scenario_started and self.collision and self.collision_count >= 3) or (self.now > self.max_sim_time):
        if (self.scenario_started) and (self.now > self.max_sim_time):
            self.loginfo("Scenario finished. Resetting for next scenario.")
                

            if len(self.t_list) > 8:
                # data = pd.DataFrame([self.ego_x_list, self.ego_y_list, self.ego_z_list, self.ego_ox_list, self.ego_oy_list, self.ego_oz_list, self.ego_ow_list, self.sur_x_list, self.sur_y_list, self.sur_z_list, self.sur_ox_list, self.sur_oy_list, self.sur_oz_list, self.sur_ow_list, self.is_col_list],
                #                     index=['ego_x', 'ego_y', 'ego_z', 'ego_ox', 'ego_oy', 'ego_oz', 'ego_ow', 'sur_x', 'sur_y', 'sur_z', 'sur_ox', 'sur_oy', 'sur_oz', 'sur_ow', 'is_col'],
                #                     columns=self.t_list)
                # data = data.transpose()
                # data.to_excel(self.folder+'tracked_traj_'+ '%05d'%(self.iteration_num)+'.xlsx', sheet_name = 'tracked_traj')
                
                data = pd.DataFrame([self.ego_x_list, self.ego_y_list, self.ego_z_list, self.ego_ox_list, self.ego_oy_list, self.ego_oz_list, self.ego_ow_list, self.ego_tlx_list, self.ego_tly_list, self.ego_tlz_list, self.ego_tax_list, self.ego_tay_list, self.ego_taz_list, self.sur_x_list, self.sur_y_list, self.sur_z_list, self.sur_ox_list, self.sur_oy_list, self.sur_oz_list, self.sur_ow_list, self.sur_tlx_list, self.sur_tly_list, self.sur_tlz_list, self.sur_tax_list, self.sur_tay_list, self.sur_taz_list, self.is_col_list],
                                    index=['ego_x', 'ego_y', 'ego_z', 'ego_ox', 'ego_oy', 'ego_oz', 'ego_ow', 'ego_tlx', 'ego_tly', 'ego_tlz', 'ego_tax', 'ego_tay', 'ego_taz', 'sur_x', 'sur_y', 'sur_z', 'sur_ox', 'sur_oy', 'sur_oz', 'sur_ow', 'sur_tlx', 'sur_tly', 'sur_tlz', 'sur_tax', 'sur_tay', 'sur_taz', 'is_col'],
                                    columns=self.t_list)
                data = data.transpose()
                data.to_excel(self.folder+'driving_data_scenario_'+ '%05d'%(self.iteration_num)+'.xlsx', sheet_name = 'driving_data')
                self.iteration_num += 1 
                
            # self.t_list = []
            # self.ego_x_list = []
            # self.ego_y_list = []
            # self.ego_z_list = []
            # self.ego_ox_list = []
            # self.ego_oy_list = []
            # self.ego_oz_list = []
            # self.ego_ow_list = []
            # self.sur_x_list = []
            # self.sur_y_list = []
            # self.sur_z_list = []
            # self.sur_ox_list = []
            # self.sur_oy_list = []
            # self.sur_oz_list = []
            # self.sur_ow_list = []
            # self.is_col_list = []
            
            self.t_list = []
            self.ego_x_list = []
            self.ego_y_list = []
            self.ego_z_list = []
            self.ego_ox_list = []
            self.ego_oy_list = []
            self.ego_oz_list = []
            self.ego_ow_list = []
            self.ego_tlx_list = []
            self.ego_tly_list = []
            self.ego_tlz_list = []
            self.ego_tax_list = []
            self.ego_tay_list = []
            self.ego_taz_list = []
            self.sur_x_list = []
            self.sur_y_list = []
            self.sur_z_list = []
            self.sur_ox_list = []
            self.sur_oy_list = []
            self.sur_oz_list = []
            self.sur_ow_list = []
            self.sur_tlx_list = []
            self.sur_tly_list = []
            self.sur_tlz_list = []
            self.sur_tax_list = []
            self.sur_tay_list = []
            self.sur_taz_list = []
            self.is_col_list = []
            self.col_case = []
            self.scene_info = []
            
            
            self.ego_waypoint_loaded = False
            self.sur_waypoint_loaded = False
            self.scenario_started = False
            self.goal_set = False
            self.spawn_check = False
            self.collision = False
            self.collision_count = 0  # Reset collision count
            self.now = 0.0
            self.is_col = 0
            
            self.current_scenario_index += 1
            if self.current_scenario_index >= len(self.scenarios):
                self.loginfo("All scenarios completed.")
                roscomp.shutdown()
            else:
                self.loginfo(f"Switching to scenario {self.scenarios[self.current_scenario_index]['scene_num']}.")
            time.sleep(1.5)
    
def main():
    roscomp.init('replay_scenario_manager')
    scenario_manager = ReplayScenarioManager()
    scenario_manager.spin()
    roscomp.shutdown()

if __name__ == "__main__":
    main()
