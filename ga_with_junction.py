#!/usr/bin/env python3
import lanelet2
from lanelet2.core import LaneletMap
from lanelet2.io import load, Origin
from lanelet2.routing import RoutingGraph, RoutingCostTravelTime
import numpy as np
import xml.etree.ElementTree as ET
from shapely.geometry import Point, LineString, Polygon, box
import random
import pickle
import copy
import carla
import time
import math
from pt_GA import pt_GA  # Assumed to be defined elsewhere

# ==============================================================================
# 1. CONSTANTS & GLOBAL SETUP
# ==============================================================================

TARGET_TOTAL_SOLUTIONS = 600

OSM_PATH = '/home/hj/Carla_HB/script/map/boston_with_every_junction.osm'
ORIGIN_LAT = 0.0245645453084227
ORIGIN_LON = -73.462179936136
PKL_OUTPUT_PATH = "/home/hj/Carla_HB/script/GA_List/boston_interaction_600_for_adv.pkl"
WAYPOINT_RESOLUTION = 1.5

# Connect to CARLA and load maps
client = carla.Client("localhost", 2000)
client.set_timeout(5.0)
world = client.get_world()
carla_map = world.get_map()

# Setup Lanelet2 map and routing graph
proj = lanelet2.projection.UtmProjector(lanelet2.io.Origin(ORIGIN_LAT, ORIGIN_LON))
laneletmap = lanelet2.io.load(OSM_PATH, proj)
traffic_rules = lanelet2.traffic_rules.create(
    lanelet2.traffic_rules.Locations.Germany,
    lanelet2.traffic_rules.Participants.Vehicle
)
routing_cost = RoutingCostTravelTime(1.0, 0.0)
routing_graph = RoutingGraph(laneletmap, traffic_rules, [routing_cost])


# ==============================================================================
# 2. HELPER FUNCTIONS & CLASSES
# ==============================================================================

def save_solutions(solutions, path):
    """ Saves the collected solutions to a pickle file safely. """
    if not solutions:
        print("No solutions to save.")
        return
        
    print(f"\n--- Saving {len(solutions)} collected solutions to {path} ---")
    random.shuffle(solutions)
    
    # Use a temporary file and rename for atomic write to prevent corruption
    temp_path = path + ".tmp"
    with open(temp_path, "wb") as f:
        pickle.dump(solutions, f)
    
    import os
    os.rename(temp_path, path)
    
    print(f"Successfully saved results.")

def connect_ways_to_coords(ways, node_dict, projector):
    """ Helper function to connect OSM ways into a single coordinate list for polygons. """
    if not ways: return []
    way_nodes = [[int(nd.attrib['ref']) for nd in way.findall('nd')] for way in ways]
    if not way_nodes: return []
    
    coords = way_nodes.pop(0)
    while way_nodes:
        found_match = False
        for i, nodes in enumerate(way_nodes):
            if nodes[0] == coords[-1]:
                coords.extend(nodes[1:]); way_nodes.pop(i); found_match = True; break
            elif nodes[-1] == coords[-1]:
                coords.extend(reversed(nodes[:-1])); way_nodes.pop(i); found_match = True; break
        if not found_match: break
            
    if coords and coords[0] != coords[-1]: coords.append(coords[0])

    coords_xy = []
    for nid in coords:
        lat, lon = node_dict[nid]
        utm_point = projector.forward(lanelet2.core.GPSPoint(lat, lon))
        coords_xy.append((utm_point.x, utm_point.y))
    return coords_xy

def parse_osm_junction_polygons(osm_path, projector, subtype="Junction"):
    """ Parses an OSM file to extract polygons based on a relation's subtype tag. """
    tree = ET.parse(osm_path)
    root = tree.getroot()
    node_dict = {int(n.attrib['id']): (float(n.attrib['lat']), float(n.attrib['lon'])) for n in root.findall('node')}
    
    polygons = []
    for rel in root.findall('relation'):
        tags = {t.attrib['k']: t.attrib['v'] for t in rel.findall('tag')}
        if tags.get('type') == 'multipolygon' and tags.get('subtype') == subtype:
            outer_ways = [root.find(f"way[@id='{m.attrib['ref']}']") for m in rel.findall('member') if m.attrib['role'] == 'outer' and m.attrib['type'] == 'way' and root.find(f"way[@id='{m.attrib['ref']}']") is not None]
            coords_xy = connect_ways_to_coords(outer_ways, node_dict, projector)
            if len(coords_xy) >= 3:
                polygons.append(Polygon(coords_xy))
    return polygons

def generate_routes_by_junction(num_routes_per_junction, min_len, max_len, polygons):
    """ Final, robust version from debugging. """
    print("--- Stage 1: Generating routes (Final Version) ---")
    junction_route_groups = {i: [] for i in range(len(polygons))}
    all_lanelets = list(laneletmap.laneletLayer)
    junction_lanelets_map = {}
    for i, poly in enumerate(polygons):
        if poly.is_empty: continue
        min_corner = lanelet2.core.BasicPoint2d(poly.bounds[0], poly.bounds[1])
        max_corner = lanelet2.core.BasicPoint2d(poly.bounds[2], poly.bounds[3])
        bbox = lanelet2.core.BoundingBox2d(min_corner, max_corner)
        candidate_lls = laneletmap.laneletLayer.search(bbox)
        # Stricter filter: only lanelets fully contained within the polygon
        intersecting_lls = []
        for ll in candidate_lls:
            line = LineString([(p.x, p.y) for p in ll.centerline])
            if poly.contains(line):
                intersecting_lls.append(ll)
        if intersecting_lls: junction_lanelets_map[i] = intersecting_lls
            
    if not junction_lanelets_map: raise RuntimeError("No fully contained lanelets found in any junction.")
    print(f"Found fully-contained lanelets in {len(junction_lanelets_map)} junctions.")
    
    def _trace_path_precise(start_ll, direction_func, target_dist):
        path = [start_ll]
        cumulative_distance = 0.0
        end_marker = None
        for _ in range(50): 
            current_ll = path[-1]
            next_lls = direction_func(current_ll)
            if not next_lls: 
                last_ll = path[-1]
                last_point_idx = len(last_ll.centerline) - 1 if direction_func == routing_graph.following else 0
                end_marker = {'lanelet': last_ll, 'point_index': last_point_idx}
                break
            next_ll_candidate = random.choice(next_lls)
            is_reversed = (direction_func == routing_graph.previous)
            if is_reversed:
                last_point_coords = current_ll.centerline[0]
            else:
                last_point_coords = current_ll.centerline[-1]
            last_point = Point(last_point_coords.x, last_point_coords.y)
            centerline_points = list(next_ll_candidate.centerline)
            if is_reversed:
                centerline_points.reverse()
            path_segment_len = 0.0
            for i, point_3d in enumerate(centerline_points):
                current_point = Point(point_3d.x, point_3d.y)
                segment_dist = last_point.distance(current_point)
                if cumulative_distance + path_segment_len + segment_dist >= target_dist:
                    path.append(next_ll_candidate)
                    num_points_in_ll = len(next_ll_candidate.centerline)
                    final_point_idx = (num_points_in_ll - 1 - i) if is_reversed else i
                    end_marker = {'lanelet': next_ll_candidate, 'point_index': final_point_idx}
                    final_distance = cumulative_distance + path_segment_len + segment_dist
                    return path, end_marker, final_distance
                path_segment_len += segment_dist
                last_point = current_point
            cumulative_distance += path_segment_len
            path.append(next_ll_candidate)
        if not end_marker:
            last_ll = path[-1]
            last_point_idx = 0 if is_reversed else len(last_ll.centerline) - 1
            end_marker = {'lanelet': last_ll, 'point_index': last_point_idx}
        return path, end_marker, cumulative_distance

    route_counter = 0
    for poly_idx in junction_route_groups.keys():
        attempts = 0
        max_attempts_per_junction = num_routes_per_junction * 100
        while len(junction_route_groups[poly_idx]) < num_routes_per_junction and attempts < max_attempts_per_junction:
            attempts += 1
            if not junction_lanelets_map.get(poly_idx): continue
            via_ll = random.choice(junction_lanelets_map[poly_idx])
            target_segment_len = (min_len + max_len) / 4.0
            path_upstream, start_marker, len_upstream = _trace_path_precise(via_ll, routing_graph.previous, target_segment_len)
            path_downstream, end_marker, len_downstream = _trace_path_precise(via_ll, routing_graph.following, target_segment_len)
            if not path_upstream or len(path_upstream) < 2 or not path_downstream or len(path_downstream) < 2 or not start_marker or not end_marker:
                continue
            path_upstream.reverse()
            full_path = path_upstream + path_downstream[1:]
            total_len = len_upstream + len_downstream
            if min_len <= total_len <= max_len:
                route_counter += 1
                route_info = {
                    "id": route_counter,
                    "route_tuple": (full_path[0], full_path[-1], full_path, total_len),
                    "start_marker": start_marker,
                    "end_marker": end_marker
                }
                junction_route_groups[poly_idx].append(route_info)
        print(f"Generated {len(junction_route_groups[poly_idx])} routes for Junction {poly_idx}.")
    return junction_route_groups

def find_plausible_pairs(junction_route_groups, num_pairs_to_find):
    print(f"\n--- Finding up to {num_pairs_to_find} new plausible pairs (DEBUG MODE) ---")
    plausible_pairs = []
    used_pairs_local = set()
    MAX_OVERLAP_LENGTH = 50.0

    def _extract_interaction_zone_line(route_info):
        full_path = route_info["route_tuple"][2]
        start_marker = route_info["start_marker"]
        end_marker = route_info["end_marker"]
        start_ll, start_pt_idx = start_marker['lanelet'], start_marker['point_index']
        end_ll, end_pt_idx = end_marker['lanelet'], end_marker['point_index']
        
        try:
            path_ll_ids = [ll.id for ll in full_path]
            start_ll_path_idx = path_ll_ids.index(start_ll.id)
            end_ll_path_idx = path_ll_ids.index(end_ll.id)
        except ValueError:
            return None

        zone_points = []
        if start_ll_path_idx == end_ll_path_idx:
            centerline = list(start_ll.centerline)
            for i, pt in enumerate(centerline):
                if start_pt_idx <= i <= end_pt_idx:
                    zone_points.append((pt.x, pt.y))
        else:
            start_ll_points = [(p.x, p.y) for p in start_ll.centerline]
            zone_points.extend(start_ll_points[start_pt_idx:])
            for i in range(start_ll_path_idx + 1, end_ll_path_idx):
                zone_points.extend([(p.x, p.y) for p in full_path[i].centerline])
            end_ll_points = [(p.x, p.y) for p in end_ll.centerline]
            zone_points.extend(end_ll_points[:end_pt_idx + 1])
        
        return LineString(zone_points) if len(zone_points) >= 2 else None

    all_routes_info = [info for group in junction_route_groups.values() for info in group]
    print(f"[DEBUG-PAIR] Total routes to process: {len(all_routes_info)}")
    
    route_lines = {
        id(info): _extract_interaction_zone_line(info)
        for info in all_routes_info
    }
    
    successful_extractions = sum(1 for line in route_lines.values() if line is not None)
    print(f"[DEBUG-PAIR] Successfully extracted {successful_extractions} interaction zones.")
    
    attempts = 0
    max_attempts = num_pairs_to_find * 1000
    while len(plausible_pairs) < num_pairs_to_find and attempts < max_attempts:
        attempts += 1
        
        try:
            group = random.choice([g for g in junction_route_groups.values() if len(g) >= 2])
        except IndexError:
            print("\n[DEBUG-PAIR] No groups with 2+ routes available to form pairs. Stopping.")
            break
            
        r1_info, r2_info = random.sample(group, 2)
        id_pair = tuple(sorted((r1_info["route_tuple"][0].id, r2_info["route_tuple"][0].id)))
        
        # print(f"\n[DEBUG-PAIR] Attempt {attempts}: Testing pair {id_pair}")
        
        if id_pair in used_pairs_local:
            # print(f"  -> FAIL: Pair already processed.")
            continue
        
        used_pairs_local.add(id_pair)
        
        line1 = route_lines.get(id(r1_info))
        line2 = route_lines.get(id(r2_info))

        if line1 is None or line2 is None:
            print(f"  -> FAIL: Interaction zone extraction failed for one of the routes.")
            continue
        
        if not line1.intersects(line2):
            print(f"  -> FAIL: Interaction zones do not physically intersect.")
            continue

        intersection_geom = line1.intersection(line2)
        if "LineString" in intersection_geom.geom_type and intersection_geom.length > MAX_OVERLAP_LENGTH:
            print(f"  -> FAIL: Overlap is too long ({intersection_geom.length:.1f}m > {MAX_OVERLAP_LENGTH}m).")
            continue
        
        print(f"  -> SUCCESS: Pair {id_pair} passed all filters.")
        plausible_pairs.append((r1_info, r2_info))
            
    print(f"\nFound {len(plausible_pairs)} new plausible pairs in this batch.")
    return plausible_pairs

def build_gp_list(path, start_marker, end_marker):
    """
    Takes a full path and start/end markers, extracts only the points
    within that segment, and then applies all original processing,
    including the WAYPOINT_RESOLUTION filter.
    """
    start_ll = start_marker['lanelet']
    start_pt_idx = start_marker['point_index']
    end_ll = end_marker['lanelet']
    end_pt_idx = end_marker['point_index']

    # --- Step 1: Precisely cut the path using the markers ---
    try:
        path_ll_ids = [ll.id for ll in path]
        start_ll_path_idx = path_ll_ids.index(start_ll.id)
        end_ll_path_idx = path_ll_ids.index(end_ll.id)
    except ValueError:
        return []

    cl_total = [] # This will hold the points of the valid segment
    
    if start_ll_path_idx == end_ll_path_idx:
        centerline = list(start_ll.centerline)
        for i, pt in enumerate(centerline):
            if start_pt_idx <= i <= end_pt_idx:
                cl_total.append([start_ll.id, pt.x, pt.y, pt.z])
    else:
        # 1a. Points from the partial start lanelet
        start_centerline = list(start_ll.centerline)
        for i, pt in enumerate(start_centerline):
            if i >= start_pt_idx:
                cl_total.append([start_ll.id, pt.x, pt.y, pt.z])
        # 1b. Points from full lanelets in between
        for i in range(start_ll_path_idx + 1, end_ll_path_idx):
            middle_ll = path[i]
            for pt in middle_ll.centerline:
                cl_total.append([middle_ll.id, pt.x, pt.y, pt.z])
        # 1c. Points from the partial end lanelet
        end_centerline = list(end_ll.centerline)
        for i, pt in enumerate(end_centerline):
            if i <= end_pt_idx:
                cl_total.append([end_ll.id, pt.x, pt.y, pt.z])

    if not cl_total: 
        return []
    
    # --- From here, the logic is identical to your original, trusted code ---

    # Step 2: Create a list of points with unique positions
    unique_pts_list = []
    if cl_total:
        unique_pts_list.append(cl_total[0])
        for i in range(1, len(cl_total)):
            if np.linalg.norm(np.array(cl_total[i-1][1:4]) - np.array(cl_total[i][1:4])) > 0.01:
                unique_pts_list.append(cl_total[i])

    f_total = unique_pts_list
    if not f_total: return []
    
    # Step 3: Calculate orientation (quaternion) for each point
    for i in range(len(f_total) - 1):
        p1, p2 = np.array(f_total[i][1:4]), np.array(f_total[i+1][1:4])
        d_v = p2 - p1
        norm_d_v = np.linalg.norm(d_v)
        if norm_d_v > 1e-6: d_v /= norm_d_v
        
        angle = np.arccos(np.clip(np.dot(d_v, [1, 0, 0]), -1.0, 1.0))
        axis = np.cross([1, 0, 0], d_v)
        norm_axis = np.linalg.norm(axis)
        if norm_axis > 1e-6: axis /= norm_axis
        
        ow = np.cos(angle / 2)
        oz = axis[2] * np.sin(angle / 2)
        f_total[i].extend([oz, ow])

    if len(f_total) > 1: f_total[-1].extend(f_total[-2][4:])
    elif f_total: f_total[-1].extend([0.0, 1.0])
        
    # Step 4: Create final gp_list using WAYPOINT_RESOLUTION
    gp_list = []
    if not f_total: return gp_list
    
    # Add the first point unconditionally
    gp_list.append(pt_GA(*f_total[0][1:], f_total[0][0]))
    ref_idx = 0
    
    # Add subsequent points only if they are far enough apart
    for mon_idx in range(1, len(f_total)):
        p1 = np.array(f_total[ref_idx][1:4])
        p2 = np.array(f_total[mon_idx][1:4])
        if np.linalg.norm(p2 - p1) > WAYPOINT_RESOLUTION:
            gp_list.append(pt_GA(*f_total[mon_idx][1:], f_total[mon_idx][0]))
            ref_idx = mon_idx
            
    return gp_list


def lanelet_gp_list_to_carla_route(gp_list, carla_map):
    carla_route = []
    for pt in gp_list:
        x, y, z = pt.xyz()
        loc = carla.Location(x, -y, z) # CARLA's left-handed coordinate system
        wp = carla_map.get_waypoint(loc, project_to_road=True, lane_type=carla.LaneType.Driving)
        carla_route.append((wp.transform.location.x, wp.transform.location.y, wp.transform.location.z))
    return carla_route

class LaneFrenetConverter:
    def __init__(self, waypoints):
        self.wpts = np.array([[wp[0], wp[1]] for wp in waypoints])
        if len(self.wpts) > 1 and np.allclose(self.wpts[0], self.wpts[-1], atol=1e-6): 
            self.wpts = self.wpts[:-1]
        self.s_arr = np.zeros(len(self.wpts))
        if len(self.wpts) > 1:
            self.s_arr[1:] = np.cumsum(np.hypot(np.diff(self.wpts[:, 0]), np.diff(self.wpts[:, 1])))

    def get_frenet(self, x, y):
        if len(self.wpts) < 2: return 0.0, 0.0
        min_dist = float('inf')
        s_closest, d_closest = 0.0, 0.0
        for i in range(len(self.wpts) - 1):
            p1, p2 = self.wpts[i], self.wpts[i+1]
            seg_vec, point_vec = p2 - p1, np.array([x, y]) - p1
            seg_len = np.linalg.norm(seg_vec)
            if seg_len < 1e-6: continue
            
            seg_unit_vec = seg_vec / seg_len
            proj_len = np.clip(np.dot(point_vec, seg_unit_vec), 0.0, seg_len)
            proj_point = p1 + proj_len * seg_unit_vec
            dist = np.linalg.norm(np.array([x, y]) - proj_point)
            
            if dist < min_dist:
                min_dist = dist
                s_closest = self.s_arr[i] + proj_len
                d_closest = np.cross(seg_unit_vec, point_vec)
        return s_closest, d_closest

def quat_to_yaw(z, w):
    return math.atan2(2.0 * (w * z), 1.0 - 2.0 * (z * z))

def get_heading_vec(pt):
    yaw = quat_to_yaw(pt[3], pt[4])
    return np.array([math.cos(yaw), math.sin(yaw)])

# def is_valid_dynamic_interaction(gp_list_ego, gp_list_sur, e_start_idx, s_start_idx):
#     """
#     Simulates the next few seconds of travel for both vehicles to check
#     if they come within a minimum distance threshold. This replaces the TTC logic.
#     """
#     # Parameters for the micro-simulation
#     SIM_DURATION_SEC = 4.0  # How far into the future to simulate
#     TIME_STEP = 0.1         # Simulation time resolution
#     MIN_PROXIMITY_DIST = 3.0  # The "danger zone" distance in meters
    
#     EGO_SPEED = 30
#     SUR_SPEED = 30
    
#     EGO_SPEED = EGO_SPEED / 3.6
#     SUR_SPEED = SUR_SPEED / 3.6
    

#     def _get_positions_over_time(gp_list, start_idx, speed, duration, step):
#         """Helper to get a vehicle's (x, y) position at each time step."""
#         positions = []
#         current_dist_on_path = 0.0
        
#         # Create a LineString of the future path for easy interpolation
#         future_path_points = [pt.xyz()[:2] for pt in gp_list[start_idx:]]
#         if len(future_path_points) < 2: return None
#         path_line = LineString(future_path_points)
        
#         for t in np.arange(0, duration + step, step):
#             dist_to_travel = speed * t
#             # Interpolate finds the point at a specific distance along the line
#             point = path_line.interpolate(dist_to_travel)
#             positions.append(point)
#         return positions

#     # --- Main Logic ---
#     # 1. Get the future position lists for both vehicles
#     ego_future_pos = _get_positions_over_time(gp_list_ego, e_start_idx, EGO_SPEED, SIM_DURATION_SEC, TIME_STEP)
#     sur_future_pos = _get_positions_over_time(gp_list_sur, s_start_idx, SUR_SPEED, SIM_DURATION_SEC, TIME_STEP)

#     if ego_future_pos is None or sur_future_pos is None:
#         return False

#     # 2. Find the minimum distance between the two paths over the simulated time
#     min_dist = float('inf')
#     num_steps = min(len(ego_future_pos), len(sur_future_pos))
    
#     initial_dist = ego_future_pos[0].distance(sur_future_pos[0])
    
#     for i in range(1, num_steps):
#         dist = ego_future_pos[i].distance(sur_future_pos[i])
#         if dist < min_dist:
#             min_dist = dist
            
#     # 3. Final Decision: Was the minimum distance within the threshold,
#     #    and did they actually get closer?
#     is_dangerously_close = (min_dist < MIN_PROXIMITY_DIST)
#     is_getting_closer = (min_dist < initial_dist - MIN_PROXIMITY_DIST) # They must get at least 10m closer

#     return is_dangerously_close and is_getting_closer

#---------------------------------------------Interaction Later----------------------------------------------------

def is_valid_dynamic_interaction(gp_list_ego, gp_list_sur, e_start_idx, s_start_idx):
    """
    Simulates the next few seconds of travel for both vehicles to check
    if they come within a minimum distance threshold. This replaces the TTC logic.
    """
    # Parameters for the micro-simulation
    SIM_DURATION_SEC = 6.0  # How far into the future to simulate
    TIME_STEP = 0.1         # Simulation time resolution
    MIN_PROXIMITY_DIST = 3.0  # The "danger zone" distance in meters
    
    EGO_SPEED = 30
    SUR_SPEED = 30
    
    EGO_SPEED = EGO_SPEED / 3.6
    SUR_SPEED = SUR_SPEED / 3.6
    

    def _get_positions_over_time(gp_list, start_idx, speed, duration, step):
        """Helper to get a vehicle's (x, y) position at each time step."""
        positions = []
        current_dist_on_path = 0.0
        
        # Create a LineString of the future path for easy interpolation
        future_path_points = [pt.xyz()[:2] for pt in gp_list[start_idx:]]
        if len(future_path_points) < 2: return None
        path_line = LineString(future_path_points)
        
        for t in np.arange(0, duration + step, step):
            dist_to_travel = speed * t
            # Interpolate finds the point at a specific distance along the line
            point = path_line.interpolate(dist_to_travel)
            positions.append(point)
        return positions

    # --- Main Logic ---
    # 1. Get the future position lists for both vehicles
    ego_future_pos = _get_positions_over_time(gp_list_ego, e_start_idx, EGO_SPEED, SIM_DURATION_SEC, TIME_STEP)
    sur_future_pos = _get_positions_over_time(gp_list_sur, s_start_idx, SUR_SPEED, SIM_DURATION_SEC, TIME_STEP)

    if ego_future_pos is None or sur_future_pos is None:
        return False

    # 2. Find the minimum distance between the two paths over the simulated time
    min_dist = float('inf')
    t_at_min_dist = -1.0
    
    num_steps = min(len(ego_future_pos), len(sur_future_pos))
    initial_dist = ego_future_pos[0].distance(sur_future_pos[0])
    
    time_points = np.arange(0, (num_steps * TIME_STEP), TIME_STEP)
    for i, t in enumerate(time_points):
        dist = ego_future_pos[i].distance(sur_future_pos[i])
        if dist < min_dist:
            min_dist = dist
            t_at_min_dist = t
            
    
            
    # 3. Final Decision: Was the minimum distance within the threshold,
    #    and did they actually get closer?
    is_dangerously_close = (min_dist < MIN_PROXIMITY_DIST)
    is_getting_closer = (min_dist < initial_dist - MIN_PROXIMITY_DIST) # They must get closer than init condition
    is_in_time_window = (2.0 <= t_at_min_dist <= 6.0)

    return is_dangerously_close and is_getting_closer and is_in_time_window

#---------------------------------------------Interaction Later----------------------------------------------------

def run_ga_once_dual(gp_list_ego, gp_list_sur):
    """
    Runs a single instance of the Genetic Algorithm to find valid scenarios for one pair of routes.
    All GA-related logic (fitness, selection, crossover, mutation) is encapsulated within this function.
    """
    # GA Parameters
    sol_per_pop = 50
    num_parents_mating = 25
    time_limit_sec = 5.0
    start_time = time.time()
    
    # --- Step 1: Initialize Population ---
    new_pop_list = []
    for _ in range(sol_per_pop):
        if len(gp_list_ego) < 2 or len(gp_list_sur) < 2: continue
        ego_init = np.random.randint(0, len(gp_list_ego) - 1)
        ego_goal = np.random.randint(ego_init + 1, len(gp_list_ego))
        other_init = np.random.randint(0, len(gp_list_sur) - 1)
        other_goal = np.random.randint(other_init + 1, len(gp_list_sur))
        new_pop_list.append([ego_init, ego_goal, other_init, other_goal])
    
    if not new_pop_list:
        return []
    
    new_pop = np.array(new_pop_list)
    saved_pop = []

   # --- Step 2: Fitness Calculation Function (Nested) with DEBUG LOGS ---
    def cal_fitness(pop):
        nonlocal saved_pop
        fitness = []
        
        for i, row in enumerate(pop):
            print(f"\n[DEBUG-GA] Evaluating solution {i}: {row}")
            fit = 1.0 # Start with a passing grade
            e_start_idx, e_goal_idx, s_start_idx, s_goal_idx = row
            
            if e_goal_idx <= e_start_idx or s_goal_idx <= s_start_idx:
                print(f"\n\n\n[!!! CRITICAL BUG DETECTED !!!] Invalid gene sequence in solution {i}: {row}")
                print(f"Ego: start={e_start_idx}, goal={e_goal_idx} | Sur: start={s_start_idx}, goal={s_goal_idx}")
                print("This is caused by the mutation function. The program will now calculate a negative distance.")
            
            # --- Filter 1: Path Length ---
            d_e = gp_list_ego[e_goal_idx].s_val - gp_list_ego[e_start_idx].s_val
            d_o = gp_list_sur[s_goal_idx].s_val - gp_list_sur[s_start_idx].s_val
            # if not (50 <= d_e <= 200 and 50 <= d_o <= 200):
            if not (80 <= d_e <= 200 and 50 <= d_o <= 200):
                print(f"  -> FAIL (Path Length): d_e={d_e:.1f}, d_o={d_o:.1f}. Ego Valid range is [80, 200].")
                fit = -1.0
            else:
                print(f"  -> PASS (Path Length): d_e={d_e:.1f}, d_o={d_o:.1f}.")
            
            # --- Filter 2: Initial Distance based on Angle ---
            if fit > 0:
                e_heading = get_heading_vec(gp_list_ego[e_start_idx].pt())
                o_heading = get_heading_vec(gp_list_sur[s_start_idx].pt())
                angle_deg = np.degrees(np.arccos(np.clip(np.dot(e_heading, o_heading), -1, 1)))
                
                if 45 < angle_deg <= 135: dist_min, dist_max = 15, 30
                elif angle_deg > 135: dist_min, dist_max = 20, 45
                else: dist_min, dist_max = 10, 15
                
                init_dist = np.linalg.norm(np.array(gp_list_ego[e_start_idx].xyz()[:2]) - np.array(gp_list_sur[s_start_idx].xyz()[:2]))
                
                print(f"     Angle={angle_deg:.1f} deg -> Valid dist range=[{dist_min}, {dist_max}]. Actual dist={init_dist:.1f}")
                if not (dist_min <= init_dist <= dist_max):
                    print(f"  -> FAIL (Initial Distance)")
                    fit = -1.0
                else:
                    print(f"  -> PASS (Initial Distance)")
            
            # --- Filter 3: Dynamic Proximity Check ---
            if fit > 0:
                print(f"     Performing dynamic interaction check...")
                is_valid = is_valid_dynamic_interaction(gp_list_ego, gp_list_sur, e_start_idx, s_start_idx)
                if not is_valid:
                    print(f"  -> FAIL (Dynamic Interaction): Did not get closer than 3m within 3s.")
                    fit = -1.0
                else:
                    print(f"  -> PASS (Dynamic Interaction)")
            
            # --- Final Decision ---
            if fit > 0:
                print(f"  >>> [SOLUTION FOUND] Solution {i} passed all filters!")
                saved_pop.append(row.tolist())
            
            fitness.append(fit)
        
        return np.array(fitness)

    # --- Step 3: Parent Selection Function (Nested) ---
    def select_mating_pool(pop, fitness, num_parents):
        # Using argsort is more efficient and robust than repeated np.where
        parent_indices = np.argsort(fitness)[-num_parents:]
        parents = pop[parent_indices]
        return parents

    # --- Step 4: Crossover Function (Nested) ---
    def crossover(parents, offspring_size):
        offspring = np.empty(offspring_size, dtype=int)
        for k in range(offspring_size[0]):
            p1_idx, p2_idx = k % parents.shape[0], (k + 1) % parents.shape[0]
            crossover_point = np.random.randint(1, 4)
            offspring[k, 0:crossover_point] = parents[p1_idx, 0:crossover_point]
            offspring[k, crossover_point:] = parents[p2_idx, crossover_point:]
        return offspring

    # --- Step 5: Mutation Function (Nested) ---
    # def mutation(offspring_crossover):
    #     for idx in range(offspring_crossover.shape[0]):
    #         if random.random() < 0.2:  # Mutation probability
    #             gene_idx = np.random.randint(0, 4)
    #             if gene_idx < 2:
    #                 offspring_crossover[idx, gene_idx] = np.random.randint(0, len(gp_list_ego))
    #             else:
    #                 offspring_crossover[idx, gene_idx] = np.random.randint(0, len(gp_list_sur))
    #     return offspring_crossover
    
    
    # --- Step 5: Mutation Function (Nested) ---
    def mutation(offspring_crossover):
        for idx in range(offspring_crossover.shape[0]):
            if random.random() < 0.2:  # Mutation probability
                gene_idx = np.random.randint(0, 4)
                
                
                # Mutating ego genes
                if gene_idx == 0: # ego_start
                    ego_goal = offspring_crossover[idx, 1]
                    if ego_goal > 0:
                        offspring_crossover[idx, 0] = np.random.randint(0, ego_goal)
                elif gene_idx == 1: # ego_goal
                    ego_start = offspring_crossover[idx, 0]
                    if ego_start < len(gp_list_ego) - 1:
                        offspring_crossover[idx, 1] = np.random.randint(ego_start + 1, len(gp_list_ego))
                
                # Mutating surrounding vehicle genes
                elif gene_idx == 2: # sur_start
                    sur_goal = offspring_crossover[idx, 3]
                    if sur_goal > 0:
                        offspring_crossover[idx, 2] = np.random.randint(0, sur_goal)
                elif gene_idx == 3: # sur_goal
                    sur_start = offspring_crossover[idx, 2]
                    if sur_start < len(gp_list_sur) - 1:
                        offspring_crossover[idx, 3] = np.random.randint(sur_start + 1, len(gp_list_sur))

        return offspring_crossover

    # --- Step 6: Evolution Loop ---
    
    num_generations = 0
    
    # while (time.time() - start_time) < time_limit_sec and num_generations < 100:
    while num_generations < 100:

        fitness = cal_fitness(new_pop)
        
        parents = select_mating_pool(new_pop, fitness, num_parents_mating)
        if len(parents) == 0:
            break

        offspring_size = (sol_per_pop - parents.shape[0], 4)
        offspring_crossover = crossover(parents, offspring_size)
        offspring_mutation = mutation(offspring_crossover)

        new_pop[0:parents.shape[0], :] = parents
        new_pop[parents.shape[0]:, :] = offspring_mutation
        num_generations += 1

    return list({tuple(i) for i in saved_pop})

# ==============================================================================
# 4. MAIN WORKFLOW
# ==============================================================================
def main():
    """ Main execution workflow for generating interaction scenarios continuously. """
    
    combined_solutions = []
    
    osm_polygons = parse_osm_junction_polygons(OSM_PATH, proj, subtype="Junction")
    if not osm_polygons:
        raise RuntimeError("No junction polygons found. Cannot proceed.")
    print(f"[Setup] Loaded {len(osm_polygons)} junction polygons.")
    
    try:
        iteration_count = 0
        while len(combined_solutions) < TARGET_TOTAL_SOLUTIONS:
            iteration_count += 1
            print(f"\n{'='*20} Iteration {iteration_count} | Solutions: {len(combined_solutions)}/{TARGET_TOTAL_SOLUTIONS} {'='*20}")

            print("Generating a new batch of routes...")
            route_groups = generate_routes_by_junction(
                num_routes_per_junction=10, 
                # min_len=100.0, 
                # max_len=200.0, 
                min_len=150.0, 
                max_len=200.0, 
                polygons=osm_polygons
            )
            if len(route_groups) < 2:
                print("Failed to generate enough routes in this iteration. Retrying...")
                time.sleep(1)
                continue

            valid_route_pairs = find_plausible_pairs(
                junction_route_groups=route_groups, 
                num_pairs_to_find=2000            )
            if not valid_route_pairs:
                print("Could not find any new conflicting pairs. Generating new routes...")
                continue
            
            print(f"Running GA for {len(valid_route_pairs)} new pairs...")
            for i, (r1_info, r2_info) in enumerate(valid_route_pairs):

                path1 = r1_info["route_tuple"][2]
                start_marker1 = r1_info["start_marker"]
                end_marker1 = r1_info["end_marker"]

                path2 = r2_info["route_tuple"][2]
                start_marker2 = r2_info["start_marker"]
                end_marker2 = r2_info["end_marker"]
                
                gp_list_ego = build_gp_list(path1, start_marker1, end_marker1)
                gp_list_sur = build_gp_list(path2, start_marker2, end_marker2)

                if not gp_list_ego or not gp_list_sur: continue
                
                ref_ego = LaneFrenetConverter([(pt.xyz()[0], pt.xyz()[1]) for pt in gp_list_ego])
                ref_sur = LaneFrenetConverter([(pt.xyz()[0], pt.xyz()[1]) for pt in gp_list_sur])
                for pt in gp_list_ego: pt.s_val, pt.d_val = ref_ego.get_frenet(pt.xyz()[0], pt.xyz()[1])
                for pt in gp_list_sur: pt.s_val, pt.d_val = ref_sur.get_frenet(pt.xyz()[0], pt.xyz()[1])

                route_saved = run_ga_once_dual(gp_list_ego, gp_list_sur)
                
                if route_saved:
                                        
                    MAX_SOLUTIONS_PER_PAIR = 2
                    
                    num_to_add = min(len(route_saved), MAX_SOLUTIONS_PER_PAIR)
                    
                    print(f"GA found {len(route_saved)} solution(s). Adding {num_to_add}. New total approx: {len(combined_solutions) + num_to_add}")
                        
                    for sol in route_saved[:MAX_SOLUTIONS_PER_PAIR]:
                        ego_start_idx, ego_goal_idx, sur_start_idx, sur_goal_idx = sol
                        if ego_start_idx >= ego_goal_idx or sur_start_idx >= sur_goal_idx: continue

                        ego_route_pts = gp_list_ego[ego_start_idx : ego_goal_idx + 1]
                        sur_route_pts = gp_list_sur[sur_start_idx : sur_goal_idx + 1]
                        
                        combined_solutions.append((
                            sol, copy.deepcopy(gp_list_ego), copy.deepcopy(gp_list_sur),
                            lanelet_gp_list_to_carla_route(ego_route_pts, carla_map),
                            lanelet_gp_list_to_carla_route(sur_route_pts, carla_map)
                        ))
                        
                        print(f"--- [DEBUG] Number of solutions to save: {len(combined_solutions)} ---")
                        save_solutions(combined_solutions, PKL_OUTPUT_PATH)
                        
                        if len(combined_solutions) >= TARGET_TOTAL_SOLUTIONS:
                            break 
                
                if len(combined_solutions) >= TARGET_TOTAL_SOLUTIONS:
                    break 
    finally:
        print("\n\n--- [DEBUG] FINALLY BLOCK ENTERED ---")
        print(f"--- [DEBUG] Number of solutions to save: {len(combined_solutions)} ---")
        save_solutions(combined_solutions, PKL_OUTPUT_PATH)
if __name__ == '__main__':
    main()