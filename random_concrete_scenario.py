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

FULLY_RANDOM_MODE = True
TARGET_TOTAL_SOLUTIONS = 500


OSM_PATH = '/home/hj/Carla_HB/script/map/boston_with_every_junction.osm'
ORIGIN_LAT = 0.0245645453084227
ORIGIN_LON = -73.462179936136
PKL_OUTPUT_PATH = "/home/hj/Carla_HB/script/GA_List/boston_random_for_adv_new.pkl"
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

def trace_random_route_from_start(start_ll, routing_graph, target_dist):
    """
    (기존 방식) Generates a single, continuous route of a target length from a random start lanelet.
    """
    path = [start_ll]
    cumulative_distance = 0.0
    
    start_marker = {'lanelet': start_ll, 'point_index': 0}

    for _ in range(100): 
        current_ll = path[-1]
        next_lls = routing_graph.following(current_ll)
        if not next_lls: break 

        next_ll_candidate = random.choice(next_lls)
        
        line = LineString([(p.x, p.y) for p in next_ll_candidate.centerline])
        cumulative_distance += line.length
        path.append(next_ll_candidate)
        
        if cumulative_distance >= target_dist:
            break

    end_ll = path[-1]
    end_marker = {'lanelet': end_ll, 'point_index': len(end_ll.centerline) - 1}

    if cumulative_distance < 50: 
        return None, None, None

    return path, start_marker, end_marker

# ==============================================================================
# 2-1. NEW FUNCTIONS FOR POINT-BASED RANDOM SAMPLING
# ==============================================================================

def _trace_path_from_point(start_ll, start_idx, direction_func, routing_graph, target_dist):
    """
    (신규) Traces a path of a target distance starting from a specific point index within a lanelet.
    Returns the path of lanelets and the precise end marker.
    """
    path = [start_ll]
    is_reversed = (direction_func == routing_graph.previous)
    dist_traced = 0.0
    centerline = list(start_ll.centerline)
    
    # 1. Calculate distance traced within the starting lanelet
    points_in_first_ll = list(reversed(centerline[:start_idx + 1])) if is_reversed else centerline[start_idx:]
    
    if len(points_in_first_ll) >= 2:
        for i in range(1, len(points_in_first_ll)):
            p1 = points_in_first_ll[i-1]
            p2 = points_in_first_ll[i]
            segment_len = math.hypot(p2.x - p1.x, p2.y - p1.y)

            if dist_traced + segment_len >= target_dist:
                original_index = start_idx - i if is_reversed else start_idx + i
                return path, {'lanelet': start_ll, 'point_index': original_index}
            dist_traced += segment_len

    # 2. If more distance is needed, trace through subsequent lanelets
    current_ll = start_ll
    for _ in range(100):
        next_lls = direction_func(current_ll)
        if not next_lls:
            last_point_idx = 0 if is_reversed else len(current_ll.centerline) - 1
            return path, {'lanelet': current_ll, 'point_index': last_point_idx}

        next_ll = random.choice(next_lls)
        centerline_next = list(next_ll.centerline)
        points_in_next_ll = list(reversed(centerline_next)) if is_reversed else centerline_next

        if len(points_in_next_ll) >= 2:
            for i in range(1, len(points_in_next_ll)):
                p1 = points_in_next_ll[i-1]
                p2 = points_in_next_ll[i]
                segment_len = math.hypot(p2.x - p1.x, p2.y - p1.y)

                if dist_traced + segment_len >= target_dist:
                    path.append(next_ll)
                    final_point_idx = len(centerline_next) - 1 - i if is_reversed else i
                    return path, {'lanelet': next_ll, 'point_index': final_point_idx}
                dist_traced += segment_len
        
        path.append(next_ll)
        current_ll = next_ll

    # Fallback if loop finishes
    last_ll = path[-1]
    last_point_idx = 0 if is_reversed else len(last_ll.centerline) - 1
    return path, {'lanelet': last_ll, 'point_index': last_point_idx}


def trace_route_from_midpoint(start_info, routing_graph, target_dist):
    """
    (수정됨) Creates a route of a target length centered around a randomly chosen point.
    """
    start_ll = start_info['lanelet']
    start_idx = start_info['index_in_lanelet']
    half_dist = target_dist / 2.0

    path_upstream, start_marker = _trace_path_from_point(
        start_ll, start_idx, routing_graph.previous, routing_graph, half_dist)

    path_downstream, end_marker = _trace_path_from_point(
        start_ll, start_idx, routing_graph.following, routing_graph, half_dist)

    if not path_upstream or not path_downstream or not start_marker or not end_marker:
        return None, None, None

    path_upstream.reverse()
    full_path = path_upstream + path_downstream[1:]

    # A simple check for validity and length
    if start_marker['lanelet'].id == end_marker['lanelet'].id:
        ll = start_marker['lanelet']
        s_idx = start_marker['point_index']
        e_idx = end_marker['point_index']

        # 만약 역방향으로 추적해서 시작 인덱스가 끝 인덱스보다 클 경우, 순서를 바꿔줌
        if s_idx > e_idx:
            s_idx, e_idx = e_idx, s_idx
        
        # [오류 해결] 슬라이싱 대신, 리스트 컴프리헨션으로 포인트를 수동으로 추출
        points = [ll.centerline[i] for i in range(s_idx, e_idx + 1)]
        
        if len(points) < 2: return None, None, None
        total_len = LineString([(p.x, p.y) for p in points]).length
    else: # Rough estimate is enough for the check
        total_len = sum(LineString([(p.x, p.y) for p in ll.centerline]).length for ll in set(full_path))

    if total_len < 50:
        return None, None, None
        
    return full_path, start_marker, end_marker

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
    
    # Note: _trace_path_precise is now a global helper function
    
    route_counter = 0
    for poly_idx in junction_route_groups.keys():
        attempts = 0
        max_attempts_per_junction = num_routes_per_junction * 100
        while len(junction_route_groups[poly_idx]) < num_routes_per_junction and attempts < max_attempts_per_junction:
            attempts += 1
            if not junction_lanelets_map.get(poly_idx): continue
            via_ll = random.choice(junction_lanelets_map[poly_idx])
            target_segment_len = (min_len + max_len) / 4.0 # Note: This logic assumes a midpoint trace
            
            # This logic needs to be adapted or kept as is, depending on desired behavior.
            # Using a simplified version for now, tracing from the ends of the via_ll
            path_upstream, start_marker, _ = _trace_path_from_point(via_ll, 0, routing_graph.previous, routing_graph, target_segment_len)
            path_downstream, end_marker, _ = _trace_path_from_point(via_ll, len(via_ll.centerline)-1, routing_graph.following, routing_graph, target_segment_len)

            if not path_upstream or len(path_upstream) < 1 or not path_downstream or len(path_downstream) < 1 or not start_marker or not end_marker:
                continue
            path_upstream.reverse()
            full_path = path_upstream + path_downstream[1:]
            
            # Rough length check
            total_len = sum(LineString([(p.x,p.y) for p in ll.centerline]).length for ll in set(full_path))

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
        id_pair = tuple(sorted((r1_info["id"], r2_info["id"])))
        
        if id_pair in used_pairs_local:
            continue
        
        used_pairs_local.add(id_pair)
        
        line1 = route_lines.get(id(r1_info))
        line2 = route_lines.get(id(r2_info))

        if line1 is None or line2 is None:
            continue
        
        if not line1.intersects(line2):
            continue

        intersection_geom = line1.intersection(line2)
        if "LineString" in intersection_geom.geom_type and intersection_geom.length > MAX_OVERLAP_LENGTH:
            continue
        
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

    try:
        path_ll_ids = [ll.id for ll in path]
        start_ll_path_idx = path_ll_ids.index(start_ll.id)
        end_ll_path_idx = path_ll_ids.index(end_ll.id)
    except ValueError:
        return []

    cl_total = []
    
    if start_ll_path_idx == end_ll_path_idx:
        # To handle reversed path (start_pt_idx > end_pt_idx)
        idx_range = range(end_pt_idx, start_pt_idx + 1) if start_pt_idx > end_pt_idx else range(start_pt_idx, end_pt_idx + 1)
        centerline = list(start_ll.centerline)
        for i in idx_range:
            cl_total.append([start_ll.id, centerline[i].x, centerline[i].y, centerline[i].z])
    else:
        start_centerline = list(start_ll.centerline)
        cl_total.extend([[start_ll.id, pt.x, pt.y, pt.z] for pt in start_centerline[start_pt_idx:]])
        
        for i in range(start_ll_path_idx + 1, end_ll_path_idx):
            middle_ll = path[i]
            cl_total.extend([[middle_ll.id, pt.x, pt.y, pt.z] for pt in middle_ll.centerline])
            
        end_centerline = list(end_ll.centerline)
        cl_total.extend([[end_ll.id, pt.x, pt.y, pt.z] for pt in end_centerline[:end_pt_idx + 1]])

    if not cl_total: return []
    
    unique_pts_list = []
    if cl_total:
        unique_pts_list.append(cl_total[0])
        for i in range(1, len(cl_total)):
            if np.linalg.norm(np.array(cl_total[i-1][1:4]) - np.array(cl_total[i][1:4])) > 0.01:
                unique_pts_list.append(cl_total[i])

    f_total = unique_pts_list
    if not f_total: return []
    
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
        
    gp_list = []
    if not f_total: return gp_list
    
    gp_list.append(pt_GA(*f_total[0][1:], f_total[0][0]))
    ref_idx = 0
    
    for mon_idx in range(1, len(f_total)):
        p1 = np.array(f_total[ref_idx][1:4])
        p2 = np.array(f_total[mon_idx][1:4])
        if np.linalg.norm(p2 - p1) > WAYPOINT_RESOLUTION:
            gp_list.append(pt_GA(*f_total[mon_idx][1:], f_total[mon_idx][0]))
            ref_idx = mon_idx
            
    return gp_list

# ...(이하 LaneFrenetConverter, is_valid_dynamic_interaction, run_ga_once_dual 등 기존 함수들은 변경 없음)...
# (생략된 기존 함수들)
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

def is_valid_dynamic_interaction(gp_list_ego, gp_list_sur, e_start_idx, s_start_idx):
    SIM_DURATION_SEC = 6.0
    TIME_STEP = 0.1
    MIN_PROXIMITY_DIST = 3.0
    EGO_SPEED = 30 / 3.6
    SUR_SPEED = 30 / 3.6
    
    def _get_positions_over_time(gp_list, start_idx, speed, duration, step):
        future_path_points = [pt.xyz()[:2] for pt in gp_list[start_idx:]]
        if len(future_path_points) < 2: return None
        path_line = LineString(future_path_points)
        return [path_line.interpolate(speed * t) for t in np.arange(0, duration + step, step)]

    ego_future_pos = _get_positions_over_time(gp_list_ego, e_start_idx, EGO_SPEED, SIM_DURATION_SEC, TIME_STEP)
    sur_future_pos = _get_positions_over_time(gp_list_sur, s_start_idx, SUR_SPEED, SIM_DURATION_SEC, TIME_STEP)

    if ego_future_pos is None or sur_future_pos is None: return False

    min_dist = float('inf')
    t_at_min_dist = -1.0
    num_steps = min(len(ego_future_pos), len(sur_future_pos))
    initial_dist = ego_future_pos[0].distance(sur_future_pos[0])
    
    for i, t in enumerate(np.arange(0, num_steps * TIME_STEP, TIME_STEP)):
        dist = ego_future_pos[i].distance(sur_future_pos[i])
        if dist < min_dist:
            min_dist = dist
            t_at_min_dist = t
            
    is_dangerously_close = (min_dist < MIN_PROXIMITY_DIST)
    is_getting_closer = (min_dist < initial_dist - MIN_PROXIMITY_DIST)
    is_in_time_window = (2.0 <= t_at_min_dist <= 6.0)
    return is_dangerously_close and is_getting_closer and is_in_time_window

def run_ga_once_dual(gp_list_ego, gp_list_sur):
    sol_per_pop = 50
    num_parents_mating = 25
    new_pop_list = []
    for _ in range(sol_per_pop):
        if len(gp_list_ego) < 2 or len(gp_list_sur) < 2: continue
        ego_init = np.random.randint(0, len(gp_list_ego) - 1)
        ego_goal = np.random.randint(ego_init + 1, len(gp_list_ego))
        other_init = np.random.randint(0, len(gp_list_sur) - 1)
        other_goal = np.random.randint(other_init + 1, len(gp_list_sur))
        new_pop_list.append([ego_init, ego_goal, other_init, other_goal])
    if not new_pop_list: return []
    
    new_pop = np.array(new_pop_list)
    saved_pop = []

    def cal_fitness(pop):
        nonlocal saved_pop
        fitness = []
        for row in pop:
            fit = 1.0
            e_start_idx, e_goal_idx, s_start_idx, s_goal_idx = row
            if e_goal_idx <= e_start_idx or s_goal_idx <= s_start_idx: fit = -1.0
            if fit > 0:
                d_e = gp_list_ego[e_goal_idx].s_val - gp_list_ego[e_start_idx].s_val
                d_o = gp_list_sur[s_goal_idx].s_val - gp_list_sur[s_start_idx].s_val
                if not (80 <= d_e <= 200 and 50 <= d_o <= 200): fit = -1.0
            if fit > 0:
                e_heading = get_heading_vec(gp_list_ego[e_start_idx].pt())
                o_heading = get_heading_vec(gp_list_sur[s_start_idx].pt())
                angle_deg = np.degrees(np.arccos(np.clip(np.dot(e_heading, o_heading), -1, 1)))
                if 45 < angle_deg <= 135: dist_min, dist_max = 15, 30
                elif angle_deg > 135: dist_min, dist_max = 20, 45
                else: dist_min, dist_max = 10, 15
                init_dist = np.linalg.norm(np.array(gp_list_ego[e_start_idx].xyz()[:2]) - np.array(gp_list_sur[s_start_idx].xyz()[:2]))
                if not (dist_min <= init_dist <= dist_max): fit = -1.0
            if fit > 0:
                if not is_valid_dynamic_interaction(gp_list_ego, gp_list_sur, e_start_idx, s_start_idx): fit = -1.0
            if fit > 0:
                saved_pop.append(row.tolist())
            fitness.append(fit)
        return np.array(fitness)

    def select_mating_pool(pop, fitness, num_parents):
        parent_indices = np.argsort(fitness)[-num_parents:]
        return pop[parent_indices]

    def crossover(parents, offspring_size):
        offspring = np.empty(offspring_size, dtype=int)
        for k in range(offspring_size[0]):
            p1_idx, p2_idx = k % parents.shape[0], (k + 1) % parents.shape[0]
            crossover_point = np.random.randint(1, 4)
            offspring[k, 0:crossover_point] = parents[p1_idx, 0:crossover_point]
            offspring[k, crossover_point:] = parents[p2_idx, crossover_point:]
        return offspring

    def mutation(offspring):
        for i in range(offspring.shape[0]):
            if random.random() < 0.2:
                g_idx = np.random.randint(0, 4)
                if g_idx == 0: offspring[i, 0] = np.random.randint(0, offspring[i, 1]) if offspring[i, 1] > 0 else 0
                elif g_idx == 1: offspring[i, 1] = np.random.randint(offspring[i, 0] + 1, len(gp_list_ego)) if offspring[i, 0] < len(gp_list_ego) - 1 else offspring[i, 0]
                elif g_idx == 2: offspring[i, 2] = np.random.randint(0, offspring[i, 3]) if offspring[i, 3] > 0 else 0
                elif g_idx == 3: offspring[i, 3] = np.random.randint(offspring[i, 2] + 1, len(gp_list_sur)) if offspring[i, 2] < len(gp_list_sur) - 1 else offspring[i, 2]
        return offspring

    for _ in range(100):
        fitness = cal_fitness(new_pop)
        parents = select_mating_pool(new_pop, fitness, num_parents_mating)
        if len(parents) == 0: break
        offspring_co = crossover(parents, (sol_per_pop - parents.shape[0], 4))
        offspring_mu = mutation(offspring_co)
        new_pop[0:parents.shape[0], :] = parents
        new_pop[parents.shape[0]:, :] = offspring_mu
    return list({tuple(i) for i in saved_pop})
# ==============================================================================
# 4. MAIN WORKFLOW
# ==============================================================================
def main():
    combined_solutions = []

    try:
        if FULLY_RANDOM_MODE:
            # =============================================================== #
            #     [신규] 포인트 기반 완전 무작위 모드 (Point-Based Random Mode)    #
            # =============================================================== #
            print(f"\n{'='*20} RUNNING IN FULLY RANDOM MODE (POINT-BASED) {'='*20}")
            
            # --- 1. (최초 1회) 모든 센터라인 포인트 통합 리스트 생성 ---
            print("Preprocessing: Creating a master list of all centerline points...")
            all_centerline_points = []
            for ll in laneletmap.laneletLayer:
                for i, pt in enumerate(ll.centerline):
                    all_centerline_points.append({'point': pt, 'lanelet': ll, 'index_in_lanelet': i})
            
            if not all_centerline_points:
                raise RuntimeError("Map has no centerline points to choose from.")
            print(f"Preprocessing complete. Found {len(all_centerline_points)} total points.")

            while len(combined_solutions) < TARGET_TOTAL_SOLUTIONS:
                print(f"\n--- Generating Random Scenario {len(combined_solutions) + 1}/{TARGET_TOTAL_SOLUTIONS} ---")

                # --- 2. 통합 리스트에서 무작위 시작점(midpoint) 선택 ---
                start_info_ego = random.choice(all_centerline_points)
                start_info_sur = random.choice(all_centerline_points)
                
                # --- 3. 선택된 포인트를 중심으로 양방향 경로 생성 ---
                path_ego, start_marker_ego, end_marker_ego = trace_route_from_midpoint(
                    start_info_ego, routing_graph, target_dist=200.0)
                path_sur, start_marker_sur, end_marker_sur = trace_route_from_midpoint(
                    start_info_sur, routing_graph, target_dist=200.0)

                if not path_ego or not path_sur:
                    print("   -> Failed to generate a valid route from point. Retrying...")
                    continue
                
                # --- 4. 이후 로직은 기존과 동일 ---
                gp_list_ego = build_gp_list(path_ego, start_marker_ego, end_marker_ego)
                gp_list_sur = build_gp_list(path_sur, start_marker_sur, end_marker_sur)

                if len(gp_list_ego) < 2 or len(gp_list_sur) < 2:
                    print("   -> Generated gp_list is too short. Retrying...")
                    continue

                sol = [0, len(gp_list_ego) - 1, 0, len(gp_list_sur) - 1]
                
                combined_solutions.append((
                    sol, 
                    copy.deepcopy(gp_list_ego), 
                    copy.deepcopy(gp_list_sur),
                    lanelet_gp_list_to_carla_route(gp_list_ego, carla_map),
                    lanelet_gp_list_to_carla_route(gp_list_sur, carla_map)
                ))
                
                print(f"   -> Successfully generated and added a point-based random scenario.")
                save_solutions(combined_solutions, PKL_OUTPUT_PATH)
        
        else:
            # =============================================================== #
            #        (기존) 상호작용 기반 모드 (Interaction-Based Mode)         #
            # =============================================================== #
            print(f"\n{'='*20} RUNNING IN INTERACTION MODE {'='*20}")
            osm_polygons = parse_osm_junction_polygons(OSM_PATH, proj, subtype="Junction")
            if not osm_polygons:
                raise RuntimeError("No junction polygons found. Cannot proceed.")
            print(f"[Setup] Loaded {len(osm_polygons)} junction polygons.")
            
            iteration_count = 0
            while len(combined_solutions) < TARGET_TOTAL_SOLUTIONS:
                iteration_count += 1
                print(f"\n{'='*20} Iteration {iteration_count} | Solutions: {len(combined_solutions)}/{TARGET_TOTAL_SOLUTIONS} {'='*20}")

                print("Generating a new batch of routes...")
                route_groups = generate_routes_by_junction(
                    num_routes_per_junction=10, 
                    min_len=150.0, 
                    max_len=200.0, 
                    polygons=osm_polygons
                )
                total_routes = sum(len(g) for g in route_groups.values())
                if total_routes < 2:
                    print("Failed to generate enough routes in this iteration. Retrying...")
                    time.sleep(1)
                    continue

                valid_route_pairs = find_plausible_pairs(
                    junction_route_groups=route_groups, 
                    num_pairs_to_find=2000
                )
                if not valid_route_pairs:
                    print("Could not find any new conflicting pairs. Generating new routes...")
                    continue
                
                print(f"Running GA for {len(valid_route_pairs)} new pairs...")
                for i, (r1_info, r2_info) in enumerate(valid_route_pairs):
                    # (이하 로직은 변경 없음)
                    path1, start_marker1, end_marker1 = r1_info["route_tuple"][2], r1_info["start_marker"], r1_info["end_marker"]
                    path2, start_marker2, end_marker2 = r2_info["route_tuple"][2], r2_info["start_marker"], r2_info["end_marker"]
                    
                    gp_list_ego = build_gp_list(path1, start_marker1, end_marker1)
                    gp_list_sur = build_gp_list(path2, start_marker2, end_marker2)

                    if not gp_list_ego or not gp_list_sur: continue
                    
                    ref_ego = LaneFrenetConverter([(pt.xyz()[0], pt.xyz()[1]) for pt in gp_list_ego])
                    for pt in gp_list_ego: pt.s_val, pt.d_val = ref_ego.get_frenet(pt.xyz()[0], pt.xyz()[1])
                    ref_sur = LaneFrenetConverter([(pt.xyz()[0], pt.xyz()[1]) for pt in gp_list_sur])
                    for pt in gp_list_sur: pt.s_val, pt.d_val = ref_sur.get_frenet(pt.xyz()[0], pt.xyz()[1])

                    route_saved = run_ga_once_dual(gp_list_ego, gp_list_sur)
                    
                    if route_saved:
                        MAX_SOLUTIONS_PER_PAIR = 2
                        num_to_add = min(len(route_saved), MAX_SOLUTIONS_PER_PAIR)
                        print(f"GA found {len(route_saved)} solution(s). Adding {num_to_add}. New total approx: {len(combined_solutions) + num_to_add}")
                            
                        for sol in route_saved[:num_to_add]:
                            e_start, e_goal, s_start, s_goal = sol
                            if e_start >= e_goal or s_start >= s_goal: continue

                            ego_route_pts = gp_list_ego[e_start : e_goal + 1]
                            sur_route_pts = gp_list_sur[s_start : s_goal + 1]
                            
                            combined_solutions.append((sol, copy.deepcopy(gp_list_ego), copy.deepcopy(gp_list_sur),
                                lanelet_gp_list_to_carla_route(ego_route_pts, carla_map),
                                lanelet_gp_list_to_carla_route(sur_route_pts, carla_map)))
                            
                            save_solutions(combined_solutions, PKL_OUTPUT_PATH)
                            if len(combined_solutions) >= TARGET_TOTAL_SOLUTIONS: break
                    if len(combined_solutions) >= TARGET_TOTAL_SOLUTIONS: break
    finally:
        print("\n\n--- FINALLY BLOCK ENTERED ---")
        save_solutions(combined_solutions, PKL_OUTPUT_PATH)
        
if __name__ == '__main__':
    main()