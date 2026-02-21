#!/usr/bin/env python3
import os
import rclpy
from rclpy.node import Node
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Point
import lanelet2
from lanelet2.io import load, Origin

import xml.etree.ElementTree as ET
from shapely.geometry import Polygon

class LaneletBoundaryVisualizer(Node):
    def __init__(self):
        super().__init__('lanelet_boundary_visualizer')
        
        self.declare_parameter('map_file', '/home/hj/Carla_HB/script/map/boston_with_polygon.osm')
        map_file = self.get_parameter('map_file').value
        
        if not os.path.exists(map_file):
            self.get_logger().error(f"Map file not found: {map_file}")
            rclpy.shutdown()
            return

        origin = Origin(0.0245645453084227, -73.462179936136)
        self.projector = lanelet2.projection.UtmProjector(origin)
        self.get_logger().info(f"Loading lanelet map from: {map_file}")
        self.lanelet_map = load(map_file, self.projector)

        self.osm_polygons = self.parse_osm_junction_polygons(map_file, self.projector)
        self.get_logger().info(f"Junction polygons loaded: {len(self.osm_polygons)}")

        # ====== Marker Publisher ======
        self.marker_pub = self.create_publisher(MarkerArray, 'lanelet_boundaries', 10)
        self.timer = self.create_timer(1.0, self.publish_markers)

    def parse_osm_junction_polygons(self, osm_path, projector):
        tree = ET.parse(osm_path)
        root = tree.getroot()
        node_dict = {}
        for node in root.findall('node'):
            nid = int(node.attrib['id'])
            lon = float(node.attrib['lon'])
            lat = float(node.attrib['lat'])
            node_dict[nid] = (lat, lon)

        def connect_ways_to_coords(ways, node_dict, projector):
            way_nodes = []
            for way in ways:
                node_ids = [int(nd.attrib['ref']) for nd in way.findall('nd')]
                way_nodes.append(node_ids)
            coords = []
            used = [False] * len(way_nodes)
            coords += way_nodes[0]
            used[0] = True
            current_end = coords[-1]
            while not all(used):
                found = False
                for idx, nds in enumerate(way_nodes):
                    if used[idx]:
                        continue
                    if nds[0] == current_end:
                        coords += nds[1:]
                        current_end = coords[-1]
                        used[idx] = True
                        found = True
                        break
                    elif nds[-1] == current_end:
                        coords += nds[-2::-1]
                        current_end = coords[-1]
                        used[idx] = True
                        found = True
                        break
                if not found:
                    break
            if coords[0] != coords[-1]:
                coords.append(coords[0])
            coords_xy = []
            for nid in coords:
                lat, lon = node_dict[nid]
                gps_point = lanelet2.core.GPSPoint(lat, lon)
                utm_point = projector.forward(gps_point)
                coords_xy.append((utm_point.x, utm_point.y))
            return coords_xy

        polygons = []
        for rel in root.findall('relation'):
            tags = {t.attrib['k']: t.attrib['v'] for t in rel.findall('tag')}
            if tags.get('type') == 'multipolygon' and tags.get('subtype') == 'Junction':
                outer_ways = [root.find(f"way[@id='{m.attrib['ref']}']") for m in rel.findall('member') if m.attrib['role'] == 'outer' and m.attrib['type'] == 'way']
                coords_xy = connect_ways_to_coords(outer_ways, node_dict, projector)
                if len(coords_xy) >= 3:
                    polygons.append(Polygon(coords_xy))
        return polygons

    def publish_markers(self):
        marker_array = MarkerArray()
        marker_id = 0
        now = self.get_clock().now().to_msg()

        for lanelet in self.lanelet_map.laneletLayer:
            for boundary in [lanelet.leftBound, lanelet.rightBound]:
                marker = Marker()
                marker.header.frame_id = "map"
                marker.header.stamp = now
                marker.ns = "lanelet_boundary"
                marker.id = marker_id
                marker_id += 1
                marker.type = Marker.LINE_STRIP
                marker.action = Marker.ADD
                marker.scale.x = 0.2
                marker.color.r = 1.0
                marker.color.g = 1.0
                marker.color.b = 1.0
                marker.color.a = 1.0

                for pt in boundary:
                    p = Point()
                    p.x = pt.x
                    p.y = pt.y
                    p.z = 0.05
                    marker.points.append(p)
                marker_array.markers.append(marker)

        for poly in self.osm_polygons:
            marker = Marker()
            marker.header.frame_id = "map"
            marker.header.stamp = now
            marker.ns = "osm_junction"
            marker.id = marker_id
            marker_id += 1
            marker.type = Marker.LINE_STRIP
            marker.action = Marker.ADD
            marker.scale.x = 0.6
            marker.color.r = 1.0
            marker.color.g = 1.0
            marker.color.b = 0.0
            marker.color.a = 1.0

            coords = list(poly.exterior.coords)
            for x, y in coords:
                p = Point()
                p.x = x
                p.y = y
                p.z = 0.2
                marker.points.append(p)
            if coords[0] != coords[-1]:
                p = Point()
                p.x, p.y, p.z = coords[0][0], coords[0][1], 0.2
                marker.points.append(p)
            marker_array.markers.append(marker)

        self.marker_pub.publish(marker_array)

def main(args=None):
    rclpy.init(args=args)
    node = LaneletBoundaryVisualizer()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
