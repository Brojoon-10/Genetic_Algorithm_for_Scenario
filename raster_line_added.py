# import sys
# import os
# import numpy as np
# import fiona
# import geopandas as gpd
# from matplotlib import pyplot as plt
# from shapely.geometry import Polygon, LineString, mapping
# import rasterio
# import rasterio.features
# import cv2
# from geocube.api.core import make_geocube

# import lanelet2
# from lanelet2.projection import UtmProjector
# from lanelet2.io import Origin

# # ==============================================================================
# # 1. 주행 가능 영역(Drivable Area) 래스터 생성
# # ==============================================================================
# print("--- 1. 주행 가능 영역(Drivable Area) 래스터 생성 시작 ---")

# class lanelet2polygon:
#     def __init__(self, filename, origin_lat, origin_lon):
#         self.map = self.load_map(filename, origin_lat, origin_lon)

#     def load_map(self, filename, origin_lat, origin_lon):
#         proj = UtmProjector(Origin(origin_lat, origin_lon))
#         try:
#             return lanelet2.io.load(filename, proj)
#         except lanelet2.io.ParseError as e:
#             print(f"맵 로딩 실패: {filename} 파일에 문제가 있습니다. 에러: {e}")
#             sys.exit(1)

# ORIGIN_LAT, ORIGIN_LON = 0.0245645453084227, -73.462179936136
# DRIVABLE_AREA_OSM_FILE = '/home/hj/Carla_HB/script/map/centerline_added_boston.osm'
# LINE_MARKINGS_OSM_FILE = '/home/hj/Carla_HB/script/map/boston_with_every_junction_for_raster.osm'
# DRIVABLE_AREA_SHP_PATH = '/home/hj/Carla_HB/script/rasterized_image/boston_seaport/shp/drivable_area_boston.shp'
# OUTPUT_TIFF_PATH = '/home/hj/Carla_HB/script/rasterized_image/boston_seaport/lane_markings.tif'

# polygon_loader = lanelet2polygon(DRIVABLE_AREA_OSM_FILE, ORIGIN_LAT, ORIGIN_LON)
# polygons = []
# for lanelet in polygon_loader.map.laneletLayer:
#     pts_ll = [(p.x, p.y) for p in lanelet.leftBound]
#     pts_lr = [(p.x, p.y) for p in lanelet.rightBound]
#     pts_lr.reverse()
#     pts = pts_ll + pts_lr
#     if len(pts) >= 3: polygons.append(Polygon(pts))

# schema = {'geometry': 'Polygon', 'properties': {'drivable': 'int'}}
# with fiona.open(DRIVABLE_AREA_SHP_PATH, 'w', 'ESRI Shapefile', schema) as c:
#     for poly in polygons: c.write({'geometry': mapping(poly), 'properties': {'drivable': 1}})

# shp = gpd.read_file(DRIVABLE_AREA_SHP_PATH)
# raster = make_geocube(shp, measurements=["drivable"], resolution=(0.25, 0.25))
# drivable_raster_data = raster.drivable.data
# drivable_raster_data[np.isnan(drivable_raster_data)] = 0
# drivable_raster_data = drivable_raster_data.astype(np.uint8)
# print("--- 주행 가능 영역 래스터 생성 완료 ---")

# # ==============================================================================
# # 2. 차선(Lane Markings) 래스터 생성 (새롭고 안정적인 필터링)
# # ==============================================================================
# print("\n--- 2. 차선(Lane Markings) 래스터 생성 시작 ---")

# line_map_loader = lanelet2polygon(LINE_MARKINGS_OSM_FILE, ORIGIN_LAT, ORIGIN_LON)
# line_map = line_map_loader.map

# # 2-1. 안정적인 필터링: 제외할 Way ID 수집
# # 먼저, 모든 Lanelet의 '진짜' 경계선으로 사용되는 LineString의 ID를 모두 수집합니다.
# boundary_ids = set()
# for lanelet in line_map.laneletLayer:
#     boundary_ids.add(lanelet.leftBound.id)
#     boundary_ids.add(lanelet.rightBound.id)

# # '진짜' 경계선이 아닌 모든 LineString(센터라인, 교차로 폴리곤 등)을 제외 목록에 추가합니다.
# excluded_way_ids = set()
# for linestring in line_map.lineStringLayer:
#     if linestring.id not in boundary_ids:
#         excluded_way_ids.add(linestring.id)

# print(f"안정적인 필터링 적용: 총 {len(excluded_way_ids)}개의 비-경계선(센터라인, 폴리곤 등)을 제외합니다.")

# # 2-2. Way를 실선과 점선으로 분류
# solid_lines, dashed_lines = [], []
# for linestring in line_map.lineStringLayer:
#     # 제외 목록에 있거나, 경계선 목록에 없는(중복확인) LineString은 건너뜁니다.
#     if linestring.id in excluded_way_ids or linestring.id not in boundary_ids:
#         continue
#     points = [(pt.x, pt.y) for pt in linestring]
#     if len(points) < 2: continue
#     line_geom = LineString(points)
#     if 'lane_change' in linestring.attributes and linestring.attributes['lane_change'] == 'yes':
#         dashed_lines.append(line_geom)
#     else:
#         solid_lines.append(line_geom)

# print(f"최종 분류 결과: 실선 {len(solid_lines)}개, 점선 {len(dashed_lines)}개")

# # 2-3. OpenCV를 사용하여 차선을 직접 래스터에 그리기
# SOLID_VALUE, DASHED_VALUE = 255, 128
# target_transform = raster.rio.transform()
# target_shape = raster.drivable.shape

# def world_to_pixel(x, y, transform):
#     col = int((x - transform.c) / transform.a)
#     row = int((y - transform.f) / transform.e)
#     return col, row

# def draw_dashed_line(image, pt1, pt2, color, thickness=1, dash_length=8, gap_length=5):
#     dist = ((pt1[0] - pt2[0])**2 + (pt1[1] - pt2[1])**2)**0.5
#     if dist == 0: return
#     total_segment_length = dash_length + gap_length
#     if total_segment_length == 0: return
#     dashes = int(dist / total_segment_length)
#     for i in range(dashes + 1):
#         start_ratio = i * total_segment_length / dist
#         end_ratio = (i * total_segment_length + dash_length) / dist
#         s_x = int(pt1[0] * (1 - start_ratio) + pt2[0] * start_ratio)
#         s_y = int(pt1[1] * (1 - start_ratio) + pt2[1] * start_ratio)
#         e_x = int(pt1[0] * (1 - end_ratio) + pt2[0] * end_ratio)
#         e_y = int(pt1[1] * (1 - end_ratio) + pt2[1] * end_ratio)
#         cv2.line(image, (s_x, s_y), (e_x, e_y), color, thickness)

# line_raster_data = np.zeros(target_shape, dtype=np.uint8)

# for lines, value, is_dashed in [(solid_lines, SOLID_VALUE, False), (dashed_lines, DASHED_VALUE, True)]:
#     for line in lines:
#         for i in range(len(line.coords) - 1):
#             p1, p2 = line.coords[i], line.coords[i+1]
#             pt1_pixel = world_to_pixel(p1[0], p1[1], target_transform)
#             pt2_pixel = world_to_pixel(p2[0], p2[1], target_transform)
#             if is_dashed:
#                 draw_dashed_line(line_raster_data, pt1_pixel, pt2_pixel, value, thickness=1)
#             else:
#                 cv2.line(line_raster_data, pt1_pixel, pt2_pixel, value, thickness=1)

# print("--- 차선 래스터 생성 완료 ---")

# # ==============================================================================
# # 3. 결과 시각화 및 저장
# # ==============================================================================
# print("\n--- 3. 결과 시각화 ---")

# plt.figure(figsize=(12, 12))
# plt.imshow(drivable_raster_data, cmap='gray')
# plt.title("Drivable Area Raster")
# plt.show()

# plt.figure(figsize=(12, 12))
# plt.imshow(line_raster_data, cmap='gray', vmin=0, vmax=255) 
# plt.title("Lane Markings Raster (Stable Filtering)")
# cbar = plt.colorbar(ticks=[0, DASHED_VALUE, SOLID_VALUE])
# cbar.ax.set_yticklabels(['Background/Filtered', 'Dashed', 'Solid'])
# plt.show()

# with rasterio.open(
#     OUTPUT_TIFF_PATH, 'w', driver='GTiff', 
#     height=line_raster_data.shape[0], width=line_raster_data.shape[1], 
#     count=1, dtype=line_raster_data.dtype, crs=raster.rio.crs, 
#     transform=target_transform
# ) as dst:
#     dst.write(line_raster_data, 1)
# print(f"\n차선 래스터가 '{OUTPUT_TIFF_PATH}' 경로에 최종 저장되었습니다.")



import sys
import os
import numpy as np
import fiona
import geopandas as gpd
from matplotlib import pyplot as plt
from shapely.geometry import Polygon, LineString, mapping
import rasterio as rio
import rasterio.features
import cv2
from geocube.api.core import make_geocube
import xarray as xr # xarray 추가

import lanelet2
from lanelet2.projection import UtmProjector
from lanelet2.io import Origin
from lanelet2.core import GPSPoint

# ==============================================================================
# 1. 기존 코드 기반: 주행 가능 영역(Drivable Area) 래스터 생성
# ==============================================================================
print("--- 1. 주행 가능 영역(Drivable Area) 래스터 생성 시작 ---")

# --- 설정 변수 ---
ORIGIN_LAT, ORIGIN_LON = 0.0245645453084227, -73.462179936136
# 기존 코드에서 사용하던 파일 (주행 가능 영역용)
DRIVABLE_AREA_OSM_FILE = '/home/hj/Carla_HB/script/map/centerline_added_boston.osm'
# 추가된 파일 (차선 정보용)
LINE_MARKINGS_OSM_FILE = '/home/hj/Carla_HB/script/map/boston_with_every_junction_for_raster.osm'
# 출력 경로
DRIVABLE_AREA_SHP_PATH = '/home/hj/Carla_HB/script/rasterized_image/boston_seaport/shp/drivable_area_boston.shp'
OUTPUT_TIFF_PATH = '/home/hj/Carla_HB/script/rasterized_image/boston_seaport/lane_markings.tif'


# Lanelet 맵 로드 함수 (독립적인 함수로 변경하여 재사용성 높임)
def load_lanelet_map(filename, lat, lon):
    proj = UtmProjector(Origin(lat, lon))
    try:
        return lanelet2.io.load(filename, proj)
    except lanelet2.io.ParseError as e:
        print(f"맵 로딩 실패: {filename} 파일에 문제가 있습니다. 에러: {e}")
        sys.exit(1)

# drivable area 생성
drivable_map = load_lanelet_map(DRIVABLE_AREA_OSM_FILE, ORIGIN_LAT, ORIGIN_LON)
polygons = []
for lanelet in drivable_map.laneletLayer:
    pts_ll = [(p.x, p.y) for p in lanelet.leftBound]
    pts_lr = [(p.x, p.y) for p in lanelet.rightBound]
    pts_lr.reverse()
    pts = pts_ll + pts_lr
    if len(pts) >= 3:
        polygons.append(Polygon(pts))

schema = {
    'geometry': 'Polygon',
    'properties' : {'drivable': 'int'},
}

with fiona.open(DRIVABLE_AREA_SHP_PATH, 'w', 'ESRI Shapefile', schema) as c:
    for p in polygons:
        c.write({
            'geometry': mapping(p),
            'properties' : {'drivable' : 1}
        })

shp = gpd.read_file(DRIVABLE_AREA_SHP_PATH)
raster = make_geocube(
    shp,
    measurements=["drivable"],
    resolution=(0.25,0.25),
)

drivable_raster_data = raster.drivable.data
drivable_raster_data[np.isnan(drivable_raster_data)] = 0
drivable_raster_data = drivable_raster_data.astype(np.uint8)

print("--- 주행 가능 영역 래스터 생성 완료 ---")
print("기존 코드의 좌표계, 크기, 해상도를 기준으로 차선 맵을 생성합니다.")


# ==============================================================================
# 2. 기능 추가: 차선 필터링 및 래스터화
# ==============================================================================
print("\n--- 2. 차선(Lane Markings) 래스터 생성 시작 ---")

line_map = load_lanelet_map(LINE_MARKINGS_OSM_FILE, ORIGIN_LAT, ORIGIN_LON)

# 2-1. 안정적인 필터링
boundary_ids = set()
for lanelet in line_map.laneletLayer:
    boundary_ids.add(lanelet.leftBound.id)
    boundary_ids.add(lanelet.rightBound.id)

excluded_way_ids = set()
for linestring in line_map.lineStringLayer:
    if linestring.id not in boundary_ids:
        excluded_way_ids.add(linestring.id)

print(f"안정적인 필터링 적용: 총 {len(excluded_way_ids)}개의 비-경계선(센터라인, 폴리곤 등)을 제외합니다.")

# 2-2. Way를 실선과 점선으로 분류
solid_lines, dashed_lines = [], []
for linestring in line_map.lineStringLayer:
    if linestring.id in excluded_way_ids or linestring.id not in boundary_ids:
        continue
    points = [(pt.x, pt.y) for pt in linestring]
    if len(points) < 2: continue
    line_geom = LineString(points)
    if 'lane_change' in linestring.attributes and linestring.attributes['lane_change'] == 'yes':
        dashed_lines.append(line_geom)
    else:
        solid_lines.append(line_geom)

print(f"최종 분류 결과: 실선 {len(solid_lines)}개, 점선 {len(dashed_lines)}개")

# 2-3. OpenCV를 사용하여 차선을 직접 래스터에 그리기
SOLID_VALUE, DASHED_VALUE = 255, 128
# 기존 raster 객체의 그리드 정보를 그대로 사용
target_transform = raster.rio.transform()
target_shape = raster.drivable.shape

def world_to_pixel(x, y, transform):
    col = int((x - transform.c) / transform.a)
    row = int((y - transform.f) / transform.e)
    return col, row

def draw_dashed_line(image, pt1, pt2, color, thickness=1, dash_length=8, gap_length=5):
    dist = ((pt1[0] - pt2[0])**2 + (pt1[1] - pt2[1])**2)**0.5
    if dist == 0: return
    total_segment_length = dash_length + gap_length
    if total_segment_length == 0: return
    dashes = int(dist / total_segment_length)
    for i in range(dashes + 1):
        start_ratio = i * total_segment_length / dist
        end_ratio = (i * total_segment_length + dash_length) / dist
        s_x = int(pt1[0] * (1 - start_ratio) + pt2[0] * start_ratio)
        s_y = int(pt1[1] * (1 - start_ratio) + pt2[1] * start_ratio)
        e_x = int(pt1[0] * (1 - end_ratio) + pt2[0] * end_ratio)
        e_y = int(pt1[1] * (1 - end_ratio) + pt2[1] * end_ratio)
        cv2.line(image, (s_x, s_y), (e_x, e_y), color, thickness)

line_raster_data = np.zeros(target_shape, dtype=np.uint8)
for lines, value, is_dashed in [(solid_lines, SOLID_VALUE, False), (dashed_lines, DASHED_VALUE, True)]:
    for line in lines:
        for i in range(len(line.coords) - 1):
            p1, p2 = line.coords[i], line.coords[i+1]
            pt1_pixel = world_to_pixel(p1[0], p1[1], target_transform)
            pt2_pixel = world_to_pixel(p2[0], p2[1], target_transform)
            if is_dashed:
                draw_dashed_line(line_raster_data, pt1_pixel, pt2_pixel, value, thickness=1)
            else:
                cv2.line(line_raster_data, pt1_pixel, pt2_pixel, value, thickness=1)

print("--- 차선 래스터 생성 완료 ---")

# ==============================================================================
# 3. 결과 시각화 및 저장 (기존 코드 방식과 동일하게)
# ==============================================================================
print("\n--- 3. 결과 시각화 ---")

# 시각화 1: Drivable Area (기존 코드 방식)
print("Drivable Area Raster 시각화 (기존 코드 방식, 월드 좌표계)")
raster.drivable.plot(figsize=(10, 10))
plt.title("Drivable Area Raster (World Coordinates)")
plt.show()

# 시각화 2: Lane Markings (새로 생성된 데이터를 기존 좌표계에 맞춤)
print("Lane Markings Raster 시각화 (월드 좌표계)")
# Numpy 배열을 기존 raster와 동일한 좌표계를 갖는 xarray.DataArray로 변환
lane_markings_raster = xr.DataArray(
    line_raster_data,
    coords=raster.drivable.coords,
    dims=raster.drivable.dims,
    name="lane_markings"
)
lane_markings_raster.plot(figsize=(10, 10), cmap='gray', vmin=0, vmax=255)
plt.title("Lane Markings Raster (World Coordinates)")
plt.show()

# 파일 저장
with rasterio.open(
    OUTPUT_TIFF_PATH, 'w', driver='GTiff', 
    height=line_raster_data.shape[0], width=line_raster_data.shape[1], 
    count=1, dtype=line_raster_data.dtype, crs=raster.rio.crs, 
    transform=target_transform
) as dst:
    dst.write(line_raster_data, 1)
print(f"\n차선 래스터가 '{OUTPUT_TIFF_PATH}' 경로에 최종 저장되었습니다.")