import sys
import os
import numpy as np
import fiona
import geopandas as gpd
from matplotlib import pyplot as plt
from shapely.geometry import Point, LineString, Polygon, box, mapping
from shapely.ops import unary_union
from shapely.prepared import prep
from geocube.api.core import make_geocube
import rasterio as rio
import rasterio.features
from rasterio.mask import mask
from pyproj import Transformer

import lanelet2
from lanelet2.projection import UtmProjector
from lanelet2.io import Origin
from lanelet2.core import GPSPoint


class lanelet2polygon:
    def __init__(self):
        self.map = self.load_map()
        self.polylayer = lanelet2.core.PolygonLayer

    def load_map(self):
        # proj = lanelet2.projection.UtmProjector(lanelet2.io.Origin(35.6475476,128.4026479))
        proj = lanelet2.projection.UtmProjector(lanelet2.io.Origin(0.0245645453084227, -73.462179936136))
        # filename = '/home/hj/Carla_HB/script/map/HMCL_Racing_Odom_shifted.osm'
        filename = '/home/hj/Carla_HB/script/map/centerline_added_boston.osm'
        laneletmap = lanelet2.io.load(filename, proj)
        
        return laneletmap
max_y = 0
polygon = lanelet2polygon()
bounds = []

polygons = []
for lanelet in polygon.map.laneletLayer:
    ll = lanelet.leftBound
    lr = lanelet.rightBound
    pts_ll = []
    pts_lr = []
    for points in ll:
        if points.y > max_y:
            max_y = points.y
        pt = (points.x, points.y)
        pts_ll.append(pt)
    for points in lr:
        if points.y > max_y:
            max_y = points.y
        pt = (points.x, points.y)
        pts_lr.insert(0,pt)
    # print(pts_lr)
    pts = pts_ll + pts_lr
    poly = Polygon(pts)
    # print(poly.bounds)
    bounds.append(poly.bounds)
    polygons.append(poly)

schema = {
    'geometry': 'Polygon',
    'properties' : {'drivable': 'int'},
}

with fiona.open('/home/hj/Carla_HB/script/rasterized_image/boston_seaport/shp/test_boston.shp', 'w', 'ESRI Shapefile', schema) as c:
    for p in range(len(polygons)):
        c.write({
            'geometry':mapping(polygons[p]),
            'properties' : {'drivable' : 1}
        })

shp = gpd.read_file("/home/hj/Carla_HB/script/rasterized_image/boston_seaport/shp")
# print(shp)
raster = make_geocube(
    shp,
    measurements=["drivable"],
    resolution=(0.25,0.25),
)

# with fiona.open('/home/hj/Carla_HB/script/rasterized_image/hmcl_racing/shp/test.shp', 'w', 'ESRI Shapefile', schema) as c:
#     for p in range(len(polygons)):
#         c.write({
#             'geometry':mapping(polygons[p]),
#             'properties' : {'drivable' : 1}
#         })

# shp = gpd.read_file("/home/hj/Carla_HB/script/rasterized_image/hmcl_racing/shp")
# raster = make_geocube(
#     shp,
#     measurements=["drivable"],
#     resolution=(0.25,0.25),
# )


r = raster.drivable
transform = r.rio.transform()
res = transform.a
origin_x = transform.c
origin_y = transform.f
height = r.shape[0]

x_idx = int(round((- origin_x) / res))
y_idx = int(round((- origin_y) / res))
y_idx_flipped = height - y_idx

print(f"x_index: {x_idx}")
print(f"y_index: {y_idx_flipped}")

a = raster.drivable.data
a[np.isnan(a)] = 0
# print(a)
a.astype(np.uint8)
# print(a.sum(axis=0))
raster.drivable.plot()

plt.show()
# raster["drivable"].rio.to_raster('raster.tif')