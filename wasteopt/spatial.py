"""Turns streets, population and point locations into an Instance.

All coordinates are metres in WGS 84 / UTM zone 37S (EPSG:32737).
"""

import gzip
import json

import numpy as np
import rasterio
from rasterio.features import geometry_mask
from rasterio.windows import Window, from_bounds
from pyproj import Transformer
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree
from shapely.geometry import Point, Polygon, shape
from shapely.prepared import prep

UTM = "EPSG:32737"
_TO_UTM = Transformer.from_crs("EPSG:4326", UTM, always_xy=True)


def to_utm(lon, lat) -> np.ndarray:
    return np.column_stack(_TO_UTM.transform(np.asarray(lon), np.asarray(lat)))


def to_lonlat(xy) -> np.ndarray:
    xy = np.asarray(xy, float)
    return np.column_stack(
        _TO_UTM.transform(xy[:, 0], xy[:, 1], direction="INVERSE"))


class WalkNetwork:
    """Streets as an undirected graph; people walk both ways.

    Long street segments are split every `spacing` metres, so a point is
    snapped to a nearby place on its street, not to a distant junction. Only
    the largest connected part is kept.
    """

    def __init__(self, xy: np.ndarray, edges: np.ndarray, spacing: float = 20):
        points, count = [np.asarray(xy, float)], len(xy)
        links = []
        for a, b in np.unique(np.sort(edges, axis=1), axis=0):
            if a == b:
                continue
            length = np.linalg.norm(xy[b] - xy[a])
            parts = max(1, int(np.ceil(length / spacing)))
            inner = np.arange(count, count + parts - 1)
            if parts > 1:
                t = np.arange(1, parts)[:, None] / parts
                points.append(xy[a] + t * (xy[b] - xy[a]))
                count += parts - 1
            chain = np.concatenate([[a], inner, [b]])
            links.append(np.column_stack(
                [chain[:-1], chain[1:], np.full(parts, length / parts)]))
        all_xy, links = np.vstack(points), np.vstack(links)
        # Two nodes at one place would give a zero length, which a sparse graph
        # reads as "no street", so use a millimetre at least.
        graph = coo_matrix((np.maximum(links[:, 2], 1e-3),
                            (links[:, 0].astype(int), links[:, 1].astype(int))),
                           shape=(count, count)).tocsr()
        _, part = connected_components(graph, directed=False)
        keep = part == np.bincount(part).argmax()
        self.xy = all_xy[keep]
        self.graph = graph[keep][:, keep]
        self.original_kept = keep[:len(xy)]
        self.metres_total = float(links[:, 2].sum())
        self.metres_kept = float(self.graph.sum())
        self._tree = cKDTree(self.xy)

    def distances(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Walking distance from each point in a to each in b, including the
        straight walk between each point and its street."""
        gap_a, node_a = self._tree.query(a)
        gap_b, node_b = self._tree.query(b)
        d = dijkstra(self.graph, directed=False, indices=node_b)[:, node_a].T
        return d + gap_a[:, None] + gap_b[None, :]

    def access(self, points: np.ndarray) -> np.ndarray:
        """Straight distance from each point to its nearest street."""
        return self._tree.query(points)[0]


def population_points(raster_path, boundary_lonlat) -> tuple[np.ndarray, np.ndarray]:
    """Populated grid cells whose centre lies inside the boundary."""
    with rasterio.open(raster_path) as src:
        if src.crs.to_epsg() != 4326:
            raise ValueError("expected a population grid in EPSG:4326")
        window = from_bounds(*boundary_lonlat.bounds, src.transform)
        top, left = max(0, int(window.row_off)), max(0, int(window.col_off))
        bottom = min(src.height, int(np.ceil(window.row_off + window.height)) + 1)
        right = min(src.width, int(np.ceil(window.col_off + window.width)) + 1)
        window = Window(left, top, right - left, bottom - top)
        grid = src.read(1, window=window, masked=True).filled(0).astype(float)
        transform = src.window_transform(window)
    inside = geometry_mask([boundary_lonlat], grid.shape, transform, invert=True)
    rows, cols = np.nonzero(inside & (grid > 0))
    lon, lat = rasterio.transform.xy(transform, rows, cols)
    return to_utm(lon, lat), grid[rows, cols]


COMPASS = ("east", "north-east", "north", "north-west", "west", "south-west",
           "south", "south-east")


def describe(point, roads, landmarks) -> str:
    """Words for a place, such as "Mama Ngina Street, 80 m north of Embu Market".

    roads and landmarks are lists of (name, shape) in metres.
    """
    here, parts = Point(point), []
    if roads:
        name, road = min(roads, key=lambda r: r[1].distance(here))
        if road.distance(here) <= 25:
            parts.append(name)
    if landmarks:
        name, mark = min(landmarks, key=lambda m: m[1].distance(here))
        gap = mark.distance(here)
        if gap <= 30:
            parts.append(f"next to {name}")
        else:
            centre = mark.representative_point()
            angle = np.degrees(np.arctan2(here.y - centre.y, here.x - centre.x))
            way = COMPASS[round(angle / 45) % 8]
            parts.append(f"{max(10, round(gap, -1)):.0f} m {way} of {name}")
    text = ", ".join(parts)
    return text[:1].upper() + text[1:]


def spread_out(xy: np.ndarray, min_gap: float) -> np.ndarray:
    """Indices of points at least min_gap apart, keeping earlier ones first."""
    tree, dropped, kept = cKDTree(xy), np.zeros(len(xy), bool), []
    for i in range(len(xy)):
        if not dropped[i]:
            kept.append(i)
            dropped[tree.query_ball_point(xy[i], min_gap)] = True
    return np.array(kept, int)


def read_buildings(gz_path, boundary_lonlat, cache_path) -> np.ndarray:
    """Buildings inside the boundary, as rows of lon, lat, footprint area (m2).

    The Microsoft file covers a much larger region, so the town's part is saved
    in cache_path the first time.
    """
    if cache_path.exists():
        return np.loadtxt(cache_path, delimiter=",", skiprows=1, ndmin=2)
    west, south, east, north = boundary_lonlat.bounds
    town, rows = prep(boundary_lonlat), []
    with gzip.open(gz_path, "rt", encoding="utf-8") as lines:
        for text in lines:
            shape_ = json.loads(text)["geometry"]
            lon, lat = shape_["coordinates"][0][0][:2]
            if not (west < lon < east and south < lat < north):
                continue
            building = shape(shape_)
            if town.contains(building.centroid):
                ring = np.array(building.exterior.coords)[:, :2]
                rows.append((building.centroid.x, building.centroid.y,
                             Polygon(to_utm(ring[:, 0], ring[:, 1])).area))
    out = np.array(rows).reshape(-1, 3)
    np.savetxt(cache_path, out, delimiter=",", header="lon,lat,area_m2", comments="")
    return out


def building_points(raster_path, buildings, total) -> tuple[np.ndarray, np.ndarray]:
    """A second population estimate: `total` people shared out by building
    footprint area, on the same grid cells as the population map."""
    with rasterio.open(raster_path) as src:
        rows, cols = rasterio.transform.rowcol(src.transform, buildings[:, 0],
                                               buildings[:, 1])
        cells, which = np.unique(np.column_stack([rows, cols]).astype(int), axis=0,
                                 return_inverse=True)
        area = np.bincount(which.ravel(), weights=buildings[:, 2])
        lon, lat = rasterio.transform.xy(src.transform, cells[:, 0], cells[:, 1])
    return to_utm(lon, lat), area / area.sum() * total
