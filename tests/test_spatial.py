import gzip
import json

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import LineString, Point, box

from wasteopt.instance import straight_line
from wasteopt.spatial import (WalkNetwork, building_points, describe,
                              population_points, read_buildings, spread_out, to_lonlat, to_utm)


@pytest.fixture
def net():
    # An L-shaped street, plus a separate short street that must be dropped.
    xy = np.array([[0, 0], [100, 0], [100, 100], [500, 500], [510, 500]], float)
    return WalkNetwork(xy, np.array([[0, 1], [1, 0], [1, 2], [3, 4]]))


def test_walks_along_streets_not_through_blocks(net):
    d = net.distances(np.array([[0., 0]]), np.array([[100., 100]]))
    assert d[0, 0] == pytest.approx(200)


def test_adds_the_walk_to_the_street(net):
    # Both points sit mid-street: 10 m off, 40 m along, then 5 m off.
    d = net.distances(np.array([[20., -10]]), np.array([[60., 5]]))
    assert d[0, 0] == pytest.approx(55)


def test_drops_disconnected_streets(net):
    assert net.metres_total == pytest.approx(210)
    assert net.metres_kept == pytest.approx(200)
    assert net.original_kept.tolist() == [True, True, True, False, False]


def test_network_never_shorter_than_straight_line(net):
    rng = np.random.default_rng(0)
    a, b = rng.uniform(-50, 150, (40, 2)), rng.uniform(-50, 150, (30, 2))
    assert (net.distances(a, b) >= straight_line(a, b) - 1e-6).all()


def test_projection_round_trip_and_scale():
    lonlat = np.array([[37.4584, -0.5377], [37.4584, -0.5287]])
    xy = to_utm(lonlat[:, 0], lonlat[:, 1])
    assert np.allclose(to_lonlat(xy), lonlat)
    assert np.linalg.norm(xy[0] - xy[1]) == pytest.approx(995, abs=3)


def test_population_uses_only_cells_inside_the_boundary(tmp_path):
    grid = np.arange(16, dtype="float32").reshape(4, 4)
    grid[1, 1] = -99999  # no data
    path = tmp_path / "pop.tif"
    with rasterio.open(path, "w", driver="GTiff", height=4, width=4, count=1,
                       dtype="float32", crs="EPSG:4326", nodata=-99999,
                       transform=from_origin(37, 0, 0.01, 0.01)) as dst:
        dst.write(grid, 1)
    # Covers the centre four cells: 5 (no data), 6, 9 and 10.
    xy, people = population_points(path, box(37.01, -0.03, 37.03, -0.01))
    assert sorted(people) == [6, 9, 10]
    assert to_lonlat(xy)[people == 6][0] == pytest.approx([37.025, -0.015])


def test_spread_out():
    xy = np.array([[0, 0], [5, 0], [20, 0], [24, 0]], float)
    assert spread_out(xy, 10).tolist() == [0, 2]


def test_buildings_share_out_the_population(tmp_path):
    def house(lon, lat, size):
        ring = [[lon, lat], [lon + size, lat], [lon + size, lat + size],
                [lon, lat + size], [lon, lat]]
        return json.dumps({"geometry": {"type": "Polygon", "coordinates": [ring]}})

    # Two houses share a cell, one twice as wide is elsewhere, one is outside.
    source = tmp_path / "b.gz"
    with gzip.open(source, "wt") as f:
        f.write("\n".join([house(37.001, -0.005, 1e-4), house(37.004, -0.005, 1e-4),
                           house(37.025, -0.025, 2e-4), house(38, -0.5, 1e-4)]))
    town = box(37, -0.04, 37.04, 0)
    houses = read_buildings(source, town, tmp_path / "cache.csv")
    assert len(houses) == 3
    assert houses[0, 2] == pytest.approx(11.1 ** 2, rel=0.02)
    source.unlink()  # the second read uses the saved copy
    assert np.allclose(read_buildings(source, town, tmp_path / "cache.csv"), houses)

    path = tmp_path / "pop.tif"
    with rasterio.open(path, "w", driver="GTiff", height=4, width=4, count=1,
                       dtype="float32", crs="EPSG:4326",
                       transform=from_origin(37, 0, 0.01, 0.01)) as dst:
        dst.write(np.zeros((4, 4), "float32"), 1)
    xy, people = building_points(path, houses, 600)
    assert people == pytest.approx([200, 400], rel=0.01)
    assert to_lonlat(xy)[0] == pytest.approx([37.005, -0.005])


def test_describe():
    roads = [("Main Street", LineString([(0, 0), (1000, 0)]))]
    marks = [("Market", Point(500, 0)), ("School", box(0, 100, 50, 150))]
    assert describe((500, 80), roads, marks) == "80 m north of Market"
    assert describe((400, 10), roads, marks) == "Main Street, 100 m west of Market"
    assert describe((60, 120), roads, marks) == "Next to School"
    assert describe((5, 500), [], []) == ""
