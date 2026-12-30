"""Build the Embu Town dataset: streets, population, sites, walking distances.

Run:  .venv\\Scripts\\python prepare_embu.py

Survey files are used when they exist; otherwise PLACEHOLDER points are made.
Both need the columns point_id, lat, lon:
  data/survey/existing_points.csv   collection points found in the field
  data/survey/candidate_sites.csv   sites agreed with the county office
"""

import json
import re
import urllib.parse
from pathlib import Path

import geopandas as gpd
import numpy as np
import osmnx as ox
import pandas as pd
from shapely import contains_xy, set_precision
from shapely.geometry import mapping

from wasteopt.instance import Instance, straight_line
from wasteopt.spatial import (UTM, WalkNetwork, building_points,
                              describe, population_points, read_buildings, spread_out,
                              to_lonlat, to_utm)

ROOT = Path(__file__).parent
RASTER = ROOT / "data/raw/ken_ppp_2020_constrained.tif"
RASTER_URL = ("https://data.worldpop.org/GIS/Population/Global_2000_2020_Constrained"
              "/2020/maxar_v1/KEN/ken_ppp_2020_constrained.tif")
# Optional second population source; see README.md for the download link.
BUILDINGS = ROOT / "data/raw/ms_buildings_300110101.csv.gz"
BUILDINGS_CACHE = ROOT / "data/raw/embu_buildings.csv"
SURVEY = ROOT / "data/survey"
OUT = ROOT / "data/processed"
BOUNDARY_ID = "W178863862"  # Embu town in OpenStreetMap
BUFFER = 500  # metres of streets kept outside the boundary, for through routes
SITE_GAP = 120  # minimum metres between placeholder candidate sites
N_PLACEHOLDER_EXISTING = 12
NO_VEHICLES = {"path", "footway", "steps", "pedestrian", "track", "corridor",
               "cycleway"}


class SurveyError(ValueError):
    """A problem in a survey file that the user can fix."""


def read_survey(folder, name):
    path = folder / name
    if not path.exists():
        return None
    try:
        df = pd.read_csv(path, dtype={"point_id": str}, encoding="utf-8-sig")
    except (ValueError, UnicodeDecodeError) as e:
        raise SurveyError(f"{name} could not be read as a CSV file: {e}") from e
    missing = {"point_id", "lat", "lon"} - set(df.columns)
    if missing:
        raise SurveyError(f"{name} is missing columns: {', '.join(sorted(missing))}")
    for c in ("lat", "lon"):
        numbers = pd.to_numeric(df[c], errors="coerce")
        wrong = df[numbers.isna() & df[c].notna()]
        if len(wrong):
            raise SurveyError(f"{name}, line {wrong.index[0] + 2}: "
                              f"{c} is not a number: {wrong[c].iloc[0]!r}")
        df[c] = numbers
    clean = df.dropna(subset=["point_id", "lat", "lon"])
    clean = clean.drop_duplicates("point_id").drop_duplicates(["lat", "lon"])
    if clean.empty:
        raise SurveyError(f"{name} has no usable rows")
    # Codes appear in exported spreadsheets, so keep them plain.
    odd = [p for p in clean.point_id if not re.fullmatch(r"\w[\w .\-/]{0,59}", p)]
    if odd:
        raise SurveyError(f"{name}: use only letters, numbers, spaces, - _ . / in "
                          f"point_id, not {odd[0]!r}")
    # Optional: the surveyor's own name for the place.
    if "name" not in clean:
        clean = clean.assign(name="")
    clean["name"] = clean["name"].fillna("").astype(str).str.strip().str[:80]
    formulas = clean[clean["name"].str.match(r"[=+\-@]")]
    if len(formulas):
        raise SurveyError(f"{name}: a name cannot start with = + - or @: "
                          f"{formulas['name'].iloc[0]!r}")
    if not (clean.lat.between(-1, 0) & clean.lon.between(37, 38)).all():
        raise SurveyError(f"{name} has points far from Embu; are lat and lon swapped?")
    print(f"{name}: {len(clean)} used, {len(df) - len(clean)} removed "
          "(missing values or duplicates)")
    return clean.reset_index(drop=True)


def junctions(graph, xy, inside):
    """Places inside the town where at least three drivable streets meet."""
    index = {n: i for i, n in enumerate(graph.nodes)}
    neighbours = [set() for _ in index]
    for a, b, data in graph.edges(data=True):
        kinds = data.get("highway")
        kinds = {kinds} if isinstance(kinds, str) else set(kinds or [])
        if a != b and not kinds & NO_VEHICLES:
            neighbours[index[a]].add(b)
            neighbours[index[b]].add(a)
    busy = np.array([len(s) >= 3 for s in neighbours])
    return xy[busy & inside]


def background(area_lonlat, clip, landmarks):
    """Roads, water, woods and landmarks for a map that needs no internet."""
    major = {"trunk", "primary", "secondary", "tertiary", "trunk_link",
             "primary_link", "secondary_link", "tertiary_link"}
    out = []

    def add(kind, geometry, name):
        geometry = geometry if geometry.geom_type == "Point" else geometry.intersection(clip)
        if not geometry.is_empty:
            name = name.split(";")[0] if isinstance(name, str) else ""
            out.append({"type": "Feature", "properties": {"kind": kind, "name": name},
                        "geometry": mapping(set_precision(geometry, 1e-6))})

    def fetch(tags):
        found = ox.features_from_polygon(area_lonlat, tags)
        return found.reindex(columns=["geometry", "name", *tags]).to_dict("records")

    for r in fetch({"natural": ["water", "wood"], "landuse": ["forest"],
                    "waterway": ["river", "stream"]}):
        flat = r["geometry"].geom_type in ("Polygon", "MultiPolygon")
        wood = r["natural"] == "wood" or r["landuse"] == "forest"
        if flat or isinstance(r["waterway"], str):
            add("wood" if wood else "water" if flat else "river",
                r["geometry"], r["name"])
    for r in fetch({"highway": True}):
        if r["geometry"].geom_type == "LineString":
            kind = ("major" if r["highway"] in major
                    else "path" if r["highway"] in NO_VEHICLES else "minor")
            add(kind, r["geometry"], r["name"])
    known = set()
    for r in fetch({"amenity": ["hospital", "university", "marketplace"]}):
        if isinstance(r["name"], str):
            add("place", r["geometry"].representative_point(), r["name"])
            known.add(r["name"].split(";")[0].strip())
    marks = [(n, g) for n, g in landmarks if n not in known]
    points = gpd.GeoSeries([g.representative_point() for _, g in marks], crs=UTM
                           ).to_crs("EPSG:4326")
    for (name, _), point in zip(marks, points):
        add("landmark", point, name)
    return {"type": "FeatureCollection", "features": out}


def named_places(area_lonlat):
    """Named roads and landmarks near the town, as (name, shape in metres)."""
    kinds = ["highway", "amenity", "shop", "tourism", "office", "leisure",
             "healthcare"]
    found = ox.features_from_polygon(area_lonlat, {k: True for k in kinds})
    found = found[found["name"].notna()].to_crs(UTM)
    is_road = (found.geom_type == "LineString") & found["highway"].notna()

    def pairs(rows):
        return [(str(n).split(";")[0].strip(), g)
                for n, g in zip(rows["name"], rows.geometry)]

    return pairs(found[is_road]), pairs(found[~is_road])


def build(survey: Path = SURVEY, out: Path = OUT) -> dict:
    """Make the whole dataset in `out` and return a short report."""
    if not RASTER.exists():
        raise SystemExit(f"Download {RASTER_URL}\nto {RASTER}")
    out.mkdir(parents=True, exist_ok=True)
    ox.settings.cache_folder = str(ROOT / "data/raw/osm_cache")

    town = ox.geocode_to_gdf(BOUNDARY_ID, by_osmid=True)
    boundary = town.geometry.iloc[0]
    town_utm = town.to_crs(UTM)
    wider = town_utm.buffer(BUFFER).to_crs("EPSG:4326").iloc[0]
    graph = ox.graph_from_polygon(wider, network_type="walk", simplify=False,
                                  retain_all=True)
    lonlat = np.array([(d["x"], d["y"]) for _, d in graph.nodes(data=True)])
    xy = to_utm(lonlat[:, 0], lonlat[:, 1])
    index = {n: i for i, n in enumerate(graph.nodes)}
    edges = np.array([(index[a], index[b]) for a, b in graph.edges()])
    net = WalkNetwork(xy, edges)

    demand_xy, people = population_points(RASTER, boundary)

    sites = read_survey(survey, "candidate_sites.csv")
    existing = read_survey(survey, "existing_points.csv")
    rng = np.random.default_rng(0)
    sites_real, existing_real = sites is not None, existing is not None
    if sites_real:
        site_xy = to_utm(sites.lon, sites.lat)
        site_id = sites.point_id.astype(str).tolist()
        given = sites["name"].tolist()
    else:
        inside = gpd.GeoSeries(gpd.points_from_xy(xy[:, 0], xy[:, 1]), crs=UTM
                               ).within(town_utm.geometry.iloc[0]).to_numpy()
        spots = junctions(graph, xy, inside & net.original_kept)
        site_xy = spots[spread_out(spots, SITE_GAP)]
        site_id = [f"PLACEHOLDER-C{i + 1:03d}" for i in range(len(site_xy))]
        given = [""] * len(site_xy)
    if existing_real:
        # Existing points must be candidates too, or the "optimal" answer
        # could be worse than what is there today.
        here = to_utm(existing.lon, existing.lat)
        apart = straight_line(site_xy, here).min(axis=1) > 5
        site_xy = np.vstack([here, site_xy[apart]])
        site_id = existing.point_id.astype(str).tolist() + [
            s for s, ok in zip(site_id, apart) if ok]
        given = existing["name"].tolist() + [g for g, ok in zip(given, apart) if ok]
        existing_idx = np.arange(len(here))
    else:
        count = min(N_PLACEHOLDER_EXISTING, len(site_xy))
        existing_idx = np.sort(rng.choice(len(site_xy), count, replace=False))

    if len(set(site_id)) < len(site_id):
        twice = next(s for s in site_id if site_id.count(s) > 1)
        raise SurveyError(f"point_id {twice!r} is used for two different places")

    inst = Instance(demand_xy, people, site_xy, net.distances(demand_xy, site_xy),
                    existing_idx)

    np.savez_compressed(out / "embu.npz", demand_xy=inst.demand_xy,
                        weights=inst.weights, site_xy=inst.site_xy,
                        dist=inst.dist, existing=inst.existing,
                        site_id=np.array(site_id))
    where = to_lonlat(demand_xy)
    pd.DataFrame({"demand_id": range(len(people)), "lat": where[:, 1],
                  "lon": where[:, 0], "population": people}
                 ).to_csv(out / "demand_points.csv", index=False)
    where = to_lonlat(site_xy)
    roads, landmarks = named_places(wider)
    places = [describe(p, roads, landmarks) for p in site_xy]
    places = [f"{g} ({p})" if g and p else g or p for g, p in zip(given, places)]
    is_existing = np.isin(np.arange(len(site_xy)), existing_idx)
    pd.DataFrame({"site_id": site_id, "lat": where[:, 1], "lon": where[:, 0],
                  "is_existing": is_existing, "place": places}
                 ).to_csv(out / "sites.csv", index=False)
    town.to_file(out / "boundary.geojson", driver="GeoJSON")
    # Each street segment once, as lon/lat pairs, for drawing maps.
    np.save(out / "streets.npy", lonlat[np.unique(np.sort(edges, axis=1), axis=0)])

    (out / "background.geojson").write_text(json.dumps(
        background(wider, wider, landmarks)), encoding="utf-8")

    second = out / "embu_buildings.npz"
    houses = []
    if BUILDINGS.exists() or BUILDINGS_CACHE.exists():
        houses = read_buildings(BUILDINGS, boundary, BUILDINGS_CACHE)
        other_xy, other_people = building_points(RASTER, houses, people.sum())
        np.savez_compressed(second, demand_xy=other_xy, weights=other_people,
                            site_xy=site_xy, existing=existing_idx,
                            dist=net.distances(other_xy, site_xy))
    else:
        second.unlink(missing_ok=True)

    # NFR1: 30 random pairs to measure on foot or with a mapping service.
    i, j = rng.integers(len(people), size=30), rng.integers(len(site_xy), size=30)
    a, b = to_lonlat(demand_xy[i]), to_lonlat(site_xy[j])
    pd.DataFrame({
        "from_lat": a[:, 1], "from_lon": a[:, 0], "to_lat": b[:, 1],
        "to_lon": b[:, 0], "computed_m": inst.dist[i, j].round(),
        "measured_m": "",
        "directions": [
            "https://www.google.com/maps/dir/?" + urllib.parse.urlencode({
                "api": 1, "origin": f"{p[1]:.6f},{p[0]:.6f}",
                "destination": f"{q[1]:.6f},{q[0]:.6f}", "travelmode": "walking"})
            for p, q in zip(a, b)],
    }).to_csv(out / "distance_check.csv", index=False)

    access = net.access(demand_xy)
    line = straight_line(demand_xy, site_xy)
    far = line > 200
    report = {
        "area_km2": round(float(town_utm.area.iloc[0]) / 1e6, 2),
        "population": round(float(people.sum())),
        "demand_points": len(people),
        "candidate_sites": len(site_xy),
        "candidate_sites_are_real": sites_real,
        "existing_points": len(existing_idx),
        "existing_points_are_real": existing_real,
        "points_outside_town": int((~contains_xy(
            town_utm.geometry.iloc[0], site_xy[:, 0], site_xy[:, 1])).sum()),
        "buildings": len(houses),
        "street_km": round(net.metres_total / 1000, 1),
        "street_km_removed_as_disconnected": round(
            (net.metres_total - net.metres_kept) / 1000, 1),
        "demand_to_street_m_median": round(float(np.median(access)), 1),
        "demand_to_street_m_max": round(float(access.max()), 1),
        "people_over_200m_from_a_street": round(float(people[access > 200].sum())),
        "walking_over_straight_line_median": round(
            float(np.median(inst.dist[far] / line[far])), 2),
    }
    (out / "report.json").write_text(json.dumps(report, indent=2))
    return report


def main():
    try:
        report = build()
    except SurveyError as e:
        raise SystemExit(f"Survey file problem: {e}")
    print(json.dumps(report, indent=2))
    if not (report["candidate_sites_are_real"] and report["existing_points_are_real"]):
        print("\nWARNING: placeholder points in use. Do not report these results.")


if __name__ == "__main__":
    main()
