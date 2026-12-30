import json
import secrets
import time

import numpy as np
import psycopg
import pytest
from fastapi.testclient import TestClient

from server.app import create_app
from prepare_embu import read_survey
from server import localdb
from server.auth import hash_password, password_matches
from server.store import Store
from wasteopt.instance import synthetic_town
from wasteopt.spatial import to_lonlat


PASSWORD = "correct horse battery"


@pytest.fixture(scope="module")
def database():
    """A temporary database, removed afterwards."""
    started = localdb.start()
    name = f"test_{secrets.token_hex(6)}"
    yield localdb.url(name)
    with psycopg.connect(localdb.url("postgres"), autocommit=True) as db:
        db.execute(f"DROP DATABASE {name} WITH (FORCE)")
    if started:
        localdb.stop()


def build(survey, d):
    """A small made-up town in place of the real, slow rebuild."""
    d.mkdir(exist_ok=True)
    found = read_survey(survey, "existing_points.csv")
    t = synthetic_town(n_demand=60, n_sites=15, n_existing=4, grid=12)
    existing = t.existing if found is None else np.arange(len(found))
    home = np.array([330000, 9940000])
    np.savez(d / "embu.npz", demand_xy=t.demand_xy + home, weights=t.weights,
             site_xy=t.site_xy + home, dist=t.dist, existing=existing,
             site_id=np.array([f"S{i}" for i in range(15)]))
    a = to_lonlat(t.demand_xy + home)
    (d / "sites.csv").write_text("place\n" + "".join(f"Place {i}\n" for i in range(15)))
    (d / "background.geojson").write_text('{"type":"FeatureCollection","features":[]}')
    np.save(d / "streets.npy", a[:10].reshape(5, 2, 2))
    ring = [a[0].tolist(), a[1].tolist(), a[2].tolist(), a[0].tolist()]
    (d / "boundary.geojson").write_text(json.dumps({
        "type": "FeatureCollection", "features": [{
            "type": "Feature", "properties": {},
            "geometry": {"type": "Polygon", "coordinates": [ring]}}]}))
    report = {"population": 1000, "candidate_sites_are_real": False,
              "existing_points_are_real": found is not None}
    (d / "report.json").write_text(json.dumps(report))
    return report


@pytest.fixture(scope="module")
def client(database, tmp_path_factory):
    top = tmp_path_factory.mktemp("data")
    build(top / "survey", top / "processed")
    app = create_app(top / "processed", top / "survey", top / "none", database, build)
    app.state.store.set_user("boss", hash_password(PASSWORD))
    app.state.top = top
    with TestClient(app) as c:
        yield c


@pytest.fixture
def admin(client):
    r = client.post("/api/login", json={"username": "boss", "password": PASSWORD})
    assert r.status_code == 200
    yield client
    client.post("/api/logout")
    client.cookies.clear()


def run(client, **settings):
    r = client.post("/api/scenarios", json={"p": 4, "threshold_m": 200} | settings)
    assert r.status_code == 202, r.text
    for _ in range(300):
        s = client.get(f"/api/scenarios/{r.json()['id']}").json()
        if s["status"] in ("completed", "failed"):
            return s
        time.sleep(0.1)
    raise AssertionError("the run did not finish")


@pytest.mark.parametrize("objective", ["distance", "coverage"])
@pytest.mark.parametrize("method", ["kmeans", "greedy", "local_search", "exact"])
def test_every_method_runs(client, method, objective):
    s = run(client, method=method, objective=objective)
    assert s["status"] == "completed", s["error"]
    assert len(set(s["result"]["sites"])) == 4
    assert s["result"]["underserved"] == len(s["result"]["underserved_ids"])


def test_exact_beats_existing_and_heuristics(client):
    best = run(client, method="exact")["result"]
    assert best["proven_best"]
    now = client.get("/api/existing?threshold_m=200").json()
    assert best["avg_dist"] <= now["avg_dist"]
    assert best["avg_dist"] <= run(client, method="greedy")["result"]["avg_dist"] + 1e-6


def test_straight_line_plans_are_still_measured_on_streets(client):
    street = run(client, method="exact")["result"]["avg_dist"]
    straight = run(client, method="exact", distance_model="straight")["result"]
    assert straight["avg_dist"] >= street - 1e-6


@pytest.mark.parametrize("bad", [{"p": 0}, {"p": 16}, {"threshold_m": 1},
                                 {"method": "magic"}])
def test_bad_settings_are_refused(client, bad):
    r = client.post("/api/scenarios", json={"p": 4} | bad)
    assert r.status_code == 422


def test_exports(client):
    n = run(client)["id"]
    rows = client.get(f"/api/scenarios/{n}/sites.csv").text.strip().split("\n")
    assert rows[0] == "site_id,lat,lon,is_existing,place,placeholder_data"
    assert len(rows) == 5
    assert client.get(f"/api/scenarios/{n}/map.png").content[:4] == b"\x89PNG"
    assert "avg_dist" in client.get("/api/comparison.csv").text
    assert client.get("/api/scenarios/99999/sites.csv").status_code == 404


def test_database_keeps_places_exactly(client):
    data = client.app.state.data
    rows = client.app.state.store._rows(
        "SELECT ST_X(location) AS x, ST_Y(location) AS y FROM candidate_site "
        "WHERE area_id=%s ORDER BY idx", (data.area_id,))
    assert np.allclose([(r["x"], r["y"]) for r in rows], data.inst.site_xy)
    assert data.sites.place.tolist() == [f"Place {i}" for i in range(15)]
    lonlat = to_lonlat(data.inst.site_xy)
    assert np.allclose(data.sites[["lon", "lat"]], lonlat, atol=1e-8)


def test_restart_closes_broken_runs(client, database):
    store, data = client.app.state.store, client.app.state.data
    n = store.add_scenario(data.area_id, {
        "p": 1, "threshold_m": 500, "method": "exact", "objective": "distance",
        "distance_model": "network", "seed": 0})
    Store(database).close()
    assert store.scenario(data.area_id, n)["status"] == "failed"


def test_passwords():
    stored = hash_password("one long password")
    assert "one long password" not in stored
    assert password_matches("one long password", stored)
    assert not password_matches("another password", stored)


def test_admin_actions_need_login(client):
    n = run(client)["id"]
    assert client.delete(f"/api/scenarios/{n}").status_code == 401
    file = {"existing": ("a.csv", b"point_id,lat,lon\nA,-0.53,37.45\n")}
    assert client.post("/api/survey", files=file).status_code == 401
    client.cookies.set("masaa_session", "made-up")
    assert client.delete(f"/api/scenarios/{n}").status_code == 401
    client.cookies.clear()


def test_login_logout_and_delete(admin):
    cookie = next(c for c in admin.cookies.jar if c.name == "masaa_session")
    assert cookie.has_nonstandard_attr("HttpOnly")
    assert admin.get("/api/me").json() == {"username": "boss"}
    n = run(admin)["id"]
    assert admin.delete(f"/api/scenarios/{n}").status_code == 200
    assert admin.get(f"/api/scenarios/{n}").status_code == 404
    token = cookie.value
    admin.post("/api/logout")
    admin.cookies.set("masaa_session", token)  # the old cookie is now useless
    assert admin.get("/api/me").json() == {"username": None}
    admin.cookies.clear()


def test_guessing_is_slowed_down(client):
    codes = [client.post("/api/login", json={"username": "x", "password": "y"}
                         ).status_code for _ in range(6)]
    assert codes == [401] * 5 + [429]


@pytest.mark.parametrize("content, problem", [
    (b"point_id,lat\nA,-0.5\n", "missing columns: lon"),
    (b"point_id,lat,lon\nA,37.45,-0.53\n", "swapped"),
    (b"point_id,lat,lon\nA,north,37.45\n", "line 2: lat is not a number"),
    (b"point_id,lat,lon\n=1+1,-0.53,37.45\n", "point_id"),
    (b"\xff\xfe\x00\x01", "could not be read"),
    (b"", "could not be read"),
    (b"point_id,lat,lon,name\nA,-0.53,37.45,=1+1\n", "cannot start with"),
])
def test_bad_uploads_change_nothing(admin, content, problem):
    before = admin.get("/api/area").json()["id"]
    r = admin.post("/api/survey", files={"existing": ("a.csv", content)})
    assert r.status_code == 422 and problem in r.json()["detail"]
    assert admin.get("/api/area").json()["id"] == before
    assert not (admin.app.state.top / "survey/existing_points.csv").exists()


def test_large_upload_is_refused(admin):
    r = admin.post("/api/survey", files={"existing": ("a.csv", b"x" * 1_000_001)})
    assert r.status_code == 413


def test_upload_switches_to_the_new_data(admin):  # last: it changes the dataset
    old = run(admin)["id"]
    content = b"point_id,lat,lon\nA,-0.53,37.45\nB,-0.54,37.46\n"
    r = admin.post("/api/survey", files={"existing": ("a.csv", content)})
    assert r.status_code == 200, r.text
    area = admin.get("/api/area").json()
    assert area["default_p"] == 2 and area["placeholder"]  # candidates still made up
    assert admin.get(f"/api/scenarios/{old}").status_code == 404  # other version
    assert run(admin)["status"] == "completed"
    top = admin.app.state.top
    assert (top / "survey/existing_points.csv").read_bytes() == content
    assert np.load(top / "processed/embu.npz")["existing"].tolist() == [0, 1]


def test_short_names():
    from server.picture import short_name
    assert short_name("Main Road, 80 m north of Embu Market") == "Near Embu Market"
    assert short_name("Next to Wildlife Service (KWS)") == "Near Wildlife Service (KWS)"
    assert short_name("My gate (Main Road, 80 m north of Bank)") == "My gate"
    assert short_name("My gate (next to Bank)") == "My gate"
    assert short_name("Main Road") == "Main Road"
