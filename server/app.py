"""Web API for the placement tool. Start it with:  python serve.py"""

import csv
import dataclasses
import io
import logging
import os
import shutil
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Request, Response, UploadFile
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import prepare_embu
from wasteopt import algorithms as alg
from wasteopt.instance import straight_line
from wasteopt.metrics import distance_gap_pct, evaluate, nearest

from . import localdb
from .auth import Auth
from .dataset import Dataset, open_dataset
from .picture import draw_map
from .store import Store

ROOT = Path(__file__).resolve().parent.parent
EXACT_SECONDS = 60
MAX_WAITING = 20  # runs in the queue
MAX_UPLOAD = 1_000_000  # bytes


class Settings(BaseModel):
    p: int = Field(ge=1)
    threshold_m: float = Field(500, ge=50, le=5000)
    method: Literal["kmeans", "greedy", "local_search", "exact"] = "local_search"
    objective: Literal["distance", "coverage"] = "distance"
    distance_model: Literal["network", "straight"] = "network"
    seed: int = Field(0, ge=0, le=2**31)


class Login(BaseModel):
    username: str = Field(max_length=100)
    password: str = Field(max_length=200)


def place(inst, s: Settings) -> dict:
    """Choose sites, then always measure them with street walking distance."""
    model = inst
    if s.distance_model == "straight":
        model = dataclasses.replace(
            inst, dist=straight_line(inst.demand_xy, inst.site_xy))
    goal = s.threshold_m if s.objective == "coverage" else None
    exact = None
    begin = time.perf_counter()
    if s.method == "kmeans":
        sites = alg.kmeans(model, s.p, seed=s.seed)
    elif s.method == "greedy":
        sites = alg.greedy(model, s.p, goal)
    elif s.method == "local_search":
        sites = alg.local_search(model, s.p, goal)
    elif goal is None:
        exact = alg.exact_pmedian(model, s.p, EXACT_SECONDS)
    else:
        exact = alg.exact_coverage(model, s.p, goal, EXACT_SECONDS)
    seconds = time.perf_counter() - begin
    out = {"sites": exact.sites if exact else sites, "runtime_s": seconds}
    if exact:
        out["proven_best"] = exact.optimal
        if goal is None and not exact.optimal and exact.bound:
            out["at_most_above_best_pct"] = distance_gap_pct(
                exact.objective, exact.bound)
    return out | measure(inst, out["sites"], s.threshold_m)


def measure(inst, sites, threshold) -> dict:
    far = np.flatnonzero(nearest(inst, sites) > threshold)
    return evaluate(inst, sites, threshold) | {"underserved_ids": far.tolist()}


def create_app(data_dir: Path = ROOT / "data/processed",
               survey_dir: Path = ROOT / "data/survey",
               web_dir: Path = ROOT / "web/dist",
               database_url: str | None = None,
               build=prepare_embu.build) -> FastAPI:
    if not (data_dir / "background.geojson").exists():
        raise SystemExit("No dataset yet. Run prepare_embu.py first.")
    store = Store(database_url or localdb.url())
    auth = Auth(store)
    pool = ThreadPoolExecutor(max_workers=2)
    updating = threading.Lock()

    @asynccontextmanager
    async def lifespan(_):
        yield
        pool.shutdown(wait=False, cancel_futures=True)
        store.close()

    app = FastAPI(title="Waste collection point placement", lifespan=lifespan)
    app.state.store = store
    # Requests take this reference once, so an upload never mixes two versions.
    app.state.data = open_dataset(data_dir, store)

    def current() -> Dataset:
        return app.state.data

    def work(data: Dataset, scenario_id: int, settings: Settings):
        try:
            store.set_running(scenario_id)
            store.set_completed(scenario_id, place(data.inst, settings))
        except Exception as e:
            logging.exception("scenario %s failed", scenario_id)
            store.set_failed(scenario_id, str(e) if isinstance(
                e, (RuntimeError, ValueError))
                else "Something went wrong. See the server log.")

    def finished(data: Dataset, scenario_id: int) -> dict:
        found = store.scenario(data.area_id, scenario_id)
        if found is None:
            raise HTTPException(404, "No such scenario")
        if found["status"] != "completed":
            raise HTTPException(409, "This scenario has no results")
        return found

    # Open to everyone

    @app.get("/api/area")
    def area():
        data = current()
        return {
            "id": data.area_id, "name": "Embu Town", "boundary": data.boundary,
            "placeholder": data.placeholder, "population": data.report["population"],
            "default_p": max(1, len(data.inst.existing)), "max_p": len(data.sites),
            "demand": data.demand[["lat", "lon", "population"]].values.tolist(),
            "sites": data.sites.to_dict("records"),
        }

    @app.get("/api/background")
    def background():
        return current().background

    @app.get("/api/existing")
    def existing(threshold_m: float = 500):
        """How well the current points do, for comparison."""
        inst = current().inst
        ids = inst.existing.tolist()
        return ({"sites": ids} | measure(inst, ids, threshold_m)) if ids else None

    @app.post("/api/scenarios", status_code=202)
    def create(settings: Settings):
        data = current()
        if settings.p > len(data.sites):
            raise HTTPException(422, f"p can be at most {len(data.sites)}")
        if store.waiting() >= MAX_WAITING:
            raise HTTPException(429, "Too many runs are waiting. Try again shortly.")
        scenario_id = store.add_scenario(data.area_id, settings.model_dump())
        made = store.scenario(data.area_id, scenario_id)
        pool.submit(work, data, scenario_id, settings)
        return made

    @app.get("/api/scenarios")
    def scenarios():
        return store.scenarios(current().area_id)

    @app.get("/api/scenarios/{scenario_id}")
    def scenario(scenario_id: int):
        found = store.scenario(current().area_id, scenario_id)
        if found is None:
            raise HTTPException(404, "No such scenario")
        return found

    def as_csv(rows: list[dict], name: str) -> Response:
        text = io.StringIO()
        writer = csv.DictWriter(text, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        return Response(text.getvalue(), media_type="text/csv", headers={
            "Content-Disposition": f'attachment; filename="{name}"'})

    @app.get("/api/scenarios/{scenario_id}/sites.csv")
    def sites_csv(scenario_id: int):
        data = current()
        chosen = data.sites.iloc[finished(data, scenario_id)["result"]["sites"]]
        rows = [r | {"placeholder_data": data.placeholder}
                for r in chosen.to_dict("records")]
        return as_csv(rows, f"scenario_{scenario_id}_sites.csv")

    @app.get("/api/scenarios/{scenario_id}/map.png")
    def map_png(scenario_id: int):
        data = current()
        s = finished(data, scenario_id)
        image = draw_map(data.boundary, data.streets, data.demand, data.sites, s,
                         data.placeholder)
        return Response(image, media_type="image/png", headers={
            "Content-Disposition":
                f'attachment; filename="scenario_{scenario_id}_map.png"'})

    @app.get("/api/comparison.csv")
    def comparison_csv():
        keep = ("avg_dist", "max_dist", "coverage_pct", "underserved", "runtime_s")
        data = current()
        rows = [{"scenario_id": s["id"]} | s["settings"]
                | {k: s["result"][k] for k in keep}
                | {"placeholder_data": data.placeholder}
                for s in store.scenarios(data.area_id) if s["status"] == "completed"]
        if not rows:
            raise HTTPException(409, "No completed scenarios yet")
        return as_csv(rows, "comparison.csv")

    # Administrators only, apart from logging in

    @app.post("/api/login")
    def login(body: Login, request: Request, response: Response):
        auth.login(body.username, body.password, request, response)
        return {"username": body.username}

    @app.post("/api/logout")
    def logout(request: Request, response: Response):
        auth.logout(request, response)
        return {"username": None}

    @app.get("/api/me")
    def me(request: Request):
        return {"username": auth.current(request)}

    @app.delete("/api/scenarios/{scenario_id}", dependencies=[Depends(auth.require)])
    def delete(scenario_id: int):
        if not store.delete_scenario(current().area_id, scenario_id):
            raise HTTPException(404, "No such scenario")
        return {"deleted": scenario_id}

    @app.post("/api/survey", dependencies=[Depends(auth.require)])
    def upload(existing: UploadFile | None = None,
               candidates: UploadFile | None = None):
        """Replace one or both survey files and rebuild the dataset. Nothing is
        changed unless the whole rebuild succeeds."""
        files = {"existing_points.csv": existing, "candidate_sites.csv": candidates}
        files = {name: f for name, f in files.items() if f and f.filename}
        if not files:
            raise HTTPException(422, "Choose at least one file")
        if not updating.acquire(blocking=False):
            raise HTTPException(409, "Another upload is being processed")
        try:
            with tempfile.TemporaryDirectory(dir=data_dir.parent) as folder:
                survey, out = Path(folder) / "survey", Path(folder) / "out"
                survey.mkdir()
                if survey_dir.exists():
                    for old in survey_dir.glob("*.csv"):
                        shutil.copy2(old, survey)
                for name, f in files.items():
                    content = f.file.read(MAX_UPLOAD + 1)
                    if len(content) > MAX_UPLOAD:
                        raise HTTPException(413, f"{name} is larger than 1 MB")
                    (survey / name).write_bytes(content)
                try:
                    report = build(survey, out)
                except prepare_embu.SurveyError as e:
                    raise HTTPException(422, str(e)) from e
                fresh = open_dataset(out, store)
                survey_dir.mkdir(parents=True, exist_ok=True)
                for name in files:
                    os.replace(survey / name, survey_dir / name)
                if not (out / "embu_buildings.npz").exists():
                    (data_dir / "embu_buildings.npz").unlink(missing_ok=True)
                for file in out.iterdir():
                    os.replace(file, data_dir / file.name)
                app.state.data = fresh
        finally:
            updating.release()
        return report

    if web_dir.exists():
        app.mount("/", StaticFiles(directory=web_dir, html=True))
    return app
