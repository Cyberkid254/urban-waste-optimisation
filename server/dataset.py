"""One loaded version of the study area's data."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from wasteopt.instance import Instance, load


@dataclass(frozen=True)
class Dataset:
    area_id: int
    inst: Instance
    report: dict
    boundary: dict
    background: dict
    streets: np.ndarray
    demand: pd.DataFrame
    sites: pd.DataFrame

    @property
    def placeholder(self) -> bool:
        return not (self.report["candidate_sites_are_real"]
                    and self.report["existing_points_are_real"])


def open_dataset(folder: Path, store) -> Dataset:
    inst = load(folder / "embu.npz")
    with np.load(folder / "embu.npz") as f:
        codes = [str(c) for c in f["site_id"]]
    report = json.loads((folder / "report.json").read_text())
    boundary = json.loads((folder / "boundary.geojson").read_text(encoding="utf-8"))
    sources = {is_existing: "survey" if report[key] else "placeholder"
               for is_existing, key in ((True, "existing_points_are_real"),
                                        (False, "candidate_sites_are_real"))}
    places = pd.read_csv(folder / "sites.csv", keep_default_na=False)["place"].tolist()
    area = store.add_area("Embu Town", folder, inst, codes, places, boundary, sources)
    return Dataset(
        area, inst, report, boundary,
        json.loads((folder / "background.geojson").read_text(encoding="utf-8")),
        np.load(folder / "streets.npy"),
        pd.DataFrame(store.demand(area)), pd.DataFrame(store.sites(area)))
