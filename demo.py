"""Compare every method on a made-up town, or on a prepared dataset.

Run:  .venv\\Scripts\\python demo.py
      .venv\\Scripts\\python demo.py --data data/processed/embu.npz --p 12
"""

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from wasteopt.algorithms import (exact_coverage, exact_pmedian, greedy, kmeans,
                                 local_search)
from wasteopt.instance import load, synthetic_town
from wasteopt.metrics import (coverage_gap_pct, covered_population,
                              distance_gap_pct, evaluate, total_distance)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--p", type=int, default=8, help="number of points")
    ap.add_argument("--threshold", type=float, default=300, help="metres")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", help="an .npz file from prepare_embu.py")
    args = ap.parse_args()
    p, s = args.p, args.threshold
    label = "MADE-UP TOWN, not real results"
    if args.data:
        inst = load(args.data)
        info = json.loads(Path(args.data).with_name("report.json").read_text())
        real = info["candidate_sites_are_real"] and info["existing_points_are_real"]
        label = args.data if real else f"{args.data}, PLACEHOLDER SITES, not real results"
    else:
        inst = synthetic_town(seed=args.seed)

    methods = {
        "Existing": lambda: inst.existing.tolist(),
        "K-means": lambda: kmeans(inst, p, seed=args.seed),
        "Greedy (distance)": lambda: greedy(inst, p),
        "Local search (distance)": lambda: local_search(inst, p),
        "Exact p-median": lambda: exact_pmedian(inst, p),
        "Greedy (coverage)": lambda: greedy(inst, p, s),
        "Local search (coverage)": lambda: local_search(inst, p, s),
        "Exact coverage": lambda: exact_coverage(inst, p, s),
    }
    rows, exact = {}, {}
    for name, run in methods.items():
        t = time.perf_counter()
        out = run()
        seconds = time.perf_counter() - t
        if name.startswith("Exact"):
            exact[name] = out
            out = out.sites
        rows[name] = evaluate(inst, out, s) | {
            "runtime_s": None if name == "Existing" else seconds, "sites": out}

    # Gaps only mean something against a proven optimum with the same p.
    pm, cov = exact["Exact p-median"], exact["Exact coverage"]
    for row in rows.values():
        sites = row.pop("sites")
        same_p = len(sites) == p
        row["dist_gap_%"] = (distance_gap_pct(total_distance(inst, sites),
                                              pm.objective)
                             if same_p and pm.optimal else None)
        row["cover_gap_%"] = (coverage_gap_pct(covered_population(inst, sites, s),
                                               cov.objective)
                              if same_p and cov.optimal else None)

    print(f"{label}\n{inst.dist.shape[0]} demand points, "
          f"{inst.dist.shape[1]} sites, {len(inst.existing)} existing, "
          f"p={p}, threshold={s:g} m\n")
    print(pd.DataFrame(rows).T.astype(float).round(2).to_string(na_rep="-"))


if __name__ == "__main__":
    main()
