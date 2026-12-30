"""Run the full experiment and write the tables, charts and tests.

Run:  .venv\\Scripts\\python experiments.py           (full, for the report)
      .venv\\Scripts\\python experiments.py --quick   (small trial run)

Everything runs one at a time so that the recorded times are fair. Close other
heavy programs first. Open results/report.html when it finishes.
"""

import argparse
import dataclasses
import html
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullLocator
from scipy.stats import PermutationMethod, wilcoxon

from wasteopt import algorithms as alg
from wasteopt.instance import load, straight_line
from wasteopt.metrics import evaluate

ROOT = Path(__file__).parent
THRESHOLDS = (300, 500, 800)
NAMES = {"kmeans": "K-means", "greedy": "Greedy", "local_search": "Local search",
         "exact": "Exact"}
HEURISTICS = ["kmeans", "greedy", "local_search"]
METRICS = ["avg_dist", "max_dist", "coverage_pct", "underserved"]


def p_levels(existing: int, sites: int, count: int = 10) -> list[int]:
    """Numbers of points from about half to 1.5 times today's number, always
    including today's number and 80% and 120% of it."""
    low = max(1, round(existing * 0.5))
    high = max(round(existing * 1.5), low + count - 1)
    levels = set(np.linspace(low, high, count).round().astype(int).tolist())
    levels |= {existing, round(existing * 0.8), round(existing * 1.2)}
    return sorted(p for p in levels if 1 <= p <= sites)


def run_all(inst, levels, thresholds=THRESHOLDS, seeds=30, time_limit=60,
            log=lambda text: None) -> pd.DataFrame:
    """One row per run and walking limit. All results are measured on streets."""
    models = {"network": inst, "straight": dataclasses.replace(
        inst, dist=straight_line(inst.demand_xy, inst.site_xy))}
    rows = []

    def record(limits, call, **info):
        begin = time.perf_counter()
        try:
            out = call()
        except RuntimeError as e:  # the exact solver found nothing in time
            log(f"no result for {info}: {e}")
            return
        seconds = time.perf_counter() - begin
        exact = isinstance(out, alg.ExactResult)
        sites = out.sites if exact else out
        for s in limits:
            rows.append(info | {"threshold_m": s} | evaluate(inst, sites, s) | {
                "runtime_s": seconds, "proven_best": out.optimal if exact else None})

    # The first call of each library is slow to load; do not time that.
    alg.kmeans(inst, 1)
    alg.local_search(inst, 1)

    for name, model in models.items():
        for p in levels:
            log(f"{name} distance, p={p}")
            info = {"distance_model": name, "p": p, "seed": 0}
            # This goal ignores the walking limit, so one run serves them all.
            d = info | {"objective": "distance"}
            for seed in range(seeds):
                record(thresholds, lambda: alg.kmeans(model, p, seed),
                       **(d | {"method": "kmeans", "seed": seed}))
            record(thresholds, lambda: alg.greedy(model, p), **d, method="greedy")
            record(thresholds, lambda: alg.local_search(model, p), **d,
                   method="local_search")
            record(thresholds, lambda: alg.exact_pmedian(model, p, time_limit),
                   **d, method="exact")
            for s in thresholds:
                c = info | {"objective": "coverage"}
                record([s], lambda: alg.greedy(model, p, s), **c, method="greedy")
                record([s], lambda: alg.local_search(model, p, s), **c,
                       method="local_search")
                record([s], lambda: alg.exact_coverage(model, p, s, time_limit),
                       **c, method="exact")
    raw = pd.DataFrame(rows)
    # The solver can stop early or, on straight-line plans, prove only the
    # straight-line best, so mark which rows are the true street optimum.
    raw["is_optimum"] = ((raw.method == "exact") & (raw.proven_best == True)  # noqa: E712
                         & (raw.distance_model == "network"))
    return raw


def per_scenario(raw: pd.DataFrame) -> pd.DataFrame:
    """Average K-means over its seeds and add each run's gap to the optimum."""
    keys = ["distance_model", "objective", "threshold_m", "p", "method"]
    data = raw.groupby(keys)[METRICS + ["runtime_s"]].mean()
    data["avg_dist_sd"] = raw.groupby(keys)["avg_dist"].std(ddof=1)
    data = data.reset_index()
    best = raw[raw.is_optimum].set_index(["objective", "threshold_m", "p"])
    at = pd.MultiIndex.from_frame(data[["objective", "threshold_m", "p"]])
    walk = best["avg_dist"].reindex(at).to_numpy()
    cover = best["coverage_pct"].reindex(at).to_numpy()
    data["gap_pct"] = np.where(data.objective == "distance",
                               100 * (data.avg_dist - walk) / walk,
                               100 * (cover - data.coverage_pct) / cover)
    return data


def holm(p_values) -> np.ndarray:
    """Holm's correction: keeps the overall chance of a false alarm at 5%."""
    p = np.asarray(p_values, float)
    order = np.argsort(p)
    stepped = np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p))))
    out = np.empty(len(p))
    out[order] = np.minimum(stepped, 1)
    return out


def compare(a, b, higher_is_better=False) -> dict:
    """Paired two-sided Wilcoxon signed-rank test of a against b."""
    diff = np.round(np.asarray(a, float) - np.asarray(b, float), 6)
    wins = int(((diff > 0) if higher_is_better else (diff < 0)).sum())
    out = {"pairs": len(diff), "ties": int((diff == 0).sum()), "first_better": wins,
           "median_difference": float(np.median(diff)), "p_value": 1.0}
    if diff.any():
        # Every sign pattern is tried when there are 13 or fewer pairs, so the
        # p-value is exact even with ties.
        out["p_value"] = float(wilcoxon(diff, method=PermutationMethod(
            n_resamples=9999, rng=np.random.default_rng(0))).pvalue)
    return out


def wilcoxon_table(data: pd.DataFrame) -> pd.DataFrame:
    """Only heuristics are tested against each other. An exact method cannot
    lose by definition, so a test would say nothing; its lead is the gap."""
    net = data[data.distance_model == "network"]
    rows = []

    def add(objective, threshold, metric, first, second, label):
        part = net[(net.objective == objective) & (net.threshold_m == threshold)]
        wide = part.pivot(index="p", columns="method", values=metric)
        wide = wide[[first, second]].dropna()
        rows.append({"measure": label, "first": NAMES[first], "second": NAMES[second]}
                    | compare(wide[first], wide[second], metric == "coverage_pct"))

    limits = sorted(net.threshold_m.unique())
    for first, second in (("local_search", "greedy"), ("local_search", "kmeans"),
                          ("greedy", "kmeans")):
        add("distance", limits[0], "avg_dist", first, second, "Average walk (m)")
    for s in limits:
        add("coverage", s, "coverage_pct", "local_search", "greedy",
            f"People within {s} m (%)")
    table = pd.DataFrame(rows)
    table["p_holm"] = holm(table.p_value)
    table["significant_5pct"] = table.p_holm < 0.05
    return table


def build_tables(inst, data: pd.DataFrame, raw: pd.DataFrame) -> dict:
    now = len(inst.existing)
    limits = sorted(data.threshold_m.unique())
    middle = limits[len(limits) // 2]
    net = data[data.distance_model == "network"]
    tables = {}

    today = evaluate(inst, inst.existing, middle)
    rows = [{"Placement": "Existing"} | today]
    same = net[(net.p == now) & (net.threshold_m == middle)]
    goals = {"distance": "shortest walk", "coverage": "most people"}
    for objective, goal in goals.items():
        for r in same[same.objective == objective].itertuples():
            rows.append({"Placement": f"{NAMES[r.method]}, {goal}"}
                        | {m: getattr(r, m) for m in METRICS})
    t = pd.DataFrame(rows)
    t["walk_change_pct"] = 100 * (t.avg_dist / today["avg_dist"] - 1)
    t["coverage_change_points"] = t.coverage_pct - today["coverage_pct"]
    t.columns = ["Placement", "Average walk (m)", "Longest walk (m)",
                 f"Within {middle} m (%)", "Underserved areas",
                 "Change in average walk (%)", "Change in coverage (points)"]
    tables["1_existing_vs_optimised"] = (
        f"Question 1. Existing placement and each method, all with {now} points "
        f"and a {middle} m walking limit", t)

    rows = []
    for objective, goal in goals.items():
        part = net[net.objective == objective]
        if objective == "distance":
            part = part[part.threshold_m == limits[0]]  # same run for every limit
        for method in HEURISTICS + ["exact"]:
            m = part[part.method == method]
            if len(m):
                runs = raw[(raw.distance_model == "network") & (raw.method == method)
                           & (raw.objective == objective)]
                rows.append({
                    "Goal": goal.capitalize(), "Method": NAMES[method],
                    "Mean gap to best (%)": m.gap_pct.mean(),
                    "Largest gap (%)": m.gap_pct.max(),
                    "Median time (s)": runs.runtime_s.median(),
                    "Longest time (s)": runs.runtime_s.max()})
    tables["2_quality_and_time"] = (
        "Question 2. Distance from the proven best answer, and running time, "
        "over all numbers of points", pd.DataFrame(rows))

    one = net[(net.method == "exact") & (net.objective == "distance")]
    t = one.pivot(index="p", columns="threshold_m", values="coverage_pct")
    t.columns = [f"Within {s} m (%)" for s in t.columns]
    first = one[one.threshold_m == limits[0]].set_index("p")
    t.insert(0, "Average walk (m)", first.avg_dist)
    t.insert(1, "Longest walk (m)", first.max_dist)
    tables["3a_number_of_points"] = (
        "Question 3. Effect of the number of points (exact, shortest walk)",
        t.rename_axis("Points").reset_index())

    ex = data[(data.method == "exact") & (data.objective == "distance")
              & (data.threshold_m == middle)]
    walk = ex.pivot(index="p", columns="distance_model", values="avg_dist")
    t = pd.DataFrame({
        "Points": walk.index, "Planned on streets (m)": walk["network"].to_numpy(),
        "Planned on straight lines (m)": walk["straight"].to_numpy()})
    t["Extra walk (%)"] = 100 * (t.iloc[:, 2] / t.iloc[:, 1] - 1)
    cover = data[(data.method == "exact") & (data.objective == "coverage")
                 & (data.threshold_m == middle)].pivot(
        index="p", columns="distance_model", values="coverage_pct"
        ).reindex(walk.index)
    t[f"Within {middle} m, planned on streets (%)"] = cover["network"].to_numpy()
    t[f"Within {middle} m, planned on straight lines (%)"] = cover["straight"].to_numpy()
    tables["3b_distance_model"] = (
        "Question 3. Planning with street or straight-line distance: average walk "
        "(shortest-walk goal) and coverage (most-people goal), both measured on "
        "streets (exact)", t)

    w = wilcoxon_table(data)
    w["significant_5pct"] = w.significant_5pct.map({True: "Yes", False: "No"})
    w.columns = ["Measure", "First", "Second", "Pairs", "Ties", "First better in",
                 "Median difference", "p", "p (Holm)", "Significant at 5%"]
    tables["4_wilcoxon"] = (
        "Wilcoxon signed-rank tests between the approximate methods, paired by "
        "number of points", w)
    return tables


def population_check(inst, other, levels, time_limit=60) -> pd.DataFrame:
    """Plan with each population estimate, then judge both plans with both.
    `inst` and `other` have the same sites but different population points."""
    def walk(town, sites):
        return evaluate(town, sites, 500)["avg_dist"]

    rows = []
    for p in levels:
        a = alg.exact_pmedian(inst, p, time_limit).sites
        b = alg.exact_pmedian(other, p, time_limit).sites
        rows.append({
            "Points": p, "Sites chosen by both": len(set(a) & set(b)),
            "WorldPop people, WorldPop plan (m)": walk(inst, a),
            "WorldPop people, buildings plan (m)": walk(inst, b),
            "Extra walk (%)": 100 * (walk(inst, b) / walk(inst, a) - 1),
            "Buildings people, buildings plan (m)": walk(other, b),
            "Buildings people, WorldPop plan (m)": walk(other, a),
            "Extra walk (%) ": 100 * (walk(other, a) / walk(other, b) - 1)})
    return pd.DataFrame(rows)


INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
COLOURS = {"kmeans": "#257de0", "greedy": "#f47230", "local_search": "#00b894"}
SHAPES = {"kmeans": "o", "greedy": "s", "local_search": "^"}


def new_chart(title, note, width=7.5, panels=1):
    fig = Figure(figsize=(width, 4.2), dpi=200, layout="constrained")
    axes = np.atleast_1d(fig.subplots(1, panels, sharey=True))
    for ax in axes:
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#c2c2c2")
        ax.tick_params(colors=MUTED, length=0)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
        ax.xaxis.label.set_color(MUTED)
        ax.yaxis.label.set_color(MUTED)
    fig.suptitle(title + (f"\n{note}" if note else ""), color=INK, fontsize=11,
                 x=0.01, ha="left")
    return fig, axes


def line(ax, x, y, colour, shape, label):
    ax.plot(x, y, color=colour, lw=2, marker=shape, ms=7, mec="white", mew=1.2,
            label=label, solid_capstyle="round")


def draw_charts(inst, data, out: Path, note: str) -> dict:
    net = data[data.distance_model == "network"]
    limits = sorted(net.threshold_m.unique())
    dist = net[(net.objective == "distance") & (net.threshold_m == limits[0])]
    charts = {}

    fig, (ax,) = new_chart("How far each method is from the best possible average walk",
                           note)
    for m in HEURISTICS:
        d = dist[dist.method == m].dropna(subset=["gap_pct"]).sort_values("p")
        line(ax, d.p, d.gap_pct, COLOURS[m], SHAPES[m], NAMES[m])
        if m == "kmeans":
            spread = d.avg_dist_sd * (100 + d.gap_pct) / d.avg_dist
            ax.fill_between(d.p, d.gap_pct - spread, d.gap_pct + spread,
                            color=COLOURS[m], alpha=0.12, lw=0,
                            label="K-means, ±1 standard deviation")
    ax.axhline(0, color=MUTED, lw=1.2, ls=(0, (5, 3)), zorder=1)
    ax.annotate("Best possible", (1, 0), xycoords=("axes fraction", "data"),
                xytext=(0, -11), textcoords="offset points", ha="right",
                color=MUTED, fontsize=8)
    ax.set(xlabel="Number of points", ylabel="Above best (%)")
    ax.set_ylim(bottom=-1.2)
    ax.legend(frameon=False, labelcolor=MUTED, fontsize=8, ncols=2,
              loc="lower left", bbox_to_anchor=(0, 1))
    charts["chart1_gap.png"] = fig

    fig, (ax,) = new_chart("Average walk falls as points are added (exact method)", note)
    d = dist[dist.method == "exact"].sort_values("p")
    line(ax, d.p, d.avg_dist, COLOURS["kmeans"], "o", "Optimised")
    n, today = len(inst.existing), evaluate(inst, inst.existing, 500)["avg_dist"]
    ax.plot([n], [today], "D", color=INK, ms=8, mec="white", mew=1.2)
    ax.annotate(f"Existing: {today:.0f} m", (n, today), xytext=(9, -3),
                textcoords="offset points", color=INK, fontsize=9)
    here = d[d.p == n]
    if len(here):
        best = here.avg_dist.iloc[0]
        ax.annotate(f"Optimised: {best:.0f} m", (n, best), xytext=(6, 9),
                    textcoords="offset points", color=INK, fontsize=9)
    ax.set(xlabel="Number of points", ylabel="Average walk (m)")
    ax.set_ylim(0, max(today, d.avg_dist.max()) * 1.12)
    charts["chart2_points.png"] = fig

    fig, axes = new_chart("People within the walking limit, for each planning goal (exact)",
                          note, 9, len(limits))
    for ax, s in zip(axes, limits):
        for objective, label, c, mark in (
                ("coverage", "Goal: most people", COLOURS["kmeans"], "o"),
                ("distance", "Goal: shortest walk", COLOURS["greedy"], "s")):
            d = net[(net.objective == objective) & (net.threshold_m == s)
                    & (net.method == "exact")].sort_values("p")
            line(ax, d.p, d.coverage_pct, c, mark, label)
        ax.set_title(f"{s} m", color=INK, fontsize=10)
        ax.set_xlabel("Number of points")
    axes[0].set_ylabel("People covered (%)")
    axes[0].set_ylim(0, 104)
    axes[0].legend(frameon=False, labelcolor=MUTED, fontsize=8, loc="upper left")
    charts["chart3_coverage.png"] = fig

    fig, (ax,) = new_chart("Typical running time for the shortest-walk goal", note)
    ax.grid(False)
    ax.grid(axis="x", color=GRID, lw=0.8)
    order = HEURISTICS + ["exact"]
    times = [dist[dist.method == m].runtime_s.median() for m in order]
    ax.scatter(times, range(len(order)), s=70, color=COLOURS["kmeans"], zorder=3)
    for y, t in enumerate(times):
        ax.annotate(f"{t:.3g} s", (t, y), xytext=(9, -3),
                    textcoords="offset points", color=INK, fontsize=9)
    ax.set_yticks(range(len(order)), [NAMES[m] for m in order])
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.set_xscale("log")
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlim(min(times) / 2, max(times) * 4)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("Median seconds (each gridline is 10 times the last)")
    charts["chart4_time.png"] = fig

    for name, fig in charts.items():
        fig.savefig(out / name)
    return charts


def write_report(out: Path, tables, charts, facts, placeholder: bool):
    parts = ["""<!doctype html><html lang="en"><meta charset="utf-8">
<title>Experiment results</title><style>
body{font:15px/1.5 system-ui,sans-serif;max-width:960px;margin:2rem auto;padding:0 1rem;color:#191919}
table{border-collapse:collapse;font-size:.88rem;margin-bottom:1.5rem}
th,td{border:1px solid #c2c2c2;padding:.35rem .6rem;text-align:right}
th{background:#eef2f6}img{max-width:100%}.warn{background:#fff0c2;padding:.7rem 1rem}
</style><h1>Experiment results</h1>"""]
    if placeholder:
        parts.append("<p class=warn><strong>Placeholder sites: these are not real "
                     "results.</strong> Do not use them in the project report.</p>")
    parts += ["<ul>", *(f"<li>{html.escape(f)}</li>" for f in facts), "</ul>"]
    for name, (title, table) in tables.items():
        table.to_csv(out / f"table{name}.csv", index=False)
        shown = table.copy()
        for c in shown.select_dtypes("float"):
            digits = 4 if c in ("p", "p (Holm)") else 3 if "time" in c else 2
            shown[c] = shown[c].map(
                lambda v, d=digits: "–" if pd.isna(v) else f"{v:.{d}f}")
        parts += [f"<h2>{html.escape(title)}</h2>",
                  shown.to_html(index=False, border=0, justify="right")]
    parts.append("<h2>Charts</h2>")
    parts += [f'<p><img src="{c}" alt="{c[7:-4]} chart; the values are in the tables"></p>'
              for c in charts]
    parts.append("""<h2>How to read the tests</h2><p>Each pair compares two methods
with the same number of points. The pairs all come from one town and are not
independent samples, so the tests show whether one method is consistently better
<em>here</em>. They do not prove the same for other towns. Exact methods are left
out because they cannot do worse by definition.</p></html>""")
    (out / "report.html").write_text("\n".join(parts), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=ROOT / "data/processed/embu.npz")
    ap.add_argument("--quick", action="store_true", help="small trial run")
    ap.add_argument("--redraw", action="store_true",
                    help="remake the report from the last run's raw.csv")
    ap.add_argument("--time-limit", type=float,
                    help="seconds allowed for each exact run (60, or 5 with --quick)")
    args = ap.parse_args()
    if args.time_limit is None:
        args.time_limit = 5 if args.quick else 60

    inst = load(args.data)
    if not len(inst.existing):
        raise SystemExit("The dataset has no existing points to compare with.")
    info = json.loads(args.data.with_name("report.json").read_text())
    placeholder = not (info["candidate_sites_are_real"]
                       and info["existing_points_are_real"])
    n, m = len(inst.existing), inst.dist.shape[1]
    levels = p_levels(n, m)
    if args.quick:
        levels = sorted({levels[0], n, levels[-1]})
    seeds = 3 if args.quick else 30
    out = ROOT / "results" / ("quick" if args.quick else "")
    out.mkdir(parents=True, exist_ok=True)

    begin = time.perf_counter()
    if args.redraw:
        raw = pd.read_csv(out / "raw.csv")
        levels = sorted(raw.p.unique().tolist())
        seeds = int(raw[raw.method == "kmeans"].seed.nunique())
    else:
        raw = run_all(inst, levels, seeds=seeds, time_limit=args.time_limit,
                      log=lambda t: print(f"{time.perf_counter() - begin:6.0f} s  {t}",
                                          flush=True))
        raw.to_csv(out / "raw.csv", index=False)
    data = per_scenario(raw)
    exact = raw[raw.method == "exact"].drop_duplicates(
        ["distance_model", "objective", "p", "runtime_s"])
    facts = [
        f"{inst.dist.shape[0]} population points, {m} candidate sites, {n} existing points",
        f"Numbers of points tried: {', '.join(map(str, levels))}",
        f"K-means repeated with {seeds} random seeds; its tables show the mean",
        f"Exact runs proven best: {int(exact.proven_best.sum())} of {len(exact)} "
        f"(limit {args.time_limit:g} s each)",
        "Every result is measured with street walking distance",
        f"Times measured on {platform.processor() or platform.machine()}, one run at a time",
    ]
    tables = build_tables(inst, data, raw)
    second, saved = args.data.with_name("embu_buildings.npz"), out / "table5_population.csv"
    check = None
    if args.redraw:
        check = pd.read_csv(saved) if saved.exists() else None
    if check is None and second.exists():
        print("Checking the second population estimate", flush=True)
        check = population_check(inst, load(second), levels, args.time_limit)
    if check is not None:
        tables["5_population"] = (
            "Sensitivity to the population source: WorldPop, or the same total "
            "shared out by building footprint area (exact, shortest walk)", check)
    charts = draw_charts(inst, data, out,
                         "PLACEHOLDER SITES: NOT REAL RESULTS" if placeholder else "")
    write_report(out, tables, charts, facts, placeholder)
    for title, table in tables.values():
        print(f"\n{title}\n{table.round(4).to_string(index=False)}")
    print("\n" + "\n".join(facts) + f"\n\nOpen {out / 'report.html'}")


if __name__ == "__main__":
    main()
