"""Draws a scenario as a PNG map for reports."""

import io
import re
import textwrap

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure

METHODS = {"kmeans": "K-means", "greedy": "Greedy",
           "local_search": "Local search", "exact": "Exact"}
MAX_LISTED = 40  # with more points than this, the list would dwarf the map


def short_name(place: str) -> str:
    """The surveyor's own name, or "Near Embu Market". Same as web/src/labels.js."""
    given = re.match(r"(.+?) \((?:[^()]*, )?(?:\d+ m |next to )", place, re.I)
    if given:
        return given[1]
    near = re.search(r"(?:^|, )(?:\d+ m [a-z-]+ of|next to) (.+)$", place, re.I)
    return f"Near {near[1]}" if near else place


def add_names(fig, ax, points, marks):
    """Write each (lon, lat, text) beside its point, on whichever side is free.
    A name with no free side is left out, so names never cover each other or a
    point. Earlier names get the first choice."""
    renderer = fig.canvas.get_renderer()
    pixels = fig.dpi / 72
    taken = []
    for lon, lat in marks:
        x, y = ax.transData.transform((lon, lat))
        r = 5 * pixels
        taken.append((x - r, y - r, x + r, y + r))
    left, bottom, right, top = fig.bbox.extents
    for lon, lat, text in points:
        for dx, dy, ha, va in ((7, 0, "left", "center"), (-7, 0, "right", "center"),
                               (0, 7, "center", "bottom"), (0, -7, "center", "top")):
            label = ax.annotate(
                text, (lon, lat), xytext=(dx, dy), textcoords="offset points",
                ha=ha, va=va, fontsize=6.5, color="#111", zorder=8, parse_math=False,
                bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "#999",
                      "lw": 0.4, "alpha": 0.9})
            b = label.get_window_extent(renderer)
            inside = left < b.x0 and b.x1 < right and bottom < b.y0 and b.y1 < top
            if inside and not any(b.x0 < t[2] and b.x1 > t[0] and b.y0 < t[3]
                                  and b.y1 > t[1] for t in taken):
                taken.append((b.x0, b.y0, b.x1, b.y1))
                break
            label.remove()


def draw_map(boundary, streets, demand, sites, scenario, placeholder) -> bytes:
    s, r = scenario["settings"], scenario["result"]
    new = sites.iloc[r["sites"]]
    listed = len(new) <= MAX_LISTED
    rows = (len(new) + 1) // 2 if listed else 0
    key_height = 0.17 * rows + 0.3 if listed else 0.01
    fig = Figure(figsize=(8, 10 + key_height), dpi=150, layout="constrained")
    FigureCanvasAgg(fig)
    ax, key = fig.subplots(2, 1, height_ratios=(10, key_height))
    key.set_axis_off()

    ax.add_collection(LineCollection(streets, colors="#cfcfcf", linewidths=0.6))
    for feature in boundary["features"]:
        shape = feature["geometry"]
        polygons = ([shape["coordinates"]] if shape["type"] == "Polygon"
                    else shape["coordinates"])
        for polygon in polygons:
            ax.plot(*zip(*[c[:2] for c in polygon[0]]), color="#444", lw=1)

    far = demand.index.isin(r["underserved_ids"])
    dot = 2 + demand.population / demand.population.max() * 25
    ax.scatter(demand.lon[~far], demand.lat[~far], dot[~far], "#7d8a97",
               label=f"People within {s['threshold_m']:g} m")
    ax.scatter(demand.lon[far], demand.lat[far], dot[far], "#e08a00", marker="D",
               label=f"People farther than {s['threshold_m']:g} m")
    now = sites[sites.is_existing]
    ax.scatter(now.lon, now.lat, 80, "#1f6fb2", marker="^", edgecolors="white",
               label="Existing points", zorder=3)
    ax.scatter(new.lon, new.lat, 100, "#c0332b", marker="s", edgecolors="white",
               label="Proposed points", zorder=4)
    if listed:
        for n, site in enumerate(new.itertuples(), 1):
            ax.annotate(str(n), (site.lon, site.lat), ha="center", va="center_baseline",
                        fontsize=6.5, color="white", weight="bold", zorder=9)
            row, column = (n - 1) % rows, (n - 1) // rows
            kept = " [existing, kept]" if site.is_existing else ""
            text = textwrap.shorten(site.place or site.site_id, 76 - len(kept),
                                    placeholder="…")
            key.text(column * 0.5, 1 - (row + 0.5) / rows, f"{n}. {text}{kept}",
                     transform=key.transAxes, fontsize=6.5, va="center",
                     color="#111", parse_math=False)

    title = (f"{METHODS[s['method']]}, {s['p']} points: average walk "
             f"{r['avg_dist']:.0f} m, {r['coverage_pct']:.0f}% within "
             f"{s['threshold_m']:g} m")
    if placeholder:
        title += "\nPLACEHOLDER SITES: NOT REAL RESULTS"
    ax.set_title(title, fontsize=11)
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.09), ncols=2,
              fontsize=8, frameon=False)
    fig.supxlabel("Streets and place names © OpenStreetMap contributors. "
                  "Population: WorldPop.", fontsize=7)

    # Settle the layout first, so names are fitted to final positions.
    fig.draw_without_rendering()
    fig.set_layout_engine("none")
    others = now[~now.index.isin(new.index)]
    names = [(t.lon, t.lat, short_name(t.place) or t.site_id)
             for part in (new, others) for t in part.itertuples()]
    add_names(fig, ax, names, [(t[0], t[1]) for t in names])
    out = io.BytesIO()
    fig.savefig(out, format="png")
    return out.getvalue()
