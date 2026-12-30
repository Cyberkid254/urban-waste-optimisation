"""Problem data, and a synthetic town for testing before real data exists."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra


@dataclass(frozen=True)
class Instance:
    """One study area. Coordinates and distances are in metres."""

    demand_xy: np.ndarray  # (n, 2)
    weights: np.ndarray  # (n,) population of each demand point
    site_xy: np.ndarray  # (m, 2)
    dist: np.ndarray  # (n, m) walking distance, demand point to site
    existing: np.ndarray  # column indices of the sites already in use

    def __post_init__(self):
        n, m = self.dist.shape
        if self.demand_xy.shape != (n, 2) or self.site_xy.shape != (m, 2):
            raise ValueError("coordinates do not match the distance matrix")
        if self.weights.shape != (n,):
            raise ValueError("need one weight per demand point")
        if not np.isfinite(self.dist).all() or (self.dist < 0).any():
            raise ValueError("distances must be finite and non-negative; "
                             "remove unreachable points first")
        if (not np.isfinite(self.weights).all() or (self.weights < 0).any()
                or self.weights.sum() <= 0):
            raise ValueError("weights must be non-negative with a positive total")
        e = self.existing
        if len(set(e.tolist())) != len(e) or any(j < 0 or j >= m for j in e):
            raise ValueError("existing must hold distinct, valid site indices")


def load(path) -> Instance:
    """Read a dataset written by prepare_embu.py."""
    with np.load(path) as f:
        return Instance(f["demand_xy"], f["weights"], f["site_xy"], f["dist"],
                        f["existing"])


def straight_line(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)


def synthetic_town(n_demand=300, n_sites=60, n_existing=8, grid=20,
                   block=100.0, missing_streets=0.15, seed=0) -> Instance:
    """A made-up town on a street grid with some streets missing.

    NOT real data: use it only to test the code. Population is denser near the
    centre. Existing points are clustered there, mimicking poor placement.
    """
    if n_demand > grid * grid or n_sites > grid * grid:
        raise ValueError("grid is too small for that many points")
    if n_existing > n_sites:
        raise ValueError("n_existing cannot exceed n_sites")
    rng = np.random.default_rng(seed)
    ids = np.arange(grid * grid).reshape(grid, grid)
    xy = np.array([(c * block, r * block)
                   for r in range(grid) for c in range(grid)])

    edges = np.vstack([
        np.column_stack([ids[:, :-1].ravel(), ids[:, 1:].ravel()]),
        np.column_stack([ids[:-1, :].ravel(), ids[1:, :].ravel()]),
    ])
    # Keep a random spanning tree so every junction stays reachable, then drop
    # some of the remaining streets.
    edges = edges[rng.permutation(len(edges))]
    parent = list(range(grid * grid))

    def root(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    kept = []
    for a, b in edges:
        ra, rb = root(a), root(b)
        if ra != rb:
            parent[ra] = rb
            kept.append((a, b))
        elif rng.random() >= missing_streets:
            kept.append((a, b))
    kept = np.array(kept)
    graph = coo_matrix((np.full(len(kept), block), (kept[:, 0], kept[:, 1])),
                       shape=(len(xy), len(xy))).tocsr()

    demand = rng.choice(len(xy), n_demand, replace=False)
    sites = rng.choice(len(xy), n_sites, replace=False)
    dist = dijkstra(graph, directed=False, indices=sites)[:, demand].T

    centre = xy.mean(axis=0)
    spread = grid * block / 3
    from_centre = np.linalg.norm(xy - centre, axis=1)
    weights = (5 + 60 * np.exp(-(from_centre[demand] / spread) ** 2)
               * rng.uniform(0.5, 1.5, n_demand))
    existing = np.argsort(from_centre[sites], kind="stable")[:n_existing]
    return Instance(xy[demand], weights, xy[sites], dist, existing)
