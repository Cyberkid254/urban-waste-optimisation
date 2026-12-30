"""Evaluation metrics (Table 3.8 of the proposal)."""

import numpy as np

from .instance import Instance


def nearest(inst: Instance, sites) -> np.ndarray:
    """Distance from each demand point to its nearest selected site."""
    if len(sites) == 0:
        raise ValueError("no sites selected")
    return inst.dist[:, list(sites)].min(axis=1)


def total_distance(inst: Instance, sites) -> float:
    """The p-median objective: population-weighted total distance."""
    return float(inst.weights @ nearest(inst, sites))


def covered_population(inst: Instance, sites, threshold: float) -> float:
    """The maximal covering objective: population within the threshold."""
    return float(inst.weights[nearest(inst, sites) <= threshold].sum())


def evaluate(inst: Instance, sites, threshold: float) -> dict:
    d = nearest(inst, sites)
    total = inst.weights.sum()
    return {
        "avg_dist": float(inst.weights @ d / total),
        "max_dist": float(d.max()),
        "coverage_pct": float(100 * inst.weights[d <= threshold].sum() / total),
        "underserved": int((d > threshold).sum()),
    }


def distance_gap_pct(value: float, optimum: float) -> float:
    """How far a total distance is above the optimum (0 is best)."""
    if optimum == 0:
        return 0.0 if value == 0 else float("inf")
    return 100 * (value - optimum) / optimum


def coverage_gap_pct(value: float, optimum: float) -> float:
    """How far a covered population is below the optimum (0 is best)."""
    return 0.0 if optimum == 0 else 100 * (optimum - value) / optimum
