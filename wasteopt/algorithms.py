"""Placement methods.

Greedy and local search minimise a cost matrix, so the same code handles both
objectives:
  * distance (p-median):  cost[i, j] = weight[i] * distance[i, j]
  * coverage (MCLP):      cost[i, j] = weight[i] if distance[i, j] > S else 0
Pass threshold=None for distance, or a threshold in metres for coverage.
"""

import heapq
import time
from dataclasses import dataclass

import numpy as np
import pulp
from sklearn.cluster import KMeans

from .instance import Instance, straight_line
from .metrics import covered_population, total_distance


@dataclass(frozen=True)
class ExactResult:
    sites: list[int]
    objective: float  # total distance, or covered population
    optimal: bool  # False when the time limit stopped the proof
    bound: float | None  # no solution can beat this; None if unknown


def _check_p(inst: Instance, p: int) -> None:
    if not 1 <= p <= inst.dist.shape[1]:
        raise ValueError(f"p must be between 1 and {inst.dist.shape[1]}")


def _cost(inst: Instance, threshold: float | None) -> np.ndarray:
    w = inst.weights[:, None]
    return w * inst.dist if threshold is None else w * (inst.dist > threshold)


def kmeans(inst: Instance, p: int, seed: int = 0, restarts: int = 1) -> list[int]:
    """Algorithm 3.1: K-means, snapping centres to unused candidate sites.

    Clustering uses straight-line distance; restarts are then compared using
    walking distance.
    """
    _check_p(inst, p)
    seeds = np.random.SeedSequence(seed).generate_state(restarts)
    best, best_z = None, np.inf
    for s in seeds:
        model = KMeans(n_clusters=p, n_init=1, random_state=int(s))
        model.fit(inst.demand_xy, sample_weight=inst.weights)
        gaps = straight_line(model.cluster_centers_, inst.site_xy)
        chosen: list[int] = []
        for row in gaps:
            row[chosen] = np.inf
            chosen.append(int(row.argmin()))
        z = total_distance(inst, chosen)
        if z < best_z:
            best, best_z = chosen, z
    return sorted(best)


def greedy(inst: Instance, p: int, threshold: float | None = None) -> list[int]:
    """Algorithm 3.2: repeatedly add the site that helps most."""
    _check_p(inst, p)
    cost = _cost(inst, threshold)
    current = np.full(cost.shape[0], np.inf)
    chosen: list[int] = []
    for _ in range(p):
        totals = np.minimum(cost, current[:, None]).sum(axis=0)
        totals[chosen] = np.inf
        j = int(totals.argmin())
        chosen.append(j)
        current = np.minimum(current, cost[:, j])
    return sorted(chosen)


def local_search(inst: Instance, p: int, threshold: float | None = None,
                 start: list[int] | None = None) -> list[int]:
    """Algorithm 3.3: swap sites while a swap improves the objective.

    Makes the best available swap each round, so the result does not depend on
    the order in which sites are listed.
    """
    _check_p(inst, p)
    cost = _cost(inst, threshold)
    chosen = list(start) if start is not None else greedy(inst, p, threshold)
    if len(set(chosen)) != p:
        raise ValueError("start must contain p distinct sites")
    value = cost[:, chosen].min(axis=1).sum()
    while True:
        best_value, best_swap = value, None
        for k in range(p):
            others = chosen[:k] + chosen[k + 1:]
            rest = (cost[:, others].min(axis=1) if others
                    else np.full(cost.shape[0], np.inf))
            totals = np.minimum(cost, rest[:, None]).sum(axis=0)
            totals[chosen] = np.inf
            j = int(totals.argmin())
            # The tolerance stops rounding error from causing endless swaps.
            if totals[j] < best_value - 1e-9 * max(1.0, value):
                best_value, best_swap = totals[j], (k, j)
        if best_swap is None:
            return sorted(chosen)
        chosen[best_swap[0]] = best_swap[1]
        value = best_value


def _solve(prob, x, time_limit: float) -> tuple[list[int], bool]:
    prob.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=time_limit,
                                 gapRel=0, gapAbs=0))
    if prob.sol_status not in (pulp.LpSolutionOptimal,
                               pulp.LpSolutionIntegerFeasible):
        raise RuntimeError("no solution found within the time limit")
    sites = [int(j) for j, var in x.items() if var.value() > 0.5]
    return sites, prob.sol_status == pulp.LpSolutionOptimal


def _bound(cost, p, must, maybe, u, upper, rounds, deadline):
    """Lower bound for solutions that open all `must` sites and otherwise only
    `maybe` sites, from Lagrangian relaxation.

    "Each demand point is served once" is priced with multipliers u instead of
    enforced. Any u gives a valid bound; the loop looks for a good one. The
    same numbers show when using or skipping a site cannot beat `upper`, so
    must and maybe are tightened along the way.

    Returns (bound, must, maybe, u, sites picked at the best bound). The bound
    is infinite when nothing here can be better than `upper`.
    """
    must, maybe = must.copy(), maybe.copy()
    cutoff = upper - 1e-7 * max(1.0, upper)
    best, best_u, best_pick = -np.inf, u, None
    scale, stalled = 1.0, 0
    for _ in range(rounds):
        need = p - int(must.sum())
        free = np.flatnonzero(maybe)
        if need < 0 or len(free) < need:
            return np.inf, must, maybe, best_u, best_pick
        opened = np.flatnonzero(must)
        cols = np.concatenate([opened, free])
        saving = np.minimum(cost[:, cols] - u[:, None], 0)
        rho = saving.sum(axis=0)
        rho_free = rho[len(opened):]
        order = np.argsort(rho_free, kind="stable")
        pick = np.concatenate([np.arange(len(opened)), len(opened) + order[:need]])
        value = u.sum() + rho[pick].sum()
        if value > best + 1e-9 * max(1.0, upper):
            best, best_u, best_pick, stalled = value, u.copy(), cols[pick], 0
        else:
            stalled += 1
            if stalled == 20:
                scale, stalled = scale / 2, 0
        if best >= cutoff:
            return np.inf, must, maybe, best_u, best_pick
        if need == 0 or len(free) == need:
            break  # only one solution is left here: best_pick

        used, unused = order[:need], order[need:]
        close = unused[value + rho_free[unused] - rho_free[used[-1]] >= cutoff]
        fix = used[value - rho_free[used] + rho_free[unused[0]] >= cutoff]
        maybe[free[close]] = False
        maybe[free[fix]] = False
        must[free[fix]] = True

        step = 1 - (saving[:, pick] < 0).sum(axis=1)
        if scale < 1e-3 or not step.any() or time.perf_counter() > deadline:
            break
        u = u + scale * (upper - value) / (step @ step) * step
    return best, must, maybe, best_u, best_pick


def exact_pmedian(inst: Instance, p: int, time_limit: float = 60) -> ExactResult:
    """Exact optimum of Equations 3.1 to 3.5, by branch and bound.

    Starts from the local search answer, then splits the problem on whether a
    site is open, discarding every part whose lower bound shows it cannot be
    better. If time runs out, `bound` still says how good the answer must be.
    """
    _check_p(inst, p)
    deadline = time.perf_counter() + time_limit
    cost = _cost(inst, None)
    m = cost.shape[1]
    best = local_search(inst, p)
    upper = total_distance(inst, best)
    if p == m:
        return ExactResult(best, upper, True, upper)

    count = 0  # breaks ties in the queue
    second = np.partition(cost, 1, axis=1)[:, 1]
    queue = [(-np.inf, count, np.zeros(m, bool), np.ones(m, bool), second)]
    while queue:
        if queue[0][0] >= upper - 1e-7 * max(1.0, upper):
            break  # the most promising part cannot beat the best answer
        if count and time.perf_counter() > deadline:
            return ExactResult(best, upper, False, max(0.0, queue[0][0]))
        parent, _, must, maybe, u = heapq.heappop(queue)
        bound, must, maybe, u, pick = _bound(
            cost, p, must, maybe, u, upper, 150 if count else 2000, deadline)
        count += 1
        if pick is not None:
            value = total_distance(inst, pick)
            if value < upper:
                best, upper = sorted(int(j) for j in pick), value
        need, free = p - int(must.sum()), np.flatnonzero(maybe)
        if bound == np.inf or need < 0 or len(free) < need:
            continue
        if need == 0 or len(free) == need:
            last = np.concatenate([np.flatnonzero(must), free[:need]])
            value = total_distance(inst, last)
            if value < upper:
                best, upper = sorted(int(j) for j in last), value
            continue

        # Split on the undecided site that the bound relies on most.
        saving = np.minimum(cost[:, free] - u[:, None], 0).sum(axis=0)
        j = free[saving.argmin()]
        maybe[j] = False
        opened = must.copy()
        opened[j] = True
        bound = max(bound, parent)
        for k, branch in enumerate((opened, must)):
            heapq.heappush(queue, (bound, 2 * count + k, branch, maybe, u))
    return ExactResult(best, upper, True, upper)


def exact_coverage(inst: Instance, p: int, threshold: float,
                   time_limit: float = 60) -> ExactResult:
    """Equations 3.6 and 3.7."""
    _check_p(inst, p)
    n, m = inst.dist.shape
    prob = pulp.LpProblem("mclp", pulp.LpMaximize)
    x = {j: pulp.LpVariable(f"x_{j}", cat="Binary") for j in range(m)}
    z = [pulp.LpVariable(f"z_{i}", 0, 1) for i in range(n)]
    prob += pulp.LpAffineExpression(
        [(z[i], float(inst.weights[i])) for i in range(n)])
    prob += pulp.lpSum(x) == p
    for i in range(n):
        near = np.flatnonzero(inst.dist[i] <= threshold)
        prob += z[i] <= pulp.lpSum(x[j] for j in near)
    sites, optimal = _solve(prob, x, time_limit)
    value = covered_population(inst, sites, threshold)
    return ExactResult(sites, value, optimal, value if optimal else None)
