"""Checks the engine against hand-worked answers and brute force."""

from itertools import combinations

import numpy as np
import pytest

from wasteopt.algorithms import (exact_coverage, exact_pmedian, greedy, kmeans,
                                 local_search)
from wasteopt.instance import Instance, straight_line, synthetic_town
from wasteopt.metrics import (coverage_gap_pct, covered_population,
                              distance_gap_pct, evaluate, total_distance)


@pytest.fixture
def line():
    """Two groups on a line. The best two sites are clearly 1 and 3."""
    demand = np.array([[0, 0], [100, 0], [200, 0],
                       [1000, 0], [1100, 0], [1200, 0]], float)
    sites = np.array([[0, 0], [100, 0], [600, 0], [1100, 0]], float)
    return Instance(demand, np.array([1, 1, 1, 1, 1, 5.0]), sites,
                    straight_line(demand, sites), np.array([0, 2]))


def small(seed):
    return synthetic_town(n_demand=30, n_sites=10, n_existing=3, grid=8, seed=seed)


def test_metrics_by_hand(line):
    # Nearest distances are 100, 0, 100, 100, 0, 100; weights 1,1,1,1,1,5.
    assert evaluate(line, [1, 3], 50) == {
        "avg_dist": 80.0, "max_dist": 100.0,
        "coverage_pct": 20.0, "underserved": 4}


def test_threshold_is_inclusive(line):
    assert evaluate(line, [1, 3], 100)["coverage_pct"] == 100


def test_gaps():
    assert distance_gap_pct(110, 100) == pytest.approx(10)
    assert coverage_gap_pct(90, 100) == pytest.approx(10)


def test_all_methods_find_the_known_optimum(line):
    assert kmeans(line, 2) == [1, 3]
    assert local_search(line, 2) == [1, 3]
    assert exact_pmedian(line, 2).sites == [1, 3]
    assert exact_coverage(line, 2, 100).sites == [1, 3]


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("p", [1, 3])
def test_exact_matches_brute_force(seed, p):
    inst = small(seed)
    options = list(combinations(range(10), p))
    res = exact_pmedian(inst, p)
    assert res.optimal
    assert res.objective == pytest.approx(
        min(total_distance(inst, s) for s in options))
    res = exact_coverage(inst, p, 200)
    assert res.optimal
    assert res.objective == pytest.approx(
        max(covered_population(inst, s, 200) for s in options))


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("threshold", [None, 200])
def test_local_search_ends_with_no_better_swap(seed, threshold):
    inst = small(seed)

    def cost(s):
        return (total_distance(inst, s) if threshold is None
                else -covered_population(inst, s, threshold))

    start = greedy(inst, 3, threshold)
    result = local_search(inst, 3, threshold)
    assert cost(result) <= cost(start) + 1e-6
    for out in result:
        for new in set(range(10)) - set(result):
            swapped = [s for s in result if s != out] + [new]
            assert cost(swapped) >= cost(result) - 1e-5


@pytest.mark.parametrize("method", [kmeans, greedy, local_search])
def test_returns_p_distinct_sites_and_repeats(method):
    inst = small(1)
    for p in (1, 4, 10):
        sites = method(inst, p)
        assert len(sites) == len(set(sites)) == p
        assert sites == method(inst, p)


def test_network_distance_is_never_below_straight_line():
    inst = small(2)
    assert (inst.dist >= straight_line(inst.demand_xy, inst.site_xy) - 1e-6).all()


def test_bad_input_is_rejected(line):
    for p in (0, 5):
        with pytest.raises(ValueError):
            greedy(line, p)
    broken = line.dist.copy()
    broken[0, 0] = np.inf
    with pytest.raises(ValueError):
        Instance(line.demand_xy, line.weights, line.site_xy, broken, line.existing)


@pytest.mark.parametrize("seed", range(20))
def test_exact_pmedian_matches_brute_force_on_more_towns(seed):
    inst = synthetic_town(n_demand=60, n_sites=15, n_existing=3, grid=12, seed=seed)
    p = 2 + seed % 4
    res = exact_pmedian(inst, p)
    assert res.optimal and len(set(res.sites)) == p
    assert res.objective == pytest.approx(
        min(total_distance(inst, s) for s in combinations(range(15), p)))


def test_exact_on_a_larger_town():
    """325.5808 m was confirmed by CBC and HiGHS on the full, unreduced model."""
    inst = synthetic_town()
    res = exact_pmedian(inst, 8)
    assert res.optimal
    assert res.objective / inst.weights.sum() == pytest.approx(325.5808450380296)


def test_time_limit_still_gives_a_valid_answer():
    inst = synthetic_town()
    res = exact_pmedian(inst, 8, time_limit=0)
    best = 325.5808450380296 * inst.weights.sum()
    assert len(res.sites) == 8
    assert res.bound <= best + 1e-3 <= res.objective + 2e-3
