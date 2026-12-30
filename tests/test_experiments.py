import dataclasses

import numpy as np
import pytest

from experiments import (build_tables, compare, draw_charts, holm, p_levels,
                         per_scenario, population_check, run_all, wilcoxon_table, write_report)
from wasteopt.instance import synthetic_town


def test_p_levels():
    levels = p_levels(12, 144)
    assert {10, 12, 14} <= set(levels) and len(levels) >= 10
    assert len(p_levels(2, 144)) >= 10  # few existing points: still enough pairs
    assert max(p_levels(12, 13)) == 13


def test_holm_by_hand():
    # 3 x 0.01, then 2 x 0.03, then 0.04 raised to match the one before it.
    assert holm([0.04, 0.01, 0.03]) == pytest.approx([0.06, 0.03, 0.06])


def test_compare_by_hand():
    # Ten pairs, all in favour of the first: p = 2 / 2**10.
    r = compare(np.arange(10), np.arange(10) + np.arange(1, 11))
    assert r["p_value"] == pytest.approx(2 / 1024) and r["first_better"] == 10
    assert compare([1, 2, 3], [1, 2, 3])["p_value"] == 1


@pytest.fixture(scope="module")
def small():
    inst = synthetic_town(n_demand=60, n_sites=15, n_existing=4, grid=12)
    return inst, run_all(inst, [2, 4, 5], (200, 300), seeds=3)


def test_every_combination_runs_once(small):
    _, raw = small
    # 2 distance models x 3 levels x 2 limits x (3 K-means + 3 + 3 coverage)
    assert len(raw) == 2 * 3 * 2 * 9
    assert not raw.drop(columns="proven_best").isna().any().any()


def test_nothing_beats_the_optimum(small):
    data = per_scenario(small[1])
    assert (data.gap_pct >= -1e-6).all()
    best = data[(data.method == "exact") & (data.distance_model == "network")]
    assert best.gap_pct.abs().max() < 1e-6


def test_report_is_written(small, tmp_path):
    inst, raw = small
    data = per_scenario(raw)
    assert len(wilcoxon_table(data)) == 5
    tables = build_tables(inst, data, raw)
    first = tables["1_existing_vs_optimised"][1]
    assert first["Change in average walk (%)"][0] == 0 and len(first) == 8
    write_report(tmp_path, tables, draw_charts(inst, data, tmp_path, "x"), ["a"], True)
    text = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert "not real" in text and len(list(tmp_path.glob("*.png"))) == 4


def test_population_check():
    inst = synthetic_town(n_demand=60, n_sites=15, n_existing=4, grid=12)
    same = population_check(inst, inst, [2, 4])
    assert same["Sites chosen by both"].tolist() == [2, 4]
    assert np.allclose(same["Extra walk (%)"], 0)
    weights = np.random.default_rng(0).permutation(inst.weights) ** 2
    other = population_check(inst, dataclasses.replace(inst, weights=weights), [2, 4])
    assert (other.filter(like="Extra walk") >= -1e-6).all().all()
