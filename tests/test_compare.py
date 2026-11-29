"""Side-by-side comparison of two sets of runs."""

from __future__ import annotations

import pytest

from teachclm.metrics.compare import METRICS, by_task, lockstep, table, task_of
from test_edits import M2, M2_RUNS

needs_m2 = pytest.mark.skipif(not M2_RUNS, reason="runs/m2 is not on this machine")


def test_repeats_of_a_task_share_its_name():
    assert task_of("kv-store-R1000-seed42-r3") == "kv-store-R1000-seed42"
    assert task_of("kv-store-R1000-seed42") == "kv-store-R1000-seed42"
    assert task_of("needle-retention-K4-C24-seed42-r12") == "needle-retention-K4-C24-seed42"


@needs_m2
def test_a_set_of_runs_compared_with_itself_shows_the_same_numbers_twice():
    groups = by_task(M2 / "slice1")
    kv = groups["kv-store-R1000-seed42"]
    assert len(groups) == 8 and len(kv) == 1
    assert (kv[0]["reward"], kv[0]["LM calls"], kv[0]["applied edits"]) == (1.0, 83, 10)
    assert set(kv[0]) == set(METRICS)

    text = table(M2 / "slice1", M2 / "slice1")
    rows = [line.split() for line in text.splitlines() if line.startswith("  reward")]
    assert len(rows) == 8 and all(row[-1] == row[-2] for row in rows)


@needs_m2
def test_lockstep_counts_the_calls_two_runs_made_with_the_same_context():
    kv42 = M2 / "slice1" / "kv-store-R1000-seed42" / "agent"
    kv43 = M2 / "slice1" / "kv-store-R1000-seed43" / "agent"
    assert lockstep(kv42, kv42) == (83, 83, 83)
    assert lockstep(kv42, kv43) == (0, 83, 59)        # different task instances: the first context differs
