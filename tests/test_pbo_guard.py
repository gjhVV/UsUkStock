"""A strategy search can only overfit by selection when it has ≥2 distinct candidates."""
from __future__ import annotations

import numpy as np

from usuk_quant.evolution.genetic_evolver import _selection_pbo


def test_single_candidate_cannot_overfit_so_it_fails_the_gate():
    excess = np.array([[0.01, -0.02, 0.03, 0.0, 0.015, -0.01, 0.02, -0.005]])
    assert _selection_pbo(excess) == 1.0


def test_all_identical_candidates_are_not_a_real_search():
    row = [0.01, -0.02, 0.03, 0.0, 0.015, -0.01, 0.02, -0.005]
    assert _selection_pbo(np.array([row, row, row, row])) == 1.0


def test_distinct_candidates_get_a_real_probability_in_range():
    rng = np.random.default_rng(0)
    excess = rng.normal(0.0, 0.01, size=(27, 900))
    pbo = _selection_pbo(excess)
    assert 0.0 <= pbo <= 1.0
    # A genuine search of noise is not pinned to the degenerate 1.0
    assert pbo < 1.0
