import math

import pytest

from fastflow_wam.eval.metrics import mcnemar_exact, two_proportion_z


def test_mcnemar_exact_matches_hand_computed_binomial_tails():
    assert mcnemar_exact(0, 10) == pytest.approx(2 / 1024)           # 2 * P(X=0), X ~ Bin(10, 1/2)
    assert mcnemar_exact(2, 8) == pytest.approx(112 / 1024)          # 2 * (1 + 10 + 45) / 1024
    assert mcnemar_exact(3, 0) == pytest.approx(0.25)                # 2 * (1/8)
    assert mcnemar_exact(5, 5) == 1.0                                # balanced -> capped at 1
    assert mcnemar_exact(0, 0) == 1.0                                # no discordant pairs
    assert mcnemar_exact(8, 2) == mcnemar_exact(2, 8)                # two-sided


def test_two_proportion_z_matches_known_value_and_degenerate_cases():
    z, p = two_proportion_z(110, 200, 90, 200)     # pooled 0.5, diff 0.1, se 0.05 -> z = 2 exactly
    assert z == pytest.approx(2.0)
    assert p == pytest.approx(0.0455002638963584)  # 2 * (1 - Phi(2))
    assert two_proportion_z(5, 10, 5, 10) == (0.0, 1.0)
    assert two_proportion_z(0, 10, 0, 10) == (0.0, 1.0)
    with pytest.raises(ValueError):
        two_proportion_z(1, 0, 1, 5)
    z_neg, _ = two_proportion_z(90, 200, 110, 200)
    assert z_neg == pytest.approx(-2.0) and math.isfinite(z_neg)


def test_summarise_mcnemar_p_matches_discordant_counts():
    import importlib.util
    from pathlib import Path

    import numpy as np

    path = Path(__file__).resolve().parents[1] / "scripts" / "wam_modes_compare.py"
    spec = importlib.util.spec_from_file_location("wam_modes_compare", path)
    wam = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wam)
    direct = np.array([0.1] * 3 + [0.3] * 5)                      # 3 successes at tau 0.2
    res = {m: direct.copy() for m in wam.METHODS}
    res["mode B"] = np.full(8, 0.1)                                # succeeds on the 5 windows direct missed
    ev = {"ep": np.arange(8)}
    rows = {r[0]: r for r in wam.summarise(res, ev, tau=0.2)}
    assert rows["mode B"][6] == pytest.approx(mcnemar_exact(0, 5))  # = 2 / 32
    assert rows["CEM-16"][6] == 1.0
    assert rows["direct"][6] == 1.0
