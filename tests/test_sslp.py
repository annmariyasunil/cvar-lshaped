"""Small generated server-location instances: decomposition against the extensive form."""

import numpy as np
import pytest

from cases import SSLP_CASES, SSLP_RISKS, risk_id, sslp
from cvar_lshaped import compare

REL_TOL = 1e-6


@pytest.mark.parametrize("case", SSLP_CASES, ids=lambda c: "sslp_{}_{}_{}_seed{}".format(*c))
@pytest.mark.parametrize("risk", SSLP_RISKS, ids=risk_id)
def test_matches_extensive_form(case, risk):
    problem = sslp(case)
    result = compare(problem, risk)
    scale = max(1.0, abs(result.extensive_form.objective))

    assert result.lshaped.converged
    # optimal value
    assert result.objective_diff <= REL_TOL * scale
    # first-stage solution: binary, and optimal when re-evaluated in the extensive form
    x = result.lshaped.x
    assert np.all(np.isclose(x, 0.0, atol=1e-6) | np.isclose(x, 1.0, atol=1e-6))
    assert result.x_objective_diff <= REL_TOL * scale


def test_generator_is_reproducible():
    first, second = sslp(SSLP_CASES[0]), sslp(SSLP_CASES[0])
    assert np.array_equal(first.c, second.c)
    assert all(np.array_equal(a.h, b.h) for a, b in zip(first.scenarios, second.scenarios))
