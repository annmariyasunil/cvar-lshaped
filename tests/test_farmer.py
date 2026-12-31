"""Farmer's problem: decomposition against the textbook and the extensive form."""

import numpy as np
import pytest

from cases import FARMER_RISKS, farmer_with_five_scenarios, risk_id
from cvar_lshaped import RISK_NEUTRAL, compare, farmer_problem, solve_lshaped

REL_TOL = 1e-6


def test_risk_neutral_matches_textbook():
    # Birge and Louveaux report x = (170, 80, 250) and a profit of 108390.
    result = solve_lshaped(farmer_problem(), RISK_NEUTRAL)
    assert result.converged
    assert result.objective == pytest.approx(-108390.0, rel=REL_TOL)
    assert result.x == pytest.approx([170.0, 80.0, 250.0], abs=1e-4)


@pytest.mark.parametrize("problem_factory", [farmer_problem, farmer_with_five_scenarios],
                         ids=["3-scenarios", "5-scenarios"])
@pytest.mark.parametrize("risk", FARMER_RISKS, ids=risk_id)
def test_matches_extensive_form(problem_factory, risk):
    problem = problem_factory()
    result = compare(problem, risk)
    scale = max(1.0, abs(result.extensive_form.objective))

    assert result.lshaped.converged
    # optimal value
    assert result.objective_diff <= REL_TOL * scale
    # first-stage solution: feasible, and optimal when re-evaluated in the extensive form
    x = result.lshaped.x
    assert np.all(x >= -1e-9)
    assert np.all(problem.A @ x <= problem.b + 1e-6)
    assert result.x_objective_diff <= REL_TOL * scale
