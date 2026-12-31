"""Check the reported objective without using the Rockafellar-Uryasev formulation.

The decomposition and the extensive form both write CVaR with the threshold
variable eta, so agreement between them would not catch a mistake in that
formula. Here the scenario losses of the returned x are computed one by one and
CVaR is taken straight from its definition for a discrete distribution: the
average loss over the worst (1 - alpha) of the probability mass.
"""

import numpy as np
import pytest

from cases import SSLP_CASES, farmer_with_five_scenarios, sslp
from cvar_lshaped import RISK_NEUTRAL, Risk, farmer_problem, solve_lshaped
from cvar_lshaped.lshaped import solve_subproblem


def cvar_by_sorting(losses, probs, alpha):
    order = np.argsort(losses)[::-1]          # worst loss first
    remaining = 1.0 - alpha                   # probability mass still to fill
    total = 0.0
    for s in order:
        mass = min(probs[s], remaining)
        total += mass * losses[s]
        remaining -= mass
        if remaining <= 1e-15:
            break
    return total / (1.0 - alpha)


def test_cvar_by_sorting_on_known_numbers():
    losses = np.array([10.0, 20.0, 30.0, 40.0])
    probs = np.full(4, 0.25)
    assert cvar_by_sorting(losses, probs, 0.75) == pytest.approx(40.0)
    assert cvar_by_sorting(losses, probs, 0.5) == pytest.approx(35.0)
    assert cvar_by_sorting(losses, probs, 0.6) == pytest.approx((0.25 * 40 + 0.15 * 30) / 0.4)


PROBLEMS = [farmer_problem(), farmer_with_five_scenarios(), sslp(SSLP_CASES[0]), sslp(SSLP_CASES[3])]


@pytest.mark.parametrize("problem", PROBLEMS, ids=lambda p: p.name + f"_{p.num_scenarios}sc")
@pytest.mark.parametrize("rho,alpha", [(0.5, 0.95), (0.5, 0.8), (0.0, 0.8), (0.3, 0.5), (0.6, 0.85)])
def test_objective_equals_mean_plus_cvar(problem, rho, alpha):
    result = solve_lshaped(problem, Risk("cvar", rho=rho, alpha=alpha))

    # second-stage cost of the returned x in every scenario
    losses = np.array([solve_subproblem(sc, RISK_NEUTRAL, result.x, 0.0)[0]
                       for sc in problem.scenarios])
    probs = np.array([sc.prob for sc in problem.scenarios])

    expected = (problem.c @ result.x + rho * probs @ losses
                + (1.0 - rho) * cvar_by_sorting(losses, probs, alpha))
    assert result.objective == pytest.approx(expected, rel=1e-6, abs=1e-6)
