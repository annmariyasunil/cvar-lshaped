"""Every instance used in the tests and examples fits Gurobi's size-limited license."""

import pytest

from cases import SSLP_CASES, farmer_with_five_scenarios, sslp
from cvar_lshaped import Risk, extensive_form_size, farmer_problem, generate_sslp, solve_extensive_form

LICENSE_LIMIT = 2000
CVAR = Risk("cvar")   # the largest extensive form: one eta plus one z per scenario


@pytest.mark.parametrize("problem", [farmer_problem(), farmer_with_five_scenarios()]
                         + [sslp(case) for case in SSLP_CASES], ids=lambda p: p.name)
def test_extensive_form_fits_license(problem):
    num_vars, num_constrs = extensive_form_size(problem, CVAR)
    assert num_vars <= LICENSE_LIMIT
    assert num_constrs <= LICENSE_LIMIT


def test_size_formula_matches_built_model():
    problem = sslp(SSLP_CASES[0])
    built = solve_extensive_form(problem, CVAR)
    assert (built.num_vars, built.num_constrs) == extensive_form_size(problem, CVAR)


def test_sslp_5_25_50_is_too_large():
    # 5 servers, 25 clients, 50 scenarios needs a full license for the extensive
    # form, which is why it is not among the tests. Only the size is computed here.
    num_vars, _ = extensive_form_size(generate_sslp(5, 25, 50, seed=1), CVAR)
    assert num_vars > LICENSE_LIMIT
