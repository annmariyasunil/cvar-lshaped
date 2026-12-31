"""Instances and risk settings shared by the tests.

Every instance here has an extensive form below Gurobi's size-limited license
(2000 variables, 2000 constraints); test_sizes.py checks that.
"""

from cvar_lshaped import RISK_NEUTRAL, Risk, farmer_problem, generate_sslp

# (servers, clients, scenarios, seed)
SSLP_CASES = [
    (3, 10, 15, 1),
    (3, 10, 15, 2),
    (3, 10, 15, 3),
    (4, 12, 30, 1),
    (4, 12, 30, 2),
    (5, 10, 30, 1),
]

# alpha = 0.95 with 30 or fewer equally likely scenarios makes CVaR equal to the
# worst scenario, so lower levels are included to get a tail of several scenarios.
FARMER_RISKS = [
    RISK_NEUTRAL,
    Risk("excess", rho=0.5, target=-200000.0),
    Risk("excess", rho=0.0, target=-150000.0),
    Risk("cvar", rho=1.0, alpha=0.95),
    Risk("cvar", rho=0.7, alpha=0.95),
    Risk("cvar", rho=0.3, alpha=0.95),
    Risk("cvar", rho=0.0, alpha=0.95),
    Risk("cvar", rho=0.5, alpha=0.5),
    Risk("cvar", rho=0.0, alpha=0.5),
]

SSLP_RISKS = [
    RISK_NEUTRAL,
    Risk("excess", rho=0.5, target=-30.0),
    Risk("cvar", rho=0.5, alpha=0.95),
    Risk("cvar", rho=0.5, alpha=0.8),
    Risk("cvar", rho=0.0, alpha=0.8),
    Risk("cvar", rho=0.2, alpha=0.5),
]


def farmer_with_five_scenarios():
    """Farmer's problem with five unequal scenarios, so the CVaR tail can split a scenario."""
    return farmer_problem(
        yield_factors=(0.7, 0.85, 1.0, 1.1, 1.25),
        probabilities=(0.1, 0.2, 0.4, 0.2, 0.1),
    )


def sslp(case):
    servers, clients, scenarios, seed = case
    return generate_sslp(servers, clients, scenarios, seed)


def risk_id(risk):
    if risk.kind == "neutral":
        return "neutral"
    if risk.kind == "excess":
        return f"excess-rho{risk.rho}-target{risk.target:g}"
    return f"cvar-rho{risk.rho}-alpha{risk.alpha}"
