"""A small generated server-location instance: iteration log and a sweep over rho.

Run from the repository root after `pip install -e .`:

    python examples/sslp_small.py
"""

import numpy as np

from cvar_lshaped import (RISK_NEUTRAL, Risk, compare, extensive_form_size, generate_sslp,
                          print_comparison, solve_lshaped)

ALPHA = 0.8

problem = generate_sslp(num_servers=3, num_clients=10, num_scenarios=15, seed=1)
num_vars, num_constrs = extensive_form_size(problem, Risk("cvar"))
print(f"{problem.name}: extensive form has {num_vars} variables and {num_constrs} constraints")
print()

print(f"L-shaped iterations for rho = 0.5, alpha = {ALPHA}")
result = solve_lshaped(problem, Risk("cvar", rho=0.5, alpha=ALPHA), verbose=True)
print(f"x = {np.round(result.x).astype(int)}, eta = {result.eta:.4f}, objective = {result.objective:.4f}")
print()

print_comparison("Risk-neutral", compare(problem, RISK_NEUTRAL))
for rho in (0.75, 0.5, 0.25, 0.0):
    print_comparison(f"Mean-CVaR, rho = {rho}, alpha = {ALPHA}",
                     compare(problem, Risk("cvar", rho=rho, alpha=ALPHA)))
