"""Farmer's problem under the three objectives, each checked against the extensive form.

Run from the repository root after `pip install -e .`:

    python examples/farmer.py
"""

from cvar_lshaped import RISK_NEUTRAL, Risk, compare, farmer_problem, print_comparison

problem = farmer_problem()

print_comparison("Risk-neutral (textbook optimum: x = (170, 80, 250), objective -108390)",
                 compare(problem, RISK_NEUTRAL))
print()

print_comparison("Expected excess over a second-stage cost of -200000, rho = 0.5",
                 compare(problem, Risk("excess", rho=0.5, target=-200000.0)))
print()

# With three equally likely scenarios, CVaR at alpha = 0.95 is the cost of the
# worst scenario, so alpha = 0.5 is shown as well.
for alpha in (0.95, 0.5):
    for rho in (0.7, 0.3, 0.0):
        print_comparison(f"Mean-CVaR, rho = {rho}, alpha = {alpha}",
                         compare(problem, Risk("cvar", rho=rho, alpha=alpha)))
    print()
