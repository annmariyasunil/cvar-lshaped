"""Solve one instance both ways and report the difference."""

from dataclasses import dataclass

import numpy as np

from .extensive_form import ExtensiveFormResult, solve_extensive_form
from .lshaped import LShapedResult, solve_lshaped


@dataclass
class Comparison:
    extensive_form: ExtensiveFormResult
    lshaped: LShapedResult
    objective_diff: float     # |extensive-form value - L-shaped value|
    x_diff: float             # largest componentwise difference between the two x
    x_objective_diff: float   # |extensive-form value - true objective of the L-shaped x|


def compare(problem, risk, tol=1e-6):
    """Run the extensive form and the L-shaped method on the same instance.

    The two x vectors can differ when the optimum is not unique, so the
    L-shaped x is also re-evaluated by solving the extensive form with x fixed.
    """
    ef = solve_extensive_form(problem, risk)
    ls = solve_lshaped(problem, risk, tol=tol)
    ef_at_ls_x = solve_extensive_form(problem, risk, fix_x=ls.x)
    return Comparison(
        extensive_form=ef,
        lshaped=ls,
        objective_diff=abs(ef.objective - ls.objective),
        x_diff=float(np.max(np.abs(ef.x - ls.x))),
        x_objective_diff=abs(ef.objective - ef_at_ls_x.objective),
    )


def print_comparison(label, result):
    ef, ls = result.extensive_form, result.lshaped
    # "+ 0.0" turns the -0.0 that rounding can produce into 0.0
    print(label)
    print(f"  extensive form: objective {ef.objective:.4f}   x = {np.round(ef.x, 4) + 0.0}")
    print(f"  L-shaped:       objective {ls.objective:.4f}   x = {np.round(ls.x, 4) + 0.0}"
          f"   ({ls.iterations} iterations)")
    print(f"  objective difference {result.objective_diff:.2e}, "
          f"largest difference in x {result.x_diff:.2e}")
