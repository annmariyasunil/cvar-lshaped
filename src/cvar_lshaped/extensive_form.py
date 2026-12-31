"""Extensive form (deterministic equivalent): the whole problem as one model.

It carries a copy of the second-stage variables for every scenario, so it only
works for small instances. Here it is the ground truth that the decomposition
is checked against.
"""

from dataclasses import dataclass

import gurobipy as gp
import numpy as np
from gurobipy import GRB

from .problem import Risk, TwoStageProblem


@dataclass
class ExtensiveFormResult:
    objective: float
    x: np.ndarray
    eta: float          # CVaR threshold; None unless kind == "cvar" and rho < 1
    num_vars: int
    num_constrs: int


def extensive_form_size(problem: TwoStageProblem, risk: Risk):
    """Return (variables, constraints) of the extensive form without building it.

    Variable bounds are not counted as constraints. Gurobi's size-limited
    license allows 2000 of each.
    """
    extra = 1 if risk.has_tail_variable else 0
    num_vars = problem.n1 + (1 if risk.kind == "cvar" else 0)
    num_constrs = len(problem.b)
    for sc in problem.scenarios:
        m2, n2 = sc.W.shape
        num_vars += n2 + extra
        num_constrs += m2 + extra
    return num_vars, num_constrs


def solve_extensive_form(problem: TwoStageProblem, risk: Risk, fix_x=None):
    """Solve the extensive form with Gurobi.

    If fix_x is given, x is fixed to that vector, so the optimal value is the
    true objective of that first-stage decision. The tests use this to check
    that the x returned by the decomposition is optimal.
    """
    problem.check()
    model = gp.Model(f"EF_{problem.name}")
    model.Params.OutputFlag = 0
    model.Params.MIPGap = 0.0   # no optimality gap left when x is binary

    n1 = problem.n1
    vtype = np.where(problem.x_binary, GRB.BINARY, GRB.CONTINUOUS)
    x = model.addMVar(n1, lb=problem.x_lb, ub=problem.x_ub, vtype=vtype, name="x")
    if len(problem.b) > 0:
        model.addConstr(problem.A @ x <= problem.b, name="first_stage")
    if fix_x is not None:
        model.addConstr(x == np.asarray(fix_x, dtype=float), name="fix_x")

    objective = problem.c @ x

    # CVaR threshold eta (Rockafellar-Uryasev). At an optimum it is a
    # Value-at-Risk of the loss at level alpha.
    if risk.kind == "cvar":
        eta = model.addVar(lb=-GRB.INFINITY, name="eta")
        objective = objective + (1.0 - risk.rho) * eta
        threshold = eta
    else:
        eta = None
        threshold = risk.target

    for s, sc in enumerate(problem.scenarios):
        y = model.addMVar(sc.W.shape[1], lb=0.0, ub=sc.y_ub, name=f"y_{s}")
        model.addConstr(sc.W @ y + sc.T @ x >= sc.h, name=f"second_stage_{s}")
        loss = sc.q @ y
        objective = objective + sc.prob * risk.rho * loss
        if risk.has_tail_variable:
            # z_s >= max(L_s - threshold, 0): the part of the loss above the threshold
            z = model.addVar(lb=0.0, name=f"z_{s}")
            model.addConstr(z >= loss - threshold, name=f"tail_{s}")
            objective = objective + sc.prob * risk.tail_weight * z

    model.setObjective(objective, GRB.MINIMIZE)
    model.optimize()
    if model.Status != GRB.OPTIMAL:
        raise RuntimeError(f"extensive form ended with Gurobi status {model.Status}")

    return ExtensiveFormResult(
        objective=model.ObjVal,
        x=x.X.copy(),
        eta=eta.X if (eta is not None and risk.rho < 1.0) else None,
        num_vars=model.NumVars,
        num_constrs=model.NumConstrs,
    )
