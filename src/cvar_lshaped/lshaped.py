"""Single-cut L-shaped (Benders) decomposition for the mean-risk two-stage model.

Master problem, over the first-stage decision x, the CVaR threshold eta and a
variable theta that under-estimates the expected scenario cost:

    min  c'x + (1 - rho) * eta + theta
    s.t. x in X
         theta >= alpha_k + beta_k' x + gamma_k * eta      for every cut k

Scenario subproblem, with x and eta fixed to the master's trial point:

    phi_s(x, eta) = min  rho * q_s'y + w * z
                    s.t. W_s y >= h_s - T_s x          (dual pi_s)
                         z - q_s'y >= -eta             (dual mu_s)
                         0 <= y <= y_ub_s,  z >= 0

with w = (1 - rho) / (1 - alpha). Adding up, c'x + (1 - rho) * eta +
sum_s p_s phi_s(x, eta) is the mean-CVaR objective written with the
Rockafellar-Uryasev formula  CVaR_alpha(L) = min_eta eta + E[(L - eta)^+] / (1 - alpha).

For the expected excess measure, eta is a fixed target instead of a variable
and w = 1 - rho. For the risk-neutral model there is no z and no eta.

The second stage must be a linear program, because the cuts come from LP duals.
Only optimality cuts are generated, so every subproblem must be feasible for
every x in X (relatively complete recourse).
"""

from dataclasses import dataclass, field

import gurobipy as gp
import numpy as np
from gurobipy import GRB

from .problem import Risk, TwoStageProblem


@dataclass
class LShapedResult:
    objective: float       # best upper bound = true objective of the returned x
    lower_bound: float     # last master value
    x: np.ndarray
    eta: float             # CVaR threshold; None unless kind == "cvar" and rho < 1
    iterations: int
    converged: bool
    history: list = field(default_factory=list)   # (iteration, lower bound, upper bound)


def _add_first_stage(model, problem):
    """Add x and the constraints that define X. Returns the x variables."""
    vtype = np.where(problem.x_binary, GRB.BINARY, GRB.CONTINUOUS)
    x = model.addMVar(problem.n1, lb=problem.x_lb, ub=problem.x_ub, vtype=vtype, name="x")
    if len(problem.b) > 0:
        model.addConstr(problem.A @ x <= problem.b, name="first_stage")
    return x


def _initial_first_stage_point(problem):
    """A feasible x to start from: the cheapest point of X, ignoring the second stage."""
    model = gp.Model("initial_point")
    model.Params.OutputFlag = 0
    x = _add_first_stage(model, problem)
    model.setObjective(problem.c @ x, GRB.MINIMIZE)
    model.optimize()
    if model.Status != GRB.OPTIMAL:
        raise RuntimeError(f"no initial first-stage point (Gurobi status {model.Status})")
    return x.X.copy()


def solve_subproblem(scenario, risk, x_hat, threshold):
    """Solve one scenario LP at the trial point.

    threshold is the trial value of eta (CVaR) or the fixed target (expected
    excess); it is ignored for the risk-neutral model.

    Returns (phi, pi, mu): the optimal value, the duals of W y >= h - T x, and
    the dual of the tail constraint (0.0 if there is no tail constraint).
    """
    model = gp.Model("subproblem")
    model.Params.OutputFlag = 0

    y = model.addMVar(scenario.W.shape[1], lb=0.0, ub=scenario.y_ub, name="y")
    second_stage = model.addConstr(
        scenario.W @ y >= scenario.h - scenario.T @ x_hat, name="second_stage"
    )
    loss = scenario.q @ y
    objective = risk.rho * loss

    tail = None
    if risk.has_tail_variable:
        z = model.addVar(lb=0.0, name="z")
        # z >= loss - threshold, written with the threshold alone on the
        # right-hand side so that its dual mu gives the sensitivity to eta.
        tail = model.addConstr(z - loss >= -threshold, name="tail")
        objective = objective + risk.tail_weight * z

    model.setObjective(objective, GRB.MINIMIZE)
    model.optimize()
    if model.Status != GRB.OPTIMAL:
        raise RuntimeError(
            f"subproblem ended with Gurobi status {model.Status}; "
            "the method needs every subproblem to be feasible and bounded"
        )

    pi = np.atleast_1d(second_stage.Pi).copy()
    mu = 0.0 if tail is None else float(tail.Pi)
    return model.ObjVal, pi, mu


def solve_lshaped(problem: TwoStageProblem, risk: Risk, tol=1e-6, max_iter=500, verbose=False):
    """Run the single-cut L-shaped method.

    Stops when  UB - LB <= tol * max(1, |UB|).

    The model has eta free, but with only a few cuts the master would be
    unbounded in eta. The master therefore keeps eta in [-M, M] with
    M = problem.loss_bound. This loses nothing: for any x, an optimal eta is a
    Value-at-Risk of the loss, which lies between the smallest and the largest
    scenario loss, and those are within [-M, M].
    """
    problem.check()
    probs = np.array([sc.prob for sc in problem.scenarios])
    eta_in_master = risk.kind == "cvar"

    # ---- master problem (starts with no cuts) ------------------------------
    master = gp.Model(f"master_{problem.name}")
    master.Params.OutputFlag = 0
    master.Params.MIPGap = 0.0   # solve the master to proven optimality when x is binary
    x = _add_first_stage(master, problem)
    theta = master.addVar(lb=-GRB.INFINITY, name="theta")
    master_objective = problem.c @ x + theta
    if eta_in_master:
        eta = master.addVar(lb=-problem.loss_bound, ub=problem.loss_bound, name="eta")
        # (1 - rho) * eta is the first term of (1 - rho) * CVaR; the second
        # term, (1 - rho) / (1 - alpha) * E[z], sits inside the subproblems.
        master_objective = master_objective + (1.0 - risk.rho) * eta
    master.setObjective(master_objective, GRB.MINIMIZE)

    # ---- first trial point -------------------------------------------------
    x_hat = _initial_first_stage_point(problem)
    eta_hat = 0.0

    lower_bound = -np.inf
    upper_bound = np.inf
    best_x, best_eta = None, None
    history = []
    converged = False
    iteration = 0

    if verbose:
        print(f"{'iter':>4} {'lower bound':>16} {'upper bound':>16} {'gap':>10}")

    while iteration < max_iter:
        iteration += 1

        # 1. Solve every scenario at the trial point (x_hat, eta_hat).
        threshold = eta_hat if eta_in_master else risk.target
        phi = np.empty(problem.num_scenarios)
        beta = np.zeros(problem.n1)
        gamma = 0.0
        for s, sc in enumerate(problem.scenarios):
            phi[s], pi, mu = solve_subproblem(sc, risk, x_hat, threshold)
            # Cut slopes. The dual solution (pi, mu) stays dual feasible when x
            # and eta change, because they enter only the right-hand sides
            # h - T x and -eta. Weak duality then gives, for every (x, eta),
            #     phi_s(x, eta) >= phi_s(x_hat, eta_hat)
            #                      - pi' T_s (x - x_hat) - mu * (eta - eta_hat),
            # with equality at the trial point. Averaging over scenarios:
            beta += -sc.prob * (sc.T.T @ pi)
            gamma += -sc.prob * mu
        expected_phi = float(probs @ phi)

        # 2. True objective of the trial point. It is feasible, so this is an
        #    upper bound on the optimal value.
        trial_objective = float(problem.c @ x_hat) + expected_phi
        if eta_in_master:
            trial_objective += (1.0 - risk.rho) * eta_hat
        if trial_objective < upper_bound:
            upper_bound = trial_objective
            best_x = x_hat.copy()
            best_eta = eta_hat if eta_in_master else None

        # 3. Optimality cut  theta >= alpha + beta'x + gamma * eta.
        #    The intercept makes the cut tight at the trial point.
        alpha_cut = expected_phi - float(beta @ x_hat)
        if eta_in_master:
            alpha_cut -= gamma * eta_hat
            master.addConstr(theta >= alpha_cut + beta @ x + gamma * eta, name=f"cut_{iteration}")
        else:
            master.addConstr(theta >= alpha_cut + beta @ x, name=f"cut_{iteration}")

        # 4. Solve the master. theta under-estimates the expected scenario
        #    cost, so the master value is a lower bound.
        master.optimize()
        if master.Status != GRB.OPTIMAL:
            raise RuntimeError(f"master ended with Gurobi status {master.Status}")
        # ObjBound is Gurobi's proven bound on the master optimum. For an LP
        # master it equals the optimal value.
        lower_bound = master.ObjBound
        x_hat = x.X.copy()
        if eta_in_master:
            eta_hat = eta.X

        gap = upper_bound - lower_bound
        history.append((iteration, lower_bound, upper_bound))
        if verbose:
            print(f"{iteration:>4} {lower_bound:>16.4f} {upper_bound:>16.4f} {gap:>10.2e}")

        if gap <= tol * max(1.0, abs(upper_bound)):
            converged = True
            break

    if eta_in_master and risk.rho == 1.0:
        # The CVaR term has weight zero, so eta is arbitrary and not reported.
        best_eta = None

    return LShapedResult(
        objective=upper_bound,
        lower_bound=lower_bound,
        x=best_x,
        eta=best_eta,
        iterations=iteration,
        converged=converged,
        history=history,
    )
