"""Data containers for a two-stage stochastic program with a linear second stage.

The problem is stored in matrix form:

    first stage    x in X = {A x <= b,  x_lb <= x <= x_ub,  some x_j binary}
    scenario s     L_s(x) = min  q_s' y
                            s.t. W_s y >= h_s - T_s x
                                 0 <= y <= y_ub_s

L_s(x) is the second-stage cost ("loss") in scenario s. The risk measure is
applied to the random loss L(x), which takes the value L_s(x) with probability
p_s. The first-stage cost c'x is added outside the risk measure.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class Scenario:
    """Second-stage data of one scenario."""

    prob: float        # probability p_s
    q: np.ndarray      # second-stage cost vector, shape (n2,)
    W: np.ndarray      # recourse matrix, shape (m2, n2)
    T: np.ndarray      # technology matrix, shape (m2, n1)
    h: np.ndarray      # right-hand side, shape (m2,)
    y_ub: np.ndarray   # upper bounds on y, shape (n2,); np.inf where there is none


@dataclass
class TwoStageProblem:
    """First-stage data plus the list of scenarios."""

    name: str
    c: np.ndarray          # first-stage cost vector, shape (n1,)
    A: np.ndarray          # first-stage constraints A x <= b, shape (m1, n1)
    b: np.ndarray          # shape (m1,)
    x_lb: np.ndarray       # shape (n1,)
    x_ub: np.ndarray       # shape (n1,)
    x_binary: np.ndarray   # bool, shape (n1,); True where x_j must be 0 or 1
    scenarios: list
    # A number M with |L_s(x)| <= M for every x in X and every scenario s.
    # The L-shaped master keeps the CVaR threshold eta inside [-M, M].
    loss_bound: float

    @property
    def n1(self):
        return len(self.c)

    @property
    def num_scenarios(self):
        return len(self.scenarios)

    def check(self):
        """Raise ValueError if the array shapes or the probabilities are inconsistent."""
        n1 = self.n1
        m1 = len(self.b)
        if self.A.shape != (m1, n1):
            raise ValueError(f"A has shape {self.A.shape}, expected {(m1, n1)}")
        for arr, label in [(self.x_lb, "x_lb"), (self.x_ub, "x_ub"), (self.x_binary, "x_binary")]:
            if len(arr) != n1:
                raise ValueError(f"{label} has length {len(arr)}, expected {n1}")
        if not self.loss_bound > 0:
            raise ValueError("loss_bound must be positive")
        total = sum(sc.prob for sc in self.scenarios)
        if abs(total - 1.0) > 1e-9:
            raise ValueError(f"scenario probabilities sum to {total}, not 1")
        for s, sc in enumerate(self.scenarios):
            m2, n2 = sc.W.shape
            if sc.T.shape != (m2, n1) or len(sc.h) != m2 or len(sc.q) != n2 or len(sc.y_ub) != n2:
                raise ValueError(f"scenario {s} has inconsistent array shapes")


@dataclass(frozen=True)
class Risk:
    """Objective weights and risk measure.

    The objective is  c'x + rho * E[L] + (1 - rho) * R[L]  with

        kind = "neutral":  no risk term (rho must be 1)
        kind = "excess":   R[L] = E[(L - target)^+], with a fixed target
        kind = "cvar":     R[L] = CVaR_alpha(L)
    """

    kind: str = "cvar"
    rho: float = 0.5
    alpha: float = 0.95    # used only when kind == "cvar"
    target: float = 0.0    # used only when kind == "excess"

    def __post_init__(self):
        if self.kind not in ("neutral", "excess", "cvar"):
            raise ValueError(f"unknown risk kind {self.kind!r}")
        if not 0.0 <= self.rho <= 1.0:
            raise ValueError("rho must lie in [0, 1]")
        if self.kind == "neutral" and self.rho != 1.0:
            raise ValueError('kind="neutral" requires rho = 1')
        if self.kind == "cvar" and not 0.0 < self.alpha < 1.0:
            raise ValueError("alpha must lie strictly between 0 and 1")

    @property
    def has_tail_variable(self):
        """True if each scenario needs the variable z_s >= L_s - threshold."""
        return self.kind in ("excess", "cvar")

    @property
    def tail_weight(self):
        """Objective coefficient of z_s inside scenario s (before multiplying by p_s)."""
        if self.kind == "cvar":
            return (1.0 - self.rho) / (1.0 - self.alpha)
        if self.kind == "excess":
            return 1.0 - self.rho
        return 0.0


RISK_NEUTRAL = Risk(kind="neutral", rho=1.0)
