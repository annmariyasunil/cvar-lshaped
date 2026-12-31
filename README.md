# cvar-lshaped

A small Python implementation of the single-cut L-shaped (Benders) method for two-stage stochastic programs with a mean-CVaR objective. It comes with an extensive-form solver that is used to check the decomposition on small instances. Both use Gurobi.

This is a study implementation. The aim was to understand the method and to be able to test every part of it. It is not a solver for large problems, and the method itself is not new (see References).

## The problem

In a two-stage stochastic program you make a decision $x$ now, then a random scenario is revealed, and then you make a second decision $y$ that depends on the scenario. The usual objective is the expected total cost. That can hide a few scenarios with very high cost. A mean-CVaR objective adds a penalty on the average cost of the worst $(1-\alpha)$ share of scenarios, so the solution trades some expected cost for a better tail.

## The model

There are $S$ scenarios with probabilities $p_s$. The second-stage cost in scenario $s$ is

```math
L_s(x) = \min_{y}\ \{\, q_s^\top y \;:\; W_s y \ge h_s - T_s x,\ 0 \le y \le u_s \,\}.
```

The problem solved is

```math
\min_{x \in X}\ c^\top x + \rho\,\mathbb{E}[L(x)] + (1-\rho)\,\mathrm{CVaR}_\alpha[L(x)], \qquad 0 \le \rho \le 1,
```

and CVaR is written with the formula of Rockafellar and Uryasev,

```math
\mathrm{CVaR}_\alpha[L] = \min_{\eta}\ \Big\{ \eta + \frac{1}{1-\alpha} \sum_s p_s \max(L_s - \eta,\ 0) \Big\}.
```

The threshold $\eta$ becomes one extra first-stage variable, and each scenario gets one extra variable $z_s \ge L_s - \eta$, $z_s \ge 0$. With $\rho = 1$ this is the ordinary risk-neutral problem.

The risk measure is applied to the second-stage cost only. For CVaR this is the same as applying it to the total cost $c^\top x + L$, because $c^\top x$ is a constant for a given $x$ and CVaR passes constants through.

The code also handles the expected excess over a fixed target $\tau$, $\mathbb{E}[\max(L - \tau, 0)]$, in place of CVaR. It is the same model with the threshold fixed instead of optimised.

## What is verified and what is not

Verified, by the tests in this repository:

- On the farmer's problem (Birge and Louveaux), the risk-neutral run returns the textbook solution, $x = (170, 80, 250)$ with objective $-108390$.
- On the farmer's problem (3 and 5 scenarios) and on six small generated server-location instances (up to 5 servers, 12 clients, 30 scenarios), the decomposition and the extensive form give the same optimal value to a relative tolerance of $10^{-6}$, for the risk-neutral, expected-excess and mean-CVaR objectives and several values of $\rho$ and $\alpha$.
- The first-stage solution returned by the decomposition is re-evaluated in the extensive form with $x$ fixed and reaches the same optimal value.
- The reported mean-CVaR objective is recomputed without the $\eta$ formulation: scenario costs are computed one by one and CVaR is taken from its definition by sorting them. This guards against a mistake shared by the two solvers.

Not verified, or not supported:

- **Linear second stage only.** The cuts come from LP duals. An integer second stage is not supported.
- **No large instances.** Everything here is small enough for the extensive form to solve in a moment. There are no results on run time or scaling, and no claim that this implementation is fast. It rebuilds every subproblem from scratch at every iteration and adds one aggregated cut per iteration.
- **No feasibility cuts.** Every scenario problem must be feasible for every $x \in X$. Both test problems satisfy this by construction.
- **Not the SIPLIB benchmark.** The server-location instances have the structure of the SSLP of Ntaimo and Sen, but the data are generated here with parameter ranges picked for this repository, the assignment variables are continuous in $[0, 1]$ where the original has binary assignments, and the objective is written as a cost to minimise. Objective values cannot be compared with published SSLP results.
- **CVaR at $\alpha = 0.95$ with few scenarios is the worst case.** With 30 or fewer equally likely scenarios the worst 5% is a single scenario. The tests therefore also use $\alpha = 0.5$ and $0.8$, and a farmer's problem with unequal probabilities.
- Tested on Linux with Python 3.13, gurobipy 14.0.0, numpy 2.5.3, scipy 1.18.1 and pytest 9.1.1. Other versions have not been tried.

## Install and run

You need Python, Gurobi's Python package, numpy and scipy (Gurobi's matrix interface needs scipy). `pip install gurobipy` includes a size-limited license (2000 variables and 2000 constraints). Every test and example here stays below that limit, so no other license is needed.

```
git clone https://github.com/annmariyasunil/cvar-lshaped.git
cd cvar-lshaped
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

Run the tests (about a minute):

```
pytest
```

Run the examples:

```
python examples/farmer.py
python examples/sslp_small.py
```

## Files

```
src/cvar_lshaped/
    problem.py          data classes: the two-stage problem in matrix form, and the risk settings
    extensive_form.py   the whole problem as one Gurobi model (ground truth)
    lshaped.py          the L-shaped method: master problem, scenario subproblems, cuts
    instances.py        the farmer's problem and the server-location instance generator
    compare.py          solves an instance both ways and reports the differences
examples/
    farmer.py           farmer's problem under the three objectives
    sslp_small.py       one generated instance: iteration log and a sweep over rho
tests/
    cases.py                 instances and risk settings shared by the tests
    test_farmer.py           textbook optimum; decomposition against extensive form
    test_sslp.py             decomposition against extensive form on generated instances
    test_cvar_by_sorting.py  objective recomputed from the definition of CVaR
    test_sizes.py            every instance fits the size-limited Gurobi license
```

## Example

```python
from cvar_lshaped import Risk, compare, generate_sslp, print_comparison

problem = generate_sslp(num_servers=3, num_clients=10, num_scenarios=15, seed=1)
for rho in (1.0, 0.5, 0.0):
    result = compare(problem, Risk("cvar", rho=rho, alpha=0.8))
    print_comparison(f"rho = {rho}", result)
```

Output:

```
rho = 1.0
  extensive form: objective -58.3381   x = [1. 0. 1.]
  L-shaped:       objective -58.3381   x = [1. 0. 1.]   (6 iterations)
  objective difference 1.42e-14, largest difference in x 0.00e+00
rho = 0.5
  extensive form: objective -36.0751   x = [0. 0. 1.]
  L-shaped:       objective -36.0751   x = [0. 0. 1.]   (18 iterations)
  objective difference 3.55e-14, largest difference in x 0.00e+00
rho = 0.0
  extensive form: objective -21.6437   x = [0. 0. 1.]
  L-shaped:       objective -21.6437   x = [0. 0. 1.]   (18 iterations)
  objective difference 0.00e+00, largest difference in x 0.00e+00
```

Objectives are costs, so negative means profit. With more weight on the tail, the solution opens one server instead of two.

## How the method works

The master problem chooses $x$, $\eta$ and a variable $\theta$ that under-estimates the expected scenario cost:

```math
\min\ c^\top x + (1-\rho)\,\eta + \theta \quad \text{s.t.}\quad x \in X,\quad \theta \ge a_k + \beta_k^\top x + \gamma_k\,\eta \ \text{ for each cut } k.
```

For a trial point $(\hat x, \hat\eta)$, each scenario solves a linear program

```math
\phi_s(\hat x, \hat\eta) = \min\ \rho\, q_s^\top y + \frac{1-\rho}{1-\alpha}\, z \quad \text{s.t.}\quad W_s y \ge h_s - T_s \hat x,\quad z - q_s^\top y \ge -\hat\eta,\quad 0 \le y \le u_s,\ z \ge 0,
```

with duals $\pi_s$ on the first constraint block and $\mu_s$ on the second. Since $x$ and $\eta$ appear only on the right-hand sides, these duals stay feasible for the dual problem at any other $(x, \eta)$, and weak duality gives a lower bound on $\phi_s$ that is exact at the trial point. Averaging over scenarios gives the cut

```math
\beta = -\sum_s p_s\, T_s^\top \pi_s, \qquad \gamma = -\sum_s p_s\, \mu_s, \qquad a = \sum_s p_s\, \phi_s(\hat x, \hat\eta) - \beta^\top \hat x - \gamma\, \hat\eta.
```

The master value is a lower bound, the true objective of each trial point is an upper bound, and the loop stops when the two are within a relative tolerance.

One implementation detail: with only a few cuts the master is unbounded in $\eta$, so $\eta$ is kept in $[-M, M]$, where $M$ bounds the size of the second-stage cost. Each instance supplies $M$ and the comments in `instances.py` say where it comes from. This does not cut off the optimum, because an optimal $\eta$ lies between the smallest and largest scenario cost.

## References

- R. M. Van Slyke and R. Wets (1969). L-shaped linear programs with applications to optimal control and stochastic programming. *SIAM Journal on Applied Mathematics* 17(4), 638-663.
- R. T. Rockafellar and S. Uryasev (2000). Optimization of conditional value-at-risk. *Journal of Risk* 2(3), 21-41.
- N. Noyan (2012). Risk-averse two-stage stochastic programming with an application to disaster management. *Computers & Operations Research* 39(3), 541-559. Gives single-cut and multicut Benders algorithms for the mean-CVaR two-stage model with a linear second stage.
- J. R. Birge and F. Louveaux (2011). *Introduction to Stochastic Programming*, 2nd edition, Springer. Source of the farmer's problem.
- L. Ntaimo and S. Sen (2005). The million-variable "march" for stochastic combinatorial optimization. *Journal of Global Optimization* 32(3), 385-400. Source of the server location problem.
