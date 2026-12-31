"""Test instances: the farmer's problem and small server-location instances."""

import numpy as np

from .problem import Scenario, TwoStageProblem


def farmer_problem(yield_factors=(0.8, 1.0, 1.2), probabilities=None):
    """The farmer's problem of Birge and Louveaux, Introduction to Stochastic Programming.

    First stage: acres of wheat, corn and sugar beets on 500 acres of land.
    Second stage, once the yield is known: buy or sell wheat and corn to cover
    the feed requirement, and sell beets (36 per ton up to a 6000-ton quota,
    10 per ton above it).

    Costs are positive and revenues negative, so a profit shows up as a
    negative objective. With the three default scenarios the risk-neutral
    optimum is x = (170, 80, 250) with objective -108390.
    """
    plant_cost = np.array([150.0, 230.0, 260.0])    # per acre: wheat, corn, beets
    base_yield = np.array([2.5, 3.0, 20.0])         # tons per acre
    requirement = np.array([200.0, 240.0])          # tons of wheat and corn needed
    buy_price = np.array([238.0, 210.0])
    sell_price = np.array([170.0, 150.0])
    beet_price_in_quota, beet_price_above_quota, beet_quota = 36.0, 10.0, 6000.0

    if probabilities is None:
        probabilities = np.full(len(yield_factors), 1.0 / len(yield_factors))

    # y = (buy wheat, buy corn, sell wheat, sell corn, sell beets in quota, sell beets above quota)
    q = np.array([buy_price[0], buy_price[1], -sell_price[0], -sell_price[1],
                  -beet_price_in_quota, -beet_price_above_quota])
    y_ub = np.array([np.inf, np.inf, np.inf, np.inf, beet_quota, np.inf])

    # Rows, written as W y >= h - T x:
    #   wheat: buy - sell >= 200 - yield_wheat * x_wheat
    #   corn:  buy - sell >= 240 - yield_corn  * x_corn
    #   beets: -(sold in quota) - (sold above quota) >= -yield_beets * x_beets
    W = np.array([
        [1.0, 0.0, -1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, -1.0, -1.0],
    ])
    h = np.array([requirement[0], requirement[1], 0.0])

    scenarios = [
        Scenario(prob=float(p), q=q, W=W, T=np.diag(factor * base_yield), h=h, y_ub=y_ub)
        for factor, p in zip(yield_factors, probabilities)
    ]

    # Bound on the second-stage cost. It is at most the cost of buying both
    # requirements and selling nothing. It is at least minus the revenue from
    # selling everything, and revenue is below (highest price) x (highest
    # yield per acre) x (500 acres). The bound is loose on purpose.
    worst_cost = float(requirement @ buy_price)
    best_revenue = sell_price.max() * max(yield_factors) * base_yield.max() * 500.0
    loss_bound = max(worst_cost, best_revenue)

    return TwoStageProblem(
        name="farmer",
        c=plant_cost,
        A=np.ones((1, 3)),               # total land
        b=np.array([500.0]),
        x_lb=np.zeros(3),
        x_ub=np.full(3, np.inf),
        x_binary=np.zeros(3, dtype=bool),
        scenarios=scenarios,
        loss_bound=loss_bound,
    )


def generate_sslp(num_servers, num_clients, num_scenarios, seed,
                  location_cost=(10.0, 30.0), revenue=(0.0, 25.0), demand=(0.0, 25.0),
                  capacity=40.0, overflow_penalty=1000.0, client_probability=0.5):
    """Random instance with the structure of the stochastic server location problem.

    Structure after Ntaimo and Sen (2005): open servers before knowing which
    clients show up, then assign the clients that are present to open servers.
    Load above a server's capacity is allowed but pays overflow_penalty per
    unit. Two differences from the original problem:

      * the assignment variables are continuous in [0, 1] here (the original
        has binary assignments), because the cuts need a linear second stage;
      * the problem is written as cost minimisation: revenue enters with a
        minus sign, so a profitable solution has a negative objective.

    The data are drawn here from uniform ranges and a fixed seed. They are not
    the SIPLIB instances and the ranges are not taken from them.

    First stage: x_i = 1 if server i is opened.
    Second stage: y = (a_11, ..., a_1n, a_21, ..., a_mn, o_1, ..., o_m), where
    a_ij is the fraction of client j served by server i and o_i is the overflow
    at server i.
    """
    rng = np.random.default_rng(seed)
    m, n = num_servers, num_clients

    c = rng.uniform(*location_cost, size=m)
    rev = rng.uniform(*revenue, size=(m, n))       # revenue if server i serves client j
    dem = rng.uniform(*demand, size=(m, n))        # capacity used if server i serves client j
    present = rng.binomial(1, client_probability, size=(num_scenarios, n))

    q = np.concatenate([-rev.ravel(), np.full(m, overflow_penalty)])
    y_ub = np.concatenate([np.ones(m * n), np.full(m, np.inf)])

    # Capacity rows:   -sum_j dem_ij a_ij + o_i >= -capacity * x_i
    # Assignment rows: -sum_i a_ij >= -present_j
    W = np.zeros((m + n, m * n + m))
    for i in range(m):
        W[i, i * n:(i + 1) * n] = -dem[i]
        W[i, m * n + i] = 1.0
    for j in range(n):
        W[m + j, j:m * n:n] = -1.0

    # h - T x must equal -capacity * x_i on the capacity rows, so T = capacity * I there.
    T = np.zeros((m + n, m))
    T[:m, :] = capacity * np.eye(m)

    scenarios = []
    for s in range(num_scenarios):
        h = np.concatenate([np.zeros(m), -present[s].astype(float)])
        scenarios.append(Scenario(prob=1.0 / num_scenarios, q=q, W=W, T=T, h=h, y_ub=y_ub))

    # Bound on the second-stage cost. Serving nobody is always feasible and
    # costs 0, so the cost is never positive. It is at least minus the revenue
    # from serving every client at its best server.
    loss_bound = float(rev.max(axis=0).sum())

    return TwoStageProblem(
        name=f"sslp_{m}_{n}_{num_scenarios}_seed{seed}",
        c=c,
        A=np.zeros((0, m)),              # no first-stage constraints besides x binary
        b=np.zeros(0),
        x_lb=np.zeros(m),
        x_ub=np.ones(m),
        x_binary=np.ones(m, dtype=bool),
        scenarios=scenarios,
        loss_bound=loss_bound,
    )
