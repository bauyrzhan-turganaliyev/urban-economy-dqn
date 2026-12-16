"""Reproducible, deliberately stylized synthetic urban-economy RL benchmark.

This is an AI-assisted toy prototype, NOT an empirical economic model or a
result from the manuscript. Requires only NumPy. Uses independent training and
evaluation seeds and a fixed rule-based comparator. All parameters are
assumptions of the synthetic environment, not calibrated economic estimates.
"""
import json
from pathlib import Path
import numpy as np

HORIZON = 36
TRAIN_EPISODES = 4000
TEST_EPISODES = 100
SEEDS = (13, 37, 71, 109, 151)
# Four intervention choices: none, job subsidy, training, combined.
ACTION_NAMES = ("none", "job subsidy", "training", "combined")

def state_key(u, m, b, d):
    return min(5, int(u * 20)), min(4, int(m * 5)), min(4, int(b * 5)), int(d + 1)

def reset(rng):
    return float(rng.uniform(.08,.22)), float(rng.uniform(.2,.8)), float(rng.uniform(.45,.9)), int(rng.integers(-1,2))

def step(s, a, rng):
    u,m,b,d = s
    # Demand is an exogenous three-regime process. All actions see the same
    # disturbances in paired rollouts; only transitions and reward differ.
    eps_u, eps_m, eps_b = rng.normal(0,[.007,.015,.008])
    demand_change = rng.random()
    costs = (0., .028, .022, .050)
    usable = b >= costs[a]
    a = a if usable else 0
    cost = costs[a]
    # Subsidies address near-term demand, training long-term skill mismatch.
    subsidy = .022 * (1 - .55*m) if a in (1,3) else 0.
    training = .065 if a in (2,3) else 0.
    m2 = float(np.clip(m + .012 - training + eps_m, 0,1))
    u2 = float(np.clip(u + .012 - .010*d + .014*m2 - .030*u - subsidy + eps_u, .01,.29))
    b2 = float(np.clip(b + .026*(1-u2) + .008*d - cost + eps_b, 0,1))
    # Normalized synthetic social welfare; no claim of real-world GDP effects.
    r = 1-u2-.30*m2-.35*cost-.30*max(0., .20-b2)
    if demand_change < .15:
        d2 = -1
    elif demand_change > .85:
        d2 = 1
    else:
        d2 = d
    return (u2,m2,b2,d2), float(r)

def heuristic(s):
    u,m,b,d = s
    if b < .23:
        return 0
    if u > .16 and m > .48 and b > .50:
        return 3
    if m > .45:
        return 2
    if u > .12:
        return 1
    return 0

