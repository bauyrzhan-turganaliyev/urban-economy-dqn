"""Counterfactual evaluation on the immutable v0.2 policies. Run as a script."""
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "employment_v02"
sys.path.insert(0, str(OLD))
import model as old

PATHS = 64
R = 9 * PATHS
START = 120
WINDOW = 12
FOLLOW = 60
PRICE = .035 / .24
RULES = ["none", "subsidy", "training", "both", "random"]
ALGS = ["rules", "Q", "DQN", "PPO"]
OPTIONS = [(0., 1.)] + [(r, p) for r in (.5, 1.) for p in (.5, 1., 2.)]
METRICS = ["temp_at_120", "continuity", "conversions", "employment", "renew_cost",
           "total_cost", "uncapped_continuity", "cohort_size"]


def renewal_step(state, cohort, actions, shocks, cut, stress, coverage, price):
    """Update workforce plus tagged incumbent subpopulation without re-entry."""
    p, t, h, cash, d, e, c = state.T
    cp, ct = cohort
    # Conditional on common survival, a job either continues, converts or expires.
    at_risk = .985 * ct * e * (1 - c)
    converted = .985 * ct * e * c
    cp, ct = old.survive(cp, ct, e, c)
    p, t = old.survive(p, t, e, c)
    train = (actions >= 2) & (cash >= .024)
    cash = cash - .024 * train
    extended = np.minimum(coverage * at_risk, cash / price)
    spent = np.minimum(cash, price * extended)
    cash = cash - spent
    t = t + extended
    ct = ct + extended
    sub = (actions % 2 == 1) & (cash >= .035) & (not cut)
    d = np.clip(.85 * d + .075 + .09 * shocks, 0, 1)
    h = .975 * h + .045 * train * (1 - h)
    demand = np.maximum(0, d - .35 * stress)
    p = p + (1 - p - t) * (.012 + .14 * h) * (.45 + demand)
    t = t + (1 - p - t) * .24 * sub
    output = (p + t) * (.70 + .6 * h) * (.6 + .8 * demand)
    cash = np.clip(cash - .035 * sub + .036 * output, 0, 1)
    y = np.stack([p, t, h, cash, d, e, c], axis=1)
    assert np.all(cp <= p + 1e-12) and np.all(ct <= t + 1e-12)
    assert np.all(p + t <= 1 + 1e-12) and np.all(y >= 0)
    return y, (cp, ct), converted, spent, spent + .024 * train + .035 * sub


def ceiling(f, e, c, r):
    # A temporary incumbent stays temporary with conditional probability q.
    q = 1 - e + r * e * (1 - c)
    tmp = q ** WINDOW
    perm = e * c * sum(q ** i for i in range(WINDOW))
    return .985 ** WINDOW * (1 - f + f * (tmp + perm))


def controller(kind, random_actions):
    if kind == "rules":
        fixed = np.repeat(np.arange(4), R)
        def rule(s, t):
            return np.concatenate([fixed, random_actions[t]])
        return 5, rule
    with np.load(OLD / (kind + ".npz")) as f:
        weights = list(f.values())
    def agent(s, t):
        if kind == "Q":
            scores = weights[0][np.arange(24)[:, None], old.bins(s).reshape(24, R)]
        else:
            scores = old.forward(weights, s.reshape(24, R, 7))[0][:, :, :4]
        return scores.argmax(-1).ravel()
    return 24, agent


def run(kind, seed=91003):
    rng = np.random.default_rng(seed)
    noise = rng.normal(size=(START + FOLLOW, R))
    random_actions = rng.integers(4, size=(START + FOLLOW, R))
    n, policy = controller(kind, random_actions)
    initial = old.initial(np.tile(np.repeat(np.arange(9), PATHS), n))
    for j in range(START):
        initial, _ = old.step(initial, policy(initial, j), np.tile(noise[j], n))
    p, t, _, _, _, e, c = initial.T
    total = p + t
    f = t / total
    null = .985 ** WINDOW * (1 - f * (1 - c) * (1 - (1 - e) ** WINDOW))
    out = np.empty((n, 9, 2, 2, len(OPTIONS), len(METRICS)))
    for stress in (0, 1):
        for hiring in (0, 1):
            cut = not hiring
            for oi, (r, mult) in enumerate(OPTIONS):
                y = initial.copy()
                cohort = p.copy(), t.copy()
                cost = spent = conversions = employment = 0.
                for j in range(FOLLOW):
                    a = policy(y, START + j)
                    z = np.tile(noise[START + j], n)
                    if j < WINDOW:
                        y, cohort, flow, fee, all_cost = renewal_step(
                            y, cohort, a, z, cut, stress, r, mult * PRICE)
                        conversions = conversions + flow
                        spent = spent + fee
                        cost = cost + all_cost
                    else:
                        train = (a >= 2) & (y[:, 3] >= .024)
                        hire = (a % 2 == 1) & (y[:, 3] - .024 * train >= .035) & hiring
                        cost = cost + .024 * train + .035 * hire
                        y, _ = old.step(y, a, z, cut)
                    employment = employment + y[:, 0] + y[:, 1]
                survival = sum(cohort) / total
                bound = ceiling(f, e, c, r)
                assert np.all(survival >= null - 1e-12)
                assert np.all(survival <= bound + 1e-12)
                if r == 0:
                    np.testing.assert_allclose(survival, null, atol=1e-12, rtol=0)
                data = [100*f, 100*survival, 100*conversions/total, 100*employment/FOLLOW,
                        spent, cost, 100*bound, 100*total]
                out[:, :, stress, hiring, oi] = np.stack(data, 1).reshape(n, 9, PATHS, -1).mean(2)
    assert np.isfinite(out).all()
    # With no exposed jobs, every option must yield exactly the same aggregate outcomes.
    controls = out[:, [0, 1, 2, 5, 8]]
    np.testing.assert_allclose(controls, np.broadcast_to(controls[..., :1, :],controls.shape),
                               atol=1e-10, rtol=0)
    return out


if __name__ == "__main__":
    kind = sys.argv[1]
    assert kind in ALGS
    np.savez_compressed(HERE / (kind + "_outcomes.npz"), outcomes=run(kind))
