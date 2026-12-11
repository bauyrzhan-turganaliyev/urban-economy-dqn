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

def train(seed):
    rng = np.random.default_rng(seed)
    q = np.zeros((6,5,5,3,4),dtype=np.float64)
    for i in range(TRAIN_EPISODES):
        s = reset(rng)
        epsilon = max(.08,.75*(1-i/TRAIN_EPISODES))
        for t in range(HORIZON):
            k = state_key(*s)
            a = int(rng.integers(4)) if rng.random() < epsilon else int(np.argmax(q[k]))
            ns,r = step(s,a,rng)
            q[k][a] += .11*(r + (.97*np.max(q[state_key(*ns)]) if t+1 < HORIZON else 0) - q[k][a])
            s = ns
    return q

def evaluate(seed, policy):
    rng = np.random.default_rng(seed)
    rewards, unemployment, cost = [], [], []
    for _ in range(TEST_EPISODES):
        s = reset(rng)
        rs, us = [], []
        for _ in range(HORIZON):
            s,r = step(s,policy(s),rng)
            rs.append(r); us.append(s[0])
        rewards.append(sum(rs)); unemployment.append(np.mean(us))
    return np.array(rewards),np.array(unemployment)

def main():
    rows=[]; all_r=[]; all_b=[]; all_u=[]; all_bu=[]
    for seed in SEEDS:
        q = train(seed)
        es = 100000 + seed
        r,u = evaluate(es, lambda s: int(np.argmax(q[state_key(*s)])))
        b,bu = evaluate(es,heuristic)
        rows.append({"training_seed":seed,"evaluation_seed":es,"mean_reward_rl":float(r.mean()),"mean_reward_baseline":float(b.mean()),"mean_unemployment_rl":float(u.mean()),"mean_unemployment_baseline":float(bu.mean())})
        all_r.extend(r);all_b.extend(b);all_u.extend(u);all_bu.extend(bu)
    r,b,u,bu=map(np.asarray,(all_r,all_b,all_u,all_bu))
    result={"scope":"AI-assisted synthetic toy benchmark; no real-world or manuscript claims","training_episodes_per_seed":TRAIN_EPISODES,"test_episodes_per_seed":TEST_EPISODES,"independent_seeds":len(SEEDS),"episode_steps":HORIZON,"mean_cumulative_reward_rl":float(r.mean()),"mean_cumulative_reward_rule_based":float(b.mean()),"relative_reward_change_percent":float(100*(r.mean()/b.mean()-1)),"mean_unemployment_rl":float(u.mean()),"mean_unemployment_rule_based":float(bu.mean()),"paired_comparison_by_seed":rows}
    out=Path(__file__).parent / "results"
    out.mkdir(exist_ok=True)
    (out / "urban_economy_rl_results.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))
if __name__ == "__main__":
    main()
