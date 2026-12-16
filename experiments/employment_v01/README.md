# Does an employment-only reward make policy more vulnerable to subsidy withdrawal?
Exploratory research note • 16 December 2026 • synthetic data • AI-assisted • unpublished

## Findings
The proposed reversal did not occur. With both interventions available, the employment-only learner had slightly lower average unemployment. After withdrawal it still had slightly lower unemployment. Neither contrast was resolved across training seeds. This is not an equivalence test.

|Policy|Steps 1–120|121–180 withdrawn|121–180 continued|Withdrawal cost (pp)|
|---|---:|---:|---:|---:|
|Employment Q|10.60%|23.03%|11.84%|11.19|
|Composite Q|10.76%|23.05%|12.03%|11.02|
|No intervention|28.21%|28.97%|28.97%|0|
|Request subsidy|23.65%|28.95%|28.26%|0.69|
|Request training|24.99%|26.09%|26.09%|0|
|Request both|9.76%|23.04%|13.22%|9.82|
|Uniform random|12.08%|22.82%|11.13%|11.69|
|Original heuristic|18.52%|27.53%|20.33%|7.20|

![Paired paths](paths.png)

Employment minus composite, percentage points, paired 95% percentile bootstrap intervals (10,000 resamples of 20 seed pairs, conditional on the same 100 test scenarios)

- Before withdrawal −0.163 [−1.042, 0.780]
- After withdrawal −0.024 [−0.378, 0.330]
- Difference in withdrawal costs +0.171 [−1.046, 1.396]

Costs use unrounded values. Fixed policies are descriptive controls. A small withdrawal cost can reflect poor outcomes even with subsidies. Neither learned policy outperformed requesting both actions on pre-withdrawal employment. No claim of optimality or real-world policy relevance follows.

## Design
The scalar reference in base.py comes from the Urban Economy DQN archive. This extension uses tabular Q-learning, not the previous neural network. State bins cover unemployment, skill mismatch, budget and demand. Subsidies reduce unemployment directly. Training reduces mismatch, which also improves subsidy effectiveness. An unaffordable request becomes no intervention. After withdrawal requests for both become training and requests for subsidy alone become no intervention. Frozen policies still observe the changed state.

Employment reward is 1 minus unemployment. Composite reward additionally subtracts 0.30 times mismatch, 0.35 times cost and 0.30 times the budget shortfall below 0.20. Both share employment as a major term. The training discount is 0.97, learning rate 0.09 and exploration decays linearly to a 4% floor. Each agent trains for 1,200 episodes of 120 steps. Training seeds 3100–3119 share exogenous noise within pairs. Test RNG seed 55001 supplies the same 100 paths to every policy. A step has no calibrated calendar duration.

## Limitations and next test
The model tracks neither job duration nor individual workers. Its 29% unemployment ceiling can mask differences. Withdrawal mechanically removes a direct benefit. Comparing withdrawal with continued access isolates the modeled effect of policy removal but cannot demonstrate intentional exploitation. Skill mismatch and budget are model choices, not validated welfare measures. Training does not include withdrawal and time is absent from state.

For a separate study, track temporary and permanent jobs explicitly. Vary conversion and expiry rates independently, including a no-difference control. Freeze a primary outcome (share still employed 12 steps after subsidy expiry), parameter grid and new test seeds before training. Report all regimes including negative results. Compare with tuned budget thresholds and a planning baseline before adding neural agents.

## Reproduce
From this folder run

    python -m pip install -r requirements.txt
    python verify.py
    python run.py

The verification compares 1,000 vectorized transitions to the original scalar implementation. The experiment checks identical prefixes and unaffected no-subsidy controls. It overwrites results.csv and paths.png. The included q.npy holds the original 40 tables, alternating employment and composite per seed. Run the following to evaluate without training.

    python -c "from run import *; report(np.load('q.npy'))"

CSV scores and budgets are per-step averages before withdrawal. The independent experimental units for the intervals are training seed pairs, not individual time steps.

## Related reading
- [Heckman, Heinrich and Smith, The Performance of Performance Standards](https://www.nber.org/papers/w9002) on short-run measures and longer-run outcomes.
- [Defining and Characterizing Reward Hacking](https://arxiv.org/abs/2209.13085) on ranking policies under different rewards.
- [Debugging Tools for Reward Misalignment](https://arxiv.org/abs/2612.11961) on finding discordant comparisons.
