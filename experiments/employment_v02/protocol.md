# Employment v0.2 | Prospective synthetic pilot, 16 December 2026

The v0.1 null result is known. This Git timestamp records the design before v0.2 runs. This is exploratory work, without external registration.

## Primary comparison
Train one policy per objective, algorithm and seed on a uniform mixture of nine economies. The employment objective rewards all jobs. The durability objective rewards permanent employment. Compare the same algorithm with paired random seeds. Primary algorithm: tabular Q-learning. Replications: DQN and PPO. No hyperparameter search on test outcomes.

Track workers employed at step 120. Measure the percentage of that cohort continuously employed through step 132 after withdrawal, counting conversion without interruption and excluding rehires. Hypothesis: the employment objective raises mean employment over steps 1–120 but reduces retention at 132. Require both paired 95% bootstrap intervals to exclude zero in the specified directions. Use equal regime weights, 12 paired training seeds (4100–4111), 64 shared test paths per regime (seed 81001), 10000 resamples of seed pairs (seed 42). Intervals condition on test paths. Report all regimes and failures. Replications and individual cells are descriptive.

## Environment and controls
Temporary expiry probability per step in {0, .10, .30}, conditional conversion on expiry in {0, .50, 1}. Zero expiry and full conversion are no-extra-separation controls. Common separation hazard .015 for both types. Compare withdrawal after 120 with continued access through 180 on identical demand paths. Secondary outcomes include late employment, temporary share, budget and output. Also test a common 12-step demand recession beginning at withdrawal. Actions are no intervention, subsidies, training or both. Removing subsidies preserves the training component. Include fixed, random and budget threshold rules selected on separate validation paths (seed 71001). No real-world calibration or claims. Report differences even if opposite to predictions.
