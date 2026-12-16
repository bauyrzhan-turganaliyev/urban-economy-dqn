# Does an incumbent renewal option change job continuity?

**Synthetic experiment v0.3 • 16 December 2026 • exploratory, AI-assisted**

[Prospective plan](protocol.md) · [Literature review](../../research/review.pdf) · [Branch averages](cells.csv) · [Paired contrasts](paired.csv)

The [design commit](https://github.com/bauyrzhan-turganaliyev/urban-economy-dqn/commit/3c81f706c5180e04cd7fedb142a9f60d374342c3) preceded the v0.3 runs. We evaluated 72 frozen policies from v0.2 on new demand paths. No new training or tuning took place. Each policy created its own population of employed workers at step 120. Within that policy we copied the same population into every branch.

## Primary finding

**The prespecified test was inconclusive.** Giving temporary workers access to renewal increased the fraction continuously employed through step 132 by 0.568 percentage points for Q-learning trained on all jobs and 0.494 points for Q-learning trained on permanent jobs. The difference was +0.07374 points. The 95% interval [−0.00109, +0.15223] included zero. Eight of the 12 paired training contrasts were positive. This test does not establish equivalence either.

![Paired estimates and individual Q-learning seed differences](continuity.png)

| Training method | Gain under all-jobs reward (pp) | Gain under permanent-jobs reward (pp) | Difference (pp) | 95% paired interval (pp) |
|---|---:|---:|---:|---:|
| Q-learning, primary | 0.568 | 0.494 | 0.074 | [−0.001, 0.152] |
| DQN, secondary | 0.915 | <0.001 | 0.915 | [0.627, 1.214] |
| PPO, secondary | 0.780 | 0.128 | 0.652 | [0.252, 1.084] |

All rows use ordinary demand, no new-hire subsidy, benchmark price and 50% potential coverage versus zero. The larger secondary contrasts do not replace the primary test. In the DQN permanent-reward arm only 0.50% of the starting jobs were temporary on average, compared with 27.55% in the all-jobs arm. The two arms have very different exposure. Five PPO pairs produced a zero contrast.

## Three different outcomes

| Q-learning, per reward | Continuous at 132, % | Converted during 121–132, per 100 incumbents | Mean employment 121–180, % |
|---|---:|---:|---:|
| All jobs, no renewal | 81.619 | 1.312 | 85.060 |
| All jobs, 50% option | 82.186 | 1.403 | 85.121 |
| Permanent, no renewal | 82.023 | 1.292 | 85.239 |
| Permanent, 50% option | 82.517 | 1.384 | 85.285 |

Values rounded independently. Conversion counts each successful move from a tagged temporary job to permanent status. Renewing a job leaves it temporary. Continuity excludes anyone subsequently rehired. Total employment includes new and returning workers. The stronger gain for the first policy does not imply a higher final level. The simple request-both rule achieved 87.968% mean subsequent employment with the option, above either Q policy. That comparison ignores spending differences.

## Why the analytic check matters

For coverage r, expiry e and conversion c, an incumbent temporary job surviving common separations stays temporary with probability q = 1 − e + r e (1 − c) when the budget does not limit renewal. It converts with probability ec. With initial temporary share f, the exact upper bound at horizon k is

    R(k) = 0.985^k × [1 − f + f × (q^k + ec × sum(q^i, i=0,…,k−1))].

The formula includes repeated eligibility. Conversion is absorbing up to normal job loss. Setting r to zero recovers v0.2. The code checks this ceiling path by path. Across the Q-learning grid the simulated retention rates matched the uncapped calculation to numerical precision. **The primary contrast is therefore completely reconstructible from the initial temporary shares within regimes.** The budget did constrain some secondary scenarios. The contrast is a diagnostic of exposure to contract rules. It does not show strategic reward exploitation.

The five regimes with no expiry or full conversion must have zero renewal effect. All passed. In the other four regimes the Q differences in gains were +0.281, +0.034, +0.370 and −0.021 points in ascending order of (expiry, conversion). The protocol assigned each of the nine regimes equal weight. These weights are assumptions, not estimated population frequencies.

## Intervention and generalization limits

At step 121 the simulation offers a new 12-step renewal program. It does not revoke a real pre-existing entitlement. Existing v0.2 jobs were never subsidized for renewal during training. All tagged temporary workers at non-converting expiry may be renewed. Their job history is not used to determine eligibility. Ordinary separation remains in force. Training has budget priority, then renewal, then new-hire spending. Cash limits renewal to available funds. Renewals end after step 132. The demand shock affects hiring and revenue, not contract hazards directly.

Same-policy differences answer a controlled question within the specified simulator. Different training rewards produce different starting cohorts. These are aggregate masses, with no inference about the same individual under two training policies. The price and all hazards are synthetic. Five control regimes, a fixed prehistory generator and lack of endogenous worker choice limit transportability. The confidence intervals condition on the chosen evaluation paths. We used percentile bootstrap intervals on 12 training pairs and made no multiplicity correction for descriptive analyses.

## Reproduce

From this directory, with the adjacent employment_v02 directory present, use Python 3.12 and the pinned v0.2 dependencies.

    python -m pip install -r ../employment_v02/requirements.txt
    export OPENBLAS_NUM_THREADS=1
    for kind in rules Q DQN PPO
    do
        python experiment.py "$kind"
    done
    python verify.py
    python summarize.py
    python figure.py

The four outcome archives allow skipping the simulation loop. Repeating the simulation and analysis regenerated byte-identical CSV files in the original environment. Checks cover zero-coverage equivalence to the prior transition, cash exhaustion, full conversion, tagged-worker accounting, the no-effect controls, and an independent two-state matrix calculation.

## Data dictionary

- Each *_outcomes.npz contains an outcomes tensor with axes policy, regime, recession, new-hire availability, renewal option, metric. Data are means over 64 demand paths per regime. There are 12 training pairs, seeds 4100–4111, all-jobs first then permanent within each pair. The rule order is none, subsidy, training, both, random. The validation threshold of zero duplicates both.
- Regimes are the Cartesian product of expiry (0, .1, .3) and conversion (0, .5, 1), conversion varying fastest. Each switch is off then on. Renewal options start with no support at benchmark price, then coverage .5 and 1, each at price multipliers .5, 1, 2. Field order is given by METRICS in experiment.py.
- cells.csv has 2,772 rows. Learned rows average 12 training seeds. temp_at_120 measures temporary jobs per 100 incumbents, cohort_size is initial employment per 100 labor force, continuity and uncapped_continuity are percentages of incumbents, conversions are per 100 incumbents and employment is the mean percentage of the labor force employed over 60 steps. Costs are cumulative normalized government outlays over those steps. renew_cost is included in total_cost.
- paired.csv has 84 rows. Gains use the zero-renewal branch at matched demand and hiring access. Delta is the all-jobs gain minus the permanent-jobs gain. Low and high are 95% limits for that continuity contrast. The remaining two deltas are analogous changes in overall employment and conversions. The coverage-zero rows are identity checks.
