# Employment objectives across four synthetic labor markets

**v0.4 • 16 December 2026 • AI-assisted research draft**

[Four-page report](report.pdf) · [Plan committed before training](https://github.com/bauyrzhan-turganaliyev/urban-economy-dqn/commit/f79e1c9cca4fcc95e4284c997b3cd84a623d5624) · [Source register](sources.md) · [Earlier literature review](../../research/review.pdf)

The main test asks whether a planner trained on three simulated labor markets increases employment while reducing the probability of continuous work when deployed in a fourth. The evidence is inconclusive. The model also fails a separate check against transitions into employment. Do not use these estimates to rank countries or evaluate actual subsidy programs.

![Intervals on employment and continuity](transfer.png)

## Primary results

Differences are all-jobs reward minus permanent-only reward in percentage points. The country identifies the calibration excluded from that fold's training.

| Held out | Mean employment, months 1–36 | Continuity, months 37–48 |
|---|---:|---:|
| Italy | +0.031 | −0.003 |
| Germany | −0.00001 | −0.003 |
| France | −0.009 | −0.013 |
| United States | +0.075 | −0.008 |
| **Four-market average** | **+0.0243** | **−0.0066** |
| 95% paired interval | [−0.0169, +0.0659] | [−0.0148, +0.0016] |

Neither pooled interval excludes zero. The primary criterion required both directions to be resolved. There is no evidence here of strategic metric manipulation. The US employment interval alone excludes zero, but individual folds are descriptive and have no multiplicity correction.

Requesting both programs each month gives 95.804% average employment and 93.436% continuity, compared with 95.312% and 93.392% for the all-jobs learner. The rule spends 1.877 normalized units versus 1.047. Even uniform random requests average 95.379% and 93.411% at 1.064 units. Neither learner has demonstrated an optimization advantage. No claim is made about cost effectiveness.

## Stock calibration and the failed flow check

For 2024 we match unemployment u and the long-term share L of the unemployed. Assume a closed stationary labor force, homogeneous monthly unemployment exits j and a constant inflow of new spells. The share of unemployment spells in progress that are at least 12 months old is then (1−j)^12. Under these assumptions only, j = 1−L^(1/12). The model sends every unemployment exit into a job. Real exits also include inactivity.

| Market | u, % of labor force | L, % of unemployed | Implied j per month | Implied job loss per month |
|---|---:|---:|---:|---:|
| Italy | 6.5% | 50.3% | 5.57% | 0.39% |
| Germany | 3.4% | 27.2% | 10.28% | 0.36% |
| France | 7.5% | 23.0% | 11.53% | 0.93% |
| United States | 4.0% | 12.2% | 16.08% | 0.67% |

For E = 1−u and H = uj, the temporary share f is set to .11 in the common comparison. Let z be expiry episodes relative to total hires, and c the probability of conversion given expiry. Expiry x = zH/(fE) competes with ordinary separation d = H[1−z(1−c)]/E. The fraction m = f[1−z(1−c)] + z of hires enters temporary work. The baseline transition matrix has rows and columns U, P, T (unemployed, permanent, temporary):

| From | To U | To P | To T |
|---|---:|---:|---:|
| U | 1−j | j(1−m) | jm |
| P | d | 1−d | 0 |
| T | d+x(1−c) | xc | 1−d−x |

The vector (u,E(1−f),Ef) is stationary at neutral demand with no interventions. This fit is an accounting identity. The two statistics cannot identify x, c, training productivity or subsidy effectiveness. All 12 combinations of z = 0, .25, .50, .75 and c = 0, .50, 1 are retained with equal weight. At z = 0 the three values of c produce the same transition law, so this control receives one quarter of total weight.

![Employment status one year after initial unemployment](flows.png)

We compared the U-to-employed entries of the 12th matrix power with the separate Eurostat annual flow chart. In Italy the model gives 44.7–48.7%, versus approximately 17% in the chart. The German and French ranges are also too high. The US has no comparable Eurostat row. These observations were known at design time and excluded from fitting. They are an external diagnostic, not a blinded test.

**Post-hoc check.** Dividing the employment flow by one minus the out-of-labor-force flow gives about 33%, 61% and 53% for Italy, Germany and France. All remain below the simulated ranges even with a ±2 point chart-reading stress. This adjustment does not model participation. It changes the denominator, and it cannot recover outcomes for those who left. The vintage and definitions are documented in [sources.md](sources.md). A subsequent validation needs fresh observations.

## Learning and identification

- Each fold has 24 matched pairs with independent seed streams across folds. Each of 192 policies receives 2,400 episodes of 36 monthly steps, for 460,800 training episodes total. The two objectives share training regimes, demand and exploration draws. A fold never trains on its excluded country. Other folds share country types, so intervals apply to training randomness conditional on this design.
- The state comprises unemployment, temporary share, skill, budget, demand and a 12-month horizon bin. No identifier, calibrated hazards or future shocks are given to the agent. The learner is tabular Q-learning with learning rate .12, discount .97, linearly decaying exploration floored at .08 and greedy evaluation. A constant of one is subtracted from either per-step reward. Earlier neural checkpoints were trained with different clocks and transitions and were not used.
- Demand follows a clipped AR(1) with persistence .85, mean .5 and innovation scale .09. Baseline hires use the starting unemployment pool times j times (.5 + demand). Permanent hires multiply that quantity by (1−m) plus .8 times skill above .35. Temporary hires multiply it by m plus .24 when subsidized. Training increases skill by .045 times remaining headroom, with mean reversion .025. Programs cost .024 and .035. Remaining cash receives .036 times simulated output. These are synthetic choices. A negative-control run switches off benefits but retains costs.
- The population employed at month 36 is tagged separately for each policy. To compute uninterrupted employment through month 48, iterate the employed block of the kernel without re-entry. Conversion keeps a job in the cohort. The renewal diagnostic restores half of otherwise separating expiries to temporary status at no cost. This differs from v0.3's budget-constrained mechanism. Holding the regime fixed, the result depends on the temporary share. Its size must not be interpreted as intent.
- Each fold uses the same 64 fresh demand histories per regime. Paired bootstrap intervals use 10,000 draws over training pairs within fold. They condition on these histories, fixed model inputs and selected countries. All 12 regime results and all shock specifications remain available.

## Sensitivity

| Frozen-policy case | Employment difference (pp) | Continuity difference (pp) |
|---|---:|---:|
| Common temporary share | +0.0243 | −0.0066 |
| National proxies | +0.0016 | −0.0011 |
| Proxies −1 pp | +0.0092 | −0.0012 |
| Proxies +1 pp | −0.0017 | −0.0014 |
| 2025 duration share, 2024 unemployment | +0.0242 | −0.0065 |
| Half program benefit | −0.0135 | −0.0018 |
| No program benefit | 0 | 0 |

All intervals in this pooled table include zero. US contingency in 2023 differs from EU temporary work in 2024. The proxy cells deliberately test that uncertainty. The duration perturbation uses a later snapshot and does not replace missing US unemployment data.

## Reproduce

Use Python 3.12 with the versions in [requirements.txt](requirements.txt). From this directory:

    python -m pip install -r requirements.txt
    sh reproduce.sh

To reuse checkpoints, skip training and run evaluate.py, flow_check.py, verify.py and figures.py in order. The PDF is a manually written synthesis. To rebuild after checking its numbers against the CSVs, use pdflatex twice on report.tex. Repeating training and evaluation in the original environment gave byte-identical CSVs.

| File | Contents |
|---|---|
| [targets.csv](targets.csv), [inactivity.csv](inactivity.csv) | Frozen country inputs and approximate chart readings, percentages |
| [calibration.csv](calibration.csv) | Stock and flow fractions by cell, except job_at_12_pct in percent |
| [diagnostics.csv](diagnostics.csv), [flow_check.csv](flow_check.csv) | External check and post-hoc adjustment |
| fit_XX.npz | Q tables in alternating reward order, training country indices and excluded index |
| [outcomes.npz](outcomes.npz) | raw array with axes case, held-out market, policy, regime, metric. See economy.py and evaluate.py for order. The 48 learned rows precede five rules. Each row averages 64 paths. |
| [policies.csv](policies.csv), [regimes.csv](regimes.csv) | Means by policy and regime. Shares in percent, renewal_gain in points and cost cumulative in synthetic units. |
| [pairs.csv](pairs.csv), [paired.csv](paired.csv) | Paired differences by seed and means with 95% intervals |
| [verify.py](verify.py) | Checks transition probabilities, equilibrium, duration, competing risks, no re-entry, held-out folds, negative controls and primary means |
