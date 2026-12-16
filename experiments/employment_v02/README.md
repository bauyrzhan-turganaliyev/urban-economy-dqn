# Does rewarding all jobs change who stays employed?
Synthetic employment pilot v0.2 • 16 December 2026 • AI-assisted, unpublished

[Prospective protocol](protocol.md) · [Seed-level outcomes](results.csv) · [Paired contrasts](contrasts.csv)

![Paired differences in employment and continuity](effects.png)

## Findings
The primary comparison met both directional criteria in this simulator. Relative to rewarding permanent jobs, rewarding all jobs increased Q-learning's average employment by 0.64 percentage points (95% interval 0.18 to 1.15) and reduced 12-step continuous employment among incumbent workers by 0.40 points (−0.63 to −0.16). Temporary jobs represented 22.77% versus 19.93% of employment at step 120. Post-withdrawal employment differed by −0.23 points (−0.58 to 0.11). That latter contrast is inconclusive.

|Policy|Employment 1–120 (%)|Continuity at 132 (%)|Employment 121–180 continued (%)|Withdrawn (%)|Recession + withdrawn (%)|
|---|---:|---:|---:|---:|---:|
|Q all|91.07|81.63|91.53|85.12|84.16|
|Q permanent|90.43|82.02|90.96|85.36|84.42|
|DQN all|91.46|80.57|90.39|77.42|76.74|
|DQN permanent|83.39|83.41|83.63|83.63|82.63|
|PPO all|86.48|80.77|82.50|73.07|72.21|
|PPO permanent|81.33|83.00|76.34|75.03|73.99|
|None|66.12|83.41|49.55|49.55|48.25|
|Subsidies|90.49|76.96|86.28|62.67|62.04|
|Training|85.99|83.41|87.58|87.58|86.62|
|Request both|91.89|82.18|91.89|87.95|87.11|
|Random|91.09|81.12|91.87|85.00|84.13|

The zero threshold won validation and exactly duplicates requesting both. That rule surpassed all six learned policies on pre-withdrawal employment. Its average budget at step 120 was only 0.05 on a 0–1 scale. This is a strong comparator, not evidence for a superior learning algorithm. DQN and PPO contrasts point in the same directions but their magnitudes may reflect optimization quality. No convergence or matched-compute claim.

## What the retention measure identifies
Each policy creates its own step-120 cohort. Let f be the temporary fraction of that cohort, e the expiry probability and c the conditional conversion probability. After 12 steps the continuously employed fraction is exactly

    0.985^12 × [1 − f × (1 − c) × (1 − (1 − e)^12)].

The code propagates cohort masses and checks this identity on every run. When e = 0 or c = 1, all policies retain 83.41% by construction. In other cells the slope is fixed by design. The empirical question is how much the learned policy changes f. Withdrawal affects new hiring only. It cannot change incumbent survival here. The reported retention gap therefore measures cohort composition, not a causal effect of withdrawal, and does not establish reward hacking. Late employment under continued access versus withdrawal is a separate paired comparison. No inference about actual labor markets follows.

## Design and reproduction
The workforce has unit mass. Both job types face common separation before temporary contracts expire or convert. Training builds human capital, which improves permanent hiring and output. Subsidies recruit from remaining unemployment. Training gets budget priority. Demand follows a bounded autoregressive process. The stress branch reduces effective demand by 0.35 for steps 121–132. In this version the decision inputs include expiry and conversion. There is no individual heterogeneity, wage model or empirical calibration.

Use Python 3.12 and run from this directory. The supplied checkpoints allow skipping the three training commands.

    python -m pip install -r requirements.txt
    export OPENBLAS_NUM_THREADS=1
    python verify.py
    python train.py Q
    python train.py DQN
    python train.py PPO
    python evaluate.py
    python plot.py

Each checkpoint stores 24 policies in seed order, alternating all jobs then permanent jobs. Q uses 540 episodes, DQN 144 and PPO 240, each 120 steps. Discount 0.97. DQN uses uniform replay, Huber gradients and a target network. PPO uses a shared actor and critic, clipped ratios and generalized advantage estimates. Evaluation uses greedy actions, including PPO. Neural models have one tanh layer of 24 units. Tests cover accounting bounds, action removal, analytic controls, threshold equivalence and network derivatives.

Each results row averages 64 paths per regime. Employment and retention are percentages. Budget and temporary share are taken at 120, output is averaged over 1–120. Regime index = 3 × expiry index + conversion index, ordered as in the protocol. Contrast intervals resample paired seeds only, not paths or parameters. Re-evaluation from checkpoints reproduced both CSV files byte for byte.

## Next discriminating test
Keep the same step-120 cohort and random shocks across branches. Independently vary whether withdrawal affects renewal of existing contracts, including the current zero-effect control. Compare actual renewal losses with the analytic composition prediction. Preserve all regimes and validate simple planning policies before making claims about algorithmic failure.
