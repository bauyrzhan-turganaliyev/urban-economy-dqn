# Synthetic Urban Economy — DQN from Scratch in NumPy

An AI-assisted educational reinforcement learning prototype exploring how an agent can learn intervention policies in a stylized urban economy. The neural network, backpropagation, Adam optimizer and replay buffer are implemented in NumPy without a deep-learning framework.

## Results

| Method | Mean held-out cumulative reward | SD across 5 seed means |
|---|---:|---:|
| Fixed rule-based heuristic | 24.85 | 0.23 |
| NumPy DQN | 29.98 | 1.15 |

The DQN attained **20.64% higher mean cumulative reward** than this particular heuristic. Each policy was evaluated on 500 held-out episodes (100 per seed). This is a reward defined by the toy environment, not measured economic welfare or GDP. The figure is not a significance test.

![Held-out policy evaluation](results/plots/evaluation.png)

![DQN training curve](results/plots/learning_curve.png)

Training curves summarize exploration-policy episode returns using a 50-episode rolling average; the shaded region is one sample standard deviation across independent training seeds. Evaluation uses greedy policies.

## Environment

The state has four variables: unemployment, skill mismatch, fiscal reserve and demand regime. Interventions are no action, job subsidy, training, or both. The episode lasts 36 steps. Stochastic demand and transition noise affect each rollout.

The reward is synthetic welfare: one minus unemployment, skill mismatch, intervention costs and a penalty for low reserves. All model parameters are illustrative rather than calibrated to observed economic data.

## Learning algorithm

- DQN: 4–32–32–4 fully connected network, ReLU hidden layers, linear Q-value outputs.
- Experience replay: circular buffer of 20,000 transitions, batch size 64; warm-up 1,000 steps.
- Target network: synchronized every 250 steps. Discount factor 0.97.
- Epsilon-greedy exploration from 0.95 to 0.08.
- Huber-loss gradient with delta=1 and manually implemented backpropagation; Adam learning rate 0.001.
- Training: 800 episodes per seed, 4,000 total, seeds 13, 37, 71, 109 and 151.
- Evaluation: independent held-out seeds, paired environment disturbances, 100 episodes per seed.

A separate tabular Q-learning experiment is also included. Its evaluation seeds differ from the DQN experiment, so it is not a directly paired comparison with DQN.

## Reproduce

Tested with Python 3.12 and the pinned dependencies. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python urban_economy_dqn_benchmark.py
python plot_results.py
```

On Windows use `.venv\\Scripts\\activate` in Command Prompt instead of the source command.

To reproduce the separate tabular experiment:

```bash
python urban_economy_rl_benchmark.py
```

The training scripts write JSON files to `results/`. The plotting script generates figures from the recorded episode returns and held-out metrics.

## Files

- `urban_economy_rl_benchmark.py` — shared environment, heuristic, evaluation and tabular Q-learning.
- `urban_economy_dqn_benchmark.py` — NumPy DQN and training loop.
- `plot_results.py` — plots from actual experiment outputs.
- `test_benchmark.py` — deterministic environment and network smoke tests.
- `results/` — recorded metrics, training history and figures.

## Limitations

This is an AI-assisted toy benchmark, not an empirical economic model or a result from an academic research manuscript. It uses a single learning agent and one fixed heuristic comparator; it does not demonstrate superiority over strong tuned baselines, generalization to real cities, or causally valid economic effects. Future work could add tuned, random and planning-based policies, multi-agent dynamics, sensitivity analyses and empirical calibration.
