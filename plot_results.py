"""Generate figures using only recorded experiment data."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).parent / "results"
out = root / "plots"
out.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
data = json.loads((root / "dqn_training_rewards.json").read_text())
histories = np.array(list(data.values()))
window = 50
smoothed = np.array([np.convolve(r, np.ones(window) / window, mode="valid") for r in histories])
x = np.arange(window, histories.shape[1]+1)
mean, std = smoothed.mean(axis=0), smoothed.std(axis=0, ddof=1)
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(x, mean, color="#1565c0", label="DQN mean")
ax.fill_between(x, mean-std, mean+std, color="#1565c0", alpha=.18, label="±1 SD across seeds")
ax.set(xlabel="Training episode", ylabel="Cumulative reward", title="DQN training performance (50-episode rolling mean)")
ax.legend(frameon=False)
ax.grid(axis="y", alpha=.2)
fig.tight_layout()
fig.savefig(out / "learning_curve.png", dpi=160)
plt.close(fig)

metrics = json.loads((root / "urban_economy_dqn_results.json").read_text())
rows = metrics["results_by_seed"]
fig, ax = plt.subplots(figsize=(7, 4))
x = np.arange(len(rows))
ax.bar(x-.18, [r["mean_reward_baseline"] for r in rows], width=.36, color="#9ca3af", label="Fixed heuristic")
ax.bar(x+.18, [r["mean_reward_dqn"] for r in rows], width=.36, color="#1565c0", label="DQN")
ax.set(xticks=x, xticklabels=[str(r["seed"]) for r in rows], xlabel="Training seed", ylabel="Mean held-out cumulative reward", title="Paired evaluation across five seeds")
ax.legend(frameon=False)
ax.grid(axis="y", alpha=.2)
fig.tight_layout()
fig.savefig(out / "evaluation.png", dpi=160)
