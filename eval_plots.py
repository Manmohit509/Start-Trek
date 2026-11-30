##
## EPITECH PROJECT, 2026
## G-AIA-401-PAR-4-1-starttrek-15
## File description:
## eval_plots - evaluate every trained agent and plot how evaluation episodes end
##

import argparse
import os
from collections import Counter
import numpy as np
import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import yaml

from baseline import NeuralNetwork, get_end_event, device

AGENTS = [
    ("DQN", "configs/dqn.yaml"),
    ("Double DQN", "configs/double_dqn.yaml"),
    ("Double DQN + PER", "configs/double_dqn_per.yaml"),
]
CAUSES = [("landed", "#4CAF50"), ("crash", "#F44336"),
          ("sleep", "#FF9800"), ("out_of_view", "#9E9E9E")]


def evaluate(model_path, episodes, seed):
    env = gym.make("LunarLander-v3")
    network = NeuralNetwork(env).to(device)
    network.load_state_dict(torch.load(model_path, map_location=device))
    network.eval()
    rewards, causes = [], []
    for episode in range(episodes):
        state, _ = env.reset(seed=seed + episode)
        total = 0.0
        while True:
            state_t = torch.as_tensor(np.array(state), dtype=torch.float32).to(device)
            with torch.no_grad():
                action = network.predict(network(state_t))
            state, reward, terminated, truncated, _ = env.step(action)
            total += reward
            if terminated or truncated:
                rewards.append(total)
                causes.append(get_end_event(state, terminated, truncated))
                break
    env.close()
    return np.array(rewards), causes


def plot(results, episodes, out):
    names = list(results)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # Left: how evaluation episodes end (stacked %)
    bottom = np.zeros(len(names))
    for cause, color in CAUSES:
        vals = np.array([100 * Counter(results[n][1])[cause] / episodes for n in names])
        bars = ax1.bar(names, vals, bottom=bottom, color=color, label=cause, width=0.6)
        for bar, v, b in zip(bars, vals, bottom):
            if v >= 6:
                ax1.text(bar.get_x() + bar.get_width() / 2, b + v / 2, f"{v:.0f}%",
                         ha="center", va="center", color="white", fontweight="bold")
        bottom += vals
    ax1.set_ylim(0, 100)
    ax1.set_ylabel(f"% of {episodes} evaluation episodes")
    ax1.set_title("How evaluation episodes end", fontweight="bold")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=4, fontsize=9, frameon=False)

    # Right: reward distribution per agent
    ax2.boxplot([results[n][0] for n in names], tick_labels=names, widths=0.5,
                patch_artist=True, boxprops=dict(facecolor="#BBDEFB"),
                medianprops=dict(color="#0D47A1", linewidth=2))
    ax2.axhline(200, linestyle="--", color="#2E7D32", label="solved threshold (200)")
    ax2.set_ylabel("Episode reward")
    ax2.set_title("Evaluation reward distribution", fontweight="bold")
    ax2.legend(loc="lower right", fontsize=9)

    plt.tight_layout()
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    plt.savefig(out, dpi=120)
    print(f"\nSaved plot to {out}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1000,
                        help="evaluation seeds start here (different from training seeds)")
    parser.add_argument("--out", default="assets/evaluation_outcomes.png")
    args = parser.parse_args()

    results = {}
    print(f"{'Agent':<18}{'Reward':>18}{'Landed':>10}")
    for name, config in AGENTS:
        with open(config) as f:
            cfg = yaml.safe_load(f)
        if not os.path.exists(cfg["model_path"]):
            print(f"{name:<18}  skipped: {cfg['model_path']} not found (train it first)")
            continue
        rewards, causes = evaluate(cfg["model_path"], args.episodes, args.seed)
        results[name] = (rewards, causes)
        landed = 100 * causes.count("landed") / args.episodes
        print(f"{name:<18}{rewards.mean():>9.1f} ± {rewards.std():<6.1f}{landed:>9.0f}%")

    if results:
        plot(results, args.episodes, args.out)


if __name__ == "__main__":
    main()
