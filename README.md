<div align="center">

# 🚀 Start Trek — Autonomous Lunar Landing with Deep RL

**Training a lunar module to land on its own with DQN, Double DQN and Prioritized Experience Replay**

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Gymnasium](https://img.shields.io/badge/Gymnasium-LunarLander--v3-0081A5)
![Status](https://img.shields.io/badge/environment-solved%20(241%20%C2%B1%2053)-success)

<img src="assets/landing.gif" width="520" alt="Trained Double DQN agent landing the module">

<sub><em>The trained Double DQN agent landing on its own, with no human input</em></sub>

</div>

---

## 📌 Overview

> *Destination: Mars. But first, a relay base on the Moon, and we can't put a pilot in every lunar module.*

The goal is to train an agent that **lands a lunar module safely, with no human pilot**. The agent only sees the module's position, velocity, angle, angular velocity and leg contacts, and chooses between 4 actions at each step: do nothing, fire the left engine, fire the main engine, or fire the right engine.

The environment counts as **solved** when the mean reward over 100 episodes reaches **200**.

## 🏆 Results

Three agents were implemented from scratch in PyTorch, trained for 500 episodes each, then evaluated over 100 episodes:

| Agent | Evaluation reward | Solved? | Landing rate (training) |
|---|---|---|---|
| DQN | 195.1 ± 87.2 | ❌ just below | 55.6% |
| **Double DQN** | **241.4 ± 52.9** | ✅ **best & most stable** | 62.8% |
| Double DQN + PER | 225.6 ± 68.0 | ✅ | **67.8%** |

<p align="center">
  <img src="assets/evaluation_results.png" width="520" alt="Mean evaluation reward per agent">
  <img src="assets/landing_rate.png" width="440" alt="Landing rate during training per agent">
</p>

**Double DQN** gives the best final model: it clears the solved threshold with the lowest variance, because decoupling action selection from evaluation reduces the Q-value overestimation of classic DQN. **Prioritized Experience Replay** lands most often during training, but its final policy is less stable.

### Learning curves (Double DQN)

<p align="center">
  <img src="assets/double_dqn_training.png" width="760" alt="Double DQN reward, episode length, epsilon decay and loss">
</p>

The 50-episode moving average starts deep in negative rewards (random crashes) and climbs above the 200 threshold by the end of training, while epsilon decays from full exploration to exploitation.

### Why do episodes end?

<p align="center">
  <img src="assets/termination_causes.png" width="560" alt="Termination causes per agent">
</p>

Each episode is tagged with its end cause (**landed**, **crash**, **sleep**, **out of view**). Both Double DQN variants land more often and crash less than the DQN baseline.

---

## 🧠 What's Implemented

- **Baselines**: a random policy and a hand-written heuristic controller, for reference
- **DQN**: 2×64 MLP Q-network, experience replay, target network, ε-greedy exploration, Huber loss
- **Double DQN**: the online network picks the action, the target network evaluates it
- **Double DQN + PER**: Prioritized Experience Replay with a **SumTree**, plus importance-sampling weights (β annealing)
- **Logging**: per-episode reward, length, ε, loss and termination cause, saved as plots
- **Reproducibility**: YAML configs, fixed seeds, `repro.sh` to rerun every experiment

## 🗂️ Repository Structure

```
.
├── baseline.py        # Agents (random, heuristic, DQN, Double DQN, PER) + training loop
├── eval.py            # Evaluates a trained model over N episodes
├── multi_seed.py      # Trains and evaluates over several seeds
├── repro.sh           # Reruns every experiment end to end
├── configs/           # One YAML config per agent
├── report.pdf         # Full results report
└── assets/            # Figures used in this README
```

## 🚀 Getting Started

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
# if Box2D fails: pip install "gymnasium[box2d]" torch numpy matplotlib pyyaml pygame
```

**Train and evaluate an agent:**
```bash
mkdir -p runs
python3 baseline.py --config configs/double_dqn.yaml     # train (add --render to watch)
python3 eval.py --config configs/double_dqn.yaml         # evaluate over 100 episodes
```

**Reproduce every experiment:**
```bash
./repro.sh
```

Hyperparameters (learning rate, γ, batch size, replay size, target update frequency…) live in the `configs/*.yaml` files.

📄 The full analysis is in [`report.pdf`](report.pdf).

---

<div align="center">
<sub>Team project made at <b>Epitech</b> (2026).</sub>
</div>
