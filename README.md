# OceanRL: Deep Reinforcement Learning for Autonomous Underwater Navigation

![Start State](assets/01_start.png)

**OceanRL** is a high-fidelity Gymnasium environment designed for rigorous scientific evaluation of Deep Reinforcement Learning (DRL) agents in continuous underwater navigation tasks. It simulates realistic ocean dynamics, including flow fields, energy constraints, and predator-prey interactions.

![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Python](https://img.shields.io/badge/python-3.8%2B-blue)
![Framework](https://img.shields.io/badge/framework-Gymnasium%20%7C%20Stable--Baselines3-orange)

## 🔬 Scientific Features

Unlike standard toy environments, OceanRL introduces complex dynamics to test agent robustness:

*   **🌊 Dynamic Current Fields**: Non-stationary vector fields (Perlin noise/Vortex shedding) that agents must navigate against or utilize (rheotaxis).
*   **🔋 Critical Energy Management**: Finite energy budget that decays with thrust and time. Agents must forage for food to survive long episodes.
*   **🦈 Predator Avoidance**: Autonomous predator agents with distinct patrol patterns (Noise, Circle, Chase).
*   **🌫 Partial Observability & Noise**: Customizable sensor noise and limited observation horizons.

## 📊 Evaluation Pipeline

This repository includes a comprehensive, reproducible scientific evaluation pipeline.

### 1. Robust Training Infrastructure
Unified training script for multiple baselines (SAC, PPO, TD3) with reproducible seeding and configuration management.

```bash
# Train Soft Actor-Critic (SAC)
python experiments/train_baselines.py --algo SAC --seed 1 --experiment-tag baseline_clean
```

### 2. Rigorous Benchmarking
Generate learning curves and metrics across multiple seeds to ensure statistical significance.

![Learning Curve](assets/learning_curve_SAC.png)

### 3. Robustness & Generalization
Evaluate policies under unseen "stress" conditions to measure generalization capability.

*   **High Currents**: 2x current intensity
*   **Dense Predators**: 2x predator count
*   **Scarcity**: 50% food reduction

```bash
# Run robustness evaluation suite
python experiments/eval_robustness.py --model-path results/baseline/SAC/seed_1/models/best_model.zip --algo SAC --condition all
```

![Robustness Chart](assets/robustness_chart.png)

## 🚀 Quick Start

### Installation

```bash
git clone https://github.com/yourusername/ocean-rl.git
cd ocean-rl
pip install -r requirements.txt
```

### Running Experiments

**Phase 1: Baseline Training**
```bash
# Train 3 seeds of SAC
python experiments/train_baselines.py --algo SAC --seed 1
python experiments/train_baselines.py --algo SAC --seed 2
python experiments/train_baselines.py --algo SAC --seed 3
```

**Phase 2: Generate Plots**
```bash
python experiments/plot_results.py --tag baseline --output assets/learning_curves.png
```

**Phase 3: Visualize Agent**
```bash
# Capture screenshots or record video
python experiments/capture_screenshots.py
```

## 🖼 Visual Analysis

The agent learns complex behaviors to solve the task:

| **Trajectory Navigation** | **Predator Avoidance** |
|:---:|:---:|
| ![Trajectory](assets/02_trajectory.png) | ![Predator](assets/03_predator_encounter.png) |
| *Efficient pathing through currents* | *Safe distance maintenance* |

| **Foraging Strategy** | **Goal Achievement** |
|:---:|:---:|
| ![Foraging](assets/04_food_foraging.png) | ![Goal](assets/05_goal_approach.png) |
| *Energy replenishment interaction* | *Successful target acquisition* |

## 📐 Project Structure

```
ocean-rl/
├── experiments/            # Scientific evaluation scripts
│   ├── train_baselines.py  # Unified training entry point
│   ├── eval_robustness.py  # Stress testing framework
│   ├── plot_results.py     # Metrics visualization
│   └── configs/            # Hydra/YAML configurations
├── oceanrl/                # Core environment package
│   ├── envs/               # Gym environment logic
│   ├── render/             # Pygame rendering engine
│   └── wrappers/           # Observation wrappers
└── results/                # Artifacts (logs, models, plots)
```

## 📝 Citation

If you use this code for your research, please cite:

```bibtex
@misc{oceanrl2024,
  author = {Davor Mladenovski},
  title = {OceanRL: A Scientific Framework for Underwater DRL},
  year = {2026},
  publisher = {GitHub},
  journal = {GitHub repository},
  howpublished = {\url{https://github.com/davormladenovski/ocean-rl}},
}
```

## License

MIT License
