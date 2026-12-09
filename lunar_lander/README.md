# Lunar Lander with reinforcement learning

An agent learns to land a spacecraft on the Moon using Gymnasium's `LunarLander-v3` and Stable-Baselines3.

## Setup
    pip install -r requirements.txt

## Train
    python train.py                              # PPO, 16 parallel environments (about 10 minutes on a laptop CPU)
    python train.py --algo dqn --steps 500000    # DQN alternative
    tensorboard --logdir runs                    # learning curves

Training stops early once the evaluation reward passes 230. The best model is saved to `models/<algo>/best_model.zip`.

## Evaluate and watch
    python evaluate.py --algo ppo                 # 100 episodes with statistics
    python evaluate.py --algo ppo --render        # watch it land (needs a display)
    python evaluate.py --algo ppo --gif out.gif   # record without a display

## How it works
- State (8 numbers): position, velocity, angle, angular velocity, and whether each leg touches the ground.
- Actions (4): do nothing, fire left engine, fire main engine, fire right engine.
- Reward: moves toward the landing pad and slow speed score points, each leg contact adds 10, firing engines costs fuel, a crash is -100 and a soft landing is +100. A score of 200 or more counts as solved.
- Algorithm: PPO with a small neural network that maps the 8 numbers to an action.


---
title: PPO from Scratch - LunarLander-v3
emoji: 🚀
colorFrom: blue
colorTo: green
sdk: gradio
app_file: app.py
pinned: false
---

# PPO from Scratch on LunarLander-v3

## Project Overview

This project implements Proximal Policy Optimization (PPO) from scratch using PyTorch to solve the LunarLander-v3 environment in Gymnasium.

The implementation follows the conceptual approach of the Hugging Face Deep Reinforcement Learning Course (Unit 8) and CleanRL, with adaptations for Gymnasium and LunarLander-v3.

The objective is to train an autonomous agent capable of controlling a lunar lander, managing its movement, and achieving a safe landing.

## Implementation

- Algorithm: Proximal Policy Optimization (PPO)
- Framework: PyTorch
- Environment: Gymnasium LunarLander-v3
- Implementation: Custom PPO implementation
- Training approach: Parallel environment sampling
- Optimization: Clipped policy objective
- Advantage estimation: Generalized Advantage Estimation (GAE)

## Training

Train the final configuration:

```bash
python ppo.py \
    --total-timesteps 1500000 \
    --num-minibatches 256 \
    --ent-coef 0.0 \
    --out-dir results
```

Training takes approximately 7 minutes on a 2-CPU setup, depending on the hardware.

Monitor training:

```bash
tensorboard --logdir runs
```

## Experimental Results

Results are based on 100 evaluation episodes per configuration.

| Configuration | Minibatches | Entropy Coefficient | Sampled Mean | Sampled ≥200 | Greedy Mean | Greedy ≥200 |
|---|---:|---:|---:|---:|---:|---:|
| First attempt | 512 | 0.01 | 121.5 | 7% | 138.8 | 8% |
| Second attempt | 64 | 0.01 | 121.9 | 1% | 223.1 | 86% |
| Final configuration | 64 | 0.0 | 228.7 | 90% | 214.0 | 87% |

The final configuration achieved the strongest sampled-policy performance, with a mean reward of 228.7 and a success rate of 90%.

The comparison also illustrates how entropy regularization and minibatch configuration can influence PPO training and evaluation performance.

## Hyperparameters

| Parameter | Value |
|---|---:|
| Total timesteps | 1,500,000 |
| Parallel environments | 16 |
| Steps per environment | 1,024 |
| Learning rate | 3e-4 (annealed) |
| Discount factor (γ) | 0.999 |
| GAE coefficient (λ) | 0.98 |
| PPO epochs | 4 |
| Clipping coefficient | 0.2 |

## Model

The trained model is saved at:

```text
results/model.pt
```

Load the trained model:

```python
agent = Agent(8, 4)
agent.load_state_dict(torch.load("results/model.pt"))
```

Additional outputs:

- `results.json`: Evaluation results.
- `landing.gif`: Agent performance demonstration.

## Installation

Install the required dependencies:

```bash
pip install torch gymnasium[box2d] tensorboard huggingface_hub
```

## References

- Hugging Face Deep Reinforcement Learning Course: https://huggingface.co/learn/deep-rl-course
- CleanRL: https://github.com/vwxyzjn/cleanrl
- Gymnasium Documentation: https://gymnasium.farama.org/
- PPO Paper: https://arxiv.org/abs/1707.06347

## Author

Abraha Kiflegergis

GitHub: https://github.com/abrahakk

Hugging Face: https://huggingface.co/abraha_1295
