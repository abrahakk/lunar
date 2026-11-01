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
