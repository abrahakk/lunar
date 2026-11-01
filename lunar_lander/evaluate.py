from __future__ import annotations

import argparse
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import DQN, PPO

ALGOS = {"ppo": PPO, "dqn": DQN}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--algo", choices=list(ALGOS), default="ppo")
    p.add_argument("--model", default=None, help="path to a .zip (default: models/<algo>/best_model.zip)")
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--render", action="store_true")
    p.add_argument("--gif", default=None)
    a = p.parse_args()

    path = Path(a.model or f"models/{a.algo}/best_model.zip")
    model = ALGOS[a.algo].load(path)
    mode = "human" if a.render else ("rgb_array" if a.gif else None)
    env = gym.make("LunarLander-v3", render_mode=mode)

    rewards, landed, frames = [], 0, []
    for ep in range(a.episodes):
        obs, _ = env.reset(seed=a.seed + ep)
        done, total = False, 0.0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, terminated, truncated, _ = env.step(int(action))
            total += r
            done = terminated or truncated
            if a.gif and ep < 3:
                frames.append(env.render())
        rewards.append(total)
        landed += int(terminated and obs[6] == 1.0 and obs[7] == 1.0 and total > 100)

    rewards = np.array(rewards)
    print(f"{a.episodes} episodes | mean reward {rewards.mean():.1f} +/- {rewards.std():.1f} "
          f"| min {rewards.min():.1f} | max {rewards.max():.1f}")
    print(f"Episodes scoring 200 or more: {(rewards >= 200).mean() * 100:.0f}%   "
          f"Clean landings: {landed / a.episodes * 100:.0f}%")
    if a.gif and frames:
        import imageio.v2 as imageio
        imageio.mimsave(a.gif, frames[::2], fps=25)
        print(f"Saved {a.gif}")
    env.close()


if __name__ == "__main__":
    main()
