
from __future__ import annotations

import argparse
from pathlib import Path

from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import EvalCallback, StopTrainingOnRewardThreshold
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor
import gymnasium as gym

ENV_ID = "LunarLander-v3"
SOLVED = 200.0  


def build_model(algo: str, env, seed: int, tb_log: str):
    if algo == "ppo":
        return PPO(
            "MlpPolicy", env, seed=seed, verbose=1, tensorboard_log=tb_log,
            n_steps=1024, batch_size=64, n_epochs=4, gamma=0.999, gae_lambda=0.98,
            ent_coef=0.01, learning_rate=3e-4,
        )
    if algo == "dqn":
        return DQN(
            "MlpPolicy", env, seed=seed, verbose=1, tensorboard_log=tb_log,
            learning_rate=6.3e-4, batch_size=128, buffer_size=50_000, learning_starts=0,
            gamma=0.99, target_update_interval=250, train_freq=4, gradient_steps=-1,
            exploration_fraction=0.12, exploration_final_eps=0.1,
            policy_kwargs=dict(net_arch=[256, 256]),
        )
    raise ValueError(algo)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--algo", choices=["ppo", "dqn"], default="ppo")
    p.add_argument("--steps", type=int, default=1_000_000)
    p.add_argument("--n-envs", type=int, default=16, help="parallel environments (PPO only)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval-freq", type=int, default=25_000, help="steps between evaluations")
    p.add_argument("--stop-at", type=float, default=SOLVED + 30,
                   help="stop early once eval reward is at least this (0 disables)")
    a = p.parse_args()

    out = Path("models") / a.algo
    out.mkdir(parents=True, exist_ok=True)
    n_envs = a.n_envs if a.algo == "ppo" else 1
    env = make_vec_env(ENV_ID, n_envs=n_envs, seed=a.seed)
    eval_env = Monitor(gym.make(ENV_ID))

    stop_cb = StopTrainingOnRewardThreshold(reward_threshold=a.stop_at, verbose=1) if a.stop_at else None
    eval_cb = EvalCallback(
        eval_env, best_model_save_path=str(out), log_path=str(out), n_eval_episodes=10,
        eval_freq=max(a.eval_freq // n_envs, 1), deterministic=True, callback_after_eval=stop_cb,
    )

    model = build_model(a.algo, env, a.seed, "runs")
    model.learn(total_timesteps=a.steps, callback=eval_cb, progress_bar=False)
    model.save(out / "final_model")
    print(f"Saved: {out / 'best_model.zip'} (best on evaluation) and {out / 'final_model.zip'}")


if __name__ == "__main__":
    main()
