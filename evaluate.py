"""
Evaluate a trained agent: run deterministic episodes and report driving metrics.

Lightweight (no training), so it's fine to run anywhere. The metrics that matter for
"is it a good driver": crash rate (lower = safer) and mean speed (higher = bolder).
A good agent finds the balance — fast but rarely crashing.

  python evaluate.py --model models/ppo_highway --episodes 20
"""

import argparse

import numpy as np
import gymnasium as gym
import highway_env  # noqa: F401
from stable_baselines3 import PPO

import config


def evaluate(model_path, episodes=20, render=False):
    render_mode = "human" if render else None
    env = gym.make(config.ENV_ID, config=config.ENV_CONFIG, render_mode=render_mode)
    model = PPO.load(model_path)

    rewards, lengths, crashes, speeds = [], [], [], []
    for _ in range(episodes):
        obs, info = env.reset()
        done = truncated = False
        ep_reward, ep_len, ep_speed = 0.0, 0, []
        while not (done or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, truncated, info = env.step(action)
            ep_reward += reward
            ep_len += 1
            ep_speed.append(info.get("speed", 0.0))
        rewards.append(ep_reward)
        lengths.append(ep_len)
        crashes.append(float(info.get("crashed", False)))
        speeds.append(np.mean(ep_speed) if ep_speed else 0.0)

    env.close()
    print(f"\nEvaluated {episodes} episodes of {config.ENV_ID}:")
    print(f"  mean reward    : {np.mean(rewards):6.2f} ± {np.std(rewards):.2f}")
    print(f"  mean ep length : {np.mean(lengths):6.1f} steps  (longer = survived longer)")
    print(f"  crash rate     : {100 * np.mean(crashes):6.1f}%   (lower = safer)")
    print(f"  mean speed     : {np.mean(speeds):6.1f} m/s   (higher = bolder)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=f"{config.MODEL_DIR}/{config.MODEL_NAME}")
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--render", action="store_true", help="show a window (needs a display)")
    args = p.parse_args()
    evaluate(args.model, args.episodes, args.render)
