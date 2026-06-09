"""
Record a trained agent driving, as an mp4 — so you can actually WATCH it drive.

On a headless box, launch under Xvfb so pygame renders real frames (NOT the SDL
dummy driver, which produces solid black video):

  xvfb-run -a python record.py --model models/best_model --out drive.mp4 --episodes 3

Pull the resulting mp4 back to your Mac to watch it.
"""

import argparse

import imageio
import gymnasium as gym
import highway_env  # noqa: F401
from stable_baselines3 import PPO

import config


def record(model_path, out="drive.mp4", episodes=3, fps=10):
    env = gym.make(config.ENV_ID, config=config.ENV_CONFIG, render_mode="rgb_array")
    model = PPO.load(model_path)

    frames = []
    for _ in range(episodes):
        obs, info = env.reset()
        done = truncated = False
        while not (done or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, truncated, info = env.step(action)
            frames.append(env.render())
    env.close()

    imageio.mimsave(out, frames, fps=fps)
    print(f"Wrote {len(frames)} frames to {out}  (scp it back to your Mac to watch)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=f"{config.MODEL_DIR}/{config.MODEL_NAME}")
    p.add_argument("--out", default="drive.mp4")
    p.add_argument("--episodes", type=int, default=3)
    args = p.parse_args()
    record(args.model, args.out, args.episodes)
