"""
Train a PPO agent to drive in highway-env.

  >>> RUN THIS ON THE RUNPOD GPU, not the Mac. <<<

What's happening: PPO runs N copies of the driving sim in parallel, watches the car
take actions and collect rewards, and nudges the policy network toward actions that
earned more reward. Over many millions of steps "drive fast without crashing" emerges.

Monitor live with:   tensorboard --logdir runs
"""

import os
# NOTE: launch this script under `xvfb-run -a python train.py` on a headless box.
# Xvfb gives pygame a real (virtual) display so highway-env renders actual frames.
# (SDL_VIDEODRIVER=dummy makes it "work" but renders solid BLACK frames — don't use it.)

import highway_env  # noqa: F401  — importing registers the highway-* envs with gymnasium
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback

import config
from callbacks import VideoRecorderCallback
from wrappers import SpeedLimitWrapper


def main():
    os.makedirs(config.MODEL_DIR, exist_ok=True)
    os.makedirs(config.LOG_DIR, exist_ok=True)

    # If a speed limit is set, (a) reward speed only UP TO the limit and (b) wrap each
    # env to penalize exceeding it — so the car learns to obey the limit.
    env_config = dict(config.ENV_CONFIG)
    wrapper_class, wrapper_kwargs = None, {}
    if config.SPEED_LIMIT is not None:
        env_config["reward_speed_range"] = [config.SPEED_LIMIT - 10, config.SPEED_LIMIT]
        wrapper_class = SpeedLimitWrapper
        wrapper_kwargs = {"speed_limit": config.SPEED_LIMIT, "penalty": config.OVER_LIMIT_PENALTY}
        print(f"SPEED LIMIT MODE: {config.SPEED_LIMIT} m/s "
              f"({3.6*config.SPEED_LIMIT:.0f} km/h), penalty {config.OVER_LIMIT_PENALTY}/m/s over")

    # Vectorized envs: run N copies of the world in parallel so PPO sees diverse
    # situations each update — this is the single biggest stability win in RL.
    vec_env = make_vec_env(
        config.ENV_ID,
        n_envs=config.N_ENVS,
        seed=config.SEED,
        env_kwargs={"config": env_config},
        wrapper_class=wrapper_class,
        wrapper_kwargs=wrapper_kwargs,
        monitor_dir=config.LOG_DIR,
    )

    model = PPO(
        env=vec_env,
        tensorboard_log=config.LOG_DIR,
        seed=config.SEED,
        **config.PPO_KWARGS,
    )

    # Save a checkpoint ~10 times over the run so you can watch intermediate agents.
    callbacks = [
        CheckpointCallback(
            save_freq=max(config.TOTAL_TIMESTEPS // (10 * config.N_ENVS), 1),
            save_path=config.MODEL_DIR,
            name_prefix=config.MODEL_NAME,
        )
    ]
    # Live video: film the current policy every RECORD_FREQ steps and log it to
    # TensorBoard so you can watch the car improve in (near) real time.
    if config.RECORD_VIDEO:
        callbacks.append(VideoRecorderCallback(
            record_freq=config.RECORD_FREQ, verbose=1,
        ))
    # Evaluation: periodically test the policy on a fresh env and SAVE THE BEST one
    # (best_model.zip). RL reward is non-monotonic — this keeps the peak agent even
    # if later training regresses, so we never lose our best driver.
    eval_env = make_vec_env(
        config.ENV_ID, n_envs=1, seed=config.SEED + 1,
        env_kwargs={"config": env_config},
        wrapper_class=wrapper_class,
        wrapper_kwargs=wrapper_kwargs,
    )
    callbacks.append(EvalCallback(
        eval_env,
        best_model_save_path=config.MODEL_DIR,
        log_path=config.LOG_DIR,
        eval_freq=max(config.TOTAL_TIMESTEPS // (20 * config.N_ENVS), 1),  # ~20 evals
        n_eval_episodes=10,
        deterministic=True,
        verbose=1,
    ))

    print(f"Training {config.ENV_ID} for {config.TOTAL_TIMESTEPS:,} steps "
          f"across {config.N_ENVS} parallel envs...")
    if config.RECORD_VIDEO:
        print("Live video ON -> open TensorBoard, the IMAGES/VIDEO tab updates as it learns.")
    model.learn(
        total_timesteps=config.TOTAL_TIMESTEPS,
        callback=callbacks,
        progress_bar=False,  # off: cleaner logs when run detached (rich needs a TTY)
    )

    final_path = os.path.join(config.MODEL_DIR, config.MODEL_NAME)
    model.save(final_path)
    print(f"\nSaved final model to {final_path}.zip")
    print("Next: python evaluate.py   (metrics)   then   python record.py   (watch it)")


if __name__ == "__main__":
    main()
