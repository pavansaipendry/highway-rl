"""
Callbacks that let you WATCH the agent learn — live.

VideoRecorderCallback: every `record_freq` steps, it rolls out the *current* policy
for one episode, films it, and logs the clip into TensorBoard as a playable video.
Open TensorBoard, hit refresh, and you see the latest footage of the car driving —
right next to the reward curve. Over a run you get a visual time-lapse of the car
going from crashing instantly → cautious → weaving smoothly through traffic.

It also drops an mp4 per snapshot into progress/ so you can scrub them on your Mac.
"""

import os

import numpy as np
import torch
import gymnasium as gym
import highway_env  # noqa: F401
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import TensorBoardOutputFormat

import config

# --- compat shim --------------------------------------------------------------
# torch 2.4's TensorBoard `_prepare_video` calls np.reshape(arr, newshape=...),
# but NumPy>=2.0 renamed that keyword from `newshape` to `shape`, which makes
# add_video (and thus our live car clips) crash. Wrap np.reshape to accept both.
_np_reshape = np.reshape
def _reshape_compat(a, newshape=None, shape=None, *args, **kwargs):
    if shape is None:
        shape = newshape
    return _np_reshape(a, shape, *args, **kwargs)
np.reshape = _reshape_compat
# ------------------------------------------------------------------------------


class VideoRecorderCallback(BaseCallback):
    def __init__(self, record_freq, n_eval_episodes=1, save_mp4=True, fps=10, verbose=0):
        super().__init__(verbose)
        self.record_freq = record_freq
        self.n_eval_episodes = n_eval_episodes
        self.save_mp4 = save_mp4
        self.fps = fps
        self._last_record = 0
        self._eval_env = None
        os.makedirs("progress", exist_ok=True)

    def _ensure_env(self):
        # A dedicated single env in rgb_array mode, kept alive across snapshots.
        if self._eval_env is None:
            self._eval_env = gym.make(
                config.ENV_ID, config=config.ENV_CONFIG, render_mode="rgb_array"
            )
        return self._eval_env

    def _rollout_frames(self):
        env = self._ensure_env()
        frames = []
        for _ in range(self.n_eval_episodes):
            obs, _ = env.reset()
            done = truncated = False
            while not (done or truncated):
                action, _ = self.model.predict(obs, deterministic=True)
                obs, _, done, truncated, _ = env.step(action)
                frames.append(env.render())  # HxWx3 uint8
        return frames

    def _tb_writer(self):
        # Grab SB3's underlying TensorBoard SummaryWriter so we can write straight to it.
        for fmt in self.logger.output_formats:
            if isinstance(fmt, TensorBoardOutputFormat):
                return fmt.writer
        return None

    def _log_to_tensorboard(self, frames):
        # TensorBoard wants a video tensor shaped (B, T, C, H, W), uint8.
        arr = np.asarray(frames, dtype=np.uint8)        # (T, H, W, C)
        arr = np.transpose(arr, (0, 3, 1, 2))           # (T, C, H, W)
        tensor = torch.from_numpy(arr).unsqueeze(0)     # (1, T, C, H, W)
        writer = self._tb_writer()
        if writer is not None:
            # Write directly + flush so the clip appears in TensorBoard within seconds,
            # instead of being staged until SB3's next iteration dump (truly "live").
            writer.add_video("trajectory/video", tensor,
                             global_step=self.num_timesteps, fps=self.fps)
            writer.flush()

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last_record >= self.record_freq:
            self._last_record = self.num_timesteps
            frames = self._rollout_frames()
            self._log_to_tensorboard(frames)
            if self.save_mp4:
                import imageio
                path = os.path.join("progress", f"step_{self.num_timesteps:08d}.mp4")
                imageio.mimsave(path, frames, fps=self.fps)
            if self.verbose:
                print(f"[video] step {self.num_timesteps:,}: logged {len(frames)} frames")
        return True

    def _on_training_end(self) -> None:
        if self._eval_env is not None:
            self._eval_env.close()
