"""
Environment wrappers for highway-rl.

SpeedLimitWrapper encodes a traffic rule: penalize the ego car's reward whenever it
exceeds a speed limit. The fast actions stay available — the car *can* speed — but it
learns that speeding costs reward, so it converges to "go as fast as allowed, never
over." This is reward shaping / constrained RL: teaching a law, not hard-coding it.
"""

import gymnasium as gym


class SpeedLimitWrapper(gym.Wrapper):
    def __init__(self, env, speed_limit, penalty=0.5):
        super().__init__(env)
        self.speed_limit = speed_limit   # m/s
        self.penalty = penalty           # reward lost per m/s over the limit, per step

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        speed = float(info.get("speed", 0.0))
        over = max(0.0, speed - self.speed_limit)
        if over > 0:
            # The further over the limit, the bigger the penalty (a smooth ticket).
            reward -= self.penalty * over
        info["over_limit"] = over > 0
        return obs, reward, terminated, truncated, info
