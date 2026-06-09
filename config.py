"""
Central config for the highway-env PPO project.

Everything you'd want to tweak lives here so train/evaluate/record stay clean.
Read the ENV_CONFIG block carefully — it defines *what the car perceives*, which is
the "sensor-free data around us" idea from your design.
"""

# Which scenario to drive. Start with highway-fast (quickest feedback loop).
# Later swap to "intersection-v0", "roundabout-v0", or "merge-v0" — same code.
ENV_ID = "highway-fast-v0"

# --- The world & what the car SEES --------------------------------------------
# This is your "no sensors, understand the data around us" idea made concrete.
# The observation is NOT pixels — it's a table: one row per nearby car, columns
# describing where it is and how fast it's going, all relative to our car.
ENV_CONFIG = {
    "observation": {
        "type": "Kinematics",
        "vehicles_count": 15,                      # how many nearby cars we perceive
        "features": ["presence", "x", "y", "vx", "vy"],  # the columns of that table
        "absolute": False,                         # coordinates relative to our car
        "normalize": True,                         # scale features to ~[-1, 1] for the net
        "order": "sorted",                         # nearest cars first (stable ordering)
    },
    "action": {
        # 5 high-level choices: LANE_LEFT, IDLE, LANE_RIGHT, FASTER, SLOWER.
        # High-level "meta" actions keep the learning problem tractable for a first agent.
        "type": "DiscreteMetaAction",
        # Selectable target speeds (m/s). Deliberately includes speeds ABOVE the limit
        # so the car CAN speed and must LEARN not to (see SPEED_LIMIT below).
        "target_speeds": [15, 20, 25, 30],
    },
    "lanes_count": 4,
    "vehicles_count": 40,        # total traffic populating the road
    "duration": 40,             # seconds before the episode times out
    "policy_frequency": 2,      # how many decisions the agent makes per simulated second

    # Reward shaping (highway-env built-in): drive fast, keep right, don't crash.
    "collision_reward": -2.0,   # bigger penalty for crashing (was -1; it crashed too readily)
    "high_speed_reward": 0.4,   # reward for moving near the speed limit
    "right_lane_reward": 0.1,   # gentle nudge to keep right (like real highway etiquette)
    "lane_change_reward": 0.0,  # no bonus/penalty for changing lanes
}

# --- PPO / training ------------------------------------------------------------
N_ENVS = 8                  # parallel environments — more diverse, more stable PPO
TOTAL_TIMESTEPS = 300_000   # longer run now that exploration (ent_coef) is sustained
SEED = 0

# Hyperparameters tuned for highway-env (from the SB3 RL-zoo). gamma is low because
# highway rewards are short-horizon: what matters is the next few seconds, not 100s out.
PPO_KWARGS = dict(
    policy="MlpPolicy",
    device="cpu",           # MlpPolicy on vector obs runs FASTER on CPU than GPU (no transfer overhead)
    n_steps=512,            # steps collected per env before each PPO update
    batch_size=512,
    n_epochs=10,            # passes over the collected batch per update
    gamma=0.85,             # discount factor (short horizon for driving)
    gae_lambda=0.95,        # advantage smoothing
    learning_rate=5e-4,
    ent_coef=0.01,          # entropy bonus: sustains exploration, prevents premature convergence
    verbose=1,
)

# --- Watch it learn live -------------------------------------------------------
RECORD_FREQ = 5_000    # every N steps, film the current policy driving
RECORD_VIDEO = True    # log clips to TensorBoard (refresh to watch) + save mp4s to progress/

# --- Speed-limit experiment (rule-following RL) --------------------------------
# Set to a speed in m/s to train a LAW-ABIDING driver that won't exceed the limit.
# Set to None for the unrestricted baseline. 20 m/s ≈ 72 km/h — below the ~22 m/s the
# unrestricted agent cruises at, so there's a genuine rule for it to learn.
SPEED_LIMIT = 20            # m/s, or None to disable
OVER_LIMIT_PENALTY = 0.5    # reward lost per m/s over the limit, per step

# --- Paths ---------------------------------------------------------------------
LOG_DIR = "runs"
MODEL_DIR = "models"
MODEL_NAME = "ppo_speedlimit" if SPEED_LIMIT is not None else "ppo_highway"
