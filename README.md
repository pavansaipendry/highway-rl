# highway-rl — teaching a car to drive with Deep RL

A reinforcement-learning agent that learns to drive in simulated highway traffic, built
on [`highway-env`](https://github.com/Farama-Foundation/HighwayEnv) with PPO
(Stable-Baselines3). The car perceives the world **without cameras** — it receives a
symbolic table of nearby vehicles (position + velocity) — and learns a driving policy
that goes fast *without crashing*.

**Result:** the trained agent drives at **~80 km/h with a 0% collision rate**, surviving
full-length episodes through dense traffic.

> This started as a question — *"can we train a model that drives like Tesla?"* — and
> became a study in the real RL engineering loop: **train → read the curves → diagnose →
> tune → verify behavior.**

---

## The story (and the headline chart)

The first training run **looked** fine — reward went up — but then stalled and the car
drove erratically. Reading the TensorBoard curves showed the tell-tale signs of
**premature convergence**: reward plateaued early while policy entropy collapsed (the
agent stopped exploring and locked into a timid, crash-prone local optimum).

The fix was **entropy regularization** (`ent_coef`), a stronger collision penalty, and
keeping the *best* checkpoint rather than the last. The difference:

| Metric | Baseline (`ent_coef=0`) | Tuned (`ent_coef=0.01`) |
|---|---|---|
| Mean episode reward | ~24 (plateaued) | **~63 (kept climbing)** |
| Episode survival | ~24 / 80 steps | **80 / 80 steps** |
| Collision rate | erratic crashes | **0%** |
| Cruising speed | — | **22 m/s (~80 km/h)** |

Crucially, the agent was validated on **behavior, not just reward** — confirming it drives
fast *and* safe, rather than gaming the reward by creeping along to avoid the crash penalty.

---

## What the car sees

Not pixels — a small table, one row per nearby car (everything relative to the ego car,
normalized):

| presence | x | y | vx | vy |
|----------|---|---|----|----|
| 1 | 0.00 | 0.00 | 0.70 | 0.00 | ← us |
| 1 | 0.12 | 0.00 | 0.60 | 0.00 | ← a car just ahead |
| 1 | -0.08 | 0.25 | 0.80 | 0.00 | ← a car behind, one lane over |

The policy network maps this → one of 5 actions: **slower, idle, faster, lane-left,
lane-right**.

---

## Quickstart

Training runs on a GPU box (a cloud A100 was used here). On a headless server, launch
under Xvfb so the live-video rendering works:

```bash
pip install -r requirements.txt

xvfb-run -a python train.py            # train; logs + live video to TensorBoard
tensorboard --logdir runs              # watch ep_rew_mean climb + the car drive (Image tab)

python evaluate.py --model models/best_model        # crash rate, speed, survival
xvfb-run -a python record.py --model models/best_model --out drive.mp4   # record a clip
```

All tunables live in `config.py`.

---

## Watching it learn, live

A custom callback films the *current* policy every few thousand steps and writes the clip
straight into TensorBoard, so you can watch the car improve in near real-time — crash-prone
→ cautious → smoothly weaving through traffic — alongside the reward curve.

---

## Constrained / rule-following RL (speed limits)

`wrappers.py` adds a `SpeedLimitWrapper` that encodes a traffic law: the fast actions stay
available (the car *can* speed), but reward is docked for every m/s over the limit, so the
agent **learns** to obey it — "go as fast as allowed, never over." Set `SPEED_LIMIT` in
`config.py` to enable. This demonstrates reward-shaping as a way to encode rules an agent
learns to follow, rather than hard-coding them.

---

## Project structure

| File | Purpose |
|------|---------|
| `config.py` | env + reward + PPO hyperparameters (start tweaking here) |
| `train.py` | PPO training loop: vectorized envs, checkpointing, best-model selection |
| `callbacks.py` | live driving-video → TensorBoard |
| `wrappers.py` | `SpeedLimitWrapper` — rule-following / constrained RL |
| `evaluate.py` | behavioral metrics: crash rate, speed, survival |
| `record.py` | render a trained agent to mp4 |

---

## Roadmap

- [x] Single PPO agent on the highway, symbolic observations
- [x] Diagnose + fix premature convergence (entropy regularization)
- [x] Behavioral validation (crash rate / speed / survival)
- [ ] Speed-limit constrained-RL comparison (implemented; run pending)
- [ ] Harder scenarios: intersection, roundabout, merge
- [ ] [MetaDrive](https://github.com/metadriverse/metadrive): real traffic signs + signals
- [ ] Multi-agent self-play (other cars trained from the first agent)
- [ ] Pixel-based perception (CNN policy on camera frames)

---

## Tech

`PPO` · `Stable-Baselines3` · `Gymnasium` · `highway-env` · `PyTorch` · `TensorBoard` · `Python`
