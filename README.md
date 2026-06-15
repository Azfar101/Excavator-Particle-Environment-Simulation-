# excavator_sim

A 2D **discrete-element-method (DEM) soil simulation** with a hydraulically-driven
**excavator arm**, packaged as a **Gymnasium reinforcement-learning environment**.
Built to be a training ground for robotics / control algorithms: a fast, GPU-accelerated,
deterministic, headless-capable digging world with a clean, overridable task layer.

- Hertz–Mindlin granular contact (normal + tangential friction, damping, cohesion, rolling resistance)
- Velocity-governed hydraulic arm (boom / stick / bucket) with realistic load-stalling
- Segment-wall bucket collider that scoops and carries soil; indestructible boulders
- **Numba** CPU kernels with an automatic **CUDA** GPU path (same physics, ~2× here)
- **Gymnasium** API: `reset`/`step`/`render`, fixed-size observations, pluggable reward
- Human-playable demo, `rgb_array` rendering, seeded determinism, a test suite

---

## Install

```bash
pip install -r requirements.txt
```

The GPU path is used automatically when a CUDA device is available, and falls back to a
parallel CPU path otherwise (no code change needed).

## Quickstart (RL environment)

```python
import excavator_sim as xs

env = xs.ExcavatorEnv(render_mode=None)          # or xs.make_env("Wet Sand")
obs, info = env.reset(seed=0)
for _ in range(500):
    action = env.action_space.sample()           # [boom, stick, bucket] in [-1, 1]
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        obs, info = env.reset()
```

Or through the Gymnasium registry:

```python
import gymnasium, excavator_sim
env = gymnasium.make("Excavator-v0")
```

## Interactive demo

```bash
python play.py
```

| Keys | Action |
|------|--------|
| `W/A/S/D` or arrows | move the bucket |
| `Q` / `E` | curl / open the bucket |
| `1` / `2` / `4` + left-click | add soil / remove soil / place boulder |
| `Tab` + mouse-wheel | select & adjust a soil parameter |
| `P` + mouse-wheel | cycle soil presets |
| `C` `Space` `R` `G` `H` `Esc` | cohesion · pause · reset · grid · HUD · quit |

## Training example

```bash
python train_example.py          # random rollout + a scripted dig (+ PPO if SB3 installed)
```

It plugs straight into standard RL libraries:

```python
from stable_baselines3 import PPO
import excavator_sim as xs
model = PPO("MlpPolicy", xs.ExcavatorEnv(max_episode_steps=400)).learn(1_000_000)
```

---

## Architecture

```
excavator_sim/
  constants.py        compile-time kernel constants (domain, grid, bucket profile)
  config.py           SimConfig dataclasses + soil presets + derived e_star/beta
  particles.py        ParticleSystem (SoA) + reproducible spawn helpers
  spatial_hash.py     uniform-grid broad phase (Numba)
  geometry.py         arm FK/IK + bucket vertices/segments (one source for physics + render)
  arm.py              ArmDynamics — hydraulic velocity model (velocity & position control)
  cpu_backend.py      Numba @njit physics kernels
  cuda_backend.py     CUDA mirror of the kernels + GPU detection
  solver.py           Solver: dispatches a frame to CPU/GPU; bucket reaction accounting
  physics_feedback.py payload detection, contact torques, boulder analysis
  tasks.py            Task base + default ExcavationTask (reward/termination)
  env.py              ExcavatorEnv (gymnasium.Env)
  renderer.py         pygame renderer (human window / rgb_array, headless-safe)
  hud.py              overlay + structured-state text builders
play.py               interactive human demo
train_example.py      worked training examples
tests/                pytest suite (CPU, deterministic)
```

The physics layer (`ParticleSystem`, `Solver`, `ArmDynamics`) works standalone without
Gymnasium if you only want the simulator.

## Observation / Action / Reward

**Action** — `Box(-1, 1, shape=(3,))`. In the default `control_mode="velocity"` these are
normalised joint-velocity setpoints `[boom, stick, bucket]`, scaled to each joint's max
angular velocity and passed through the hydraulic rate-limit + load model. Set
`config.control_mode = "position"` to instead interpret the action as Cartesian wrist nudges
`[dx, dy, bucket_rotation]` resolved by IK.

**Observation** — `Box(-5, 5, shape=(19 + heightfield_bins,))`, default 35-D float32:

| Slice | Contents |
|-------|----------|
| 0–2 | boom / stick / bucket angle (normalised to joint limits) |
| 3–5 | boom / stick / bucket angular velocity (÷ max ω) |
| 6–7 | wrist x, y (normalised to the domain) |
| 8 | bucket mouth direction angle (÷ π) |
| 9–11 | filtered contact load per joint (0–1) |
| 12 | payload mass in the bowl (÷ 500 kg) |
| 13 | bucket-in-contact flag (0/1) |
| 14–15 | bucket reaction force x, y (÷ 1e5 N) |
| 16 … 16+K | soil-surface heightfield over K columns (÷ domain height) |
| last 3 | boulder position relative to wrist (x, y) + buried flag |

**Reward** (default `ExcavationTask`) — dense shaping for scooping plus a lift bonus:

```
reward = w_capture · Δ(payload in bucket, capped at capacity)
       + w_lift    · Δ(payload held above the goal height)
       − w_energy  · |action|
       − w_time
terminated when a capped payload is held above the goal for N steps (success)
```

Payload is detected geometrically, so a *buried* bucket reads inflated mass — hence the
capacity cap, and why the lift term (soil actually carried up) is the true objective.
All weights/thresholds live in `config.task` and are easily retuned or replaced.

## Configuration & presets

```python
cfg = xs.SimConfig()
cfg.soil.friction = 0.7
cfg.soil.cohesion_strength = 0.0
cfg.arm.stall_torque = (250_000, 180_000, 55_000)
cfg.sub_steps = 15                      # fewer substeps = faster, less accurate
env = xs.ExcavatorEnv(cfg)

env2 = xs.make_env("Moon Regolith")     # named soil preset
```

Presets: `Default, Dry Sand, Wet Sand, Gravel, Hard Clay, Wet Clay, Loose Topsoil, Moon Regolith`.

## Extending the task

```python
class LiftToTarget(xs.ExcavationTask):
    def reward(self, env, action):
        base = super().reward(env, action)        # keep success bookkeeping
        return base - 0.1 * abs(env.arm_state["wrist_x"] - 6.0)

env = xs.ExcavatorEnv(task=LiftToTarget(xs.SimConfig().task))
# or, for reward only:
env = xs.ExcavatorEnv(reward_fn=lambda e, a: e.payload_mass / 100.0)
```

A task reads everything it needs off the env: `payload_mass`, `arm_state`,
`contact_torques`, `boulder`, `ps`, `cfg`, `steps`, plus `solver.bucket_reaction_*`.

## CPU / GPU & determinism

- The backend auto-selects CUDA when available; pass `force_cpu=True` (or `config.use_gpu=False`)
  to pin the CPU path.
- The **CPU path is bit-deterministic** under a seed (used by the tests). The CUDA path uses
  float32 and is not bit-reproducible across runs.
- Each `env.step()` advances `sub_steps × dt` seconds. The arm is a heavy, slow machine
  (boom ≈ 0.4 rad/s), so a dig cycle is a few hundred steps — reduce `sub_steps` for faster,
  lower-fidelity training.

## Tests

```bash
pytest                     # 17 tests: particles, physics stability/determinism, gymnasium check_env
```

## Extension points (future work)

Per-env domain/grid resizing (currently fixed to preserve the baked-kernel performance model);
true torque-integrated arm dynamics; 3D / multi-bucket; vectorised multi-env GPU batching.
