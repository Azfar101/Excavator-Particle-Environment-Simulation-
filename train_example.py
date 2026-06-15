"""
Worked examples of driving the ExcavatorEnv — the starting point for your own
training code.

Run directly::

    python train_example.py

It runs (1) a random policy, (2) a hand-scripted dig cycle that actually moves
soil, and (3) — if Stable-Baselines3 is installed — a tiny PPO smoke-train to
show the env plugs straight into standard RL libraries.
"""

from __future__ import annotations

import warnings

import numpy as np

try:  # small scenes launch few GPU blocks; silence the under-utilization note
    from numba.core.errors import NumbaPerformanceWarning
    warnings.filterwarnings("ignore", category=NumbaPerformanceWarning)
except Exception:
    pass

import excavator_sim as xs


def random_rollout(steps: int = 300, seed: int = 0, force_cpu: bool = True) -> float:
    """Baseline: uniform random actions."""
    env = xs.ExcavatorEnv(force_cpu=force_cpu, max_episode_steps=steps)
    obs, info = env.reset(seed=seed)
    total = 0.0
    for _ in range(steps):
        obs, r, terminated, truncated, info = env.step(env.action_space.sample())
        total += r
        if terminated or truncated:
            break
    print(f"[random]   return={total:8.2f}  payload={info['payload_mass']:6.1f} kg  "
          f"backend={info['backend']}")
    return total


def scripted_dig(seed: int = 0, force_cpu: bool = True) -> float:
    """A closed-loop dig in position (Cartesian) mode: lower → curl → lift.

    A 20-tonne-class boom is genuinely slow (~0.4 rad/s), so a full dig cycle is
    a few hundred env steps. This is illustrative, not an optimal policy — that's
    what you'll train. It shows the Cartesian action space ``[dx, dy, bucket]``.
    """
    cfg = xs.SimConfig()
    cfg.control_mode = "position"
    env = xs.ExcavatorEnv(cfg, force_cpu=force_cpu, max_episode_steps=10_000)
    info = {}
    total = 0.0

    def goto(tx, ty, curl, steps):
        nonlocal total, info
        for _ in range(steps):
            st = env.arm_state
            ax = float(np.clip(2.5 * (tx - st["wrist_x"]), -1, 1))
            ay = float(np.clip(2.5 * (ty - st["wrist_y"]), -1, 1))
            _, r, terminated, truncated, info = env.step(np.array([ax, ay, curl], np.float32))
            total += r

    env.reset(seed=seed)
    waypoints = [("lower", 4.5, 0.9, -0.2, 220),
                 ("curl",  4.5, 0.9, -1.0, 90),
                 ("lift",  3.5, 4.6, -0.5, 260)]
    for name, tx, ty, curl, n in waypoints:
        goto(tx, ty, curl, n)
        print(f"  after {name:5s}: wrist={info['wrist_xy'][0]:4.1f},{info['wrist_xy'][1]:4.1f}"
              f"  payload={info['payload_mass']:6.1f} kg  lifted={info.get('lifted_kg', 0):6.1f} kg")
    print(f"[scripted] return={total:8.2f}  payload={info['payload_mass']:6.1f} kg")
    return total


def sb3_demo(timesteps: int = 2000) -> None:
    """Optional: confirm the env trains with Stable-Baselines3 PPO."""
    try:
        from stable_baselines3 import PPO
        from stable_baselines3.common.env_util import make_vec_env
    except ImportError:
        print("[sb3]      skipped — `pip install stable-baselines3` to enable")
        return
    # GPU physics + many parallel envs is the fast path; keep it tiny here.
    env = xs.ExcavatorEnv(max_episode_steps=400)
    model = PPO("MlpPolicy", env, n_steps=256, batch_size=64, verbose=0)
    model.learn(total_timesteps=timesteps)
    print(f"[sb3]      PPO trained for {timesteps} steps — env is SB3-compatible")


if __name__ == "__main__":
    print("excavator_sim — training examples\n")
    random_rollout()
    scripted_dig()
    sb3_demo()
