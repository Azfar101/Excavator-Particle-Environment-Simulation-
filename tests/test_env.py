"""ExcavatorEnv: Gymnasium compliance, determinism, spaces, tasks."""

import numpy as np
import pytest

import excavator_sim as xs
from conftest import fast_config, motion_config


def _env(**kw):
    return xs.ExcavatorEnv(fast_config(), force_cpu=True, max_episode_steps=50, **kw)


def test_gymnasium_check_env():
    from gymnasium.utils.env_checker import check_env
    check_env(_env(), skip_render_check=True)


def test_reset_step_shapes_and_finiteness():
    env = _env()
    obs, info = env.reset(seed=0)
    assert obs.shape == env.observation_space.shape == (19 + env.cfg.heightfield_bins,)
    assert obs.dtype == np.float32 and np.isfinite(obs).all()
    obs, r, term, trunc, info = env.step(env.action_space.sample())
    assert env.observation_space.contains(obs)
    assert np.isfinite(r) and isinstance(term, bool) and isinstance(trunc, bool)
    assert "payload_mass" in info and "backend" in info


def test_reset_is_seed_deterministic():
    def rollout(seed):
        env = _env()
        o, _ = env.reset(seed=seed)
        rng = np.random.default_rng(99)
        frames = [o.copy()]
        for _ in range(8):
            o, *_ = env.step(rng.uniform(-1, 1, 3).astype(np.float32))
            frames.append(o.copy())
        return np.array(frames)
    assert np.array_equal(rollout(5), rollout(5))
    assert not np.array_equal(rollout(5), rollout(6))


def test_truncation_at_horizon():
    env = _env()
    env.reset(seed=0)
    trunc = False
    for _ in range(50):
        _, _, term, trunc, _ = env.step(np.zeros(3, np.float32))
        if trunc:
            break
    assert trunc


def test_custom_reward_fn_overrides_reward():
    env = xs.ExcavatorEnv(fast_config(), force_cpu=True, max_episode_steps=10,
                          reward_fn=lambda e, a: 42.0)
    env.reset(seed=0)
    _, r, *_ = env.step(env.action_space.sample())
    assert r == 42.0


def test_velocity_action_moves_arm():
    env = xs.ExcavatorEnv(motion_config(), force_cpu=True, max_episode_steps=10_000)
    env.reset(seed=0)
    y0 = env.arm_state["wrist_y"]
    for _ in range(25):
        env.step(np.array([-1.0, 0.5, 0.0], np.float32))  # command boom down
    assert abs(env.arm_state["wrist_y"] - y0) > 0.1


def test_bucket_cannot_pass_through_floor():
    from excavator_sim import geometry
    cfg = motion_config()
    cfg.control_mode = "velocity"
    env = xs.ExcavatorEnv(cfg, force_cpu=True, max_episode_steps=10_000)
    env.reset(seed=0)

    def lowest():
        st = env.arm_state
        pts, k = geometry.bucket_points(
            st["wrist_x"], st["wrist_y"], st["mouth_ax"], st["mouth_ay"],
            st["stick_ax"], st["stick_ay"], cfg.bucket.radius)
        return min([p[1] for p in pts] + [k[1], st["elbow_y"]])

    worst = lowest()
    for _ in range(250):                       # slam the bucket straight down
        env.step(np.array([-1.0, 1.0, 0.0], np.float32))
        worst = min(worst, lowest())
    assert worst >= -1e-3                       # never below the floor (y=0)
    assert worst < 0.1                          # but it did reach the floor


def test_boulder_option_places_one():
    env = _env()
    env.reset(seed=0, options={"boulder_xy": (6.0, 0.8)})
    assert env.ps.is_boulder[:env.ps.count].sum() == 1
    assert env.boulder["present"]
