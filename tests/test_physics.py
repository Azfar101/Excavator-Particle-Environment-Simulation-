"""Solver: stability, determinism, and bucket interaction (CPU backend)."""

import numpy as np

import excavator_sim as xs
from excavator_sim import geometry, physics_feedback as pf
from conftest import fast_config, motion_config, small_pile


def test_pile_settles_without_exploding():
    cfg, ps = small_pile()
    solver = xs.Solver(cfg, force_cpu=True)
    assert not solver.use_cuda
    y0 = ps.py[:ps.count].mean()
    for _ in range(40):
        solver.step(ps, cfg)
    n = ps.count
    assert not np.isnan(ps.px[:n]).any() and not np.isnan(ps.py[:n]).any()
    assert np.hypot(ps.vx[:n], ps.vy[:n]).max() <= xs.SimConfig().dt * 0 + 15.0 + 1e-6
    # A loose pile settles: mean height should not rise.
    assert ps.py[:n].mean() <= y0 + 1e-6
    # Everything stays inside the domain.
    assert ps.px[:n].min() >= 0.0 and ps.px[:n].max() <= cfg.domain_width


def test_cpu_is_deterministic():
    def run():
        cfg, ps = small_pile(seed=1)
        solver = xs.Solver(cfg, force_cpu=True)
        for _ in range(25):
            solver.step(ps, cfg)
        return ps.px[:ps.count].copy(), ps.py[:ps.count].copy()
    ax, ay = run()
    bx, by = run()
    assert np.array_equal(ax, bx) and np.array_equal(ay, by)


def test_bucket_reaction_appears_on_contact():
    cfg = motion_config()
    cfg.control_mode = "position"
    env = xs.ExcavatorEnv(cfg, force_cpu=True, max_episode_steps=10_000)
    env.reset(seed=0)
    # Drive the bucket down into the bed and curl.
    contacted = False
    for _ in range(250):
        st = env.arm_state
        ax = float(np.clip(2.5 * (4.5 - st["wrist_x"]), -1, 1))
        ay = float(np.clip(2.5 * (0.5 - st["wrist_y"]), -1, 1))
        env.step(np.array([ax, ay, -0.5], np.float32))
        if env.solver.bucket_contact_count > 0:
            contacted = True
    assert contacted
    assert abs(env.solver.bucket_reaction_fx) + abs(env.solver.bucket_reaction_fy) > 0.0


def test_bucket_geometry_matches_segments():
    # The renderer points and the collider segments come from one definition.
    pts, k = geometry.bucket_points(8.0, 3.0, 1.0, 0.0, 1.0, 0.0, 1.0)
    sx0, sy0, sx1, sy1 = geometry.bucket_segments(8.0, 3.0, 1.0, 0.0, 1.0, 0.0, 1.0)
    assert (sx0[0], sy0[0]) == pts[0]          # wall P0→P1 starts at the pin
    assert (sx1[0], sy1[0]) == pts[1]
    assert (sx0[4], sy0[4]) == k               # last wall is K→P0
