"""Shared pytest helpers."""

import numpy as np

import excavator_sim as xs


def fast_config():
    """A small, CPU-friendly config so tests run quickly and deterministically."""
    cfg = xs.SimConfig()
    cfg.use_gpu = False
    cfg.sub_steps = 5
    cfg.spawn.target_count = 120
    cfg.heightfield_bins = 8
    return cfg


def motion_config():
    """Full-timestep config (real per-step arm motion) with a diggable bed.

    ``fast_config`` shrinks ``sub_steps`` for speed, which also shrinks how far
    the arm travels per env step; tests that need the arm to actually move or
    reach the soil use this instead.
    """
    cfg = xs.SimConfig()
    cfg.use_gpu = False
    cfg.spawn.target_count = 400      # a few rows deep — reachable by the bucket
    cfg.heightfield_bins = 8
    return cfg


def small_pile(cfg=None, seed=0):
    """A spawned particle system on a small config."""
    cfg = cfg or fast_config()
    ps = xs.ParticleSystem(cfg.particle.max_particles)
    xs.spawn_pile(ps, cfg, np.random.default_rng(seed))
    return cfg, ps
