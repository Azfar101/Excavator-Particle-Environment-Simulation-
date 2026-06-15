"""ParticleSystem: storage integrity, mass, and compaction."""

import numpy as np
import pytest

import excavator_sim as xs
from conftest import fast_config


def test_add_sets_mass_and_count():
    ps = xs.ParticleSystem(10)
    i = ps.add(1.0, 2.0, 0.05, density=2650.0, friction=0.6)
    assert i == 0 and ps.count == 1
    assert ps.mass[0] == pytest.approx(2650.0 * np.pi * 0.05 ** 2)
    assert ps.inv_mass[0] == pytest.approx(1.0 / ps.mass[0])


def test_capacity_limit():
    ps = xs.ParticleSystem(2)
    assert ps.add(0, 0, 0.05) == 0
    assert ps.add(0, 0, 0.05) == 1
    assert ps.add(0, 0, 0.05) == -1 and ps.count == 2


def test_remove_swaps_last():
    ps = xs.ParticleSystem(5)
    for k in range(3):
        ps.add(float(k), 0.0, 0.05)
    ps.remove(0)                      # particle 2 should swap into slot 0
    assert ps.count == 2
    assert ps.px[0] == pytest.approx(2.0)


def test_remove_near_preserves_boulders_and_syncs_arrays():
    ps = xs.ParticleSystem(50)
    for k in range(20):
        ps.add(k * 0.1, 1.0, 0.04, friction=0.6)
    bi = ps.add(1.0, 1.0, 0.35, density=2700.0, friction=0.7, is_boulder=True)
    n_before = ps.count
    removed = ps.remove_near(1.0, 1.0, 0.25)
    assert removed > 0 and ps.count == n_before - removed
    # The boulder survives, and every array stays the same length / in sync.
    assert ps.is_boulder[:ps.count].sum() == 1
    boul = np.where(ps.is_boulder[:ps.count])[0][0]
    assert ps.friction[boul] == pytest.approx(0.7)
    assert np.all(ps.inv_mass[:ps.count] == 1.0 / ps.mass[:ps.count])


def test_remove_boulders():
    ps = xs.ParticleSystem(10)
    ps.add(0, 0, 0.05)
    ps.add(1, 1, 0.35, is_boulder=True)
    ps.add(2, 2, 0.05)
    assert ps.remove_boulders() == 1
    assert ps.count == 2 and not ps.is_boulder[:2].any()


def test_spawn_pile_is_seed_deterministic():
    cfg = fast_config()
    a = xs.ParticleSystem(cfg.particle.max_particles)
    b = xs.ParticleSystem(cfg.particle.max_particles)
    na = xs.spawn_pile(a, cfg, np.random.default_rng(3))
    nb = xs.spawn_pile(b, cfg, np.random.default_rng(3))
    assert na == nb > 0
    assert np.array_equal(a.px[:na], b.px[:nb])
    assert np.array_equal(a.radius[:na], b.radius[:nb])
