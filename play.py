"""
Interactive human demo for excavator_sim.

Drives the same :class:`ExcavatorEnv` an agent would, but with a person at the
keyboard (Cartesian/position control), plus live soil tuning and soil/boulder
editing tools — useful for building scenarios and eyeballing the physics.

Run::

    python play.py

Controls
--------
  Arm:   W/A/S/D or arrows  move bucket      Q / E   curl / open bucket
  Tools: [1] add soil  [2] remove soil  [4] boulder   (left-click to apply)
  Soil:  [Tab] select parameter   mouse-wheel adjust   [P] preset mode (wheel cycles)
         [C] toggle cohesion
  Sim:   [Space] pause   [R] reset   [H] HUD/terminal   [G] grid   [Esc] quit
"""

from __future__ import annotations

import warnings

import numpy as np
import pygame

try:  # the small default scene launches few GPU blocks; silence that note
    from numba.core.errors import NumbaPerformanceWarning
    warnings.filterwarnings("ignore", category=NumbaPerformanceWarning)
except Exception:
    pass

import excavator_sim as xs
from excavator_sim.renderer import Renderer
from excavator_sim import hud as hud_mod
from excavator_sim.particles import place_boulder

_TUNABLES = ["friction", "cohesion_strength", "gravity", "youngs_modulus",
             "rolling_resistance", "density", "stall_torque"]


class Demo:
    def __init__(self, seed: int = 0):
        self.cfg = xs.SimConfig()
        self.cfg.control_mode = "position"      # Cartesian control for a human
        self.env = xs.ExcavatorEnv(self.cfg, render_mode=None, max_episode_steps=10 ** 9)
        self.renderer = Renderer(self.cfg, mode="human")
        self.env.reset(seed=seed)

        self.paused = False
        self.show_grid = True
        self.show_hud = True
        self.tool = "add"                        # add | remove | boulder
        self.preset_mode = False
        self.preset_idx = 0
        self.active_preset = None
        self.tunable_idx = 0

    # ── input ───────────────────────────────────────────────────────
    def _screen_to_world(self, sx, sy):
        return sx / self.cfg.pixels_per_meter, self.cfg.domain_height - sy / self.cfg.pixels_per_meter

    def _action_from_keys(self):
        k = pygame.key.get_pressed()
        ax = (k[pygame.K_RIGHT] or k[pygame.K_d]) - (k[pygame.K_LEFT] or k[pygame.K_a])
        ay = (k[pygame.K_UP] or k[pygame.K_w]) - (k[pygame.K_DOWN] or k[pygame.K_s])
        arot = (k[pygame.K_e]) - (k[pygame.K_q])
        return np.array([ax, ay, arot], dtype=np.float32)

    def _handle_event(self, e):
        if e.type == pygame.QUIT:
            return False
        if e.type == pygame.KEYDOWN:
            if e.key == pygame.K_ESCAPE:
                return False
            elif e.key == pygame.K_SPACE:
                self.paused = not self.paused
            elif e.key == pygame.K_r:
                self.env.reset()
            elif e.key == pygame.K_g:
                self.show_grid = not self.show_grid
            elif e.key == pygame.K_h:
                self.show_hud = not self.show_hud
            elif e.key == pygame.K_c:
                self.cfg.soil.cohesion = not self.cfg.soil.cohesion
                self.active_preset = None
            elif e.key == pygame.K_p:
                self.preset_mode = not self.preset_mode
            elif e.key == pygame.K_TAB:
                self.tunable_idx = (self.tunable_idx + 1) % len(_TUNABLES)
            elif e.key == pygame.K_1:
                self.tool = "add"
            elif e.key == pygame.K_2:
                self.tool = "remove"
            elif e.key == pygame.K_4:
                self.tool = "boulder"
        elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 1 and self.tool == "boulder":
            place_boulder(self.env.ps, self.cfg, *self._screen_to_world(*e.pos))
        elif e.type == pygame.MOUSEWHEEL:
            if self.preset_mode:
                self._cycle_preset(e.y)
            else:
                self._adjust(_TUNABLES[self.tunable_idx], e.y)
        return True

    def _apply_mouse_tool(self):
        if not pygame.mouse.get_pressed()[0]:
            return
        wx, wy = self._screen_to_world(*pygame.mouse.get_pos())
        if self.tool == "add":
            pp, soil = self.cfg.particle, self.cfg.soil
            for _ in range(20):
                r = np.random.uniform(pp.radius_min, pp.radius_max)
                ox = np.clip(wx + np.random.uniform(-0.15, 0.15), r, self.cfg.domain_width - r)
                oy = np.clip(wy + np.random.uniform(-0.15, 0.15), r, self.cfg.domain_height - r)
                self.env.ps.add(ox, oy, r, density=pp.density, friction=soil.friction)
        elif self.tool == "remove":
            self.env.ps.remove_near(wx, wy, 0.3)

    def _cycle_preset(self, direction):
        self.preset_idx = (self.preset_idx + direction) % len(xs.SOIL_PRESETS)
        preset = xs.SOIL_PRESETS[self.preset_idx]
        preset.apply(self.cfg)
        self.active_preset = preset.name

    def _adjust(self, name, d):
        self.active_preset = None
        s = self.cfg.soil
        if name == "friction":
            s.friction = float(np.clip(s.friction + d * 0.05, 0.0, 2.0))
        elif name == "cohesion_strength":
            s.cohesion_strength = float(np.clip(s.cohesion_strength + d * 10.0, 0.0, 400.0))
        elif name == "gravity":
            s.gravity = float(np.clip(s.gravity + d * 0.5, 0.5, 30.0))
        elif name == "youngs_modulus":
            s.youngs_modulus = float(np.clip(s.youngs_modulus * (1.5 if d > 0 else 1 / 1.5), 1e4, 1e9))
        elif name == "rolling_resistance":
            s.rolling_resistance = float(np.clip(s.rolling_resistance + d * 0.05, 0.0, 1.0))
        elif name == "density":
            self.cfg.particle.density = float(np.clip(self.cfg.particle.density * (1.2 if d > 0 else 1 / 1.2), 500.0, 5000.0))
        elif name == "stall_torque":
            cur = self.env.arm.stall_torque[0]
            self.env.arm.stall_torque[0] = float(np.clip(cur + d * 25_000.0, 50_000.0, 1_500_000.0))

    # ── HUD ─────────────────────────────────────────────────────────
    def _hud_lines(self, fps):
        st = self.env.arm_state
        scoop = "SCOOP" if st["wrist_angle"] < -0.35 else "POUR"
        lines = [
            f"FPS {fps:3.0f}  particles {self.env.ps.count}  "
            f"backend {'CUDA' if self.env.solver.use_cuda else 'CPU'}  "
            f"{'PAUSED' if self.paused else 'RUN'}",
            f"Arm WASD/QE  wrist ({st['wrist_x']:4.1f},{st['wrist_y']:4.1f})  "
            f"bucket {np.degrees(st['wrist_angle']):+4.0f}deg [{scoop}]  "
            f"payload {self.env.payload_mass:5.0f}kg",
            f"Tool [{self.tool}]  [1]add [2]remove [4]boulder   "
            f"[Space]pause [R]reset [G]grid [H]hud",
        ]
        s = self.cfg.soil
        vals = {
            "friction": f"{s.friction:.2f}", "cohesion_strength": f"{s.cohesion_strength:.0f}",
            "gravity": f"{s.gravity:.1f}", "youngs_modulus": f"{s.youngs_modulus:.0e}",
            "rolling_resistance": f"{s.rolling_resistance:.2f}",
            "density": f"{self.cfg.particle.density:.0f}",
            "stall_torque": f"{self.env.arm.stall_torque[0] / 1000:.0f}kN·m",
        }
        if self.preset_mode:
            lines.append(f">>> PRESET MODE (wheel cycles): {xs.SOIL_PRESETS[self.preset_idx].name}")
        else:
            sel = _TUNABLES[self.tunable_idx]
            params = "  ".join((">>" if nm == sel else "  ") + f"{nm}={vals[nm]}" for nm in _TUNABLES)
            lines.append("[Tab]/wheel: " + params)
        lines.append(f"cohesion {'ON' if s.cohesion else 'OFF'} [C]"
                     + (f"   preset: {self.active_preset}" if self.active_preset else ""))
        return lines

    # ── loop ────────────────────────────────────────────────────────
    def run(self):
        running = True
        while running:
            for e in pygame.event.get():
                running = self._handle_event(e)
                if not running:
                    break
            if not running:
                break

            self._apply_mouse_tool()
            if not self.paused:
                self.env.step(self._action_from_keys())

            fps = self.renderer.clock.get_fps()
            hud_lines = self._hud_lines(fps) if self.show_hud else None
            if not self.show_hud:
                print(hud_mod.state_dict(self.env, fps), flush=True)
            self.renderer.draw(self.env.ps, self.env.arm_state,
                               contact_torques=self.env.contact_torques,
                               hud_lines=hud_lines, show_grid=self.show_grid)
        self.renderer.close()


def main():
    print("First frame may be slow (Numba JIT compilation)...")
    Demo().run()


if __name__ == "__main__":
    main()
