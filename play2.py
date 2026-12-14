"""Hospital Ground Truth Game Engine.

Runs interactively using exact ground-truth simulator frames for all moves
(no diffusion model, no VAE, no GPU required).

  arrow keys  = move (W/A/S/D -> up/left/down/right)
  space       = act on object in current cell (treat patient / etc.)
  R           = reset,   Esc = quit

Usage:
    python3 play2.py
"""
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pygame
from PIL import Image

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
VIEW = 560


# ---- MDP: hospital rules (from RDDL, minimal) --------------------------------
class HospitalMDP:
    """Tracks player cell + HUD counters. Rules derived from the RDDL."""
    def __init__(self):
        self.grid = json.load(open(ASSETS / "meta.json"))["grid"]  # [cols, rows]
        self.reset()

    def reset(self):
        self.px, self.py = 1, 1
        # ints = [patient_treated, staff_energy, resource_stock, total_score]
        self.ints = [0, 0, 0, 0]
        # patient cells (RDDL): patient_1@(2,2), patient_2@(3,2)
        self.patient_cells = {(2, 2), (3, 2)}
        self.done = False

    def step(self, key):
        """key in W/A/S/D/Space. Returns (action_id, effects_dict) or None if noop."""
        cols, rows = self.grid
        moved = None
        if key == "W" and self.py < rows:
            moved = ([self.px, self.py], [self.px, self.py + 1]); self.py += 1
        elif key == "S" and self.py > 1:
            moved = ([self.px, self.py], [self.px, self.py - 1]); self.py -= 1
        elif key == "A" and self.px > 1:
            moved = ([self.px, self.py], [self.px - 1, self.py]); self.px -= 1
        elif key == "D" and self.px < cols:
            moved = ([self.px, self.py], [self.px + 1, self.py]); self.px += 1
        elif key == "Space" and (self.px, self.py) in self.patient_cells:
            if self.ints[3] < 8:                      # treat -> +1 treated, +1 score
                before = list(self.ints)
                self.ints[0] += 1; self.ints[3] += 1
                if self.ints[3] >= 8:
                    self.done = True
                return 4, {"moved_player": None, "target": "patient_1",
                           "int_changes": {"patient_treated": [before[0], self.ints[0]],
                                           "total_score": [before[3], self.ints[3]]},
                           "completed_object": "patient_1", "hidden_object": None,
                           "bool_flips": []}
            return None
        else:
            return None                               # blocked / invalid
        act = {"W": 0, "S": 1, "A": 2, "D": 3}[key]
        return act, {"moved_player": {"from": moved[0], "to": moved[1]},
                     "int_changes": {}, "completed_object": None,
                     "hidden_object": None, "bool_flips": []}


# ---- Compositor: clean ground-truth frame from MDP state ---------------------
def rddl_positions():
    inst = next((ASSETS / "source").glob("*instance*.rddl")).read_text()
    pos = {}
    for m in re.finditer(r"(\w+?)-([xy])\((\w+),\s*[xy](\d+)\)", inst):
        _, axis, obj, idx = m.group(1), m.group(2), m.group(3), int(m.group(4))
        pos.setdefault(obj, {})[axis] = idx
    return {o: (xy["x"], xy["y"]) for o, xy in pos.items() if "x" in xy and "y" in xy}


def load_geom_local():
    return json.loads((ASSETS / "geometry.json").read_text())


class Compositor:
    def __init__(self):
        self.geom = load_geom_local()
        self.pos = rddl_positions()
        self.ref = Image.open(ASSETS / "state_ref.png").convert("RGBA")
        self.W, self.H = self.ref.size
        self.hud_h = 82
        self.ground = Image.open(ASSETS / "themed_ground.png").convert("RGBA")
        self.cell_px = int(abs(self.geom["cell"][0]) * 0.62)

    def cell_center(self, col, row):
        ox, oy = self.geom["origin"]; cw, ch = self.geom["cell"]
        return ox + (col - 1) * cw, oy + (row - 1) * ch

    def _paste(self, canvas, sprite, cx, cy):
        sp = Image.open(sprite).convert("RGBA")
        s = self.cell_px / sp.width
        w, h = int(sp.width * s), int(sp.height * s)
        sp = sp.resize((w, h), Image.LANCZOS)
        canvas.alpha_composite(sp, (int(cx - w / 2), int(cy - h * 0.6)))

    def frame(self, px, py, ints, hidden=()):
        canvas = Image.new("RGBA", (self.W, self.H))
        # HUD strip matching the counters
        hp = ASSETS / "hud_strips" / ("hud_" + "_".join(map(str, ints)) + ".png")
        hud = Image.open(hp).convert("RGBA") if hp.exists() else self.ref.crop((0, 0, self.W, self.hud_h)).convert("RGBA")
        canvas.paste(hud, (0, 0))
        canvas.paste(self.ground.resize((self.W, self.H - self.hud_h)).convert("RGBA"), (0, self.hud_h))
        player_obj = next((o for o in self.pos if "player" in o), None)
        for obj, (c, r) in self.pos.items():
            if obj == player_obj or obj in hidden:
                continue
            sp = ASSETS / "sprites" / f"{obj}.png"
            if sp.exists():
                self._paste(canvas, sp, *self.cell_center(c, r))
        if player_obj:
            self._paste(canvas, ASSETS / "sprites" / f"{player_obj}.png", *self.cell_center(px, py))
        return canvas.convert("RGB")


# ---- Pygame loop -------------------------------------------------------------
def main():
    print("Initializing Hospital Engine (Ground Truth)...")
    comp = Compositor()
    mdp = HospitalMDP()

    pygame.init()
    screen = pygame.display.set_mode((VIEW, VIEW + 40))
    pygame.display.set_caption("Hospital Neural Engine (Ground Truth)")
    font = pygame.font.SysFont("dejavusansmono", 15)
    clock = pygame.time.Clock()

    def render_current():
        return comp.frame(mdp.px, mdp.py, mdp.ints)

    # initial frame = ground-truth start state
    cur_img = render_current()
    status = "arrows=move  space=treat  R=reset  Esc=quit"
    KEYMAP = {pygame.K_UP: "W", pygame.K_DOWN: "S", pygame.K_LEFT: "A",
              pygame.K_RIGHT: "D", pygame.K_SPACE: "Space"}

    running = True
    while running:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                running = False
            elif e.type == pygame.KEYDOWN:
                if e.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif e.key == pygame.K_r:
                    mdp.reset()
                    cur_img = render_current()
                    status = "reset"
                elif e.key in KEYMAP:
                    res = mdp.step(KEYMAP[e.key])
                    if res is None:
                        status = "blocked / no action here"
                    else:
                        t0 = time.time()
                        cur_img = comp.frame(mdp.px, mdp.py, mdp.ints)
                        dt = time.time() - t0
                        status = (f"score {mdp.ints[3]}/8   rendered in {dt*1000:.1f}ms (ground truth)"
                                  + ("   YOU WIN!" if mdp.done else ""))

        # draw
        surf = pygame.image.frombuffer(
            np.asarray(cur_img.convert("RGB").resize((VIEW, VIEW))).tobytes(),
            (VIEW, VIEW), "RGB")
        screen.fill((17, 24, 33))
        screen.blit(surf, (0, 0))
        screen.blit(font.render(status, True, (231, 238, 245)), (8, VIEW + 12))
        pygame.display.flip()
        clock.tick(30)

    pygame.quit()


if __name__ == "__main__":
    main()

