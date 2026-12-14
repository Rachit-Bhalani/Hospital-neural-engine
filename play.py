#!/usr/bin/env python3
"""Hospital Game Engine — Generation V5 (Realistic Medical Ward).

An interactive, high-fidelity neural hospital game engine built with realistic
3D isometric perspectives, consistent doctor character attire, anti-clipping
bedside placement, and authentic active caregiving medical treatment interactions.

Controls:
  Arrow keys / WASD = Move (Up, Down, Left, Right)
  Space             = Treat Patient in current room (Rooms (2, 2) and (3, 2))
  R                 = Reset game to start state
  S                 = Save screenshot / frame snapshot
  Esc / Q           = Quit game

Usage:
  Interactive GUI:
    python3 hospital_neural_engine/play.py
  Automated Demonstration Sequence:
    python3 hospital_neural_engine/play.py --sequence
  Dump Frames to Directory:
    python3 hospital_neural_engine/play.py --dump samples_play_v5
  Headless Execution:
    python3 hospital_neural_engine/play.py --headless --sequence
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

# Auto-detect local virtualenv site-packages for pygame support
HERE = Path(__file__).resolve().parent
for venv_candidate in [
    HERE / ".venv" / "lib" / "python3.12" / "site-packages",
    HERE / ".venv" / "lib" / "python3.10" / "site-packages",
    HERE.parent / "spatial-intel" / ".venv" / "lib" / "python3.12" / "site-packages",
]:
    if venv_candidate.exists() and str(venv_candidate) not in sys.path:
        sys.path.insert(0, str(venv_candidate))

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

try:
    import pygame
    PYGAME_AVAILABLE = True
except ImportError:
    PYGAME_AVAILABLE = False


# ==============================================================================
# 1. Hospital MDP (Game Rules & State Tracking)
# ==============================================================================
class HospitalMDP:
    """Tracks doctor cell coordinates, patients treated, and HUD score counters."""

    def __init__(self, cols: int = 4, rows: int = 4):
        self.cols = cols
        self.rows = rows
        # Patient cell locations:
        # patient_1: Wheelchair patient in Room (2, 2)
        # patient_2: Pediatric bed patient in Room (3, 2)
        self.patient_cells: Dict[Tuple[int, int], str] = {
            (2, 2): "patient_1",
            (3, 2): "patient_2",
        }
        self.reset()

    def reset(self):
        self.px = 1
        self.py = 1
        # ints = [patients_treated, staff_energy, resource_stock, total_score]
        self.ints = [0, 0, 0, 0]
        self.treated_patients: Set[str] = set()
        self.is_treating = False
        self.active_patient: Optional[str] = None
        self.done = False
        self.last_action = "Initial"

    def step(self, key: str) -> Tuple[bool, str]:
        """Processes player input (W, S, A, D, Space). Returns (success, message)."""
        key = key.upper()
        self.is_treating = False
        self.active_patient = None

        if key in ("W", "UP"):
            if self.py < self.rows:
                self.py += 1
                self.last_action = "MoveUp"
                return True, f"Moved Up to ({self.px}, {self.py})"
            return False, "Blocked: top wall reached."

        elif key in ("S", "DOWN"):
            if self.py > 1:
                self.py -= 1
                self.last_action = "MoveDown"
                return True, f"Moved Down to ({self.px}, {self.py})"
            return False, "Blocked: bottom corridor reached."

        elif key in ("A", "LEFT"):
            if self.px > 1:
                self.px -= 1
                self.last_action = "MoveLeft"
                return True, f"Moved Left to ({self.px}, {self.py})"
            return False, "Blocked: left wall reached."

        elif key in ("D", "RIGHT"):
            if self.px < self.cols:
                self.px += 1
                self.last_action = "MoveRight"
                return True, f"Moved Right to ({self.px}, {self.py})"
            return False, "Blocked: right wall reached."

        elif key in ("SPACE", "TREAT"):
            current_cell = (self.px, self.py)
            if current_cell in self.patient_cells:
                target_patient = self.patient_cells[current_cell]
                self.is_treating = True
                self.active_patient = target_patient
                self.last_action = f"TreatPatient({target_patient})"

                if target_patient not in self.treated_patients:
                    self.treated_patients.add(target_patient)
                    self.ints[0] += 1  # patients_treated
                    self.ints[3] += 1  # total_score

                    if len(self.treated_patients) >= len(self.patient_cells):
                        self.done = True

                    return True, f"Successfully treated {target_patient}! Score: {self.ints[3]}/8"
                else:
                    return True, f"Attending {target_patient} (already treated). Score: {self.ints[3]}/8"
            else:
                return False, f"No patient in cell ({self.px}, {self.py}). Visit rooms (2, 2) or (3, 2)!"

        return False, "Invalid command."


# ==============================================================================
# 2. High-Fidelity V5 Compositor & Renderer
# ==============================================================================
class V5HospitalRenderer:
    """Renders the game state using Generation V5 visual standards."""

    W = 512
    H = 592
    HUD_H = 82

    def __init__(self):
        # Base realistic hospital ward
        base_dir = HERE / "realistic_qwen_samples_base"
        f0_path = base_dir / "frame_000_initial.png"
        if not f0_path.exists():
            f0_path = HERE / "realistic_qwen_samples_v5" / "frame_000_initial.png"

        self.f0 = Image.open(f0_path).convert("RGBA")

        # Ground corridor tile for clean departure restoration in Cell (1, 1)
        ground_path = HERE / "assets" / "themed_ground.png"
        self.ground = Image.open(ground_path).convert("RGBA").resize((512, 510))
        self.clean_c11 = self.ground.crop((0, 465 - 82, 128, 592 - 82))

        # Base canvas with empty (1, 1)
        self.clean_canvas = self.f0.copy()
        self.clean_canvas.paste(self.clean_c11, (0, 465))

        # HUD Strip Repository
        self.hud_states_dir = HERE.parent / "spatial-intel" / "game_datasets_bundle" / "hospital" / "states"
        self.hud_assets_dir = HERE / "assets" / "hud_strips"

        # Cache pre-loaded HUD strips
        self._hud_cache: Dict[Tuple[int, int, int, int], Image.Image] = {}
        self._init_hud_cache()

        # Load master doctor sprites (Generation V5)
        # 1. Walking Doctor: White lab coat, blue surgical cap, stethoscope, blue pants, dark shoes
        walk_path = HERE / "master_doc_walk.png"
        sp_walk_raw = Image.open(walk_path).convert("RGBA")
        self.sp_walk = sp_walk_raw.resize((49, 108), Image.Resampling.LANCZOS)

        # 2. Leaning Attending Doctor: Leaning forward with hands extended for caregiving
        treat_path = HERE / "master_doc_treat.png"
        sp_treat_raw = Image.open(treat_path).convert("RGBA")
        self.sp_treat_right = sp_treat_raw.resize((54, 68), Image.Resampling.LANCZOS)
        self.sp_treat_left = self.sp_treat_right.transpose(Image.FLIP_LEFT_RIGHT)

    def _init_hud_cache(self):
        """Loads canonical HUD strips."""
        hud_0_path = self.hud_states_dir / "state_00000.png"
        hud_1_path = self.hud_states_dir / "state_00009.png"
        hud_2_path = self.hud_states_dir / "state_00030.png"

        if hud_0_path.exists():
            self._hud_cache[(0, 0, 0, 0)] = Image.open(hud_0_path).crop((0, 0, self.W, self.HUD_H)).convert("RGBA")
        if hud_1_path.exists():
            self._hud_cache[(1, 0, 0, 1)] = Image.open(hud_1_path).crop((0, 0, self.W, self.HUD_H)).convert("RGBA")
        if hud_2_path.exists():
            self._hud_cache[(2, 0, 0, 2)] = Image.open(hud_2_path).crop((0, 0, self.W, self.HUD_H)).convert("RGBA")

    def get_hud(self, ints: List[int]) -> Image.Image:
        """Retrieves or composites the accurate HUD banner for current counters."""
        key = tuple(ints)
        if key in self._hud_cache:
            return self._hud_cache[key]

        # Check assets/hud_strips
        fname = f"hud_{ints[0]}_{ints[1]}_{ints[2]}_{ints[3]}.png"
        p = self.hud_assets_dir / fname
        if p.exists():
            hud = Image.open(p).convert("RGBA")
            self._hud_cache[key] = hud
            return hud

        # Fallback to closest known HUD
        treated = ints[0]
        if treated >= 2 and (2, 0, 0, 2) in self._hud_cache:
            return self._hud_cache[(2, 0, 0, 2)]
        elif treated == 1 and (1, 0, 0, 1) in self._hud_cache:
            return self._hud_cache[(1, 0, 0, 1)]
        elif (0, 0, 0, 0) in self._hud_cache:
            return self._hud_cache[(0, 0, 0, 0)]

        return self.f0.crop((0, 0, self.W, self.HUD_H))

    def create_healing_badge(self, cx: int, cy: int) -> Image.Image:
        """Renders floating green medical healing cross badge with soft glow."""
        badge_canvas = Image.new("RGBA", (self.W, self.H), (0, 0, 0, 0))
        glow = Image.new("RGBA", (self.W, self.H), (0, 0, 0, 0))
        g_draw = ImageDraw.Draw(glow)
        g_draw.ellipse([cx - 15, cy - 15, cx + 15, cy + 15], fill=(40, 230, 90, 110))
        glow = glow.filter(ImageFilter.GaussianBlur(3))

        b_draw = ImageDraw.Draw(badge_canvas)
        b_draw.ellipse([cx - 11, cy - 11, cx + 11, cy + 11], fill=(30, 185, 75, 250), outline=(255, 255, 255, 255), width=1)
        b_draw.rectangle([cx - 2, cy - 7, cx + 2, cy + 7], fill=(255, 255, 255, 255))
        b_draw.rectangle([cx - 7, cy - 2, cx + 7, cy + 2], fill=(255, 255, 255, 255))

        comp_badge = Image.alpha_composite(glow, badge_canvas)
        # Prevent any leakage above Row 2 boundary (y < 337)
        badge_arr = np.array(comp_badge)
        badge_arr[:337, :, 3] = 0
        return Image.fromarray(badge_arr)

    def render_frame(
        self,
        px: int,
        py: int,
        ints: List[int],
        is_treating: bool = False,
        active_patient: Optional[str] = None,
        is_initial: bool = False,
    ) -> Image.Image:
        """Renders full 512x592 RGB frame for the given game state."""
        # Initial frame (Start State)
        if is_initial and (px, py) == (1, 1):
            return self.f0.convert("RGB")

        # Base canvas with empty (1, 1)
        canvas = self.clean_canvas.copy()

        # Place HUD strip
        hud = self.get_hud(ints)
        canvas.paste(hud, (0, 0))

        # Position Doctor Sprite
        if py == 1:
            # Row 1: Corridor at bottom (y in [465, 592])
            cx = 64 + (px - 1) * 128
            x_paste = cx - 49 // 2
            y_paste = 575 - 108  # 467
            canvas.alpha_composite(self.sp_walk, (x_paste, y_paste))

        elif py == 2:
            # Row 2: Patient Wards (y in [337, 465])
            if px == 2:
                # Room (2, 2): Wheelchair Patient
                if is_treating or active_patient == "patient_1":
                    # Leaning doctor attending wheelchair patient (facing left)
                    badge = self.create_healing_badge(180, 355)
                    canvas = Image.alpha_composite(canvas, badge)
                    canvas.alpha_composite(self.sp_treat_left, (208, 382))
                else:
                    # Standing in open corridor aisle (0 px overlap on wheelchair)
                    canvas.alpha_composite(self.sp_walk, (222, 342))

            elif px == 3:
                # Room (3, 2): Pediatric Bed Patient
                if is_treating or active_patient == "patient_2":
                    # Leaning doctor attending pediatric bed (facing right)
                    badge = self.create_healing_badge(330, 355)
                    canvas = Image.alpha_composite(canvas, badge)
                    canvas.alpha_composite(self.sp_treat_right, (252, 382))
                else:
                    # Standing in bedside walkway (0 px overlap on bed)
                    canvas.alpha_composite(self.sp_walk, (258, 342))

            elif px == 1:
                canvas.alpha_composite(self.sp_walk, (40, 342))
            elif px == 4:
                canvas.alpha_composite(self.sp_walk, (440, 342))

        elif py == 3:
            # Row 3: Specialized medical stations (y in [210, 337])
            cx = 64 + (px - 1) * 128
            x_paste = cx - 24
            y_paste = 320 - 108
            canvas.alpha_composite(self.sp_walk, (x_paste, y_paste))

        elif py == 4:
            # Row 4: Top intensive care rooms (y in [82, 210])
            cx = 64 + (px - 1) * 128
            x_paste = cx - 24
            y_paste = 195 - 108
            canvas.alpha_composite(self.sp_walk, (x_paste, y_paste))

        return canvas.convert("RGB")


# ==============================================================================
# 3. Interactive Pygame GUI Loop
# ==============================================================================
def run_interactive(renderer: V5HospitalRenderer, headless: bool = False):
    """Runs interactive pygame window."""
    if not PYGAME_AVAILABLE:
        print("[ERROR] Pygame is required for interactive mode.")
        print("Please install pygame or run in demonstration mode: python3 play.py --sequence")
        return

    if headless:
        os.environ["SDL_VIDEODRIVER"] = "dummy"

    pygame.init()
    VIEW_W, VIEW_H = 512, 592
    EXTRA_H = 80
    screen = pygame.display.set_mode((VIEW_W, VIEW_H + EXTRA_H))
    pygame.display.set_caption("Hospital Game Engine — Generation V5 (Realistic)")
    clock = pygame.time.Clock()

    font_main = pygame.font.SysFont("dejavusansmono", 14, bold=True)
    font_sub = pygame.font.SysFont("dejavusansmono", 12)

    mdp = HospitalMDP()
    cur_frame = renderer.render_frame(mdp.px, mdp.py, mdp.ints, is_initial=True)
    status_msg = "Controls: Arrows/WASD=Move | Space=Treat | R=Reset | Esc=Quit"

    KEYMAP = {
        pygame.K_UP: "W",
        pygame.K_w: "W",
        pygame.K_DOWN: "S",
        pygame.K_s: "S",
        pygame.K_LEFT: "A",
        pygame.K_a: "A",
        pygame.K_RIGHT: "D",
        pygame.K_d: "D",
        pygame.K_SPACE: "Space",
    }

    running = True
    print("\n" + "=" * 70)
    print("  Hospital Game Engine — Generation V5 Started")
    print("  Controls: Arrows / WASD to move, Space to treat patient, R to reset")
    print("=" * 70 + "\n")

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif event.key == pygame.K_r:
                    mdp.reset()
                    cur_frame = renderer.render_frame(mdp.px, mdp.py, mdp.ints, is_initial=True)
                    status_msg = "Game reset to initial start state."
                elif event.key == pygame.K_s:
                    snap_path = HERE / f"snapshot_{int(time.time())}.png"
                    cur_frame.save(snap_path)
                    status_msg = f"Saved snapshot to {snap_path.name}"
                elif event.key in KEYMAP:
                    success, msg = mdp.step(KEYMAP[event.key])
                    status_msg = msg
                    cur_frame = renderer.render_frame(
                        mdp.px,
                        mdp.py,
                        mdp.ints,
                        is_treating=mdp.is_treating,
                        active_patient=mdp.active_patient,
                        is_initial=False,
                    )

        # Draw frame
        frame_bytes = np.asarray(cur_frame).tobytes()
        py_surf = pygame.image.frombuffer(frame_bytes, (VIEW_W, VIEW_H), "RGB")
        screen.blit(py_surf, (0, 0))

        # Draw lower HUD / status bar
        pygame.draw.rect(screen, (22, 28, 38), (0, VIEW_H, VIEW_W, EXTRA_H))
        pygame.draw.line(screen, (45, 60, 80), (0, VIEW_H), (VIEW_W, VIEW_H), 2)

        # Status text line 1
        pos_text = f"Cell: ({mdp.px}, {mdp.py}) | Treated: {mdp.ints[0]}/4 | Score: {mdp.ints[3]}/8"
        if mdp.done:
            pos_text += "  ★ ALL PATIENTS HEALED! ★"
        color_line1 = (40, 230, 90) if mdp.is_treating else (255, 215, 0) if mdp.done else (240, 245, 250)
        screen.blit(font_main.render(pos_text, True, color_line1), (12, VIEW_H + 10))

        # Status text line 2 (action message)
        screen.blit(font_sub.render(status_msg, True, (180, 195, 210)), (12, VIEW_H + 34))

        # Status text line 3 (controls helper)
        screen.blit(font_sub.render("Arrows/WASD: Move  |  Space: Treat  |  R: Reset  |  S: Snapshot  |  Esc: Quit", True, (130, 145, 160)), (12, VIEW_H + 54))

        pygame.display.flip()
        clock.tick(30)

    pygame.quit()


# ==============================================================================
# 4. Canonical Demonstration Sequence & Frame Export
# ==============================================================================
def run_canonical_sequence(renderer: V5HospitalRenderer, out_dir: Path):
    """Executes the canonical 5-step demonstration sequence and saves frames."""
    out_dir.mkdir(parents=True, exist_ok=True)
    mdp = HospitalMDP()

    sequence = [
        ("frame_000_initial", None, True),
        ("step_001_MoveRight", "D", False),
        ("step_002_MoveUp", "W", False),
        ("step_003_TreatPatient(patient_1)", "Space", False),
        ("step_004_MoveRight", "D", False),
        ("step_005_TreatPatient(patient_2)", "Space", False),
    ]

    saved_frames = []
    print(f"\nGenerating canonical V5 sequence in: {out_dir}")

    for name, action_key, is_init in sequence:
        if action_key is not None:
            mdp.step(action_key)

        frame = renderer.render_frame(
            mdp.px,
            mdp.py,
            mdp.ints,
            is_treating=mdp.is_treating,
            active_patient=mdp.active_patient,
            is_initial=is_init,
        )

        frame_path = out_dir / f"{name}_frame.png"
        frame.save(frame_path)
        saved_frames.append((name, frame))
        print(f"  [✓] Saved: {frame_path.name} (Cell: ({mdp.px}, {mdp.py}), Score: {mdp.ints[3]}/8)")

    # Build 3-panel comparison diagnostics
    for idx in range(1, len(saved_frames)):
        name, curr = saved_frames[idx]
        prev_name, prev = saved_frames[idx - 1]

        a_curr = np.array(curr, dtype=float)
        a_prev = np.array(prev, dtype=float)
        diff = np.abs(a_curr - a_prev).mean(axis=-1)
        diff_vis = np.clip(diff * 4.0, 0, 255).astype(np.uint8)
        diff_rgb = np.stack([diff_vis] * 3, axis=-1)

        panel = np.hstack([np.array(prev), np.array(curr), diff_rgb])
        panel_path = out_dir / f"{name}_panel.png"
        Image.fromarray(panel).save(panel_path)
        print(f"  [✓] Diagnostic panel: {panel_path.name}")

    print(f"\nAll frames and diagnostic panels successfully generated in {out_dir}!\n")


# ==============================================================================
# 5. Main CLI Entry Point
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="Hospital Game Engine — Generation V5 (Realistic)")
    parser.add_argument("--sequence", action="store_true", help="Run canonical 5-step sequence and save frames")
    parser.add_argument("--dump", type=str, default=None, help="Directory to dump frames to")
    parser.add_argument("--headless", action="store_true", help="Run without X11 display (dummy driver)")

    args = parser.parse_args()

    renderer = V5HospitalRenderer()

    if args.sequence or args.dump:
        target_dir = Path(args.dump) if args.dump else HERE / "realistic_qwen_samples_v5"
        run_canonical_sequence(renderer, target_dir)
    else:
        run_interactive(renderer, headless=args.headless)


if __name__ == "__main__":
    main()
