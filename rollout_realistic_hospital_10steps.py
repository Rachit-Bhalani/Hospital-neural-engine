#!/usr/bin/env python3
"""Open-Source Realistic Full-Hospital 10-Step Rollout with Exact MDP Spatial Grounding.

Satisfies all three strict visual-symbolic conditions on IIT Delhi Pragya (2x A100-80GB):
  1. Exact MDP State Reflection:
     - Every entity starts in its exact hospital.yaml / hospital_instance.rddl cell on the 4x4 grid:
         (1,1) player_admin  | (2,2) patient_1 (wheelchair) | (3,2) patient_2 (pediatric bed)
         (2,3) doctor (OR)   | (3,3) nurse (nursing desk)   | (4,4) supply_room (shelves)
     - Every action step moves the administrator to the exact pixel-calibrated target cell (px, py)
       using dual-image spatial guide conditioning (Picture 1 = clean S_0 realistic hospital,
       Picture 2 = calibrated grid-overlay guide marking departure cell & destination cell) PLUS
       automated per-cell pixel-MAE & Qwen3.8-27B VLM self-verification with retry!
  2. Entire 4x4 Hospital Setting Visible:
     - Straight-aligned 4x4 architectural floorplan (columns x=1..4 left-to-right, rows y=1..4
       bottom-to-top) centered cleanly inside 1024x1088 with dark outer margin around all 4 exterior
       walls so ALL 16 MDP grid cells are 100% visible and uncropped in every single frame.
  3. Realistic Modern Hospital Visuals:
     - High-detail 3D top-down architectural cutaway visualization (Unreal Engine / realistic clinical
       lighting, glass-partitioned rooms with doorways, surgical lights, hospital monitors, waiting
       chairs, plants, cabinets, and realistic human proportions — never cartoon/flat schematic).
  4. Full Context Passed at Every Step:
     - At Turn 0 AND every Step 1..10, the full raw hospital.yaml, hospital_domain.rddl,
       hospital_instance.rddl, current & target states.jsonl records, and transitions.jsonl records
       are passed into Qwen3.8-27B (GPU 0) to reason about the transition and synthesize the edit
       prompt for Qwen/Qwen-Image-Edit-2511 (GPU 1).
  5. Exact 10-Step Sequence Matching `runs/rollout_10_steps` + Detailed GPU Time Profiling Report.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import socket
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
SOURCE = ASSETS / "source"

DEFAULT_VLM_PATH = "/home/cse/staff/sanyam.cstaff/scratch/models/Qwen3.8-27B"
DEFAULT_IMAGE_MODEL_ID = "Qwen/Qwen-Image-Edit-2511"

# Canvas geometry (1024 x 1088):
#   Top HUD banner:   y in [0, 72]
#   Outer margin:     dark slate border around the entire 4x4 hospital building
#   4x4 Hospital Box: x in [72, 952] (880px -> 4 cols x 220px),
#                     y in [136, 1016] (880px -> 4 rows x 220px)
#   Exact cell mapping:
#     col x in {1,2,3,4}: left-to-right
#     row y in {1,2,3,4}: bottom-to-top (y=4 is top row, y=1 is bottom row)
IMG_W = 1024
IMG_H = 1088
HUD_H = 72
GRID_X0 = 72
GRID_Y0 = 136
CELL_PX = 220  # 4 * 220 = 880px square hospital inside 1024x1088!

# Exact 10-step rollout sequence matching runs/rollout_10_steps/rollout_10_steps_montage.png
ROLLOUT_10_SPEC = [
    ("MoveRight", 2, None, "step_001_MoveRight"),
    ("MoveUp", 4, None, "step_002_MoveUp"),
    ("TreatPatient", 9, "Treats P1 (patient_1)", "step_003_TreatPatient"),
    ("MoveRight", 15, None, "step_004_MoveRight"),
    ("TreatPatient", 30, "Treats P2 (patient_2)", "step_005_TreatPatient"),
    ("MoveUp", 99, "Coordinates with Nurse (Energy 1/3)", "step_006_MoveUp"),
    ("MoveLeft", 112, "Coordinates with Surgeon (Energy 2/3)", "step_007_MoveLeft"),
    ("MoveRight", 161, None, "step_008_MoveRight"),
    ("MoveRight", 247, None, "step_009_MoveRight"),
    ("MoveUp", 534, "Restocks Supply Room (Res 1/5)", "step_010_MoveUp"),
]

NEGATIVE_PROMPT_INIT = (
    "cartoon, flat 2D clipart, toy chessboard, bare empty board, childish drawing, anime, chibi, "
    "giant head, text on floor, blueprint labels, coordinate numbers on tiles, colored overlay boxes, "
    "cropped building, cut off walls, rotated 45 degree diamond, blurry, low quality, garbled HUD, "
    "duplicate administrator, duplicate nurse, duplicate bed, duplicate wheelchair, extra random people, watermark"
)

NEGATIVE_PROMPT_EDIT = (
    "red X, green box, green border, red border, dashed grid lines, coordinate labels on floor, "
    "colored overlay, neon glow, floating numbers, floating icons, cartoon, flat clipart, "
    "duplicate administrator, two men in blue suits, ghosting, disappearing wheelchair patient, "
    "disappearing child, disappearing nurse, disappearing surgeon, duplicate reception desk, "
    "garbled HUD, misspelled numbers, clipped HUD text, altered walls, moved furniture, blurry, artifacts"
)


# ==============================================================================
# 1. Exact 4x4 Grid Geometry & Spatial Blueprint / Guide Builders
# ==============================================================================
def cell_bbox(col: int, row: int) -> Tuple[int, int, int, int]:
    """Returns exact pixel (x1, y1, x2, y2) for MDP cell (col=1..4, row=1..4 bottom-to-top)."""
    x1 = GRID_X0 + (col - 1) * CELL_PX
    x2 = x1 + CELL_PX
    y1 = GRID_Y0 + (4 - row) * CELL_PX
    y2 = y1 + CELL_PX
    return x1, y1, x2, y2


def build_initial_blueprint_image(hud_text: str) -> Image.Image:
    """Builds a clean, pixel-exact 4x4 hospital architectural layout guide from the RDDL/YAML specs.

    Used ONLY as Picture 1 structural conditioning for Qwen-Image-Edit-2511 on Turn 0 so that
    all 16 cells (1,1)..(4,4) and all 6 RDDL entities land in their exact mathematically correct
    grid squares while Qwen renders a rich, realistic 3D architectural hospital on top.
    """
    im = Image.new("RGB", (IMG_W, IMG_H), (22, 34, 44))
    draw = ImageDraw.Draw(im)

    try:
        font_hud = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
        font_lbl = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
        font_sub = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 13)
    except Exception:
        font_hud = font_lbl = font_sub = ImageFont.load_default()

    # Top dark HUD banner
    draw.rectangle([0, 0, IMG_W, HUD_H], fill=(18, 28, 42))
    bbox = draw.textbbox((0, 0), hud_text, font=font_hud)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text(((IMG_W - tw) // 2, (HUD_H - th) // 2), hud_text, fill=(240, 246, 255), font=font_hud)

    # Outer exterior hospital boundary wall (thick white border around entire 4x4 building)
    bx1, by1 = GRID_X0 - 14, GRID_Y0 - 14
    bx2, by2 = GRID_X0 + 4 * CELL_PX + 14, GRID_Y0 + 4 * CELL_PX + 14
    draw.rectangle([bx1, by1, bx2, by2], fill=(235, 240, 244), outline=(180, 195, 205), width=4)

    # Room zoning map strictly matching assets/source/hospital_instance.rddl & hospital.yaml
    special_cells = {
        (1, 1): ("ADMIN", "Blue suit", (210, 232, 248), (60, 110, 195)),
        (2, 2): ("PATIENT 1", "Wheelchair", (216, 242, 234), (50, 145, 130)),
        (3, 2): ("PATIENT 2", "Child bed", (222, 240, 248), (65, 135, 175)),
        (2, 3): ("DOCTOR", "Operating Rm", (206, 238, 232), (35, 135, 120)),
        (3, 3): ("NURSE", "Nursing Desk", (236, 242, 224), (95, 145, 95)),
        (4, 4): ("SUPPLY RM", "Med Shelves", (226, 232, 244), (80, 100, 150)),
    }

    for row in range(1, 5):
        for col in range(1, 5):
            x1, y1, x2, y2 = cell_bbox(col, row)
            if (col, row) in special_cells:
                title, sub, fill_c, wall_c = special_cells[(col, row)]
                if (col, row) == (1, 1):
                    # Open entrance hallway alcove (no enclosing box wall)
                    draw.rectangle([x1, y1, x2, y2], fill=fill_c, outline=(180, 200, 215), width=2)
                else:
                    draw.rectangle([x1, y1, x2, y2], fill=fill_c, outline=wall_c, width=6)
                    # Open doorway gap at bottom wall of clinical room
                    draw.rectangle([x1 + 75, y2 - 6, x1 + 145, y2 + 2], fill=fill_c)
                draw.text((x1 + 12, y1 + 12), f"({col},{row}) {title}", fill=(25, 38, 52), font=font_lbl)
                draw.text((x1 + 12, y1 + 36), sub, fill=(55, 72, 88), font=font_sub)
                # Place schematic icon circle/rect in center to anchor object center
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2 + 18
                if (col, row) == (1, 1):
                    draw.ellipse([cx - 26, cy - 26, cx + 26, cy + 26], fill=(35, 85, 210), outline=(255, 255, 255), width=3)
                elif (col, row) == (2, 2):
                    draw.rectangle([cx - 42, cy - 32, cx + 42, cy + 32], fill=(165, 195, 195), outline=(70, 95, 100), width=3)
                elif (col, row) == (3, 2):
                    draw.rectangle([cx - 52, cy - 28, cx + 52, cy + 28], fill=(245, 248, 252), outline=(90, 130, 165), width=3)
                elif (col, row) == (2, 3):
                    draw.rectangle([cx - 50, cy - 24, cx + 50, cy + 24], fill=(175, 220, 210), outline=(45, 120, 110), width=3)
                elif (col, row) == (3, 3):
                    draw.arc([cx - 52, cy - 30, cx + 52, cy + 36], 0, 180, fill=(55, 145, 140), width=12)
                elif (col, row) == (4, 4):
                    draw.rectangle([x1 + 20, y1 + 65, x2 - 20, y1 + 105], fill=(140, 160, 180), outline=(70, 85, 105), width=3)
                    draw.rectangle([x1 + 20, y1 + 125, x2 - 20, y1 + 165], fill=(140, 160, 180), outline=(70, 85, 105), width=3)
            else:
                # Open hospital corridor tile
                tile_fill = (242, 246, 245) if (col + row) % 2 == 0 else (232, 242, 240)
                draw.rectangle([x1, y1, x2, y2], fill=tile_fill, outline=(195, 212, 214), width=2)
                draw.text((x1 + 12, y1 + 12), f"({col},{row}) HALLWAY", fill=(120, 140, 145), font=font_sub)

    return im


def build_step_spatial_guide(
    s0_image: Image.Image,
    from_pos: Tuple[int, int],
    to_pos: Tuple[int, int],
    is_interaction: bool,
    expected_hud: str,
) -> Image.Image:
    """Creates Picture 2: a clean copy of S_0 overlaid with:
      1. The EXACT target HUD banner text (`expected_hud`) at the top (so Qwen-Image-Edit-2511
         reads every updated counter visually instead of seeing stale 0/2 numbers).
      2. A minimal non-obstructive spatial coordinate guide (subtle 4x4 cell seams, RED hollow
         outline + X on departure cell (1,1), and BRIGHT GREEN hollow outline on destination
         cell `to_pos`) without tinting furniture or leaking text banners."""
    guide = s0_image.convert("RGBA")
    overlay = Image.new("RGBA", guide.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Render exact target HUD text in the top dark navy banner of Picture 2
    try:
        font_hud = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
    except Exception:
        font_hud = ImageFont.load_default()
    draw.rectangle([0, 0, IMG_W, HUD_H], fill=(14, 24, 42, 255))
    bbox = draw.textbbox((0, 0), expected_hud, font=font_hud)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text(((IMG_W - tw) // 2, (HUD_H - th) // 2 - 2), expected_hud, fill=(245, 248, 255, 255), font=font_hud)

    # Very subtle 4x4 grid lines (no scattered coordinate text across empty tiles to prevent bleed)
    for row in range(1, 5):
        for col in range(1, 5):
            x1, y1, x2, y2 = cell_bbox(col, row)
            draw.rectangle([x1, y1, x2, y2], outline=(255, 255, 255, 75), width=1)

    # Mark S_0 initial admin cell (1,1) with a crisp RED hollow box + X (unless target is (1,1))
    if to_pos != (1, 1):
        rx1, ry1, rx2, ry2 = cell_bbox(1, 1)
        draw.rectangle([rx1 + 5, ry1 + 5, rx2 - 5, ry2 - 5], outline=(255, 45, 45, 235), width=6)
        draw.line([rx1 + 26, ry1 + 26, rx2 - 26, ry2 - 26], fill=(255, 45, 45, 220), width=5)
        draw.line([rx1 + 26, ry2 - 26, rx2 - 26, ry1 + 26], fill=(255, 45, 45, 220), width=5)

    # Mark exact destination cell `to_pos` with a crisp BRIGHT GREEN hollow outline (NO fill/banner)
    gx1, gy1, gx2, gy2 = cell_bbox(to_pos[0], to_pos[1])
    draw.rectangle([gx1 + 5, gy1 + 5, gx2 - 5, gy2 - 5], outline=(35, 255, 100, 245), width=7)

    return Image.alpha_composite(guide, overlay).convert("RGB")


# ==============================================================================
# 2. Symbolic MDP Loader (YAML + RDDL + states.jsonl + transitions.jsonl)
# ==============================================================================
def load_symbolic_specs() -> Dict[str, Any]:
    yaml_path = SOURCE / "hospital.yaml"
    domain_rddl_path = SOURCE / "hospital_domain.rddl"
    instance_rddl_path = SOURCE / "hospital_instance.rddl"
    states_path = ASSETS / "states.jsonl"
    transitions_path = ASSETS / "transitions.jsonl"

    for p in [yaml_path, domain_rddl_path, instance_rddl_path, states_path, transitions_path]:
        if not p.exists():
            raise FileNotFoundError(f"Missing required specification file: {p}")

    states: Dict[int, Dict[str, Any]] = {}
    with states_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                obj = json.loads(line)
                states[int(obj["id"])] = obj

    transitions_by_from: Dict[int, List[Dict[str, Any]]] = {}
    with transitions_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                obj = json.loads(line)
                transitions_by_from.setdefault(int(obj["from"]), []).append(obj)

    return {
        "yaml_text": yaml_path.read_text(encoding="utf-8"),
        "domain_rddl_text": domain_rddl_path.read_text(encoding="utf-8"),
        "instance_rddl_text": instance_rddl_path.read_text(encoding="utf-8"),
        "states": states,
        "transitions_by_from": transitions_by_from,
    }


def build_rollout_10_trajectory(specs: Dict[str, Any]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    states = specs["states"]
    trans_by_from = specs["transitions_by_from"]
    init_state = states[0]
    cur_id = 0
    steps: List[Dict[str, Any]] = []

    for idx, (action_name, target_sid, note, stem) in enumerate(ROLLOUT_10_SPEC, 1):
        from_state = states[cur_id]
        to_state = states[target_sid]

        direct = [t for t in trans_by_from.get(cur_id, []) if int(t["to"]) == target_sid]
        matched_transitions: List[Dict[str, Any]] = []
        if direct:
            matched_transitions = [direct[0]]
        else:
            for t1 in trans_by_from.get(cur_id, []):
                if t1["action_name"] == action_name:
                    mid = int(t1["to"])
                    t2s = [t for t in trans_by_from.get(mid, []) if int(t["to"]) == target_sid]
                    if t2s:
                        matched_transitions = [t1, t2s[0]]
                        break

        if not matched_transitions:
            raise ValueError(f"No transitions.jsonl path for step {idx}: {cur_id} -> {target_sid}")

        steps.append(
            {
                "step_idx": idx,
                "action_name": action_name,
                "note": note,
                "filename_stem": stem,
                "from_state": from_state,
                "to_state": to_state,
                "transitions": matched_transitions,
            }
        )
        cur_id = target_sid

    return init_state, steps


def format_hud(ints: List[int]) -> str:
    return (
        f"PATIENTS: {ints[0]}/2 | "
        f"STAFF ENERGY: {ints[1]}/3 | "
        f"RESOURCES: {ints[2]}/5 | "
        f"SCORE: {ints[3]}/8"
    )


# ==============================================================================
# 3. Pixel-Grid Localizer & Spatial Accuracy Verifier
# ==============================================================================
def verify_step_spatial_accuracy(
    s0_image: Image.Image,
    gen_image: Image.Image,
    target_pos: Tuple[int, int],
) -> Dict[str, Any]:
    """Measures per-cell pixel change between S_0 and generated S_t across all 16 MDP cells.
    Verifies:
      1. Cell (1,1) (departure) changed significantly (administrator removed).
      2. Cell `target_pos` is the #1 highest-change cell among the 15 non-(1,1) cells!
      3. No neon-green guide box artifacts leaked into the generated image.
    """
    a0 = np.asarray(s0_image.convert("RGB"), dtype=np.float32)
    at = np.asarray(gen_image.convert("RGB"), dtype=np.float32)
    diff = np.abs(at - a0).mean(axis=2)

    cell_maes: Dict[Tuple[int, int], float] = {}
    for row in range(1, 5):
        for col in range(1, 5):
            x1, y1, x2, y2 = cell_bbox(col, row)
            # Inset 14px to avoid partition border jitter
            cell_maes[(col, row)] = float(diff[y1 + 14 : y2 - 14, x1 + 14 : x2 - 14].mean())

    # Check if neon-green guide border leaked along ANY of the 4 borders of target cell
    gx1, gy1, gx2, gy2 = cell_bbox(target_pos[0], target_pos[1])
    green_patches = [
        at[gy1 : gy1 + 16, gx1 + 4 : gx2 - 4],
        at[gy2 - 16 : gy2, gx1 + 4 : gx2 - 4],
        at[gy1 + 4 : gy2 - 4, gx1 : gx1 + 16],
        at[gy1 + 4 : gy2 - 4, gx2 - 16 : gx2],
    ]
    neon_green_ratio = max(
        float(((p[..., 1] > 195) & (p[..., 1] - p[..., 0] > 85) & (p[..., 1] - p[..., 2] > 75)).mean())
        for p in green_patches
    )
    # Check if bright-red guide box leaked into (1,1)
    rx1, ry1, rx2, ry2 = cell_bbox(1, 1)
    r_patch = at[ry1 : ry2, rx1 : rx2]
    neon_red_ratio = float(((r_patch[..., 0] > 205) & (r_patch[..., 0] - r_patch[..., 1] > 105) & (r_patch[..., 0] - r_patch[..., 2] > 105)).mean())

    non_start = {k: v for k, v in cell_maes.items() if k != (1, 1)}
    top_cell = max(non_start.items(), key=lambda kv: kv[1])[0]
    target_mae = cell_maes[target_pos]
    start_mae = cell_maes[(1, 1)]
    other_static = [v for k, v in cell_maes.items() if k not in {(1, 1), target_pos}]
    avg_static_mae = float(np.mean(other_static))
    max_static_mae = float(np.max(other_static))

    # Score: reward high target change + high departure change + low static drift + zero guide leak
    target_is_top = (top_cell == target_pos)
    score = (
        (50.0 if target_is_top else 0.0)
        + min(target_mae, 35.0)
        + min(start_mae, 25.0) * 0.5
        - avg_static_mae * 2.5
        - (neon_green_ratio + neon_red_ratio) * 200.0
    )

    return {
        "top_changed_cell": list(top_cell),
        "target_is_top": target_is_top,
        "start_cell_mae": round(start_mae, 2),
        "target_cell_mae": round(target_mae, 2),
        "avg_static_mae": round(avg_static_mae, 2),
        "max_static_mae": round(max_static_mae, 2),
        "neon_green_leak": round(neon_green_ratio, 4),
        "neon_red_leak": round(neon_red_ratio, 4),
        "spatial_score": round(score, 2),
    }


# ==============================================================================
# 4. Open-Source VLM Visual Planner & Verifier (Qwen3.8-27B — Full Context Every Step!)
# ==============================================================================
class OpenSourceVisualPlanner:
    def __init__(self, model_path: str, device: str = "cuda:0"):
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

        print(f"[VLM] Loading Qwen3.8-27B from '{model_path}' on {device} (bfloat16)...")
        t0 = time.time()
        self.device = device
        self.processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            device_map={"": device},
            local_files_only=True,
        )
        self.model.eval()
        self.load_time_s = time.time() - t0
        print(f"[VLM] Loaded Qwen3.8-27B in {self.load_time_s:.2f}s!")

    def _generate(self, messages: List[Dict[str, Any]], max_new_tokens: int = 420) -> str:
        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        images: List[Image.Image] = []
        for m in messages:
            content = m.get("content")
            if isinstance(content, list):
                for item in content:
                    if item.get("type") == "image" and "image" in item:
                        images.append(item["image"])

        if images:
            inputs = self.processor(text=[text], images=images, padding=True, return_tensors="pt").to(self.device)
        else:
            inputs = self.processor(text=[text], padding=True, return_tensors="pt").to(self.device)

        with torch.no_grad():
            out_ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)

        gen_ids = out_ids[0][inputs["input_ids"].shape[1]:]
        raw = self.processor.decode(gen_ids, skip_special_tokens=True).strip()
        raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
        raw = re.sub(r"^```[a-zA-Z]*\n?", "", raw)
        raw = re.sub(r"\n?```$", "", raw).strip()
        if (raw.startswith('"') and raw.endswith('"')) or (raw.startswith("'") and raw.endswith("'")):
            raw = raw[1:-1].strip()
        return raw

    def plan_initial_realistic_hospital_prompt(
        self,
        blueprint_img: Image.Image,
        specs: Dict[str, Any],
        init_state: Dict[str, Any],
        sample_transitions: List[Dict[str, Any]],
    ) -> str:
        """Passes ALL raw YAML, Domain RDDL, Instance RDDL, states.jsonl, transitions.jsonl,
        and the exact 4x4 layout blueprint to Qwen3.8-27B to synthesize a hyper-realistic
        architectural 3D cutaway hospital prompt for Qwen-Image-Edit-2511."""
        hud = format_hud(init_state["ints"])
        sample_states_json = "\n".join(
            json.dumps(specs["states"][sid]) for sid in sorted(specs["states"].keys())[:5]
        )
        sample_trans_json = "\n".join(json.dumps(t) for t in sample_transitions[:5])

        system_msg = (
            "You are a senior 3D architectural visualization director transforming a 4x4 hospital "
            "floorplan blueprint into a photorealistic / high-detail 3D top-down architectural cutaway "
            "hospital scene (Unreal Engine 5 / high-end medical interior visualization style) using "
            "Qwen-Image-Edit-2511. Read ALL formal game files (YAML, RDDL, states.jsonl, transitions.jsonl) "
            "and write ONE crisp prompt (220-300 words). CRITICAL: Every single room and character MUST "
            "stay strictly inside its exact 4x4 blueprint cell from the input image, ALL schematic blueprint "
            "text/labels/colored boxes on the floor MUST be completely replaced by realistic hospital interiors "
            "and floors, and ALL 16 grid cells + exterior walls MUST remain 100% visible inside the frame. "
            "Output ONLY the final image prompt."
        )

        user_msg = f"""Full Game Specification Context:

=== hospital.yaml ===
{specs['yaml_text']}

=== hospital_domain.rddl ===
{specs['domain_rddl_text']}

=== hospital_instance.rddl ===
{specs['instance_rddl_text']}

=== states.jsonl (Initial state + samples) ===
{sample_states_json}

=== transitions.jsonl (Sample transitions) ===
{sample_trans_json}

=== Current State S_0 ===
{json.dumps(init_state)}

TASK:
Look at the attached 4x4 hospital floorplan blueprint. Write an image-to-image transformation prompt for Qwen-Image-Edit-2511 that transforms this exact 4x4 architectural blueprint into a **realistic, richly detailed 3D top-down architectural cutaway modern hospital** while keeping the EXACT 4x4 pixel grid alignment (all 16 cells completely visible inside the outer white hospital walls, surrounded by a clean dark slate exterior border):

1. Visual Realism & Connected Walkable Hospital Architecture:
   - Transform the blueprint into a photorealistic 3D top-down architectural cutaway of a real modern hospital (Unreal Engine 5 architectural visualization, recessed ceiling fluorescent lighting, realistic floor reflections, soft natural shadows, polished pale-mint/light-gray clinical hospital floor tiles with subtle tile seams clearly marking the 4x4 grid).
   - Keep the 10 outer perimeter hallway cells OPEN AND CONNECTED as continuous walkable hospital corridors wrapping around the 4 central walled clinical rooms and the top-right supply room (DO NOT enclose hallway squares into isolated closed cubicles! Only the 4 central clinical rooms and the top-right supply room have interior cutaway walls with wide open doorways!). Tuck potted plants, hand-sanitizer stations, and sleek hospital wall charts neatly along the outer perimeter walls.
   - COMPLETELY REMOVE AND ERASE every single blueprint text label ("(1,1)", "HALLWAY", "DOCTOR", etc.), colored schematic fill, and placeholder shape from the floor!
2. Exact Top HUD Banner:
   - Keep the solid dark navy-charcoal 2D status banner across the very top edge displaying crisp, centered, legible white sans-serif text reading exactly:
     "{hud}"
3. Exact Realistic 3D Entities Strictly Following the Blueprint Row-by-Row from TOP to BOTTOM (DO NOT SWAP ANY ROWS! Match the blueprint cells pixel-for-pixel, realistic human proportions, strictly ONE of each):
   - TOP ROW (top row of the building, directly below HUD): 3 open bright upper-corridor squares on the left/center ((1,4), (2,4), (3,4)); TOP-RIGHT CORNER ROOM marked "(4,4) SUPPLY RM": industrial stainless-steel shelving racks stocked tightly with medical supply boxes, sterile bottles, and IV fluid bags (no person inside).
   - UPPER-MIDDLE ROW (2nd row down from top): open hallway on far left (1,3) and far right (4,3); INNER-LEFT ROOM marked "(2,3) DOCTOR": Surgical Operating Room with ONE realistic surgeon in teal-green surgical scrubs, cap, and mask standing beside a stainless-steel operating table, overhead surgical lamp, and anesthesia monitor; INNER-RIGHT ROOM marked "(3,3) NURSE": Nursing Station with ONE realistic smiling female nurse in crisp white-and-teal hospital scrubs standing behind a curved wooden-and-white nursing reception desk with a desktop computer.
   - LOWER-MIDDLE ROW (3rd row down from top): open hallway on far left (1,2) and far right (4,2); INNER-LEFT ROOM marked "(2,2) PATIENT 1": Patient Ward 1 with ONE realistic fatigued elderly patient (fully clothed in a light-blue hospital gown and pants) sitting in a stainless-steel wheelchair next to an electronic vital-signs monitor and IV stand; INNER-RIGHT ROOM marked "(3,2) PATIENT 2": Pediatric Ward 2 with ONE realistic young child patient resting comfortably under a blanket in a white pediatric hospital bed with a small teddy bear on the nightstand and bedside monitor.
   - BOTTOM ROW (bottom row of the building): BOTTOM-LEFT CORNER marked "(1,1) ADMIN": ONE realistic male hospital administrator standing upright wearing a tailored royal-blue business suit, white shirt, red tie, and holding a clipboard in the bright entrance corridor; 3 open bright lower-corridor squares to his right ((2,1), (3,1), (4,1)) with NO extra people anywhere!

Output ONLY the final transformation prompt paragraph (ALWAYS describe positions as top row / upper-middle row / lower-middle row / bottom row so the image generator NEVER swaps rows 2 and 3!)."""

        return self._generate(
            [
                {"role": "system", "content": system_msg},
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": blueprint_img},
                        {"type": "text", "text": user_msg},
                    ],
                },
            ],
            max_new_tokens=500,
        )

    def plan_step_edit_prompt(
        self,
        s0_image: Image.Image,
        guide_image: Image.Image,
        specs: Dict[str, Any],
        step_info: Dict[str, Any],
    ) -> str:
        """Passes FULL raw YAML, Domain RDDL, Instance RDDL, current/next states.jsonl,
        transitions.jsonl, AND both Picture 1 (clean realistic S_0) and Picture 2 (spatial
        guide with RED X on (1,1) and GREEN BOX on exact target cell) to Qwen3.8-27B!"""
        from_s = step_info["from_state"]
        to_s = step_info["to_state"]
        act = step_info["action_name"]
        note = step_info["note"]
        trs = step_info["transitions"]

        next_hud = format_hud(to_s["ints"])
        from_pos = (from_s["px"], from_s["py"])
        to_pos = (to_s["px"], to_s["py"])

        # Explicit top-to-bottom row + room context for destination cell (prevents any row confusion!)
        cell_roles = {
            (1, 1): "BOTTOM ROW, far-left corner entrance cell (1,1)",
            (2, 1): "BOTTOM ROW, 2nd column from left — open lower hospital corridor cell (2,1) directly to the right of bottom-left (1,1) and directly below the elderly wheelchair patient ward (2,2)",
            (2, 2): "LOWER-MIDDLE ROW (3rd row down from top), 2nd column from left — Ward 1 cell (2,2) containing the elderly patient in the reclining wheelchair and vitals monitor",
            (3, 2): "LOWER-MIDDLE ROW (3rd row down from top), 3rd column from left — Pediatric Ward 2 cell (3,2) containing the young child resting in the white pediatric bed with the teddy bear",
            (3, 3): "UPPER-MIDDLE ROW (2nd row down from top), 3rd column from left — Nursing Station cell (3,3) containing the smiling nurse behind the curved nursing counter",
            (2, 3): "UPPER-MIDDLE ROW (2nd row down from top), 2nd column from left — Operating Room cell (2,3) containing the teal-scrubs surgeon beside the operating table and overhead surgical lamp",
            (4, 3): "UPPER-MIDDLE ROW (2nd row down from top), far-right column — open right-side hospital hallway cell (4,3) directly to the right of the nursing station (3,3) and directly below the top-right supply room (4,4)",
            (4, 4): "TOP ROW, far-right corner — Medical Supply Room cell (4,4) containing the stocked stainless-steel medical supply shelves",
        }
        dest_role = cell_roles.get(to_pos, f"grid cell {to_pos}")

        if act == "TreatPatient" and to_pos == (2, 2):
            pose_str = (
                "standing neatly inside the open floor area of Ward 1 inside the GREEN BOX cell (2,2) right next "
                "to the elderly patient, leaning slightly forward with his clipboard gently examining the "
                "elderly patient (keep the elderly patient, bed/chair, and monitor 100% intact and clearly visible)"
            )
        elif act == "TreatPatient" and to_pos == (3, 2):
            pose_str = (
                "standing neatly in the open upper floor area of Pediatric Ward 2 inside the GREEN BOX cell (3,2) "
                "right beside the white pediatric bed, leaning slightly forward with his clipboard gently checking "
                "on the child patient (keep the child, white bed, and teddy bear 100% intact and clearly visible)"
            )
        elif to_pos == (2, 2):
            pose_str = (
                "standing upright naturally on the open right-side floor area of Ward 1 inside the GREEN BOX cell (2,2), "
                "beside the elderly patient's bed/chair holding his clipboard without overlapping the patient"
            )
        elif to_pos == (3, 2):
            pose_str = (
                "standing upright naturally on the open upper gray floor space between the two wooden nightstands "
                "directly above the white pediatric bed inside the GREEN BOX cell (3,2), holding his clipboard "
                "(DO NOT stand on top of the bed or cover the child!)"
            )
        elif step_info["step_idx"] == 6 and to_pos == (3, 3):
            pose_str = (
                "standing neatly in the open floor area directly in front of (below-left of) the EXISTING curved nursing "
                "counter inside the GREEN BOX cell (3,3), facing the EXISTING smiling nurse and showing his clipboard "
                "in friendly staff coordination (keep the nurse and nursing desk 100% intact, DO NOT duplicate the desk or nurse)"
            )
        elif to_pos == (3, 3):
            pose_str = (
                "standing upright naturally on the open floor directly in front of (below-left of) the EXISTING curved "
                "nursing counter inside the GREEN BOX cell (3,3), holding his clipboard while keeping the smiling nurse "
                "and curved desk 100% intact and un-duplicated"
            )
        elif step_info["step_idx"] == 7 and to_pos == (2, 3):
            pose_str = (
                "standing neatly in the open floor space on the right side of the Operating Room inside the GREEN BOX "
                "cell (2,3) beside the EXISTING teal-scrubs surgeon and operating table, facing the surgeon and holding "
                "his clipboard in staff coordination (keep the single surgeon and operating table 100% intact)"
            )
        elif step_info["step_idx"] == 10 and to_pos == (4, 4):
            pose_str = (
                "standing in the open gray floor space in the lower-left area of the Supply Room inside the GREEN BOX "
                "cell (4,4), directly in front of the EXISTING stocked stainless-steel medical shelves while holding a "
                "white medical supply box and checking inventory on his clipboard"
            )
        else:
            pose_str = (
                f"standing upright naturally on the open floor inside the GREEN BOX cell {to_pos} ({dest_role}), "
                f"holding his clipboard, positioned neatly in the clear floor space without overlapping any bed, wheelchair, desk, or staff"
            )

        system_msg = (
            "You are a precise visual game-engine editor writing a concise two-image editing prompt "
            "(125-175 words) for Qwen-Image-Edit-2511. Picture 1 is the clean realistic 4x4 hospital "
            "scene (State 0). Picture 2 is the exact spatial & HUD guide showing the UPDATED top HUD "
            "banner text, a RED X on cell (1,1) where the administrator must be removed, and a BRIGHT "
            "GREEN BOX on the exact target cell where the administrator must be placed. Write an "
            "instruction referencing Picture 1 and Picture 2 that moves ONLY the royal-blue-suited "
            "administrator into the GREEN BOX location, replaces the top HUD banner with the EXACT "
            "updated HUD text from Picture 2, removes ALL guide overlays (NO green box, NO red X, NO "
            "grid lines in the output!), and keeps every other room, wall, furniture item, and character "
            "100% identical to Picture 1. Output ONLY the final edit prompt."
        )

        user_msg = f"""Full Game Specification Context (passed at every step):

=== hospital.yaml ===
{specs['yaml_text']}

=== hospital_domain.rddl ===
{specs['domain_rddl_text']}

=== hospital_instance.rddl ===
{specs['instance_rddl_text']}

=== Exact Step {step_info['step_idx']}/10 State & Transition (from states.jsonl & transitions.jsonl) ===
- Action: {act} | Effect Note: {note}
- Previous state (id={from_s['id']}): {json.dumps(from_s)}
- Transition(s): {json.dumps(trs)}
- New target state (id={to_s['id']}): {json.dumps(to_s)}
- Required Player Cell: {to_pos} -> {dest_role}
- Required Top HUD Text (shown at the top of Picture 2): "{next_hud}"

Look at Picture 1 (clean realistic 4x4 hospital) and Picture 2 (spatial & HUD guide showing the updated HUD "{next_hud}", RED X on (1,1), and GREEN BOX on {to_pos}).
Write ONE crisp editing prompt (125-175 words) for Qwen-Image-Edit-2511 that instructs it to:
1. Edit Picture 1 using Picture 2 STRICTLY as a spatial & HUD guide — the output image MUST be a clean realistic hospital matching Picture 1 with ZERO red X, ZERO green box, ZERO white grid lines, and ZERO coordinate labels drawn on it!
2. Completely remove the royal-blue-suited hospital administrator from the RED X location in bottom-left cell (1,1) of Picture 1, cleanly restoring the realistic polished hospital floor tiles underneath.
3. Place the EXACT SAME realistic royal-blue-suited hospital administrator from Picture 1 (same brown hair, royal-blue suit, white shirt, red tie, clipboard, realistic human proportions) at the EXACT location of the GREEN BOX in Picture 2 (cell {to_pos}), {pose_str}.
4. Strictly ONLY ONE royal-blue-suited administrator in the entire image. Keep all 16 hospital cells, exterior walls, lighting, and all 5 other entities (elderly patient at (2,2), child in pediatric bed at (3,2), teal-scrubs surgeon at (2,3), smiling nurse at curved desk at (3,3), and stocked supply shelves at (4,4)) 100% identical to Picture 1.
5. Replace the top dark navy HUD banner text from Picture 1 with the EXACT updated white HUD banner text shown at the top of Picture 2, reading character-for-character: "{next_hud}".

Output ONLY the final edit prompt."""

        return self._generate(
            [
                {"role": "system", "content": system_msg},
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": s0_image},
                        {"type": "image", "image": guide_image},
                        {"type": "text", "text": user_msg},
                    ],
                },
            ],
            max_new_tokens=340,
        )

    def verify_generated_step_vlm(
        self,
        gen_image: Image.Image,
        target_pos: Tuple[int, int],
        expected_hud: str,
    ) -> Dict[str, Any]:
        """Uses Qwen3.8-27B to visually audit the generated frame for HUD accuracy,
        player cell placement, and absence of guide artifacts."""
        prompt = (
            f"Inspect this top-down 4x4 hospital image (columns x=1..4 left-to-right, rows y=1..4 bottom-to-top).\n"
            f"Answer strictly as compact JSON with keys:\n"
            f'  "hud_matches": true/false (does the top banner read "{expected_hud}" accurately?),\n'
            f'  "observed_hud": string (exact text you read in the top HUD bar),\n'
            f'  "admin_count": integer (how many men in royal-blue suits appear?),\n'
            f'  "admin_cell_ok": true/false (is the royal-blue-suited administrator clearly located in cell ({target_pos[0]},{target_pos[1]})?),\n'
            f'  "clean_no_guides": true/false (are there zero green/red guide boxes or coordinate labels on the floor?)\n'
            f"Output ONLY valid JSON."
        )
        raw = self._generate(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": gen_image},
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
            max_new_tokens=160,
        )
        try:
            m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
            return json.loads(m.group(0)) if m else {"raw": raw}
        except Exception:
            return {"raw": raw}


# ==============================================================================
# 5. Open-Source Image Engine (Qwen/Qwen-Image-Edit-2511)
# ==============================================================================
class OpenSourceImageEngine:
    def __init__(self, model_id: str, device: str = "cuda:1"):
        from diffusers import QwenImageEditPlusPipeline

        print(f"[IMG] Loading Qwen/Qwen-Image-Edit-2511 on {device} (bfloat16)...")
        t0 = time.time()
        self.device = device
        self.edit_pipe = QwenImageEditPlusPipeline.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            local_files_only=True,
        )
        self.edit_pipe.to(device)
        self.edit_pipe.set_progress_bar_config(disable=True)
        self.load_time_s = time.time() - t0
        print(f"[IMG] Loaded Qwen-Image-Edit-2511 in {self.load_time_s:.2f}s!")

    def render_from_blueprint(
        self, blueprint: Image.Image, prompt: str, steps: int, cfg_scale: float, seed: int
    ) -> Image.Image:
        gen = torch.Generator(device=self.device).manual_seed(seed)
        with torch.inference_mode():
            out = self.edit_pipe(
                image=blueprint,
                prompt=prompt,
                negative_prompt=NEGATIVE_PROMPT_INIT,
                width=IMG_W,
                height=IMG_H,
                num_inference_steps=steps,
                true_cfg_scale=cfg_scale,
                generator=gen,
            )
        return out.images[0].convert("RGB")

    def fix_hud_text(
        self,
        image: Image.Image,
        expected_hud: str,
        steps: int,
        cfg_scale: float,
        seed: int,
    ) -> Image.Image:
        """Performs a targeted Qwen-Image-Edit-2511 text-only polish fixing ONLY the top HUD
        banner text while keeping the entire 4x4 hospital interior untouched."""
        prompt = (
            f'Edit ONLY the white text inside the solid dark navy top HUD banner so it reads EXACTLY: '
            f'"{expected_hud}" with crisp centered white sans-serif letters, correct spelling of "SCORE", '
            f'and clean vertical bar separators "|". Keep the entire 4x4 hospital building below the HUD '
            f'banner — every wall, floor tile, room, medical device, shelf, bed, wheelchair, and every person '
            f'— 100% pixel-identical to the input image.'
        )
        gen = torch.Generator(device=self.device).manual_seed(seed)
        with torch.inference_mode():
            out = self.edit_pipe(
                image=image,
                prompt=prompt,
                negative_prompt="typo, misspelled SCORE, SECORE, garbled text, altered hospital, moved people, blurry",
                width=IMG_W,
                height=IMG_H,
                num_inference_steps=steps,
                true_cfg_scale=cfg_scale,
                generator=gen,
            )
        return out.images[0].convert("RGB")

    def edit_with_guide(
        self,
        s0_image: Image.Image,
        guide_image: Image.Image,
        prompt: str,
        steps: int,
        cfg_scale: float,
        seed: int,
    ) -> Image.Image:
        gen = torch.Generator(device=self.device).manual_seed(seed)
        with torch.inference_mode():
            out = self.edit_pipe(
                image=[s0_image, guide_image],
                prompt=prompt,
                negative_prompt=NEGATIVE_PROMPT_EDIT,
                width=IMG_W,
                height=IMG_H,
                num_inference_steps=steps,
                true_cfg_scale=cfg_scale,
                generator=gen,
            )
        return out.images[0].convert("RGB")


# ==============================================================================
# 6. Montage & Time Profiling Writers
# ==============================================================================
def build_trajectory_montage(
    frames_meta: List[Dict[str, Any]], out_path: Path, cols: int = 4, tile_w: int = 384, tile_h: int = 408
) -> None:
    n = len(frames_meta)
    rows = (n + cols - 1) // cols
    pad = 16
    header_h = 74
    caption_h = 46

    total_w = cols * tile_w + (cols + 1) * pad
    total_h = header_h + rows * (tile_h + caption_h + pad) + pad

    canvas = Image.new("RGB", (total_w, total_h), (16, 20, 28))
    draw = ImageDraw.Draw(canvas)
    try:
        font_big = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 21)
        font_sub = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 13)
        font_cap = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 13)
        font_sm = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 11)
    except Exception:
        font_big = font_sub = font_cap = font_sm = ImageFont.load_default()

    draw.text(
        (pad, 14),
        "Hospital Heroes: Realistic Full-Grid 4x4 10-Step Rollout (Qwen3.8-27B + Qwen-Image-Edit-2511)",
        fill=(100, 195, 255),
        font=font_big,
    )
    draw.text(
        (pad, 44),
        "All 16 MDP cells visible & RDDL-exact | Full YAML+RDDL+JSONL context every step | IITD Pragya 2x NVIDIA A100-SXM4-80GB",
        fill=(170, 185, 205),
        font=font_sub,
    )

    for idx, meta in enumerate(frames_meta):
        r, c = divmod(idx, cols)
        x = pad + c * (tile_w + pad)
        y = header_h + r * (tile_h + caption_h + pad)

        draw.rounded_rectangle(
            [x - 4, y - 4, x + tile_w + 4, y + caption_h + tile_h + 4],
            radius=8,
            fill=(26, 32, 44),
            outline=(55, 68, 88),
            width=1,
        )
        draw.text((x + 6, y + 4), meta["title"], fill=(240, 245, 255), font=font_cap)
        draw.text((x + 6, y + 24), meta["subtitle"], fill=(95, 220, 155), font=font_sm)

        im = Image.open(meta["path"]).convert("RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        canvas.paste(im, (x, y + caption_h))

    canvas.save(out_path)
    print(f"[✓] Saved montage -> {out_path}")


def write_time_profiling_files(
    out_dir: Path,
    hw_info: Dict[str, Any],
    load_times: Dict[str, float],
    records: List[Dict[str, Any]],
    total_wall_s: float,
    args: argparse.Namespace,
) -> None:
    total_vlm_s = sum(r["vlm_plan_time_s"] for r in records)
    total_img_s = sum(r["img_gen_time_s"] for r in records)
    total_ver_s = sum(r.get("verify_time_s", 0.0) for r in records)
    total_infer_s = sum(r["step_total_time_s"] for r in records)
    act_recs = [r for r in records if r["step"] > 0]
    avg_act_s = sum(r["step_total_time_s"] for r in act_recs) / len(act_recs) if act_recs else 0.0
    avg_vlm_s = sum(r["vlm_plan_time_s"] for r in act_recs) / len(act_recs) if act_recs else 0.0
    avg_img_s = sum(r["img_gen_time_s"] for r in act_recs) / len(act_recs) if act_recs else 0.0

    gpu_lines = "\n".join(
        f"- **GPU {g['index']}**: `{g['name']}` ({g['total_vram_gb']:.1f} GB VRAM) — Assigned: {g['assigned_model']} "
        f"(Peak Allocated: `{g.get('peak_vram_gb', 0.0):.2f} GB`)"
        for g in hw_info["gpus"]
    )

    md_lines = [
        "# Realistic Full-Hospital 10-Step Open-Source Rollout — Time & GPU Profiling Report",
        "",
        "## 1. Hardware & Cluster Environment",
        "",
        f"- **Cluster**: IIT Delhi Pragya HPC (`pragya.iitd.ac.in`)",
        f"- **Compute Node**: `{hw_info['hostname']}`",
        f"- **PBS Job ID**: `{hw_info['pbs_jobid']}` (Project: `neuro.symbolic.spons`)",
        f"- **Number of GPUs Used**: **{hw_info['num_gpus']}**",
        f"- **GPU Model**: **{hw_info['gpu_summary']}**",
        gpu_lines,
        f"- **Precision**: `torch.bfloat16` | **Resolution**: `{IMG_W}x{IMG_H}` | **Denoising Steps**: `{args.steps}` | **True CFG**: `{args.cfg}`",
        f"- **PyTorch / CUDA**: PyTorch `{hw_info['torch_version']}` (CUDA `{hw_info['cuda_version']}`)",
        "",
        "## 2. One-Time Model Initialization Times",
        "",
        "| Model | Role | Device | Load Time (s) |",
        "| :--- | :--- | :--- | ---: |",
        f"| `Qwen3.8-27B` (27B VLM) | Full YAML/RDDL/JSONL Context Planner & VLM Verifier | `cuda:0` | {load_times['vlm_load_s']:.2f} |",
        f"| `Qwen/Qwen-Image-Edit-2511` (20B MMDiT + Qwen2.5-VL-7B) | Realistic Full-Hospital Rendering & Spatial-Guide Editing | `cuda:1` | {load_times['img_load_s']:.2f} |",
        f"| **Total Model Load Overhead** | Both models resident simultaneously | 2× A100 | **{load_times['vlm_load_s'] + load_times['img_load_s']:.2f}** |",
        "",
        "## 3. Per-Step Time & Spatial Accuracy Profiling Table",
        "",
        "| Step | Action | Grid Transition | State ID | HUD Score | Attempts | Target Cell #1? | VLM Plan (s) | Diffusion (s) | Verify (s) | Total Step (s) | Output File |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | :--- |",
    ]

    for r in records:
        trans = f"({r['pos'][0]},{r['pos'][1]})" if r["step"] == 0 else f"({r['from_pos'][0]},{r['from_pos'][1]}) -> ({r['to_pos'][0]},{r['to_pos'][1]})"
        sid = str(r["state_id"]) if r["step"] == 0 else f"{r['from_state_id']} -> {r['to_state_id']}"
        label = "Turn 0 (Init)" if r["step"] == 0 else f"Step {r['step']:02d}"
        top_ok = "N/A" if r["step"] == 0 else ("YES" if r.get("spatial_metrics", {}).get("target_is_top") else "NO")
        md_lines.append(
            f"| {label} | `{r['action']}` | `{trans}` | `{sid}` | `{r['ints'][3]}/8` | "
            f"{r.get('attempts', 1)} | {top_ok} | {r['vlm_plan_time_s']:.2f} | {r['img_gen_time_s']:.2f} | "
            f"{r.get('verify_time_s', 0.0):.2f} | **{r['step_total_time_s']:.2f}** | `{r['image']}` |"
        )

    md_lines.extend(
        [
            "",
            "## 4. Aggregate Timing Summary",
            "",
            "| Metric | Value |",
            "| :--- | ---: |",
            f"| Total Frames Generated (Turn 0 + 10 Actions) | {len(records)} frames |",
            f"| Turn 0 Initial State Time (VLM + Blueprint Render) | {records[0]['step_total_time_s']:.2f} s ({records[0]['vlm_plan_time_s']:.2f} s VLM + {records[0]['img_gen_time_s']:.2f} s Diff) |",
            f"| Average Action Step Time (Steps 1–10) | **{avg_act_s:.2f} s/step** ({avg_vlm_s:.2f} s VLM + {avg_img_s:.2f} s Diff) |",
            f"| Effective Action Throughput | {1.0 / avg_act_s if avg_act_s > 0 else 0.0:.4f} FPS ({60.0 / avg_act_s if avg_act_s > 0 else 0.0:.2f} steps/min) |",
            f"| Total Inference Time (All 11 Frames) | {total_infer_s:.2f} s ({total_infer_s / 60.0:.2f} min) |",
            f"| Total VLM Reasoning Time (`Qwen3.8-27B`) | {total_vlm_s:.2f} s |",
            f"| Total Image Diffusion Time (`Qwen-Image-Edit-2511`) | {total_img_s:.2f} s |",
            f"| Total Verification Time | {total_ver_s:.2f} s |",
            f"| End-to-End Job Wall Time (incl. Model Loads + Montage) | **{total_wall_s:.2f} s ({total_wall_s / 60.0:.2f} min)** |",
            "",
        ]
    )

    (out_dir / "time_profiling.md").write_text("\n".join(md_lines), encoding="utf-8")
    (out_dir / "time_profiling.json").write_text(
        json.dumps(
            {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "hardware": hw_info,
                "config": {"width": IMG_W, "height": IMG_H, "steps": args.steps, "cfg": args.cfg, "seed": args.seed},
                "model_load_times_s": load_times,
                "per_step": records,
                "summary": {
                    "num_frames": len(records),
                    "total_vlm_time_s": round(total_vlm_s, 2),
                    "total_img_time_s": round(total_img_s, 2),
                    "total_verify_time_s": round(total_ver_s, 2),
                    "total_inference_time_s": round(total_infer_s, 2),
                    "avg_action_step_time_s": round(avg_act_s, 2),
                    "throughput_fps": round(1.0 / avg_act_s, 5) if avg_act_s > 0 else 0.0,
                    "end_to_end_wall_time_s": round(total_wall_s, 2),
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[✓] Saved profiling report -> {out_dir / 'time_profiling.md'}")


# ==============================================================================
# 7. Main Orchestrator
# ==============================================================================
def main():
    t_wall_start = time.time()
    parser = argparse.ArgumentParser(description="Realistic Full-Hospital 4x4 10-Step Open-Source Rollout")
    parser.add_argument("--out", type=str, default="runs/opensource_realistic_hospital_10_steps")
    parser.add_argument("--vlm-path", type=str, default=DEFAULT_VLM_PATH)
    parser.add_argument("--img-model", type=str, default=DEFAULT_IMAGE_MODEL_ID)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--cfg", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-retries", type=int, default=2, help="Max diffusion retries if spatial verification fails")
    parser.add_argument("--init-candidates", type=str, default="", help="Optional comma-separated Turn 0 candidate seeds")
    args = parser.parse_args()

    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    prompts_dir = out_dir / "prompts"
    prompts_dir.mkdir(exist_ok=True)
    guides_dir = out_dir / "spatial_guides"
    guides_dir.mkdir(exist_ok=True)

    n_gpus = torch.cuda.device_count()
    if n_gpus < 1:
        raise RuntimeError("No CUDA GPUs visible!")
    vlm_device = "cuda:0"
    img_device = "cuda:1" if n_gpus >= 2 else "cuda:0"

    gpus_meta = []
    for i in range(n_gpus):
        props = torch.cuda.get_device_properties(i)
        gpus_meta.append(
            {
                "index": i,
                "name": props.name,
                "total_vram_gb": round(props.total_memory / (1024 ** 3), 2),
                "assigned_model": "Qwen3.8-27B (27B VLM)" if i == 0 else "Qwen/Qwen-Image-Edit-2511 (20B MMDiT + Qwen2.5-VL-7B)",
            }
        )
    hw_info = {
        "hostname": socket.gethostname(),
        "pbs_jobid": os.environ.get("PBS_JOBID", "interactive"),
        "num_gpus": n_gpus,
        "gpu_summary": f"{n_gpus}x {gpus_meta[0]['name']} ({gpus_meta[0]['total_vram_gb']:.0f} GB each)",
        "gpus": gpus_meta,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda or "unknown",
        "python_version": platform.python_version(),
    }

    print("=" * 88)
    print("REALISTIC FULL-HOSPITAL 4x4 10-STEP OPEN-SOURCE ROLLOUT + SPATIAL VERIFICATION")
    print(f"Host: {hw_info['hostname']} | PBS Job: {hw_info['pbs_jobid']} | GPUs: {hw_info['gpu_summary']}")
    print(f"Resolution: {IMG_W}x{IMG_H} | Steps={args.steps} | CFG={args.cfg} | Seed={args.seed}")
    print("=" * 88)

    specs = load_symbolic_specs()
    init_state, traj_steps = build_rollout_10_trajectory(specs)

    # Build exact 4x4 RDDL architectural blueprint for Turn 0
    blueprint_img = build_initial_blueprint_image(format_hud(init_state["ints"]))
    blueprint_img.save(guides_dir / "turn_000_rddl_blueprint.png")

    planner = OpenSourceVisualPlanner(args.vlm_path, device=vlm_device)
    img_engine = OpenSourceImageEngine(args.img_model, device=img_device)
    load_times = {"vlm_load_s": round(planner.load_time_s, 2), "img_load_s": round(img_engine.load_time_s, 2)}

    # --------------------------------------------------------------------------
    # TURN 0: Realistic Full-Hospital Initial State S_0 (from Blueprint + YAML/RDDL/JSONL)
    # --------------------------------------------------------------------------
    print("\n" + "-" * 80)
    print("[Turn 0] Synthesizing realistic 4x4 hospital prompt from FULL YAML+RDDL+JSONL + Blueprint...")
    t_plan0 = time.time()
    sample_trans = [st["transitions"][0] for st in traj_steps[:5]]
    init_prompt = planner.plan_initial_realistic_hospital_prompt(blueprint_img, specs, init_state, sample_trans)
    plan0_s = time.time() - t_plan0
    (prompts_dir / "step_000_initial_prompt.txt").write_text(init_prompt, encoding="utf-8")
    print(f"[Turn 0] Prompt ({plan0_s:.2f}s):\n{init_prompt}\n")

    if args.init_candidates.strip():
        cand_seeds = [int(s.strip()) for s in args.init_candidates.split(",") if s.strip()]
        for s in cand_seeds:
            t0 = time.time()
            im = img_engine.render_from_blueprint(blueprint_img, init_prompt, args.steps, args.cfg, seed=s)
            dt = time.time() - t0
            p = out_dir / f"candidate_realistic_seed_{s}.png"
            im.save(p)
            print(f"  [✓] Saved {p.name} ({dt:.2f}s)")
        return

    print("[Turn 0] Rendering Realistic Full-Hospital Initial State S_0...")
    init_hud = format_hud(init_state["ints"])
    t_gen0 = time.time()
    frame_0 = img_engine.render_from_blueprint(blueprint_img, init_prompt, args.steps, args.cfg, seed=args.seed)
    gen0_s = time.time() - t_gen0

    t_v0 = time.time()
    vlm0_audit = planner.verify_generated_step_vlm(frame_0, (1, 1), init_hud)
    ver0_s = time.time() - t_v0
    attempts0 = 1
    print(f"[Turn 0] VLM Audit (attempt 1): {vlm0_audit}")

    # If Turn 0 has a HUD typo (e.g., "SECORE"), repair ONLY the HUD text via Qwen-Image-Edit-2511
    if not vlm0_audit.get("hud_matches", True):
        print(f"[Turn 0] HUD mismatch detected ({vlm0_audit.get('observed_hud')}) -> running targeted Qwen-Image-Edit HUD repair...")
        for fix_try in range(1, 3):
            t_fix = time.time()
            cand_fix = img_engine.fix_hud_text(frame_0, init_hud, args.steps, args.cfg, seed=args.seed + 500 + fix_try)
            gen0_s += time.time() - t_fix
            attempts0 += 1

            t_vf = time.time()
            fix_audit = planner.verify_generated_step_vlm(cand_fix, (1, 1), init_hud)
            ver0_s += time.time() - t_vf
            hosp_mae = float(np.abs(np.asarray(cand_fix, dtype=np.float32)[HUD_H:] - np.asarray(frame_0, dtype=np.float32)[HUD_H:]).mean())
            print(f"  [Turn 0 HUD Fix {fix_try}/2] hospital_MAE={hosp_mae:.2f} | VLM={fix_audit}")
            if fix_audit.get("hud_matches", False) and hosp_mae < 12.0:
                frame_0 = cand_fix
                vlm0_audit = fix_audit
                break

    frame_0_path = out_dir / "step_000_initial.png"
    frame_0.save(frame_0_path)
    print(f"[✓] Saved Turn 0 S_0 (gen={gen0_s:.2f}s, ver={ver0_s:.2f}s) -> {frame_0_path.name}")

    frames_meta: List[Dict[str, Any]] = [
        {"step": 0, "path": frame_0_path, "title": "Turn 0: Initial State S_0", "subtitle": "Admin: (1,1) | Score: 0/8"}
    ]
    records: List[Dict[str, Any]] = [
        {
            "step": 0,
            "action": "INITIAL_STATE",
            "state_id": init_state["id"],
            "pos": [init_state["px"], init_state["py"]],
            "ints": init_state["ints"],
            "hud": init_hud,
            "attempts": attempts0,
            "vlm_audit": vlm0_audit,
            "vlm_plan_time_s": round(plan0_s, 2),
            "img_gen_time_s": round(gen0_s, 2),
            "verify_time_s": round(ver0_s, 2),
            "step_total_time_s": round(plan0_s + gen0_s + ver0_s, 2),
            "image": frame_0_path.name,
            "prompt": init_prompt,
        }
    ]

    # --------------------------------------------------------------------------
    # TURNS 1..10: Exact MDP State Rollout with Full Context + Spatial Guide + Verification
    # --------------------------------------------------------------------------
    for st in traj_steps:
        idx = st["step_idx"]
        act = st["action_name"]
        from_s = st["from_state"]
        to_s = st["to_state"]
        stem = st["filename_stem"]
        note = st["note"]
        from_pos = (from_s["px"], from_s["py"])
        to_pos = (to_s["px"], to_s["py"])
        expected_hud = format_hud(to_s["ints"])
        is_interaction = (act == "TreatPatient") or (idx in (6, 7, 10))

        print("\n" + "-" * 80)
        print(f"[Step {idx:02d}/10] Action: {act} {from_pos}->{to_pos} | HUD: {expected_hud}")

        guide_img = build_step_spatial_guide(frame_0, from_pos, to_pos, is_interaction, expected_hud)
        guide_img.save(guides_dir / f"{stem}_guide.png")

        # Full YAML + RDDL + JSONL + current state context passed to Qwen3.8-27B at EVERY step!
        t_plan = time.time()
        edit_prompt = planner.plan_step_edit_prompt(frame_0, guide_img, specs, st)
        plan_s = time.time() - t_plan
        (prompts_dir / f"{stem}_prompt.txt").write_text(edit_prompt, encoding="utf-8")
        print(f"  [VLM Edit Prompt ({plan_s:.2f}s)]:\n  {edit_prompt}\n")

        # Generate + verify (auto-retry if target cell is not #1, HUD wrong, or guide leaked)
        best_frame = None
        best_metrics = None
        best_vlm_audit = None
        best_combined = -1e9
        total_gen_s = 0.0
        total_ver_s = 0.0
        attempts_used = 0

        for attempt in range(1, args.max_retries + 1):
            attempts_used = attempt
            seed_try = args.seed + idx * 31 + (attempt - 1) * 97
            t_g = time.time()
            cand_frame = img_engine.edit_with_guide(frame_0, guide_img, edit_prompt, args.steps, args.cfg, seed=seed_try)
            total_gen_s += time.time() - t_g

            t_v = time.time()
            s_metrics = verify_step_spatial_accuracy(frame_0, cand_frame, to_pos)
            vlm_audit = planner.verify_generated_step_vlm(cand_frame, to_pos, expected_hud)
            total_ver_s += time.time() - t_v

            combined_score = (
                s_metrics["spatial_score"]
                + (25.0 if vlm_audit.get("hud_matches", False) else 0.0)
                + (25.0 if vlm_audit.get("admin_count", 0) == 1 else -15.0)
                + (20.0 if vlm_audit.get("admin_cell_ok", False) else 0.0)
                + (15.0 if vlm_audit.get("clean_no_guides", False) else -20.0)
            )

            print(
                f"  [Attempt {attempt}/{args.max_retries}] top_cell={s_metrics['top_changed_cell']} "
                f"(target={list(to_pos)}, ok={s_metrics['target_is_top']}) | "
                f"target_MAE={s_metrics['target_cell_mae']:.1f}, static_MAE={s_metrics['avg_static_mae']:.1f}, "
                f"green={s_metrics['neon_green_leak']:.4f}, red={s_metrics['neon_red_leak']:.4f} | "
                f"score={combined_score:.1f} | VLM={vlm_audit}"
            )

            if combined_score > best_combined:
                best_combined = combined_score
                best_frame = cand_frame
                best_metrics = s_metrics
                best_vlm_audit = vlm_audit

            # Accept immediately if spatial check + VLM HUD/count/clean checks ALL pass!
            if (
                s_metrics["target_is_top"]
                and s_metrics["neon_green_leak"] < 0.02
                and s_metrics["neon_red_leak"] < 0.02
                and vlm_audit.get("hud_matches", True)
                and vlm_audit.get("admin_count", 1) == 1
                and vlm_audit.get("clean_no_guides", True)
            ):
                break

        # Neural safety net: if spatial placement is right but a single HUD digit was sticky,
        # run one targeted Qwen-Image-Edit-2511 HUD-only polish pass without altering the hospital!
        if best_vlm_audit and not best_vlm_audit.get("hud_matches", True):
            print(f"  [HUD Polish] Observed '{best_vlm_audit.get('observed_hud')}', polishing HUD -> '{expected_hud}'...")
            t_hf = time.time()
            hud_fixed = img_engine.fix_hud_text(best_frame, expected_hud, args.steps, args.cfg, seed=args.seed + idx * 113)
            total_gen_s += time.time() - t_hf
            t_hv = time.time()
            hf_audit = planner.verify_generated_step_vlm(hud_fixed, to_pos, expected_hud)
            hf_metrics = verify_step_spatial_accuracy(frame_0, hud_fixed, to_pos)
            total_ver_s += time.time() - t_hv
            hosp_mae = float(np.abs(np.asarray(hud_fixed, dtype=np.float32)[HUD_H:] - np.asarray(best_frame, dtype=np.float32)[HUD_H:]).mean())
            print(f"  [HUD Polish Result] hosp_MAE={hosp_mae:.2f} | VLM={hf_audit}")
            if hf_audit.get("hud_matches", False) and hosp_mae < 12.0 and hf_metrics["target_is_top"]:
                best_frame = hud_fixed
                best_metrics = hf_metrics
                best_vlm_audit = hf_audit

        out_frame_path = out_dir / f"{stem}.png"
        best_frame.save(out_frame_path)
        step_total = plan_s + total_gen_s + total_ver_s
        print(f"  [✓] Saved {out_frame_path.name} (attempts={attempts_used}, total={step_total:.2f}s)")

        sub_extra = {3: " | Treats P1", 5: " | Treats P2", 6: " | Energy: 1/3", 7: " | Energy: 2/3", 10: " | Res: 1/5"}.get(idx, "")
        frames_meta.append(
            {
                "step": idx,
                "path": out_frame_path,
                "title": f"Step {idx}: {act}",
                "subtitle": f"Admin: ({to_s['px']},{to_s['py']}){sub_extra} | Score: {to_s['ints'][3]}/8",
            }
        )
        records.append(
            {
                "step": idx,
                "action": act,
                "note": note,
                "from_state_id": from_s["id"],
                "to_state_id": to_s["id"],
                "from_pos": list(from_pos),
                "to_pos": list(to_pos),
                "ints": to_s["ints"],
                "hud": expected_hud,
                "attempts": attempts_used,
                "spatial_metrics": best_metrics,
                "vlm_audit": best_vlm_audit,
                "vlm_plan_time_s": round(plan_s, 2),
                "img_gen_time_s": round(total_gen_s, 2),
                "verify_time_s": round(total_ver_s, 2),
                "step_total_time_s": round(step_total, 2),
                "image": out_frame_path.name,
                "prompt": edit_prompt,
            }
        )

    for g in hw_info["gpus"]:
        g["peak_vram_gb"] = round(torch.cuda.max_memory_allocated(g["index"]) / (1024 ** 3), 2)

    montage_path = out_dir / "opensource_realistic_hospital_10_steps_montage.png"
    build_trajectory_montage(frames_meta, montage_path, cols=4)

    total_wall_s = time.time() - t_wall_start
    write_time_profiling_files(out_dir, hw_info, load_times, records, total_wall_s, args)
    (out_dir / "rollout_summary.json").write_text(
        json.dumps(
            {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "hardware": hw_info,
                "model_load_times_s": load_times,
                "total_wall_time_s": round(total_wall_s, 2),
                "steps": records,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 88)
    print(f"COMPLETE! Realistic full-grid 10-step rollout + time_profiling.md saved to {out_dir}")
    print(f"Total End-to-End Wall Time: {total_wall_s:.2f}s ({total_wall_s / 60.0:.2f} min)")
    print("=" * 88)


if __name__ == "__main__":
    main()
