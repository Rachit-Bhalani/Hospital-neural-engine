#!/usr/bin/env python3
"""Open-Source 10-Step Full-Grid Hospital Rollout with GPU Time Profiling (Pragya A100 GPUs).

Matches the exact 10-step action sequence of `runs/rollout_10_steps`:
  Turn 0: Initial State S_0       pos=(1,1) | PATIENTS: 0/2 | STAFF ENERGY: 0/3 | RESOURCES: 0/5 | SCORE: 0/8
  Step 1: MoveRight               (1,1)->(2,1) | SCORE: 0/8
  Step 2: MoveUp                  (2,1)->(2,2) | SCORE: 0/8
  Step 3: TreatPatient            (2,2) Treats P1 | PATIENTS: 1/2 | SCORE: 1/8
  Step 4: MoveRight               (2,2)->(3,2) | SCORE: 1/8
  Step 5: TreatPatient            (3,2) Treats P2 | PATIENTS: 2/2 | SCORE: 2/8
  Step 6: MoveUp                  (3,2)->(3,3) Nurse | STAFF ENERGY: 1/3 | SCORE: 3/8
  Step 7: MoveLeft                (3,3)->(2,3) Doctor | STAFF ENERGY: 2/3 | SCORE: 4/8
  Step 8: MoveRight               (2,3)->(3,3) | SCORE: 4/8
  Step 9: MoveRight               (3,3)->(4,3) | SCORE: 4/8
  Step 10: MoveUp                 (4,3)->(4,4) Supply Room | RESOURCES: 1/5 | SCORE: 5/8

Key Features:
  1. Full 4x4 Hospital Visibility: Wide-angle overhead 3D cutaway framing showing ALL 16 MDP
     grid cells (columns x=1..4 left-to-right, rows y=1..4 bottom-to-top) completely inside
     the frame with dark outer margins around all four exterior walls (zero cropped cells).
  2. 100% Open-Source Pipeline on Pragya GPUs (Zero Gemini API calls):
     - GPU 0: Qwen3.8-27B (27B VLM) reads ALL raw YAML, Domain RDDL, Instance RDDL,
       states.jsonl, and transitions.jsonl files, synthesizes the Turn 0 prompt, and visually
       inspects S_0 to author precise edit instructions for Steps 1..10.
     - GPU 1: Qwen/Qwen-Image-Edit-2511 (20B MMDiT + Qwen2.5-VL-7B) generates S_0 from scratch
       (QwenImagePipeline) and renders Steps 1..10 via S_0-anchored editing (QwenImageEditPlusPipeline).
  3. Detailed GPU & Time Profiling Report (`time_profiling.md` + `time_profiling.json`):
     Records exact node hostname, number of GPUs, GPU models, VRAM usage, model load times,
     and per-step VLM + Diffusion + total latencies in a clean Markdown table.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import re
import socket
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import yaml
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
SOURCE = ASSETS / "source"

DEFAULT_VLM_PATH = "/home/cse/staff/sanyam.cstaff/scratch/models/Qwen3.8-27B"
DEFAULT_IMAGE_MODEL_ID = "Qwen/Qwen-Image-Edit-2511"

# Exact 10-step rollout sequence matching runs/rollout_10_steps/rollout_10_steps_montage.png
# Each entry: (action_name, target_state_id_in_states_jsonl, interaction_note, filename_stem)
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

NEGATIVE_PROMPT_T2I = (
    "cropped building, zoomed in too close, cut off rooms, cut off corners, text on walls, "
    "HUD painted on 3D walls, two beds, duplicate beds, two desks, duplicate reception desk, "
    "flat 2D schematic, giant head, huge portrait bust, picture frames, "
    "blurry, low quality, distorted text, garbled HUD, clipped HUD text, duplicate protagonist, "
    "two administrators, two nurses, extra random people, dark messy shadows, photorealistic photo, watermark"
)

NEGATIVE_PROMPT_EDIT = (
    "cropped building, zoomed in, duplicate character, two administrators in royal blue suit, "
    "duplicate nurse, duplicate reception desk, floating numbers, floating glowing orbs, "
    "disappearing patients, missing wheelchair patient, missing nurse, missing surgeon, missing child, "
    "blurry text, garbled HUD, clipped text, altered exterior walls, moved furniture, "
    "extra people, distorted faces, color bleed, artifacts, low quality"
)


# ==============================================================================
# 1. Symbolic MDP Loader (YAML + RDDL + states.jsonl + transitions.jsonl)
# ==============================================================================
def load_symbolic_specs() -> Dict[str, Any]:
    yaml_path = SOURCE / "hospital.yaml"
    domain_rddl_path = SOURCE / "hospital_domain.rddl"
    instance_rddl_path = SOURCE / "hospital_instance.rddl"
    states_path = ASSETS / "states.jsonl"
    transitions_path = ASSETS / "transitions.jsonl"

    for p in [yaml_path, domain_rddl_path, instance_rddl_path, states_path, transitions_path]:
        if not p.exists():
            raise FileNotFoundError(f"Required game specification file missing: {p}")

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
    """Resolves exact states.jsonl & transitions.jsonl records matching runs/rollout_10_steps."""
    states = specs["states"]
    trans_by_from = specs["transitions_by_from"]

    init_state = states[0]
    cur_id = 0
    steps: List[Dict[str, Any]] = []

    for idx, (action_name, target_sid, note, stem) in enumerate(ROLLOUT_10_SPEC, 1):
        from_state = states[cur_id]
        to_state = states[target_sid]

        # Find direct transition or 2-hop (Move + auto-Interact) transition records from transitions.jsonl
        direct = [t for t in trans_by_from.get(cur_id, []) if int(t["to"]) == target_sid]
        matched_transitions: List[Dict[str, Any]] = []
        if direct:
            matched_transitions = [direct[0]]
        else:
            # 2-hop: e.g., MoveUp to (3,3) then CoordinateStaff(nurse)
            for t1 in trans_by_from.get(cur_id, []):
                if t1["action_name"] == action_name:
                    mid = int(t1["to"])
                    t2s = [t for t in trans_by_from.get(mid, []) if int(t["to"]) == target_sid]
                    if t2s:
                        matched_transitions = [t1, t2s[0]]
                        break

        if not matched_transitions:
            raise ValueError(f"Could not find transitions.jsonl path for step {idx}: {cur_id} -> {target_sid}")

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
# 2. Open-Source VLM Visual Planner (Qwen3.8-27B)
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

    def _generate(self, messages: List[Dict[str, Any]], max_new_tokens: int = 512) -> str:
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

    def plan_initial_state_prompt(
        self,
        specs: Dict[str, Any],
        init_state: Dict[str, Any],
        sample_transitions: List[Dict[str, Any]],
    ) -> str:
        """Reads ALL raw YAML, RDDL, states.jsonl, and transitions.jsonl files and writes
        a wide-angle full-4x4-grid text-to-image prompt showing ALL 16 MDP cells completely."""
        hud = format_hud(init_state["ints"])
        sample_states_json = "\n".join(
            json.dumps(specs["states"][sid]) for sid in sorted(specs["states"].keys())[:6]
        )
        sample_trans_json = "\n".join(json.dumps(t) for t in sample_transitions[:6])

        system_msg = (
            "You are an expert visual world-model director for a stylized 3D isometric miniature "
            "hospital management video game (like Two Point Hospital / Sims 3D cutaway diorama). "
            "Read the formal symbolic game files (YAML, RDDL domain, RDDL instance, states.jsonl, "
            "transitions.jsonl) and write ONE crystal-clear, concise image generation prompt "
            "(220-300 words) for Qwen-Image. The MOST CRITICAL requirement is a PULLED-BACK WIDE-ANGLE "
            "3D ISOMETRIC DIORAMA VIEW showing the ENTIRE floating square 4x4 hospital building "
            "(all 4 corners and all 16 rooms/grid cells completely visible inside the frame, "
            "surrounded on all four outer sides by a clean solid dark slate-teal void background so "
            "NOT A SINGLE CORNER OR CELL IS CROPPED). Output ONLY the prompt paragraph."
        )

        user_msg = f"""Read ALL of the following symbolic game definition files carefully:

=== 1. hospital.yaml ===
{specs['yaml_text']}

=== 2. hospital_domain.rddl ===
{specs['domain_rddl_text']}

=== 3. hospital_instance.rddl ===
{specs['instance_rddl_text']}

=== 4. states.jsonl (Initial State id=0 + sample states) ===
{sample_states_json}

=== 5. transitions.jsonl (Sample transitions) ===
{sample_trans_json}

TASK:
Write a single cohesive text-to-image prompt to render the INITIAL STATE (id=0):
  state_0 = {json.dumps(init_state)}

MANDATORY FULL-BUILDING 3D ISOMETRIC DIORAMA REQUIREMENTS:
1. Flat 2D Video-Game Top HUD Banner (SEPARATE FROM THE 3D BUILDING!):
   - Across the VERY TOP EDGE of the 2D image canvas (a flat horizontal 2D UI header bar completely separate from the 3D hospital below — NEVER paint or wrap any text onto the 3D hospital walls!), render a full-width solid dark navy-charcoal bar containing centered, crisp, legible white sans-serif text with generous empty dark margins on both left and right edges, reading exactly:
     "{hud}"
2. Pulled-Back Wide-Angle Floating 3D Isometric 4x4 Checkerboard Hospital Diorama (ALL 16 CELLS 100% VISIBLE!):
   - Below the top HUD bar, centered cleanly against a solid dark slate-teal void background with wide empty margin on ALL FOUR SIDES (left, right, top, bottom — ZERO cropped corners!), render ONE complete standalone floating 3D isometric miniature hospital platform (stylized 3D game art with clean soft lighting and shadows).
   - The hospital floor is ONE single open, flat 4x4 checkerboard grid of EXACTLY 16 equal square floor tiles (4 tiles along the x-axis from left/bottom to right/bottom, 4 tiles along the y-axis from bottom to top), alternating bright turquoise and warm cream tiles so every single one of the 16 MDP grid squares is crystal-clear and unobstructed!
   - Place ONLY two clean white exterior back walls along the upper-left and upper-right outer edges of the 4x4 square platform (with NO text on the walls and NO interior partition walls blocking or hiding any of the 16 grid squares!).
3. Exact Initial Placement of Strictly 6 Miniature 3D Isometric Entities (STRICTLY ONE OF EACH — NO duplicate beds, NO duplicate desks, NO duplicate people!):
   - Square (1,1) [bottom-left corner square]: ONE full-body male hospital administrator standing upright wearing a bright tailored royal-blue suit, white shirt, red tie, and holding a clipboard.
   - Square (2,2) [inner-lower-left square]: ONE fatigued elderly patient sitting in a wheelchair next to a compact bedside vitals monitor.
   - Square (3,2) [inner-lower-right square]: ONE young child patient resting in ONE single white pediatric hospital bed with a small teddy bear on a tiny nightstand.
   - Square (2,3) [inner-upper-left square]: ONE hospital surgeon in green surgical scrubs, surgical cap, and mask standing beside a single operating table.
   - Square (3,3) [inner-upper-right square]: ONE smiling nurse in a crisp white nurse uniform with a red-cross cap standing behind ONE curved turquoise nursing station desk.
   - Square (4,4) [top corner square]: neat metal hospital storage shelves packed with blue and white medical boxes, bottles, and IV supplies (no person standing inside).
4. All 10 remaining grid squares of the 4x4 checkerboard — (2,1), (3,1), (4,1), (1,2), (4,2), (1,3), (4,3), (1,4), (2,4), (3,4) — must be completely EMPTY clean alternating turquoise/cream floor tiles with NO furniture and NO extra people.

Output ONLY the final text-to-image prompt paragraph."""

        return self._generate(
            [{"role": "system", "content": system_msg}, {"role": "user", "content": user_msg}],
            max_new_tokens=500,
        )

    def plan_step_edit_prompt(
        self,
        init_frame: Image.Image,
        step_info: Dict[str, Any],
        yaml_entities_summary: str,
    ) -> str:
        """Inspects the verified full-grid initial frame S_0 alongside the exact transition
        records from states.jsonl and transitions.jsonl, and writes a crisp S_0-anchored
        edit instruction for Qwen-Image-Edit-2511."""
        from_s = step_info["from_state"]
        to_s = step_info["to_state"]
        act = step_info["action_name"]
        note = step_info["note"]
        trs = step_info["transitions"]

        next_hud = format_hud(to_s["ints"])
        to_pos = (to_s["px"], to_s["py"])

        # Exact visual tile descriptions matching the full 4x4 checkerboard isometric diorama
        cell_descriptions = {
            (1, 1): "the far-left corner cream square tile of the 4x4 checkerboard hospital platform",
            (2, 1): "the empty bright turquoise square tile immediately down-right of the far-left corner (between the left corner and the child's pediatric bed)",
            (3, 1): "the bottom-front square tile along the front-left edge",
            (4, 1): "the bottom corner bright turquoise square tile",
            (2, 2): "the cream square tile in the middle-left containing the EXISTING elderly patient sitting in the wheelchair and vitals monitor",
            (3, 2): "the cream square tile in the lower-middle containing the EXISTING child resting in the white pediatric bed with the teddy bear",
            (2, 3): "the cream square tile in the center-right containing the EXISTING green-scrubs surgeon standing beside the operating table",
            (3, 3): "the far-right corner cream square tile containing the EXISTING smiling white-uniform nurse standing behind the curved turquoise reception desk",
            (4, 3): "the empty turquoise square tile between the far-right nurse station, the surgeon, and the upper-right empty cream tile (leading directly toward the top corner supply shelves)",
            (4, 4): "the top corner turquoise square tile against the white back wall containing the EXISTING metal medical supply shelves stacked with blue and white medical boxes",
        }
        dest_desc = cell_descriptions.get(to_pos, f"grid cell {to_pos}")

        # Determine character pose for this exact step
        if act == "TreatPatient" and to_pos == (2, 2):
            pose_instruction = (
                f"standing on {dest_desc} right beside the EXISTING elderly wheelchair patient, leaning slightly "
                f"forward checking his clipboard and gently examining the elderly patient (keep the wheelchair "
                f"and elderly patient 100% intact and clearly visible!)"
            )
        elif act == "TreatPatient" and to_pos == (3, 2):
            pose_instruction = (
                f"standing on {dest_desc} right beside the EXISTING white pediatric hospital bed, leaning slightly "
                f"forward checking his clipboard and gently checking on the child patient (keep the child, "
                f"bed, and teddy bear 100% intact and clearly visible!)"
            )
        elif step_info["step_idx"] == 6 and to_pos == (3, 3):
            pose_instruction = (
                f"standing on {dest_desc} right in front of the EXISTING curved turquoise reception desk at the "
                f"far-right corner, facing the EXISTING smiling white-uniform nurse and holding up his clipboard "
                f"in friendly coordination (DO NOT move or duplicate the reception desk or nurse!)"
            )
        elif step_info["step_idx"] == 7 and to_pos == (2, 3):
            pose_instruction = (
                f"standing on {dest_desc} right beside the EXISTING green-scrubs surgeon and operating table, "
                f"facing the surgeon and holding up his clipboard in active staff coordination (keep the surgeon "
                f"in green scrubs and operating table 100% intact!)"
            )
        elif step_info["step_idx"] == 10 and to_pos == (4, 4):
            pose_instruction = (
                f"standing on {dest_desc} right in front of the EXISTING metal medical supply shelves at the "
                f"top corner, facing the shelves while holding a small white medical box and checking inventory on his clipboard"
            )
        else:
            pose_instruction = (
                f"standing upright naturally on {dest_desc}, holding his clipboard "
                f"(positioned neatly beside any furniture/character already on that tile, never overlapping or duplicating any desk, bed, or staff)"
            )

        system_msg = (
            "You are a precise visual game-engine editor writing a single concise image-editing "
            "instruction (115-165 words) for Qwen-Image-Edit-2511. Look carefully at the attached "
            "full 4x4 checkerboard 3D isometric hospital diorama (where ALL 16 grid tiles are visible "
            "and the royal-blue-suited administrator starts on the far-left corner cream tile). Write an "
            "exact edit instruction that removes ONLY the royal-blue-suited administrator from the far-left "
            "corner tile, places him on the specified target tile, updates ONLY the top 2D HUD banner text, "
            "and preserves ALL 16 checkerboard floor tiles, the two white back walls, the dark slate-teal "
            "background, and ALL 5 other existing entities 100% identically without duplicating anything or "
            "adding floating icons. Output ONLY the edit prompt text."
        )

        user_text = f"""Look carefully at the attached full 4x4 checkerboard 3D isometric hospital initial image (State 0).

EXACT STEP & SYMBOLIC TRANSITION RECORD (from states.jsonl & transitions.jsonl):
- Step {step_info['step_idx']}/10 | Action: {act} | Note: {note}
- From state {from_s['id']} pos=({from_s['px']},{from_s['py']}) -> To state {to_s['id']} pos={to_pos}
- Target state JSON: {json.dumps(to_s)}
- Matched transition JSON(s): {json.dumps(trs)}
- Exact destination tile on the 4x4 checkerboard: {dest_desc}
- Exact required Top HUD text: "{next_hud}"
- Domain entities: {yaml_entities_summary}

YOUR EDIT PROMPT MUST STRICTLY INSTRUCT Qwen-Image-Edit-2511 TO:
1. Keep the EXACT same pulled-back full 4x4 checkerboard 3D isometric hospital platform, dark slate-teal outer background, white back walls, and ALL 16 turquoise-and-cream square tiles 100% identical and uncropped.
2. Completely remove the royal-blue-suited hospital administrator from his starting far-left corner cream tile, cleanly leaving that cream floor square completely empty.
3. Place the EXACT SAME royal-blue-suited hospital administrator (identical face, brown hair, royal-blue suit, white shirt, red tie, clipboard, exact same miniature 3D scale) {pose_instruction}.
4. Strictly ONLY ONE royal-blue-suited administrator in the entire image. Keep EVERY existing character and object in its exact original tile from the attached image with ZERO duplicates and ZERO deletions: elderly wheelchair patient + monitor, child in white bed + teddy bear, green-scrubs surgeon + operating table, smiling white-uniform nurse + curved turquoise desk at the far-right corner, and metal supply shelves at the top corner. Do NOT duplicate any reception desk or character and do NOT add floating numbers or glowing orbs.
5. Keep the exact same rounded dark-navy 2D HUD pill bar at the top edge, updating its centered crisp white text to read EXACTLY: "{next_hud}".

Write ONLY the final edit prompt (115-165 words)."""

        return self._generate(
            [
                {"role": "system", "content": system_msg},
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": init_frame},
                        {"type": "text", "text": user_text},
                    ],
                },
            ],
            max_new_tokens=320,
        )


# ==============================================================================
# 3. Open-Source Unified Image Generator & Editor (Qwen/Qwen-Image-Edit-2511)
# ==============================================================================
class OpenSourceImageEngine:
    def __init__(self, model_id: str, device: str = "cuda:1"):
        from diffusers import QwenImageEditPlusPipeline, QwenImagePipeline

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

        self.t2i_pipe = QwenImagePipeline(
            scheduler=self.edit_pipe.scheduler,
            vae=self.edit_pipe.vae,
            text_encoder=self.edit_pipe.text_encoder,
            tokenizer=self.edit_pipe.tokenizer,
            transformer=self.edit_pipe.transformer,
        )
        self.t2i_pipe.set_progress_bar_config(disable=True)
        self.load_time_s = time.time() - t0
        print(f"[IMG] Loaded Qwen-Image-Edit-2511 (T2I + Edit shared weights) in {self.load_time_s:.2f}s!")

    def generate_initial(
        self, prompt: str, width: int, height: int, steps: int, cfg_scale: float, seed: int
    ) -> Image.Image:
        gen = torch.Generator(device=self.device).manual_seed(seed)
        with torch.inference_mode():
            out = self.t2i_pipe(
                prompt=prompt,
                negative_prompt=NEGATIVE_PROMPT_T2I,
                width=width,
                height=height,
                num_inference_steps=steps,
                true_cfg_scale=cfg_scale,
                generator=gen,
            )
        return out.images[0].convert("RGB")

    def edit_step(
        self, base_image: Image.Image, prompt: str, width: int, height: int, steps: int, cfg_scale: float, seed: int
    ) -> Image.Image:
        gen = torch.Generator(device=self.device).manual_seed(seed)
        with torch.inference_mode():
            out = self.edit_pipe(
                image=base_image,
                prompt=prompt,
                negative_prompt=NEGATIVE_PROMPT_EDIT,
                width=width,
                height=height,
                num_inference_steps=steps,
                true_cfg_scale=cfg_scale,
                generator=gen,
            )
        return out.images[0].convert("RGB")


# ==============================================================================
# 4. Montage & Time Profiling Report Builders
# ==============================================================================
def build_trajectory_montage(
    frames_meta: List[Dict[str, Any]], out_path: Path, cols: int = 4, tile_w: int = 384, tile_h: int = 439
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
        font_big = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
        font_sub = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 13)
        font_cap = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 13)
        font_sm = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 11)
    except Exception:
        font_big = font_sub = font_cap = font_sm = ImageFont.load_default()

    draw.text(
        (pad, 14),
        "Hospital Heroes: Open-Source Full-Grid 10-Step Action Rollout (Qwen3.8-27B + Qwen-Image-Edit-2511)",
        fill=(100, 195, 255),
        font=font_big,
    )
    draw.text(
        (pad, 44),
        "All 16 MDP grid cells (4x4) visible | Same 10-step trajectory as runs/rollout_10_steps | IITD Pragya 2x NVIDIA A100-SXM4-80GB",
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
    """Writes both a clean Markdown table (`time_profiling.md`) and structured JSON (`time_profiling.json`)."""
    total_vlm_s = sum(r["vlm_plan_time_s"] for r in records)
    total_img_s = sum(r["img_gen_time_s"] for r in records)
    total_infer_s = sum(r["step_total_time_s"] for r in records)
    action_records = [r for r in records if r["step"] > 0]
    avg_action_s = (
        sum(r["step_total_time_s"] for r in action_records) / len(action_records) if action_records else 0.0
    )
    avg_action_vlm_s = (
        sum(r["vlm_plan_time_s"] for r in action_records) / len(action_records) if action_records else 0.0
    )
    avg_action_img_s = (
        sum(r["img_gen_time_s"] for r in action_records) / len(action_records) if action_records else 0.0
    )

    gpu_lines = "\n".join(
        f"- **GPU {g['index']}**: `{g['name']}` ({g['total_vram_gb']:.1f} GB VRAM) — Assigned: {g['assigned_model']} "
        f"(Peak Allocated: `{g.get('peak_vram_gb', 0.0):.2f} GB`)"
        for g in hw_info["gpus"]
    )

    md_lines = [
        "# Open-Source 10-Step Hospital Rollout — Time & GPU Profiling Report",
        "",
        "## 1. Hardware & Cluster Environment",
        "",
        f"- **Cluster**: IIT Delhi Pragya HPC (`pragya.iitd.ac.in`)",
        f"- **Compute Node**: `{hw_info['hostname']}`",
        f"- **PBS Job ID**: `{hw_info['pbs_jobid']}` (Project: `neuro.symbolic.spons`)",
        f"- **Number of GPUs Used**: **{hw_info['num_gpus']}**",
        f"- **GPU Model**: **{hw_info['gpu_summary']}**",
        gpu_lines,
        f"- **Precision**: `torch.bfloat16` | **Resolution**: `{args.width}x{args.height}` | **Denoising Steps**: `{args.steps}` | **True CFG**: `{args.cfg}`",
        f"- **PyTorch / CUDA**: PyTorch `{hw_info['torch_version']}` (CUDA `{hw_info['cuda_version']}`)",
        "",
        "## 2. One-Time Model Initialization Times",
        "",
        "| Model | Role | Device | Load Time (s) |",
        "| :--- | :--- | :--- | ---: |",
        f"| `Qwen3.8-27B` (27B VLM) | Symbolic Spec Parser (YAML/RDDL/JSONL) & Visual Planner | `cuda:0` | {load_times['vlm_load_s']:.2f} |",
        f"| `Qwen/Qwen-Image-Edit-2511` (20B MMDiT + Qwen2.5-VL-7B) | Initial T2I (`QwenImagePipeline`) + Action Edits (`QwenImageEditPlusPipeline`) | `cuda:1` | {load_times['img_load_s']:.2f} |",
        f"| **Total Model Load Overhead** | Both models resident simultaneously (zero reload overhead) | 2× A100 | **{load_times['vlm_load_s'] + load_times['img_load_s']:.2f}** |",
        "",
        "## 3. Per-Step Time Profiling Table",
        "",
        "| Step | Action | Grid Transition | State ID | HUD Score | VLM Plan Time (s) | Image Gen/Edit Time (s) | Total Step Time (s) | Output File |",
        "| :---: | :--- | :---: | :---: | :---: | ---: | ---: | ---: | :--- |",
    ]

    for r in records:
        trans_str = f"({r['pos'][0]},{r['pos'][1]})" if r["step"] == 0 else f"({r['from_pos'][0]},{r['from_pos'][1]}) -> ({r['to_pos'][0]},{r['to_pos'][1]})"
        sid_str = str(r["state_id"]) if r["step"] == 0 else f"{r['from_state_id']} -> {r['to_state_id']}"
        score_str = f"{r['ints'][3]}/8"
        label = "Turn 0 (Init)" if r["step"] == 0 else f"Step {r['step']:02d}"
        md_lines.append(
            f"| {label} | `{r['action']}` | `{trans_str}` | `{sid_str}` | `{score_str}` | "
            f"{r['vlm_plan_time_s']:.2f} | {r['img_gen_time_s']:.2f} | **{r['step_total_time_s']:.2f}** | `{r['image']}` |"
        )

    md_lines.extend(
        [
            "",
            "## 4. Aggregate Timing Summary",
            "",
            "| Metric | Value |",
            "| :--- | ---: |",
            f"| Total Frames Generated (Turn 0 + 10 Actions) | {len(records)} frames |",
            f"| Turn 0 Initial State Time (VLM + Pure T2I) | {records[0]['step_total_time_s']:.2f} s ({records[0]['vlm_plan_time_s']:.2f} s VLM + {records[0]['img_gen_time_s']:.2f} s T2I) |",
            f"| Average Action Step Time (Steps 1–10) | **{avg_action_s:.2f} s/step** ({avg_action_vlm_s:.2f} s VLM + {avg_action_img_s:.2f} s Edit) |",
            f"| Effective Action Rollout Throughput | {1.0 / avg_action_s if avg_action_s > 0 else 0.0:.4f} FPS ({60.0 / avg_action_s if avg_action_s > 0 else 0.0:.2f} steps/min) |",
            f"| Total Inference Time (All 11 Frames) | {total_infer_s:.2f} s ({total_infer_s / 60.0:.2f} min) |",
            f"| Total VLM Reasoning Time (`Qwen3.8-27B`) | {total_vlm_s:.2f} s |",
            f"| Total Image Diffusion Time (`Qwen-Image-Edit-2511`) | {total_img_s:.2f} s |",
            f"| End-to-End Job Wall Time (incl. Model Loads + Montage) | **{total_wall_s:.2f} s ({total_wall_s / 60.0:.2f} min)** |",
            "",
        ]
    )

    md_path = out_dir / "time_profiling.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    json_path = out_dir / "time_profiling.json"
    json_path.write_text(
        json.dumps(
            {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "hardware": hw_info,
                "config": {
                    "width": args.width,
                    "height": args.height,
                    "steps": args.steps,
                    "cfg": args.cfg,
                    "seed": args.seed,
                },
                "model_load_times_s": load_times,
                "per_step": records,
                "summary": {
                    "num_frames": len(records),
                    "total_vlm_time_s": round(total_vlm_s, 2),
                    "total_img_time_s": round(total_img_s, 2),
                    "total_inference_time_s": round(total_infer_s, 2),
                    "avg_action_step_time_s": round(avg_action_s, 2),
                    "avg_action_vlm_time_s": round(avg_action_vlm_s, 2),
                    "avg_action_img_time_s": round(avg_action_img_s, 2),
                    "throughput_fps": round(1.0 / avg_action_s, 5) if avg_action_s > 0 else 0.0,
                    "end_to_end_wall_time_s": round(total_wall_s, 2),
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[✓] Saved time profiling report -> {md_path} and {json_path}")


# ==============================================================================
# 5. Main Orchestrator
# ==============================================================================
def main():
    t_wall_start = time.time()
    parser = argparse.ArgumentParser(description="Open-Source Full-Grid 10-Step Rollout + GPU Profiling")
    parser.add_argument("--out", type=str, default="runs/opensource_rollout_10_steps", help="Output directory")
    parser.add_argument("--vlm-path", type=str, default=DEFAULT_VLM_PATH)
    parser.add_argument("--img-model", type=str, default=DEFAULT_IMAGE_MODEL_ID)
    parser.add_argument("--width", type=int, default=896)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--cfg", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--init-candidates",
        type=str,
        default="",
        help="Optional comma-separated seeds to ONLY generate Turn 0 candidates for visual inspection (e.g. '42,101,202')",
    )
    args = parser.parse_args()

    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    prompts_dir = out_dir / "prompts"
    prompts_dir.mkdir(exist_ok=True)

    n_gpus = torch.cuda.device_count()
    if n_gpus < 1:
        raise RuntimeError("No CUDA GPUs visible! Run on Pragya GPU compute nodes.")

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

    gpu_summary = f"{n_gpus}x {gpus_meta[0]['name']} ({gpus_meta[0]['total_vram_gb']:.0f} GB each)"
    hw_info = {
        "hostname": socket.gethostname(),
        "pbs_jobid": os.environ.get("PBS_JOBID", "interactive"),
        "num_gpus": n_gpus,
        "gpu_summary": gpu_summary,
        "gpus": gpus_meta,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda or "unknown",
        "python_version": platform.python_version(),
    }

    print("=" * 84)
    print("OPEN-SOURCE FULL-GRID 10-STEP HOSPITAL ROLLOUT + TIME PROFILING")
    print(f"Host:        {hw_info['hostname']} | PBS Job: {hw_info['pbs_jobid']}")
    print(f"GPUs:        {gpu_summary}")
    print(f"Resolution:  {args.width}x{args.height} | Steps={args.steps} | CFG={args.cfg} | Seed={args.seed}")
    print(f"Output Dir:  {out_dir}")
    print("=" * 84)

    specs = load_symbolic_specs()
    init_state, traj_steps = build_rollout_10_trajectory(specs)
    parsed_yaml = yaml.safe_load(specs["yaml_text"])
    yaml_entities_summary = "; ".join(
        f"{item['name']}: {item['image_prompt']}" for item in parsed_yaml.get("domain", [])
    )

    print(f"\n[Specs] Verified exact 10-step rollout matching runs/rollout_10_steps:")
    for st in traj_steps:
        print(
            f"  Step {st['step_idx']:02d}: {st['action_name']:14s} "
            f"({st['from_state']['px']},{st['from_state']['py']})->({st['to_state']['px']},{st['to_state']['py']}) "
            f"state {st['from_state']['id']}->{st['to_state']['id']} ints={st['to_state']['ints']} [{st['note'] or 'Move'}]"
        )

    planner = OpenSourceVisualPlanner(args.vlm_path, device=vlm_device)
    img_engine = OpenSourceImageEngine(args.img_model, device=img_device)
    load_times = {
        "vlm_load_s": round(planner.load_time_s, 2),
        "img_load_s": round(img_engine.load_time_s, 2),
    }

    # --------------------------------------------------------------------------
    # TURN 0: Full 4x4 Grid Initial State S_0
    # --------------------------------------------------------------------------
    print("\n" + "-" * 80)
    print("[Turn 0] Synthesizing full-4x4-grid Initial State S_0 prompt via Qwen3.8-27B...")
    t_plan0 = time.time()
    sample_trans = [st["transitions"][0] for st in traj_steps[:6]]
    init_prompt = planner.plan_initial_state_prompt(specs, init_state, sample_trans)
    plan0_s = time.time() - t_plan0
    (prompts_dir / "step_000_initial_prompt.txt").write_text(init_prompt, encoding="utf-8")
    print(f"[Turn 0] Prompt ({plan0_s:.2f}s):\n{init_prompt}\n")

    if args.init_candidates.strip():
        cand_seeds = [int(s.strip()) for s in args.init_candidates.split(",") if s.strip()]
        print(f"[Candidates Mode] Generating {len(cand_seeds)} Turn 0 candidates: {cand_seeds}")
        for s in cand_seeds:
            t0 = time.time()
            im = img_engine.generate_initial(init_prompt, args.width, args.height, args.steps, args.cfg, seed=s)
            dt = time.time() - t0
            p = out_dir / f"candidate_init_seed_{s}.png"
            im.save(p)
            print(f"  [✓] Saved {p.name} ({dt:.2f}s)")
        return

    print("[Turn 0] Generating Initial State S_0 image via Qwen-Image (pure Text-to-Image)...")
    t_gen0 = time.time()
    frame_0 = img_engine.generate_initial(init_prompt, args.width, args.height, args.steps, args.cfg, seed=args.seed)
    gen0_s = time.time() - t_gen0
    frame_0_path = out_dir / "step_000_initial.png"
    frame_0.save(frame_0_path)
    print(f"[✓] Saved Turn 0 S_0 ({gen0_s:.2f}s) -> {frame_0_path.name}")

    frames_meta: List[Dict[str, Any]] = [
        {
            "step": 0,
            "path": frame_0_path,
            "title": "Turn 0: Initial State S_0",
            "subtitle": "Admin: (1,1) | Score: 0/8",
        }
    ]
    records: List[Dict[str, Any]] = [
        {
            "step": 0,
            "action": "INITIAL_STATE",
            "state_id": init_state["id"],
            "pos": [init_state["px"], init_state["py"]],
            "ints": init_state["ints"],
            "hud": format_hud(init_state["ints"]),
            "vlm_plan_time_s": round(plan0_s, 2),
            "img_gen_time_s": round(gen0_s, 2),
            "step_total_time_s": round(plan0_s + gen0_s, 2),
            "image": frame_0_path.name,
            "prompt": init_prompt,
        }
    ]

    # --------------------------------------------------------------------------
    # TURNS 1..10: Exact 10-Step Sequence Matching runs/rollout_10_steps
    # --------------------------------------------------------------------------
    for st in traj_steps:
        idx = st["step_idx"]
        act = st["action_name"]
        from_s = st["from_state"]
        to_s = st["to_state"]
        stem = st["filename_stem"]
        note = st["note"]

        print("\n" + "-" * 80)
        print(
            f"[Step {idx:02d}/10] Action: {act} ({from_s['px']},{from_s['py']})->({to_s['px']},{to_s['py']}) | "
            f"HUD: {format_hud(to_s['ints'])}"
        )

        t_plan = time.time()
        edit_prompt = planner.plan_step_edit_prompt(frame_0, st, yaml_entities_summary)
        plan_s = time.time() - t_plan
        (prompts_dir / f"{stem}_prompt.txt").write_text(edit_prompt, encoding="utf-8")
        print(f"  [VLM Edit Prompt ({plan_s:.2f}s)]:\n  {edit_prompt}\n")

        t_gen = time.time()
        next_frame = img_engine.edit_step(
            base_image=frame_0,
            prompt=edit_prompt,
            width=args.width,
            height=args.height,
            steps=args.steps,
            cfg_scale=args.cfg,
            seed=args.seed + idx * 17,
        )
        gen_s = time.time() - t_gen

        out_frame_path = out_dir / f"{stem}.png"
        next_frame.save(out_frame_path)
        print(f"  [✓] Saved {out_frame_path.name} (VLM={plan_s:.2f}s, Edit={gen_s:.2f}s, Total={plan_s + gen_s:.2f}s)")

        sub_extra = ""
        if idx == 3:
            sub_extra = " | Treats P1"
        elif idx == 5:
            sub_extra = " | Treats P2"
        elif idx == 6:
            sub_extra = " | Energy: 1/3"
        elif idx == 7:
            sub_extra = " | Energy: 2/3"
        elif idx == 10:
            sub_extra = " | Res: 1/5"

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
                "from_pos": [from_s["px"], from_s["py"]],
                "to_pos": [to_s["px"], to_s["py"]],
                "ints": to_s["ints"],
                "hud": format_hud(to_s["ints"]),
                "vlm_plan_time_s": round(plan_s, 2),
                "img_gen_time_s": round(gen_s, 2),
                "step_total_time_s": round(plan_s + gen_s, 2),
                "image": out_frame_path.name,
                "prompt": edit_prompt,
            }
        )

    # Record peak VRAM per GPU
    for g in hw_info["gpus"]:
        g["peak_vram_gb"] = round(torch.cuda.max_memory_allocated(g["index"]) / (1024 ** 3), 2)

    montage_path = out_dir / "opensource_rollout_10_steps_montage.png"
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

    print("\n" + "=" * 84)
    print(f"COMPLETE! 11 frames + montage + time_profiling.md saved to {out_dir}")
    print(f"Total End-to-End Wall Time: {total_wall_s:.2f}s ({total_wall_s / 60.0:.2f} min)")
    print("=" * 84)


if __name__ == "__main__":
    main()
