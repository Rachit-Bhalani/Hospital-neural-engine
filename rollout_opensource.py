#!/usr/bin/env python3
"""Open-Source Multi-Turn Visual World Model Rollout (Pragya A100 GPUs).

Replaces proprietary Gemini API calls with a 100% open-source two-stage pipeline:
  1. Symbolic Spec Reader & Visual State Planner:
       Qwen3.8-27B (27B Native Multimodal Vision-Language Model)
     - Reads ALL raw symbolic game specification files:
         * assets/source/hospital.yaml
         * assets/source/hospital_domain.rddl
         * assets/source/hospital_instance.rddl
         * assets/states.jsonl
         * assets/transitions.jsonl
     - Turn 0: Synthesizes a detailed, spatially grounded initial-state visual
       generation prompt directly from the YAML, RDDL, and initial state JSON.
     - Turns 1..T: Inspects the actual previously generated frame S_{t-1}
       (and anchor S_0) together with the exact transition JSON from
       transitions.jsonl and target state JSON from states.jsonl, and writes a
       visually grounded step-by-step image-editing instruction.

  2. Unified Open-Source Image Generator & Instruction-Guided Image Editor:
       Qwen/Qwen-Image-Edit-2511 (20B MMDiT + Qwen2.5-VL-7B)
     - Turn 0: Instantiated via QwenImagePipeline (pure Text-to-Image sharing
       the exact same GPU weights) to generate Initial State S_0 from scratch.
     - Turns 1..T: Uses QwenImageEditPlusPipeline (instruction-guided editing)
       to sequentially generate S_1, S_2, ..., S_T from S_{t-1}.

Hardware:
  - Designed for 2x NVIDIA A100-80GB GPUs on IIT Delhi Pragya cluster
    (GPU 0: Qwen3.8-27B, GPU 1: Qwen/Qwen-Image-Edit-2511).
  - Automatically falls back to sequential single-GPU loading if only 1 GPU is
    visible.

Usage:
  python3 rollout_opensource.py \
      --out runs/opensource_rollout \
      --steps 40 \
      --cfg 4.0
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
SOURCE = ASSETS / "source"

DEFAULT_VLM_PATH = "/home/cse/staff/sanyam.cstaff/scratch/models/Qwen3.8-27B"
DEFAULT_IMAGE_MODEL_ID = "Qwen/Qwen-Image-Edit-2511"

# Default 13-step trajectory verified against assets/states.jsonl & assets/transitions.jsonl
# Covers every single action type in Hospital_Heroes:
#   MoveRight, MoveUp, MoveLeft, TreatPatient (x2), CoordinateStaff (x2), RestockResources (x1)
DEFAULT_ACTIONS = (
    "MoveRight,MoveUp,TreatPatient,MoveRight,TreatPatient,"
    "MoveUp,CoordinateStaff,MoveLeft,CoordinateStaff,"
    "MoveRight,MoveRight,MoveUp,RestockResources"
)

NEGATIVE_PROMPT_T2I = (
    "blurry, low quality, distorted text, garbled HUD, misspelled letters, "
    "duplicate protagonist, two administrators, cluttered unreadable grid, "
    "dark shadows, photorealistic photo, messy perspective, extra random people, watermark"
)

NEGATIVE_PROMPT_EDIT = (
    "duplicate character, two administrators in royal blue suit, ghosting, "
    "floating numbers, floating glowing orbs, floating badges, disappearing patients, "
    "missing wheelchair patient, missing nurse, missing surgeon, missing child, "
    "blurry text, garbled HUD, clipped text, altered walls, moved furniture, "
    "extra people, distorted faces, color bleed, artifacts, low quality"
)


# ==============================================================================
# 1. Symbolic MDP Loader (YAML + RDDL + states.jsonl + transitions.jsonl)
# ==============================================================================
def load_symbolic_specs() -> Dict[str, Any]:
    """Loads all raw specification files and parses states.jsonl / transitions.jsonl."""
    yaml_path = SOURCE / "hospital.yaml"
    domain_rddl_path = SOURCE / "hospital_domain.rddl"
    instance_rddl_path = SOURCE / "hospital_instance.rddl"
    states_path = ASSETS / "states.jsonl"
    transitions_path = ASSETS / "transitions.jsonl"

    for p in [yaml_path, domain_rddl_path, instance_rddl_path, states_path, transitions_path]:
        if not p.exists():
            raise FileNotFoundError(f"Required game specification file missing: {p}")

    yaml_text = yaml_path.read_text(encoding="utf-8")
    domain_rddl_text = domain_rddl_path.read_text(encoding="utf-8")
    instance_rddl_text = instance_rddl_path.read_text(encoding="utf-8")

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
        "yaml_text": yaml_text,
        "domain_rddl_text": domain_rddl_text,
        "instance_rddl_text": instance_rddl_text,
        "states": states,
        "transitions_by_from": transitions_by_from,
    }


def trace_trajectory(
    action_names: List[str],
    states: Dict[int, Dict[str, Any]],
    transitions_by_from: Dict[int, List[Dict[str, Any]]],
    init_state_id: int = 0,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Traces exact transitions through states.jsonl & transitions.jsonl."""
    cur_id = init_state_id
    init_state = states[cur_id]
    steps: List[Dict[str, Any]] = []

    for idx, raw_act in enumerate(action_names, 1):
        act = raw_act.strip()
        avail = transitions_by_from.get(cur_id, [])
        matches = [t for t in avail if t["action_name"] == act]
        if not matches:
            avail_names = [t["action_name"] for t in avail]
            raise ValueError(
                f"Step {idx}: Action '{act}' not found from state {cur_id} "
                f"(pos=({states[cur_id]['px']},{states[cur_id]['py']}), ints={states[cur_id]['ints']}). "
                f"Available transitions: {avail_names}"
            )
        tr = matches[0]
        next_id = int(tr["to"])
        steps.append(
            {
                "step_idx": idx,
                "action_name": act,
                "from_state": states[cur_id],
                "transition": tr,
                "to_state": states[next_id],
            }
        )
        cur_id = next_id

    return init_state, steps


def format_hud(ints: List[int]) -> str:
    """Formats the exact HUD telemetry text from state ints [patients, energy, stock, score]."""
    return (
        f"PATIENTS: {ints[0]}/2 | "
        f"STAFF ENERGY: {ints[1]}/3 | "
        f"RESOURCES: {ints[2]}/5 | "
        f"SCORE: {ints[3]}/8"
    )


# ==============================================================================
# 2. Open-Source VLM Prompt Synthesizer (Qwen3.8-27B)
# ==============================================================================
class OpenSourceVisualPlanner:
    """Uses Qwen3.8-27B (open-source 27B VLM) to read YAML/RDDL/JSONL specs
    and visually inspect S_{t-1} to synthesize crisp diffusion prompts."""

    def __init__(self, model_path: str, device: str = "cuda:0"):
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

        print(f"[VLM] Loading open-source planner '{model_path}' on {device} (bfloat16)...")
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
        print(f"[VLM] Loaded Qwen3.8-27B in {time.time() - t0:.1f}s!")

    def _generate(self, messages: List[Dict[str, Any]], max_new_tokens: int = 512) -> str:
        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        # Extract PIL images in order from messages
        images: List[Image.Image] = []
        for m in messages:
            content = m.get("content")
            if isinstance(content, list):
                for item in content:
                    if item.get("type") == "image" and "image" in item:
                        images.append(item["image"])

        if images:
            inputs = self.processor(
                text=[text],
                images=images,
                padding=True,
                return_tensors="pt",
            ).to(self.device)
        else:
            inputs = self.processor(
                text=[text],
                padding=True,
                return_tensors="pt",
            ).to(self.device)

        with torch.no_grad():
            out_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )

        gen_ids = out_ids[0][inputs["input_ids"].shape[1]:]
        raw = self.processor.decode(gen_ids, skip_special_tokens=True).strip()
        # Strip any residual <think>...</think> block if present
        raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
        # Strip surrounding markdown quotes/code fences if model added them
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
        """Feeds ALL raw YAML, RDDL, states.jsonl, and transitions.jsonl specs to Qwen3.8-27B
        and synthesizes the exact text-to-image prompt for Initial State S_0."""
        hud = format_hud(init_state["ints"])
        sample_states_json = "\n".join(
            json.dumps(specs["states"][sid]) for sid in sorted(specs["states"].keys())[:5]
        )
        sample_trans_json = "\n".join(json.dumps(t) for t in sample_transitions[:6])

        system_msg = (
            "You are an expert visual world-model director for a 2D/3D stylized top-down isometric "
            "grid-based hospital management game. Your job is to read formal symbolic game files "
            "(YAML, RDDL domain, RDDL instance, states.jsonl, transitions.jsonl) and write ONE "
            "crystal-clear, richly detailed, spatially unambiguous image generation prompt for a "
            "diffusion model (Qwen-Image). Output ONLY the final image prompt text, with no "
            "preamble, no bullet-point meta-commentary, and keep it concise (220-320 words) so "
            "nothing gets truncated."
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

=== 5. transitions.jsonl (Sample transitions showing grid movement and actions) ===
{sample_trans_json}

TASK:
Write a single cohesive text-to-image prompt to render the INITIAL STATE (id=0):
  state_0 = {json.dumps(init_state)}

CRITICAL VISUAL REQUIREMENTS YOU MUST INCLUDE IN YOUR PROMPT:
1. Art Style & Perspective: A crisp, brightly lit, stylized 3D top-down isometric cutaway view of a single-floor modern hospital built on a clean, unmistakable 4x4 square grid of rooms and corridors (4 columns left-to-right x=1,2,3,4; 4 rows bottom-to-top y=1,2,3,4). Use turquoise-and-cream ceramic floor tiles with thin neat tile grid boundaries and low white-and-glass medical partition walls so every single grid cell is clearly visible from above.
2. Exact Top HUD Bar: Along the very top edge (64px tall), a solid dark navy-charcoal status banner displaying compact, centered, crisp white sans-serif text with generous empty dark margins on both the far left and far right edges (never touching the edges!), reading exactly:
   "{hud}"
3. Exact Initial Entity Placements from hospital_instance.rddl and hospital.yaml (place each entity strictly in its exact grid cell):
   - Cell (1,1) [bottom-left corner]: player_admin — ONE determined male hospital administrator standing upright wearing a bright tailored royal-blue suit, white dress shirt, red tie, and holding a medical clipboard. (Make his royal-blue suit super distinctive!)
   - Cell (2,2) [column 2, row 2 from bottom]: patient_1 — a fatigued elderly patient sitting in a wheelchair next to a bedside vitals monitor.
   - Cell (3,2) [column 3, row 2 from bottom]: patient_2 — a young child patient resting in a white pediatric hospital bed with a small teddy bear on the nightstand.
   - Cell (2,3) [column 2, row 3 from bottom]: doctor — a hospital surgeon in green surgical scrubs, surgical cap, and mask standing beside an operating table.
   - Cell (3,3) [column 3, row 3 from bottom]: nurse — a smiling nurse in a crisp white nurse uniform with a red-cross nurse cap standing behind a curved nursing station desk.
   - Cell (4,4) [top-right corner]: supply_room — neat metal hospital storage shelves packed with blue and white medical boxes, bottles, and IV supplies (no person standing inside).
4. Empty Corridor Cells: Every other grid cell — (2,1), (3,1), (4,1), (1,2), (4,2), (1,3), (4,3), (1,4), (2,4), (3,4) — must be clean open tiled floor/corridor space with NO extra people or characters, so there is strictly ONLY ONE royal-blue-suited hospital administrator in the entire image.

Output ONLY the final image-generation prompt paragraph."""

        messages = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ]
        return self._generate(messages, max_new_tokens=500)

    def plan_step_edit_prompt(
        self,
        prev_frame: Image.Image,
        init_frame: Image.Image,
        step_info: Dict[str, Any],
        yaml_entities_summary: str,
        anchor_s0: bool = True,
    ) -> str:
        """Visually inspects the generated frames alongside the exact JSON records
        from states.jsonl and transitions.jsonl, and writes a crisp, visually
        anchored editing prompt for Qwen-Image-Edit-2511."""
        from_s = step_info["from_state"]
        to_s = step_info["to_state"]
        tr = step_info["transition"]
        act = step_info["action_name"]
        target = tr.get("target")

        prev_hud = format_hud(from_s["ints"])
        next_hud = format_hud(to_s["ints"])
        hud_changed = prev_hud != next_hud

        from_pos = (from_s["px"], from_s["py"])
        to_pos = (to_s["px"], to_s["py"])

        # Explicit room/landmark mapping from hospital_instance.rddl & hospital.yaml
        cell_landmarks = {
            (1, 1): "the bottom-left corner room (initial starting cell)",
            (2, 1): "the open empty tiled corridor room in the upper-center/bottom-center walkway (no patient or furniture inside)",
            (2, 2): "the room containing the fatigued elderly patient sitting in a wheelchair next to the vitals monitor",
            (3, 2): "the pediatric ward room containing the young child resting in the white hospital bed with the teddy bear on the nightstand",
            (3, 3): "the nursing station room containing the smiling nurse in the white nurse uniform and red-cross cap behind the curved turquoise reception desk",
            (2, 3): "the operating room containing the surgeon in green surgical scrubs, cap, and mask standing beside the operating table",
            (4, 3): "the open tiled hallway just outside/adjacent to the operating room and medical supply shelves",
            (4, 4): "the top-right supply room right in front of the metal hospital storage shelves stocked with blue and white medical boxes and bottles",
        }
        target_landmark = cell_landmarks.get(to_pos, f"grid cell {to_pos}")

        if anchor_s0:
            system_msg = (
                "You are a precise visual game-engine editor writing a single, concise image-editing "
                "instruction (110-165 words) for Qwen-Image-Edit-2511. Look carefully at the attached "
                "initial hospital image (where the royal-blue-suited hospital administrator starts in the "
                "bottom-left corner). Write an exact edit instruction to transform THIS image into the "
                "target game state while keeping EVERY static character (elderly wheelchair patient, "
                "child in pediatric bed, green-scrubs surgeon at operating table, white-uniform nurse at "
                "curved reception desk, and supply shelves) 100% intact and untouched. NEVER add floating "
                "numbers, floating glowing orbs, or duplicate people. Output ONLY the edit prompt text."
            )

            if act.startswith("Move"):
                pose_desc = (
                    f"standing naturally upright on the open floor tiles in {target_landmark}, "
                    f"holding his clipboard, positioned neatly beside any furniture/character without overlapping or clipping them"
                )
            elif act == "TreatPatient":
                pose_desc = (
                    f"standing right beside {target} in {target_landmark}, leaning slightly forward "
                    f"while checking his clipboard and gently examining the patient (keep the patient completely visible and intact!)"
                )
            elif act == "CoordinateStaff":
                pose_desc = (
                    f"standing right beside the {target} in {target_landmark}, turning toward the {target} "
                    f"and holding up his clipboard in friendly discussion (keep the {target}'s exact outfit, face, and position completely intact!)"
                )
            elif act == "RestockResources":
                pose_desc = (
                    f"standing directly in front of the metal medical supply shelves in {target_landmark}, "
                    f"facing the shelves while checking inventory on his clipboard and holding a small white medical box"
                )
            else:
                pose_desc = f"performing {act} in {target_landmark}"

            user_text = f"""Look carefully at the attached initial hospital image (State 0).

TARGET STATE TO RENDER (from states.jsonl & transitions.jsonl):
- Current action executed: {act} (target={target})
- Symbolic transition: state {from_s['id']} ({from_pos}) -> state {to_s['id']} ({to_pos})
- Target state JSON: {json.dumps(to_s)}
- Target destination landmark in the attached image: {target_landmark}
- Exact required Top HUD Bar text: "{next_hud}"
- Domain entities: {yaml_entities_summary}

YOUR EDIT PROMPT MUST STRICTLY INSTRUCT Qwen-Image-Edit-2511 TO:
1. Completely remove the royal-blue-suited hospital administrator from his starting spot in the bottom-left corner of the image, cleanly restoring the cream-and-turquoise floor tiles underneath.
2. Place the EXACT SAME royal-blue-suited hospital administrator (identical face, brown hair, bright royal-blue suit, white shirt, red tie, clipboard, exact same height/scale) {pose_desc}.
3. Ensure there is strictly ONLY ONE royal-blue-suited hospital administrator in the entire image (zero duplicates!).
4. Keep EVERY OTHER CHARACTER AND OBJECT from the attached image 100% present, intact, and completely unchanged: the elderly patient in the wheelchair with vitals monitor, the child in the pediatric bed with teddy bear, the surgeon in green surgical scrubs at the operating table, the smiling nurse in the white uniform with red-cross cap behind the curved turquoise desk, and the metal medical supply shelves. Do NOT erase, morph, or duplicate any of them, and do NOT add any floating numbers, glowing orbs, or icons.
5. Render the centered crisp white text inside the top dark navy HUD banner with generous left/right dark margins so it reads EXACTLY: "{next_hud}".

Write ONLY the final edit prompt (110-165 words)."""

            messages = [
                {"role": "system", "content": system_msg},
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": init_frame},
                        {"type": "text", "text": user_text},
                    ],
                },
            ]
            return self._generate(messages, max_new_tokens=320)

        # Pure autoregressive (S_{t-1} -> S_t) mode
        entity_coords = (
            "(2,2)=elderly wheelchair patient (patient_1), "
            "(3,2)=child in pediatric bed (patient_2), "
            "(2,3)=surgeon at operating table (doctor), "
            "(3,3)=nurse at nursing desk (nurse), "
            "(4,4)=medical supply shelves (supply_room)"
        )
        system_msg = (
            "You are a precise visual game-engine editor writing a single, concise image-editing "
            "instruction (110-170 words) for Qwen-Image-Edit-2511. Look carefully at the attached "
            "current game frame, identify where the royal-blue-suited hospital administrator "
            "currently stands, and write an exact edit instruction that updates ONLY what changed "
            "in the transition while keeping the rest of the image 100% pixel-consistent. "
            "Output ONLY the edit prompt text, nothing else."
        )
        if act.startswith("Move"):
            change_guidance = (
                f"Move the royal-blue-suited administrator from {from_pos} to {to_pos} ({target_landmark}). "
                f"Remove ONLY the administrator from {from_pos} (never remove any patient, staff, or furniture), "
                f"place the exact same administrator in {target_landmark}, keep HUD identical: \"{next_hud}\"."
            )
        else:
            change_guidance = (
                f"Keep the royal-blue-suited administrator at {to_pos} ({target_landmark}) interacting with {target} "
                f"(no floating numbers/orbs). Update top HUD bar text from \"{prev_hud}\" to EXACTLY \"{next_hud}\"."
            )
        user_text = f"""Current frame: State {from_s['id']}.
- from_state: {json.dumps(from_s)}
- transition: {json.dumps(tr)}
- to_state:   {json.dumps(to_s)}
- Entities: {entity_coords}
- Instructions: {change_guidance}
Write ONLY the final edit prompt."""
        messages = [
            {"role": "system", "content": system_msg},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": prev_frame},
                    {"type": "text", "text": user_text},
                ],
            },
        ]
        return self._generate(messages, max_new_tokens=320)

    def unload(self):
        del self.model
        del self.processor
        gc.collect()
        torch.cuda.empty_cache()


# ==============================================================================
# 3. Open-Source Unified Image Generator & Editor (Qwen/Qwen-Image-Edit-2511)
# ==============================================================================
class OpenSourceImageEngine:
    """Loads Qwen/Qwen-Image-Edit-2511 once in bfloat16 and exposes BOTH:
      - generate_initial(): pure Text-to-Image via QwenImagePipeline (shared weights)
      - edit_step(): instruction-guided Image-to-Image editing via QwenImageEditPlusPipeline
    """

    def __init__(self, model_id: str, device: str = "cuda:0"):
        from diffusers import QwenImageEditPlusPipeline, QwenImagePipeline

        print(f"[IMG] Loading open-source image engine '{model_id}' on {device} (bfloat16)...")
        t0 = time.time()
        self.device = device
        self.edit_pipe = QwenImageEditPlusPipeline.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            local_files_only=True,
        )
        self.edit_pipe.to(device)
        self.edit_pipe.set_progress_bar_config(disable=True)

        # Share exact GPU modules with QwenImagePipeline for pure Text-to-Image (0 extra VRAM!)
        self.t2i_pipe = QwenImagePipeline(
            scheduler=self.edit_pipe.scheduler,
            vae=self.edit_pipe.vae,
            text_encoder=self.edit_pipe.text_encoder,
            tokenizer=self.edit_pipe.tokenizer,
            transformer=self.edit_pipe.transformer,
        )
        self.t2i_pipe.set_progress_bar_config(disable=True)
        print(f"[IMG] Loaded Qwen-Image-Edit-2511 (T2I + Edit shared weights) in {time.time() - t0:.1f}s!")

    def generate_initial(
        self,
        prompt: str,
        width: int = 896,
        height: int = 1024,
        steps: int = 40,
        cfg_scale: float = 4.0,
        seed: int = 42,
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
        self,
        prev_image: Image.Image,
        prompt: str,
        width: int = 896,
        height: int = 1024,
        steps: int = 40,
        cfg_scale: float = 4.0,
        seed: int = 100,
    ) -> Image.Image:
        gen = torch.Generator(device=self.device).manual_seed(seed)
        with torch.inference_mode():
            out = self.edit_pipe(
                image=prev_image,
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
# 4. Labeled Trajectory Montage Builder (Matching Gemini Rollout Style)
# ==============================================================================
def build_trajectory_montage(
    frames_meta: List[Dict[str, Any]],
    out_path: Path,
    cols: int = 4,
    tile_w: int = 384,
    tile_h: int = 439,
) -> None:
    n = len(frames_meta)
    rows = (n + cols - 1) // cols
    pad = 16
    header_h = 72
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
        f"Hospital Heroes: Open-Source {n - 1}-Step Action Rollout (Qwen3.8-27B + Qwen-Image-Edit-2511)",
        fill=(100, 195, 255),
        font=font_big,
    )
    draw.text(
        (pad, 44),
        "Generated 100% locally on IITD Pragya A100 GPUs from YAML + RDDL + states.jsonl + transitions.jsonl (Zero Gemini API calls)",
        fill=(170, 185, 205),
        font=font_sub,
    )

    for idx, meta in enumerate(frames_meta):
        r = idx // cols
        c = idx % cols
        x = pad + c * (tile_w + pad)
        y = header_h + r * (tile_h + caption_h + pad)

        # Card background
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
    print(f"[✓] Saved trajectory montage -> {out_path}")


# ==============================================================================
# 5. Main Orchestrator
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="Open-Source Multi-Turn Hospital Rollout on Pragya GPUs")
    parser.add_argument("--actions", type=str, default=DEFAULT_ACTIONS, help="Comma-separated action sequence")
    parser.add_argument("--out", type=str, default="runs/opensource_rollout", help="Output directory")
    parser.add_argument("--vlm-path", type=str, default=DEFAULT_VLM_PATH, help="Local path to Qwen3.8-27B")
    parser.add_argument("--img-model", type=str, default=DEFAULT_IMAGE_MODEL_ID, help="Qwen-Image-Edit HF model id")
    parser.add_argument("--width", type=int, default=896, help="Generated image width (multiple of 32)")
    parser.add_argument("--height", type=int, default=1024, help="Generated image height (multiple of 32)")
    parser.add_argument("--steps", type=int, default=30, help="Diffusion denoising steps")
    parser.add_argument("--cfg", type=float, default=4.0, help="True CFG scale")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed")
    parser.add_argument(
        "--no-anchor-s0",
        action="store_true",
        help="Disable S_0 anchor mode (use pure S_{t-1}->S_t autoregressive editing)",
    )
    args = parser.parse_args()
    anchor_s0 = not args.no_anchor_s0

    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    prompts_dir = out_dir / "prompts"
    prompts_dir.mkdir(exist_ok=True)

    action_list = [a.strip() for a in args.actions.split(",") if a.strip()]

    print("=" * 84)
    print("OPEN-SOURCE WORLD MODEL ROLLOUT (YAML + RDDL + states.jsonl + transitions.jsonl)")
    print(f"VLM Planner:   {args.vlm_path}")
    print(f"Image Engine:  {args.img_model} (T2I + Edit)")
    print(f"Resolution:    {args.width}x{args.height} | Steps={args.steps} | CFG={args.cfg}")
    print(f"Actions ({len(action_list)}):  {action_list}")
    print(f"Output Dir:    {out_dir}")
    print(f"Visible GPUs:  {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        print(f"  GPU {i}: {torch.cuda.get_device_name(i)} ({torch.cuda.get_device_properties(i).total_memory / 1e9:.1f} GB)")
    print("=" * 84)

    # 1. Load ALL symbolic specification files
    specs = load_symbolic_specs()
    init_state, traj_steps = trace_trajectory(
        action_list, specs["states"], specs["transitions_by_from"], init_state_id=0
    )

    print(f"\n[Specs] Loaded YAML, Domain RDDL, Instance RDDL, "
          f"{len(specs['states'])} states, {sum(len(v) for v in specs['transitions_by_from'].values())} transitions.")
    print(f"[Specs] Verified {len(traj_steps)}-step valid trajectory from state 0:")
    for st in traj_steps:
        print(
            f"  Step {st['step_idx']:02d}: {st['action_name']:16s} "
            f"({st['from_state']['px']},{st['from_state']['py']})->({st['to_state']['px']},{st['to_state']['py']}) "
            f"state {st['from_state']['id']}->{st['to_state']['id']} ints={st['to_state']['ints']}"
        )

    import yaml as pyyaml
    parsed_yaml = pyyaml.safe_load(specs["yaml_text"])
    yaml_entities_summary = "; ".join(
        f"{item['name']}: {item['image_prompt']}" for item in parsed_yaml.get("domain", [])
    )

    # Determine GPU allocation (dual-GPU keeps both models hot simultaneously!)
    n_gpus = torch.cuda.device_count()
    if n_gpus >= 2:
        vlm_device = "cuda:0"
        img_device = "cuda:1"
    elif n_gpus == 1:
        vlm_device = "cuda:0"
        img_device = "cuda:0"
    else:
        raise RuntimeError("No CUDA GPUs visible! Run this script on Pragya GPU compute nodes.")

    planner = OpenSourceVisualPlanner(args.vlm_path, device=vlm_device)
    img_engine = OpenSourceImageEngine(args.img_model, device=img_device) if n_gpus >= 2 else None

    frames_meta: List[Dict[str, Any]] = []
    summary_records: List[Dict[str, Any]] = []

    # --------------------------------------------------------------------------
    # TURN 0: Generate Initial State S_0 purely from YAML + RDDL + JSONL specs
    # --------------------------------------------------------------------------
    print("\n" + "-" * 80)
    print("[Turn 0] Synthesizing Initial State S_0 prompt via Qwen3.8-27B...")
    t_plan0 = time.time()
    sample_trans = [st["transition"] for st in traj_steps[:6]]
    init_prompt = planner.plan_initial_state_prompt(specs, init_state, sample_trans)
    plan0_s = time.time() - t_plan0
    (prompts_dir / "step_000_initial_prompt.txt").write_text(init_prompt, encoding="utf-8")
    print(f"[Turn 0] Prompt synthesized in {plan0_s:.2f}s:\n{init_prompt}\n")

    if img_engine is None:
        planner.unload()
        img_engine = OpenSourceImageEngine(args.img_model, device=img_device)

    print("[Turn 0] Generating Initial State S_0 image via Qwen-Image (pure Text-to-Image)...")
    t_gen0 = time.time()
    frame_0 = img_engine.generate_initial(
        prompt=init_prompt,
        width=args.width,
        height=args.height,
        steps=args.steps,
        cfg_scale=args.cfg,
        seed=args.seed,
    )
    gen0_s = time.time() - t_gen0
    frame_0_path = out_dir / "step_000_initial.png"
    frame_0.save(frame_0_path)
    print(f"[✓] Saved Turn 0 Initial State S_0 ({gen0_s:.2f}s) -> {frame_0_path.name}")

    frames_meta.append(
        {
            "step": 0,
            "path": frame_0_path,
            "title": "Turn 0: Initial State S_0",
            "subtitle": f"Admin: (1,1) | {format_hud(init_state['ints']).split('|')[-1].strip()}",
        }
    )
    summary_records.append(
        {
            "step": 0,
            "action": "INITIAL_STATE",
            "state_id": init_state["id"],
            "pos": [init_state["px"], init_state["py"]],
            "ints": init_state["ints"],
            "hud": format_hud(init_state["ints"]),
            "plan_time_s": round(plan0_s, 2),
            "gen_time_s": round(gen0_s, 2),
            "image": frame_0_path.name,
            "prompt": init_prompt,
        }
    )

    # --------------------------------------------------------------------------
    # TURNS 1..T: Sequential Multi-Turn Action Rollout S_{t-1} -> S_t
    # --------------------------------------------------------------------------
    current_frame = frame_0
    for st in traj_steps:
        idx = st["step_idx"]
        act = st["action_name"]
        to_s = st["to_state"]
        from_s = st["from_state"]
        target = st["transition"].get("target")

        print("\n" + "-" * 80)
        print(
            f"[Step {idx:02d}/{len(traj_steps)}] Action: {act} (target={target}) | "
            f"({from_s['px']},{from_s['py']}) -> ({to_s['px']},{to_s['py']}) | "
            f"HUD: {format_hud(to_s['ints'])}"
        )

        # In single-GPU fallback mode, reload planner (not needed on 2x A100!)
        if n_gpus == 1:
            del img_engine
            gc.collect()
            torch.cuda.empty_cache()
            planner = OpenSourceVisualPlanner(args.vlm_path, device=vlm_device)

        t_plan = time.time()
        edit_prompt = planner.plan_step_edit_prompt(
            prev_frame=current_frame,
            init_frame=frame_0,
            step_info=st,
            yaml_entities_summary=yaml_entities_summary,
            anchor_s0=anchor_s0,
        )
        plan_s = time.time() - t_plan
        (prompts_dir / f"step_{idx:03d}_{act}_prompt.txt").write_text(edit_prompt, encoding="utf-8")
        print(f"  [VLM Edit Prompt ({plan_s:.2f}s)]:\n  {edit_prompt}\n")

        if n_gpus == 1:
            planner.unload()
            img_engine = OpenSourceImageEngine(args.img_model, device=img_device)

        t_gen = time.time()
        base_img = frame_0 if anchor_s0 else current_frame
        next_frame = img_engine.edit_step(
            prev_image=base_img,
            prompt=edit_prompt,
            width=args.width,
            height=args.height,
            steps=args.steps,
            cfg_scale=args.cfg,
            seed=args.seed + idx * 17,
        )
        gen_s = time.time() - t_gen

        out_frame_path = out_dir / f"step_{idx:03d}_{act}.png"
        next_frame.save(out_frame_path)
        print(f"  [✓] Generated Step {idx:02d} ({gen_s:.2f}s) -> {out_frame_path.name}")

        extra = f" | {target}" if target else ""
        frames_meta.append(
            {
                "step": idx,
                "path": out_frame_path,
                "title": f"Step {idx}: {act}",
                "subtitle": f"Pos: ({to_s['px']},{to_s['py']}){extra} | Score: {to_s['ints'][3]}/8",
            }
        )
        summary_records.append(
            {
                "step": idx,
                "action": act,
                "target": target,
                "from_state_id": from_s["id"],
                "to_state_id": to_s["id"],
                "from_pos": [from_s["px"], from_s["py"]],
                "to_pos": [to_s["px"], to_s["py"]],
                "ints": to_s["ints"],
                "hud": format_hud(to_s["ints"]),
                "plan_time_s": round(plan_s, 2),
                "gen_time_s": round(gen_s, 2),
                "image": out_frame_path.name,
                "prompt": edit_prompt,
            }
        )

        current_frame = next_frame

        # Save incremental summary after every step
        (out_dir / "rollout_summary.json").write_text(
            json.dumps(
                {
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "vlm_model": args.vlm_path,
                    "image_model": args.img_model,
                    "resolution": [args.width, args.height],
                    "num_inference_steps": args.steps,
                    "true_cfg_scale": args.cfg,
                    "actions": action_list,
                    "steps": summary_records,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    # --------------------------------------------------------------------------
    # Build Side-by-Side Montage
    # --------------------------------------------------------------------------
    montage_path = out_dir / "opensource_rollout_montage.png"
    build_trajectory_montage(frames_meta, montage_path, cols=4)

    print("\n" + "=" * 84)
    print("OPEN-SOURCE ROLLOUT COMPLETE!")
    print(f"Total frames generated: {len(frames_meta)} (Initial S_0 + {len(traj_steps)} action steps)")
    print(f"Outputs saved to:       {out_dir}")
    print("=" * 84)


if __name__ == "__main__":
    main()
