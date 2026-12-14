#!/usr/bin/env python3
"""Hospital Neural Engine — Anti-Hallucination Experiment V3 (Pure Neural Diffusion).

Key Advancements in V3:
1. Negative Prompt Rectification:
   - Stripped all scene entity terms ("hospital bed", "resting patient") from negative prompt.
   - Preserves strict anti-bleed tokens (red/green glowing circles, colored spotlights).
   - Eliminates diffusion blocking when moving near patients.
2. Calibrated True CFG Scale:
   - Raised from 2.0 to 3.5, providing the necessary guidance strength to execute
     decisive character departure erasure and arrival positioning.
3. Multi-Image Token Grounding (Picture 1 & Picture 2):
   - Aligns directly with Qwen2-VL's multi-image prompt formatting ("Picture 1:", "Picture 2:").
4. Geometric Coordinate Refinement:
   - Tightened Gaussian spatial sigma (22.0 px) and calibrated lower corridor positioning.
"""

import json
import logging
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

# Set up clean logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("anti_hallucination_v3")

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
OUTPUT_DIR = ROOT / "neural_diffusion_exp3"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

VIEW_W, VIEW_H = 512, 592
HUD_H = 48


# ==============================================================================
# 1. Coordinate & Geometry Management
# ==============================================================================
def load_geometry() -> Dict[str, Any]:
    geom_p = ASSETS / "geometry.json"
    if geom_p.exists():
        return json.loads(geom_p.read_text())
    return {"origin": [62.6, 545.0], "cell": [128.0, -127.3], "grid": [4, 4]}


def cell_center_px(col: int, row: int, geom: Dict[str, Any]) -> Tuple[float, float]:
    ox, oy = geom["origin"]
    cw, ch = geom["cell"]
    return ox + (col - 1) * cw, oy + (row - 1) * ch


def get_grid_cell_bounds(col: int, row: int, geom: Dict[str, Any]) -> Tuple[int, int, int, int]:
    ox, oy = geom["origin"]
    cw, ch = geom["cell"]
    x_mid = ox + (col - 1) * cw
    y_mid = oy + (row - 1) * ch
    x1 = max(0, int(round(x_mid - cw / 2.0)))
    x2 = min(VIEW_W, int(round(x_mid + cw / 2.0)))
    y1 = max(HUD_H, int(round(y_mid + ch / 2.0)))
    y2 = min(VIEW_H, int(round(y_mid - ch / 2.0)))
    return x1, y1, x2, y2


# ==============================================================================
# 2. Calibrated Spatial Conditioning Map V3
# ==============================================================================
def build_calibrated_spatial_map_v3(
    size: Tuple[int, int],
    from_pos: Optional[Tuple[int, int]],
    to_pos: Optional[Tuple[int, int]],
    patient_pos: Optional[Tuple[int, int]],
    geom: Dict[str, Any],
    sigma: float = 22.0,
) -> Image.Image:
    """Builds a calibrated RGB spatial conditioning map.

    Channels:
      - Red Channel: Departure Cell (where character was, to erase & restore floor)
      - Green Channel: Target Arrival Cell (exact floor location for character)
      - Blue Channel: Patient Interaction Anchor (if treating patient)
    """
    W, H = size
    xs = np.arange(W, dtype=np.float32)
    ys = np.arange(H, dtype=np.float32)
    X, Y = np.meshgrid(xs, ys)

    rgb = np.zeros((H, W, 3), dtype=np.uint8)

    # Red Channel: Departure location
    if from_pos is not None:
        fx, fy = cell_center_px(from_pos[0], from_pos[1], geom)
        if from_pos == (1, 1):
            fx, fy = 65.0, 545.0
        elif from_pos == (2, 1):
            fx, fy = 190.0, 540.0
        elif from_pos == (2, 2):
            fx, fy = 210.0, 420.0
        elif from_pos == (3, 2):
            fx, fy = 295.0, 420.0

        g_from = np.exp(-((X - fx) ** 2 + (Y - fy) ** 2) / (2.0 * sigma ** 2))
        rgb[:, :, 0] = (np.clip(g_from, 0.0, 1.0) * 255.0).astype(np.uint8)

    # Green Channel: Target Destination location
    if to_pos is not None:
        tx, ty = cell_center_px(to_pos[0], to_pos[1], geom)
        if to_pos == (1, 1):
            tx, ty = 65.0, 545.0
        elif to_pos == (2, 1):
            tx, ty = 190.0, 540.0
        elif to_pos == (2, 2):
            tx, ty = 210.0, 420.0
        elif to_pos == (3, 2):
            tx, ty = 295.0, 420.0

        g_to = np.exp(-((X - tx) ** 2 + (Y - ty) ** 2) / (2.0 * sigma ** 2))
        rgb[:, :, 1] = (np.clip(g_to, 0.0, 1.0) * 255.0).astype(np.uint8)

    # Blue Channel: Patient Entity Anchor
    if patient_pos is not None:
        px, py = cell_center_px(patient_pos[0], patient_pos[1], geom)
        if patient_pos == (2, 2):
            px, py = 175.0, 420.0  # wheelchair
        elif patient_pos == (3, 2):
            px, py = 335.0, 420.0  # pediatric bed
        g_pat = np.exp(-((X - px) ** 2 + (Y - py) ** 2) / (2.0 * sigma ** 2))
        rgb[:, :, 2] = (np.clip(g_pat, 0.0, 1.0) * 255.0).astype(np.uint8)

    return Image.fromarray(rgb, mode="RGB")


# ==============================================================================
# 3. Canonical Identity & Anti-Hallucination Prompter V3
# ==============================================================================
CANONICAL_DOCTOR_DESCRIPTION = (
    "the male doctor with neat short brown hair, wearing a tailored royal blue two-piece medical suit, "
    "crisp white collared shirt, stethoscope draped around his neck, holding a medical chart clipboard in his hand, "
    "and dark brown leather dress shoes. His height is natural and proportional to the room (approximately 95 to 105 pixels tall)"
)

# Negative prompt: strictly penalize visual rendering defects and attire drift.
# NEVER name scene objects (beds, patients, walls) in negative prompt so diffusion preserves them.
STRICT_NEGATIVE_PROMPT_V3 = (
    "red circle, green circle, blue circle, red glow, green glow, colored circle, heatmap overlay, Gaussian blob, "
    "colored floor stain, colored lighting, colored spotlight, red spot, green spot, colored ring, "
    "clothing change, white lab coat, green scrubs, hospital gown, casual clothes, changed hair color, "
    "distorted body, extra limbs, duplicate doctor, ghost sprite, floating head, miniature person, giant, oversized, "
    "blurry, low quality, artifacts, corrupt tile floor, noise"
)

HEATMAP_ANTI_BLEED_INSTRUCTION = (
    "CRITICAL REQUIREMENT: Picture 2 is strictly an abstract spatial coordinate map. "
    "Do NOT reproduce, paint, or reflect any red, green, or blue circles, blobs, spots, lighting, or glow onto the hospital floor tiles. "
    "The floor tiles must remain their natural pristine cream and turquoise ceramic colors with completely clean surfaces."
)


def build_anti_hallucination_prompt_v3(
    action: str,
    from_pos: Tuple[int, int],
    to_pos: Tuple[int, int],
    patient_pos: Optional[Tuple[int, int]] = None,
    step_num: int = 1,
) -> str:
    """Constructs prompt using Picture 1 and Picture 2 multi-image tokens."""
    f_c, f_r = from_pos
    t_c, t_r = to_pos

    if action == "MoveRight" and step_num == 1:
        return (
            f"In Picture 1, move {CANONICAL_DOCTOR_DESCRIPTION} right from grid cell ({f_c}, {f_r}) to grid cell ({t_c}, {t_r}). "
            f"Picture 2 shows the spatial guidance map: the red Gaussian marks the departure cell ({f_c}, {f_r}) in the lower hallway, "
            f"and the green Gaussian marks the destination cell ({t_c}, {t_r}) in the lower hallway. "
            f"{HEATMAP_ANTI_BLEED_INSTRUCTION} "
            f"In cell ({f_c}, {f_r}), completely remove the standing person and cleanly restore the original green-and-white patterned hospital tile floor. "
            f"In cell ({t_c}, {t_r}), position the exact same doctor walking towards the right in 3D isometric perspective, "
            f"retaining his exact royal blue suit, white shirt, stethoscope, and clipboard, casting realistic contact shadows on the floor. "
            f"All other 14 grid cells, including the patient in the wheelchair at (2, 2) and the pediatric bed at (3, 2), remain completely intact and unchanged."
        )

    elif action == "MoveUp" and step_num == 2:
        return (
            f"In Picture 1, move {CANONICAL_DOCTOR_DESCRIPTION} up from lower hallway cell ({f_c}, {f_r}) to walkway cell ({t_c}, {t_r}). "
            f"Picture 2 shows the spatial guidance map: the red Gaussian marks the departure cell ({f_c}, {f_r}), "
            f"and the green Gaussian marks the destination position beside the wheelchair in cell ({t_c}, {t_r}). "
            f"{HEATMAP_ANTI_BLEED_INSTRUCTION} "
            f"In cell ({f_c}, {f_r}), completely remove the walking person and cleanly restore the pristine ceramic tile floor without any stains. "
            f"In cell ({t_c}, {t_r}), position the exact same doctor standing naturally on the floor tiles in the open walkway immediately to the right of the wheelchair, facing towards the patient. "
            f"Do NOT overlap or clip onto the wheelchair patient. The doctor retains his exact royal blue suit, white shirt, stethoscope, and clipboard. "
            f"The patient in the wheelchair at ({t_c}, {t_r}) and all other hospital equipment and rooms remain completely unchanged."
        )

    elif action.startswith("TreatPatient") and step_num == 3:
        return (
            f"In Picture 1, {CANONICAL_DOCTOR_DESCRIPTION} standing in cell ({t_c}, {t_r}) performs a medical checkup on the patient seated in the wheelchair. "
            f"Picture 2 shows the spatial guidance map: the green Gaussian marks the doctor's position in cell ({t_c}, {t_r}) and the blue Gaussian marks the wheelchair patient. "
            f"{HEATMAP_ANTI_BLEED_INSTRUCTION} "
            f"The doctor leans slightly forward beside the wheelchair, holding his clipboard and consulting with the patient in a realistic caregiving gesture. "
            f"The wheelchair patient rests comfortably and looks towards the doctor. "
            f"At the very top of Picture 1, update the HUD text from 'Patients: 0 | Score: 0/8' to 'Patients: 1 | Score: 1/8'. "
            f"All other hospital rooms, furniture, corridors, and patients remain completely unchanged."
        )

    elif action == "MoveRight" and step_num == 4:
        return (
            f"In Picture 1, move {CANONICAL_DOCTOR_DESCRIPTION} right from grid cell ({f_c}, {f_r}) to grid cell ({t_c}, {t_r}). "
            f"The checkup at the wheelchair in cell ({f_c}, {f_r}) is finished. The doctor walks away along the open hallway to cell ({t_c}, {t_r}). "
            f"Picture 2 shows the spatial guidance map: the red Gaussian marks the departure location beside the wheelchair in ({f_c}, {f_r}), "
            f"and the green Gaussian marks the destination location in the open hallway beside the pediatric bed in cell ({t_c}, {t_r}). "
            f"{HEATMAP_ANTI_BLEED_INSTRUCTION} "
            f"In cell ({f_c}, {f_r}), COMPLETELY REMOVE the standing doctor from beside the wheelchair and cleanly restore the original patterned ceramic tile floor. "
            f"The treated patient in the wheelchair remains completely intact, resting peacefully. "
            f"In cell ({t_c}, {t_r}), place the exact same doctor standing naturally on the floor tiles in the open corridor walkway immediately to the left of the pediatric hospital bed, facing towards the child. "
            f"The doctor retains his exact royal blue suit, white collared shirt, stethoscope, and clipboard. "
            f"Maintain the top HUD at 'Patients: 1 | Score: 1/8'. All other hospital rooms remain completely unchanged."
        )

    elif action.startswith("TreatPatient") and step_num == 5:
        return (
            f"In Picture 1, {CANONICAL_DOCTOR_DESCRIPTION} standing in cell ({t_c}, {t_r}) performs a medical checkup on the child patient resting in the pediatric hospital bed. "
            f"Picture 2 shows the spatial guidance map: the green Gaussian marks the doctor's position in cell ({t_c}, {t_r}) and the blue Gaussian marks the pediatric bed. "
            f"{HEATMAP_ANTI_BLEED_INSTRUCTION} "
            f"The doctor leans towards the bedside, holding his clipboard and stethoscope in a gentle, reassuring caregiving posture. "
            f"The child rests comfortably in the bed. "
            f"At the very top of Picture 1, update the HUD text from 'Patients: 1 | Score: 1/8' to 'Patients: 2 | Score: 2/8'. "
            f"The patient in the wheelchair in cell (2, 2) and all other hospital rooms, corridors, and furniture remain completely unchanged."
        )

    else:
        return (
            f"In Picture 1, move {CANONICAL_DOCTOR_DESCRIPTION} from cell ({f_c}, {f_r}) to cell ({t_c}, {t_r}). "
            f"Picture 2 shows the spatial map: red Gaussian is departure, green Gaussian is arrival. "
            f"{HEATMAP_ANTI_BLEED_INSTRUCTION} "
            f"Cleanly remove the person from cell ({f_c}, {f_r}) and position the doctor in cell ({t_c}, {t_r})."
        )


# ==============================================================================
# 4. Verification & Diagnostic Engine
# ==============================================================================
def analyze_cell_changes(
    prev_img: Image.Image,
    curr_img: Image.Image,
    geom: Dict[str, Any],
    from_pos: Optional[Tuple[int, int]],
    to_pos: Optional[Tuple[int, int]],
) -> Dict[str, Any]:
    arr_prev = np.array(prev_img, dtype=np.float32)
    arr_curr = np.array(curr_img, dtype=np.float32)
    diff = np.abs(arr_curr - arr_prev).mean(axis=-1)

    cell_maes = {}
    for r in range(1, 5):
        for c in range(1, 5):
            x1, y1, x2, y2 = get_grid_cell_bounds(c, r, geom)
            cell_maes[(c, r)] = float(diff[y1:y2, x1:x2].mean())

    from_mae = cell_maes.get(from_pos, 0.0) if from_pos else 0.0
    to_mae = cell_maes.get(to_pos, 0.0) if to_pos else 0.0

    static_cells = [pos for pos in cell_maes if pos != from_pos and pos != to_pos]
    static_maes = [cell_maes[pos] for pos in static_cells]

    return {
        "cell_maes": {f"{k[0]},{k[1]}": v for k, v in cell_maes.items()},
        "from_mae": from_mae,
        "to_mae": to_mae,
        "avg_static_mae": float(np.mean(static_maes)) if static_maes else 0.0,
        "max_static_mae": float(np.max(static_maes)) if static_maes else 0.0,
    }


def create_4panel_diagnostic_v3(
    cond_img: Image.Image,
    spatial_map: Image.Image,
    gen_img: Image.Image,
    action_name: str,
    from_pos: Tuple[int, int],
    to_pos: Tuple[int, int],
    metrics: Dict[str, Any],
    out_path: Path,
):
    target_h = 420
    def resize_h(im: Image.Image) -> Image.Image:
        w_new = int(round(im.width * (target_h / im.height)))
        return im.resize((w_new, target_h), Image.Resampling.LANCZOS)

    im1 = resize_h(cond_img)
    im2 = resize_h(spatial_map)
    im3 = resize_h(gen_img)

    arr_prev = np.array(cond_img, dtype=np.float32)
    arr_curr = np.array(gen_img, dtype=np.float32)
    diff_raw = np.abs(arr_curr - arr_prev).mean(axis=-1)
    diff_norm = np.clip(diff_raw * 4.0, 0, 255).astype(np.uint8)

    diff_rgb = np.zeros((*diff_norm.shape, 3), dtype=np.uint8)
    diff_rgb[:, :, 0] = diff_norm
    diff_rgb[:, :, 1] = np.clip(diff_norm * 0.7, 0, 255).astype(np.uint8)
    diff_rgb[:, :, 2] = np.clip(255 - diff_norm * 1.5, 0, 255).astype(np.uint8)
    im4 = resize_h(Image.fromarray(diff_rgb, mode="RGB"))

    banner_h = 66
    total_w = im1.width + im2.width + im3.width + im4.width
    panel = Image.new("RGB", (total_w, target_h + banner_h), color=(18, 22, 28))
    draw = ImageDraw.Draw(panel)

    panel.paste(im1, (0, banner_h))
    panel.paste(im2, (im1.width, banner_h))
    panel.paste(im3, (im1.width + im2.width, banner_h))
    panel.paste(im4, (im1.width + im2.width + im3.width, banner_h))

    title_text = f"Action: {action_name} | {from_pos} -> {to_pos} | Departure MAE: {metrics['from_mae']:.1f} | Target MAE: {metrics['to_mae']:.1f} | Avg Static: {metrics['avg_static_mae']:.1f}"
    draw.text((15, 10), title_text, fill=(255, 255, 255))

    subtitles = [
        ("1. Input Frame (T-1)", 15),
        ("2. Spatial Heatmap Conditioning", im1.width + 15),
        ("3. Neural Diffusion Prediction", im1.width + im2.width + 15),
        ("4. Difference Heatmap", im1.width + im2.width + im3.width + 15),
    ]
    for text, x in subtitles:
        draw.text((x, 38), text, fill=(180, 200, 220))

    panel.save(out_path)


# ==============================================================================
# 5. Main Execution Suite V3
# ==============================================================================
def run_anti_hallucination_suite_v3(
    model_path: str = "Qwen/Qwen-Image-Edit-2511",
    steps: int = 28,
    cfg_scale: float = 3.5,
    device: str = "cuda",
):
    logger.info("=" * 80)
    logger.info("STARTING HOSPITAL NEURAL ENGINE ANTI-HALLUCINATION SUITE V3")
    logger.info(f"Model Path:      {model_path}")
    logger.info(f"Inference Steps: {steps}")
    logger.info(f"True CFG Scale:  {cfg_scale} (Optimized for robust multi-step movement)")
    logger.info(f"Output Directory: {OUTPUT_DIR}")
    logger.info("=" * 80)

    from diffusers import QwenImageEditPlusPipeline

    logger.info("Loading QwenImageEditPlusPipeline in bfloat16...")
    pipe = QwenImageEditPlusPipeline.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    logger.info("Pipeline loaded successfully onto GPU.")

    geom = load_geometry()

    # Step transitions: (action, from_pos, to_pos, patient_pos)
    plan = [
        ("MoveRight", (1, 1), (2, 1), None),
        ("MoveUp", (2, 1), (2, 2), None),
        ("TreatPatient(patient_1)", (2, 2), (2, 2), (2, 2)),
        ("MoveRight", (2, 2), (3, 2), None),
        ("TreatPatient(patient_2)", (3, 2), (3, 2), (3, 2)),
    ]

    # Clean initial ground truth frame S_0
    initial_frame_path = ASSETS / "clean_initial_frame.png"
    if not initial_frame_path.exists():
        initial_frame_path = ROOT / "realistic_v5" / "step_000_initial_frame.png"
    if not initial_frame_path.exists():
        initial_frame_path = ROOT / "neural_diffusion_exp1" / "frame_000_initial.png"

    current_frame = Image.open(initial_frame_path).convert("RGB")
    current_frame.save(OUTPUT_DIR / "frame_000_initial.png")
    logger.info(f"Initial frame loaded from {initial_frame_path} ({current_frame.size})")

    results = []
    w, h = VIEW_W, VIEW_H

    for step_i, (action_name, from_pos, to_pos, pat_pos) in enumerate(plan, 1):
        logger.info(f"\n--- [Step {step_i}/5] Action: {action_name} ---")
        logger.info(f"  Transition: {from_pos} -> {to_pos} (Patient: {pat_pos})")

        # 1. Build Calibrated Spatial Map V3
        spatial_map = build_calibrated_spatial_map_v3(
            size=(w, h),
            from_pos=from_pos,
            to_pos=to_pos,
            patient_pos=pat_pos,
            geom=geom,
            sigma=22.0,
        )
        spatial_p = OUTPUT_DIR / f"step_{step_i:03d}_{action_name}_spatial.png"
        spatial_map.save(spatial_p)

        # 2. Build Anti-Hallucination Prompt V3
        prompt = build_anti_hallucination_prompt_v3(
            action=action_name,
            from_pos=from_pos,
            to_pos=to_pos,
            patient_pos=pat_pos,
            step_num=step_i,
        )
        prompt_p = OUTPUT_DIR / f"step_{step_i:03d}_{action_name}_prompt.txt"
        prompt_p.write_text(prompt)

        # 3. Neural Diffusion Inference with Qwen
        logger.info(f"  Generating frame with Qwen (CFG={cfg_scale}, Steps={steps})...")
        t0 = time.perf_counter()

        in_frame = current_frame if current_frame.size == (w, h) else current_frame.resize((w, h), Image.Resampling.LANCZOS)
        in_spat = spatial_map if spatial_map.size == (w, h) else spatial_map.resize((w, h), Image.Resampling.LANCZOS)

        generator = torch.Generator(device=device).manual_seed(200 + step_i)

        inputs = {
            "image": [in_frame, in_spat],
            "prompt": prompt,
            "negative_prompt": STRICT_NEGATIVE_PROMPT_V3,
            "generator": generator,
            "true_cfg_scale": cfg_scale,
            "num_inference_steps": steps,
            "guidance_scale": 1.0,
            "num_images_per_prompt": 1,
        }

        with torch.inference_mode():
            output = pipe(**inputs)

        gen_frame = output.images[0]
        gen_frame = gen_frame.resize((w, h), Image.Resampling.LANCZOS)
        latency = time.perf_counter() - t0

        frame_out_p = OUTPUT_DIR / f"step_{step_i:03d}_{action_name}_frame.png"
        gen_frame.save(frame_out_p)
        logger.info(f"  Frame generated in {latency:.2f}s -> {frame_out_p.name}")

        # 4. Quantitative Cell Analysis
        metrics = analyze_cell_changes(
            prev_img=current_frame,
            curr_img=gen_frame,
            geom=geom,
            from_pos=from_pos,
            to_pos=to_pos,
        )

        logger.info("  [Verification Report]")
        logger.info(f"    • Departure Cell {from_pos} MAE: {metrics['from_mae']:.2f}")
        logger.info(f"    • Target Cell    {to_pos} MAE: {metrics['to_mae']:.2f}")
        logger.info(f"    • Avg Static Cells (14) MAE:   {metrics['avg_static_mae']:.2f}")
        logger.info(f"    • Max Static Cell MAE:         {metrics['max_static_mae']:.2f}")

        # 5. Diagnostic 4-Panel Visualization
        panel_p = OUTPUT_DIR / f"step_{step_i:03d}_{action_name}_panel.png"
        create_4panel_diagnostic_v3(
            cond_img=current_frame,
            spatial_map=spatial_map,
            gen_img=gen_frame,
            action_name=action_name,
            from_pos=from_pos,
            to_pos=to_pos,
            metrics=metrics,
            out_path=panel_p,
        )
        logger.info(f"  Saved visual diagnostic panel: {panel_p.name}")

        results.append({
            "step": step_i,
            "action": action_name,
            "from_pos": list(from_pos),
            "to_pos": list(to_pos),
            "latency_s": latency,
            "from_mae": metrics["from_mae"],
            "to_mae": metrics["to_mae"],
            "avg_static_mae": metrics["avg_static_mae"],
            "max_static_mae": metrics["max_static_mae"],
        })

        # Autoregressive update: Next step conditions on this step's output frame
        current_frame = gen_frame

    # Save summary JSON
    summary_path = OUTPUT_DIR / "experiment_summary.json"
    summary_data = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "steps": steps,
        "cfg_scale": cfg_scale,
        "device": device,
        "results": results,
    }
    summary_path.write_text(json.dumps(summary_data, indent=2))
    logger.info(f"\nSuite V3 complete! Summary saved to {summary_path}")


def main():
    run_anti_hallucination_suite_v3(
        model_path="Qwen/Qwen-Image-Edit-2511",
        steps=28,
        cfg_scale=3.5,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )


if __name__ == "__main__":
    main()

