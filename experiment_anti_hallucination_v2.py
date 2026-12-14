#!/usr/bin/env python3
"""Hospital Neural Engine — Diffusion Anti-Hallucination Experiment Suite V2.

Iteration 2 Enhancements:
  1. Complete Heatmap Color-Bleed Elimination:
     - Strict prompt prohibitions against rendering red/green/blue spots or glow on floor tiles.
     - Strong negative prompt tokens targeting colored circles, blobs, and floor stains.
     - Calibrated Gaussian amplitude to avoid color spill.
  2. Fixed Step 4 Transition ((2, 2) -> (3, 2)):
     - Added explicit departure erasure instruction: "completely remove the doctor from beside the wheelchair".
     - Guided placement into the pediatric bed open aisle (x~280, y~390).
  3. Character Scale Grounding:
     - Constrained character height to 95-105 pixels (proportional to beds and isometric furniture).
  4. End-to-End Pure Diffusion Generation (Zero Compositor Sprite Pasting).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
MODEL_ID = "Qwen/Qwen-Image-Edit-2511"

VIEW_W = 512
VIEW_H = 592
HUD_H = 82


# ==============================================================================
# 1. Geometry & Spatial Grid Helpers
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
# 2. Calibrated Spatial Heatmap Builder V2
# ==============================================================================
def build_calibrated_spatial_map_v2(
    from_pos: Optional[Tuple[int, int]],
    to_pos: Optional[Tuple[int, int]],
    patient_pos: Optional[Tuple[int, int]],
    geom: Dict[str, Any],
    size: Tuple[int, int] = (VIEW_W, VIEW_H),
    sigma: float = 24.0,
) -> Image.Image:
    W, H = size
    xs = np.arange(W, dtype=np.float32)
    ys = np.arange(H, dtype=np.float32)
    X, Y = np.meshgrid(xs, ys)

    rgb = np.zeros((H, W, 3), dtype=np.uint8)

    # Red Channel: Departure Cell (where to remove character & restore floor)
    if from_pos is not None:
        fx, fy = cell_center_px(from_pos[0], from_pos[1], geom)
        if from_pos == (2, 2):
            fx += 18.0  # doctor was standing at x~238
            fy += 22.0
        g_from = np.exp(-((X - fx) ** 2 + (Y - fy) ** 2) / (2.0 * sigma ** 2))
        rgb[:, :, 0] = (np.clip(g_from, 0.0, 1.0) * 255.0).astype(np.uint8)

    # Green Channel: Target Arrival Cell
    if to_pos is not None:
        tx, ty = cell_center_px(to_pos[0], to_pos[1], geom)
        if to_pos == (2, 2):
            tx += 18.0
            ty += 22.0
        elif to_pos == (3, 2):
            tx -= 20.0  # open aisle to the left of the pediatric bed
            ty += 18.0
        g_to = np.exp(-((X - tx) ** 2 + (Y - ty) ** 2) / (2.0 * sigma ** 2))
        rgb[:, :, 1] = (np.clip(g_to, 0.0, 1.0) * 255.0).astype(np.uint8)

    # Blue Channel: Patient Entity (for interaction steps)
    if patient_pos is not None:
        px, py = cell_center_px(patient_pos[0], patient_pos[1], geom)
        if patient_pos == (2, 2):
            px -= 15.0  # wheelchair
        elif patient_pos == (3, 2):
            px += 14.0  # pediatric bed
        g_pat = np.exp(-((X - px) ** 2 + (Y - py) ** 2) / (2.0 * sigma ** 2))
        rgb[:, :, 2] = (np.clip(g_pat, 0.0, 1.0) * 255.0).astype(np.uint8)

    return Image.fromarray(rgb, mode="RGB")


# ==============================================================================
# 3. Canonical Identity & Anti-Hallucination Prompter V2
# ==============================================================================
CANONICAL_DOCTOR_DESCRIPTION = (
    "the male doctor with neat short brown hair, wearing a tailored royal blue two-piece medical suit, "
    "crisp white collared shirt, stethoscope draped around his neck, holding a medical chart clipboard in his hand, "
    "and dark brown leather dress shoes. His height must be natural and proportional to the room (approximately 95 to 105 pixels tall)"
)

# Robust negative prompt eliminating red/green color bleeding, ghosts, and attire drift
STRICT_NEGATIVE_PROMPT_V2 = (
    "red circle, green circle, blue circle, red glow, green glow, colored circle, heatmap overlay, Gaussian blob, "
    "colored floor stain, colored lighting, colored spotlight, red spot, green spot, colored ring, "
    "clothing change, white lab coat, green scrubs, hospital gown, casual clothes, t-shirt, changed hair color, "
    "distorted body, extra limbs, duplicate doctor, ghost sprite, floating head, miniature person, giant, oversized, "
    "blurry, low quality, artifacts, corrupt tile floor, distorted hospital bed, altered resting patient, noise"
)

HEATMAP_ANTI_BLEED_INSTRUCTION = (
    "CRITICAL REQUIREMENT: The second input image is strictly an abstract spatial coordinate map. "
    "Do NOT reproduce, paint, or reflect any red, green, or blue circles, blobs, spots, lighting, or glow onto the hospital floor tiles. "
    "The floor tiles must remain their natural pristine cream and turquoise ceramic colors with completely clean surfaces."
)


def build_anti_hallucination_prompt_v2(
    step_idx: int,
    action: str,
    from_pos: Tuple[int, int],
    to_pos: Tuple[int, int],
) -> str:
    """Builds precise, grounded prompts with zero color bleeding and explicit departure tile clearing."""
    
    if action == "MoveRight" and step_idx == 0:
        # Step 1: (1, 1) -> (2, 1)
        return (
            f"In Picture 1, move {CANONICAL_DOCTOR_DESCRIPTION} right from grid cell (1, 1) to grid cell (2, 1). "
            "The second input image is the spatial conditioning map: the red Gaussian marks the departure cell (1, 1), "
            "and the green Gaussian marks the target destination cell (2, 1). "
            f"{HEATMAP_ANTI_BLEED_INSTRUCTION} "
            "In cell (1, 1), completely remove the standing person and cleanly restore the original green-and-white patterned hospital tile floor. "
            "In cell (2, 1), position the exact same doctor walking naturally towards the right in 3D isometric perspective, "
            "retaining his exact royal blue suit, white shirt, stethoscope, and clipboard, casting realistic contact shadows on the floor. "
            "Keep all other 14 grid cells, the patient in the wheelchair at (2, 2), the pediatric bed at (3, 2), other hospital staff, "
            "and the top HUD in Picture 1 completely intact and unchanged."
        )

    elif action == "MoveUp" and step_idx == 1:
        # Step 2: (2, 1) -> (2, 2)
        return (
            f"In Picture 1, move {CANONICAL_DOCTOR_DESCRIPTION} up from grid cell (2, 1) to grid cell (2, 2). "
            "The second input image is the spatial conditioning map: the red Gaussian marks the departure cell (2, 1), "
            "and the green Gaussian marks the destination position beside the bed in cell (2, 2). "
            f"{HEATMAP_ANTI_BLEED_INSTRUCTION} "
            "In cell (2, 1), completely remove the walking person and cleanly restore the original patterned tile floor without any red or green stains. "
            "In cell (2, 2), position the exact same doctor standing naturally on the floor tiles in the open corridor walkway "
            "immediately to the right of the wheelchair, facing towards the patient. Do NOT overlap or clip onto the wheelchair patient. "
            "The doctor retains his exact royal blue suit, white shirt, stethoscope, and clipboard with realistic soft floor shadows. "
            "The patient in the wheelchair in cell (2, 2) and all other hospital equipment, beds, and HUD remain completely unchanged."
        )

    elif action.startswith("TreatPatient") and step_idx == 2:
        # Step 3: Treat patient_1 at (2, 2)
        return (
            f"In Picture 1, at grid cell (2, 2), {CANONICAL_DOCTOR_DESCRIPTION} actively attends to patient_1 in the wheelchair. "
            "The second input image is the spatial conditioning map: the green Gaussian marks the doctor's position in the walkway, "
            "and the blue Gaussian marks the resting patient. "
            f"{HEATMAP_ANTI_BLEED_INSTRUCTION} "
            "The doctor remains in the open walkway aisle beside the wheelchair, leaning forward attentively with caring posture "
            "to check the patient's vitals. The doctor retains his identical royal blue suit, white shirt, stethoscope, and clipboard. "
            "Do NOT erase, distort, or clip over the patient or the wheelchair. Add a subtle glowing green cross medical status indicator "
            "above patient_1 to indicate successful treatment. Update the top HUD Patients counter to 1 and Score to 1/8. "
            "Keep all other hospital rooms, beds, floor tiles, and staff in Picture 1 completely unchanged."
        )

    elif action == "MoveRight" and step_idx == 3:
        # Step 4: (2, 2) -> (3, 2) [EXPLICIT REMOVAL & RESTORATION]
        return (
            f"In Picture 1, move {CANONICAL_DOCTOR_DESCRIPTION} right from grid cell (2, 2) to grid cell (3, 2). "
            "The second input image is the spatial conditioning map: the red Gaussian marks the departure position in cell (2, 2), "
            "and the green Gaussian marks the destination position beside the pediatric bed in cell (3, 2). "
            f"{HEATMAP_ANTI_BLEED_INSTRUCTION} "
            "In cell (2, 2), COMPLETELY REMOVE the doctor standing in the walkway aisle and restore the clean patterned tile floor beside the wheelchair. "
            "The treated patient resting comfortably in the wheelchair must remain completely intact and undisturbed. "
            "In cell (3, 2), position the exact same doctor standing naturally on the floor tiles in the open corridor walkway "
            "immediately to the left of the pediatric hospital bed, facing towards the child. Do NOT overlap or clip onto the bed frame. "
            "The doctor retains his exact royal blue suit, white shirt, stethoscope, and clipboard. "
            "Keep the HUD at Patients 1, Score 1/8, and keep all other hospital furniture, walls, and rooms in Picture 1 completely unchanged."
        )

    elif action.startswith("TreatPatient") and step_idx == 4:
        # Step 5: Treat patient_2 at (3, 2)
        return (
            f"In Picture 1, at grid cell (3, 2), {CANONICAL_DOCTOR_DESCRIPTION} actively attends to patient_2 resting in the pediatric bed. "
            "The second input image is the spatial conditioning map: the green Gaussian marks the doctor in the walkway, "
            "and the blue Gaussian marks the pediatric bed. "
            f"{HEATMAP_ANTI_BLEED_INSTRUCTION} "
            "The doctor remains in the open walkway aisle beside the bed, leaning forward attentively to check the patient. "
            "The doctor retains his identical royal blue suit, white shirt, stethoscope, and clipboard with realistic contact shadows. "
            "Do NOT erase, distort, or clip over the child or the pediatric bed. Add a subtle glowing green cross medical status indicator "
            "above patient_2 to indicate successful treatment. Update the top HUD Patients counter to 2 and Score to 2/8. "
            "Keep all other hospital rooms, beds, floor tiles, and staff in Picture 1 completely unchanged."
        )

    return (
        f"In Picture 1, move {CANONICAL_DOCTOR_DESCRIPTION} from {from_pos} to {to_pos}. "
        "Keep all other elements, hospital beds, staff, and HUD completely unchanged."
    )


# ==============================================================================
# 4. Automated 16-Cell Verification Analyzer
# ==============================================================================
def analyze_cell_changes(
    prev_frame: Image.Image,
    next_frame: Image.Image,
    geom: Dict[str, Any],
    from_pos: Tuple[int, int],
    to_pos: Tuple[int, int],
) -> Dict[str, Any]:
    p_arr = np.asarray(prev_frame.convert("RGB"), dtype=np.float32)
    n_arr = np.asarray(next_frame.convert("RGB"), dtype=np.float32)

    diff = np.abs(p_arr - n_arr).mean(axis=2)
    cell_diffs = {}
    static_diffs = []

    for r in range(1, 5):
        for c in range(1, 5):
            x1, y1, x2, y2 = get_grid_cell_bounds(c, r, geom)
            cell_mae = float(diff[y1:y2, x1:x2].mean())
            cell_diffs[(c, r)] = cell_mae
            if (c, r) != from_pos and (c, r) != to_pos:
                static_diffs.append(cell_mae)

    from_mae = cell_diffs.get(from_pos, 0.0)
    to_mae = cell_diffs.get(to_pos, 0.0)
    avg_static_mae = float(np.mean(static_diffs)) if static_diffs else 0.0
    max_static_mae = float(np.max(static_diffs)) if static_diffs else 0.0

    return {
        "cell_diffs": cell_diffs,
        "from_cell_mae": from_mae,
        "to_cell_mae": to_mae,
        "avg_static_mae": avg_static_mae,
        "max_static_mae": max_static_mae,
    }


# ==============================================================================
# 5. Diagnostic Panel Builder V2
# ==============================================================================
def create_4panel_diagnostic_v2(
    prev_frame: Image.Image,
    spatial_map: Image.Image,
    next_frame: Image.Image,
    action_name: str,
    prompt: str,
    step_idx: int,
    elapsed_s: float,
    metrics: Dict[str, Any],
    out_path: Path,
    thumb_h: int = 340,
):
    def resize_h(im: Image.Image) -> Image.Image:
        tw = int(im.width * thumb_h / im.height)
        return im.resize((tw, thumb_h), Image.Resampling.LANCZOS)

    t_prev = resize_h(prev_frame)
    t_spat = resize_h(spatial_map)
    t_next = resize_h(next_frame)

    arr_p = np.asarray(t_prev.convert("RGB"), float)
    arr_n = np.asarray(t_next.convert("RGB"), float)
    diff = np.clip(np.abs(arr_p - arr_n) * 4.0, 0, 255).astype(np.uint8)
    t_diff = Image.fromarray(diff)

    pad = 12
    info_h = 110
    total_w = t_prev.width + t_spat.width + t_next.width + t_diff.width + 5 * pad
    total_h = thumb_h + info_h + 3 * pad

    panel = Image.new("RGB", (total_w, total_h), (22, 26, 32))
    draw = ImageDraw.Draw(panel)

    try:
        font_title = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 13)
        font_body = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 11)
    except Exception:
        font_title = ImageFont.load_default()
        font_body = ImageFont.load_default()

    thumbs = [
        (t_prev, "1. Pre-Action Frame (Input)"),
        (t_spat, "2. Spatial Map (Anti-Bleed Coordinate Guide)"),
        (t_next, f"3. Qwen V2 Next Frame ({action_name})"),
        (t_diff, f"4. Diff Map (x4) | Static MAE={metrics['avg_static_mae']:.2f}"),
    ]

    x = pad
    y = pad + 20
    for im, label in thumbs:
        draw.text((x, pad), label, fill=(215, 225, 240), font=font_title)
        panel.paste(im, (x, y))
        draw.rectangle([x - 1, y - 1, x + im.width, y + im.height], outline=(65, 75, 90), width=1)
        x += im.width + pad

    y_info = y + thumb_h + 10
    draw.line([(pad, y_info - 4), (total_w - pad, y_info - 4)], fill=(45, 55, 70), width=1)

    header = (
        f"V2 Step {step_idx + 1:02d} | Action: {action_name} | Latency: {elapsed_s:.2f}s | "
        f"From-Cell MAE: {metrics['from_cell_mae']:.2f} | To-Cell MAE: {metrics['to_cell_mae']:.2f} | "
        f"Avg Static MAE: {metrics['avg_static_mae']:.2f} (Max Static: {metrics['max_static_mae']:.2f})"
    )
    draw.text((pad, y_info), header, fill=(60, 220, 140), font=font_title)

    words = prompt.split()
    lines = []
    curr = []
    for w in words:
        curr.append(w)
        if len(" ".join(curr)) > 135:
            lines.append(" ".join(curr))
            curr = []
    if curr:
        lines.append(" ".join(curr))

    y_t = y_info + 20
    for l in lines[:4]:
        draw.text((pad, y_t), l, fill=(180, 195, 210), font=font_body)
        y_t += 15

    panel.save(out_path)


# ==============================================================================
# 6. Main Experiment Execution Engine V2
# ==============================================================================
def run_anti_hallucination_suite_v2(
    out_dir: Path,
    steps: int = 25,
    cfg_scale: float = 2.0,
    device: str = "cuda",
):
    out_dir.mkdir(parents=True, exist_ok=True)
    geom = load_geometry()

    print("\n" + "=" * 80)
    print("QWEN-IMAGE-EDIT DIFFUSION ANTI-HALLUCINATION EXPERIMENT SUITE V2")
    print("=" * 80)
    print(f"Target Output Directory: {out_dir}")
    print(f"Inference Steps:         {steps}")
    print(f"True CFG Scale:          {cfg_scale}")
    print(f"Device:                  {device}")
    print("V2 Enhancements:         Anti-bleed color protection, Step 4 departure fix, scale grounding")
    print("=" * 80 + "\n")

    init_frame_path = ASSETS / "state_ref.png"
    if not init_frame_path.exists():
        init_frame_path = HERE / "realistic_qwen_samples_base" / "frame_000_initial.png"

    init_frame = Image.open(init_frame_path).convert("RGB")
    if init_frame.size != (VIEW_W, VIEW_H):
        init_frame = init_frame.resize((VIEW_W, VIEW_H), Image.Resampling.LANCZOS)

    init_frame.save(out_dir / "frame_000_initial.png")
    print(f"Saved initial frame: {out_dir}/frame_000_initial.png")

    from diffusers import QwenImageEditPlusPipeline

    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    print(f"Loading pipeline '{MODEL_ID}' on {device} ({dtype})...")

    pipeline = QwenImageEditPlusPipeline.from_pretrained(
        MODEL_ID,
        torch_dtype=dtype,
        trust_remote_code=True,
    )
    pipeline.to(device)
    pipeline.set_progress_bar_config(disable=True)
    print("Pipeline loaded successfully!\n")

    scripted_steps = [
        ("MoveRight", (1, 1), (2, 1), None),
        ("MoveUp", (2, 1), (2, 2), None),
        ("TreatPatient(patient_1)", (2, 2), (2, 2), (2, 2)),
        ("MoveRight", (2, 2), (3, 2), None),
        ("TreatPatient(patient_2)", (3, 2), (3, 2), (3, 2)),
    ]

    current_frame = init_frame
    all_metrics = []

    for step_i, (action, from_pos, to_pos, patient_pos) in enumerate(scripted_steps):
        print(f"\n--- [Step {step_i + 1}/5] Action: {action} ---")
        print(f"  Transition: {from_pos} -> {to_pos} (Patient: {patient_pos})")

        spatial_map = build_calibrated_spatial_map_v2(from_pos, to_pos, patient_pos, geom)
        spatial_p = out_dir / f"step_{step_i + 1:03d}_{action}_spatial.png"
        spatial_map.save(spatial_p)

        prompt = build_anti_hallucination_prompt_v2(step_i, action, from_pos, to_pos)
        prompt_p = out_dir / f"step_{step_i + 1:03d}_{action}_prompt.txt"
        prompt_p.write_text(prompt)

        mult = 16
        w = (VIEW_W // mult) * mult
        h = (VIEW_H // mult) * mult
        in_frame = current_frame if current_frame.size == (w, h) else current_frame.resize((w, h), Image.Resampling.LANCZOS)
        in_spat = spatial_map if spatial_map.size == (w, h) else spatial_map.resize((w, h), Image.Resampling.LANCZOS)

        generator = torch.Generator(device=device).manual_seed(100 + step_i)

        inputs = {
            "image": [in_frame, in_spat],
            "prompt": prompt,
            "negative_prompt": STRICT_NEGATIVE_PROMPT_V2,
            "generator": generator,
            "true_cfg_scale": cfg_scale,
            "num_inference_steps": steps,
            "guidance_scale": 1.0,
            "num_images_per_prompt": 1,
        }

        print(f"  Generating frame with Qwen (CFG={cfg_scale}, Steps={steps})...")
        t0 = time.time()
        output = pipeline(**inputs)
        elapsed = time.time() - t0

        gen_frame = output.images[0]
        if gen_frame.size != (VIEW_W, VIEW_H):
            gen_frame = gen_frame.resize((VIEW_W, VIEW_H), Image.Resampling.LANCZOS)

        frame_p = out_dir / f"step_{step_i + 1:03d}_{action}_frame.png"
        gen_frame.save(frame_p)
        print(f"  Frame generated in {elapsed:.2f}s -> {frame_p.name}")

        metrics = analyze_cell_changes(current_frame, gen_frame, geom, from_pos, to_pos)
        all_metrics.append({
            "step": step_i + 1,
            "action": action,
            "from_pos": from_pos,
            "to_pos": to_pos,
            "elapsed_s": elapsed,
            "metrics": metrics,
        })

        print(f"  [Verification Report]")
        print(f"    • Departure Cell {from_pos} MAE: {metrics['from_cell_mae']:.2f}")
        print(f"    • Target Cell    {to_pos} MAE: {metrics['to_cell_mae']:.2f}")
        print(f"    • Avg Static Cells (14) MAE:   {metrics['avg_static_mae']:.2f}")
        print(f"    • Max Static Cell MAE:         {metrics['max_static_mae']:.2f}")

        panel_p = out_dir / f"step_{step_i + 1:03d}_{action}_panel.png"
        create_4panel_diagnostic_v2(
            prev_frame=current_frame,
            spatial_map=spatial_map,
            next_frame=gen_frame,
            action_name=action,
            prompt=prompt,
            step_idx=step_i,
            elapsed_s=elapsed,
            metrics=metrics,
            out_path=panel_p,
        )
        print(f"  Saved visual diagnostic panel: {panel_p.name}")

        current_frame = gen_frame

    summary_p = out_dir / "experiment_summary.json"
    summary_data = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "steps": steps,
        "cfg_scale": cfg_scale,
        "device": device,
        "results": [
            {
                "step": m["step"],
                "action": m["action"],
                "from_pos": m["from_pos"],
                "to_pos": m["to_pos"],
                "latency_s": m["elapsed_s"],
                "from_mae": m["metrics"]["from_cell_mae"],
                "to_mae": m["metrics"]["to_cell_mae"],
                "avg_static_mae": m["metrics"]["avg_static_mae"],
                "max_static_mae": m["metrics"]["max_static_mae"],
            }
            for m in all_metrics
        ],
    }
    summary_p.write_text(json.dumps(summary_data, indent=2))
    print(f"\nSuite V2 complete! Summary saved to {summary_p}")


def main():
    parser = argparse.ArgumentParser(description="Diffusion Anti-Hallucination Suite V2")
    parser.add_argument("--steps", type=int, default=25, help="Diffusion inference steps")
    parser.add_argument("--cfg", type=float, default=2.0, help="True CFG scale")
    parser.add_argument("--out", type=str, default="neural_diffusion_exp2", help="Output directory")
    parser.add_argument("--device", type=str, default="cuda", help="Execution device (cuda/cpu)")
    args = parser.parse_args()

    run_anti_hallucination_suite_v2(
        out_dir=HERE / args.out,
        steps=args.steps,
        cfg_scale=args.cfg,
        device=args.device,
    )


if __name__ == "__main__":
    main()

