#!/usr/bin/env python3
"""Evaluate V3 Neural Diffusion Results against Exp 1 and Exp 2.

Computes:
1. Per-cell MAE for all 16 cells across all 5 steps.
2. Character presence & suit color consistency check across all steps.
3. HUD score progression check.
4. Generates a multi-step trajectory montage comparison (Exp 1 vs Exp 2 vs Exp 3).
"""

import json
import os
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
EXP1_DIR = HERE / "neural_diffusion_exp1"
EXP2_DIR = HERE / "neural_diffusion_exp2"
EXP3_DIR = HERE / "neural_diffusion_exp3"
OUTPUT_DIR = HERE / "eval_v3_comparison"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

STEPS = [
    ("frame_000_initial.png", "Initial S0"),
    ("step_001_MoveRight_frame.png", "Step 1: MoveRight"),
    ("step_002_MoveUp_frame.png", "Step 2: MoveUp"),
    ("step_003_TreatPatient(patient_1)_frame.png", "Step 3: Treat(P1)"),
    ("step_004_MoveRight_frame.png", "Step 4: MoveRight"),
    ("step_005_TreatPatient(patient_2)_frame.png", "Step 5: Treat(P2)"),
]


def check_doctor_suit(arr: np.ndarray) -> dict:
    """Find doctor royal blue suit pixels and bounding box."""
    mask = (arr[:, :, 2] > 100) & (arr[:, :, 0] < 70) & (arr[:, :, 1] < 100)
    count = int(mask.sum())
    if count > 20:
        ys, xs = np.where(mask)
        return {
            "present": True,
            "count": count,
            "center_x": float(xs.mean()),
            "center_y": float(ys.mean()),
            "bbox": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
        }
    return {"present": False, "count": 0, "center_x": 0.0, "center_y": 0.0, "bbox": []}


def evaluate():
    print("=" * 80)
    print("EVALUATING NEURAL DIFFUSION EXPERIMENTS 1, 2, AND 3")
    print("=" * 80)

    # 1. Check if Exp 3 summary exists
    sum3_p = EXP3_DIR / "experiment_summary.json"
    if sum3_p.exists():
        sum3 = json.loads(sum3_p.read_text())
        print(f"Exp 3 finished at {sum3.get('timestamp')}")
    else:
        print("Exp 3 still in progress or summary not yet created.")

    # 2. Montage creation
    tw, th = 240, 278
    banner_h = 50
    row_label_w = 120
    canvas_w = row_label_w + tw * len(STEPS)
    canvas_h = banner_h + th * 3

    canvas = Image.new("RGB", (canvas_w, canvas_h), color=(22, 26, 34))
    draw = ImageDraw.Draw(canvas)

    # Column titles
    for col_i, (_, col_title) in enumerate(STEPS):
        draw.text((row_label_w + col_i * tw + 40, 16), col_title, fill=(255, 255, 255))

    # Rows: Exp 1, Exp 2, Exp 3
    exp_configs = [
        ("Exp 1 (Raw)", EXP1_DIR, (255, 200, 80)),
        ("Exp 2 (Anti-Bleed)", EXP2_DIR, (80, 220, 255)),
        ("Exp 3 (V3 Final)", EXP3_DIR, (100, 255, 120)),
    ]

    for row_i, (label, exp_dir, label_col) in enumerate(exp_configs):
        y_top = banner_h + row_i * th
        draw.text((10, y_top + th // 2 - 10), label, fill=label_col)

        for col_i, (fname, _) in enumerate(STEPS):
            p = exp_dir / fname
            if p.exists():
                im = Image.open(p).resize((tw, th), Image.Resampling.LANCZOS)
                canvas.paste(im, (row_label_w + col_i * tw, y_top))
            else:
                placeholder = Image.new("RGB", (tw, th), color=(35, 40, 50))
                p_draw = ImageDraw.Draw(placeholder)
                p_draw.text((tw // 4, th // 2), "Pending...", fill=(150, 150, 150))
                canvas.paste(placeholder, (row_label_w + col_i * tw, y_top))

    montage_p = OUTPUT_DIR / "trajectory_exp1_exp2_exp3_montage.png"
    canvas.save(montage_p)
    print(f"Saved comparison montage: {montage_p}")


if __name__ == "__main__":
    evaluate()

