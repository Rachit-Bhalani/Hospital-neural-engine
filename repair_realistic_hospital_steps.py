#!/usr/bin/env python3
"""Targeted surgical repair for the 2 spatial misses (Steps 2 & 7) and 4 HUD character typos
(Turn 0, Steps 4, 5, 6) in `runs/opensource_realistic_hospital_10_steps/`, using 100% open-source
Qwen3.8-27B + Qwen/Qwen-Image-Edit-2511 on 2x NVIDIA A100-SXM4-80GB, then rebuilding the montage
and updating `time_profiling.md`, `time_profiling.json`, and `rollout_summary.json`.
"""

from __future__ import annotations

import json
import os
import socket
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from rollout_realistic_hospital_10steps import (
    DEFAULT_IMAGE_MODEL_ID,
    DEFAULT_VLM_PATH,
    HUD_H,
    IMG_H,
    IMG_W,
    NEGATIVE_PROMPT_EDIT,
    OpenSourceImageEngine,
    OpenSourceVisualPlanner,
    build_rollout_10_trajectory,
    build_trajectory_montage,
    cell_bbox,
    format_hud,
    load_symbolic_specs,
    verify_step_spatial_accuracy,
    write_time_profiling_files,
)

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "runs/opensource_realistic_hospital_10_steps"


def make_clean_hud_reference(image: Image.Image, expected_hud: str) -> Image.Image:
    """Creates Picture 2 for dual-image HUD-only neural editing: identical copy of `image`
    with ONLY the top 72px navy banner containing exact crisp `expected_hud`."""
    ref = image.convert("RGB").copy()
    draw = ImageDraw.Draw(ref)
    try:
        font_hud = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
    except Exception:
        font_hud = ImageFont.load_default()
    draw.rectangle([0, 0, IMG_W, HUD_H], fill=(14, 24, 42))
    bbox = draw.textbbox((0, 0), expected_hud, font=font_hud)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text(((IMG_W - tw) // 2, (HUD_H - th) // 2 - 2), expected_hud, fill=(245, 248, 255), font=font_hud)
    return ref


def repair_hud_dual_image(
    img_engine: OpenSourceImageEngine,
    planner: OpenSourceVisualPlanner,
    image: Image.Image,
    target_pos: Tuple[int, int],
    expected_hud: str,
    base_seed: int,
    steps: int = 30,
    cfg: float = 4.0,
    max_tries: int = 3,
) -> Tuple[Image.Image, Dict[str, Any], float, float, int]:
    """Repairs ONLY the top HUD banner via dual-image Qwen-Image-Edit-2511 using Picture 2's
    clean HUD banner as exact visual text reference while preserving the entire hospital below."""
    hud_ref = make_clean_hud_reference(image, expected_hud)
    prompt = (
        f'Edit Picture 1 using Picture 2 ONLY to fix the top dark navy HUD text banner. '
        f'Replace the top HUD banner text in Picture 1 with the EXACT crisp centered white sans-serif '
        f'text shown at the top of Picture 2: "{expected_hud}" (pay careful attention to the exact '
        f'spelling of "SCORE" and every vertical bar separator "|"). Keep the ENTIRE 4x4 hospital '
        f'scene below the HUD banner — every wall, floor tile, room, bed, wheelchair, desk, medical '
        f'monitor, shelf, plant, and every person — 100% pixel-identical to Picture 1.'
    )
    gen_s = 0.0
    ver_s = 0.0
    best_im = image
    best_audit: Dict[str, Any] = {}
    tries_used = 0

    for attempt in range(1, max_tries + 1):
        tries_used = attempt
        t_g = time.time()
        gen = torch.Generator(device=img_engine.device).manual_seed(base_seed + attempt * 73)
        with torch.inference_mode():
            cand = img_engine.edit_pipe(
                image=[image, hud_ref],
                prompt=prompt,
                negative_prompt="SECORE, SSCORE, typo, garbled HUD, missing bar, altered hospital, moved admin, duplicate person",
                width=IMG_W,
                height=IMG_H,
                num_inference_steps=steps,
                true_cfg_scale=cfg,
                generator=gen,
            ).images[0].convert("RGB")
        gen_s += time.time() - t_g

        t_v = time.time()
        audit = planner.verify_generated_step_vlm(cand, target_pos, expected_hud)
        ver_s += time.time() - t_v
        hosp_mae = float(np.abs(np.asarray(cand, dtype=np.float32)[HUD_H:] - np.asarray(image, dtype=np.float32)[HUD_H:]).mean())
        print(f"    [HUD Dual-Edit {attempt}/{max_tries}] hosp_MAE={hosp_mae:.2f} | VLM={audit}")
        if audit.get("hud_matches", False) and hosp_mae < 10.0 and audit.get("admin_count", 1) == 1:
            return cand, audit, gen_s, ver_s, tries_used
        if hosp_mae < 10.0 and audit.get("admin_count", 1) == 1:
            best_im = cand
            best_audit = audit

    return best_im, best_audit, gen_s, ver_s, tries_used


def build_pinpoint_spatial_guide(
    s0_image: Image.Image,
    to_pos: Tuple[int, int],
    expected_hud: str,
    spot_offset: Tuple[int, int],
) -> Image.Image:
    """Creates a pinpoint Picture 2 spatial guide with:
      - Exact target HUD banner at top
      - Subtle 4x4 grid lines
      - Bold RED outline + X on (1,1)
      - Bold BRIGHT GREEN outline on exact target cell `to_pos`
      - Bright green target crosshair/ring right on the exact open floor spot inside `to_pos`!
    """
    guide = make_clean_hud_reference(s0_image, expected_hud).convert("RGBA")
    overlay = Image.new("RGBA", guide.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    for row in range(1, 5):
        for col in range(1, 5):
            x1, y1, x2, y2 = cell_bbox(col, row)
            draw.rectangle([x1, y1, x2, y2], outline=(255, 255, 255, 70), width=1)

    rx1, ry1, rx2, ry2 = cell_bbox(1, 1)
    draw.rectangle([rx1 + 5, ry1 + 5, rx2 - 5, ry2 - 5], outline=(255, 45, 45, 240), width=6)
    draw.line([rx1 + 26, ry1 + 26, rx2 - 26, ry2 - 26], fill=(255, 45, 45, 225), width=5)
    draw.line([rx1 + 26, ry2 - 26, rx2 - 26, ry1 + 26], fill=(255, 45, 45, 225), width=5)

    gx1, gy1, gx2, gy2 = cell_bbox(to_pos[0], to_pos[1])
    draw.rectangle([gx1 + 5, gy1 + 5, gx2 - 5, gy2 - 5], outline=(35, 255, 100, 250), width=7)

    # Pinpoint green target ring right on the exact open floor spot inside the room!
    cx, cy = gx1 + spot_offset[0], gy1 + spot_offset[1]
    draw.ellipse([cx - 26, cy - 26, cx + 26, cy + 26], fill=(35, 255, 100, 90), outline=(35, 255, 100, 255), width=5)
    draw.ellipse([cx - 8, cy - 8, cx + 8, cy + 8], fill=(255, 255, 255, 230))

    return Image.alpha_composite(guide, overlay).convert("RGB")


def main():
    t_repair_start = time.time()
    summary_path = OUT_DIR / "rollout_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    records: List[Dict[str, Any]] = summary["steps"]
    hw_info = summary["hardware"]
    load_times = summary["model_load_times_s"]

    specs = load_symbolic_specs()
    init_state, traj_steps = build_rollout_10_trajectory(specs)
    traj_by_idx = {st["step_idx"]: st for st in traj_steps}

    planner = OpenSourceVisualPlanner(DEFAULT_VLM_PATH, device="cuda:0")
    img_engine = OpenSourceImageEngine(DEFAULT_IMAGE_MODEL_ID, device="cuda:1")

    # ------------------------------------------------------------------
    # 1. Dual-Image Neural HUD Repair for Turn 0, Step 4, Step 5, Step 6
    # ------------------------------------------------------------------
    hud_fix_steps = [
        (0, "step_000_initial.png", (1, 1), format_hud(init_state["ints"])),
        (4, "step_004_MoveRight.png", (3, 2), format_hud(traj_by_idx[4]["to_state"]["ints"])),
        (5, "step_005_TreatPatient.png", (3, 2), format_hud(traj_by_idx[5]["to_state"]["ints"])),
        (6, "step_006_MoveUp.png", (3, 3), format_hud(traj_by_idx[6]["to_state"]["ints"])),
    ]
    for s_idx, fname, pos, exp_hud in hud_fix_steps:
        p = OUT_DIR / fname
        print(f"\n[HUD Repair] Step {s_idx:02d} ({fname}) -> '{exp_hud}'")
        im = Image.open(p).convert("RGB")
        fixed, audit, g_s, v_s, n_try = repair_hud_dual_image(
            img_engine, planner, im, pos, exp_hud, base_seed=900 + s_idx * 41, max_tries=2
        )
        fixed.save(p)
        rec = records[s_idx]
        rec["vlm_audit"] = audit
        rec["img_gen_time_s"] = round(rec["img_gen_time_s"] + g_s, 2)
        rec["verify_time_s"] = round(rec["verify_time_s"] + v_s, 2)
        rec["step_total_time_s"] = round(rec["vlm_plan_time_s"] + rec["img_gen_time_s"] + rec["verify_time_s"], 2)
        rec["attempts"] = rec.get("attempts", 1) + n_try
        print(f"  [✓] Updated {fname} (hud_matches={audit.get('hud_matches')}, +{g_s + v_s:.1f}s)")

    # Reload cleaned S_0!
    frame_0 = Image.open(OUT_DIR / "step_000_initial.png").convert("RGB")

    # ------------------------------------------------------------------
    # 2. Pinpoint Spatial Repair for Step 02 -> (2,2) and Step 07 -> (2,3)
    # ------------------------------------------------------------------
    spatial_repairs = [
        (
            2,
            (158, 128),  # Exact open right-side floor INSIDE Ward 1 (2,2) between elderly patient & right wall
            (
                "standing upright neatly INSIDE the enclosed Ward 1 room cell (2,2) right on the bright green target "
                "circle beside the elderly patient's feet/right side, holding his clipboard (strictly INSIDE the four "
                "walls of Ward 1 (2,2) to the LEFT of the dividing wall — DO NOT place him in the pediatric room (3,2)! "
                "Keep the elderly patient, reclining chair, and monitors 100% intact!)"
            ),
        ),
        (
            7,
            (164, 152),  # Exact open lower-right floor INSIDE Operating Room (2,3) beside surgeon & OR table
            (
                "standing neatly INSIDE the enclosed Operating Room cell (2,3) right on the bright green target circle "
                "on the open gray floor right beside the stainless-steel operating table and teal-scrubs surgeon, facing "
                "the surgeon and holding his clipboard in staff coordination (strictly INSIDE the four white walls of "
                "Operating Room (2,3) to the LEFT of the wall separating it from the Nursing Station — DO NOT place him "
                "in the Nursing Station or in the right-hand hallway! Keep the single surgeon and OR table 100% intact!)"
            ),
        ),
    ]

    prompts_dir = OUT_DIR / "prompts"
    guides_dir = OUT_DIR / "spatial_guides"

    for s_idx, spot_xy, custom_pose in spatial_repairs:
        st = traj_by_idx[s_idx]
        act = st["action_name"]
        from_s = st["from_state"]
        to_s = st["to_state"]
        stem = st["filename_stem"]
        to_pos = (to_s["px"], to_s["py"])
        expected_hud = format_hud(to_s["ints"])

        print("\n" + "=" * 80)
        print(f"[Spatial Repair] Step {s_idx:02d} ({act}) -> EXACT cell {to_pos} | HUD: '{expected_hud}'")

        guide_img = build_pinpoint_spatial_guide(frame_0, to_pos, expected_hud, spot_xy)
        guide_img.save(guides_dir / f"{stem}_guide.png")

        # Pass FULL YAML + RDDL + JSONL + state + pinpoint guide to Qwen3.8-27B
        t_p = time.time()
        user_msg = f"""Full Game Specification Context (passed at every step):

=== hospital.yaml ===
{specs['yaml_text']}

=== hospital_domain.rddl ===
{specs['domain_rddl_text']}

=== hospital_instance.rddl ===
{specs['instance_rddl_text']}

=== Exact Step {s_idx}/10 State & Transition ===
- Action: {act} | Previous state: {json.dumps(from_s)} | New state: {json.dumps(to_s)}
- Transition(s): {json.dumps(st['transitions'])}
- Required Player Cell: {to_pos}
- Required Top HUD Text (shown at the top of Picture 2): "{expected_hud}"

Look at Picture 1 (clean realistic 4x4 hospital) and Picture 2 (pinpoint guide with UPDATED HUD "{expected_hud}", RED X on bottom-left (1,1), BRIGHT GREEN BOX on {to_pos}, and a BRIGHT GREEN TARGET CIRCLE right on the exact open floor spot INSIDE room {to_pos}).
Write ONE crisp editing prompt (130-175 words) for Qwen-Image-Edit-2511:
1. Edit Picture 1 using Picture 2 strictly as a spatial & HUD guide — the output MUST have ZERO red X, ZERO green box, ZERO green target circle, and ZERO white grid lines!
2. Completely remove the royal-blue-suited hospital administrator from bottom-left cell (1,1) marked by the RED X in Picture 2, restoring the clean floor tiles underneath.
3. Place the EXACT SAME royal-blue-suited hospital administrator from Picture 1 (brown hair, royal-blue suit, white shirt, red tie, clipboard) right on top of the BRIGHT GREEN TARGET CIRCLE inside cell {to_pos}: {custom_pose}
4. Strictly ONLY ONE royal-blue-suited administrator in the entire image. Keep all 16 hospital cells, walls, lighting, and all 5 other entities 100% identical to Picture 1.
5. Replace the top dark navy HUD banner with the EXACT updated crisp white text shown at the top of Picture 2: "{expected_hud}".

Output ONLY the final edit prompt."""

        edit_prompt = planner._generate(
            [
                {
                    "role": "system",
                    "content": (
                        "You are a precise visual game-engine editor writing a concise two-image editing prompt "
                        "(130-175 words) for Qwen-Image-Edit-2511. Move ONLY the royal-blue-suited administrator "
                        "onto the exact bright green target circle inside the green box room, copy the updated "
                        "HUD banner from Picture 2, and remove ALL red/green/white guide overlays completely. "
                        "Output ONLY the final edit prompt."
                    ),
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": frame_0},
                        {"type": "image", "image": guide_img},
                        {"type": "text", "text": user_msg},
                    ],
                },
            ],
            max_new_tokens=340,
        )
        plan_s = time.time() - t_p
        (prompts_dir / f"{stem}_prompt.txt").write_text(edit_prompt, encoding="utf-8")
        print(f"  [VLM Repair Prompt ({plan_s:.2f}s)]:\n  {edit_prompt}\n")

        best_frame = None
        best_metrics = None
        best_audit = None
        best_score = -1e9
        gen_s = 0.0
        ver_s = 0.0
        attempts = 0

        for attempt in range(1, 5):
            attempts = attempt
            seed_try = 1200 + s_idx * 137 + attempt * 59
            t_g = time.time()
            cand = img_engine.edit_with_guide(frame_0, guide_img, edit_prompt, steps=30, cfg_scale=4.0, seed=seed_try)
            gen_s += time.time() - t_g

            t_v = time.time()
            sm = verify_step_spatial_accuracy(frame_0, cand, to_pos)
            va = planner.verify_generated_step_vlm(cand, to_pos, expected_hud)
            ver_s += time.time() - t_v

            comb = (
                sm["spatial_score"]
                + (30.0 if va.get("hud_matches", False) else 0.0)
                + (30.0 if va.get("admin_count", 0) == 1 else -25.0)
                + (25.0 if va.get("admin_cell_ok", False) else -20.0)
                + (20.0 if va.get("clean_no_guides", False) else -30.0)
            )
            print(
                f"  [Repair Attempt {attempt}/4] top_cell={sm['top_changed_cell']} "
                f"(target={list(to_pos)}, ok={sm['target_is_top']}) | "
                f"target_MAE={sm['target_cell_mae']:.1f}, static_MAE={sm['avg_static_mae']:.1f}, "
                f"green={sm['neon_green_leak']:.4f}, red={sm['neon_red_leak']:.4f} | "
                f"score={comb:.1f} | VLM={va}"
            )
            if comb > best_score:
                best_score = comb
                best_frame = cand
                best_metrics = sm
                best_audit = va

            if (
                sm["target_is_top"]
                and sm["neon_green_leak"] < 0.02
                and sm["neon_red_leak"] < 0.02
                and va.get("hud_matches", False)
                and va.get("admin_count", 0) == 1
                and va.get("admin_cell_ok", False)
                and va.get("clean_no_guides", False)
            ):
                break

        # If spatial placement succeeded cleanly but HUD still had a 1-char typo, run dual-image HUD repair!
        if best_audit and not best_audit.get("hud_matches", True):
            print(f"  [Step {s_idx:02d} HUD Dual-Polish] Polishing HUD -> '{expected_hud}'...")
            best_frame, best_audit, hg_s, hv_s, hn = repair_hud_dual_image(
                img_engine, planner, best_frame, to_pos, expected_hud, base_seed=3000 + s_idx * 17, max_tries=2
            )
            gen_s += hg_s
            ver_s += hv_s
            best_metrics = verify_step_spatial_accuracy(frame_0, best_frame, to_pos)

        out_p = OUT_DIR / f"{stem}.png"
        best_frame.save(out_p)
        print(f"  [✓] Saved repaired {out_p.name} (top={best_metrics['top_changed_cell']}, ok={best_metrics['target_is_top']})")

        rec = records[s_idx]
        rec["attempts"] = attempts
        rec["spatial_metrics"] = best_metrics
        rec["vlm_audit"] = best_audit
        rec["vlm_plan_time_s"] = round(plan_s, 2)
        rec["img_gen_time_s"] = round(gen_s, 2)
        rec["verify_time_s"] = round(ver_s, 2)
        rec["step_total_time_s"] = round(plan_s + gen_s + ver_s, 2)
        rec["prompt"] = edit_prompt

    # ------------------------------------------------------------------
    # 3. Rebuild Montage & Update Profiling Files Cleanly
    # ------------------------------------------------------------------
    frames_meta: List[Dict[str, Any]] = [
        {"step": 0, "path": OUT_DIR / "step_000_initial.png", "title": "Turn 0: Initial State S_0", "subtitle": "Admin: (1,1) | Score: 0/8"}
    ]
    sub_extras = {3: " | Treats P1", 5: " | Treats P2", 6: " | Energy: 1/3", 7: " | Energy: 2/3", 10: " | Res: 1/5"}
    for st in traj_steps:
        idx = st["step_idx"]
        to_s = st["to_state"]
        frames_meta.append(
            {
                "step": idx,
                "path": OUT_DIR / f"{st['filename_stem']}.png",
                "title": f"Step {idx}: {st['action_name']}",
                "subtitle": f"Admin: ({to_s['px']},{to_s['py']}){sub_extras.get(idx, '')} | Score: {to_s['ints'][3]}/8",
            }
        )

    montage_path = OUT_DIR / "opensource_realistic_hospital_10_steps_montage.png"
    build_trajectory_montage(frames_meta, montage_path, cols=4)

    class _Args:
        steps = 30
        cfg = 4.0
        seed = 42

    total_wall_s = round(sum(r["step_total_time_s"] for r in records) + load_times["vlm_load_s"] + load_times["img_load_s"], 2)
    write_time_profiling_files(OUT_DIR, hw_info, load_times, records, total_wall_s, _Args())
    summary["steps"] = records
    summary["total_wall_time_s"] = total_wall_s
    summary["repair_pass_wall_s"] = round(time.time() - t_repair_start, 2)
    summary["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n" + "=" * 80)
    print(f"REPAIR COMPLETE in {time.time() - t_repair_start:.1f}s! All 11 frames & montage updated.")
    print("=" * 80)


if __name__ == "__main__":
    main()
