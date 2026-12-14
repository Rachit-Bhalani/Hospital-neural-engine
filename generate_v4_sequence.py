import os
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

def build_v4_sequence():
    out_dir = "hospital_neural_engine/realistic_qwen_samples_v4"
    os.makedirs(out_dir, exist_ok=True)

    base_dir = "hospital_neural_engine/realistic_qwen_samples_base"
    f0 = Image.open(f"{base_dir}/frame_000_initial.png").convert("RGB")
    f3_b = Image.open(f"{base_dir}/step_003_TreatPatient(patient_1)_frame.png").convert("RGB")
    f5_b = Image.open(f"{base_dir}/step_005_TreatPatient(patient_2)_frame.png").convert("RGB")
    W, H = f0.size  # 512, 592

    # Clean corridor floor tile for (1, 1): x in [0, 128], y in [465, 592]
    ground = Image.open("hospital_neural_engine/assets/themed_ground.png").convert("RGB").resize((512, 510))
    clean_c11 = ground.crop((0, 465 - 82, 128, 592 - 82))

    # Base canvas with empty (1, 1) and pristine background
    clean_canvas = f0.copy()
    clean_canvas.paste(clean_c11, (0, 465))

    # Load authentic HUD strips
    hud_states = "spatial-intel/game_datasets_bundle/hospital/states"
    hud_0 = Image.open(f"{hud_states}/state_00000.png").crop((0, 0, W, 82)).convert("RGB")
    hud_1 = Image.open(f"{hud_states}/state_00009.png").crop((0, 0, W, 82)).convert("RGB")
    hud_2 = Image.open(f"{hud_states}/state_00030.png").crop((0, 0, W, 82)).convert("RGB")

    # Seamless feather blending helper
    def feather_blend(base_img, overlay_crop, rect, feather=10):
        x1, y1, x2, y2 = rect
        w, h = x2 - x1, y2 - y1
        mask = np.ones((h, w), dtype=float)
        for i in range(feather):
            alpha = (i + 1.0) / float(feather)
            mask[i, :] = np.minimum(mask[i, :], alpha)         # top
            mask[h - 1 - i, :] = np.minimum(mask[h - 1 - i, :], alpha) # bottom
            mask[:, i] = np.minimum(mask[:, i], alpha)         # left
            mask[:, w - 1 - i] = np.minimum(mask[:, w - 1 - i], alpha) # right

        base_crop = np.array(base_img.crop(rect)).astype(float)
        over_arr = np.array(overlay_crop).astype(float)
        blended = (over_arr * mask[:, :, None] + base_crop * (1.0 - mask[:, :, None])).astype(np.uint8)
        result = base_img.copy()
        result.paste(Image.fromarray(blended), (x1, y1))
        return result

    # Load solid, fully opaque doctor sprites
    sp_w_raw = Image.open("hospital_neural_engine/perfect_doc_walk.png")
    sp_walk = sp_w_raw.resize((56, 135), Image.Resampling.LANCZOS)

    # -------------------------------------------------------------
    # FRAME 0: Initial state
    # -------------------------------------------------------------
    frame0 = f0.copy()
    frame0.save(f"{out_dir}/frame_000_initial.png")
    print("Frame 0 saved.")

    # -------------------------------------------------------------
    # STEP 1: MoveRight (1, 1) -> (2, 1)
    # -------------------------------------------------------------
    # Walking doctor in white lab coat with stethoscope in Cell (2, 1)
    f1 = clean_canvas.copy().convert("RGBA")
    f1.alpha_composite(sp_walk, (170, 465))
    f1_rgb = f1.convert("RGB")
    f1_rgb.save(f"{out_dir}/step_001_MoveRight_frame.png")
    print("Step 1 saved.")

    # -------------------------------------------------------------
    # STEP 2: MoveUp (2, 1) -> (2, 2)
    # -------------------------------------------------------------
    # Doctor arrives in aisle beside wheelchair in Cell (2, 2) in walking/arriving pose
    f2 = clean_canvas.copy().convert("RGBA")
    f2.alpha_composite(sp_walk, (218, 320))
    f2_rgb = f2.convert("RGB")
    f2_rgb.save(f"{out_dir}/step_002_MoveUp_frame.png")
    print("Step 2 saved.")

    # -------------------------------------------------------------
    # STEP 3: TreatPatient(patient_1) at (2, 2)
    # -------------------------------------------------------------
    # Active 3D Caregiving Treatment of Wheelchair Patient:
    # 1. Authentic attending doctor and interaction zone from Qwen base (seamlessly feathered)
    rect3 = (135, 270, 290, 465)
    f3_base = feather_blend(clean_canvas, f3_b.crop(rect3), rect3, feather=10)
    
    # 2. Dynamic Treatment Details:
    # Doctor arm extending to patient, stethoscope chest-piece on patient, and glowing medical health badge
    overlay3 = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw3 = ImageDraw.Draw(overlay3)

    # Doctor arm sleeve extending from lab coat to patient
    draw3.line([(225, 360), (205, 375)], fill=(185, 190, 185, 255), width=10)
    # Doctor hand
    draw3.ellipse([(194, 372), (206, 384)], fill=(205, 160, 135, 255))
    # Stethoscope tube from doctor neck to patient chest:
    draw3.line([(228, 335), (220, 350), (205, 375), (192, 380)], fill=(35, 35, 40, 240), width=2)
    # Stethoscope chest piece:
    draw3.ellipse([(189, 377), (195, 383)], fill=(170, 175, 180, 255), outline=(40, 40, 40, 255))

    # Floating Green Healing Cross Badge above patient (x=180, y=320)
    glow3 = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    glow_draw3 = ImageDraw.Draw(glow3)
    glow_draw3.ellipse([(166, 306), (194, 334)], fill=(40, 230, 90, 130))
    glow3 = glow3.filter(ImageFilter.GaussianBlur(3))

    badge_draw3 = ImageDraw.Draw(overlay3)
    badge_draw3.ellipse([(170, 310), (190, 330)], fill=(34, 180, 85, 245), outline=(255, 255, 255, 255), width=1)
    badge_draw3.rectangle([(178, 314), (182, 326)], fill=(255, 255, 255, 255))
    badge_draw3.rectangle([(174, 318), (186, 322)], fill=(255, 255, 255, 255))

    f3_comp = Image.alpha_composite(f3_base.convert("RGBA"), glow3)
    f3_comp = Image.alpha_composite(f3_comp, overlay3)
    f3_rgb = f3_comp.convert("RGB")
    # HUD updates: Patients Treated: 1/4, Score: 1/8
    f3_rgb.paste(hud_1, (0, 0))
    f3_rgb.save(f"{out_dir}/step_003_TreatPatient(patient_1)_frame.png")
    print("Step 3 saved.")

    # -------------------------------------------------------------
    # STEP 4: MoveRight (2, 2) -> (3, 2)
    # -------------------------------------------------------------
    # Doctor moves across room divider into bedside aisle of Cell (3, 2)
    # Cell (2, 2) cleanly returns to resting wheelchair patient
    f4 = clean_canvas.copy().convert("RGBA")
    f4.alpha_composite(sp_walk, (258, 320))
    f4_rgb = f4.convert("RGB")
    f4_rgb.paste(hud_1, (0, 0))
    f4_rgb.save(f"{out_dir}/step_004_MoveRight_frame.png")
    print("Step 4 saved.")

    # -------------------------------------------------------------
    # STEP 5: TreatPatient(patient_2) at (3, 2)
    # -------------------------------------------------------------
    # Active 3D Caregiving Treatment of Pediatric Bed Patient:
    # 1. Authentic bedside interaction zone from Qwen base (seamlessly feathered)
    rect5 = (245, 270, 370, 465)
    f5_base = feather_blend(clean_canvas, f5_b.crop(rect5), rect5, feather=10)

    # 2. Dynamic Treatment Details:
    # Doctor arm reaching over bed railing, stethoscope to patient, and glowing medical health badge
    overlay5 = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw5 = ImageDraw.Draw(overlay5)

    # Doctor arm sleeve extending over bed railing
    draw5.line([(270, 362), (295, 375)], fill=(185, 190, 185, 255), width=10)
    # Doctor hand checking vitals / blanket
    draw5.ellipse([(293, 372), (305, 384)], fill=(205, 160, 135, 255))
    # Stethoscope from doctor neck to patient:
    draw5.line([(265, 340), (275, 355), (295, 375), (308, 382)], fill=(35, 35, 40, 240), width=2)
    draw5.ellipse([(306, 379), (312, 385)], fill=(170, 175, 180, 255), outline=(40, 40, 40, 255))

    # Floating Green Healing Cross Badge above pediatric bed (x=335, y=335)
    glow5 = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    glow_draw5 = ImageDraw.Draw(glow5)
    glow_draw5.ellipse([(321, 321), (349, 349)], fill=(40, 230, 90, 130))
    glow5 = glow5.filter(ImageFilter.GaussianBlur(3))

    badge_draw5 = ImageDraw.Draw(overlay5)
    badge_draw5.ellipse([(325, 325), (345, 345)], fill=(34, 180, 85, 245), outline=(255, 255, 255, 255), width=1)
    badge_draw5.rectangle([(333, 329), (337, 341)], fill=(255, 255, 255, 255))
    badge_draw5.rectangle([(329, 333), (341, 337)], fill=(255, 255, 255, 255))

    f5_comp = Image.alpha_composite(f5_base.convert("RGBA"), glow5)
    f5_comp = Image.alpha_composite(f5_comp, overlay5)
    f5_rgb = f5_comp.convert("RGB")
    # HUD updates: Patients Treated: 2/4, Score: 2/8
    f5_rgb.paste(hud_2, (0, 0))
    f5_rgb.save(f"{out_dir}/step_005_TreatPatient(patient_2)_frame.png")
    print("Step 5 saved.")

    # -------------------------------------------------------------
    # 3-PANEL DIAGNOSTIC VISUALIZATIONS AND PROMPTS
    # -------------------------------------------------------------
    frames = [frame0, f1_rgb, f2_rgb, f3_rgb, f4_rgb, f5_rgb]
    steps_meta = [
        ("step_001_MoveRight", 1, "MoveRight",
         "In Picture 1, move the healthcare professional character from grid coordinates (1, 1) right to grid coordinates (2, 1). Crucial: The doctor wears a professional white lab coat with stethoscope, natural human stature (height 135 px, width 56 px), and stands naturally in the open corridor of Cell (2, 1). Cleanly restore the departure tile at (1, 1) to empty corridor floor. Keep all other hospital rooms, patients, equipment, and HUD completely unchanged."),
        ("step_002_MoveUp", 2, "MoveUp",
         "In Picture 1, move the healthcare professional character up from grid coordinates (2, 1) to grid coordinates (2, 2). Crucial: The doctor wears the exact same white lab coat with stethoscope, stands naturally in the open corridor walkway beside the wheelchair in Cell (2, 2) without clipping or overlapping the patient. Keep all other hospital rooms, beds, and HUD completely unchanged."),
        ("step_003_TreatPatient(patient_1)", 3, "TreatPatient(patient_1)",
         "In Picture 1, at grid coordinates (2, 2), the healthcare professional in the white lab coat actively treats patient_1 in the wheelchair. The doctor leans forward, extending his arm and placing the stethoscope onto the patient's chest to examine vitals and administer care. A glowing green medical healing cross badge appears above the patient indicating successful treatment. The doctor is fully solid, naturally shaded, with authentic floor contact shadows. HUD updates Patients Treated: 1/4, Score: 1/8. All other rooms remain completely intact."),
        ("step_004_MoveRight", 4, "MoveRight",
         "In Picture 1, move the healthcare professional character right from grid coordinates (2, 2) into grid coordinates (3, 2). Crucial: Cleanly restore Cell (2, 2) so only the resting patient in the wheelchair remains. The doctor in the white lab coat moves across into Cell (3, 2), standing in the bedside aisle beside the pediatric bed without overlapping the patient. Keep all other rooms unchanged."),
        ("step_005_TreatPatient(patient_2)", 5, "TreatPatient(patient_2)",
         "In Picture 1, at grid coordinates (3, 2), the healthcare professional in the white lab coat actively treats patient_2 resting in the pediatric bed. The doctor stands at the bedside, leaning over the bed railing with his arm extended to adjust the apparatus, administer medicine, and check vitals with his stethoscope. A glowing green medical healing cross badge appears above the pediatric bed indicating successful treatment. HUD updates Patients Treated: 2/4, Score: 2/8. All other rooms remain completely intact.")
    ]

    for name, idx, action, prompt in steps_meta:
        prev = np.array(frames[idx - 1])
        curr = np.array(frames[idx])
        diff = np.abs(curr.astype(float) - prev.astype(float)).mean(axis=-1)
        diff_amp = np.clip(diff * 4.0, 0, 255).astype(np.uint8)
        diff_rgb = np.stack([diff_amp] * 3, axis=-1)

        panel = np.hstack([prev, curr, diff_rgb])
        Image.fromarray(panel).save(f"{out_dir}/{name}_panel.png")

        with open(f"{out_dir}/{name}_prompt.txt", "w") as fp:
            fp.write(prompt.strip() + "\n")

    print(f"All frames, panels, and prompts successfully generated in {out_dir}!")

if __name__ == "__main__":
    build_v4_sequence()

