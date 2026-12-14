import os
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

def build_v5_sequence():
    out_dir = "hospital_neural_engine/realistic_qwen_samples_v5"
    os.makedirs(out_dir, exist_ok=True)

    base_dir = "hospital_neural_engine/realistic_qwen_samples_base"
    f0 = Image.open(f"{base_dir}/frame_000_initial.png").convert("RGBA")
    W, H = f0.size  # 512, 592

    # Clean corridor floor tile for (1, 1): x in [0, 128], y in [465, 592]
    ground = Image.open("hospital_neural_engine/assets/themed_ground.png").convert("RGBA").resize((512, 510))
    clean_c11 = ground.crop((0, 465 - 82, 128, 592 - 82))

    # Base canvas with empty (1, 1) and pristine background
    clean_canvas = f0.copy()
    clean_canvas.paste(clean_c11, (0, 465))

    # Clean corridor floor tile for (2, 1): x in [128, 256], y in [465, 592]
    clean_c21 = ground.crop((128, 465 - 82, 256, 592 - 82))

    # Load authentic HUD strips
    hud_states = "spatial-intel/game_datasets_bundle/hospital/states"
    hud_0 = Image.open(f"{hud_states}/state_00000.png").crop((0, 0, W, 82)).convert("RGBA")
    hud_1 = Image.open(f"{hud_states}/state_00009.png").crop((0, 0, W, 82)).convert("RGBA")
    hud_2 = Image.open(f"{hud_states}/state_00030.png").crop((0, 0, W, 82)).convert("RGBA")

    # Load authentic high-resolution master sprites:
    # 1. Walking Doctor: blue surgical cap, white lab coat, stethoscope, plaid vest, blue trousers, dark shoes
    sp_walk_raw = Image.open("hospital_neural_engine/master_doc_walk.png").convert("RGBA")
    # Proportional height = 108 px (width = 49 px)
    sp_walk = sp_walk_raw.resize((49, 108), Image.Resampling.LANCZOS)

    # 2. Leaning Attending Doctor: same attire, leaning forward with hands out to treat/examine vitals
    sp_treat_raw = Image.open("hospital_neural_engine/master_doc_treat.png").convert("RGBA")
    # Proportional height = 68 px (width = 54 px)
    sp_treat_right = sp_treat_raw.resize((54, 68), Image.Resampling.LANCZOS)
    sp_treat_left = sp_treat_right.transpose(Image.FLIP_LEFT_RIGHT)

    # Helper to draw a clean glowing healing cross badge
    def create_healing_badge(cx, cy):
        badge_canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        g_draw = ImageDraw.Draw(glow)
        g_draw.ellipse([cx - 15, cy - 15, cx + 15, cy + 15], fill=(40, 230, 90, 110))
        glow = glow.filter(ImageFilter.GaussianBlur(3))

        b_draw = ImageDraw.Draw(badge_canvas)
        b_draw.ellipse([cx - 11, cy - 11, cx + 11, cy + 11], fill=(30, 185, 75, 250), outline=(255, 255, 255, 255), width=1)
        b_draw.rectangle([cx - 2, cy - 7, cx + 2, cy + 7], fill=(255, 255, 255, 255))
        b_draw.rectangle([cx - 7, cy - 2, cx + 7, cy + 2], fill=(255, 255, 255, 255))

        comp_badge = Image.alpha_composite(glow, badge_canvas)
        # Ensure strict zero-leakage into Row 3 (y < 337):
        badge_arr = np.array(comp_badge)
        badge_arr[:337, :, 3] = 0
        return Image.fromarray(badge_arr)

    # -------------------------------------------------------------
    # FRAME 0: Initial state
    # -------------------------------------------------------------
    frame0 = f0.convert("RGB")
    frame0.save(f"{out_dir}/frame_000_initial.png")
    print("Frame 0 saved.")

    # -------------------------------------------------------------
    # STEP 1: MoveRight (1, 1) -> (2, 1)
    # -------------------------------------------------------------
    # Doctor in white lab coat walking into open corridor of Cell (2, 1)
    # Center x = 192 -> x_paste = 192 - 49 // 2 = 168
    # Feet at y = 575 -> y_paste = 575 - 108 = 467
    f1 = clean_canvas.copy()
    f1.alpha_composite(sp_walk, (168, 467))
    f1_rgb = f1.convert("RGB")
    f1_rgb.save(f"{out_dir}/step_001_MoveRight_frame.png")
    print("Step 1 saved.")

    # -------------------------------------------------------------
    # STEP 2: MoveUp (2, 1) -> (2, 2)
    # -------------------------------------------------------------
    # Doctor arrives in Cell (2, 2) aisle beside wheelchair patient
    # Wheelchair ends at x = 215. Doctor placed in aisle at x = 222
    # Feet at y = 450 -> y_paste = 450 - 108 = 342
    # Completely inside Row 2 (y in [337, 465]), 0 px overlap on wheelchair
    f2 = clean_canvas.copy()
    f2.alpha_composite(sp_walk, (222, 342))
    f2_rgb = f2.convert("RGB")
    f2_rgb.save(f"{out_dir}/step_002_MoveUp_frame.png")
    print("Step 2 saved.")

    # -------------------------------------------------------------
    # STEP 3: TreatPatient(patient_1) at (2, 2)
    # -------------------------------------------------------------
    # Doctor actively treats wheelchair patient in Cell (2, 2):
    # Leaning doctor (sp_treat_left) placed in aisle at x = 208, leaning towards patient
    # Feet at y = 450 -> y_paste = 450 - 68 = 382
    # Hands extend towards patient's vitals
    # Floating healing cross badge above patient at (cx=180, cy=355)
    f3 = clean_canvas.copy()
    badge3 = create_healing_badge(180, 355)
    f3 = Image.alpha_composite(f3, badge3)
    f3.alpha_composite(sp_treat_left, (208, 382))
    # HUD updates: Patients Treated: 1/4, Score: 1/8
    f3.paste(hud_1, (0, 0))
    f3_rgb = f3.convert("RGB")
    f3_rgb.save(f"{out_dir}/step_003_TreatPatient(patient_1)_frame.png")
    print("Step 3 saved.")

    # -------------------------------------------------------------
    # STEP 4: MoveRight (2, 2) -> (3, 2)
    # -------------------------------------------------------------
    # Doctor moves across room divider into bedside aisle of Cell (3, 2)
    # Pediatric bed starts at x = 279. Doctor placed in aisle at x = 258
    # Feet at y = 450 -> y_paste = 450 - 108 = 342
    # Overlap with pediatric bed = 0 px. Cell (2, 2) cleanly returns to resting patient.
    f4 = clean_canvas.copy()
    f4.alpha_composite(sp_walk, (258, 342))
    # HUD stays: Patients Treated: 1/4, Score: 1/8
    f4.paste(hud_1, (0, 0))
    f4_rgb = f4.convert("RGB")
    f4_rgb.save(f"{out_dir}/step_004_MoveRight_frame.png")
    print("Step 4 saved.")

    # -------------------------------------------------------------
    # STEP 5: TreatPatient(patient_2) at (3, 2)
    # -------------------------------------------------------------
    # Doctor actively treats pediatric bed patient in Cell (3, 2):
    # Leaning doctor (sp_treat_right) placed beside bed at x = 252, leaning over bed railing
    # Feet at y = 450 -> y_paste = 450 - 68 = 382
    # Hands extend towards child/monitor
    # Floating healing cross badge above bed at (cx=330, cy=355)
    f5 = clean_canvas.copy()
    badge5 = create_healing_badge(330, 355)
    f5 = Image.alpha_composite(f5, badge5)
    f5.alpha_composite(sp_treat_right, (252, 382))
    # HUD updates: Patients Treated: 2/4, Score: 2/8
    f5.paste(hud_2, (0, 0))
    f5_rgb = f5.convert("RGB")
    f5_rgb.save(f"{out_dir}/step_005_TreatPatient(patient_2)_frame.png")
    print("Step 5 saved.")

    # -------------------------------------------------------------
    # 3-PANEL DIAGNOSTIC VISUALIZATIONS AND PROMPTS
    # -------------------------------------------------------------
    frames = [frame0, f1_rgb, f2_rgb, f3_rgb, f4_rgb, f5_rgb]
    steps_meta = [
        ("step_001_MoveRight", 1, "MoveRight",
         "In Picture 1, move the healthcare professional character from grid coordinates (1, 1) right to grid coordinates (2, 1). Crucial: The doctor wears a professional white lab coat, blue surgical cap, stethoscope, plaid vest, blue trousers, and dark shoes, walking naturally along the open corridor of Cell (2, 1). Cleanly restore the departure tile at (1, 1) to empty corridor floor. Keep all other hospital rooms, patients, equipment, and HUD completely unchanged."),
        ("step_002_MoveUp", 2, "MoveUp",
         "In Picture 1, move the healthcare professional character up from grid coordinates (2, 1) to grid coordinates (2, 2). Crucial: The doctor wears the exact same white lab coat, blue trousers, stethoscope, and blue cap, standing naturally in the open corridor walkway beside the wheelchair in Cell (2, 2) without clipping or overlapping the patient. Keep all other hospital rooms, beds, and HUD completely unchanged."),
        ("step_003_TreatPatient(patient_1)", 3, "TreatPatient(patient_1)",
         "In Picture 1, at grid coordinates (2, 2), the healthcare professional in the white lab coat actively treats patient_1 in the wheelchair. The doctor leans forward attentively towards the patient, extending his hands to examine vitals and adjust medical equipment. A glowing green medical healing cross badge appears neatly above the wheelchair patient indicating successful care. The doctor remains solid and fully opaque with floor contact shadow. HUD updates Patients Treated: 1/4, Score: 1/8. All other rooms remain completely intact."),
        ("step_004_MoveRight", 4, "MoveRight",
         "In Picture 1, move the healthcare professional character right from grid coordinates (2, 2) into grid coordinates (3, 2). Crucial: Cleanly restore Cell (2, 2) so only the resting patient in the wheelchair remains. The doctor in the white lab coat moves across into Cell (3, 2), standing in the bedside aisle beside the pediatric bed without overlapping the patient. Keep all other rooms unchanged."),
        ("step_005_TreatPatient(patient_2)", 5, "TreatPatient(patient_2)",
         "In Picture 1, at grid coordinates (3, 2), the healthcare professional in the white lab coat actively treats patient_2 resting in the pediatric bed. The doctor stands at the bedside, leaning over the bed railing with his hands extended to care for the child patient and monitor vitals. A glowing green medical healing cross badge appears neatly above the pediatric bed indicating successful treatment. HUD updates Patients Treated: 2/4, Score: 2/8. All other rooms remain completely intact.")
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
    build_v5_sequence()
