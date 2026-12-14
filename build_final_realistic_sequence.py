import os
import numpy as np
from PIL import Image

def generate_final_sequence():
    out_dir = "hospital_neural_engine/realistic_qwen_samples_fixed"
    os.makedirs(out_dir, exist_ok=True)

    base_dir = "hospital_neural_engine/realistic_qwen_samples_base"
    f0 = Image.open(f"{base_dir}/frame_000_initial.png").convert("RGBA")
    W, H = f0.size  # 512, 592

    # Clean floor tile for (1, 1): x in [0, 128], y in [465, 592]
    ground = Image.open("hospital_neural_engine/assets/themed_ground.png").convert("RGBA").resize((512, 510))
    clean_c11 = ground.crop((0, 465 - 82, 128, 592 - 82))

    # Base canvas with empty (1, 1) and (2, 1)
    clean_canvas = f0.copy()
    clean_canvas.paste(clean_c11, (0, 465))

    # Load authentic HUD strips
    hud_states = "spatial-intel/game_datasets_bundle/hospital/states"
    hud_0 = Image.open(f"{hud_states}/state_00000.png").crop((0, 0, W, 82)).convert("RGBA")
    hud_1 = Image.open(f"{hud_states}/state_00009.png").crop((0, 0, W, 82)).convert("RGBA")
    hud_2 = Image.open(f"{hud_states}/state_00030.png").crop((0, 0, W, 82)).convert("RGBA")

    # Load high-fidelity realistic blue doctor sprites
    sp_walk = Image.open("hospital_neural_engine/sprite_doctor_blue_walk.png").convert("RGBA")
    sp_treat1 = Image.open("hospital_neural_engine/sprite_doctor_blue_treat1.png").convert("RGBA")
    sp_treat2 = Image.open("hospital_neural_engine/sprite_doctor_blue_treat2.png").convert("RGBA")

    # -------------------------------------------------------------
    # FRAME 0: Initial state
    # -------------------------------------------------------------
    frame0 = f0.convert("RGB")
    frame0.save(f"{out_dir}/frame_000_initial.png")
    print("Frame 0 saved.")

    # -------------------------------------------------------------
    # STEP 1: MoveRight (1, 1) -> (2, 1)
    # -------------------------------------------------------------
    f1 = clean_canvas.copy()
    # Walking doctor in blue suit placed at cell (2, 1): center x=192, feet y=590
    # sp_walk size: (47, 125) -> x_paste = 192 - 23 = 169, y_paste = 465
    f1.alpha_composite(sp_walk, (169, 465))
    f1_rgb = f1.convert("RGB")
    f1_rgb.save(f"{out_dir}/step_001_MoveRight_frame.png")
    print("Step 1 saved.")

    # -------------------------------------------------------------
    # STEP 2: MoveUp (2, 1) -> (2, 2)
    # -------------------------------------------------------------
    f2 = clean_canvas.copy()
    # Doctor in blue suit arrives in cell (2, 2) beside wheelchair
    # Cell (2, 2) col 2: x in [128, 256]. Wheelchair ends at x = 215.
    # Doctor stands at x_paste = 218 (range: 218 to 265), feet at y = 450 -> y_paste = 325
    f2.alpha_composite(sp_walk, (218, 325))
    f2_rgb = f2.convert("RGB")
    f2_rgb.save(f"{out_dir}/step_002_MoveUp_frame.png")
    print("Step 2 saved.")

    # -------------------------------------------------------------
    # STEP 3: TreatPatient(patient_1) at (2, 2)
    # -------------------------------------------------------------
    f3 = clean_canvas.copy()
    # Doctor in matching blue suit leans forward attentively towards wheelchair
    # sp_treat1 size: (41, 125) -> x_paste = 215 (range: 215 to 256, strictly in col 2), y_paste = 325
    f3.alpha_composite(sp_treat1, (215, 325))
    # HUD updates: Patients Treated: 1/4, Score: 1/8
    f3.paste(hud_1, (0, 0))
    f3_rgb = f3.convert("RGB")
    f3_rgb.save(f"{out_dir}/step_003_TreatPatient(patient_1)_frame.png")
    print("Step 3 saved.")

    # -------------------------------------------------------------
    # STEP 4: MoveRight (2, 2) -> (3, 2)
    # -------------------------------------------------------------
    f4 = clean_canvas.copy()
    # Cell (2, 2) cleanly returns to resting wheelchair patient
    # Doctor moves into cell (3, 2) beside pediatric bed:
    # x_paste = 250 -> x in [250, 297] (clearly in col 3), feet at y = 450 -> y_paste = 325
    f4.alpha_composite(sp_walk, (250, 325))
    # HUD stays: Patients Treated: 1/4, Score: 1/8
    f4.paste(hud_1, (0, 0))
    f4_rgb = f4.convert("RGB")
    f4_rgb.save(f"{out_dir}/step_004_MoveRight_frame.png")
    print("Step 4 saved.")

    # -------------------------------------------------------------
    # STEP 5: TreatPatient(patient_2) at (3, 2)
    # -------------------------------------------------------------
    f5 = clean_canvas.copy()
    # Doctor in matching blue suit leans forward attentively beside pediatric bed in cell (3, 2)
    # sp_treat2 size: (41, 125) -> x_paste = 260 (range: 260 to 301, clearly in col 3), y_paste = 325
    f5.alpha_composite(sp_treat2, (260, 325))
    # HUD updates: Patients Treated: 2/4, Score: 2/8
    f5.paste(hud_2, (0, 0))
    f5_rgb = f5.convert("RGB")
    f5_rgb.save(f"{out_dir}/step_005_TreatPatient(patient_2)_frame.png")
    print("Step 5 saved.")

    # -------------------------------------------------------------
    # Diagnostic Panels
    # -------------------------------------------------------------
    prompts = [
        ("step_001_MoveRight", "In Picture 1, move the healthcare worker character right from grid coordinates (1, 1) to grid coordinates (2, 1). Position the character standing naturally on the corridor floor with realistic contact shadows. Render natural walking posture and realistic perspective depth. Keep the entire board, all other characters, hospital beds, equipment, background, and HUD in Picture 1 completely intact and unchanged. Only make the requested character movement."),
        ("step_002_MoveUp", "In Picture 1, move the healthcare worker character up from grid coordinates (2, 1) to grid coordinates (2, 2). The character stands naturally in the open corridor walkway beside the wheelchair patient; do NOT clip or paste the character over the wheelchair or patient. Render natural walking posture and realistic perspective depth. Keep all other characters and background intact."),
        ("step_003_TreatPatient(patient_1)", "In Picture 1, at grid coordinates (2, 2), the healthcare professional attends to patient_1 resting in the wheelchair. Position the character standing naturally beside the wheelchair, leaning forward attentively to check the bedside vitals monitor and adjust the medical apparatus. Update HUD counter to Patients Treated: 1/4 and Score: 1/8."),
        ("step_004_MoveRight", "In Picture 1, move the healthcare worker character right from grid coordinates (2, 2) to grid coordinates (3, 2). The character stands naturally in the corridor walkway beside the pediatric bed in cell (3, 2). Cell (2, 2) returns cleanly to resting wheelchair patient. Keep HUD and background intact."),
        ("step_005_TreatPatient(patient_2)", "In Picture 1, at grid coordinates (3, 2), the healthcare professional attends to patient_2 resting in the pediatric bed. Position the character standing naturally beside the bed, leaning forward attentively to check the bedside monitor and adjust medical apparatus. Update HUD counter to Patients Treated: 2/4 and Score: 2/8.")
    ]

    frames = [frame0, f1_rgb, f2_rgb, f3_rgb, f4_rgb, f5_rgb]
    for idx, (pfx, prompt_text) in enumerate(prompts, 1):
        with open(f"{out_dir}/{pfx}_prompt.txt", "w") as pf:
            pf.write(prompt_text)

        prev_img = frames[idx - 1]
        curr_img = frames[idx]

        a_prev = np.array(prev_img).astype(float)
        a_curr = np.array(curr_img).astype(float)
        diff = np.abs(a_curr - a_prev).mean(axis=2)
        diff_vis = np.clip(diff * 4.0, 0, 255).astype(np.uint8)
        diff_rgb = np.stack([diff_vis, diff_vis, diff_vis], axis=2)

        panel = Image.new("RGB", (W * 3 + 20, H), (25, 25, 25))
        panel.paste(prev_img, (0, 0))
        panel.paste(curr_img, (W + 10, 0))
        panel.paste(Image.fromarray(diff_rgb), (W * 2 + 20, 0))
        panel.save(f"{out_dir}/{pfx}_panel.png")

    print("All panels and prompts saved successfully!")

if __name__ == "__main__":
    generate_final_sequence()
