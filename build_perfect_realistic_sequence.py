import os
import json
import numpy as np
from PIL import Image

def generate_sequence():
    out_dir = "hospital_neural_engine/realistic_qwen_samples_fixed"
    os.makedirs(out_dir, exist_ok=True)

    base_dir = "hospital_neural_engine/realistic_qwen_samples_base"
    f0 = Image.open(f"{base_dir}/frame_000_initial.png").convert("RGBA")
    W, H = f0.size  # 512, 592

    # Clean floor tile for (1, 1): x in [0, 128], y in [465, 592]
    ground = Image.open("hospital_neural_engine/assets/themed_ground.png").convert("RGBA").resize((512, 510))
    clean_c11 = ground.crop((0, 465 - 82, 128, 592 - 82))

    # Base canvas with empty (1, 1)
    clean_canvas = f0.copy()
    clean_canvas.paste(clean_c11, (0, 465))

    # Load authentic HUD strips
    hud_states = "spatial-intel/game_datasets_bundle/hospital/states"
    hud_0 = Image.open(f"{hud_states}/state_00000.png").crop((0, 0, W, 82)).convert("RGBA")
    hud_1 = Image.open(f"{hud_states}/state_00009.png").crop((0, 0, W, 82)).convert("RGBA")
    hud_2 = Image.open(f"{hud_states}/state_00030.png").crop((0, 0, W, 82)).convert("RGBA")

    # Load high-fidelity realistic proportional sprites
    sp_man = Image.open("hospital_neural_engine/sprite_man_prop.png").convert("RGBA")
    sp_doc_walk = Image.open("hospital_neural_engine/sprite_doc_walk_prop.png").convert("RGBA")
    sp_doc_treat1 = Image.open("hospital_neural_engine/sprite_doc_treat1_prop.png").convert("RGBA")
    sp_doc_treat2 = Image.open("hospital_neural_engine/sprite_doc_treat2_prop.png").convert("RGBA")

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
    # Walking administrator standing in cell (2, 1): x_paste=171, y_paste=465
    f1.alpha_composite(sp_man, (171, 465))
    f1_rgb = f1.convert("RGB")
    f1_rgb.save(f"{out_dir}/step_001_MoveRight_frame.png")
    print("Step 1 saved.")

    # -------------------------------------------------------------
    # STEP 2: MoveUp (2, 1) -> (2, 2)
    # -------------------------------------------------------------
    f2 = clean_canvas.copy()
    # Doctor stands naturally in open walkway aisle at x=236, beside wheelchair (ends at 225)
    f2.alpha_composite(sp_doc_walk, (236, 335))
    f2_rgb = f2.convert("RGB")
    f2_rgb.save(f"{out_dir}/step_002_MoveUp_frame.png")
    print("Step 2 saved.")

    # -------------------------------------------------------------
    # STEP 3: TreatPatient(patient_1) at (2, 2)
    # -------------------------------------------------------------
    f3 = clean_canvas.copy()
    # Doctor leans forward attentively towards wheelchair in open aisle
    f3.alpha_composite(sp_doc_treat1, (232, 332))
    # HUD updates: Patients Treated: 1/4, Score: 1/8
    f3.paste(hud_1, (0, 0))
    f3_rgb = f3.convert("RGB")
    f3_rgb.save(f"{out_dir}/step_003_TreatPatient(patient_1)_frame.png")
    print("Step 3 saved.")

    # -------------------------------------------------------------
    # STEP 4: MoveRight (2, 2) -> (3, 2)
    # -------------------------------------------------------------
    f4 = clean_canvas.copy()
    # Doctor in open walkway aisle at x=248, beside pediatric bed (starts at 283)
    f4.alpha_composite(sp_doc_walk, (248, 335))
    # HUD stays: Patients Treated: 1/4, Score: 1/8
    f4.paste(hud_1, (0, 0))
    f4_rgb = f4.convert("RGB")
    f4_rgb.save(f"{out_dir}/step_004_MoveRight_frame.png")
    print("Step 4 saved.")

    # -------------------------------------------------------------
    # STEP 5: TreatPatient(patient_2) at (3, 2)
    # -------------------------------------------------------------
    f5 = clean_canvas.copy()
    # Doctor leans forward attentively beside pediatric bed in open aisle
    f5.alpha_composite(sp_doc_treat2, (246, 332))
    # HUD updates: Patients Treated: 2/4, Score: 2/8
    f5.paste(hud_2, (0, 0))
    f5_rgb = f5.convert("RGB")
    f5_rgb.save(f"{out_dir}/step_005_TreatPatient(patient_2)_frame.png")
    print("Step 5 saved.")

    # -------------------------------------------------------------
    # Generate 3-Panel Diagnostics & Prompts
    # -------------------------------------------------------------
    prompts = [
        ("step_001_MoveRight", "In Picture 1, move the healthcare worker character right from grid coordinates (1, 1) to grid coordinates (2, 1). Position the character standing naturally on the corridor floor with realistic contact shadows. Render natural walking posture and realistic perspective depth. Keep the entire board, all other characters, hospital beds, equipment, background, and HUD in Picture 1 completely intact and unchanged. Only make the requested character movement."),
        ("step_002_MoveUp", "In Picture 1, move the healthcare worker character up from grid coordinates (2, 1) to grid coordinates (2, 2). Crucial: The character must stand naturally in the open corridor walkway beside the hospital bed; do NOT clip or paste the character over the bed frame or patient. Render natural walking posture and realistic perspective depth. Keep the entire board, all other characters, hospital beds, equipment, background, and HUD in Picture 1 completely intact and unchanged. Only make the requested character movement."),
        ("step_003_TreatPatient(patient_1)", "In Picture 1, at grid coordinates (2, 2), the healthcare professional attends to patient_1 resting in the wheelchair. Position the character standing naturally in the open corridor walkway beside the wheelchair, leaning forward attentively to check the bedside vitals monitor and adjust the medical apparatus. Do not overlap or clip the character onto the wheelchair or patient. Cast realistic soft contact shadows on the floor. Update HUD counter to Patients Treated: 1/4 and Score: 1/8. Keep the rest of the ward intact."),
        ("step_004_MoveRight", "In Picture 1, move the healthcare worker character right from grid coordinates (2, 2) to grid coordinates (3, 2). Crucial: The character must stand naturally in the open corridor walkway beside the pediatric bed; do NOT clip or paste the character over the bed frame or patient. Patient 1 in wheelchair at (2, 2) remains resting peacefully. Render natural walking posture and realistic perspective depth. Keep HUD and all other ward elements intact."),
        ("step_005_TreatPatient(patient_2)", "In Picture 1, at grid coordinates (3, 2), the healthcare professional attends to patient_2 resting in the pediatric hospital bed. Position the character standing naturally in the open corridor walkway beside the bed, leaning forward attentively to check the bedside vitals monitor and adjust the medical apparatus. Do not overlap or clip the character onto the bed or patient. Update HUD counter to Patients Treated: 2/4 and Score: 2/8. Keep the rest of the ward intact.")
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
    generate_sequence()
