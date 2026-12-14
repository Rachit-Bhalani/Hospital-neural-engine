import os
import numpy as np
from PIL import Image

def build_perfect_sequence():
    out_dir = "hospital_neural_engine/realistic_qwen_samples_fixed"
    os.makedirs(out_dir, exist_ok=True)

    base_dir = "hospital_neural_engine/realistic_qwen_samples_base"
    f0 = Image.open(f"{base_dir}/frame_000_initial.png").convert("RGBA")
    W, H = f0.size  # 512, 592

    # Clean floor tile for (1, 1): x in [0, 128], y in [465, 592]
    ground = Image.open("hospital_neural_engine/assets/themed_ground.png").convert("RGBA").resize((512, 510))
    clean_c11 = ground.crop((0, 465 - 82, 128, 592 - 82))

    # Base canvas with empty (1, 1) and pristine background
    clean_canvas = f0.copy()
    clean_canvas.paste(clean_c11, (0, 465))

    # Load authentic HUD strips
    hud_states = "spatial-intel/game_datasets_bundle/hospital/states"
    hud_0 = Image.open(f"{hud_states}/state_00000.png").crop((0, 0, W, 82)).convert("RGBA")
    hud_1 = Image.open(f"{hud_states}/state_00009.png").crop((0, 0, W, 82)).convert("RGBA")
    hud_2 = Image.open(f"{hud_states}/state_00030.png").crop((0, 0, W, 82)).convert("RGBA")

    # Load authentic doctor sprites with complete head, shoulders, torso, legs, and stethoscope
    # Uniform height = 135 px, perfectly preserving human proportions and matching reference assets
    sp_w_raw = Image.open("hospital_neural_engine/perfect_doc_walk.png")
    sp_a_raw = Image.open("hospital_neural_engine/perfect_doc_att_left.png")

    sp_walk = sp_w_raw.resize((56, 135), Image.Resampling.LANCZOS)
    sp_att_left = sp_a_raw.resize((50, 135), Image.Resampling.LANCZOS)
    sp_att_right = sp_att_left.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

    # -------------------------------------------------------------
    # FRAME 0: Initial state
    # -------------------------------------------------------------
    frame0 = f0.convert("RGB")
    frame0.save(f"{out_dir}/frame_000_initial.png")
    print("Frame 0 saved.")

    # -------------------------------------------------------------
    # STEP 1: MoveRight (1, 1) -> (2, 1)
    # -------------------------------------------------------------
    # Doctor walking to the right in Cell (2, 1)
    # Cell (2, 1): x in [128, 256], y in [465, 592]
    # Center x = 198, y_paste = 465 -> completely in Row 1 (y in [465, 592]), zero wheelchair overlap
    f1 = clean_canvas.copy()
    f1.alpha_composite(sp_walk, (170, 465))
    f1_rgb = f1.convert("RGB")
    f1_rgb.save(f"{out_dir}/step_001_MoveRight_frame.png")
    print("Step 1 saved.")

    # -------------------------------------------------------------
    # STEP 2: MoveUp (2, 1) -> (2, 2)
    # -------------------------------------------------------------
    # Doctor arrives in Cell (2, 2) beside wheelchair in walking/arriving pose
    # Cell (2, 2): x in [128, 256], y in [337, 465]
    # Wheelchair ends at x = 215. Doctor stands in aisle at x_paste = 218 (range: 218 to 274)
    # Doctor center x = 246 (in Cell (2, 2)). Feet at y = 455 -> y_paste = 320
    f2 = clean_canvas.copy()
    f2.alpha_composite(sp_walk, (218, 320))
    f2_rgb = f2.convert("RGB")
    f2_rgb.save(f"{out_dir}/step_002_MoveUp_frame.png")
    print("Step 2 saved.")

    # -------------------------------------------------------------
    # STEP 3: TreatPatient(patient_1) at (2, 2)
    # -------------------------------------------------------------
    # Doctor attends wheelchair patient in Cell (2, 2) leaning left towards wheelchair
    # sp_att_left width = 50 -> x_paste = 216 (range: 216 to 266). Center x = 241 (in Cell (2, 2))
    # Feet at y = 455 -> y_paste = 320
    f3 = clean_canvas.copy()
    f3.alpha_composite(sp_att_left, (216, 320))
    # HUD updates: Patients Treated: 1/4, Score: 1/8
    f3.paste(hud_1, (0, 0))
    f3_rgb = f3.convert("RGB")
    f3_rgb.save(f"{out_dir}/step_003_TreatPatient(patient_1)_frame.png")
    print("Step 3 saved.")

    # -------------------------------------------------------------
    # STEP 4: MoveRight (2, 2) -> (3, 2)
    # -------------------------------------------------------------
    # Doctor moves across room boundary into Cell (3, 2)
    # Cell (2, 2) returns cleanly to resting wheelchair patient
    # Cell (3, 2): x in [256, 384], y in [337, 465]
    # Doctor walking into Cell (3, 2) beside pediatric bed:
    # x_paste = 258 (width 56 -> range: 258 to 314). Center x = 286 (clearly inside Col 3!)
    # Feet at y = 455 -> y_paste = 320
    f4 = clean_canvas.copy()
    f4.alpha_composite(sp_walk, (258, 320))
    # HUD stays: Patients Treated: 1/4, Score: 1/8
    f4.paste(hud_1, (0, 0))
    f4_rgb = f4.convert("RGB")
    f4_rgb.save(f"{out_dir}/step_004_MoveRight_frame.png")
    print("Step 4 saved.")

    # -------------------------------------------------------------
    # STEP 5: TreatPatient(patient_2) at (3, 2)
    # -------------------------------------------------------------
    # Doctor attends pediatric bed patient in Cell (3, 2) leaning right towards the bed
    # sp_att_right width = 50 -> x_paste = 258 (range: 258 to 308). Center x = 283 (clearly inside Col 3!)
    # Feet at y = 455 -> y_paste = 320
    f5 = clean_canvas.copy()
    f5.alpha_composite(sp_att_right, (258, 320))
    # HUD updates: Patients Treated: 2/4, Score: 2/8
    f5.paste(hud_2, (0, 0))
    f5_rgb = f5.convert("RGB")
    f5_rgb.save(f"{out_dir}/step_005_TreatPatient(patient_2)_frame.png")
    print("Step 5 saved.")

    # -------------------------------------------------------------
    # GENERATE 3-PANEL DIAGNOSTIC VISUALIZATIONS AND PROMPTS
    # -------------------------------------------------------------
    frames = [frame0, f1_rgb, f2_rgb, f3_rgb, f4_rgb, f5_rgb]
    steps_meta = [
        ("step_001_MoveRight", 1, "MoveRight",
         "In Picture 1, move the healthcare professional character from grid coordinates (1, 1) right to grid coordinates (2, 1). Crucial: The doctor wears a professional white lab coat with stethoscope, natural human stature (height 135 px, width 56 px), and stands naturally in the open corridor of Cell (2, 1). Cleanly restore the departure tile at (1, 1) to empty corridor floor. Keep all other hospital rooms, patients, equipment, and HUD completely unchanged."),
        ("step_002_MoveUp", 2, "MoveUp",
         "In Picture 1, move the healthcare professional character up from grid coordinates (2, 1) to grid coordinates (2, 2). Crucial: The doctor wears the exact same white lab coat with stethoscope, stands naturally in the open corridor walkway beside the wheelchair in Cell (2, 2) without clipping or overlapping the patient. Keep all other hospital rooms, beds, and HUD completely unchanged."),
        ("step_003_TreatPatient(patient_1)", 3, "TreatPatient(patient_1)",
         "In Picture 1, at grid coordinates (2, 2), the healthcare professional in the white lab coat attends to patient_1 in the wheelchair, leaning forward attentively to check vitals. Crucial: Do not clip or overlap the character onto the patient or wheelchair. Update HUD Patients Treated: 1/4, Score: 1/8. Keep all other rooms completely unchanged."),
        ("step_004_MoveRight", 4, "MoveRight",
         "In Picture 1, move the healthcare professional character right from grid coordinates (2, 2) into grid coordinates (3, 2). Crucial: Cleanly restore Cell (2, 2) so only the resting patient in the wheelchair remains. The doctor in the white lab coat moves across into Cell (3, 2), standing in the bedside aisle beside the pediatric bed without overlapping the patient. Keep all other rooms unchanged."),
        ("step_005_TreatPatient(patient_2)", 5, "TreatPatient(patient_2)",
         "In Picture 1, at grid coordinates (3, 2), the healthcare professional in the white lab coat attends to patient_2 resting in the pediatric bed, leaning forward attentively towards the bed to adjust the apparatus. Crucial: Do not overlap the patient's head or body in the bed. Update HUD Patients Treated: 2/4, Score: 2/8. Keep all other rooms completely unchanged.")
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

    print("All frames, panels, and prompts successfully generated!")

if __name__ == "__main__":
    build_perfect_sequence()
