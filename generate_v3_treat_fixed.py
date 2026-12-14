import os
import numpy as np
from PIL import Image

def generate_v3_samples():
    out_dir = "hospital_neural_engine/realistic_qwen_samples_v3"
    os.makedirs(out_dir, exist_ok=True)

    base_dir = "hospital_neural_engine/realistic_qwen_samples_base"
    f0 = Image.open(f"{base_dir}/frame_000_initial.png").convert("RGB")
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

    # Load solid, fully opaque doctor sprites (no ghosting, no transparency)
    sp_w_raw = Image.open("hospital_neural_engine/perfect_doc_walk.png")
    sp_d3_raw = Image.open("hospital_neural_engine/solid_doc3.png")
    sp_d5_raw = Image.open("hospital_neural_engine/solid_doc5.png")

    # Harmonized height = 135 px across all steps:
    # Walk: 56x135 px (walking doctor in white lab coat with stethoscope)
    # Treat 1: 52x135 px (attending doctor leaning towards wheelchair patient)
    # Treat 2: 45x135 px (attending doctor standing at bedside of pediatric bed)
    sp_walk = sp_w_raw.resize((56, 135), Image.Resampling.LANCZOS)
    sp_treat1 = sp_d3_raw.resize((52, 135), Image.Resampling.LANCZOS)
    sp_treat2 = sp_d5_raw.resize((45, 135), Image.Resampling.LANCZOS)

    # -------------------------------------------------------------
    # FRAME 0: Initial state
    # -------------------------------------------------------------
    frame0 = f0.copy()
    frame0.save(f"{out_dir}/frame_000_initial.png")
    print("Frame 0 saved.")

    # -------------------------------------------------------------
    # STEP 1: MoveRight (1, 1) -> (2, 1)
    # -------------------------------------------------------------
    # Walking doctor in white lab coat in Cell (2, 1)
    # Cell (2, 1): x in [128, 256], y in [465, 592]
    # x_paste = 170 (range: 170 to 226), y_paste = 465 (completely in Row 1)
    f1 = clean_canvas.copy().convert("RGBA")
    f1.alpha_composite(sp_walk, (170, 465))
    f1_rgb = f1.convert("RGB")
    f1_rgb.save(f"{out_dir}/step_001_MoveRight_frame.png")
    print("Step 1 saved.")

    # -------------------------------------------------------------
    # STEP 2: MoveUp (2, 1) -> (2, 2)
    # -------------------------------------------------------------
    # Doctor arrives in aisle beside wheelchair in Cell (2, 2) in walking/arriving pose
    # Cell (2, 2): x in [128, 256], y in [337, 465]
    # Wheelchair ends at x = 215. Doctor stands at x_paste = 218 (range: 218 to 274)
    # Feet at y = 455 -> y_paste = 320
    f2 = clean_canvas.copy().convert("RGBA")
    f2.alpha_composite(sp_walk, (218, 320))
    f2_rgb = f2.convert("RGB")
    f2_rgb.save(f"{out_dir}/step_002_MoveUp_frame.png")
    print("Step 2 saved.")

    # -------------------------------------------------------------
    # STEP 3: TreatPatient(patient_1) at (2, 2)
    # -------------------------------------------------------------
    # Solid, 3D attending caregiving interaction with wheelchair patient
    # Doctor leans forward attentively towards wheelchair patient to check vitals
    # Fully opaque (solid, no ghosting), natural floor shadow, 0 px wheelchair overlap
    # x_paste = 216 (range: 216 to 268), y_paste = 320
    f3 = clean_canvas.copy().convert("RGBA")
    f3.alpha_composite(sp_treat1, (216, 320))
    f3_rgb = f3.convert("RGB")
    # HUD updates: Patients Treated: 1/4, Score: 1/8
    f3_rgb.paste(hud_1, (0, 0))
    f3_rgb.save(f"{out_dir}/step_003_TreatPatient(patient_1)_frame.png")
    print("Step 3 saved.")

    # -------------------------------------------------------------
    # STEP 4: MoveRight (2, 2) -> (3, 2)
    # -------------------------------------------------------------
    # Doctor moves across room divider into bedside aisle of Cell (3, 2)
    # Cell (2, 2) cleanly returns to resting wheelchair patient
    # Cell (3, 2): x in [256, 384], y in [337, 465]
    # x_paste = 258 (range: 258 to 314), y_paste = 320
    f4 = clean_canvas.copy().convert("RGBA")
    f4.alpha_composite(sp_walk, (258, 320))
    f4_rgb = f4.convert("RGB")
    f4_rgb.paste(hud_1, (0, 0))
    f4_rgb.save(f"{out_dir}/step_004_MoveRight_frame.png")
    print("Step 4 saved.")

    # -------------------------------------------------------------
    # STEP 5: TreatPatient(patient_2) at (3, 2)
    # -------------------------------------------------------------
    # Solid, authentic 3D bedside caregiving interaction at pediatric bed
    # Doctor stands at the bedside leaning towards the pediatric bed, attending patient
    # Fully opaque (solid, no ghosting, NOT flipped), natural floor shadow, 0 px head overlap
    # x_paste = 250 (range: 250 to 295), y_paste = 320
    f5 = clean_canvas.copy().convert("RGBA")
    f5.alpha_composite(sp_treat2, (250, 320))
    f5_rgb = f5.convert("RGB")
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
         "In Picture 1, at grid coordinates (2, 2), the healthcare professional in the white lab coat attends to patient_1 in the wheelchair, actively leaning forward to examine vitals and administer medical care. The doctor is fully solid and opaque, with natural clothing shading, stethoscope, authentic floor contact shadows, and zero clipping onto the wheelchair. Update HUD Patients Treated: 1/4, Score: 1/8. Keep all other rooms completely unchanged."),
        ("step_004_MoveRight", 4, "MoveRight",
         "In Picture 1, move the healthcare professional character right from grid coordinates (2, 2) into grid coordinates (3, 2). Crucial: Cleanly restore Cell (2, 2) so only the resting patient in the wheelchair remains. The doctor in the white lab coat moves across into Cell (3, 2), standing in the bedside aisle beside the pediatric bed without overlapping the patient. Keep all other rooms unchanged."),
        ("step_005_TreatPatient(patient_2)", 5, "TreatPatient(patient_2)",
         "In Picture 1, at grid coordinates (3, 2), the healthcare professional in the white lab coat attends to patient_2 resting in the pediatric bed, standing at the bedside and attentively administering care. The doctor is fully solid and opaque, with authentic 3D lighting, stethoscope, hospital perspective, and zero occlusion of the patient's head or face. Update HUD Patients Treated: 2/4, Score: 2/8. Keep all other rooms completely unchanged.")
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
    generate_v3_samples()

