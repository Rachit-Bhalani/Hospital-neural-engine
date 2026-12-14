import numpy as np
from PIL import Image

def prepare_sprites():
    # 1. Base Walking Doctor in Blue Suit (from base Step 1)
    f0 = Image.open("hospital_neural_engine/realistic_qwen_samples_base/frame_000_initial.png")
    f1 = Image.open("hospital_neural_engine/realistic_qwen_samples_base/step_001_MoveRight_frame.png")

    # Crop the walking man in blue suit with complete head to feet:
    c0 = np.array(f0.crop((440, 420, 500, 580))).astype(float)
    c1 = np.array(f1.crop((440, 420, 500, 580))).astype(float)
    diff = np.abs(c1 - c0).mean(axis=2)
    alpha = np.clip((diff - 8.0) / 16.0, 0.0, 1.0)

    # Full resolution walking doctor in blue suit:
    sp_walk_full = np.zeros((160, 60, 4), dtype=np.uint8)
    sp_walk_full[:, :, :3] = c1.astype(np.uint8)
    sp_walk_full[:, :, 3] = (alpha * 255).astype(np.uint8)
    img_walk = Image.fromarray(sp_walk_full)

    # Scale to natural proportional height = 125 px (aspect ratio preserved)
    scale = 125.0 / 160.0
    w_walk = int(round(60 * scale))  # 47 px
    h_walk = 125
    sp_walk = img_walk.resize((w_walk, h_walk), Image.Resampling.LANCZOS)
    sp_walk.save("hospital_neural_engine/sprite_doctor_blue_walk.png")
    print(f"Walking doctor in blue suit: {sp_walk.size}")

    # 2. Treating Doctor 1 in Blue Suit (for Wheelchair Patient)
    f3 = Image.open("hospital_neural_engine/realistic_qwen_samples_base/step_003_TreatPatient(patient_1)_frame.png")
    # Complete crop with full head and shoulders (y in [240, 440], x in [225, 290])
    c0_3 = np.array(f0.crop((225, 240, 290, 440))).astype(float)
    c3 = np.array(f3.crop((225, 240, 290, 440))).astype(float)
    diff3 = np.abs(c3 - c0_3).mean(axis=2)
    alpha3 = np.clip((diff3 - 8.0) / 16.0, 0.0, 1.0)

    # Harmonize clothing to navy blue suit
    arr3 = c3.copy()
    rgb3 = arr3[:, :, :3]
    max_c = np.maximum(np.maximum(rgb3[:, :, 0], rgb3[:, :, 1]), rgb3[:, :, 2])
    min_c = np.minimum(np.minimum(rgb3[:, :, 0], rgb3[:, :, 1]), rgb3[:, :, 2])
    diff_c = max_c - min_c
    skin_mask = (rgb3[:, :, 0] - rgb3[:, :, 2] > 25)
    coat_mask = (diff_c < 30) & (max_c > 65) & (max_c < 195) & (~skin_mask) & (alpha3 > 0.3)

    brightness = max_c / 185.0
    arr3[coat_mask, 0] = brightness[coat_mask] * 62.0
    arr3[coat_mask, 1] = brightness[coat_mask] * 105.0
    arr3[coat_mask, 2] = brightness[coat_mask] * 142.0

    sp_treat1_full = np.zeros((200, 65, 4), dtype=np.uint8)
    sp_treat1_full[:, :, :3] = arr3.astype(np.uint8)
    sp_treat1_full[:, :, 3] = (alpha3 * 255).astype(np.uint8)
    img_treat1 = Image.fromarray(sp_treat1_full)

    # Scale to matching height = 125 px
    scale3 = 125.0 / 200.0
    w_treat1 = int(round(65 * scale3))  # 41 px
    h_treat1 = 125
    sp_treat1 = img_treat1.resize((w_treat1, h_treat1), Image.Resampling.LANCZOS)
    sp_treat1.save("hospital_neural_engine/sprite_doctor_blue_treat1.png")
    print(f"Treating doctor 1 in blue suit: {sp_treat1.size}")

    # 3. Treating Doctor 2 in Blue Suit (for Pediatric Bed Patient)
    f5 = Image.open("hospital_neural_engine/realistic_qwen_samples_base/step_005_TreatPatient(patient_2)_frame.png")
    # Complete crop with full head and shoulders (y in [240, 440], x in [230, 295])
    c0_5 = np.array(f0.crop((230, 240, 295, 440))).astype(float)
    c5 = np.array(f5.crop((230, 240, 295, 440))).astype(float)
    diff5 = np.abs(c5 - c0_5).mean(axis=2)
    alpha5 = np.clip((diff5 - 8.0) / 16.0, 0.0, 1.0)

    # Harmonize clothing to navy blue suit
    arr5 = c5.copy()
    rgb5 = arr5[:, :, :3]
    max_c5 = np.maximum(np.maximum(rgb5[:, :, 0], rgb5[:, :, 1]), rgb5[:, :, 2])
    min_c5 = np.minimum(np.minimum(rgb5[:, :, 0], rgb5[:, :, 1]), rgb5[:, :, 2])
    diff_c5 = max_c5 - min_c5
    skin_mask5 = (rgb5[:, :, 0] - rgb5[:, :, 2] > 25)
    coat_mask5 = (diff_c5 < 30) & (max_c5 > 65) & (max_c5 < 195) & (~skin_mask5) & (alpha5 > 0.3)

    brightness5 = max_c5 / 185.0
    arr5[coat_mask5, 0] = brightness5[coat_mask5] * 62.0
    arr5[coat_mask5, 1] = brightness5[coat_mask5] * 105.0
    arr5[coat_mask5, 2] = brightness5[coat_mask5] * 142.0

    sp_treat2_full = np.zeros((200, 65, 4), dtype=np.uint8)
    sp_treat2_full[:, :, :3] = arr5.astype(np.uint8)
    sp_treat2_full[:, :, 3] = (alpha5 * 255).astype(np.uint8)
    img_treat2 = Image.fromarray(sp_treat2_full)

    # Scale to matching height = 125 px
    scale5 = 125.0 / 200.0
    w_treat2 = int(round(65 * scale5))  # 41 px
    h_treat2 = 125
    sp_treat2 = img_treat2.resize((w_treat2, h_treat2), Image.Resampling.LANCZOS)
    sp_treat2.save("hospital_neural_engine/sprite_doctor_blue_treat2.png")
    print(f"Treating doctor 2 in blue suit: {sp_treat2.size}")

if __name__ == "__main__":
    prepare_sprites()

