import os
import sys
import numpy as np
from PIL import Image

def analyze_image(init_path, out_path, test_name):
    print(f"\n=================== ANALYZING {test_name} ===================")
    if not os.path.exists(out_path):
        print(f"Error: {out_path} not found!")
        return

    f0 = Image.open(init_path).convert("RGB")
    f_out = Image.open(out_path).convert("RGB")
    if f_out.size != f0.size:
        print(f"Note: Output size is {f_out.size}, resizing to {f0.size}")
        f_out = f_out.resize(f0.size, Image.Resampling.LANCZOS)

    a0 = np.array(f0).astype(float)
    a_out = np.array(f_out).astype(float)

    diff = np.abs(a_out - a0).mean(axis=2)

    # 1. Check for residual red box pixels (R > 200, G < 50, B < 50)
    red_mask = (a_out[:, :, 0] > 180) & (a_out[:, :, 1] < 70) & (a_out[:, :, 2] < 70)
    red_count = np.sum(red_mask)
    print(f"Residual bright red pixels: {red_count}")

    # 2. Check changes in Cell (1, 1): x in [0, 128], y in [465, 592]
    c11_diff = diff[465:592, 0:128]
    print(f"Cell (1, 1) [Start Cell] mean diff: {c11_diff.mean():.2f}, max: {c11_diff.max():.2f}")

    # 3. Check changes in Cell (2, 1): x in [128, 256], y in [465, 592]
    c21_diff = diff[465:592, 128:256]
    print(f"Cell (2, 1) [Target Cell] mean diff: {c21_diff.mean():.2f}, max: {c21_diff.max():.2f}")

    # 4. Check changes in Cell (4, 1): x in [384, 512], y in [465, 592]
    c41_diff = diff[465:592, 384:512]
    print(f"Cell (4, 1) [Old Col 4 bug] mean diff: {c41_diff.mean():.2f}, max: {c41_diff.max():.2f}")

    # 5. Check background stability (untouched rows/cells)
    bg_mask = np.ones_like(diff, dtype=bool)
    bg_mask[440:592, 0:280] = False # exclude transition region
    bg_diff = diff[bg_mask]
    print(f"Background untouched region mean diff: {bg_diff.mean():.2f}, max: {bg_diff.max():.2f}")

    # 6. Find where the character actually landed
    ys, xs = np.where(diff > 25)
    if len(ys) > 0:
        print(f"Overall major change bbox: x=[{xs.min()}, {xs.max()}], y=[{ys.min()}, {ys.max()}]")

    # Generate 3-panel visual
    h, w = f0.size[1], f0.size[0]
    diff_vis = np.clip(diff * 4.0, 0, 255).astype(np.uint8)
    diff_rgb = np.stack([diff_vis, diff_vis, diff_vis], axis=2)

    panel = Image.new("RGB", (w * 3 + 20, h), (30, 30, 30))
    panel.paste(f0, (0, 0))
    panel.paste(f_out, (w + 10, 0))
    panel.paste(Image.fromarray(diff_rgb), (w * 2 + 20, 0))

    panel_path = out_path.replace(".png", "_panel.png")
    panel.save(panel_path)
    print(f"Saved diagnostic panel: {panel_path}")

if __name__ == "__main__":
    init = "hospital_neural_engine/realistic_qwen_samples_base/frame_000_initial.png"
    if len(sys.argv) > 1:
        out = sys.argv[1]
        name = os.path.basename(out)
        analyze_image(init, out, name)
    else:
        for t in ["output_test1_redbox.png", "output_test2_landmark.png"]:
            p = os.path.join("hospital_neural_engine/test_base_pos_output", t)
            analyze_image(init, p, t)
