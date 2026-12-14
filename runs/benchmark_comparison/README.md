# Benchmark Comparison: Original DIAMOND Rich U-Net vs. Scaled U-Net (241.9M)

This folder contains side-by-side diagnostic comparison panels comparing:
1. **Ground Truth**: Exact simulation target state.
2. **Original Model**: Baseline DIAMOND Rich U-Net (~67.9M parameters, channels `[64, 128, 256, 512]`).
3. **Scaled U-Net**: Scaled-250M World Model (241.9M parameters, channels `[128, 256, 512, 1024]`).

## Summary of Findings
- **Denoising Quality**: Scaled U-Net achieves **0.9824 Mean SSIM** vs **0.8408 Mean SSIM** for the baseline (+16.8% improvement).
- **Perceptual Error**: LPIPS dropped from **0.0044** down to **0.0016** (-63.6% perceptual distortion).
- **Visual Artifacts**:
  - The Original U-Net leaves blurry duplicate trails (ghosting) behind moving character sprites and smudges numbers on the HUD.
  - The Scaled U-Net cleanly detaches dynamic character movements from static tile geometry, preserving pristine sprite contours and crisp HUD counters.

## Deliverables
- `frame_000.png` through `frame_022.png`: 23 individual 3-image side-by-side panels.
- `comparison_timelapse.gif`: Animated sequence cycling through all benchmark panels.
- `comparison_summary.json`: Per-frame numerical scores and action records.
