# Realistic Full-Hospital 10-Step Open-Source Rollout — Time & GPU Profiling Report

## 1. Hardware & Cluster Environment

- **Cluster**: IIT Delhi Pragya HPC (`pragya.iitd.ac.in`)
- **Compute Node**: `amilan030`
- **PBS Job ID**: `203432.pragya` (Project: `neuro.symbolic.spons`)
- **Number of GPUs Used**: **2**
- **GPU Model**: **2x NVIDIA A100-SXM4-80GB (79 GB each)**
- **GPU 0**: `NVIDIA A100-SXM4-80GB` (79.2 GB VRAM) — Assigned: Qwen3.8-27B (27B VLM) (Peak Allocated: `53.01 GB`)
- **GPU 1**: `NVIDIA A100-SXM4-80GB` (79.2 GB VRAM) — Assigned: Qwen/Qwen-Image-Edit-2511 (20B MMDiT + Qwen2.5-VL-7B) (Peak Allocated: `58.21 GB`)
- **Precision**: `torch.bfloat16` | **Resolution**: `1024x1088` | **Denoising Steps**: `30` | **True CFG**: `4.0`
- **PyTorch / CUDA**: PyTorch `2.7.1+cu126` (CUDA `12.6`)

## 2. One-Time Model Initialization Times

| Model | Role | Device | Load Time (s) |
| :--- | :--- | :--- | ---: |
| `Qwen3.8-27B` (27B VLM) | Full YAML/RDDL/JSONL Context Planner & VLM Verifier | `cuda:0` | 58.92 |
| `Qwen/Qwen-Image-Edit-2511` (20B MMDiT + Qwen2.5-VL-7B) | Realistic Full-Hospital Rendering & Spatial-Guide Editing | `cuda:1` | 92.18 |
| **Total Model Load Overhead** | Both models resident simultaneously | 2× A100 | **151.10** |

## 3. Per-Step Time & Spatial Accuracy Profiling Table

| Step | Action | Grid Transition | State ID | HUD Score | Attempts | Target Cell #1? | VLM Plan (s) | Diffusion (s) | Verify (s) | Total Step (s) | Output File |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | :--- |
| Turn 0 (Init) | `INITIAL_STATE` | `(1,1)` | `0` | `0/8` | 3 | N/A | 65.73 | 320.26 | 48.46 | **434.45** | `step_000_initial.png` |
| Step 01 | `MoveRight` | `(1,1) -> (2,1)` | `0 -> 2` | `0/8` | 1 | YES | 23.91 | 105.43 | 7.29 | **136.63** | `step_001_MoveRight.png` |
| Step 02 | `MoveUp` | `(2,1) -> (2,2)` | `2 -> 4` | `0/8` | 2 | YES | 23.42 | 485.29 | 35.03 | **543.74** | `step_002_MoveUp.png` |
| Step 03 | `TreatPatient` | `(2,2) -> (2,2)` | `4 -> 9` | `1/8` | 1 | YES | 25.25 | 105.53 | 7.29 | **138.07** | `step_003_TreatPatient.png` |
| Step 04 | `MoveRight` | `(2,2) -> (3,2)` | `9 -> 15` | `1/8` | 2 | YES | 22.67 | 276.04 | 22.01 | **320.72** | `step_004_MoveRight.png` |
| Step 05 | `TreatPatient` | `(3,2) -> (3,2)` | `15 -> 30` | `2/8` | 2 | YES | 25.04 | 379.44 | 28.60 | **433.08** | `step_005_TreatPatient.png` |
| Step 06 | `MoveUp` | `(3,2) -> (3,3)` | `30 -> 99` | `3/8` | 2 | YES | 23.01 | 275.57 | 21.72 | **320.30** | `step_006_MoveUp.png` |
| Step 07 | `MoveLeft` | `(3,3) -> (2,3)` | `99 -> 112` | `4/8` | 1 | YES | 24.65 | 210.96 | 13.30 | **248.91** | `step_007_MoveLeft.png` |
| Step 08 | `MoveRight` | `(2,3) -> (3,3)` | `112 -> 161` | `4/8` | 2 | YES | 23.92 | 211.44 | 14.47 | **249.84** | `step_008_MoveRight.png` |
| Step 09 | `MoveRight` | `(3,3) -> (4,3)` | `161 -> 247` | `4/8` | 1 | YES | 21.36 | 104.67 | 7.24 | **133.26** | `step_009_MoveRight.png` |
| Step 10 | `MoveUp` | `(4,3) -> (4,4)` | `247 -> 534` | `5/8` | 1 | YES | 23.77 | 105.63 | 7.23 | **136.63** | `step_010_MoveUp.png` |

## 4. Aggregate Timing Summary

| Metric | Value |
| :--- | ---: |
| Total Frames Generated (Turn 0 + 10 Actions) | 11 frames |
| Turn 0 Initial State Time (VLM + Blueprint Render) | 434.45 s (65.73 s VLM + 320.26 s Diff) |
| Average Action Step Time (Steps 1–10) | **266.12 s/step** (23.70 s VLM + 226.00 s Diff) |
| Effective Action Throughput | 0.0038 FPS (0.23 steps/min) |
| Total Inference Time (All 11 Frames) | 3095.63 s (51.59 min) |
| Total VLM Reasoning Time (`Qwen3.8-27B`) | 302.73 s |
| Total Image Diffusion Time (`Qwen-Image-Edit-2511`) | 2580.26 s |
| Total Verification Time | 212.64 s |
| End-to-End Job Wall Time (incl. Model Loads + Montage) | **3246.73 s (54.11 min)** |
