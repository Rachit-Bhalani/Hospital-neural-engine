# Open-Source 10-Step Hospital Rollout — Time & GPU Profiling Report

## 1. Hardware & Cluster Environment

- **Cluster**: IIT Delhi Pragya HPC (`pragya.iitd.ac.in`)
- **Compute Node**: `amilan012`
- **PBS Job ID**: `203020.pragya` (Project: `neuro.symbolic.spons`)
- **Number of GPUs Used**: **2**
- **GPU Model**: **2x NVIDIA A100-SXM4-80GB (79 GB each)**
- **GPU 0**: `NVIDIA A100-SXM4-80GB` (79.2 GB VRAM) — Assigned: Qwen3.8-27B (27B VLM) (Peak Allocated: `52.58 GB`)
- **GPU 1**: `NVIDIA A100-SXM4-80GB` (79.2 GB VRAM) — Assigned: Qwen/Qwen-Image-Edit-2511 (20B MMDiT + Qwen2.5-VL-7B) (Peak Allocated: `58.21 GB`)
- **Precision**: `torch.bfloat16` | **Resolution**: `1024x1088` | **Denoising Steps**: `30` | **True CFG**: `4.0`
- **PyTorch / CUDA**: PyTorch `2.7.1+cu126` (CUDA `12.6`)

## 2. One-Time Model Initialization Times

| Model | Role | Device | Load Time (s) |
| :--- | :--- | :--- | ---: |
| `Qwen3.8-27B` (27B VLM) | Symbolic Spec Parser (YAML/RDDL/JSONL) & Visual Planner | `cuda:0` | 55.99 |
| `Qwen/Qwen-Image-Edit-2511` (20B MMDiT + Qwen2.5-VL-7B) | Initial T2I (`QwenImagePipeline`) + Action Edits (`QwenImageEditPlusPipeline`) | `cuda:1` | 90.98 |
| **Total Model Load Overhead** | Both models resident simultaneously (zero reload overhead) | 2× A100 | **146.97** |

## 3. Per-Step Time Profiling Table

| Step | Action | Grid Transition | State ID | HUD Score | VLM Plan Time (s) | Image Gen/Edit Time (s) | Total Step Time (s) | Output File |
| :---: | :--- | :---: | :---: | :---: | ---: | ---: | ---: | :--- |
| Turn 0 (Init) | `INITIAL_STATE` | `(1,1)` | `0` | `0/8` | 57.60 | 44.51 | **102.11** | `step_000_initial.png` |
| Step 01 | `MoveRight` | `(1,1) -> (2,1)` | `0 -> 2` | `0/8` | 25.80 | 65.65 | **91.46** | `step_001_MoveRight.png` |
| Step 02 | `MoveUp` | `(2,1) -> (2,2)` | `2 -> 4` | `0/8` | 18.79 | 65.65 | **84.44** | `step_002_MoveUp.png` |
| Step 03 | `TreatPatient` | `(2,2) -> (2,2)` | `4 -> 9` | `1/8` | 18.66 | 65.44 | **84.10** | `step_003_TreatPatient.png` |
| Step 04 | `MoveRight` | `(2,2) -> (3,2)` | `9 -> 15` | `1/8` | 20.46 | 65.69 | **86.15** | `step_004_MoveRight.png` |
| Step 05 | `TreatPatient` | `(3,2) -> (3,2)` | `15 -> 30` | `2/8` | 20.00 | 65.44 | **85.44** | `step_005_TreatPatient.png` |
| Step 06 | `MoveUp` | `(3,2) -> (3,3)` | `30 -> 99` | `3/8` | 21.08 | 65.67 | **86.75** | `step_006_MoveUp.png` |
| Step 07 | `MoveLeft` | `(3,3) -> (2,3)` | `99 -> 112` | `4/8` | 20.05 | 65.45 | **85.50** | `step_007_MoveLeft.png` |
| Step 08 | `MoveRight` | `(2,3) -> (3,3)` | `112 -> 161` | `4/8` | 19.33 | 65.65 | **84.98** | `step_008_MoveRight.png` |
| Step 09 | `MoveRight` | `(3,3) -> (4,3)` | `161 -> 247` | `4/8` | 20.23 | 65.53 | **85.76** | `step_009_MoveRight.png` |
| Step 10 | `MoveUp` | `(4,3) -> (4,4)` | `247 -> 534` | `5/8` | 20.02 | 65.73 | **85.75** | `step_010_MoveUp.png` |

## 4. Aggregate Timing Summary

| Metric | Value |
| :--- | ---: |
| Total Frames Generated (Turn 0 + 10 Actions) | 11 frames |
| Turn 0 Initial State Time (VLM + Pure T2I) | 102.11 s (57.60 s VLM + 44.51 s T2I) |
| Average Action Step Time (Steps 1–10) | **86.03 s/step** (20.44 s VLM + 65.59 s Edit) |
| Effective Action Rollout Throughput | 0.0116 FPS (0.70 steps/min) |
| Total Inference Time (All 11 Frames) | 962.44 s (16.04 min) |
| Total VLM Reasoning Time (`Qwen3.8-27B`) | 262.02 s |
| Total Image Diffusion Time (`Qwen-Image-Edit-2511`) | 700.41 s |
| End-to-End Job Wall Time (incl. Model Loads + Montage) | **1141.13 s (19.02 min)** |
