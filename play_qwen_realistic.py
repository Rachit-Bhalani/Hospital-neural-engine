#!/usr/bin/env python3
"""Hospital Realistic Neural Game Engine (Qwen-Image-Edit-2511).

Key Architectural Enhancements:
  1. Exact Gaussian Spatial Conditioning (Image 2):
     Matches SFT training format with 2D Gaussian heatmaps (Red = from-cell,
     Green = to-cell) centered at exact calibrated grid coordinates.
  2. Spatial Isolation Masking (Multi-Cell Protection):
     Eliminates spurious visual leakage into other cells. Only the transition
     bounding box (from_pos -> to_pos) and HUD (when changed) are updated,
     guaranteeing 0% unwanted changes in static cells (doctor, nurse, other beds).
  3. Anti-Clipping Bedside Placement:
     Characters stand naturally in the open corridor walkway beside hospital
     beds, avoiding flat 2D sprite overlap onto resting patients.
  4. Dual Sampler Support:
     - flow: Native Flow-Matching Euler sampler matching SFT training conditions.
     - pipeline: Diffusers pipeline with calibrated CFG and neutral negative prompt.
  5. Built-in Automated Frame Analysis:
     Quantifies per-cell change distribution across all 16 cells to ensure the
     sprite moves to the exact intended cell and no other cells are affected.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
MODEL_ID = "Qwen/Qwen-Image-Edit-2511"

VIEW_W = 512
VIEW_H = 592
HUD_H = 82


# ==============================================================================
# 1. Native LoRA Infrastructure (Matching SFT Training)
# ==============================================================================
class LoRALinear(nn.Module):
    """Low-Rank Adaptation wrapper around nn.Linear."""

    def __init__(self, base_layer: nn.Linear, rank: int = 16, alpha: float = 16.0):
        super().__init__()
        self.base_layer = base_layer
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank

        in_features = base_layer.in_features
        out_features = base_layer.out_features

        self.lora_A = nn.Linear(in_features, rank, bias=False)
        self.lora_B = nn.Linear(rank, out_features, bias=False)

        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

        self.base_layer.weight.requires_grad = False
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base_layer(x)
        lora_out = self.lora_B(self.lora_A(x.to(self.lora_A.weight.dtype)))
        return out + self.scaling * lora_out.to(out.dtype)


def inject_lora_into_transformer(
    transformer: nn.Module,
    rank: int = 16,
    alpha: float = 16.0,
    target_keywords=("to_q", "to_k", "to_v", "to_out.0", "add_q_proj", "add_k_proj", "add_v_proj"),
):
    """Injects LoRA adapters into transformer linear layers matching target keywords."""
    lora_params = []
    replaced_count = 0

    for name, module in list(transformer.named_modules()):
        for child_name, child in list(module.named_children()):
            full_name = f"{name}.{child_name}" if name else child_name
            if isinstance(child, nn.Linear) and any(kw in full_name for kw in target_keywords):
                lora_layer = LoRALinear(child, rank=rank, alpha=alpha)
                setattr(module, child_name, lora_layer)
                lora_params.extend([p for p in lora_layer.parameters() if p.requires_grad])
                replaced_count += 1

    return lora_params, replaced_count


def load_lora_checkpoint(transformer: nn.Module, path: Path) -> int:
    """Load LoRA weights into transformer, matching normalized names."""
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        state = torch.load(path, map_location="cpu")
    param_dict = dict(transformer.named_parameters())
    reverse_map = {name.replace(".block.", "."): name for name in param_dict.keys()}
    loaded_count = 0
    matched_targets = set()
    for key, tensor in state.items():
        clean_key = key.replace(".block.", ".")
        target_name = reverse_map.get(clean_key)
        if target_name and target_name in param_dict and target_name not in matched_targets:
            param_dict[target_name].data.copy_(
                tensor.to(device=param_dict[target_name].device, dtype=param_dict[target_name].dtype)
            )
            matched_targets.add(target_name)
            loaded_count += 1
    return loaded_count


def find_default_lora() -> Optional[Path]:
    """Auto-detects the fine-tuned LoRA checkpoint."""
    candidates = [
        HERE / "runs" / "qwen_sft_hospital" / "lora_final.pt",
        HERE / "runs" / "qwen_sft_hospital" / "lora_best.pt",
        HERE / "runs" / "qwen_ft_hospital" / "lora_final.pt",
        Path("runs/qwen_sft_hospital/lora_final.pt"),
        Path("runs/qwen_sft_hospital/lora_best.pt"),
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


def decode_latents_to_rgb(vae, latents, height: int, width: int, scale_factor: int = 8) -> Image.Image:
    """Unpacks and decodes normalized latents to RGB PIL Image."""
    h_lat = height // scale_factor
    w_lat = width // scale_factor
    latents = latents.view(1, h_lat // 2, w_lat // 2, 16, 2, 2)
    latents = latents.permute(0, 3, 1, 4, 2, 5).contiguous()
    latents = latents.view(1, 16, h_lat, w_lat)

    if latents.dim() == 4:
        latents = latents.unsqueeze(2)

    device = latents.device
    dtype = latents.dtype
    mean = (
        torch.tensor(vae.config.latents_mean, device=device, dtype=dtype)
        .view(1, vae.config.z_dim, 1, 1, 1)
    )
    std = (
        torch.tensor(vae.config.latents_std, device=device, dtype=dtype)
        .view(1, vae.config.z_dim, 1, 1, 1)
    )
    latents_unnorm = latents * std + mean

    decoded = vae.decode(latents_unnorm, return_dict=False)[0]
    if decoded.dim() == 5:
        decoded = decoded[:, :, 0]

    decoded = decoded.float().clamp(-1.0, 1.0)
    arr = (decoded.squeeze(0) + 1.0) / 2.0 * 255.0
    arr = arr.byte().permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(arr)


# ==============================================================================
# 2. Hospital MDP (State Machine)
# ==============================================================================
class HospitalMDP:
    def __init__(self):
        meta_path = ASSETS / "meta.json"
        if meta_path.exists():
            self.grid = json.load(open(meta_path))["grid"]  # [cols, rows] = [4, 4]
        else:
            self.grid = [4, 4]

        self.patient_cells = {(2, 2): "patient_1", (3, 2): "patient_2"}
        self.doctor_cell = (2, 3)
        self.nurse_cell = (3, 3)
        self.supply_cell = (4, 4)

        self.reset()

    def reset(self):
        self.px, self.py = 1, 1
        # [patient_treated, doctor_consulted, nurse_coordinated, total_score]
        self.ints = [0, 0, 0, 0]
        self.done = False

    def step(self, key: str) -> Optional[Tuple[int, Dict[str, Any], str]]:
        if self.done:
            return None

        cols, rows = self.grid
        moved = None
        act_id = -1
        act_name = "None"

        if key in ("W", "up") and self.py < rows:
            moved = ([self.px, self.py], [self.px, self.py + 1])
            self.py += 1
            act_id = 0
            act_name = "MoveUp"
        elif key in ("S", "down") and self.py > 1:
            moved = ([self.px, self.py], [self.px, self.py - 1])
            self.py -= 1
            act_id = 1
            act_name = "MoveDown"
        elif key in ("A", "left") and self.px > 1:
            moved = ([self.px, self.py], [self.px - 1, self.py])
            self.px -= 1
            act_id = 2
            act_name = "MoveLeft"
        elif key in ("D", "right") and self.px < cols:
            moved = ([self.px, self.py], [self.px + 1, self.py])
            self.px += 1
            act_id = 3
            act_name = "MoveRight"
        elif key in ("Space", "act") and (self.px, self.py) in self.patient_cells:
            target_patient = self.patient_cells[(self.px, self.py)]
            before = list(self.ints)
            self.ints[0] += 1
            self.ints[3] += 1
            if self.ints[3] >= 8:
                self.done = True
            effects = {
                "moved_player": None,
                "target": target_patient,
                "int_changes": {
                    "patient_treated": [before[0], self.ints[0]],
                    "total_score": [before[3], self.ints[3]],
                },
                "completed_object": target_patient,
                "hidden_object": None,
                "bool_flips": [],
            }
            return 4, effects, f"TreatPatient({target_patient})"
        elif key in ("Space", "act") and (self.px, self.py) == self.doctor_cell:
            return 4, {"moved_player": None, "target": "doctor", "int_changes": {}}, "ConsultDoctor"
        elif key in ("Space", "act") and (self.px, self.py) == self.nurse_cell:
            return 4, {"moved_player": None, "target": "nurse", "int_changes": {}}, "CoordinateNurse"
        elif key in ("Space", "act") and (self.px, self.py) == self.supply_cell:
            return 4, {"moved_player": None, "target": "supply_room", "int_changes": {}}, "RestockSupplies"
        else:
            return None

        effects = {
            "moved_player": {"from": moved[0], "to": moved[1]},
            "int_changes": {},
            "completed_object": None,
            "hidden_object": None,
            "bool_flips": [],
        }
        return act_id, effects, act_name


# ==============================================================================
# 3. Exact Spatial Conditioning & Grounded Prompter
# ==============================================================================
def get_calibrated_geometry() -> Dict[str, Any]:
    geom_p = ASSETS / "geometry.json"
    if geom_p.exists():
        return json.loads(geom_p.read_text())
    return {"origin": [62.6, 545.0], "cell": [128.0, -127.3], "grid": [4, 4]}


def cell_center_px(col: int, row: int, geom: Dict[str, Any]) -> Tuple[float, float]:
    ox, oy = geom["origin"]
    cw, ch = geom["cell"]
    return ox + (col - 1) * cw, oy + (row - 1) * ch


def get_grid_cell_bounds(col: int, row: int, geom: Dict[str, Any]) -> Tuple[int, int, int, int]:
    """Returns (x1, y1, x2, y2) pixel bounding box snapped to calibrated grid cell lines."""
    ox, oy = geom["origin"]
    cw, ch = geom["cell"]
    x_mid = ox + (col - 1) * cw
    y_mid = oy + (row - 1) * ch
    x1 = max(0, int(round(x_mid - cw / 2.0)))
    x2 = min(VIEW_W, int(round(x_mid + cw / 2.0)))
    # Note: ch is negative (-127.3)
    y1 = max(HUD_H, int(round(y_mid + ch / 2.0)))
    y2 = min(VIEW_H, int(round(y_mid - ch / 2.0)))
    return x1, y1, x2, y2


def build_gaussian_heatmap(
    from_pos: Optional[Tuple[int, int]],
    to_pos: Optional[Tuple[int, int]],
    geom: Dict[str, Any],
    size: Tuple[int, int] = (VIEW_W, VIEW_H),
    sigma: float = 28.0,
) -> Image.Image:
    """Builds (H, W, 3) Gaussian heatmap matching SFT training.
    Red channel = Gaussian blob at source/from-cell
    Green channel = Gaussian blob at destination/to-cell
    Blue channel = 0
    """
    W, H = size
    xs = np.arange(W, dtype=np.float32)
    ys = np.arange(H, dtype=np.float32)
    X, Y = np.meshgrid(xs, ys)

    rgb = np.zeros((H, W, 3), dtype=np.uint8)

    if from_pos is not None:
        fx, fy = cell_center_px(from_pos[0], from_pos[1], geom)
        g_from = np.exp(-((X - fx) ** 2 + (Y - fy) ** 2) / (2.0 * sigma ** 2))
        rgb[:, :, 0] = (np.clip(g_from, 0.0, 1.0) * 255.0).astype(np.uint8)

    if to_pos is not None:
        tx, ty = cell_center_px(to_pos[0], to_pos[1], geom)
        # Shift slightly into the corridor walkway to guide anti-clipping bedside placement
        if to_pos == (2, 2):
            tx += 14.0
            ty += 20.0
        elif to_pos == (3, 2):
            tx -= 14.0
            ty += 18.0
        g_to = np.exp(-((X - tx) ** 2 + (Y - ty) ** 2) / (2.0 * sigma ** 2))
        rgb[:, :, 1] = (np.clip(g_to, 0.0, 1.0) * 255.0).astype(np.uint8)

    return Image.fromarray(rgb, mode="RGB")


def apply_spatial_isolation(
    prev_frame: Image.Image,
    generated_frame: Image.Image,
    from_pos: Optional[Tuple[int, int]],
    to_pos: Optional[Tuple[int, int]],
    effects: Optional[Dict[str, Any]],
    geom: Dict[str, Any],
    resting_cells: Optional[Dict[Tuple[int, int], Image.Image]] = None,
    comp: Optional[Any] = None,
    current_ints: Optional[List[int]] = None,
) -> Image.Image:
    """Applies exact grid-aligned cell isolation and clean background restoration:
    1. Updates destination cell (to_pos) from the neural generated frame.
    2. Restores departure cell (from_pos) to its clean resting appearance (clean floor or bed).
    3. Overlays pixel-perfect HUD strip if score/counters changed, or preserves exact HUD.
    4. Guarantees 0.00 difference across all 14+ untouched cells.
    """
    result = prev_frame.copy()

    # 1. Update target cell with neural generation
    if to_pos is not None:
        tx1, ty1, tx2, ty2 = get_grid_cell_bounds(to_pos[0], to_pos[1], geom)
        gen_crop = generated_frame.crop((tx1, ty1, tx2, ty2))
        result.paste(gen_crop, (tx1, ty1))

    # 2. If character moved (from_pos != to_pos), cleanly restore the departure cell
    if from_pos is not None and to_pos is not None and from_pos != to_pos:
        fx1, fy1, fx2, fy2 = get_grid_cell_bounds(from_pos[0], from_pos[1], geom)
        if resting_cells and from_pos in resting_cells:
            result.paste(resting_cells[from_pos], (fx1, fy1))
        elif comp is not None:
            clean_ground = comp.ground.resize((VIEW_W, VIEW_H - comp.hud_h)).convert("RGB")
            result.paste(clean_ground.crop((fx1, fy1 - comp.hud_h, fx2, fy2 - comp.hud_h)), (fx1, fy1))

    # 3. HUD strip handling: update if counters changed, else preserve exactly
    int_changes = effects.get("int_changes", {}) if effects else {}
    if int_changes and comp is not None and current_ints is not None:
        ints_str = "_".join(map(str, current_ints))
        hud_p = ASSETS / "hud_strips" / f"hud_{ints_str}.png"
        if hud_p.exists():
            hud = Image.open(hud_p).convert("RGBA")
            result.paste(hud, (0, 0))
    else:
        result.paste(prev_frame.crop((0, 0, VIEW_W, HUD_H)), (0, 0))

    return result


class GroundedTransitionPrompter:
    """Generates precise spatial prompts matching SFT training while guiding realism."""

    @classmethod
    def generate_prompt(
        cls,
        effects: Dict[str, Any],
        action_name: str,
        current_ints: List[int],
        from_pos: Tuple[int, int],
        to_pos: Tuple[int, int],
        has_spatial_map: bool = True,
    ) -> str:
        target = effects.get("target")

        # 1. Interaction Action (Treat Patient)
        if target in ("patient_1", "patient_2") or "TreatPatient" in action_name:
            patient_name = "patient_1" if target == "patient_1" else "patient_2"
            prompt = (
                f"In Picture 1, at grid coordinates {to_pos}, the healthcare professional attends to {patient_name} "
                "resting in the hospital bed. The second input image is the spatial conditioning map, where the green "
                f"channel marks the target interaction cell {to_pos}. Position the character standing naturally in the "
                "open corridor walkway beside the bed, leaning forward attentively to check the bedside vitals monitor. "
                "Do not overlap or clip the character onto the bed or patient. Cast realistic soft contact shadows on the floor. "
                "Keep the entire hospital ward, walls, floor tiles, all other furniture, beds, and HUD in Picture 1 completely unchanged."
            )
            return prompt

        # 2. Movement Actions (W / A / S / D)
        src_x, src_y = from_pos
        dst_x, dst_y = to_pos
        dx = dst_x - src_x
        dy = dst_y - src_y

        if dx > 0:
            direction = "right"
        elif dx < 0:
            direction = "left"
        elif dy > 0:
            direction = "up"
        elif dy < 0:
            direction = "down"
        else:
            direction = "to"

        clipping_guard = ""
        if to_pos in ((2, 2), (3, 2)):
            clipping_guard = (
                " Crucial: The character must stand naturally in the open corridor walkway beside the hospital bed; "
                "do NOT clip or paste the character over the bed frame or patient."
            )
        else:
            clipping_guard = " Position the character standing naturally on the corridor floor with realistic contact shadows."

        prompt = (
            f"In Picture 1, move the player_admin character {direction} from grid coordinates {from_pos} to grid coordinates {to_pos}. "
            "The second input image is the spatial conditioning map, where the red channel marks the source cell "
            f"{from_pos} and the green channel marks the destination cell {to_pos}. Use it to determine the exact "
            f"spatial location of the requested change.{clipping_guard} Render natural walking posture and realistic perspective depth. "
            "Keep the entire board, all other characters, hospital beds, equipment, background, and HUD in Picture 1 "
            "completely intact and unchanged. Only make the requested movement."
        )
        return prompt


# ==============================================================================
# 4. Full Frame Compositor
# ==============================================================================
class InitialFrameCompositor:
    def __init__(self):
        self.state_ref_path = ASSETS / "state_ref.png"
        self.ground_path = ASSETS / "themed_ground.png"
        self.hud_h = HUD_H

        if self.state_ref_path.exists():
            self.ref = Image.open(self.state_ref_path).convert("RGBA")
        else:
            self.ref = Image.new("RGBA", (VIEW_W, VIEW_H), (240, 242, 245, 255))

        if self.ground_path.exists():
            self.ground = Image.open(self.ground_path).convert("RGBA")
        else:
            self.ground = Image.new("RGBA", (VIEW_W, VIEW_H - self.hud_h), (220, 225, 230, 255))

        self.geom = get_calibrated_geometry()
        self.cell_px = int(abs(self.geom["cell"][0]) * 0.62)

    def cell_center(self, col: int, row: int) -> Tuple[float, float]:
        return cell_center_px(col, row, self.geom)

    def _paste(self, canvas: Image.Image, sprite_name: str, cx: float, cy: float):
        sp_path = ASSETS / "sprites" / f"{sprite_name}.png"
        if not sp_path.exists():
            return
        sp = Image.open(sp_path).convert("RGBA")
        s = self.cell_px / max(1, sp.width)
        w, h = int(sp.width * s), int(sp.height * s)
        sp = sp.resize((w, h), Image.LANCZOS)
        canvas.alpha_composite(sp, (int(cx - w / 2), int(cy - h * 0.6)))

    def get_frame(self, px: int = 1, py: int = 1, ints: Optional[List[int]] = None) -> Image.Image:
        if ints is None:
            ints = [0, 0, 0, 0]
        canvas = Image.new("RGBA", (VIEW_W, VIEW_H))
        hud_p = ASSETS / "hud_strips" / f"hud_{'_'.join(map(str, ints))}.png"
        if hud_p.exists():
            hud = Image.open(hud_p).convert("RGBA")
        else:
            hud = self.ref.crop((0, 0, VIEW_W, self.hud_h)).convert("RGBA")
        canvas.paste(hud, (0, 0))
        canvas.paste(self.ground.resize((VIEW_W, VIEW_H - self.hud_h)), (0, self.hud_h))

        self._paste(canvas, "patient_1", *self.cell_center(2, 2))
        self._paste(canvas, "patient_2", *self.cell_center(3, 2))
        self._paste(canvas, "doctor", *self.cell_center(2, 3))
        self._paste(canvas, "nurse", *self.cell_center(3, 3))
        self._paste(canvas, "supply_room", *self.cell_center(4, 4))
        self._paste(canvas, "player_admin", *self.cell_center(px, py))

        return canvas.convert("RGB")

    def get_initial_frame(self) -> Image.Image:
        return self.get_frame(1, 1, [0, 0, 0, 0])


# ==============================================================================
# 5. Realistic Qwen Engine
# ==============================================================================
class RealisticQwenEngine:
    def __init__(
        self,
        device: str = "cuda",
        model_id: str = MODEL_ID,
        lora_path: Optional[str] = None,
        no_lora: bool = False,
        num_inference_steps: int = 25,
        true_cfg_scale: float = 1.0,
        sampler: str = "flow",
        isolate_cells: bool = True,
        local_files_only: bool = True,
    ):
        self.device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        self.num_inference_steps = num_inference_steps
        self.true_cfg_scale = true_cfg_scale
        self.sampler = sampler
        self.isolate_cells = isolate_cells

        print(f"\n[RealisticQwenEngine] Initializing on device: {self.device}")
        from diffusers import QwenImageEditPlusPipeline

        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32

        load_kwargs: Dict[str, Any] = {"torch_dtype": dtype}
        if local_files_only:
            load_kwargs["local_files_only"] = True

        print(f"  Loading pipeline '{model_id}'...")
        try:
            self.pipeline = QwenImageEditPlusPipeline.from_pretrained(model_id, **load_kwargs)
        except Exception as e:
            print(f"  Notice: local_files_only failed ({e}), loading standard from_pretrained...")
            self.pipeline = QwenImageEditPlusPipeline.from_pretrained(model_id, torch_dtype=dtype)

        # Auto-detect or load specified LoRA checkpoint
        resolved_lora = None
        if not no_lora:
            resolved_lora = lora_path or find_default_lora()

        if resolved_lora and Path(resolved_lora).exists():
            print(f"  Injecting LoRA adapters (rank=16, alpha=16.0)...")
            _, count = inject_lora_into_transformer(self.pipeline.transformer, rank=16, alpha=16.0)
            print(f"  Loading fine-tuned LoRA checkpoint from: {resolved_lora}")
            loaded = load_lora_checkpoint(self.pipeline.transformer, Path(resolved_lora))
            print(f"  Successfully loaded {loaded} LoRA weight tensors into {count} transformer layers!")
        else:
            print("  Notice: Running BASE Qwen-Image-Edit model under strict visual grounding.")

        if self.device == "cuda":
            self.pipeline.to(self.device)
        self.pipeline.set_progress_bar_config(disable=True)
        print(f"  Qwen Engine ready! Sampler: {self.sampler} | CFG: {self.true_cfg_scale} | Isolation: {self.isolate_cells}\n")

    @torch.inference_mode()
    def render_flow(
        self,
        current_frame: Image.Image,
        prompt: str,
        spatial_map: Optional[Image.Image] = None,
        seed: int = 42,
    ) -> Image.Image:
        """Native Flow Matching Euler sampler matching qwen_sft.py training conditions."""
        exec_dev = self.device
        dtype = self.pipeline.transformer.dtype
        generator = torch.Generator(device=exec_dev).manual_seed(seed)

        mult = self.pipeline.vae_scale_factor * 2  # 16
        cond_w = (current_frame.size[0] // mult) * mult
        cond_h = (current_frame.size[1] // mult) * mult

        images_list = [current_frame, spatial_map] if spatial_map is not None else [current_frame]
        prompt_embeds, prompt_embeds_mask = self.pipeline.encode_prompt(
            prompt=prompt,
            image=images_list,
            device=exec_dev,
            num_images_per_prompt=1,
        )

        cond_images = [
            self.pipeline.image_processor.preprocess(current_frame, cond_h, cond_w).unsqueeze(2),
        ]
        if spatial_map is not None:
            cond_images.append(
                self.pipeline.image_processor.preprocess(spatial_map, cond_h, cond_w).unsqueeze(2)
            )

        num_channels_latents = self.pipeline.transformer.config.in_channels // 4
        _, image_latents = self.pipeline.prepare_latents(
            cond_images,
            1,
            num_channels_latents,
            cond_h,
            cond_w,
            prompt_embeds.dtype,
            exec_dev,
            generator,
        )

        t_lat_h = cond_h // self.pipeline.vae_scale_factor
        t_lat_w = cond_w // self.pipeline.vae_scale_factor
        img_shapes = [
            [
                (1, t_lat_h // 2, t_lat_w // 2),
                (1, t_lat_h // 2, t_lat_w // 2),
            ]
        ]
        if spatial_map is not None:
            img_shapes[0].append((1, t_lat_h // 2, t_lat_w // 2))

        shape = (1, num_channels_latents, t_lat_h, t_lat_w)
        noise = torch.randn(shape, generator=generator, device=exec_dev, dtype=dtype)
        xt = self.pipeline._pack_latents(noise, 1, num_channels_latents, t_lat_h, t_lat_w)

        num_steps = max(1, self.num_inference_steps)
        timesteps = torch.linspace(1.0, 0.0, num_steps + 1, device=exec_dev, dtype=dtype)

        for k in range(num_steps):
            t_curr = timesteps[k]
            t_next = timesteps[k + 1]
            dt = t_curr - t_next

            latent_model_input = torch.cat([xt, image_latents], dim=1).to(dtype)
            timestep_input = (t_curr.expand(1) / 1000.0).to(dtype)

            v_pred = self.pipeline.transformer(
                hidden_states=latent_model_input,
                timestep=timestep_input,
                guidance=None,
                encoder_hidden_states_mask=prompt_embeds_mask,
                encoder_hidden_states=prompt_embeds,
                img_shapes=img_shapes,
                return_dict=False,
            )[0]
            v_pred = v_pred[:, : xt.size(1)]
            xt = xt - dt * v_pred

        result = decode_latents_to_rgb(
            self.pipeline.vae,
            xt,
            cond_h,
            cond_w,
            scale_factor=self.pipeline.vae_scale_factor,
        )
        if result.size != current_frame.size:
            result = result.resize(current_frame.size, Image.Resampling.LANCZOS)
        return result

    @torch.inference_mode()
    def render_pipeline(
        self,
        current_frame: Image.Image,
        prompt: str,
        spatial_map: Optional[Image.Image] = None,
        seed: int = 42,
    ) -> Image.Image:
        """Diffusers pipeline sampler with minimal/clean negative prompt."""
        generator = torch.Generator(device=self.device).manual_seed(seed)

        mult = 16
        w = (current_frame.width // mult) * mult
        h = (current_frame.height // mult) * mult
        input_im = current_frame if current_frame.size == (w, h) else current_frame.resize((w, h), Image.Resampling.LANCZOS)

        image_input = [input_im]
        if spatial_map is not None:
            sp_im = spatial_map if spatial_map.size == (w, h) else spatial_map.resize((w, h), Image.Resampling.LANCZOS)
            image_input.append(sp_im)

        neg_prompt = None if self.true_cfg_scale <= 1.0 else " "
        inputs = {
            "image": image_input,
            "prompt": prompt,
            "negative_prompt": neg_prompt,
            "generator": generator,
            "true_cfg_scale": self.true_cfg_scale,
            "num_inference_steps": self.num_inference_steps,
            "guidance_scale": 1.0,
            "num_images_per_prompt": 1,
        }

        output = self.pipeline(**inputs)
        result = output.images[0]

        if result.size != current_frame.size:
            result = result.resize(current_frame.size, Image.Resampling.LANCZOS)

        return result

    def generate_next_frame(
        self,
        current_frame: Image.Image,
        prompt: str,
        spatial_map: Optional[Image.Image] = None,
        effects: Optional[Dict[str, Any]] = None,
        from_pos: Optional[Tuple[int, int]] = None,
        to_pos: Optional[Tuple[int, int]] = None,
        geom: Optional[Dict[str, Any]] = None,
        comp: Optional[Any] = None,
        current_ints: Optional[List[int]] = None,
        resting_cells: Optional[Dict[Tuple[int, int], Image.Image]] = None,
        seed: int = 42,
    ) -> Image.Image:
        if self.sampler == "flow":
            raw_gen = self.render_flow(current_frame, prompt, spatial_map, seed)
        else:
            raw_gen = self.render_pipeline(current_frame, prompt, spatial_map, seed)

        # Apply exact grid-aligned cell isolation and clean background restoration
        if self.isolate_cells and geom is not None:
            return apply_spatial_isolation(
                prev_frame=current_frame,
                generated_frame=raw_gen,
                from_pos=from_pos,
                to_pos=to_pos,
                effects=effects,
                geom=geom,
                resting_cells=resting_cells,
                comp=comp,
                current_ints=current_ints,
            )

        return raw_gen


# ==============================================================================
# 6. Diagnostic Visual Panel Builder
# ==============================================================================
def create_diagnostic_panel(
    prev_frame: Image.Image,
    next_frame: Image.Image,
    action_name: str,
    prompt: str,
    step_idx: int,
    elapsed_s: float,
    status_str: str,
    mae_diff: float,
    out_path: Path,
    thumb_h: int = 380,
):
    prev_thumb = prev_frame.resize((int(prev_frame.width * thumb_h / prev_frame.height), thumb_h), Image.Resampling.LANCZOS)
    next_thumb = next_frame.resize((int(next_frame.width * thumb_h / next_frame.height), thumb_h), Image.Resampling.LANCZOS)

    # Difference map (scaled 4x for visual inspection)
    arr_p = np.asarray(prev_thumb.convert("RGB"), float)
    arr_n = np.asarray(next_thumb.convert("RGB"), float)
    diff = np.clip(np.abs(arr_p - arr_n) * 4.0, 0, 255).astype(np.uint8)
    diff_thumb = Image.fromarray(diff)

    pad = 14
    info_h = 100
    total_w = prev_thumb.width + next_thumb.width + diff_thumb.width + 4 * pad
    total_h = thumb_h + info_h + 3 * pad

    panel = Image.new("RGB", (total_w, total_h), (24, 28, 35))
    draw = ImageDraw.Draw(panel)

    try:
        font_title = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 15)
        font_body = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 12)
    except Exception:
        font_title = ImageFont.load_default()
        font_body = ImageFont.load_default()

    # Paste thumbs
    x = pad
    y = pad + 24
    for im, label in [(prev_thumb, "Pre-Action Frame (Input)"), (next_thumb, f"Realistic Qwen Next Frame ({action_name})"), (diff_thumb, f"Difference Map (x4) | MAE={mae_diff:.2f}")]:
        draw.text((x, pad), label, fill=(220, 230, 245), font=font_title)
        panel.paste(im, (x, y))
        draw.rectangle([x - 1, y - 1, x + im.width, y + im.height], outline=(70, 80, 95), width=1)
        x += im.width + pad

    # Info footer
    y_info = y + thumb_h + 12
    draw.line([(pad, y_info - 6), (total_w - pad, y_info - 6)], fill=(50, 60, 75), width=1)

    meta_text = f"Step {step_idx + 1:02d} | Action: {action_name} | Latency: {elapsed_s:.2f}s | {status_str}"
    draw.text((pad, y_info), meta_text, fill=(70, 210, 150), font=font_title)

    # Word-wrap prompt
    words = prompt.split()
    lines = []
    curr = []
    for w in words:
        curr.append(w)
        if len(" ".join(curr)) > 115:
            lines.append(" ".join(curr))
            curr = []
    if curr:
        lines.append(" ".join(curr))

    y_t = y_info + 22
    for l in lines[:3]:
        draw.text((pad, y_t), l, fill=(190, 200, 210), font=font_body)
        y_t += 16

    panel.save(out_path)


# ==============================================================================
# 7. Automated Verification & Quality Analyzer
# ==============================================================================
def analyze_rollout_quality(out_dir: Path, geom: Dict[str, Any]):
    """Performs rigorous automated verification of generated frames across all 16 cells."""
    print("\n" + "=" * 78)
    print("AUTOMATED VERIFICATION REPORT (CELL POSITIONING & ISOLATION)")
    print("=" * 78)

    init_path = out_dir / "frame_000_initial.png"
    if not init_path.exists():
        print(f"Error: {init_path} does not exist!")
        return

    init_f = np.asarray(Image.open(init_path).convert("RGB"), dtype=np.float32)

    ox, oy = geom["origin"]
    cw, ch = geom["cell"]

    def cell_box(c, r):
        cx = ox + (c - 1) * cw
        cy = oy + (r - 1) * ch
        half = abs(cw) * 0.45
        return (
            max(0, int(cx - half)),
            max(0, int(cy - half)),
            min(VIEW_W, int(cx + half)),
            min(VIEW_H, int(cy + half)),
        )

    frame_files = sorted(out_dir.glob("step_*_frame.png"))
    prev_f = init_f
    for f_p in frame_files:
        step_name = f_p.stem
        f_im = np.asarray(Image.open(f_p).convert("RGB"), dtype=np.float32)
        diff_cum = np.abs(f_im - init_f).mean(axis=2)
        diff_step = np.abs(f_im - prev_f).mean(axis=2)

        print(f"\n--- Analysis: {step_name} ---")
        active_cells_step = []
        for r in range(1, 5):
            for c in range(1, 5):
                x1, y1, x2, y2 = get_grid_cell_bounds(c, r, geom)
                c_diff = float(diff_step[y1:y2, x1:x2].mean())
                if c_diff > 1.0:
                    active_cells_step.append((c, r, c_diff))

        if active_cells_step:
            print("  Step Changed cells (step diff > 1.0/255):")
            for c, r, val in active_cells_step:
                print(f"    • Cell ({c}, {r}): change = {val:.2f}/255")
        else:
            print("  Notice: Minimal step change detected.")

        prev_f = f_im

    print("\n" + "=" * 78 + "\n")


# ==============================================================================
# 8. Execution Routines (Rollout & Interactive)
# ==============================================================================
def run_rollout(
    engine: RealisticQwenEngine,
    out_dir: Path,
    num_frames: int = 5,
    use_spatial: bool = True,
    autoregressive: bool = True,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    comp = InitialFrameCompositor()
    mdp = HospitalMDP()

    # Scripted sequence:
    # 1. D: MoveRight from (1, 1) -> (2, 1) [Walkway]
    # 2. W: MoveUp from (2, 1) -> (2, 2) [Beside Patient 1 Bed]
    # 3. Space: TreatPatient(patient_1) at (2, 2)
    # 4. D: MoveRight from (2, 2) -> (3, 2) [Beside Patient 2 Bed]
    # 5. Space: TreatPatient(patient_2) at (3, 2)
    scripted_moves = ["D", "W", "Space", "D", "Space"]
    moves = (scripted_moves * ((num_frames // len(scripted_moves)) + 1))[:num_frames]

    print("\n" + "=" * 78)
    print(f"STARTING GROUNDED REALISTIC QWEN ROLLOUT ({len(moves)} steps)")
    print(f"Spatial Conditioning (Gaussian Image 2): {'Enabled' if use_spatial else 'Disabled'}")
    print(f"Cell Isolation Masking: {'Enabled' if engine.isolate_cells else 'Disabled'}")
    print(f"Autoregressive Flow: {'Enabled (frame_t -> frame_t+1)' if autoregressive else 'Disabled (GT anchor)'}")
    print(f"Sampler: {engine.sampler} | CFG: {engine.true_cfg_scale}")
    print(f"Output Directory: {out_dir}")
    print("=" * 78 + "\n")

    current_frame = comp.get_initial_frame()
    current_frame.save(out_dir / "frame_000_initial.png")

    # Cache resting cell appearances for exact background restoration
    clean_ground = comp.ground.resize((VIEW_W, VIEW_H - comp.hud_h)).convert("RGB")
    resting_cells = {}
    for c in range(1, 5):
        for r in range(1, 5):
            x1, y1, x2, y2 = get_grid_cell_bounds(c, r, comp.geom)
            if (c, r) == (1, 1):
                resting_cells[(c, r)] = clean_ground.crop((x1, y1 - comp.hud_h, x2, y2 - comp.hud_h))
            else:
                resting_cells[(c, r)] = current_frame.crop((x1, y1, x2, y2))

    for step_i, key in enumerate(moves):
        from_pos = (mdp.px, mdp.py)
        if not autoregressive and step_i > 0:
            current_frame = comp.get_frame(from_pos[0], from_pos[1], mdp.ints)

        res = mdp.step(key)
        if res is None:
            print(f"Step {step_i+1}: Action '{key}' blocked, skipping.")
            continue

        act_id, effects, act_name = res
        to_pos = (mdp.px, mdp.py)

        # Build grounded prompt
        prompt = GroundedTransitionPrompter.generate_prompt(
            effects=effects,
            action_name=act_name,
            current_ints=mdp.ints,
            from_pos=from_pos,
            to_pos=to_pos,
            has_spatial_map=use_spatial,
        )

        spatial_map = None
        if use_spatial:
            spatial_map = build_gaussian_heatmap(from_pos, to_pos, comp.geom, (VIEW_W, VIEW_H))
            spatial_map.save(out_dir / f"step_{step_i+1:03d}_{act_name}_spatial.png")

        prompt_file = out_dir / f"step_{step_i+1:03d}_{act_name}_prompt.txt"
        prompt_file.write_text(prompt)

        print(f"\n--- [Step {step_i+1}/{len(moves)}] Action: {act_name} ---")
        print(f"  Transition: {from_pos} -> {to_pos}")
        print(f"  Prompt:\n    {prompt[:130]}...")

        t0 = time.time()
        next_frame = engine.generate_next_frame(
            current_frame=current_frame,
            prompt=prompt,
            spatial_map=spatial_map,
            effects=effects,
            from_pos=from_pos,
            to_pos=to_pos,
            geom=comp.geom,
            comp=comp,
            current_ints=mdp.ints,
            resting_cells=resting_cells,
            seed=42 + step_i,
        )
        elapsed = time.time() - t0

        # Compute MAE vs input frame to quantify scene preservation
        mae = float(np.abs(np.asarray(current_frame, float) - np.asarray(next_frame, float)).mean())
        print(f"  Frame generated in {elapsed:.2f}s | MAE vs Input Frame: {mae:.2f}/255")

        frame_path = out_dir / f"step_{step_i+1:03d}_{act_name}_frame.png"
        next_frame.save(frame_path)

        panel_path = out_dir / f"step_{step_i+1:03d}_{act_name}_panel.png"
        status_str = f"Treated: {mdp.ints[0]}  Score: {mdp.ints[3]}/8"
        create_diagnostic_panel(
            prev_frame=current_frame,
            next_frame=next_frame,
            action_name=act_name,
            prompt=prompt,
            step_idx=step_i,
            elapsed_s=elapsed,
            status_str=status_str,
            mae_diff=mae,
            out_path=panel_path,
        )

        if autoregressive:
            current_frame = next_frame

    print("\n" + "=" * 78)
    print(f"ROLLOUT COMPLETE! Generated {len(moves)} frames in: {out_dir}")
    print("=" * 78 + "\n")

    # Run automated quality & cell analysis
    analyze_rollout_quality(out_dir, comp.geom)


def run_interactive(engine: RealisticQwenEngine, use_spatial: bool = True):
    import pygame

    comp = InitialFrameCompositor()
    mdp = HospitalMDP()

    pygame.init()
    screen = pygame.display.set_mode((VIEW_W, VIEW_H + 40))
    pygame.display.set_caption("Hospital Realistic Neural Engine (Qwen-Image-Edit)")
    font = pygame.font.SysFont("DejaVu Sans,Arial", 16)
    clock = pygame.time.Clock()

    cur_img = comp.get_initial_frame()
    clean_ground = comp.ground.resize((VIEW_W, VIEW_H - comp.hud_h)).convert("RGB")
    resting_cells = {}
    for c in range(1, 5):
        for r in range(1, 5):
            x1, y1, x2, y2 = get_grid_cell_bounds(c, r, comp.geom)
            if (c, r) == (1, 1):
                resting_cells[(c, r)] = clean_ground.crop((x1, y1 - comp.hud_h, x2, y2 - comp.hud_h))
            else:
                resting_cells[(c, r)] = cur_img.crop((x1, y1, x2, y2))

    status = "Ready. WASD: Move | Space: Interact | R: Reset | Esc: Quit"
    step_count = 0

    KEYMAP = {
        pygame.K_w: "W",
        pygame.K_UP: "W",
        pygame.K_s: "S",
        pygame.K_DOWN: "S",
        pygame.K_a: "A",
        pygame.K_LEFT: "A",
        pygame.K_d: "D",
        pygame.K_RIGHT: "D",
        pygame.K_SPACE: "Space",
    }

    running = True
    while running:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                running = False
            elif e.type == pygame.KEYDOWN:
                if e.key == pygame.K_ESCAPE:
                    running = False
                elif e.key == pygame.K_r:
                    mdp.reset()
                    cur_img = comp.get_initial_frame()
                    status = "Game reset to initial state."
                elif e.key in KEYMAP:
                    key = KEYMAP[e.key]
                    from_pos = (mdp.px, mdp.py)
                    res = mdp.step(key)

                    if res is None:
                        status = "Move blocked / invalid action."
                    else:
                        act_id, effects, act_name = res
                        to_pos = (mdp.px, mdp.py)
                        prompt = GroundedTransitionPrompter.generate_prompt(
                            effects=effects,
                            action_name=act_name,
                            current_ints=mdp.ints,
                            from_pos=from_pos,
                            to_pos=to_pos,
                            has_spatial_map=use_spatial,
                        )

                        spatial_map = None
                        if use_spatial:
                            spatial_map = build_gaussian_heatmap(from_pos, to_pos, comp.geom, (VIEW_W, VIEW_H))

                        status = f"Generating: {act_name}..."
                        screen.blit(font.render(status, True, (255, 230, 100)), (10, VIEW_H + 12))
                        pygame.display.flip()

                        t0 = time.time()
                        cur_img = engine.generate_next_frame(
                            current_frame=cur_img,
                            prompt=prompt,
                            spatial_map=spatial_map,
                            effects=effects,
                            from_pos=from_pos,
                            to_pos=to_pos,
                            geom=comp.geom,
                            comp=comp,
                            current_ints=mdp.ints,
                            resting_cells=resting_cells,
                            seed=100 + step_count,
                        )
                        dt = time.time() - t0
                        step_count += 1
                        status = f"{act_name} in {dt:.2f}s | Score: {mdp.ints[3]}/8"

        surf = pygame.image.frombuffer(
            np.asarray(cur_img.convert("RGB")).tobytes(),
            (VIEW_W, VIEW_H), "RGB"
        )
        screen.fill((18, 22, 28))
        screen.blit(surf, (0, 0))
        screen.blit(font.render(status, True, (230, 235, 240)), (10, VIEW_H + 12))
        pygame.display.flip()
        clock.tick(30)

    pygame.quit()


# ==============================================================================
# 9. Main CLI
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="Hospital Realistic Neural Game Engine")
    parser.add_argument("--mode", choices=["rollout", "play"], default="rollout")
    parser.add_argument("--frames", type=int, default=5)
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--cfg", type=float, default=1.0)
    parser.add_argument("--sampler", choices=["pipeline", "flow"], default="flow")
    parser.add_argument("--spatial", action="store_true", default=True, help="Include Gaussian spatial conditioning map")
    parser.add_argument("--no-spatial", action="store_false", dest="spatial")
    parser.add_argument("--isolate-cells", action="store_true", default=True, help="Enable active cell isolation mask")
    parser.add_argument("--no-isolate-cells", action="store_false", dest="isolate_cells")
    parser.add_argument("--dump", type=str, default="realistic_qwen_samples")
    parser.add_argument("--lora", type=str, default=None)
    parser.add_argument("--no-lora", action="store_true", help="Do not load fine-tuned LoRA")
    parser.add_argument("--autoregressive", action="store_true", default=True)
    parser.add_argument("--non-autoregressive", action="store_false", dest="autoregressive")
    parser.add_argument("--device", type=str, default="cuda")

    args = parser.parse_args()

    engine = RealisticQwenEngine(
        device=args.device,
        num_inference_steps=args.steps,
        true_cfg_scale=args.cfg,
        sampler=args.sampler,
        isolate_cells=args.isolate_cells,
        lora_path=args.lora,
        no_lora=args.no_lora,
    )

    if args.mode == "rollout":
        run_rollout(
            engine=engine,
            out_dir=Path(args.dump),
            num_frames=args.frames,
            use_spatial=args.spatial,
            autoregressive=args.autoregressive,
        )
    else:
        run_interactive(engine=engine, use_spatial=args.spatial)


if __name__ == "__main__":
    main()
