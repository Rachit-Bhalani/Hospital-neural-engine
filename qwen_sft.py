"""Hospital Neural Engine — Qwen-Image-Edit-2511 Supervised Fine-Tuning (SFT).

Fine-tunes Qwen-Image-Edit-2511 with:
  1. Training dataset from `spatial-intel/game_datasets_bundle/hospital`
     (6,816 train / 1,704 validation examples, 80/20 split).
  2. Rich conditioning (same as spatial-intel):
     - Image 1: Clean composited pre-action frame.
     - Image 2: 2-channel spatial heatmap rendered to RGB (Red=from-cell, Green=to-cell).
     - Natural language prompt with spatial instructions and grid coordinates.
     - Structured transition features (action, target, HUD deltas).
  3. Loss function:
     - L_MSE applied on the latents with the change-weighting mechanism from spatial-intel:
         w = 1.0 + change_weight * |z_next - z_cur|
         L_MSE = mean((x0_hat - x0)^2 * w)
     - LPIPS perceptual loss on the differentiably decoded implied clean image vs target image:
         L_LPIPS = mean(LPIPS(pred_rgb, target_rgb))
     - Overall loss:
         L_total = L_MSE + lambda_lpips * L_LPIPS

Usage:
  python qwen_sft.py --steps 1000 --batch-size 1 --lr 1e-4 --lambda-lpips 1.0 \
      --out runs/qwen_sft_hospital --dump-dir runs/qwen_sft_hospital/samples
"""

import argparse
import json
import math
import os
import platform
import random
import re
import sys
import time
from pathlib import Path

# Prevent CUDA memory fragmentation across PyTorch tensor allocations
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "model"))
sys.path.insert(0, str(HERE / "model" / "diamond_src"))

# Search for lpips in any parent virtualenv site-packages
for p in [HERE, HERE.parent, HERE.parent.parent]:
    if p.exists():
        for site_pkg in p.glob("**/.venv*/lib/python*/site-packages"):
            if (site_pkg / "lpips").exists() and str(site_pkg) not in sys.path:
                sys.path.insert(0, str(site_pkg))
                break

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from play import HospitalMDP, Compositor, ASSETS
from rich_wm import build_heatmap, load_geom
from benchmark_qwen_spatial import make_prompt, build_spatial_conditioning, heatmap_to_image

MODEL_ID = "Qwen/Qwen-Image-Edit-2511"


# ---------------------------------------------------------------------------
# Fallback Perceptual Loss (ensures perceptual loss works even if lpips package missing)
# ---------------------------------------------------------------------------
class FallbackPerceptualLoss(nn.Module):
    """Multi-scale perceptual feature loss that works in pure PyTorch without external package dependencies."""

    def __init__(self, net="alex"):
        super().__init__()
        self.use_tv = False
        try:
            import torchvision.models as tv
            if net == "alex":
                model = tv.alexnet(weights=None).features
                self.slices = nn.ModuleList([
                    model[:2],
                    model[2:5],
                    model[5:8],
                    model[8:10],
                    model[10:12],
                ])
            else:
                model = tv.vgg16(weights=None).features
                self.slices = nn.ModuleList([
                    model[:4], model[4:9], model[9:16], model[16:23]
                ])
            self.use_tv = True
        except Exception:
            # Pure PyTorch multi-scale filter bank (zero dependencies, works on any torch version)
            self.c1 = nn.Conv2d(3, 64, kernel_size=3, padding=1, bias=False)
            self.c2 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False)
            self.c3 = nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False)
            nn.init.orthogonal_(self.c1.weight)
            nn.init.orthogonal_(self.c2.weight)
            nn.init.orthogonal_(self.c3.weight)

        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    def forward(self, x, y):
        # Match device and dtype
        device = x.device
        dtype = x.dtype
        self.to(device=device, dtype=dtype)

        if getattr(self, "use_tv", False):
            loss = 0.0
            h_x, h_y = x, y
            for sl in self.slices:
                h_x = sl(h_x)
                h_y = sl(h_y)
                norm_x = F.normalize(h_x, p=2, dim=1)
                norm_y = F.normalize(h_y, p=2, dim=1)
                loss = loss + F.mse_loss(norm_x, norm_y)
            return loss / len(self.slices)
        else:
            loss = 0.0
            h_x, h_y = x, y
            for conv in [self.c1, self.c2, self.c3]:
                h_x = F.relu(conv(h_x))
                h_y = F.relu(conv(h_y))
                loss = loss + F.l1_loss(F.normalize(h_x, dim=1), F.normalize(h_y, dim=1))
            return loss / 3.0


# ---------------------------------------------------------------------------
# 1. Dataset Loader (Exact 80/20 split from spatial-intel)
# ---------------------------------------------------------------------------
def load_hospital_dataset(bundle_dir, val_frac=0.2, seed=0):
    """Load hospital transitions matching spatial-intel's load_transitions.

    Yields exactly:
      Training examples: 6,816
      Validation examples: 1,704
    """
    hospital_dir = Path(bundle_dir) / "hospital"
    if not hospital_dir.exists():
        # Fallback to local assets if bundle_dir does not exist
        if (HERE / "assets" / "transitions.jsonl").exists():
            hospital_dir = HERE / "assets"
        else:
            raise FileNotFoundError(f"Hospital bundle not found at {hospital_dir}")

    states_path = hospital_dir / "states.jsonl"
    if not states_path.exists() and (HERE / "assets" / "states.jsonl").exists():
        states_path = HERE / "assets" / "states.jsonl"

    states = {}
    with open(states_path, "r", encoding="utf-8") as f:
        for line in f:
            s = json.loads(line)
            states[s["id"]] = s

    trans_path = hospital_dir / "transitions.jsonl"
    trans = [
        json.loads(l)
        for l in open(trans_path, "r", encoding="utf-8")
        if json.loads(l).get("control") in {"W", "S", "A", "D", "Space"}
    ]

    rng = random.Random(seed)
    rng.shuffle(trans)
    k = int(len(trans) * val_frac)
    val_data = trans[:k]
    train_data = trans[k:]

    return train_data, val_data, states


class HospitalTransitionDataset:
    """Provides pairs of (input_image, spatial_conditioning, prompt, target_image, effects)."""

    def __init__(self, transitions, states, compositor, geom, bundle_dir=None):
        self.transitions = transitions
        self.states = states
        self.comp = compositor
        self.geom = geom
        self.bundle_dir = Path(bundle_dir) / "hospital" if bundle_dir else None

    def __len__(self):
        return len(self.transitions)

    def get_frame(self, state_id, image_rel_path=None):
        # If pre-rendered image exists and is a valid binary image (not a Git-LFS stub)
        if self.bundle_dir and image_rel_path:
            p = self.bundle_dir / image_rel_path
            if p.exists() and p.stat().st_size > 1000:
                try:
                    return Image.open(p).convert("RGB")
                except Exception:
                    pass

        # Otherwise composite deterministically from state definition
        s = self.states[state_id]
        return self.comp.frame(s["px"], s["py"], s["ints"])

    def __getitem__(self, idx):
        t = self.transitions[idx]
        effects = t.get("effects", {})
        act_name = t.get("action_name", "")
        control = t.get("control", "")

        # 1. Pre-action clean frame
        cur_img = self.get_frame(t["from"], t.get("obs_t"))

        # 2. Target post-action clean frame
        target_img = self.get_frame(t["to"], t.get("obs_next"))

        # 3. Spatial conditioning map (R=from cell, G=to cell, B=0)
        spatial_img, heatmap_tensor = build_spatial_conditioning(
            effects, self.geom, cur_img.size
        )

        # 4. Rich natural language prompt
        prompt = make_prompt(self.comp, effects)

        # 5. Rich structured features
        rich_info = {
            "control": control,
            "action_name": act_name,
            "target": effects.get("target"),
            "int_changes": effects.get("int_changes", {}),
            "moved_player": effects.get("moved_player"),
        }

        return {
            "cur_img": cur_img,
            "spatial_img": spatial_img,
            "target_img": target_img,
            "prompt": prompt,
            "heatmap": heatmap_tensor,
            "effects": effects,
            "rich_info": rich_info,
        }


# ---------------------------------------------------------------------------
# 2. Lightweight Built-in LoRA Module (Runs with or without PEFT)
# ---------------------------------------------------------------------------
class LoRALinear(nn.Module):
    """Low-Rank Adaptation wrapper for nn.Linear."""

    def __init__(self, base_layer: nn.Linear, rank: int = 16, alpha: float = 16.0):
        super().__init__()
        self.base_layer = base_layer
        self.rank = rank
        self.scaling = alpha / rank

        in_f = base_layer.in_features
        out_f = base_layer.out_features

        self.lora_A = nn.Linear(in_f, rank, bias=False)
        self.lora_B = nn.Linear(rank, out_f, bias=False)

        # Standard LoRA initialization
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

        # Ensure base layer is frozen
        self.base_layer.weight.requires_grad_(False)
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad_(False)

        # Match dtype and device
        self.lora_A.to(dtype=base_layer.weight.dtype, device=base_layer.weight.device)
        self.lora_B.to(dtype=base_layer.weight.dtype, device=base_layer.weight.device)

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


def save_lora_checkpoint(transformer: nn.Module, path: Path):
    """Save only the trained LoRA weights with normalized parameter names."""
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {}
    for name, param in transformer.named_parameters():
        if "lora_A" in name or "lora_B" in name:
            state[name] = param.detach().cpu()
            clean_name = name.replace(".block.", ".")
            state[clean_name] = param.detach().cpu()
    torch.save(state, path)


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


class BlockDeviceRouter(nn.Module):
    """Wraps a transformer block to dynamically route input tensors to its assigned device."""

    def __init__(self, block: nn.Module, target_device: torch.device | str):
        super().__init__()
        self.block = block
        self.target_device = torch.device(target_device)
        self.block.to(self.target_device)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_hidden_states_mask: torch.Tensor | None = None,
        temb: torch.Tensor | None = None,
        image_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
        joint_attention_kwargs: dict | None = None,
        modulate_index: list[int] | torch.Tensor | None = None,
    ):
        dev = self.target_device
        if hidden_states.device != dev:
            hidden_states = hidden_states.to(dev)
        if encoder_hidden_states.device != dev:
            encoder_hidden_states = encoder_hidden_states.to(dev)
        if encoder_hidden_states_mask is not None and encoder_hidden_states_mask.device != dev:
            encoder_hidden_states_mask = encoder_hidden_states_mask.to(dev)
        if temb is not None and temb.device != dev:
            temb = temb.to(dev)
        if image_rotary_emb is not None:
            if isinstance(image_rotary_emb, (tuple, list)):
                image_rotary_emb = tuple(
                    x.to(dev) if isinstance(x, torch.Tensor) and x.device != dev else x
                    for x in image_rotary_emb
                )
            elif isinstance(image_rotary_emb, torch.Tensor) and image_rotary_emb.device != dev:
                image_rotary_emb = image_rotary_emb.to(dev)
        if modulate_index is not None and isinstance(modulate_index, torch.Tensor) and modulate_index.device != dev:
            modulate_index = modulate_index.to(dev)

        return self.block(
            hidden_states=hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            encoder_hidden_states_mask=encoder_hidden_states_mask,
            temb=temb,
            image_rotary_emb=image_rotary_emb,
            joint_attention_kwargs=joint_attention_kwargs,
            modulate_index=modulate_index,
        )


class NormOutDeviceRouter(nn.Module):
    """Ensures inputs to norm_out match its device."""

    def __init__(self, norm_out: nn.Module, target_device: torch.device | str):
        super().__init__()
        self.norm_out = norm_out
        self.target_device = torch.device(target_device)
        self.norm_out.to(self.target_device)

    def forward(self, hidden_states: torch.Tensor, temb: torch.Tensor):
        dev = self.target_device
        if hidden_states.device != dev:
            hidden_states = hidden_states.to(dev)
        if temb.device != dev:
            temb = temb.to(dev)
        return self.norm_out(hidden_states, temb)


def shard_transformer_blocks(transformer: nn.Module, block_plan: list[tuple[int, int, str]]):
    """Shards transformer blocks and input/output projections across specified devices.

    block_plan: list of (start_block_idx, end_block_idx_inclusive, device_str)
    """
    first_device = block_plan[0][2]
    last_device = block_plan[-1][2]

    # Send input projection layers to first_device
    for attr in ["img_in", "time_text_embed", "txt_in", "txt_norm", "pos_embed"]:
        if hasattr(transformer, attr):
            getattr(transformer, attr).to(first_device)

    # Shard transformer blocks across designated devices
    for start_idx, end_idx, dev in block_plan:
        for idx in range(start_idx, end_idx + 1):
            if idx < len(transformer.transformer_blocks):
                transformer.transformer_blocks[idx] = BlockDeviceRouter(
                    transformer.transformer_blocks[idx], dev
                )

    # Send output projection layers to last_device
    if hasattr(transformer, "norm_out"):
        transformer.norm_out = NormOutDeviceRouter(transformer.norm_out, last_device)
    if hasattr(transformer, "proj_out"):
        transformer.proj_out.to(last_device)



# ---------------------------------------------------------------------------
# 3. Differentiable VAE Decode & Normalization
# ---------------------------------------------------------------------------
def decode_latents_to_rgb(vae, latents_norm: torch.Tensor, height: int, width: int, vae_scale_factor: int, out_size: int = 256):
    """Differentiably decodes packed latent (B, num_patches, channels) to RGB tensor (B, 3, S, S) in [-1, 1].

    Gradients flow through the VAE back to the transformer.
    """
    batch_size, num_patches, channels = latents_norm.shape

    # Unpack latents from patch representation (matching QwenImageEditPlusPipeline._unpack_latents)
    pad_h = 2 * (int(height) // (vae_scale_factor * 2))
    pad_w = 2 * (int(width) // (vae_scale_factor * 2))

    latents = latents_norm.view(batch_size, pad_h // 2, pad_w // 2, channels // 4, 2, 2)
    latents = latents.permute(0, 3, 1, 4, 2, 5)
    latents = latents.reshape(batch_size, channels // 4, 1, pad_h, pad_w)

    # Un-normalize latents with VAE stats
    lat_dtype = next(vae.parameters()).dtype
    latents = latents.to(lat_dtype)

    mean = (
        torch.tensor(vae.config.latents_mean, device=latents.device, dtype=lat_dtype)
        .view(1, vae.config.z_dim, 1, 1, 1)
    )
    std = (
        torch.tensor(vae.config.latents_std, device=latents.device, dtype=lat_dtype)
        .view(1, vae.config.z_dim, 1, 1, 1)
    )
    latents_unnorm = latents * std + mean

    # Decode through VAE (differentiable!)
    decoded = vae.decode(latents_unnorm, return_dict=False)[0]
    if decoded.dim() == 5:
        decoded = decoded[:, :, 0]

    # Output is in [-1, 1]
    decoded = decoded.float().clamp(-1.0, 1.0)

    if out_size and (decoded.shape[-2] != out_size or decoded.shape[-1] != out_size):
        decoded = F.interpolate(decoded, size=(out_size, out_size), mode="bilinear", align_corners=False)

    return decoded


def img_to_tensor_norm(pil_img, out_size=256, device="cpu"):
    """Convert PIL image to [-1, 1] float tensor (1, 3, out_size, out_size)."""
    im = pil_img.convert("RGB").resize((out_size, out_size), Image.BILINEAR)
    arr = torch.from_numpy(np.asarray(im)).float() / 127.5 - 1.0
    return arr.permute(2, 0, 1).unsqueeze(0).to(device)


# ---------------------------------------------------------------------------
# 4. Diagnostic Visual Dump Panel
# ---------------------------------------------------------------------------
def save_sft_panel(cur_img, spatial_img, target_img, pred_tensor, prompt, path, p=256):
    """Save [current frame | spatial map | ground truth next | predicted next] panel."""
    # pred_tensor is (1, 3, H, W) in [-1, 1]
    pred_arr = pred_tensor.squeeze(0).detach().float().clamp(-1.0, 1.0)
    pred_arr = (pred_arr + 1.0) / 2.0 * 255.0
    pred_arr = pred_arr.byte().permute(1, 2, 0).cpu().numpy()
    pred_img = Image.fromarray(pred_arr)

    panel = Image.new("RGB", (4 * p + 20, p + 90), (17, 24, 33))
    draw = ImageDraw.Draw(panel)
    font = ImageFont.load_default()

    tiles = [
        (cur_img, "CURRENT FRAME"),
        (spatial_img, "SPATIAL CONDITIONING"),
        (target_img, "GROUND TRUTH NEXT"),
        (pred_img, "SFT PREDICTION"),
    ]

    for k, (im, label) in enumerate(tiles):
        x = 4 + k * (p + 4)
        panel.paste(im.convert("RGB").resize((p, p)), (x, 28))
        draw.text((x + 4, 8), label, fill=(220, 220, 220), font=font)

    short_prompt = prompt.replace("\n", " ")
    if len(short_prompt) > 200:
        short_prompt = short_prompt[:197] + "..."
    draw.text((8, p + 38), short_prompt, fill=(220, 220, 220), font=font)

    path.parent.mkdir(parents=True, exist_ok=True)
    panel.save(path)


def get_device_map(args):

    """Determine device mapping and transformer block sharding plan.

    Supports automatic topology detection or user-specified --device-map:
      - 3+ GPUs: text -> cuda:0, transformer -> cuda:1, vae -> cuda:2
      - 2 GPUs:  text -> cuda:0, transformer -> cuda:1, vae -> cuda:0
      - 1 GPU:   text -> cuda:0, transformer -> cuda:0, vae -> cuda:0
      - CPU:     all -> cpu
    Supports automatic topology detection or user-specified --device-map.
    Multi-GPU Balanced Block Sharding:
      - 3+ GPUs:
          • Text Encoder (Qwen2.5-VL 7B): cuda:0 (~14 GB)
          • Transformer Input + Blocks 00..14: cuda:0 (~10 GB weights + ~10 GB act -> Peak ~34 GB)
          • Transformer Blocks 15..39: cuda:1 (~16 GB weights + ~17 GB act -> Peak ~33 GB)
          • Transformer Blocks 40..59 + Output: cuda:2 (~13 GB weights + ~13 GB act)
          • VAE & LPIPS: cuda:2 (~16 GB decode act -> Peak ~42 GB)
      - 2 GPUs:
          • Text Encoder + Blocks 00..29: cuda:0 (Peak ~53 GB)
          • Blocks 30..59 + VAE & LPIPS: cuda:1 (Peak ~55 GB)
      - 1 GPU / CPU:
          • All modules on cuda:0 (or cpu)
    """
    if not torch.cuda.is_available():
        devices = {"text": "cpu", "transformer": "cpu", "transformer_out": "cpu", "vae": "cpu"}
        return devices, [(0, 59, "cpu")]

    num_gpus = torch.cuda.device_count()

    if getattr(args, "device_map", None):
        mapping = {}
        if "=" in args.device_map:
            for part in args.device_map.split(","):
                k, v = part.strip().split("=")
                k = k.strip().lower()
                v = v.strip()
                if not v.startswith("cuda:") and v != "cpu":
                    v = f"cuda:{v}"
                mapping[k] = v
        else:
            parts = [p.strip() for p in args.device_map.split(",")]
            if len(parts) >= 3:
                mapping = {"text": f"cuda:{parts[0]}", "transformer": f"cuda:{parts[1]}", "vae": f"cuda:{parts[2]}"}
            elif len(parts) == 2:
                mapping = {"text": f"cuda:{parts[0]}", "transformer": f"cuda:{parts[1]}", "vae": f"cuda:{parts[0]}"}
            elif len(parts) == 1:
                mapping = {"text": f"cuda:{parts[0]}", "transformer": f"cuda:{parts[0]}", "vae": f"cuda:{parts[0]}"}

        for key in ["text", "transformer", "vae"]:
            if key not in mapping:
                mapping[key] = "cuda:0"
        return mapping
        mapping["transformer_out"] = mapping.get("transformer_out", mapping["transformer"])
        return mapping, [(0, 59, mapping["transformer"])]

    if not torch.cuda.is_available():
        return {"text": "cpu", "transformer": "cpu", "vae": "cpu"}
    # If block sharding is explicitly disabled:
    if getattr(args, "no_block_sharding", False) or num_gpus <= 1:
        if num_gpus >= 3:
            devices = {"text": "cuda:0", "transformer": "cuda:1", "transformer_out": "cuda:1", "vae": "cuda:2"}
            return devices, [(0, 59, "cuda:1")]
        elif num_gpus == 2:
            devices = {"text": "cuda:0", "transformer": "cuda:1", "transformer_out": "cuda:1", "vae": "cuda:0"}
            return devices, [(0, 59, "cuda:1")]
        else:
            dev = "cuda:0" if num_gpus == 1 else "cpu"
            devices = {"text": dev, "transformer": dev, "transformer_out": dev, "vae": dev}
            return devices, [(0, 59, dev)]

    num_gpus = torch.cuda.device_count()
    # Multi-GPU Balanced Block Sharding:
    if num_gpus >= 3:
        devices = {
            "text": "cuda:0",
            "transformer": "cuda:0",
            "transformer_out": "cuda:2",
            "vae": "cuda:2",
        }
        block_plan = [
            (0, 14, "cuda:0"),
            (15, 39, "cuda:1"),
            (40, 59, "cuda:2"),
        ]
        return devices, block_plan

    elif num_gpus == 2:
        devices = {
            "text": "cuda:0",
            "transformer": "cuda:0",
            "transformer_out": "cuda:1",
            "vae": "cuda:1",
        }
        block_plan = [
            (0, 29, "cuda:0"),
            (30, 59, "cuda:1"),
        ]
        return devices, block_plan

    else:
        dev = "cuda:0" if num_gpus == 1 else "cpu"
        devices = {"text": dev, "transformer": dev, "transformer_out": dev, "vae": dev}
        return devices, [(0, 59, dev)]


# ---------------------------------------------------------------------------
# 5. Training Routine
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Fine-tune Qwen-Image-Edit-2511 for Hospital Engine.")

    # Data arguments
    parser.add_argument(
        "--bundle-dir",
        default=str(HERE.parent / "spatial-intel" / "game_datasets_bundle"),
        help="Path to game_datasets_bundle containing hospital folder",
    )
    parser.add_argument("--steps", type=int, default=1000, help="Total training steps")
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size per step (default: 1)")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate for AdamW")
    parser.add_argument("--lora-rank", type=int, default=16, help="LoRA rank")
    parser.add_argument("--lora-alpha", type=float, default=16.0, help="LoRA alpha")

    parser.add_argument(
        "--model-id",
        default=MODEL_ID,
        help="HF model ID or local directory path for Qwen-Image-Edit-2511 (default: Qwen/Qwen-Image-Edit-2511)",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        default=True,
        help="Force loading strictly from local cache without network access (default: True)",
    )
    parser.add_argument(
        "--online",
        action="store_false",
        dest="local_files_only",
        help="Allow online network requests to Hugging Face",
    )

    # Multi-GPU configuration
    parser.add_argument(
        "--device-map",
        default=None,
        help="Custom device map for multi-GPU sharding, e.g. '0,1,2' or 'text=cuda:0,transformer=cuda:1,vae=cuda:2' (default: auto-detected)",
    )
    parser.add_argument(
        "--no-block-sharding",
        action="store_true",
        default=False,
        help="Disable multi-GPU transformer block sharding (keeps entire transformer on a single GPU)",
    )
    parser.add_argument(
        "--gradient-checkpointing",
        action="store_true",
        default=False,
        help="Enable activation gradient checkpointing on the transformer to reduce VRAM",
    )
    parser.add_argument(
        "--resume",
        default=None,
        help="Path to LoRA checkpoint to resume from (or 'auto' to pick latest in --out)",
    )
    parser.add_argument(
        "--start-step",
        type=int,
        default=None,
        help="Starting step number when resuming (auto-detected if omitted)",
    )

    # Loss hyperparameters
    parser.add_argument(
        "--change-weight",
        type=float,
        default=20.0,
        help="Weight multiplier for pixels/latents that changed between frames (default: 20.0)",
    )
    parser.add_argument(
        "--lambda-lpips",
        type=float,
        default=1.0,
        help="Weight multiplier for LPIPS loss (total = L_MSE + lambda * L_LPIPS)",
    )
    parser.add_argument(
        "--latent-loss-type",
        choices=["clean", "velocity"],
        default="clean",
        help="Calculate MSE on implied clean latent x0_hat or flow velocity v_pred",
    )
    parser.add_argument(
        "--decode-res",
        type=int,
        default=256,
        help="Resolution to decode implied clean latent for LPIPS evaluation (keeps VRAM bounded)",
    )

    # Logging and evaluation
    parser.add_argument("--val-every", type=int, default=100, help="Run validation every N steps")
    parser.add_argument("--save-every", type=int, default=500, help="Save intermediate checkpoints")
    parser.add_argument("--dump-every", type=int, default=50, help="Save diagnostic visual panel every N steps")
    parser.add_argument("--dump-dir", default="runs/qwen_sft/samples", help="Directory to save visual dump panels")
    parser.add_argument("--out", default="runs/qwen_sft", help="Output directory for checkpoints and logs")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")

    args = parser.parse_args()

    # Enforce offline mode when local_files_only is set (prevents hanging on network calls)
    if args.local_files_only:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["DIFFUSERS_OFFLINE"] = "1"

    devices, block_plan = get_device_map(args)
    main_device = devices["transformer"]
    dtype = torch.bfloat16 if "cuda" in main_device else torch.float32

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    dump_dir = Path(args.dump_dir) if args.dump_dir else None
    if dump_dir:
        dump_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("Hospital Neural Engine — Qwen-Image-Edit-2511 Multi-GPU SFT")
    print(f"Available CUDA GPUs: {torch.cuda.device_count() if torch.cuda.is_available() else 0}")
    print("Device Topology (Balanced Component & Block Sharding):")
    print(f"  • Text Encoder (Qwen2.5-VL 7B) : {devices['text']}")
    print(f"  • Transformer (DiT + LoRA)     : {devices['transformer']}")
    print(f"  • VAE & LPIPS Perceptual Loss   : {devices['vae']}")
    print("  • Transformer DiT Sharding:")
    for start_b, end_b, b_dev in block_plan:
        print(f"      - Blocks {start_b:02d}..{end_b:02d} -> {b_dev}")
    print(f"Computation Dtype: {dtype}")
    print(f"Offline Mode (local_files_only): {args.local_files_only}")
    print(f"Gradient Checkpointing: {args.gradient_checkpointing}")
    print(f"Loss: L_MSE(latents, change_weight={args.change_weight}) + {args.lambda_lpips} * L_LPIPS")
    print("=" * 70)

    # 1. Load Dataset
    train_trans, val_trans, states = load_hospital_dataset(args.bundle_dir, val_frac=0.2, seed=args.seed)
    print(f"Loaded transitions: {len(train_trans):,} train | {len(val_trans):,} val")

    # Safe geometry loading
    bundle_geom_path = Path(args.bundle_dir) / "hospital" / "geometry.json"
    if bundle_geom_path.exists():
        geom = json.loads(bundle_geom_path.read_text())
    elif (ASSETS / "geometry.json").exists():
        geom = json.loads((ASSETS / "geometry.json").read_text())
    comp = Compositor()
    train_ds = HospitalTransitionDataset(train_trans, states, comp, geom, bundle_dir=args.bundle_dir)
    val_ds = HospitalTransitionDataset(val_trans, states, comp, geom, bundle_dir=args.bundle_dir)

    # 2. Load LPIPS Loss
    print(f"Initializing LPIPS perceptual loss on {devices['vae']}...")
    lpips_fn = None
    try:
        import lpips
        try:
            lpips_fn = lpips.LPIPS(net="alex").to(devices["vae"]).eval()
        except Exception as e:
            print(f"Notice: Pretrained AlexNet download unavailable ({e}). Using initialized AlexNet for LPIPS.")
            lpips_fn = lpips.LPIPS(net="alex", pnet_rand=True).to(devices["vae"]).eval()
        for p in lpips_fn.parameters():
            p.requires_grad_(False)
        print("LPIPS initialized (official lpips package).")
    except Exception as e:
        print(f"Notice: Standalone lpips package not found ({e}). Using built-in FallbackPerceptualLoss.")
        try:
            lpips_fn = FallbackPerceptualLoss(net="alex").to(devices["vae"])
            print("LPIPS initialized (built-in FallbackPerceptualLoss).")
        except Exception as e2:
            print(f"Warning: Could not initialize perceptual loss: {e2}. LPIPS will be skipped.")
            lpips_fn = None

    # 3. Load Qwen-Image-Edit-2511 Pipeline from Local Cache
    from diffusers import QwenImageEditPlusPipeline

    if args.local_files_only:
        print(f"Loading {args.model_id} pipeline strictly from local cache (local_files_only=True)...")
    else:
        print(f"Loading {args.model_id} pipeline...")

    try:
        pipe = QwenImageEditPlusPipeline.from_pretrained(
            args.model_id,
            torch_dtype=dtype,
            local_files_only=args.local_files_only,
        )
        print("Qwen pipeline successfully loaded from local cache!")
    except Exception as e:
        print(f"Error loading pipeline: {e}")
        if args.local_files_only:
            print("Tip: If your weights are stored in a custom folder, specify: --model-id /path/to/weights")
        raise
    pipe.set_progress_bar_config(disable=True)

    # Freeze VAE and Text Encoder
    pipe.vae.eval()
    for p in pipe.vae.parameters():
        p.requires_grad_(False)

    pipe.text_encoder.eval()
    for p in pipe.text_encoder.parameters():
        p.requires_grad_(False)

    # Distribute components across designated GPUs
    print("Distributing pipeline components across GPUs:")
    print(f"  --> pipe.text_encoder -> {devices['text']}")
    pipe.text_encoder.to(devices["text"])

    print(f"  --> pipe.vae          -> {devices['vae']}")
    pipe.vae.to(devices["vae"])

    print("  --> pipe.transformer block sharding across GPUs:")
    for start_b, end_b, b_dev in block_plan:
        print(f"      • Blocks {start_b:02d}..{end_b:02d} -> {b_dev}")
    shard_transformer_blocks(pipe.transformer, block_plan)

    if args.gradient_checkpointing:
        print("  --> Enabling gradient checkpointing on transformer...")
        pipe.transformer.enable_gradient_checkpointing()

    # 4. Inject LoRA into Diffusion Transformer
    print(f"Injecting LoRA adapters (rank={args.lora_rank}, alpha={args.lora_alpha})...")
    lora_params, count = inject_lora_into_transformer(
        pipe.transformer, rank=args.lora_rank, alpha=args.lora_alpha
    )
    print(f"Injected LoRA into {count} transformer layers. Trainable parameters: {sum(p.numel() for p in lora_params):,}")

    optimizer = torch.optim.AdamW(lora_params, lr=args.lr)

    # 5. Checkpoint Resume Logic
    start_step = 0
    log_records = []
    best_val_loss = float("inf")
    elapsed_offset = 0.0

    if args.resume:
        resume_target = args.resume.strip()
        resume_path = None
        if resume_target.lower() == "auto":
            # Auto-find the latest intermediate checkpoint or best checkpoint in out_dir
            step_ckpts = sorted(
                out_dir.glob("lora_step_*.pt"),
                key=lambda p: int(re.search(r"lora_step_(\d+)\.pt", p.name).group(1))
                if re.search(r"lora_step_(\d+)\.pt", p.name)
                else 0,
            )
            if step_ckpts:
                resume_path = step_ckpts[-1]
            elif (out_dir / "lora_best.pt").exists():
                resume_path = out_dir / "lora_best.pt"
            else:
                print(f"[Warning] --resume auto specified, but no checkpoints found in {out_dir}. Starting from scratch.")
        else:
            resume_path = Path(resume_target)
            if not resume_path.exists():
                raise FileNotFoundError(f"Specified resume checkpoint not found: {resume_path}")

        if resume_path and resume_path.exists():
            print(f"Loading checkpoint weights from: {resume_path} ...")
            loaded_tensors = load_lora_checkpoint(pipe.transformer, resume_path)
            print(f"  --> Successfully loaded {loaded_tensors} LoRA tensors.")

            # Infer starting step
            if args.start_step is not None:
                start_step = args.start_step
            else:
                m = re.search(r"lora_step_(\d+)\.pt", resume_path.name)
                if m:
                    start_step = int(m.group(1))
                else:
                    log_file = out_dir / "train_log.json"
                    if log_file.exists():
                        try:
                            old_logs = json.loads(log_file.read_text())
                            if old_logs and isinstance(old_logs, list):
                                start_step = old_logs[-1].get("step", 0) + 1
                        except Exception:
                            pass

            # Restore existing logs and timing if available
            log_file = out_dir / "train_log.json"
            if log_file.exists():
                try:
                    old_logs = json.loads(log_file.read_text())
                    if isinstance(old_logs, list):
                        log_records = [r for r in old_logs if r.get("step", 0) < start_step]
                        if log_records:
                            elapsed_offset = float(log_records[-1].get("elapsed_s", 0.0))
                            val_losses_logged = [r["val_mse"] for r in log_records if "val_mse" in r]
                            if val_losses_logged:
                                best_val_loss = min(val_losses_logged)
                except Exception as e:
                    print(f"Notice: Could not parse previous train_log.json: {e}")

            print(
                f"Resuming SFT training from step {start_step} / {args.steps} "
                f"(prior elapsed time: {elapsed_offset:.0f}s, best_val_loss: {best_val_loss:.4f})"
            )

    # 6. Training Loop
    print("\nStarting SFT Training Loop...")
    t0 = time.time()

    # Pre-configure dimensions aligned to multiples of 16 (pipe.vae_scale_factor * 2)
    sample_size = comp.ref.size
    mult = pipe.vae_scale_factor * 2  # 16
    cond_w = (sample_size[0] // mult) * mult  # 512
    cond_h = (sample_size[1] // mult) * mult  # 592
    print(f"Conditioning image dimensions aligned to 16: {cond_w}x{cond_h} (source ref: {sample_size[0]}x{sample_size[1]})")

    generator_vae = torch.Generator(device=devices["vae"])

    for step in range(start_step, args.steps):
        # Sample training example
        sample = train_ds[random.randint(0, len(train_ds) - 1)]

        cur_img = sample["cur_img"]
        spatial_img = sample["spatial_img"]
        target_img = sample["target_img"]
        prompt = sample["prompt"]

        # 1. Encode text & condition images with Qwen2.5-VL on text_device
        with torch.no_grad():
            prompt_embeds, prompt_embeds_mask = pipe.encode_prompt(
                prompt=prompt,
                image=[cur_img, spatial_img],
                device=devices["text"],
                num_images_per_prompt=1,
            )

            # 2. VAE prepare conditioning latents & clean target latent on vae_device
            cond_images = [
                pipe.image_processor.preprocess(cur_img, cond_h, cond_w).unsqueeze(2),
                pipe.image_processor.preprocess(spatial_img, cond_h, cond_w).unsqueeze(2),
            ]
            num_channels_latents = pipe.transformer.config.in_channels // 4
            _, image_latents = pipe.prepare_latents(
                cond_images,
                1,
                num_channels_latents,
                cond_h,
                cond_w,
                prompt_embeds.dtype,
                devices["vae"],
                generator_vae,
            )

            # Encode target next frame to clean target latent x0 on vae_device
            target_prep = pipe.image_processor.preprocess(target_img, cond_h, cond_w).unsqueeze(2)
            target_latent = pipe._encode_vae_image(target_prep.to(devices["vae"], dtype), generator_vae)
            t_lat_h, t_lat_w = target_latent.shape[-2:]
            x0 = pipe._pack_latents(target_latent, 1, num_channels_latents, t_lat_h, t_lat_w)

            # Encode current frame to latent z_cur for change weighting on vae_device
            cur_prep = pipe.image_processor.preprocess(cur_img, cond_h, cond_w).unsqueeze(2)
            cur_latent = pipe._encode_vae_image(cur_prep.to(devices["vae"], dtype), generator_vae)
            c_lat_h, c_lat_w = cur_latent.shape[-2:]
            z_cur = pipe._pack_latents(cur_latent, 1, num_channels_latents, c_lat_h, c_lat_w)

        # 3. Transfer latents & prompt embeddings to transformer input device
        trans_in_dev = devices["transformer"]
        prompt_embeds_trans = prompt_embeds.to(trans_in_dev, dtype=dtype)
        prompt_embeds_mask_trans = (
            prompt_embeds_mask.to(trans_in_dev) if prompt_embeds_mask is not None else None
        )
        image_latents_trans = image_latents.to(trans_in_dev, dtype=dtype)
        x0_trans = x0.to(trans_in_dev, dtype=dtype)
        z_cur_trans = z_cur.to(trans_in_dev, dtype=dtype)

        # 4. Flow Matching on transformer input device
        u = torch.randn(1, device=trans_in_dev, dtype=dtype)
        t = torch.sigmoid(u).clamp(min=1e-3, max=1.0)
        noise = torch.randn_like(x0_trans)

        # Flow interpolation: x_t = (1 - t) * x0 + t * noise
        xt = ((1.0 - t) * x0_trans + t * noise).to(dtype)
        v_target = (noise - x0_trans).to(dtype)

        # Diffusion Transformer forward pass (sharded across GPUs)
        latent_model_input = torch.cat([xt, image_latents_trans], dim=1).to(dtype)
        timestep_input = (t.expand(1) / 1000.0).to(dtype)

        img_shapes = [
            [
                (1, t_lat_h // 2, t_lat_w // 2),
                (1, c_lat_h // 2, c_lat_w // 2),
                (1, c_lat_h // 2, c_lat_w // 2),
            ]
        ]

        v_pred = pipe.transformer(
            hidden_states=latent_model_input,
            timestep=timestep_input,
            guidance=None,
            encoder_hidden_states_mask=prompt_embeds_mask_trans,
            encoder_hidden_states=prompt_embeds_trans,
            img_shapes=img_shapes,
            return_dict=False,
        )[0]
        v_pred = v_pred[:, : xt.size(1)]

        # Implied clean latent: x0_hat = xt - t * v_pred on transformer_out device
        out_dev = devices["transformer_out"]
        xt_out = xt.to(out_dev)
        t_out = t.to(out_dev)
        x0_hat = xt_out - t_out * v_pred

        # -------------------------------------------------------------------
        # LOSS 1: Change-weighted MSE on the Latents (on transformer_out device)
        # w = 1.0 + change_weight * |x0 - z_cur|
        # -------------------------------------------------------------------
        x0_out = x0.to(out_dev, dtype=dtype)
        z_cur_out = z_cur.to(out_dev, dtype=dtype)
        w_change = 1.0 + args.change_weight * (x0_out - z_cur_out).abs()
        if args.latent_loss_type == "clean":
            loss_mse = ((x0_hat - x0_out) ** 2 * w_change).mean()
        else:
            v_target_out = v_target.to(out_dev, dtype)
            loss_mse = ((v_pred - v_target_out) ** 2 * w_change).mean()

        # -------------------------------------------------------------------
        # LOSS 2: Differentiable VAE Decode -> LPIPS Perceptual Loss (on vae_device)
        # -------------------------------------------------------------------
        loss_lpips = torch.tensor(0.0, device=out_dev)
        pred_rgb = None
        if lpips_fn is not None and args.lambda_lpips > 0:
            # Transfer implied clean latent to vae_device (autograd graph remains connected via CopyBackward)
            x0_hat_vae = x0_hat.to(devices["vae"])
            pred_rgb = decode_latents_to_rgb(
                pipe.vae,
                x0_hat_vae,
                cond_h,
                cond_w,
                pipe.vae_scale_factor,
                out_size=args.decode_res,
            )
            target_rgb = img_to_tensor_norm(target_img, out_size=args.decode_res, device=devices["vae"])
            loss_lpips_vae = lpips_fn(pred_rgb, target_rgb).mean()
            loss_lpips = loss_lpips_vae.to(out_dev)

        # -------------------------------------------------------------------
        # OVERALL LOSS: L_MSE + lambda * L_LPIPS (on transformer_out device)
        # -------------------------------------------------------------------
        loss = loss_mse.float() + args.lambda_lpips * loss_lpips.float()

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
        optimizer.step()

        # Logging
        l_total_val = float(loss.detach())
        l_mse_val = float(loss_mse.detach())
        l_lpips_val = float(loss_lpips.detach())

        record = {
            "step": step,
            "loss_total": round(l_total_val, 4),
            "loss_mse": round(l_mse_val, 4),
            "loss_lpips": round(l_lpips_val, 4),
            "t": round(float(t), 3),
            "elapsed_s": round(time.time() - t0 + elapsed_offset, 1),
        }
        log_records.append(record)

        if step % 10 == 0 or step == args.steps - 1:
            print(
                f"[{step:4d}/{args.steps}] total={l_total_val:.4f} "
                f"mse={l_mse_val:.4f} lpips={l_lpips_val:.4f} "
                f"(t={record['t']:.2f}) {record['elapsed_s']:.0f}s",
                flush=True,
            )

        # Visual Dump
        if dump_dir and (step % args.dump_every == 0 or step == args.steps - 1):
            with torch.no_grad():
                if pred_rgb is None:
                    x0_hat_vae = x0_hat.to(devices["vae"])
                    pred_rgb = decode_latents_to_rgb(
                        pipe.vae,
                        x0_hat_vae,
                        cond_h,
                        cond_w,
                        pipe.vae_scale_factor,
                        out_size=args.decode_res,
                    )
                panel_path = dump_dir / f"step_{step:04d}_panel.png"
                save_sft_panel(cur_img, spatial_img, target_img, pred_rgb, prompt, panel_path)

        # Validation
        if step > 0 and (step % args.val_every == 0 or step == args.steps - 1):
            val_losses = []
            pipe.transformer.eval()
            with torch.no_grad():
                for v_idx in range(min(10, len(val_ds))):
                    val_sample = val_ds[v_idx]
                    v_cur = val_sample["cur_img"]
                    v_spatial = val_sample["spatial_img"]
                    v_tgt = val_sample["target_img"]
                    v_prompt = val_sample["prompt"]

                    # 1. Encode prompt on text_device
                    v_p_embeds, v_p_mask = pipe.encode_prompt(
                        prompt=v_prompt,
                        image=[v_cur, v_spatial],
                        device=devices["text"],
                        num_images_per_prompt=1,
                    )

                    # 2. Prepare latents on vae_device
                    v_cond_imgs = [
                        pipe.image_processor.preprocess(v_cur, cond_h, cond_w).unsqueeze(2),
                        pipe.image_processor.preprocess(v_spatial, cond_h, cond_w).unsqueeze(2),
                    ]
                    _, v_img_latents = pipe.prepare_latents(
                        v_cond_imgs,
                        1,
                        num_channels_latents,
                        cond_h,
                        cond_w,
                        v_p_embeds.dtype,
                        devices["vae"],
                        generator_vae,
                    )
                    v_prep_t = pipe.image_processor.preprocess(v_tgt, cond_h, cond_w).unsqueeze(2)
                    v_lat_t = pipe._encode_vae_image(v_prep_t.to(devices["vae"], dtype), generator_vae)
                    v_th, v_tw = v_lat_t.shape[-2:]
                    v_x0 = pipe._pack_latents(v_lat_t, 1, num_channels_latents, v_th, v_tw)

                    # 3. Transfer to transformer input device
                    trans_in_dev = devices["transformer"]
                    v_p_embeds_trans = v_p_embeds.to(trans_in_dev, dtype=dtype)
                    v_p_mask_trans = (
                        v_p_mask.to(trans_in_dev) if v_p_mask is not None else None
                    )
                    v_img_latents_trans = v_img_latents.to(trans_in_dev, dtype=dtype)
                    v_x0_trans = v_x0.to(trans_in_dev, dtype=dtype)

                    # Fixed t = 0.5 for deterministic validation evaluation
                    v_t = torch.tensor([0.5], device=trans_in_dev, dtype=dtype)
                    v_noise = torch.randn_like(v_x0_trans)
                    v_xt = ((1.0 - v_t) * v_x0_trans + v_t * v_noise).to(dtype)

                    v_model_in = torch.cat([v_xt, v_img_latents_trans], dim=1).to(dtype)
                    v_shapes = [
                        [
                            (1, v_th // 2, v_tw // 2),
                            (1, v_th // 2, v_tw // 2),
                            (1, v_th // 2, v_tw // 2),
                        ]
                    ]
                    v_pred = pipe.transformer(
                        hidden_states=v_model_in,
                        timestep=(v_t / 1000.0).to(dtype),
                        guidance=None,
                        encoder_hidden_states_mask=v_p_mask_trans,
                        encoder_hidden_states=v_p_embeds_trans,
                        img_shapes=v_shapes,
                        return_dict=False,
                    )[0]
                    v_pred = v_pred[:, : v_xt.size(1)]
                    out_dev = devices["transformer_out"]
                    v_xt_out = v_xt.to(out_dev)
                    v_t_out = v_t.to(out_dev)
                    v_x0_out = v_x0.to(out_dev, dtype=dtype)
                    v_x0_hat = v_xt_out - v_t_out * v_pred
                    val_losses.append(float(((v_x0_hat - v_x0_out) ** 2).mean()))

            pipe.transformer.train()
            val_mean = float(np.mean(val_losses))
            print(f"  --> [Validation @ {step}] model val_mse(x0)={val_mean:.4f}")
            if log_records:
                log_records[-1]["val_mse"] = round(val_mean, 4)
            if val_mean < best_val_loss:
                best_val_loss = val_mean
                save_lora_checkpoint(pipe.transformer, out_dir / "lora_best.pt")
                print(f"      * New best checkpoint saved to {out_dir}/lora_best.pt")

        # Periodic checkpoint
        if args.save_every and step > 0 and step % args.save_every == 0:
            save_lora_checkpoint(pipe.transformer, out_dir / f"lora_step_{step}.pt")

        # Save training logs
        (out_dir / "train_log.json").write_text(json.dumps(log_records, indent=2))

    # Save final checkpoint
    save_lora_checkpoint(pipe.transformer, out_dir / "lora_final.pt")
    print(f"\nTraining Complete! Final LoRA adapter saved to: {out_dir}/lora_final.pt")


if __name__ == "__main__":
    main()
