"""Hospital Neural Engine — Fine-Tuned Qwen-Image-Edit-2511 Benchmark.

Runs the SAME scripted MDP sequence as benchmark.py / benchmark_qwen_spatial.py,
evaluating the FINE-TUNED Qwen-Image-Edit-2511 model (LoRA adapter) trained via qwen_sft.py.

For every valid transition:
    1. MDP applies the scripted action.
    2. The clean frame representing the state BEFORE that action is built
       with the same Compositor used by benchmark.py.
    3. The SAME spatial heatmap used during SFT training is built from
       the transition effects and geometry.json.
    4. The heatmap is converted to an RGB image (R=from-cell, G=to-cell).
    5. The fine-tuned Qwen model receives [current_frame, spatial_conditioning, prompt]
       and generates the predicted next frame.
    6. The ground-truth next frame is composited from post-action MDP state to
       compute quantitative reconstruction metrics (MSE, PSNR) against the prediction.

Features:
    - Auto-detects the fine-tuned LoRA checkpoint (lora_best.pt / lora_final.pt).
    - Supports both spatial conditioning (default, matching SFT training) and
      raw single-image prompt.
    - Saves 4-panel diagnostic visual panels:
      [CURRENT FRAME | SPATIAL HEATMAP | FINE-TUNED QWEN | GROUND TRUTH TARGET]
    - Computes both latency/throughput (ms/frame, FPS) and quality (MSE, PSNR).
    - Defaults to local_files_only / offline mode for safe execution on cluster nodes.

Usage:
    python benchmark_qwen_ft.py --frames 15 --warmup 3 --dump runs/qwen_ft_samples
"""

import argparse
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "model"))
sys.path.insert(0, str(HERE / "model" / "diamond_src"))

# Prevent CUDA memory fragmentation
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageDraw, ImageFont

from play import HospitalMDP, Compositor, ASSETS
from rich_wm import build_heatmap

try:
    from benchmark_metrics import compute_ssim, PerceptualEvaluator, print_benchmark_table, CLIPIQAEvaluator
except ImportError:
    class CLIPIQAEvaluator:
        def __init__(self, device="cpu", model_name="openai/clip-vit-base-patch32"):
            self.backend = "disabled"
        def compute_clip_iqa(self, img):
            return 0.0
    # Inline fallback if run standalone without benchmark_metrics.py
    def compute_ssim(pred_img, target_img, device="cpu", window_size=11, sigma=1.5):
        if pred_img.size != target_img.size:
            pred_img = pred_img.resize(target_img.size, Image.Resampling.LANCZOS)
        p = torch.from_numpy(np.asarray(pred_img.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
        t = torch.from_numpy(np.asarray(target_img.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
        if "cuda" in str(device) and torch.cuda.is_available():
            p, t = p.to(device), t.to(device)
        coords = torch.arange(window_size, dtype=p.dtype, device=p.device) - window_size // 2
        g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
        g = (g / g.sum()).unsqueeze(0)
        kernel = (g.t() @ g).unsqueeze(0).unsqueeze(0).repeat(p.size(1), 1, 1, 1)
        mu_x = F.conv2d(p, kernel, padding=window_size // 2, groups=p.size(1))
        mu_y = F.conv2d(t, kernel, padding=window_size // 2, groups=p.size(1))
        mu_x_sq, mu_y_sq, mu_xy = mu_x.pow(2), mu_y.pow(2), mu_x * mu_y
        s_x_sq = F.conv2d(p * p, kernel, padding=window_size // 2, groups=p.size(1)) - mu_x_sq
        s_y_sq = F.conv2d(t * t, kernel, padding=window_size // 2, groups=p.size(1)) - mu_y_sq
        s_xy = F.conv2d(p * t, kernel, padding=window_size // 2, groups=p.size(1)) - mu_xy
        c1, c2 = 0.01 ** 2, 0.03 ** 2
        ssim_map = ((2 * mu_xy + c1) * (2 * s_xy + c2)) / ((mu_x_sq + mu_y_sq + c1) * (s_x_sq + s_y_sq + c2))
        return float(ssim_map.mean().item())

    class PerceptualEvaluator:
        def __init__(self, device="cpu"):
            self.device = device
            self.loss_fn = None
            try:
                import lpips
                try:
                    self.loss_fn = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
                except Exception:
                    self.loss_fn = lpips.LPIPS(net="alex", pnet_rand=True, verbose=False).to(device).eval()
            except Exception:
                self.loss_fn = None
        @torch.inference_mode()
        def compute_lpips(self, pred_img, target_img):
            if self.loss_fn is None:
                return 0.0
            if pred_img.size != target_img.size:
                pred_img = pred_img.resize(target_img.size, Image.Resampling.LANCZOS)
            p = (torch.from_numpy(np.asarray(pred_img.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0).to(self.device)
            t = (torch.from_numpy(np.asarray(target_img.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0).to(self.device)
            return float(self.loss_fn(p, t).mean().item())

    def print_benchmark_table(timed_records, title="BENCHMARK EVALUATION"):
        if not timed_records:
            return
        times = [r["elapsed_ms"] for r in timed_records]
        ssims = [r["ssim"] for r in timed_records]
        lpipss = [r["lpips"] for r in timed_records]
        col_w = 78
        print("\n" + "=" * col_w)
        print(f"{title.center(col_w)}")
        print("=" * col_w)
        print(f" {'Frame':^7} | {'Action':^8} | {'Key':^7} | {'Time (ms)':^12} | {'SSIM':^10} | {'LPIPS':^10}")
        print("-" * col_w)
        for rec in timed_records:
            print(f" {rec['frame']:^7d} | {rec.get('action_name','MOVE'):^8} | {rec.get('key_used',''):^7} | {rec['elapsed_ms']:>11.1f}  | {rec['ssim']:>9.4f}  | {rec['lpips']:>9.4f}")
        print("-" * col_w)
        print(f" {'MEAN':^7} | {'':^8} | {'':^7} | {np.mean(times):>11.1f}  | {np.mean(ssims):>9.4f}  | {np.mean(lpipss):>9.4f}")
        print("=" * col_w + "\n")


MODEL_ID = "Qwen/Qwen-Image-Edit-2511"
DEFAULT_STEPS = 40
DEFAULT_TRUE_CFG = 4.0
DEFAULT_GUIDANCE = 1.0


# ---------------------------------------------------------------------------
# 1. Scripted Walk & Device Utilities
# ---------------------------------------------------------------------------
def scripted_walk(n):
    """Scripted sequence designed to trigger valid Space actions on patient cells."""
    base = [
        # Warmup frames (0, 1, 2): reach patient cell
        "D", "W", "D",
        # Timed frame 0: Space on (3, 2) [SPACE #1]
        "Space",
        # Timed frames 1..3: move to patient cell (2, 2)
        "W", "A", "S",
        # Timed frame 4: Space on (2, 2) [SPACE #2]
        "Space",
        # Timed frames 5..9: move out and return to (3, 2)
        "W", "D", "S", "D", "A",
        # Timed frame 10: Space on (3, 2) [SPACE #3]
        "Space",
        # Timed frames 11..19: explore wider ward tiles
        "W", "W", "A", "A", "S", "D", "S", "D", "W", "A",
        # Extra buffer
        "S", "D", "W", "A",
    ]
    out = []
    while len(out) < n:
        out += base
    return out[:n]


def device_info(device):
    info = {
        "platform": platform.platform(),
        "torch": torch.__version__,
        "device": device,
    }
    if "cuda" in device and torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info.update(
            name=p.name,
            total_mem_gb=round(p.total_memory / 1e9, 1),
            capability=f"{p.major}.{p.minor}",
            cuda=torch.version.cuda,
            gpu_count=torch.cuda.device_count(),
        )
    else:
        info["name"] = platform.processor() or "cpu"
    return info


def get_player_object(comp):
    """Find the player object name used by the Compositor."""
    return next((o for o in comp.pos if "player" in o.lower()), "player")


# ---------------------------------------------------------------------------
# 2. Prompt & Spatial Conditioning (Identical to SFT Training)
# ---------------------------------------------------------------------------
def make_prompt(comp, effects, spatial=True):
    """Convert the MDP transition into a natural-language Qwen prompt."""
    moved = effects.get("moved_player")

    if moved:
        src = tuple(moved["from"])
        dst = tuple(moved["to"])
        dx = dst[0] - src[0]
        dy = dst[1] - src[1]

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

        sprite = get_player_object(comp)

        if spatial:
            return (
                f"Move the {sprite} sprite {direction} from grid coordinates "
                f"{src} to grid coordinates {dst}. "
                "The second input image is the spatial conditioning map. "
                "In that map, the red channel marks the source/from grid cell "
                "and the green channel marks the destination/to grid cell. "
                "Use it only to determine the exact spatial location of the "
                "requested change. Do not reproduce the heatmap or its colors "
                "in the output. Keep the entire board, all other sprites, their "
                "positions, the background, and the HUD unchanged. Only make "
                "the requested movement."
            )
        else:
            return (
                f"Move the {sprite} sprite {direction} from grid coordinates "
                f"{src} to grid coordinates {dst}. "
                "Keep the entire board, all other sprites, their positions, "
                "the background, and the HUD unchanged. Only make the requested "
                "movement."
            )

    target = effects.get("target")
    if target:
        target_pos = comp.pos.get(target)
        if spatial:
            return (
                f"Treat the {target} at grid coordinates "
                f"{tuple(target_pos) if target_pos is not None else 'its current position'}. "
                "The second input image is the spatial conditioning map. "
                "Use it only as positional guidance if it contains spatial "
                "information; do not reproduce the heatmap or its colors. "
                "Keep the board and all sprites unchanged except for the visual "
                "effect of completing this action. Update the HUD only as required "
                "by the action."
            )
        else:
            return (
                f"Treat the {target} at grid coordinates "
                f"{tuple(target_pos) if target_pos is not None else 'its current position'}. "
                "Keep the board and all sprites unchanged except for the visual "
                "effect of completing this action. Update the HUD only as required "
                "by the action."
            )

    return (
        "Apply the game action represented by this transition. "
        "Keep the board, sprites, background, and HUD unchanged except for "
        "the exact effect of the action."
    )


def load_spatial_geometry():
    """Load geometry definition used for spatial heatmap construction."""
    bundle_geom_path = HERE.parent / "spatial-intel" / "game_datasets_bundle" / "hospital" / "geometry.json"
    if bundle_geom_path.exists():
        return json.loads(bundle_geom_path.read_text())
    geom_asset = ASSETS / "geometry.json"
    if geom_asset.exists():
        return json.loads(geom_asset.read_text())
    return None


def heatmap_to_image(heatmap, size):
    """Convert (2, H, W) heatmap to an RGB conditioning image."""
    hm = heatmap.detach().float().cpu().numpy()

    from_cell = Image.fromarray(
        (np.clip(hm[0], 0.0, 1.0) * 255.0).astype(np.uint8)
    ).resize(size, Image.Resampling.BILINEAR)

    to_cell = Image.fromarray(
        (np.clip(hm[1], 0.0, 1.0) * 255.0).astype(np.uint8)
    ).resize(size, Image.Resampling.BILINEAR)

    rgb = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    rgb[..., 0] = np.asarray(from_cell)
    rgb[..., 1] = np.asarray(to_cell)
    return Image.fromarray(rgb, mode="RGB")


def build_spatial_conditioning(effects, geom, size):
    """Build the spatial heatmap used during SFT training."""
    if geom is None:
        rgb = np.zeros((size[1], size[0], 3), dtype=np.uint8)
        return Image.fromarray(rgb, mode="RGB"), torch.zeros((2, 128, 128))
    heatmap = build_heatmap(geom, effects, "cpu")
    return heatmap_to_image(heatmap, size), heatmap


def build_clean_input(comp, mdp, effects, act_id):
    """Same pre-action clean-frame construction used by benchmark.py."""
    moved = effects.get("moved_player")
    if moved:
        fx = moved["from"]
        px, py = fx[0], fx[1]
    else:
        px, py = mdp.px, mdp.py

    ints = [
        mdp.ints[0] - (1 if act_id == 4 else 0),
        mdp.ints[1],
        mdp.ints[2],
        mdp.ints[3] - (1 if act_id == 4 else 0),
    ]
    return comp.frame(px, py, ints)


# ---------------------------------------------------------------------------
# 3. LoRA Module & Checkpoint Loading (Matching qwen_sft.py)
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

        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

        self.base_layer.weight.requires_grad_(False)
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad_(False)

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


def find_default_checkpoint():
    """Auto-locate the best or final fine-tuned LoRA checkpoint."""
    search_paths = [
        HERE / "runs" / "qwen_sft_hospital" / "lora_best.pt",
        HERE / "runs" / "qwen_sft_hospital" / "lora_final.pt",
        HERE / "runs" / "qwen_sft" / "lora_best.pt",
        HERE / "runs" / "qwen_sft" / "lora_final.pt",
        Path("runs/qwen_sft_hospital/lora_best.pt"),
        Path("runs/qwen_sft_hospital/lora_final.pt"),
        Path("runs/qwen_sft/lora_best.pt"),
        Path("runs/qwen_sft/lora_final.pt"),
    ]
    for p in search_paths:
        if p.exists():
            return p

    # Fallback to any recent .pt in runs
    for base in [HERE / "runs", Path("runs")]:
        if base.exists():
            pts = sorted(base.rglob("lora_*.pt"), key=lambda f: f.stat().st_mtime, reverse=True)
            if pts:
                return pts[0]
    return None


# ---------------------------------------------------------------------------
# 4. Fine-Tuned Qwen Renderer
# ---------------------------------------------------------------------------
class QwenFTRenderer:
    def __init__(
        self,
        device="cuda",
        lora_path=None,
        lora_rank=16,
        lora_alpha=16.0,
        model_id=MODEL_ID,
        num_inference_steps=DEFAULT_STEPS,
        true_cfg_scale=DEFAULT_TRUE_CFG,
        guidance_scale=DEFAULT_GUIDANCE,
        local_files_only=True,
        device_map=None,
        sampler="flow",
    ):
        from diffusers import QwenImageEditPlusPipeline

        self.device = device
        self.num_inference_steps = num_inference_steps
        self.true_cfg_scale = true_cfg_scale
        self.guidance_scale = guidance_scale
        self.sampler = sampler

        if local_files_only:
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
            os.environ["DIFFUSERS_OFFLINE"] = "1"

        dtype = torch.bfloat16 if ("cuda" in str(device) if device else torch.cuda.is_available()) else torch.float32

        load_kwargs = {
            "torch_dtype": dtype,
            "local_files_only": local_files_only,
        }
        if device_map:
            load_kwargs["device_map"] = device_map

        print(f"Loading Qwen-Image-Edit-2511 base pipeline from {model_id}...")
        self.pipeline = QwenImageEditPlusPipeline.from_pretrained(model_id, **load_kwargs)

        # Inject and load fine-tuned LoRA weights
        if lora_path is not None:
            print(f"Injecting LoRA adapters (rank={lora_rank}, alpha={lora_alpha})...")
            lora_params, count = inject_lora_into_transformer(
                self.pipeline.transformer,
                rank=lora_rank,
                alpha=lora_alpha,
            )
            print(f"Injected LoRA into {count} transformer layers. Parameters: {sum(p.numel() for p in lora_params):,}")

            print(f"Loading fine-tuned LoRA checkpoint from: {lora_path} ...")
            loaded = load_lora_checkpoint(self.pipeline.transformer, Path(lora_path))
            print(f"Successfully loaded {loaded} LoRA weight tensors into transformer!")
        else:
            print("Notice: No LoRA checkpoint provided. Running BASE Qwen model.")

        if not device_map and device:
            print(f"Moving pipeline to device {device}...")
            self.pipeline.to(device)

        self.sampler = getattr(self, "sampler", "flow")
        self.pipeline.set_progress_bar_config(disable=False)
        print("Pipeline initialization complete.")

    @torch.inference_mode()
    def render_flow(self, image, prompt, spatial_conditioning=None, seed=0):
        """Native Flow Matching Euler sampler matching qwen_sft.py training conditions."""
        exec_dev = self.device if self.device else "cuda"
        dtype = self.pipeline.transformer.dtype
        generator = torch.Generator(device=exec_dev).manual_seed(seed)

        mult = self.pipeline.vae_scale_factor * 2  # 16
        cond_w = (image.size[0] // mult) * mult     # 512
        cond_h = (image.size[1] // mult) * mult     # 592

        # 1. Encode prompt & condition images
        images_list = [image, spatial_conditioning] if spatial_conditioning is not None else [image]
        prompt_embeds, prompt_embeds_mask = self.pipeline.encode_prompt(
            prompt=prompt,
            image=images_list,
            device=exec_dev,
            num_images_per_prompt=1,
        )

        # 2. VAE prepare conditioning latents
        cond_images = [
            self.pipeline.image_processor.preprocess(image, cond_h, cond_w).unsqueeze(2),
        ]
        if spatial_conditioning is not None:
            cond_images.append(
                self.pipeline.image_processor.preprocess(spatial_conditioning, cond_h, cond_w).unsqueeze(2)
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

        # 3. Shape & RoPE setup matching training
        t_lat_h = cond_h // self.pipeline.vae_scale_factor
        t_lat_w = cond_w // self.pipeline.vae_scale_factor
        img_shapes = [
            [
                (1, t_lat_h // 2, t_lat_w // 2),
                (1, t_lat_h // 2, t_lat_w // 2),
            ]
        ]
        if spatial_conditioning is not None:
            img_shapes[0].append((1, t_lat_h // 2, t_lat_w // 2))

        # 4. Start from random Gaussian noise at t = 1.0
        shape = (1, num_channels_latents, t_lat_h, t_lat_w)
        noise = torch.randn(shape, generator=generator, device=exec_dev, dtype=dtype)
        xt = self.pipeline._pack_latents(noise, 1, num_channels_latents, t_lat_h, t_lat_w)

        num_steps = max(1, self.num_inference_steps)
        timesteps = torch.linspace(1.0, 0.0, num_steps + 1, device=exec_dev, dtype=dtype)

        # 5. Flow-matching Euler integration with exact training timestep scaling
        for k in range(num_steps):
            t_curr = timesteps[k]
            t_next = timesteps[k + 1]
            dt = t_curr - t_next

            latent_model_input = torch.cat([xt, image_latents], dim=1).to(dtype)
            # Timestep scaling exactly matching training (t / 1000.0)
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

        # 6. Decode final clean latents with VAE
        result = decode_latents_to_rgb(
            self.pipeline.vae,
            xt,
            cond_h,
            cond_w,
            scale_factor=self.pipeline.vae_scale_factor,
        )

        if result.size != image.size:
            result = result.resize(image.size, Image.Resampling.LANCZOS)

        return result

    @torch.inference_mode()
    def render_pipeline(self, image, prompt, spatial_conditioning=None, seed=0):
        """Diffusers pipeline sampler with corrected resolution and disabled CFG."""
        exec_dev = self.device if self.device else "cuda"
        generator = torch.Generator(device=exec_dev).manual_seed(seed)

        mult = self.pipeline.vae_scale_factor * 2
        cond_w = (image.size[0] // mult) * mult
        cond_h = (image.size[1] // mult) * mult

        images_in = [image, spatial_conditioning] if spatial_conditioning is not None else [image]

        inputs = {
            "image": images_in,
            "prompt": prompt,
            "generator": generator,
            "true_cfg_scale": 1.0,
            "negative_prompt": None,
            "height": cond_h,
            "width": cond_w,
            "num_inference_steps": self.num_inference_steps,
            "guidance_scale": self.guidance_scale,
            "num_images_per_prompt": 1,
        }

        output = self.pipeline(**inputs)
        result = output.images[0]

        if result.size != image.size:
            result = result.resize(image.size, Image.Resampling.LANCZOS)

        return result

    def render(self, image, prompt, spatial_conditioning=None, seed=0):
        if getattr(self, "sampler", "flow") == "flow":
            return self.render_flow(image, prompt, spatial_conditioning, seed)
        else:
            return self.render_pipeline(image, prompt, spatial_conditioning, seed)


def decode_latents_to_rgb(vae, latents, height, width, scale_factor=8):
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


# ---------------------------------------------------------------------------
# 5. Diagnostic Panels & Metrics
# ---------------------------------------------------------------------------
def compute_metrics(
    pred_img: Image.Image,
    target_img: Image.Image,
    device: str = "cpu",
    perceptual_eval=None,
    clip_eval=None,
):
    """Compute MSE, PSNR (dB), SSIM, LPIPS, and CLIP-IQA between generated and ground-truth target images."""
    if pred_img.size != target_img.size:
        pred_img = pred_img.resize(target_img.size, Image.Resampling.LANCZOS)
    p = np.asarray(pred_img.convert("RGB"), dtype=np.float32) / 255.0
    t = np.asarray(target_img.convert("RGB"), dtype=np.float32) / 255.0
    mse = float(np.mean((p - t) ** 2))
    psnr = float(10.0 * np.log10(1.0 / (mse + 1e-10)))
    ssim_val = compute_ssim(pred_img, target_img, device=device)
    lpips_val = perceptual_eval.compute_lpips(pred_img, target_img) if perceptual_eval is not None else 0.0
    clip_pred = clip_eval.compute_clip_iqa(pred_img) if clip_eval is not None else 0.0
    clip_gt = clip_eval.compute_clip_iqa(target_img) if clip_eval is not None else 0.0
    return {
        "mse": round(mse, 5),
        "psnr": round(psnr, 2),
        "ssim": round(ssim_val, 4),
        "lpips": round(lpips_val, 4),
        "clip_iqa_pred": round(clip_pred, 4),
        "clip_iqa_gt": round(clip_gt, 4),
    }


def save_diagnostic_panel(
    cur_img: Image.Image,
    pred_img: Image.Image,
    target_img: Image.Image,
    prompt: str,
    path: Path,
    spatial_img: Image.Image = None,
    metrics: dict = None,
    p: int = 280,
):
    """Save multi-panel comparison [CURRENT | SPATIAL | FINE-TUNED | GROUND TRUTH]."""
    cur_img = cur_img.convert("RGB")
    pred_img = pred_img.convert("RGB")
    target_img = target_img.convert("RGB")

    if spatial_img is not None:
        spatial_img = spatial_img.convert("RGB")
        images = [cur_img, spatial_img, pred_img, target_img]
        labels = ["1. CURRENT FRAME", "2. SPATIAL HEATMAP", "3. FINE-TUNED QWEN", "4. GROUND TRUTH"]
    else:
        images = [cur_img, pred_img, target_img]
        labels = ["1. CURRENT FRAME", "2. FINE-TUNED QWEN", "3. GROUND TRUTH"]

    n_images = len(images)
    panel_w = n_images * p + (n_images + 1) * 4
    panel_h = p + 95

    panel = Image.new("RGB", (panel_w, panel_h), (17, 24, 33))
    draw = ImageDraw.Draw(panel)
    font = ImageFont.load_default()

    for k, (im, label) in enumerate(zip(images, labels)):
        x = 4 + k * (p + 4)
        panel.paste(im.resize((p, p)), (x, 26))
        draw.text((x + 4, 8), label, fill=(220, 220, 220), font=font)

    # Prompt text
    short_prompt = prompt.replace("\n", " ")
    if len(short_prompt) > 160:
        short_prompt = short_prompt[:157] + "..."
    draw.text((8, p + 36), short_prompt, fill=(200, 200, 200), font=font)

    # Metrics text
    if metrics:
        m_text = (
            f"Quality vs GT:  SSIM = {metrics.get('ssim', 0.0):.4f}  |  LPIPS = {metrics.get('lpips', 0.0):.4f}  |  "
            f"CLIP-IQA (Pred={metrics.get('clip_iqa_pred', 0.0):.4f}, GT={metrics.get('clip_iqa_gt', 0.0):.4f})  |  "
            f"PSNR = {metrics.get('psnr', 0.0):.1f} dB  |  MSE = {metrics.get('mse', 0.0):.5f}"
        )
        draw.text((8, p + 62), m_text, fill=(100, 230, 120), font=font)

    panel.save(path)


# ---------------------------------------------------------------------------
# 6. Main Benchmark Driver
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Benchmark Fine-Tuned Qwen-Image-Edit-2511 on Hospital Environment")

    ap.add_argument("--lora", "--lora-path", dest="lora_path", default=None, help="Path to fine-tuned LoRA checkpoint (auto-detected if omitted)")
    ap.add_argument("--lora-rank", type=int, default=16, help="LoRA rank (default: 16)")
    ap.add_argument("--lora-alpha", type=float, default=16.0, help="LoRA alpha (default: 16.0)")
    ap.add_argument("--no-lora", action="store_true", default=False, help="Run base Qwen model without LoRA")

    ap.add_argument("--frames", type=int, default=15, help="Number of timed frames (default: 15)")
    ap.add_argument("--warmup", type=int, default=3, help="Number of discarded warmup frames (default: 3)")
    ap.add_argument("--steps", type=int, default=DEFAULT_STEPS, help="Diffusion inference steps (default: 40)")
    ap.add_argument("--true-cfg", type=float, default=DEFAULT_TRUE_CFG, help="Qwen true_cfg_scale (default: 4.0)")
    ap.add_argument("--guidance", type=float, default=DEFAULT_GUIDANCE, help="Qwen guidance_scale (default: 1.0)")

    ap.add_argument("--spatial", action="store_true", default=True, help="Use spatial conditioning heatmap (matching SFT) (default: True)")
    ap.add_argument("--no-spatial", dest="spatial", action="store_false", help="Disable spatial conditioning heatmap")

    ap.add_argument("--model-id", default=MODEL_ID, help=f"HF model ID or local path (default: {MODEL_ID})")
    ap.add_argument("--local-files-only", action="store_true", default=True, help="Force loading strictly from local cache (default: True)")
    ap.add_argument("--online", dest="local_files_only", action="store_false", help="Allow online network requests")

    ap.add_argument("--device", default=None, help="Device to run on (cuda, cuda:0, cpu) (default: auto)")
    ap.add_argument("--device-map", default=None, help="Accelerate device map, e.g. 'auto' for multi-GPU sharding")

    ap.add_argument(
        "--sampler",
        choices=["flow", "pipeline"],
        default="flow",
        help="Inference sampler: 'flow' (native flow-matching Euler matching SFT training, default) or 'pipeline' (Diffusers)",
    )
    ap.add_argument("--dump", default=None, metavar="DIR", help="Directory to save input, output, ground truth & panel images")
    ap.add_argument("--out", default=None, help="Path to write timing and accuracy results JSON")
    ap.add_argument("--seed", type=int, default=0, help="Base random seed")

    args = ap.parse_args()

    # Determine execution device
    device = args.device
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    info = device_info(device)

    # Auto-detect LoRA checkpoint if not explicitly provided
    lora_path = args.lora_path
    if not args.no_lora:
        if lora_path is None:
            lora_path = find_default_checkpoint()
            if lora_path:
                print(f"Auto-detected fine-tuned LoRA checkpoint: {lora_path}")
            else:
                print("Notice: No LoRA checkpoint auto-detected. Specify via --lora-path if available.")
    else:
        lora_path = None

    print("=" * 75)
    print("Hospital Neural Engine — Fine-Tuned Qwen-Image-Edit-2511 Benchmark")
    print(f"Base Model:     {args.model_id}")
    print(f"LoRA Adapter:   {lora_path if lora_path else 'None (Base Model)'}")
    print(f"Device:         {info['name']} ({device})")
    if "cuda" in device and torch.cuda.is_available():
        print(f"                {info.get('total_mem_gb', 0)} GB VRAM, {info.get('gpu_count', 1)} GPU(s)")
    print(f"Spatial Map:    {args.spatial}")
    print(f"Steps:          {args.steps}  |  True CFG: {args.true_cfg}  |  Guidance: {args.guidance}")
    print(f"Sampler:        {args.sampler}")
    print(f"Offline Mode:   {args.local_files_only}")
    print("=" * 75)

    if args.dump:
        dump_dir = Path(args.dump)
        dump_dir.mkdir(parents=True, exist_ok=True)
    else:
        dump_dir = None

    comp = Compositor()
    geom = load_spatial_geometry()

    renderer = QwenFTRenderer(
        device=device,
        lora_path=lora_path,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        model_id=args.model_id,
        num_inference_steps=args.steps,
        true_cfg_scale=args.true_cfg,
        guidance_scale=args.guidance,
        local_files_only=args.local_files_only,
        device_map=args.device_map,
        sampler=args.sampler,
    )

    print("Initializing Perceptual Evaluator (LPIPS)...")
    perceptual_eval = PerceptualEvaluator(device=device)
    print(f"Perceptual Evaluator ready: {perceptual_eval.backend}")

    print("Initializing CLIP-IQA Evaluator...")
    clip_eval = CLIPIQAEvaluator(device=device)
    print(f"CLIP-IQA Evaluator ready: {clip_eval.backend}")

    keys = scripted_walk(args.frames + args.warmup)
    mdp = HospitalMDP()

    results = {
        "model": args.model_id,
        "lora_checkpoint": str(lora_path) if lora_path else None,
        "device": info,
        "frames": args.frames,
        "warmup": args.warmup,
        "steps": args.steps,
        "true_cfg_scale": args.true_cfg,
        "guidance_scale": args.guidance,
        "spatial_conditioning": args.spatial,
        "frames_detail": [],
    }

    timed_times = []
    timed_records = []
    mses = []
    psnrs = []
    i = 0

    print("\nExecuting scripted walkthrough...")

    for original_key in keys:
        key_used = original_key
        res = mdp.step(key_used)

        if res is None:
            res = mdp.step("D")
            if res is not None:
                key_used = "D"
            else:
                res = mdp.step("W")
                if res is not None:
                    key_used = "W"
                else:
                    res = mdp.step("A")
                    if res is not None:
                        key_used = "A"

        if res is None:
            continue

        act_id, effects = res

        # 1. Pre-action frame
        clean_in = build_clean_input(comp, mdp, effects, act_id)

        # 2. Ground-truth target frame (post-action)
        target_img = comp.frame(mdp.px, mdp.py, mdp.ints)

        # 3. Prompt & Spatial Conditioning
        prompt = make_prompt(comp, effects, spatial=args.spatial)
        spatial_img = None
        if args.spatial:
            spatial_img, _ = build_spatial_conditioning(effects, geom, clean_in.size)

        if "cuda" in device and torch.cuda.is_available():
            torch.cuda.synchronize()

        t0 = time.perf_counter()

        output = renderer.render(
            clean_in,
            prompt=prompt,
            spatial_conditioning=spatial_img,
            seed=args.seed + i,
        )

        if "cuda" in device and torch.cuda.is_available():
            torch.cuda.synchronize()

        elapsed = time.perf_counter() - t0

        is_warmup = i < args.warmup

        # Compute reconstruction quality metrics against ground truth (MSE, PSNR, SSIM, LPIPS, CLIP-IQA)
        metrics = compute_metrics(
            output,
            target_img,
            device=device,
            perceptual_eval=perceptual_eval,
            clip_eval=clip_eval,
        )

        moved = effects.get("moved_player")
        if moved:
            transition = {
                "from": list(moved["from"]),
                "to": list(moved["to"]),
            }
            act_name = "MOVE"
        else:
            transition = {
                "target": effects.get("target"),
                "int_changes": effects.get("int_changes", {}),
            }
            act_name = "TREAT" if (key_used == "Space" or effects.get("target") == "patient") else f"ACT_{act_id}"

        frame_info = {
            "frame": i,
            "warmup": is_warmup,
            "action_name": act_name,
            "requested_key": original_key,
            "key_used": key_used,
            "action_id": act_id,
            "transition": transition,
            "prompt": prompt,
            "elapsed_ms": round(elapsed * 1000.0, 2),
            "metrics": metrics,
        }

        results["frames_detail"].append(frame_info)

        if not is_warmup:
            timed_times.append(elapsed)
            mses.append(metrics["mse"])
            psnrs.append(metrics["psnr"])
            timed_records.append({
                "frame": i,
                "action_name": act_name,
                "key_used": key_used,
                "elapsed_ms": round(elapsed * 1000.0, 2),
                "ssim": metrics["ssim"],
                "lpips": metrics["lpips"],
                "clip_iqa_pred": metrics["clip_iqa_pred"],
                "clip_iqa_gt": metrics["clip_iqa_gt"],
            })

        # Diagnostic dumps
        if dump_dir is not None:
            clean_in.save(dump_dir / f"frame_{i:03d}_input.png")
            output.save(dump_dir / f"frame_{i:03d}_output.png")
            target_img.save(dump_dir / f"frame_{i:03d}_target.png")
            if spatial_img is not None:
                spatial_img.save(dump_dir / f"frame_{i:03d}_spatial_conditioning.png")

            save_diagnostic_panel(
                cur_img=clean_in,
                pred_img=output,
                target_img=target_img,
                prompt=prompt,
                path=dump_dir / f"frame_{i:03d}_panel.png",
                spatial_img=spatial_img,
                metrics=metrics,
            )
            (dump_dir / f"frame_{i:03d}_prompt.txt").write_text(prompt)

        tag = "warmup" if is_warmup else "timed "
        moved_text = ""
        if moved:
            moved_text = f" {tuple(moved['from'])}->{tuple(moved['to'])}"

        print(
            f"[{tag}] frame {i:2d}  "
            f"key={key_used:<5} act={act_id} "
            f"{moved_text:<18} "
            f"{elapsed * 1000:7.0f} ms  "
            f"SSIM={metrics['ssim']:.4f}  LPIPS={metrics['lpips']:.4f}  "
            f"CLIP-IQA (Pred={metrics['clip_iqa_pred']:.4f} GT={metrics['clip_iqa_gt']:.4f})  "
            f"(MSE={metrics['mse']:.5f} PSNR={metrics['psnr']:.1f} dB)",
            flush=True,
        )

        i += 1
        if i >= args.frames + args.warmup:
            break

    # 1. Print formatted per-frame evaluation table
    if timed_records:
        print_benchmark_table(timed_records, title="FINE-TUNED QWEN BENCHMARK")

    # 2. Summary report
    if timed_times:
        vals_ms = np.asarray(timed_times) * 1000.0
        summary = {
            "n_timed": len(timed_times),
            "mean_ms": round(float(vals_ms.mean()), 2),
            "p50_ms": round(float(np.percentile(vals_ms, 50)), 2),
            "p90_ms": round(float(np.percentile(vals_ms, 90)), 2),
            "std_ms": round(float(vals_ms.std()), 2),
            "fps": round(float(1000.0 / vals_ms.mean()), 3),
            "mean_ssim": round(float(np.mean([r["ssim"] for r in timed_records])), 4),
            "mean_lpips": round(float(np.mean([r["lpips"] for r in timed_records])), 4),
            "mean_clip_iqa_pred": round(float(np.mean([r["clip_iqa_pred"] for r in timed_records])), 4),
            "mean_clip_iqa_gt": round(float(np.mean([r["clip_iqa_gt"] for r in timed_records])), 4),
            "mean_mse": round(float(np.mean(mses)), 5),
            "mean_psnr_db": round(float(np.mean(psnrs)), 2),
        }
        results["summary"] = summary

        print("=" * 78)
        print(f"Throughput:         {summary['fps']:.3f} FPS  |  Latency: {summary['mean_ms']:.1f} ms/frame")
        print(f"Mean SSIM:          {summary['mean_ssim']:.4f}     |  Mean LPIPS: {summary['mean_lpips']:.4f}")
        print(f"Mean CLIP-IQA:      Pred = {summary['mean_clip_iqa_pred']:.4f}  |  GT = {summary['mean_clip_iqa_gt']:.4f}")
        print(f"Reconstruction:     Mean MSE = {summary['mean_mse']:.5f}  |  Mean PSNR = {summary['mean_psnr_db']:.2f} dB")
        print("=" * 78)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2))
        print(f"-> Wrote benchmark results to: {args.out}")


if __name__ == "__main__":
    main()
