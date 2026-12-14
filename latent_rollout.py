"""Hospital Neural Engine — Closed-Loop Latent-Space Autoregressive Rollouts.

Evaluates multi-step closed-loop autoregressive rollouts directly in LATENT space
using the DIAMOND rich-diffusion UNet + Qwen VAE:

Key Difference from rollouts.py:
1. Step 0 (Initial step):
   - Encodes the clean initial simulator frame S_0 once to latent z_0 using the Qwen VAE.
2. Step t >= 0:
   - Denoises the next latent z_{t+1} from z_t directly in latent space.
   - Decodes z_{t+1} back to an RGB image at EVERY step for evaluation metrics (SSIM, LPIPS),
     diagnostic panels, and animated GIFs.
   - For the next step t+1:
     - Uses z_{t+1} DIRECTLY as the input latent for the denoiser.
     - NEVER re-encodes the lossy decoded RGB image back through the VAE encoder.
   - This isolates the true diffusion model performance and eliminates compounding
     VAE quantization / round-trip error.

Deliverables (saved to dump directory, default: runs/rollouts_latent):
- step_00_initial_state_gt.png
- step_XX_pred.png, step_XX_gt.png, step_XX_panel.png (4-panel comparison)
- rollout_prediction.gif, rollout_ground_truth.gif, rollout_side_by_side.gif
- rollouts_latent.json (telemetry and metrics)
- Terminal summary table with step-by-step SSIM, LPIPS, MSE, and compounding drift analysis.

Usage:
    python latent_rollout.py --frames 10 --dump runs/rollouts_latent --out runs/rollouts_latent.json
"""

import argparse
import json
import math
import os
import platform
import sys
import time
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "model"))
sys.path.insert(0, str(HERE / "model" / "diamond_src"))

# Prevent CUDA memory fragmentation
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

# Simulator & Assets
from play import HospitalMDP, Compositor, ASSETS, CKPT, SIGMA
from latent_wm import load_vae, encode, decode
from rich_wm import make_rich_denoiser, RichFeatures, build_heatmap
from models.diffusion.diffusion_sampler import DiffusionSampler, DiffusionSamplerConfig

# Metrics and Evaluation helpers
try:
    from benchmark_metrics import (
        compute_ssim,
        PerceptualEvaluator,
        print_benchmark_table,
    )
except ImportError:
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
            self.backend = "disabled"
            self.loss_fn = None
            try:
                import lpips
                try:
                    self.loss_fn = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
                except Exception:
                    self.loss_fn = lpips.LPIPS(net="alex", pnet_rand=True, verbose=False).to(device).eval()
                self.backend = "lpips (alex)"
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
        col_w = 78
        print("\n" + "=" * col_w)
        print(f" {title.center(col_w - 2)} ")
        print("=" * col_w)
        print(f"{'Step':<6}{'Action':<8}{'Key':<6}{'Latency (ms)':<15}{'SSIM (↑)':<12}{'LPIPS (↓)':<12}")
        print("-" * col_w)
        for r in timed_records:
            f_idx = r.get("frame", r.get("step", 0))
            act = r.get("action_name", "")
            key = r.get("key_used", "")
            lat_ms = f"{r.get('elapsed_ms', 0.0):.1f}"
            ssim_str = f"{r.get('ssim', 0.0):.4f}"
            lpips_str = f"{r.get('lpips', 0.0):.4f}"
            print(f"{f_idx:<6}{act:<8}{key:<6}{lat_ms:<15}{ssim_str:<12}{lpips_str:<12}")
        print("=" * col_w + "\n")


def sync(device):
    """Enforces rigorous CUDA synchronization for accurate timing."""
    if "cuda" in str(device) and torch.cuda.is_available():
        torch.cuda.synchronize()


def device_info(device):
    info = {
        "platform": platform.platform(),
        "torch": torch.__version__,
        "device": str(device),
    }
    if "cuda" in str(device) and torch.cuda.is_available():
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


# ---------------------------------------------------------------------------
# 1. Latent-Space World Model Renderer
# ---------------------------------------------------------------------------
class LatentWorldModelRenderer:
    """Headless wrapper around DIAMOND rich-diffusion UNet + Qwen VAE operating in LATENT space.

    Decodes the predicted latent back to an RGB image at every step (for evaluation
    metrics and visualization), but feeds the predicted latent directly into the
    next step's denoiser, completely eliminating compounding VAE roundtrip errors.
    """

    def __init__(self, device: str = "cuda", denoise_steps: int = 20, ckpt_path: Optional[Path] = None):
        self.device = device
        self.denoise_steps = denoise_steps

        print("Loading Qwen VAE...")
        self.dtype = torch.bfloat16 if ("cuda" in str(device) and torch.cuda.is_available()) else torch.float32
        self.vae = load_vae(device=device, dtype=self.dtype)

        print("Initializing Rich Features vocabulary...")
        self.rf = RichFeatures.__new__(RichFeatures)
        self._init_rf()

        self.geom = json.loads((ASSETS / "geometry.json").read_text())

        print("Building rich denoiser UNet...")
        self.net = make_rich_denoiser(
            device,
            5,
            len(self.rf.targets),
            len(self.rf.hud_keys),
            cond_channels=512,
            sigma_data=SIGMA,
        )

        resolved_ckpt = Path(ckpt_path) if ckpt_path else CKPT
        print(f"Loading denoiser weights from: {resolved_ckpt}")
        try:
            state = torch.load(resolved_ckpt, map_location=device, weights_only=True)
        except Exception:
            state = torch.load(resolved_ckpt, map_location=device)
        self.net.load_state_dict(state)
        self.net.eval()

        print(f"Configuring diffusion sampler ({denoise_steps} denoising steps)...")
        self.sampler = DiffusionSampler(
            self.net,
            DiffusionSamplerConfig(
                num_steps_denoising=denoise_steps,
                sigma_min=2e-3,
                sigma_max=20,
                rho=7,
                order=1,
            ),
        )
        print("Latent world model initialization complete.")

    def _init_rf(self):
        trans = [json.loads(l) for l in open(ASSETS / "transitions.jsonl")]
        self.rf.actions = sorted({t["action_name"] for t in trans})
        self.rf.targets = sorted({t["target"] for t in trans if t["target"]}) + ["<none>"]
        keys = set()
        for t in trans:
            keys |= set(t["effects"].get("int_changes", {}).keys())
        self.rf.hud_keys = sorted(keys) + ["<none>"]
        self.rf.a2i = {a: i for i, a in enumerate(self.rf.actions)}
        self.rf.t2i = {t: i for i, t in enumerate(self.rf.targets)}
        self.rf.h2i = {h: i for i, h in enumerate(self.rf.hud_keys)}

    def _set_cond(self, effects: dict):
        self.net.heatmap = build_heatmap(self.geom, effects, self.device).unsqueeze(0)
        ic = effects.get("int_changes", {})
        hud_key, hud_delta = "<none>", 0.0
        for k, (a, b) in ic.items():
            hud_key, hud_delta = k, float(b - a)
            if k != "total_score":
                break
        tgt = self.rf.t2i.get(effects.get("target") or "<none>", self.rf.t2i["<none>"])
        self.net.inner_model.rich = dict(
            target=torch.tensor([tgt], device=self.device),
            hud=torch.tensor([self.rf.h2i.get(hud_key, self.rf.h2i["<none>"])], device=self.device),
            hud_delta=torch.tensor([hud_delta], device=self.device, dtype=torch.float32),
        )

    @torch.no_grad()
    def encode_frame(self, img: Image.Image) -> torch.Tensor:
        """Encodes an RGB PIL image into normalized continuous latent (1, 16, 128, 128)."""
        return encode(self.vae, img, 1024, self.device, dtype=self.dtype)

    @torch.no_grad()
    def decode_latent(self, lat: torch.Tensor, target_size: Optional[Tuple[int, int]] = None) -> Image.Image:
        """Decodes latent (1, 16, 128, 128) to RGB PIL image, resizing to target_size if provided."""
        decoded = decode(self.vae, lat, dtype=self.dtype)
        if target_size is not None and decoded.size != target_size:
            decoded = decoded.resize(target_size, Image.Resampling.LANCZOS)
        return decoded

    @torch.no_grad()
    def render_step(
        self,
        curr_latent: torch.Tensor,
        action_id: int,
        effects: dict,
        target_size: Optional[Tuple[int, int]] = None,
        seed: int = 0,
    ) -> Tuple[torch.Tensor, Image.Image, np.ndarray]:
        """Runs one diffusion step directly from curr_latent.

        Returns:
            nxt_latent:  Predicted next latent tensor (1, 16, 128, 128)
            decoded_img: Decoded PIL RGB image (for metrics and visual deliverables)
            heatmap_np:  Spatial heatmap numpy array (2, 128, 128)
        """
        # Ensure shape (1, 1, 16, 128, 128) for temporal dimension T=1
        lat_in = curr_latent.unsqueeze(1) if curr_latent.dim() == 4 else curr_latent

        # Setup conditioning
        self._set_cond(effects)

        # Diffusion denoising
        act = torch.tensor([[action_id]], device=self.device)
        torch.manual_seed(seed)
        nxt_latent = self.sampler.sample(lat_in, act)[0]  # shape (1, 16, 128, 128)

        # Decode predicted latent back to RGB image at EVERY step
        decoded_img = self.decode_latent(nxt_latent, target_size=target_size)

        heatmap_np = self.net.heatmap[0].detach().float().cpu().numpy()
        return nxt_latent, decoded_img, heatmap_np


# ---------------------------------------------------------------------------
# 2. Action Trajectory Construction & Validation
# ---------------------------------------------------------------------------
def scripted_walk(n=20):
    """Generates an action sequence from the game's native control keys."""
    cycle = ["D", "D", "W", "W", "A", "A", "S", "S", "Space"]
    return (cycle * ((n // len(cycle)) + 2))[:n]


def build_valid_trajectory(
    mdp: HospitalMDP,
    comp: Compositor,
    n_steps: int = 10,
    action_keys: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """Builds and validates an action sequence where every step has both
    a current ground-truth frame and a next ground-truth frame.
    """
    mdp.reset()
    s0_frame = comp.frame(mdp.px, mdp.py, mdp.ints)

    if action_keys is None:
        candidate_keys = scripted_walk(n_steps + 10)
    else:
        candidate_keys = list(action_keys)

    trajectory = []
    curr_frame = s0_frame
    idx = 0

    for original_key in candidate_keys:
        if len(trajectory) >= n_steps:
            break

        key_used = original_key
        state_before = {
            "px": mdp.px,
            "py": mdp.py,
            "ints": list(mdp.ints),
        }

        res = mdp.step(key_used)
        if res is None:
            # Fallback search matching benchmark.py
            for fallback_key in ["D", "W", "A", "S"]:
                res = mdp.step(fallback_key)
                if res is not None:
                    key_used = fallback_key
                    break

        if res is None:
            continue

        act_id, effects = res
        state_after = {
            "px": mdp.px,
            "py": mdp.py,
            "ints": list(mdp.ints),
        }

        # Build ground-truth frame after this action
        gt_next_frame = comp.frame(mdp.px, mdp.py, mdp.ints)

        moved = effects.get("moved_player")
        if moved:
            act_name = "MOVE"
            transition_desc = f"{tuple(moved['from'])} -> {tuple(moved['to'])}"
        elif effects.get("target") or key_used == "Space":
            act_name = "TREAT"
            target_obj = effects.get("target", "patient")
            transition_desc = f"treat {target_obj} at ({mdp.px}, {mdp.py})"
        else:
            act_name = f"ACT_{act_id}"
            transition_desc = f"action {act_id}"

        trajectory.append({
            "step": idx,
            "key": key_used,
            "original_key": original_key,
            "act_id": act_id,
            "action_name": act_name,
            "transition_desc": transition_desc,
            "effects": effects,
            "state_before": state_before,
            "state_after": state_after,
            "gt_current": curr_frame,
            "gt_next": gt_next_frame,
        })

        curr_frame = gt_next_frame
        idx += 1

    mdp.reset()
    return trajectory


# ---------------------------------------------------------------------------
# 3. Metrics & Visual Diagnostics
# ---------------------------------------------------------------------------
def compute_step_metrics(
    pred_img: Image.Image,
    target_img: Image.Image,
    device: str = "cpu",
    perceptual_eval: Optional[PerceptualEvaluator] = None,
) -> Dict[str, float]:
    """Computes SSIM, LPIPS, MSE, and PSNR between predicted and GT frames."""
    if pred_img.size != target_img.size:
        pred_img = pred_img.resize(target_img.size, Image.Resampling.LANCZOS)

    p = np.asarray(pred_img.convert("RGB"), dtype=np.float32) / 255.0
    t = np.asarray(target_img.convert("RGB"), dtype=np.float32) / 255.0

    mse = float(np.mean((p - t) ** 2))
    psnr = float(10.0 * np.log10(1.0 / (mse + 1e-10)))
    ssim_val = compute_ssim(pred_img, target_img, device=device)
    lpips_val = perceptual_eval.compute_lpips(pred_img, target_img) if perceptual_eval is not None else 0.0

    return {
        "ssim": round(ssim_val, 4),
        "lpips": round(lpips_val, 4),
        "mse": round(mse, 5),
        "psnr": round(psnr, 2),
    }


def heatmap_to_image(hm: np.ndarray, size: Tuple[int, int]) -> Image.Image:
    """Converts (2, 128, 128) heatmap array to RGB Image (Red=from, Green=to)."""
    from_c = Image.fromarray((np.clip(hm[0], 0, 1) * 255).astype(np.uint8)).resize(size, Image.Resampling.BILINEAR)
    to_c = Image.fromarray((np.clip(hm[1], 0, 1) * 255).astype(np.uint8)).resize(size, Image.Resampling.BILINEAR)
    rgb = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    rgb[..., 0] = np.asarray(from_c)
    rgb[..., 1] = np.asarray(to_c)
    return Image.fromarray(rgb)


def save_rollout_panel(
    input_img: Image.Image,
    pred_img: Image.Image,
    target_img: Image.Image,
    heatmap_np: np.ndarray,
    path: Path,
    step_idx: int = 0,
    action_name: str = "MOVE",
    key_used: str = "",
    desc: str = "",
    metrics: Optional[Dict[str, float]] = None,
    is_autoregressive: bool = True,
    p: int = 280,
):
    """Saves a 4-panel visual comparison:
    [INPUT (t) | SPATIAL HEATMAP | AUTOREGRESSIVE PRED (t+1) | GROUND TRUTH (t+1)]
    """
    input_img = input_img.convert("RGB")
    pred_img = pred_img.convert("RGB")
    target_img = target_img.convert("RGB")
    spatial_img = heatmap_to_image(heatmap_np, (p, p))

    input_label = f"1. PREV PRED (t={step_idx})" if (is_autoregressive and step_idx > 0) else f"1. CLEAN INPUT (t=0)"
    pred_label = f"3. LATENT ROLLOUT PRED (t={step_idx + 1})" if is_autoregressive else f"3. MODEL PRED (t={step_idx + 1})"
    gt_label = f"4. GROUND TRUTH (t={step_idx + 1})"

    images = [input_img, spatial_img, pred_img, target_img]
    labels = [input_label, "2. SPATIAL HEATMAP", pred_label, gt_label]

    n_images = len(images)
    panel_w = n_images * p + (n_images + 1) * 4
    panel_h = p + 90

    panel = Image.new("RGB", (panel_w, panel_h), (18, 24, 32))
    draw = ImageDraw.Draw(panel)
    font = ImageFont.load_default()

    for k, (im, label) in enumerate(zip(images, labels)):
        x = 4 + k * (p + 4)
        panel.paste(im.resize((p, p)), (x, 26))
        draw.text((x + 4, 8), label, fill=(220, 220, 220), font=font)

    status_str = f"Step {step_idx:02d} | Action: {action_name} ({key_used}) | Transition: {desc}"
    if metrics:
        metrics_str = (
            f"Quality vs Ground Truth:  SSIM = {metrics['ssim']:.4f}  |  LPIPS = {metrics['lpips']:.4f}  |  "
            f"PSNR = {metrics['psnr']:.1f} dB  |  MSE = {metrics['mse']:.5f}"
        )
    else:
        metrics_str = ""

    draw.text((8, p + 34), status_str, fill=(255, 215, 0), font=font)
    draw.text((8, p + 56), metrics_str, fill=(100, 240, 140), font=font)

    panel.save(path)


def make_side_by_side_frame(
    pred_img: Image.Image,
    gt_img: Image.Image,
    step_idx: int,
    action_name: str,
    key_used: str,
    ssim_val: float,
    lpips_val: float,
    mode_tag: str = "Latent Autoregressive Prediction",
) -> Image.Image:
    """Builds a 2-up composite frame [Model Prediction | Ground Truth] with an info banner."""
    target_w, target_h = 360, 420
    p_resized = pred_img.resize((target_w, target_h), Image.Resampling.BILINEAR).convert("RGB")
    g_resized = gt_img.resize((target_w, target_h), Image.Resampling.BILINEAR).convert("RGB")

    banner_h = 44
    total_w = target_w * 2 + 12
    total_h = target_h + banner_h + 8

    comp = Image.new("RGB", (total_w, total_h), (14, 18, 24))
    draw = ImageDraw.Draw(comp)
    font = ImageFont.load_default()

    # Paste images
    comp.paste(p_resized, (4, banner_h + 4))
    comp.paste(g_resized, (target_w + 8, banner_h + 4))

    # Draw banner
    title = f"Step {step_idx:02d}: {action_name} ({key_used}) | SSIM: {ssim_val:.4f} | LPIPS: {lpips_val:.4f}"
    draw.text((8, 6), title, fill=(255, 230, 80), font=font)
    draw.text((8, 24), f"Left: {mode_tag}", fill=(130, 200, 255), font=font)
    draw.text((target_w + 12, 24), "Right: Simulator Ground Truth", fill=(130, 255, 160), font=font)

    return comp


def export_trajectory_gifs(
    pred_frames: List[Image.Image],
    gt_frames: List[Image.Image],
    side_by_side_frames: List[Image.Image],
    dump_dir: Path,
    fps: float = 2.0,
):
    """Exports animated GIFs of the trajectory."""
    duration_ms = int(1000.0 / max(0.1, fps))

    if pred_frames:
        pred_frames[0].save(
            dump_dir / "rollout_prediction.gif",
            save_all=True,
            append_images=pred_frames[1:],
            duration=duration_ms,
            loop=0,
        )

    if gt_frames:
        gt_frames[0].save(
            dump_dir / "rollout_ground_truth.gif",
            save_all=True,
            append_images=gt_frames[1:],
            duration=duration_ms,
            loop=0,
        )

    if side_by_side_frames:
        side_by_side_frames[0].save(
            dump_dir / "rollout_side_by_side.gif",
            save_all=True,
            append_images=side_by_side_frames[1:],
            duration=duration_ms,
            loop=0,
        )


# ---------------------------------------------------------------------------
# 4. Main Driver
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description="Latent-Space Closed-Loop Autoregressive Rollouts for Hospital Neural Engine"
    )

    # Rollout parameters
    ap.add_argument("--frames", "--horizon", "--rollout-steps", type=int, default=10, dest="frames",
                    help="Rollout trajectory length (number of actions) (default: 10)")
    ap.add_argument("--actions", type=str, default=None,
                    help="Optional comma-separated action sequence (e.g. 'D,W,D,Space,W,A,S,Space')")
    ap.add_argument("--mode", choices=["autoregressive", "teacher_forcing"], default="autoregressive",
                    help="Feedback mode: 'autoregressive' (closed-loop in latent space) or 'teacher_forcing' (default: autoregressive)")

    # Model settings
    ap.add_argument("--steps", "--denoise-steps", type=int, default=20, dest="steps",
                    help="Diffusion denoising steps per frame (default: 20)")
    ap.add_argument("--ckpt", default=str(CKPT),
                    help=f"Path to denoiser weights (default: {CKPT})")
    ap.add_argument("--device", default=None,
                    help="Device to run on (cuda, cuda:0, cpu) (default: auto)")
    ap.add_argument("--seed", type=int, default=0,
                    help="Base random seed")

    # Output & Diagnostics
    ap.add_argument("--dump", default="runs/rollouts_latent", metavar="DIR",
                    help="Directory to save per-step images, diagnostic panels, and trajectory GIFs (default: runs/rollouts_latent)")
    ap.add_argument("--out", default="runs/rollouts_latent.json", metavar="FILE",
                    help="Path to save detailed JSON telemetry results (default: runs/rollouts_latent.json)")
    ap.add_argument("--gif-fps", type=float, default=2.0,
                    help="Framerate for trajectory animated GIFs (default: 2.0)")

    args = ap.parse_args()

    # Determine execution device
    device = args.device
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    info = device_info(device)

    is_autoregressive = (args.mode == "autoregressive")

    print("=" * 78)
    print("HOSPITAL NEURAL ENGINE — LATENT-SPACE AUTOREGRESSIVE ROLLOUT")
    print("=" * 78)
    print(f"Architecture:    DIAMOND Rich-Diffusion UNet + Qwen VAE")
    print(f"Rollout Pipeline: Pure Latent Autoregression (Decode every step, Never re-encode)")
    print(f"Checkpoint:      {args.ckpt}")
    print(f"Device:          {info['name']} ({device})")
    if "cuda" in str(device) and torch.cuda.is_available():
        print(f"                 {info.get('total_mem_gb', 0)} GB VRAM, {info.get('gpu_count', 1)} GPU(s)")
    print(f"Rollout Horizon: {args.frames} actions")
    print(f"Feedback Mode:   {'AUTOREGRESSIVE (Closed-Loop, Previous Latent -> Next Step)' if is_autoregressive else 'TEACHER-FORCING (Open-Loop, Ground Truth Frame -> Input)'}")
    print(f"Denoise Steps:   {args.steps}")
    print("=" * 78)

    # Initialize environment and renderer
    comp = Compositor()
    mdp = HospitalMDP()

    # Parse custom actions if given
    custom_keys = None
    if args.actions:
        custom_keys = [k.strip() for k in args.actions.split(",") if k.strip()]

    print("\nValidating action sequence and extracting simulator ground truths...")
    trajectory = build_valid_trajectory(mdp, comp, n_steps=args.frames, action_keys=custom_keys)

    print(f"\nConstructed valid trajectory of {len(trajectory)} steps:")
    for step in trajectory:
        print(f"  Step {step['step']:02d}: key={step['key']:<5} act={step['act_id']} | "
              f"({step['state_before']['px']},{step['state_before']['py']}) -> "
              f"({step['state_after']['px']},{step['state_after']['py']}) | {step['transition_desc']}")

    # Setup dump directory
    dump_dir = None
    if args.dump:
        dump_dir = Path(args.dump)
        dump_dir.mkdir(parents=True, exist_ok=True)
        print(f"\nDiagnostic dumps and GIFs will be saved to: {dump_dir}")

    # Initialize Perceptual Evaluator (LPIPS)
    print("\nInitializing Perceptual Evaluator (LPIPS)...")
    perceptual_eval = PerceptualEvaluator(device=device)
    print(f"Perceptual Evaluator ready: {perceptual_eval.backend}")

    # Load World Model Renderer
    print("\nLoading Latent World Model Renderer (DIAMOND UNet + Qwen VAE)...")
    renderer = LatentWorldModelRenderer(
        device=device,
        denoise_steps=args.steps,
        ckpt_path=Path(args.ckpt),
    )

    # Start rollout
    print("\n" + "=" * 78)
    print("STARTING LATENT TRAJECTORY ROLLOUT")
    print("=" * 78)

    # Step 0 initial simulator frame
    current_display_frame = trajectory[0]["gt_current"]
    orig_size = current_display_frame.size

    # Encode Step 0 clean ground-truth frame ONCE into latent space
    current_latent = renderer.encode_frame(current_display_frame)

    rollout_records = []
    timed_records_for_table = []
    pred_frames_list = []
    gt_frames_list = []
    side_by_side_list = []

    if dump_dir is not None:
        current_display_frame.save(dump_dir / "step_00_initial_state_gt.png")

    for t, step in enumerate(trajectory):
        step_idx = step["step"]
        key_used = step["key"]
        act_id = step["act_id"]
        act_name = step["action_name"]
        effects = step["effects"]
        desc = step["transition_desc"]
        gt_next_frame = step["gt_next"]

        # Render next step in LATENT space and decode back to image
        sync(device)
        t0 = time.perf_counter()

        pred_latent, pred_next_frame, heatmap_np = renderer.render_step(
            current_latent,
            action_id=act_id,
            effects=effects,
            target_size=orig_size,
            seed=args.seed + t,
        )

        sync(device)
        elapsed = time.perf_counter() - t0
        elapsed_ms = round(elapsed * 1000.0, 1)

        # Quantitative quality metrics vs TRUE simulator ground truth
        metrics = compute_step_metrics(
            pred_next_frame,
            gt_next_frame,
            device=device,
            perceptual_eval=perceptual_eval,
        )

        # Live step log
        source_label = f"Latent(t={t})" if (is_autoregressive and t > 0) else "GT_Lat(t=0)"
        print(
            f"[Step {t:02d}/{len(trajectory)-1:02d}] "
            f"Input: {source_label:<14} | "
            f"Act: {act_name:<5} ({key_used:<5}) | "
            f"Time: {elapsed_ms:7.1f} ms | "
            f"SSIM: {metrics['ssim']:.4f} | "
            f"LPIPS: {metrics['lpips']:.4f} | "
            f"PSNR: {metrics['psnr']:.1f} dB",
            flush=True,
        )

        # Save step telemetry
        step_record = {
            "step": t,
            "action_name": act_name,
            "key_used": key_used,
            "action_id": act_id,
            "transition": desc,
            "input_source": source_label,
            "elapsed_ms": elapsed_ms,
            "metrics": metrics,
        }
        rollout_records.append(step_record)
        timed_records_for_table.append({
            "frame": t,
            "action_name": act_name,
            "key_used": key_used,
            "elapsed_ms": elapsed_ms,
            "ssim": metrics["ssim"],
            "lpips": metrics["lpips"],
        })

        # Diagnostic dumps
        pred_frames_list.append(pred_next_frame)
        gt_frames_list.append(gt_next_frame)

        side_frame = make_side_by_side_frame(
            pred_img=pred_next_frame,
            gt_img=gt_next_frame,
            step_idx=t,
            action_name=act_name,
            key_used=key_used,
            ssim_val=metrics["ssim"],
            lpips_val=metrics["lpips"],
            mode_tag="Latent Autoregressive Pred" if is_autoregressive else "Teacher-Forced Prediction",
        )
        side_by_side_list.append(side_frame)

        if dump_dir is not None:
            pred_next_frame.save(dump_dir / f"step_{t:02d}_pred.png")
            gt_next_frame.save(dump_dir / f"step_{t:02d}_gt.png")

            save_rollout_panel(
                input_img=current_display_frame,
                pred_img=pred_next_frame,
                target_img=gt_next_frame,
                heatmap_np=heatmap_np,
                path=dump_dir / f"step_{t:02d}_panel.png",
                step_idx=t,
                action_name=act_name,
                key_used=key_used,
                desc=desc,
                metrics=metrics,
                is_autoregressive=is_autoregressive,
            )

        # CLOSED-LOOP LATENT AUTOREGRESSIVE UPDATE:
        # Pass the predicted latent directly forward without re-encoding!
        if is_autoregressive:
            current_latent = pred_latent
            current_display_frame = pred_next_frame
        else:
            current_latent = renderer.encode_frame(gt_next_frame)
            current_display_frame = gt_next_frame

    # Export trajectory animated GIFs
    if dump_dir is not None:
        print("\nGenerating animated rollout GIFs...")
        export_trajectory_gifs(
            pred_frames=pred_frames_list,
            gt_frames=gt_frames_list,
            side_by_side_frames=side_by_side_list,
            dump_dir=dump_dir,
            fps=args.gif_fps,
        )
        print(f"Saved animated GIFs to: {dump_dir}")

    # 1. Formatted Benchmark Table
    title_mode = "LATENT-SPACE AUTOREGRESSIVE ROLLOUT" if is_autoregressive else "LATENT WORLD MODEL TEACHER-FORCING"
    print_benchmark_table(timed_records_for_table, title=title_mode)

    # 2. Compounding Error & Trajectory Summary Analysis
    times_ms = [r["elapsed_ms"] for r in rollout_records]
    ssims = [r["metrics"]["ssim"] for r in rollout_records]
    lpipss = [r["metrics"]["lpips"] for r in rollout_records]
    mses = [r["metrics"]["mse"] for r in rollout_records]
    psnrs = [r["metrics"]["psnr"] for r in rollout_records]

    init_ssim, final_ssim = ssims[0], ssims[-1]
    init_lpips, final_lpips = lpipss[0], lpipss[-1]
    delta_ssim = final_ssim - init_ssim
    delta_lpips = final_lpips - init_lpips

    summary = {
        "trajectory_length": len(trajectory),
        "mode": args.mode,
        "denoise_steps": args.steps,
        "mean_latency_ms": round(float(np.mean(times_ms)), 1),
        "throughput_fps": round(float(1000.0 / np.mean(times_ms)), 3),
        "mean_ssim": round(float(np.mean(ssims)), 4),
        "mean_lpips": round(float(np.mean(lpipss)), 4),
        "mean_mse": round(float(np.mean(mses)), 5),
        "mean_psnr_db": round(float(np.mean(psnrs)), 2),
        "step_0_ssim": init_ssim,
        "step_final_ssim": final_ssim,
        "delta_ssim": round(delta_ssim, 4),
        "step_0_lpips": init_lpips,
        "step_final_lpips": final_lpips,
        "delta_lpips": round(delta_lpips, 4),
    }

    col_w = 78
    print("=" * col_w)
    print("TRAJECTORY ROLLOUT ANALYSIS (LATENT SPACE)")
    print("=" * col_w)
    print(f"Model:               DIAMOND Rich UNet ({args.ckpt})")
    print(f"Rollout Pipeline:    Latent Autoregression (Decode at every step, No re-encoding)")
    print(f"Trajectory Length:   {summary['trajectory_length']} steps")
    print(f"Mean Latency:        {summary['mean_latency_ms']} ms/frame  ({summary['throughput_fps']} FPS)")
    print(f"Mean Quality:        SSIM = {summary['mean_ssim']:.4f}  |  LPIPS = {summary['mean_lpips']:.4f}")
    print(f"Initial Step (t=0):  SSIM = {init_ssim:.4f}  |  LPIPS = {init_lpips:.4f}")
    print(f"Final Step (t={len(trajectory)-1}): SSIM = {final_ssim:.4f}  |  LPIPS = {final_lpips:.4f}")
    print(f"Compounding Drift:   ΔSSIM = {delta_ssim:+.4f}  |  ΔLPIPS = {delta_lpips:+.4f}")
    print("=" * col_w + "\n")

    # 3. Save JSON telemetry results
    results = {
        "model": "diamond_rich_unet_latent_rollout",
        "checkpoint": str(args.ckpt),
        "device": info,
        "mode": args.mode,
        "denoise_steps": args.steps,
        "summary": summary,
        "trajectory": rollout_records,
    }

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2))
        print(f"-> Saved rollout telemetry results to: {args.out}")


if __name__ == "__main__":
    main()
