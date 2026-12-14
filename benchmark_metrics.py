"""Hospital Neural Engine — Evaluation Metrics & Benchmark Reporting.

Provides:
  - compute_ssim: PyTorch-based Structural Similarity Index (MSSIM)
  - PerceptualEvaluator: LPIPS metric evaluator with offline/cluster-safe fallbacks
  - print_benchmark_table: Formatted per-frame evaluation table reporting Time, SSIM, and LPIPS, with MEAN at the bottom.
"""

import sys
import time
from pathlib import Path
from typing import List, Dict, Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image




def compute_ssim(
    pred_img: Image.Image,
    target_img: Image.Image,
    device: str = "cpu",
    window_size: int = 11,
    sigma: float = 1.5,
) -> float:
    """Compute exact Mean SSIM (MSSIM) between two PIL images.

    Normalized to [0, 1] RGB, uses an 11x11 Gaussian sliding window.
    """
    if pred_img.size != target_img.size:
        pred_img = pred_img.resize(target_img.size, Image.Resampling.LANCZOS)

    p_arr = np.asarray(pred_img.convert("RGB"), dtype=np.float32) / 255.0
    t_arr = np.asarray(target_img.convert("RGB"), dtype=np.float32) / 255.0

    p = torch.from_numpy(p_arr).permute(2, 0, 1).unsqueeze(0)  # [1, 3, H, W]
    t = torch.from_numpy(t_arr).permute(2, 0, 1).unsqueeze(0)  # [1, 3, H, W]

    if "cuda" in str(device) and torch.cuda.is_available():
        p = p.to(device)
        t = t.to(device)

    channel = p.size(1)
    coords = torch.arange(window_size, dtype=p.dtype, device=p.device) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g = (g / g.sum()).unsqueeze(0)
    kernel_2d = (g.t() @ g).unsqueeze(0).unsqueeze(0)
    kernel = kernel_2d.repeat(channel, 1, 1, 1)

    mu_x = F.conv2d(p, kernel, padding=window_size // 2, groups=channel)
    mu_y = F.conv2d(t, kernel, padding=window_size // 2, groups=channel)

    mu_x_sq = mu_x.pow(2)
    mu_y_sq = mu_y.pow(2)
    mu_xy = mu_x * mu_y

    sigma_x_sq = F.conv2d(p * p, kernel, padding=window_size // 2, groups=channel) - mu_x_sq
    sigma_y_sq = F.conv2d(t * t, kernel, padding=window_size // 2, groups=channel) - mu_y_sq
    sigma_xy = F.conv2d(p * t, kernel, padding=window_size // 2, groups=channel) - mu_xy

    c1 = (0.01 * 1.0) ** 2
    c2 = (0.03 * 1.0) ** 2

    ssim_map = ((2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)) / (
        (mu_x_sq + mu_y_sq + c1) * (sigma_x_sq + sigma_y_sq + c2)
    )
    return float(ssim_map.mean().item())


class FallbackPerceptualLoss(nn.Module):
    """Multi-scale perceptual feature loss in pure PyTorch (zero external package dependency)."""

    def __init__(self, net: str = "alex"):
        super().__init__()
        self.use_tv = False
        try:
            import torchvision.models as tv
            if net == "alex":
                model = tv.alexnet(weights=None).features
                self.slices = nn.ModuleList([
                    model[:2], model[2:5], model[5:8], model[8:10], model[10:12]
                ])
            else:
                model = tv.vgg16(weights=None).features
                self.slices = nn.ModuleList([
                    model[:4], model[4:9], model[9:16], model[16:23]
                ])
            self.use_tv = True
        except Exception:
            self.c1 = nn.Conv2d(3, 64, kernel_size=3, padding=1, bias=False)
            self.c2 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False)
            self.c3 = nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False)
            nn.init.orthogonal_(self.c1.weight)
            nn.init.orthogonal_(self.c2.weight)
            nn.init.orthogonal_(self.c3.weight)

        for param in self.parameters():
            param.requires_grad_(False)
        self.eval()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        self.to(device=x.device, dtype=x.dtype)
        if getattr(self, "use_tv", False):
            loss = 0.0
            hx, hy = x, y
            for sl in self.slices:
                hx = sl(hx)
                hy = sl(hy)
                loss = loss + (hx - hy).pow(2).mean()
            return loss
        else:
            hx1 = torch.relu(self.c1(x))
            hy1 = torch.relu(self.c1(y))
            hx2 = torch.relu(self.c2(hx1))
            hy2 = torch.relu(self.c2(hy1))
            hx3 = torch.relu(self.c3(hx2))
            hy3 = torch.relu(self.c3(hy2))
            return (hx1 - hy1).pow(2).mean() + (hx2 - hy2).pow(2).mean() + (hx3 - hy3).pow(2).mean()


class PerceptualEvaluator:
    """Evaluates LPIPS perceptual similarity with automatic cluster/offline fallbacks."""

    def __init__(self, device: str = "cpu"):
        self.device = device
        self.loss_fn = None
        self.backend = "none"

        try:
            import lpips
            try:
                self.loss_fn = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
                self.backend = "official-lpips (alexnet-pretrained)"
            except Exception:
                self.loss_fn = lpips.LPIPS(net="alex", pnet_rand=True, verbose=False).to(device).eval()
                self.backend = "official-lpips (alexnet-random/offline)"
            for p in self.loss_fn.parameters():
                p.requires_grad_(False)
        except Exception:
            try:
                self.loss_fn = FallbackPerceptualLoss(net="alex").to(device).eval()
                self.backend = "fallback-perceptual (torchvision)"
            except Exception:
                self.loss_fn = None
                self.backend = "disabled"

    @torch.inference_mode()
    def compute_lpips(self, pred_img: Image.Image, target_img: Image.Image) -> float:
        if self.loss_fn is None:
            return 0.0

        if pred_img.size != target_img.size:
            pred_img = pred_img.resize(target_img.size, Image.Resampling.LANCZOS)

        # LPIPS expects input in range [-1, 1], shape [1, 3, H, W]
        p_arr = np.asarray(pred_img.convert("RGB"), dtype=np.float32) / 255.0
        t_arr = np.asarray(target_img.convert("RGB"), dtype=np.float32) / 255.0

        p = (torch.from_numpy(p_arr).permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0).to(self.device)
        t = (torch.from_numpy(t_arr).permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0).to(self.device)

        val = self.loss_fn(p, t)
        return float(val.mean().item())


class CLIPIQAEvaluator:
    """Evaluates CLIP-IQA (No-Reference Quality / Visual Appeal Metric).

    Computes cosine similarity between image embeddings and quality prompt antonyms:
      Positive: "Good photo."
      Negative: "Bad photo."
    Returns probability in [0, 1] that the image has good aesthetic and visual quality.

    Supported backends:
      1. pyiqa ('clipiqa' metric)
      2. HuggingFace transformers (CLIPModel + CLIPProcessor from 'openai/clip-vit-base-patch32')
      3. OpenAI clip (ViT-B/32)
      4. Graceful offline fallback (reports 0.0 with warning)
    """

    def __init__(self, device: str = "cpu", model_name: str = "openai/clip-vit-base-patch32"):
        self.device = device
        self.backend = "none"
        self.evaluator = None
        self.model = None
        self.processor = None
        self.prompts = ["Good photo.", "Bad photo."]

        # 1. Try pyiqa
        try:
            import pyiqa
            self.evaluator = pyiqa.create_metric("clipiqa", device=device)
            self.backend = "pyiqa (clipiqa)"
            return
        except Exception:
            pass

        # 2. Try Hugging Face transformers CLIP
        try:
            from transformers import CLIPModel, CLIPProcessor
            # 2a. Try strictly local cache first (instant, works on offline compute nodes)
            try:
                try:
                    self.model = CLIPModel.from_pretrained(model_name, use_safetensors=True, local_files_only=True).to(device).eval()
                except Exception:
                    self.model = CLIPModel.from_pretrained(model_name, local_files_only=True).to(device).eval()
                self.processor = CLIPProcessor.from_pretrained(model_name, local_files_only=True)
                self.backend = f"transformers ({model_name})"
                return
            except Exception:
                pass

            # 2b. If not cached locally, attempt online download with strict socket timeout so it never hangs on compute nodes
            import socket
            orig_timeout = socket.getdefaulttimeout()
            try:
                socket.setdefaulttimeout(8.0)
                try:
                    self.model = CLIPModel.from_pretrained(model_name, use_safetensors=True).to(device).eval()
                except Exception:
                    self.model = CLIPModel.from_pretrained(model_name).to(device).eval()
                self.processor = CLIPProcessor.from_pretrained(model_name)
                self.backend = f"transformers ({model_name})"
                return
            except Exception as e:
                print(f"  [CLIPIQA] Note: '{model_name}' not in local cache and online download failed/timed out.")
                print(f"            To enable CLIP-IQA on offline nodes, copy ~/.cache/huggingface/hub/models--openai--clip-vit-base-patch32 to the cluster.")
            finally:
                socket.setdefaulttimeout(orig_timeout)
        except Exception:
            pass

        # 3. Try OpenAI clip
        try:
            import clip
            model, preprocess = clip.load("ViT-B/32", device=device)
            self.model = model.eval()
            self.preprocess = preprocess
            self.text_tokens = clip.tokenize(self.prompts).to(device)
            self.backend = "openai-clip (ViT-B/32)"
            return
        except Exception:
            pass

        self.backend = "disabled"

    @torch.inference_mode()
    def compute_clip_iqa(self, img: Image.Image) -> float:
        """Compute CLIP-IQA score for a single PIL image in range [0, 1]."""
        if self.backend == "disabled":
            return 0.0

        if self.backend.startswith("pyiqa") and self.evaluator is not None:
            try:
                val = self.evaluator(img)
                return float(val.item() if hasattr(val, "item") else val)
            except Exception:
                return 0.0

        if self.backend.startswith("transformers") and self.model is not None:
            try:
                inputs = self.processor(
                    text=self.prompts,
                    images=img.convert("RGB"),
                    return_tensors="pt",
                    padding=True,
                ).to(self.device)
                outputs = self.model(**inputs)
                probs = outputs.logits_per_image.softmax(dim=-1)
                return float(probs[0, 0].item())
            except Exception:
                return 0.0

        if self.backend.startswith("openai-clip") and self.model is not None:
            try:
                image_tensor = self.preprocess(img.convert("RGB")).unsqueeze(0).to(self.device)
                image_features = self.model.encode_image(image_tensor)
                text_features = self.model.encode_text(self.text_tokens)

                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                text_features = text_features / text_features.norm(dim=-1, keepdim=True)

                logit_scale = self.model.logit_scale.exp()
                logits = logit_scale * (image_features @ text_features.T)
                probs = logits.softmax(dim=-1)
                return float(probs[0, 0].item())
            except Exception:
                return 0.0

        return 0.0


def print_benchmark_table(timed_records: List[Dict[str, Any]], title: str = "BENCHMARK EVALUATION"):
    """Print formatted evaluation table for non-warmup frames reporting:

      - Frame Index
      - Action & Key
      - Time (ms)
      - SSIM
      - LPIPS
      - CLIP-IQA (Pred)
      - CLIP-IQA (GT)
      - Mean of each metric at the bottom
    """
    if not timed_records:
        print("\n[Warning] No timed records to display.")
        return

    times = [r["elapsed_ms"] for r in timed_records]
    ssims = [r["ssim"] for r in timed_records]
    lpipss = [r["lpips"] for r in timed_records]

    mean_t = float(np.mean(times))
    mean_s = float(np.mean(ssims))
    mean_l = float(np.mean(lpipss))

    has_clip = any("clip_iqa_pred" in r for r in timed_records)

    if has_clip:
        col_w = 114
        print("\n" + "=" * col_w)
        print(f"{title.center(col_w)}")
        print("=" * col_w)
        print(f" {'Frame':^7} | {'Action':^8} | {'Key':^7} | {'Time (ms)':^12} | {'SSIM':^10} | {'LPIPS':^10} | {'CLIP-IQA (Pred)':^17} | {'CLIP-IQA (GT)':^15}")
        print("-" * col_w)

        for rec in timed_records:
            f_idx = rec["frame"]
            act = rec.get("action_name", "MOVE")
            key = rec.get("key_used", "")
            t_ms = rec["elapsed_ms"]
            ssim_val = rec["ssim"]
            lpips_val = rec["lpips"]
            cp = rec.get("clip_iqa_pred", 0.0)
            cg = rec.get("clip_iqa_gt", 0.0)
            print(f" {f_idx:^7d} | {act:^8} | {key:^7} | {t_ms:>11.1f}  | {ssim_val:>9.4f}  | {lpips_val:>9.4f}  | {cp:>17.4f} | {cg:>15.4f}")

        print("-" * col_w)
        mean_cp = float(np.mean([r.get("clip_iqa_pred", 0.0) for r in timed_records]))
        mean_cg = float(np.mean([r.get("clip_iqa_gt", 0.0) for r in timed_records]))
        print(f" {'MEAN':^7} | {'':^8} | {'':^7} | {mean_t:>11.1f}  | {mean_s:>9.4f}  | {mean_l:>9.4f}  | {mean_cp:>17.4f} | {mean_cg:>15.4f}")
        print("=" * col_w + "\n")
    else:
        col_w = 78
        print("\n" + "=" * col_w)
        print(f"{title.center(col_w)}")
        print("=" * col_w)
        print(f" {'Frame':^7} | {'Action':^8} | {'Key':^7} | {'Time (ms)':^12} | {'SSIM':^10} | {'LPIPS':^10}")
        print("-" * col_w)

        for rec in timed_records:
            f_idx = rec["frame"]
            act = rec.get("action_name", "MOVE")
            key = rec.get("key_used", "")
            t_ms = rec["elapsed_ms"]
            ssim_val = rec["ssim"]
            lpips_val = rec["lpips"]
            print(f" {f_idx:^7d} | {act:^8} | {key:^7} | {t_ms:>11.1f}  | {ssim_val:>9.4f}  | {lpips_val:>9.4f}")

        print("-" * col_w)
        print(f" {'MEAN':^7} | {'':^8} | {'':^7} | {mean_t:>11.1f}  | {mean_s:>9.4f}  | {mean_l:>9.4f}")
        print("=" * col_w + "\n")

