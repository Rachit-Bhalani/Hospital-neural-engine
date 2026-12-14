"""Hospital Neural Engine — Latency & Quality Benchmark for Scaled U-Net (242M params).

Evaluates the scaled DIAMOND U-Net world model (scaled-250m, 241.9M parameters;
channels [128, 256, 512, 1024], depths [2, 2, 2, 2]) with Gaussian heatmap spatial conditioning.

Supports:
  * Identical output format (console tables and output JSON) to benchmark.py and benchmark_order2.py.
  * 1st-Order Euler (order=1) and 2nd-Order Heun (order=2) ODE solvers.
  * Step sweeps (e.g. --steps 10,20,30) or single step count (default: 30).
  * Direct evaluation on benchmark_original samples (--from-original) for 1:1 comparable ground-truth evaluation,
    or dynamic gameplay synthesis via HospitalMDP.
  * Side-by-side diagnostic visual dumps: [ composited INPUT | heatmap | SCALED U-NET OUTPUT | GROUND TRUTH ].
  * Quality metrics: SSIM, LPIPS (perceptual distance), and CLIP-IQA.

Usage:
    # 1. Standard benchmark on identical benchmark_original frames (30 steps, order=1 Euler)
    python benchmark_scaledUnet.py --steps 30 --frames 20

    # 2. Benchmark with 2nd-Order Heun solver and visual dump
    python benchmark_scaledUnet.py --steps 30 --order 2 --dump runs/benchmark_scaled_heun --out runs/bench_scaled_heun.json

    # 3. Denoising steps sweep (10, 20, 30 steps)
    python benchmark_scaledUnet.py --steps 10,20,30 --dump runs/benchmark_scaledUnet --out runs/bench_scaledUnet.json
"""

import argparse
import glob
import json
import os
import platform
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Ensure model and diamond_src directories are on path
sys.path.insert(0, str(HERE / "model"))
sys.path.insert(0, str(HERE / "model" / "diamond_src"))

# Search for scaled_unet_pipeline directory for model architecture
SCALED_PIPELINE_CANDIDATES = [
    HERE / "scaled_unet_pipeline",
    HERE.parent / "spatial-intel" / "scaled_unet_pipeline",
    Path.home() / "spatial-intel" / "scaled_unet_pipeline",
    HERE.parent / "scaled_unet_pipeline",
]
for p in SCALED_PIPELINE_CANDIDATES:
    if p.exists() and (p / "model.py").exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))
        break

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from latent_wm import load_vae, encode, decode
from rich_wm import RichFeatures, build_heatmap

# Scaled U-Net model builder
try:
    from model import make_scaled_denoiser, PRESETS, ScaledRichDenoiser
except ImportError as e:
    raise ImportError(f"Cannot import make_scaled_denoiser from scaled_unet_pipeline: {e}")

# Reuse engine MDP + Compositor
from play import HospitalMDP, Compositor, ASSETS, SIGMA

from models.diffusion.diffusion_sampler import DiffusionSampler, DiffusionSamplerConfig

try:
    from benchmark_metrics import compute_ssim, PerceptualEvaluator, print_benchmark_table, CLIPIQAEvaluator
except ImportError:
    class CLIPIQAEvaluator:
        def __init__(self, device="cpu", model_name="openai/clip-vit-base-patch32"):
            self.backend = "disabled"
        def compute_clip_iqa(self, img):
            return 0.0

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
        times = [r["elapsed_ms"] for r in timed_records]
        ssims = [r["ssim"] for r in timed_records]
        lpipss = [r["lpips"] for r in timed_records]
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
                s_val = rec["ssim"]
                l_val = rec["lpips"]
                cp = rec.get("clip_iqa_pred", 0.0)
                cg = rec.get("clip_iqa_gt", 0.0)
                print(f" {f_idx:^7d} | {act:^8} | {key:^7} | {t_ms:>11.1f}  | {s_val:>9.4f}  | {l_val:>9.4f}  | {cp:>17.4f} | {cg:>15.4f}")
            print("-" * col_w)
            mean_cp = float(np.mean([r.get("clip_iqa_pred", 0.0) for r in timed_records]))
            mean_cg = float(np.mean([r.get("clip_iqa_gt", 0.0) for r in timed_records]))
            print(f" {'MEAN':^7} | {'':^8} | {'':^7} | {np.mean(times):>11.1f}  | {np.mean(ssims):>9.4f}  | {np.mean(lpipss):>9.4f}  | {mean_cp:>17.4f} | {mean_cg:>15.4f}")
            print("=" * col_w + "\n")
        else:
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


def sync(device):
    if "cuda" in str(device) and torch.cuda.is_available():
        torch.cuda.synchronize()


def device_info(device):
    info = {"platform": platform.platform(), "torch": torch.__version__, "device": device}
    if "cuda" in str(device) and torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info.update(name=p.name, total_mem_gb=round(p.total_memory / 1e9, 1),
                    capability=f"{p.major}.{p.minor}",
                    cuda=torch.version.cuda)
    else:
        info["name"] = platform.processor() or "cpu"
    return info


def find_default_ckpt():
    candidates = [
        HERE / "runs" / "scaled_250m_hospital" / "denoiser_final.pt",
        HERE / "runs" / "scaled_250m_hospital" / "ckpt_best.pt",
        HERE.parent / "spatial-intel" / "scaled_unet_pipeline" / "runs" / "scaled_250m_hospital" / "denoiser_final.pt",
        HERE.parent / "spatial-intel" / "scaled_unet_pipeline" / "runs" / "scaled_250m_hospital" / "ckpt_best.pt",
        Path.home() / "spatial-intel" / "scaled_unet_pipeline" / "runs" / "scaled_250m_hospital" / "denoiser_final.pt",
        Path.home() / "spatial-intel" / "scaled_unet_pipeline" / "runs" / "scaled_250m_hospital" / "ckpt_best.pt",
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    return str(HERE / "runs" / "scaled_250m_hospital" / "denoiser_final.pt")


class TimedScaledRenderer:
    """Renderer for the Scaled U-Net (242M params) with per-stage CUDA-synced timing."""
    def __init__(self, device, denoise_steps, order=1, preset="scaled-250m", ckpt_path=None, upsample=False):
        self.device = device
        self.order = order
        self.preset = preset

        solver_name = "2nd-Order Heun Predictor-Corrector" if order == 2 else "1st-Order Euler"
        print(f"  [TimedScaledRenderer] Solver: {solver_name} (order={order})", flush=True)
        print("  [TimedScaledRenderer] Loading VAE...", flush=True)
        self.vae = load_vae(device)
        self.rf = RichFeatures.__new__(RichFeatures)
        self._init_rf()
        self.geom = json.loads((ASSETS / "geometry.json").read_text())

        resolved_ckpt = ckpt_path or find_default_ckpt()
        print(f"  [TimedScaledRenderer] Loading Scaled U-Net checkpoint from: {resolved_ckpt}", flush=True)
        ckpt = torch.load(resolved_ckpt, map_location=device)

        m_preset = ckpt.get("preset", preset) if isinstance(ckpt, dict) else preset
        channels = ckpt.get("channels", None) if isinstance(ckpt, dict) else None
        depths = ckpt.get("depths", None) if isinstance(ckpt, dict) else None
        cond_channels = ckpt.get("cond_channels", 512) if isinstance(ckpt, dict) else 512

        self.net = make_scaled_denoiser(
            device=device,
            num_actions=5,
            n_targets=len(self.rf.targets),
            n_hud=len(self.rf.hud_keys),
            preset=m_preset,
            channels=channels,
            depths=depths,
            cond_channels=cond_channels,
            sigma_data=SIGMA,
        )

        state_dict = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
        self.net.load_state_dict(state_dict)
        self.net.eval()

        self.sampler = DiffusionSampler(
            self.net,
            DiffusionSamplerConfig(
                num_steps_denoising=denoise_steps,
                sigma_min=2e-3,
                sigma_max=20.0,
                rho=7,
                order=order,
            )
        )

        self.upsampler = None
        if upsample:
            self._init_upsampler()

        self.total_params = sum(p.numel() for p in self.net.parameters())
        print(f"  [TimedScaledRenderer] Ready (Total Params: {self.total_params / 1e6:.1f}M).", flush=True)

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

    def _init_upsampler(self):
        try:
            from realesrgan import RealESRGANer
            from basicsr.archs.rrdbnet_arch import RRDBNet
            mp = HERE / "model" / "realesr_x2.pth"
            model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23,
                            num_grow_ch=32, scale=2)
            self.upsampler = RealESRGANer(scale=2, model_path=str(mp), model=model,
                                          half=(self.device == "cuda"))
        except Exception as e:
            print(f"  (upsample disabled: {e})")
            self.upsampler = None

    def _set_cond(self, effects):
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
            hud_delta=torch.tensor([hud_delta], device=self.device, dtype=torch.float32)
        )

    @torch.no_grad()
    def render_timed(self, clean_input, action_id, effects):
        """Return dict of per-stage seconds (encode/denoise/decode/upsample/total)."""
        t = {}
        sync(self.device)
        t0 = time.perf_counter()

        lat = encode(self.vae, clean_input, 1024, self.device).unsqueeze(1)
        sync(self.device)
        t_enc = time.perf_counter()

        self._set_cond(effects)
        act = torch.tensor([[action_id]], device=self.device)
        torch.manual_seed(0)
        nxt = self.sampler.sample(lat, act)[0]
        sync(self.device)
        t_den = time.perf_counter()

        img = decode(self.vae, nxt)
        sync(self.device)
        t_dec = time.perf_counter()

        t_up = t_dec
        if self.upsampler is not None:
            arr = np.asarray(img.convert("RGB"))
            self.upsampler.enhance(arr, outscale=2)
            sync(self.device)
            t_up = time.perf_counter()

        t["encode"] = t_enc - t0
        t["denoise"] = t_den - t_enc
        t["decode"] = t_dec - t_den
        t["upsample"] = (t_up - t_dec) if self.upsampler is not None else 0.0
        t["total"] = t_up - t0

        self.last_output = img
        self.last_heatmap = self.net.heatmap[0].detach().float().cpu().numpy()
        return t


def _fnt(sz):
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", sz)
    except Exception:
        return ImageFont.load_default()


def heatmap_rgb(hm, size):
    """(2,128,128) -> RGB: red=from-cell, green=to-cell, upscaled to `size`."""
    fromc = Image.fromarray((np.clip(hm[0], 0, 1) * 255).astype(np.uint8)).resize((size, size))
    toc = Image.fromarray((np.clip(hm[1], 0, 1) * 255).astype(np.uint8)).resize((size, size))
    rgb = np.zeros((size, size, 3), np.uint8)
    rgb[..., 0] = np.asarray(fromc)
    rgb[..., 1] = np.asarray(toc)
    return Image.fromarray(rgb)


def dump_panel(clean_in, hm, output, target_img, caption, path, metrics=None, P=256):
    """Save [ input | heatmap | model output | ground truth ] with caption and metrics."""
    panel = Image.new("RGB", (P * 4 + 20, P + 70), (17, 24, 33))
    d = ImageDraw.Draw(panel)
    d.text((8, 6), caption, (231, 238, 245), _fnt(14))
    if metrics:
        m_str = (f"Quality: SSIM={metrics.get('ssim', 0.0):.4f} | "
                 f"LPIPS={metrics.get('lpips', 0.0):.4f} | "
                 f"CLIP-IQA (Pred={metrics.get('clip_iqa_pred', 0.0):.4f}, GT={metrics.get('clip_iqa_gt', 0.0):.4f})")
        d.text((8, 26), m_str, (100, 230, 120), _fnt(12))
    tiles = [
        (clean_in, "composited INPUT", (140, 160, 180)),
        (heatmap_rgb(hm, P), "heatmap (R=from, G=to)", (200, 200, 90)),
        (output, "SCALED U-NET OUTPUT", (46, 200, 120)),
        (target_img, "GROUND TRUTH", (230, 180, 50))
    ]
    for k, (im, cap, col) in enumerate(tiles):
        x = 4 + k * (P + 4)
        panel.paste(im.convert("RGB").resize((P, P)), (x, 46))
        d.text((x + 4, 46 + P + 4), cap, col, _fnt(12))
    panel.save(path)


def scripted_walk(n):
    """A representative game sequence: wander + treat patients. Returns key list."""
    base = ["D", "W", "D", "Space", "W", "A", "Space", "S", "D", "D",
            "W", "Space", "A", "A", "S", "Space", "D", "W", "W", "Space"]
    out = []
    while len(out) < n:
        out += base
    return out[:n]


def extract_frame_data(sample_path, comp=None):
    """Extract input, heatmap, ground truth, and action info from a benchmark dump panel."""
    im = Image.open(sample_path)
    # tile 0: clean_in, tile 1: heatmap, tile 3: target_img
    tile0 = im.crop((4, 46, 260, 302))
    tile1 = im.crop((264, 46, 520, 302))
    tile3 = im.crop((784, 46, 1040, 302))

    arr = np.array(tile1)
    r_pts = np.argwhere(arr[..., 0] > 100)
    g_pts = np.argwhere(arr[..., 1] > 100)
    r_c = r_pts.mean(axis=0) if len(r_pts) > 0 else (0, 0)
    g_c = g_pts.mean(axis=0) if len(g_pts) > 0 else (0, 0)

    def _coord(x, y):
        col = max(1, min(4, int(round((x - 31.8) / 64.0)) + 1))
        row = max(1, min(4, int(round((y - 82.0) / -63.7)) + 4))
        return col, row

    fc, fr = _coord(r_c[1], r_c[0])
    tc, tr = _coord(g_c[1], g_c[0])

    if tc > fc:
        act_id, key_used = 3, "D"
    elif tc < fc:
        act_id, key_used = 2, "A"
    elif tr < fr:
        act_id, key_used = 1, "S"
    elif tr > fr:
        act_id, key_used = 0, "W"
    else:
        act_id, key_used = 4, "Space"

    moved_text = f" ({fc}, {fr})->({tc}, {tr})"
    act_name = "MOVE" if act_id != 4 else "TREAT"

    effects = {
        "moved_player": {"from": [fc, fr], "to": [tc, tr]},
        "int_changes": {},
        "target": "<none>",
    }

    if comp is not None:
        try:
            clean_in = comp.frame(fc, fr, [0, 0, 0, 0])
        except Exception:
            clean_in = tile0
    else:
        clean_in = tile0

    target_img = tile3
    return clean_in, target_img, act_id, key_used, act_name, moved_text, effects


def summarize(times, keys):
    out = {}
    for k in keys:
        vals = np.array([t[k] for t in times]) * 1000.0   # ms
        out[k] = {"mean_ms": round(float(vals.mean()), 1),
                  "p50_ms": round(float(np.percentile(vals, 50)), 1),
                  "p90_ms": round(float(np.percentile(vals, 90)), 1),
                  "std_ms": round(float(vals.std()), 1)}
    out["fps"] = round(1000.0 / out["total"]["mean_ms"], 2)
    return out


def main():
    default_original_dir = str(HERE / "runs" / "benchmark_original" / "samples")
    has_default_original = Path(default_original_dir).is_dir()

    ap = argparse.ArgumentParser(description="Hospital Neural Engine — Scaled U-Net Benchmark (242M params)")
    ap.add_argument("--steps", default="30",
                    help="comma list of denoise-step counts to sweep, e.g. 10,20,30 (default: 30)")
    ap.add_argument("--order", type=int, default=1, choices=[1, 2],
                    help="ODE solver order: 1 for Euler, 2 for 2nd-Order Heun predictor-corrector (default: 1)")
    ap.add_argument("--preset", default="scaled-250m", choices=list(PRESETS.keys()),
                    help="architecture preset (default: scaled-250m)")
    ap.add_argument("--ckpt", default=None,
                    help="path to trained Scaled U-Net checkpoint (.pt). Defaults to runs/scaled_250m_hospital/denoiser_final.pt")
    ap.add_argument("--frames", type=int, default=20, help="timed frames per config (default: 20)")
    ap.add_argument("--warmup", type=int, default=3, help="discarded warmup frames (default: 3)")
    ap.add_argument("--upsample", action="store_true",
                    help="also time a Real-ESRGAN x2 upsample (if weights present)")
    ap.add_argument("--out", default=None, help="write results JSON here")
    ap.add_argument("--dump", default=None, metavar="DIR",
                    help="save per-frame [input|heatmap|output|target] panels here (uses first steps-config)")
    ap.add_argument("--no-clip", action="store_true",
                    help="skip CLIP-IQA evaluation (recommended for offline compute nodes)")
    ap.add_argument("--from-original", default=default_original_dir if has_default_original else None,
                    help="path to benchmark_original/samples to predict on identical input frames and transitions")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    info = device_info(device)
    solver_desc = "2nd-Order Heun (Predictor-Corrector)" if args.order == 2 else "1st-Order Euler"

    ckpt_path = args.ckpt or find_default_ckpt()

    print("=" * 78)
    print(f"DEVICE: {info['name']}  ({device})")
    if device == "cuda":
        print(f"        {info['total_mem_gb']} GB, CC {info['capability']}, CUDA {info['cuda']}")
    else:
        print("        WARNING: CPU is ~100+ s/frame, benchmark will be very slow.")
    print(f"MODEL:  Scaled U-Net ({args.preset}, checkpoint: {Path(ckpt_path).name})")
    print(f"SOLVER: {solver_desc} (order={args.order})")
    print(f"torch   {info['torch']}")
    if args.from_original and Path(args.from_original).is_dir():
        print(f"INPUT:  Predicting on exact frames from {args.from_original}")
    else:
        print("INPUT:  Synthesizing dynamic trajectory via HospitalMDP")
    print("=" * 78)

    print("Initializing Perceptual Evaluator (LPIPS)...")
    perceptual_eval = PerceptualEvaluator(device=device)
    print(f"Perceptual Evaluator ready: {perceptual_eval.backend}")

    if args.no_clip:
        print("CLIP-IQA Evaluator: disabled (--no-clip)")
        clip_eval = None
    else:
        print("Initializing CLIP-IQA Evaluator...")
        clip_eval = CLIPIQAEvaluator(device=device)
        print(f"CLIP-IQA Evaluator ready: {clip_eval.backend}")

    comp = Compositor()
    step_list = [int(s) for s in str(args.steps).split(",")]
    stage_keys = ["encode", "denoise", "decode", "upsample", "total"]

    use_original = args.from_original and Path(args.from_original).is_dir()
    original_frame_paths = []
    if use_original:
        original_frame_paths = sorted(glob.glob(str(Path(args.from_original) / "frame_*.png")))
        print(f"Found {len(original_frame_paths)} frames in {args.from_original}")

    results = {
        "info": info,
        "model": "Scaled U-Net",
        "preset": args.preset,
        "checkpoint": str(ckpt_path),
        "solver": solver_desc,
        "order": args.order,
        "frames": len(original_frame_paths) - args.warmup if use_original else args.frames,
        "warmup": args.warmup,
        "configs": [],
    }

    for nsteps in step_list:
        print(f"\n--- {nsteps} denoise steps (Scaled U-Net {args.preset}, Order-{args.order}) ---")
        rend = TimedScaledRenderer(device, nsteps, order=args.order, preset=args.preset,
                                  ckpt_path=ckpt_path, upsample=args.upsample)
        times = []
        timed_records = []
        ssims = []
        lpipss = []

        if use_original:
            for i, fpath in enumerate(original_frame_paths):
                clean_in, target_img, act_id, key_used, act_name, moved_text, effects = extract_frame_data(fpath, comp)

                t = rend.render_timed(clean_in, act_id, effects)
                output = rend.last_output

                is_warmup = i < args.warmup

                ssim_val = compute_ssim(output, target_img, device=device)
                lpips_val = perceptual_eval.compute_lpips(output, target_img)
                clip_pred = clip_eval.compute_clip_iqa(output) if (clip_eval is not None and clip_eval.backend != "disabled") else 0.0
                clip_gt = clip_eval.compute_clip_iqa(target_img) if (clip_eval is not None and clip_eval.backend != "disabled") else 0.0

                if not is_warmup:
                    times.append(t)
                    ssims.append(ssim_val)
                    lpipss.append(lpips_val)
                    timed_records.append({
                        "frame": i,
                        "action_name": act_name,
                        "key_used": key_used,
                        "elapsed_ms": round(t["total"] * 1000.0, 2),
                        "ssim": round(ssim_val, 4),
                        "lpips": round(lpips_val, 4),
                        "clip_iqa_pred": round(clip_pred, 4),
                        "clip_iqa_gt": round(clip_gt, 4),
                    })

                # Visual dump (first step config only)
                if args.dump and nsteps == step_list[0]:
                    dd = Path(args.dump)
                    dd.mkdir(parents=True, exist_ok=True)
                    cap = (f"frame {i:02d}  key={key_used}  action_id={act_id}  {moved_text.strip()}  "
                           f"score=0/8  {t['total']*1000:.0f}ms [Scaled-{args.preset}-Order{args.order}]")
                    dump_panel(
                        clean_in, rend.last_heatmap, rend.last_output, target_img,
                        cap, dd / f"frame_{i:03d}.png",
                        metrics={
                            "ssim": ssim_val,
                            "lpips": lpips_val,
                            "clip_iqa_pred": clip_pred,
                            "clip_iqa_gt": clip_gt,
                        }
                    )

                tag = "warmup" if is_warmup else "timed "
                print(
                    f"[{tag}] frame {i:2d}  "
                    f"key={key_used:<5} act={act_id} "
                    f"{moved_text:<18} "
                    f"{t['total'] * 1000:7.0f} ms  "
                    f"SSIM={ssim_val:.4f}  LPIPS={lpips_val:.4f}  "
                    f"CLIP-IQA (Pred={clip_pred:.4f} GT={clip_gt:.4f})",
                    flush=True,
                )

                if i >= (len(original_frame_paths) - 1):
                    break
        else:
            mdp = HospitalMDP()
            keys = scripted_walk(args.frames + args.warmup)
            i = 0
            for ki, original_key in enumerate(keys):
                key_used = original_key
                res = mdp.step(key_used)
                if res is None:
                    for alt in ["D", "W", "A", "S"]:
                        res = mdp.step(alt)
                        if res is not None:
                            key_used = alt
                            break
                if res is None:
                    continue

                act_id, effects = res
                fx = effects["moved_player"]["from"] if effects.get("moved_player") else [mdp.px, mdp.py]
                clean_in = comp.frame(fx[0], fx[1],
                                      [mdp.ints[0] - (1 if act_id == 4 else 0), mdp.ints[1],
                                       mdp.ints[2], mdp.ints[3] - (1 if act_id == 4 else 0)])
                target_img = comp.frame(mdp.px, mdp.py, mdp.ints)

                t = rend.render_timed(clean_in, act_id, effects)
                output = rend.last_output

                is_warmup = i < args.warmup

                ssim_val = compute_ssim(output, target_img, device=device)
                lpips_val = perceptual_eval.compute_lpips(output, target_img)
                clip_pred = clip_eval.compute_clip_iqa(output) if (clip_eval is not None and clip_eval.backend != "disabled") else 0.0
                clip_gt = clip_eval.compute_clip_iqa(target_img) if (clip_eval is not None and clip_eval.backend != "disabled") else 0.0

                moved = effects.get("moved_player")
                if moved:
                    act_name = "MOVE"
                    moved_text = f" {tuple(moved['from'])}->{tuple(moved['to'])}"
                else:
                    act_name = "TREAT" if (key_used == "Space" or effects.get("target") == "patient") else f"ACT_{act_id}"
                    moved_text = f" treat {effects.get('target', '')}"

                if not is_warmup:
                    times.append(t)
                    ssims.append(ssim_val)
                    lpipss.append(lpips_val)
                    timed_records.append({
                        "frame": i,
                        "action_name": act_name,
                        "key_used": key_used,
                        "elapsed_ms": round(t["total"] * 1000.0, 2),
                        "ssim": round(ssim_val, 4),
                        "lpips": round(lpips_val, 4),
                        "clip_iqa_pred": round(clip_pred, 4),
                        "clip_iqa_gt": round(clip_gt, 4),
                    })

                if args.dump and nsteps == step_list[0]:
                    dd = Path(args.dump)
                    dd.mkdir(parents=True, exist_ok=True)
                    cap = (f"frame {i:02d}  key={key_used}  action_id={act_id}  {moved_text.strip()}  "
                           f"score={mdp.ints[3]}/8  {t['total']*1000:.0f}ms [Scaled-{args.preset}-Order{args.order}]")
                    dump_panel(
                        clean_in, rend.last_heatmap, rend.last_output, target_img,
                        cap, dd / f"frame_{i:03d}.png",
                        metrics={
                            "ssim": ssim_val,
                            "lpips": lpips_val,
                            "clip_iqa_pred": clip_pred,
                            "clip_iqa_gt": clip_gt,
                        }
                    )

                tag = "warmup" if is_warmup else "timed "
                print(
                    f"[{tag}] frame {i:2d}  "
                    f"key={key_used:<5} act={act_id} "
                    f"{moved_text:<18} "
                    f"{t['total'] * 1000:7.0f} ms  "
                    f"SSIM={ssim_val:.4f}  LPIPS={lpips_val:.4f}  "
                    f"CLIP-IQA (Pred={clip_pred:.4f} GT={clip_gt:.4f})",
                    flush=True,
                )

                i += 1
                if i >= args.frames + args.warmup:
                    break

        # 1. Print formatted per-frame evaluation table
        if timed_records:
            title_tag = f"SCALED U-NET ({args.preset.upper()}, {rend.total_params/1e6:.1f}M PARAMS, {nsteps} STEPS, ORDER-{args.order})"
            print_benchmark_table(timed_records, title=title_tag)

        # 2. Summary stats
        summ = summarize(times, stage_keys)
        summ["denoise_steps"] = nsteps
        summ["solver_order"] = args.order
        summ["preset"] = args.preset
        summ["total_params"] = rend.total_params
        summ["n_timed"] = len(times)
        if timed_records:
            summ["mean_ssim"] = round(float(np.mean(ssims)), 4)
            summ["mean_lpips"] = round(float(np.mean(lpipss)), 4)
            summ["mean_clip_iqa_pred"] = round(float(np.mean([r["clip_iqa_pred"] for r in timed_records])), 4)
            summ["mean_clip_iqa_gt"] = round(float(np.mean([r["clip_iqa_gt"] for r in timed_records])), 4)
            summ["timed_records"] = timed_records
        results["configs"].append(summ)

        print("=" * 78)
        print(f"Throughput:    {summ['fps']:.3f} FPS  |  Latency: {summ['total']['mean_ms']:.1f} ms/frame")
        if timed_records:
            print(f"Mean SSIM:     {summ['mean_ssim']:.4f}     |  Mean LPIPS: {summ['mean_lpips']:.4f}")
            print(f"Mean CLIP-IQA: Pred = {summ['mean_clip_iqa_pred']:.4f}  |  GT = {summ['mean_clip_iqa_gt']:.4f}")
        print("=" * 78)

        del rend
        if device == "cuda":
            torch.cuda.empty_cache()

    if len(results["configs"]) > 1:
        print("\n" + "=" * 94)
        print(f"{'steps':>6} {'total(ms)':>10} {'enc':>6} {'denoise':>9} {'dec':>6} {'fps':>6} {'SSIM':>8} {'LPIPS':>8} {'CLIP-Pred':>10} {'CLIP-GT':>10}")
        print("-" * 94)
        for c in results["configs"]:
            print(f"{c['denoise_steps']:>6} {c['total']['mean_ms']:>10} "
                  f"{c['encode']['mean_ms']:>6} {c['denoise']['mean_ms']:>9} "
                  f"{c['decode']['mean_ms']:>6} {c['fps']:>6} "
                  f"{c.get('mean_ssim', 0.0):>8.4f} {c.get('mean_lpips', 0.0):>8.4f} "
                  f"{c.get('mean_clip_iqa_pred', 0.0):>10.4f} {c.get('mean_clip_iqa_gt', 0.0):>10.4f}")
        print("=" * 94)

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=2))
        print(f"-> wrote {args.out}")


if __name__ == "__main__":
    main()
