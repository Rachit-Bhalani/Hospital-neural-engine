"""Hospital Neural Engine — Latency & Quality Benchmark with 2nd-Order Heun ODE Solver.

Evaluates the DIAMOND world model with Heun's 2nd-order predictor-corrector ODE
solver (order=2) from Karras et al. EDM (2022).
Heun evaluates the denoiser twice per step:
  1. Predictor step using tangent slope d_1
  2. Corrector step at next_sigma using slope d_2
  3. Updates with average slope (d_1 + d_2) / 2
This reduces numerical discretization truncation error from O(Δt) to O(Δt^2),
producing crisper edges and lower compounding drift without retraining.

Outputs match benchmark.py format identically (both console tables and output JSON).

Usage:
    # Quick single run on 20 steps (order=2 Heun)
    python benchmark_order2.py --steps 20 --frames 15

    # Sweep steps with visual dump
    python benchmark_order2.py --steps 10,20,30 --frames 15 --dump runs/benchmark_order2 --out runs/bench_order2.json
"""

import argparse
import json
import platform
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "model"))
sys.path.insert(0, str(HERE / "model" / "diamond_src"))

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from latent_wm import load_vae, encode, decode
from rich_wm import make_rich_denoiser, RichFeatures, build_heatmap

# reuse the engine's MDP + Compositor so the workload is the REAL game
from play import HospitalMDP, Compositor, ASSETS, SIGMA, CKPT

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
    if device == "cuda":
        torch.cuda.synchronize()


def device_info(device):
    info = {"platform": platform.platform(), "torch": torch.__version__,
            "device": device}
    if device == "cuda":
        p = torch.cuda.get_device_properties(0)
        info.update(name=p.name, total_mem_gb=round(p.total_memory / 1e9, 1),
                    capability=f"{p.major}.{p.minor}",
                    cuda=torch.version.cuda)
    else:
        info["name"] = platform.processor() or "cpu"
    return info


class TimedRenderer:
    """Like engine.Renderer but with 2nd-order Heun ODE solver and per-stage CUDA-synced timing."""
    def __init__(self, device, denoise_steps, order=2, upsample=False):
        self.device = device
        self.order = order
        solver_name = "2nd-Order Heun Predictor-Corrector" if order == 2 else "1st-Order Euler"
        print(f"  [TimedRenderer] Solver: {solver_name} (order={order})", flush=True)
        print("  [TimedRenderer] Loading VAE...", flush=True)
        self.vae = load_vae(device)
        self.rf = RichFeatures.__new__(RichFeatures)
        self._init_rf()
        self.geom = json.loads((ASSETS / "geometry.json").read_text())
        print("  [TimedRenderer] Loading DIAMOND UNet checkpoint...", flush=True)
        self.net = make_rich_denoiser(device, 5, len(self.rf.targets),
                                      len(self.rf.hud_keys), cond_channels=512,
                                      sigma_data=SIGMA)
        self.net.load_state_dict(torch.load(CKPT, map_location=device))
        self.net.eval()
        self.sampler = DiffusionSampler(self.net, DiffusionSamplerConfig(
            num_steps_denoising=denoise_steps, sigma_min=2e-3, sigma_max=20,
            rho=7, order=order))
        self.upsampler = None
        if upsample:
            self._init_upsampler()
        print("  [TimedRenderer] Ready.", flush=True)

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
            hud=torch.tensor([self.rf.h2i.get(hud_key, self.rf.h2i["<none>"])],
                             device=self.device),
            hud_delta=torch.tensor([hud_delta], device=self.device,
                                   dtype=torch.float32))

    @torch.no_grad()
    def render_timed(self, clean_input, action_id, effects):
        """Return dict of per-stage seconds (encode/denoise/decode/upsample/total)."""
        t = {}
        sync(self.device); t0 = time.perf_counter()

        lat = encode(self.vae, clean_input, 1024, self.device).unsqueeze(1)
        sync(self.device); t_enc = time.perf_counter()

        self._set_cond(effects)
        act = torch.tensor([[action_id]], device=self.device)
        torch.manual_seed(0)
        nxt = self.sampler.sample(lat, act)[0]
        sync(self.device); t_den = time.perf_counter()

        img = decode(self.vae, nxt)
        sync(self.device); t_dec = time.perf_counter()

        t_up = t_dec
        if self.upsampler is not None:
            arr = np.asarray(img.convert("RGB"))
            self.upsampler.enhance(arr, outscale=2)
            sync(self.device); t_up = time.perf_counter()

        t["encode"] = t_enc - t0
        t["denoise"] = t_den - t_enc
        t["decode"] = t_dec - t_den
        t["upsample"] = (t_up - t_dec) if self.upsampler is not None else 0.0
        t["total"] = t_up - t0
        # keep the images/conditioning for optional visual dump
        self.last_output = img
        self.last_heatmap = self.net.heatmap[0].detach().float().cpu().numpy()  # (2,128,128)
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
    tiles = [(clean_in, "composited INPUT", (140, 160, 180)),
             (heatmap_rgb(hm, P), "heatmap (R=from, G=to)", (200, 200, 90)),
             (output, "MODEL OUTPUT (HEUN-2)", (46, 200, 120)),
             (target_img, "GROUND TRUTH", (230, 180, 50))]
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


def summarize(times, keys):
    """times: list of per-stage dicts (warmup already dropped)."""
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
    ap = argparse.ArgumentParser(description="Hospital Neural Engine Latency & Quality Benchmark (2nd-Order Heun ODE Solver)")
    ap.add_argument("--steps", default="20",
                    help="comma list of denoise-step counts to sweep, e.g. 10,20,30 (default: 20)")
    ap.add_argument("--order", type=int, default=2, choices=[1, 2],
                    help="ODE solver order: 1 for Euler, 2 for 2nd-Order Heun predictor-corrector (default: 2)")
    ap.add_argument("--frames", type=int, default=15, help="timed frames per config (default: 15)")
    ap.add_argument("--warmup", type=int, default=3, help="discarded warmup frames (default: 3)")
    ap.add_argument("--upsample", action="store_true",
                    help="also time a Real-ESRGAN x2 upsample (if weights present)")
    ap.add_argument("--out", default=None, help="write results JSON here")
    ap.add_argument("--dump", default=None, metavar="DIR",
                    help="save per-frame [input|heatmap|output] panels here "
                         "(so you can see WHAT the engine rendered). Uses the "
                         "first steps-config only.")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    info = device_info(device)
    solver_desc = "2nd-Order Heun (Predictor-Corrector)" if args.order == 2 else "1st-Order Euler"
    print("=" * 78)
    print(f"DEVICE: {info['name']}  ({device})")
    if device == "cuda":
        print(f"        {info['total_mem_gb']} GB, CC {info['capability']}, CUDA {info['cuda']}")
    else:
        print("        WARNING: CPU is ~100+ s/frame, benchmark will be very slow.")
    print(f"SOLVER: {solver_desc} (order={args.order})")
    print(f"torch   {info['torch']}")
    print("=" * 78)

    print("Initializing Perceptual Evaluator (LPIPS)...")
    perceptual_eval = PerceptualEvaluator(device=device)
    print(f"Perceptual Evaluator ready: {perceptual_eval.backend}")

    print("Initializing CLIP-IQA Evaluator...")
    clip_eval = CLIPIQAEvaluator(device=device)
    print(f"CLIP-IQA Evaluator ready: {clip_eval.backend}")

    comp = Compositor()
    step_list = [int(s) for s in str(args.steps).split(",")]
    stage_keys = ["encode", "denoise", "decode", "upsample", "total"]
    results = {
        "info": info,
        "solver": solver_desc,
        "order": args.order,
        "frames": args.frames,
        "warmup": args.warmup,
        "configs": [],
    }

    keys = scripted_walk(args.frames + args.warmup)

    for nsteps in step_list:
        print(f"\n--- {nsteps} denoise steps (Order-{args.order} Heun) ---")
        rend = TimedRenderer(device, nsteps, order=args.order, upsample=args.upsample)
        mdp = HospitalMDP()
        times = []
        timed_records = []
        ssims = []
        lpipss = []
        i = 0
        for ki, original_key in enumerate(keys):
            key_used = original_key
            res = mdp.step(key_used)
            if res is None:                       # blocked move: retry with a wander key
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
            clip_pred = clip_eval.compute_clip_iqa(output)
            clip_gt = clip_eval.compute_clip_iqa(target_img)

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

            # visual dump (first config only): input | heatmap | output | target
            if args.dump and nsteps == step_list[0]:
                dd = Path(args.dump)
                dd.mkdir(parents=True, exist_ok=True)
                cap = (f"frame {i:02d}  key={key_used}  action_id={act_id}  {moved_text.strip()}  "
                       f"score={mdp.ints[3]}/8  {t['total']*1000:.0f}ms [Heun-Order{args.order}]")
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
            title_tag = f"WORLD MODEL BENCHMARK (ORDER-{args.order} HEUN, {nsteps} STEPS)"
            print_benchmark_table(timed_records, title=title_tag)

        # 2. Summary stats
        summ = summarize(times, stage_keys)
        summ["denoise_steps"] = nsteps
        summ["solver_order"] = args.order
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
        Path(args.out).write_text(json.dumps(results, indent=2))
        print(f"-> wrote {args.out}")


if __name__ == "__main__":
    main()
