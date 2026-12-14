"""Hospital Neural Engine — Qwen-Image-Edit-2511 benchmark.

Runs the SAME scripted MDP sequence as benchmark.py, but replaces the
custom neural renderer with Qwen-Image-Edit-2511.

For every valid transition:
    1. MDP applies the scripted action.
    2. The clean frame representing the state BEFORE that action is built
       with the same Compositor used by benchmark.py.
    3. The SAME spatial heatmap used by benchmark.py is built from the
       transition effects and geometry.json.
    4. The heatmap is converted to an RGB image: R=source/from-cell and
       G=destination/to-cell.
    5. Qwen receives [current_frame, spatial_conditioning, prompt] and
       generates the next frame.

Important:
    - Qwen's generated image is NOT fed back as the next input frame.
      This matches benchmark.py's deterministic state progression and avoids
      accumulating image-editing drift.
    - If a scripted action is blocked, the same D/W/A fallback logic as
      benchmark.py is used.
    - The generated frame and spatial conditioning are saved for every
      frame when --dump is used.
    - The original benchmark feeds the heatmap as a custom tensor into its
      trained denoiser. Qwen cannot consume that tensor directly, so this
      benchmark exposes the exact same heatmap representation as a second
      image input to Qwen.

Example:
    python benchmark_qwen.py --frames 15 --warmup 3 --dump qwen_outputs

The official Qwen-Image-Edit-2511 Diffusers interface uses
QwenImageEditPlusPipeline with BF16 and 40 inference steps by default.
"""

import argparse
import json
import platform
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "model"))
sys.path.insert(0, str(HERE / "model" / "diamond_src"))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from play import HospitalMDP, Compositor, ASSETS
from rich_wm import build_heatmap

try:
    from benchmark_metrics import compute_ssim, PerceptualEvaluator, print_benchmark_table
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

    if device == "cuda":
        p = torch.cuda.get_device_properties(0)
        info.update(
            name=p.name,
            total_mem_gb=round(p.total_memory / 1e9, 1),
            capability=f"{p.major}.{p.minor}",
            cuda=torch.version.cuda,
        )
    else:
        info["name"] = platform.processor() or "cpu"

    return info


def get_player_object(comp):
    """Find the player object name used by the Compositor."""
    return next((o for o in comp.pos if "player" in o.lower()), "player")


def make_prompt(comp, effects):
    """Convert the MDP transition into a natural-language Qwen prompt.

    Coordinates are the game's grid coordinates, not pixel coordinates.
    """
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

    target = effects.get("target")

    if target:
        # For the current game, Space is the patient-treatment action.
        # Include the target coordinate if it is available from the compositor.
        target_pos = comp.pos.get(target)

        if target_pos is not None:
            location_text = f"at grid coordinates {tuple(target_pos)}"
        else:
            location_text = ""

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

    # Defensive fallback for an unexpected transition.
    return (
        "Apply the game action represented by this transition. "
        "Keep the board, sprites, background, and HUD unchanged except for "
        "the exact effect of the action."
    )


def build_clean_input(comp, mdp, effects, act_id):
    """Same pre-action clean-frame construction used by benchmark.py."""
    moved = effects.get("moved_player")

    if moved:
        fx = moved["from"]
        px, py = fx[0], fx[1]
    else:
        # Same fallback as benchmark.py for non-movement actions.
        px, py = mdp.px, mdp.py

    # benchmark.py subtracts the action's HUD delta for the pre-action frame.
    ints = [
        mdp.ints[0] - (1 if act_id == 4 else 0),
        mdp.ints[1],
        mdp.ints[2],
        mdp.ints[3] - (1 if act_id == 4 else 0),
    ]

    return comp.frame(px, py, ints)


def save_panel(input_image, spatial_conditioning, output_image, target_image, prompt, path, metrics=None, p=280):
    """Save [CURRENT FRAME | SPATIAL HEATMAP | QWEN OUTPUT | GROUND TRUTH] diagnostic panel."""
    input_image = input_image.convert("RGB")
    spatial_conditioning = spatial_conditioning.convert("RGB")
    output_image = output_image.convert("RGB")
    target_image = target_image.convert("RGB")

    images = [input_image, spatial_conditioning, output_image, target_image]
    labels = ["1. CURRENT FRAME", "2. SPATIAL HEATMAP", "3. QWEN OUTPUT", "4. GROUND TRUTH"]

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

    short_prompt = prompt.replace("\n", " ")
    if len(short_prompt) > 160:
        short_prompt = short_prompt[:157] + "..."
    draw.text((8, p + 36), short_prompt, fill=(200, 200, 200), font=font)

    if metrics:
        m_text = f"Quality vs GT:  SSIM = {metrics.get('ssim', 0.0):.4f}  |  LPIPS = {metrics.get('lpips', 0.0):.4f}  |  Time = {metrics.get('elapsed_ms', 0.0):.1f} ms"
        draw.text((8, p + 62), m_text, fill=(100, 230, 120), font=font)

    panel.save(path)


def load_spatial_geometry():
    """Load exactly the geometry used by benchmark.py's build_heatmap()."""
    return json.loads((ASSETS / "geometry.json").read_text())


def heatmap_to_image(heatmap, size):
    """Convert benchmark.py's (2,H,W) heatmap to an RGB conditioning image.

    This preserves the same representation used by benchmark.py:
        R = source/from-cell heatmap
        G = destination/to-cell heatmap
        B = 0

    The original model consumes this as a tensor. Qwen cannot consume that
    custom tensor, so we render the exact heatmap representation as an RGB
    image and provide it as Qwen's second image input.
    """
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
    """Build the SAME spatial heatmap used by benchmark.py.

    benchmark.py does:
        build_heatmap(geom, effects, device)

    and obtains a tensor of shape (2, 128, 128), where channel 0 marks
    the source/from cell and channel 1 marks the destination/to cell.

    Here we use the exact same function and geometry, then convert that
    tensor into an RGB image because Qwen's public interface accepts image
    conditioning rather than the custom tensor consumed by the original
    denoiser.
    """
    heatmap = build_heatmap(geom, effects, "cpu")
    return heatmap_to_image(heatmap, size), heatmap


class QwenRenderer:
    def __init__(
        self,
        device,
        num_inference_steps=DEFAULT_STEPS,
        true_cfg_scale=DEFAULT_TRUE_CFG,
        guidance_scale=DEFAULT_GUIDANCE,
        local_files_only=True,
        model_id=MODEL_ID,
    ):
        import os
        from diffusers import QwenImageEditPlusPipeline

        self.device = device
        self.num_inference_steps = num_inference_steps
        self.true_cfg_scale = true_cfg_scale
        self.guidance_scale = guidance_scale

        if local_files_only:
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
            os.environ["DIFFUSERS_OFFLINE"] = "1"

        if device == "cuda":
            dtype = torch.bfloat16
        else:
            dtype = torch.float32

        print(f"Loading {model_id} (local_files_only={local_files_only})...")
        self.pipeline = QwenImageEditPlusPipeline.from_pretrained(
            model_id,
            torch_dtype=dtype,
            local_files_only=local_files_only,
        )

        print("Moving Qwen pipeline to device...")
        self.pipeline.to(device)
        self.pipeline.set_progress_bar_config(disable=False)

        print("Qwen pipeline loaded.")

    @torch.inference_mode()
    def render(self, image, spatial_conditioning, prompt, seed=0):
        # Use the official Qwen-Image-Edit-2511 inference settings.
        #
        # Image 1 = actual current board.
        # Image 2 = EXACT benchmark.py spatial heatmap rendered as RGB:
        #           R = source/from cell
        #           G = destination/to cell.
        #
        # Qwen receives the heatmap as a second image reference because it
        # cannot accept benchmark.py's custom neural-conditioning tensor.
        generator = torch.Generator(device=self.device).manual_seed(seed)

        inputs = {
            "image": [image, spatial_conditioning],
            "prompt": prompt,
            "generator": generator,
            "true_cfg_scale": self.true_cfg_scale,
            "negative_prompt": " ",
            "num_inference_steps": self.num_inference_steps,
            "guidance_scale": self.guidance_scale,
            "num_images_per_prompt": 1,
        }

        output = self.pipeline(**inputs)
        result = output.images[0]

        # Preserve the exact compositor dimensions for frame-to-frame
        # comparison and for compatibility with the original benchmark.
        if result.size != image.size:
            result = result.resize(image.size, Image.Resampling.LANCZOS)

        return result


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--frames",
        type=int,
        default=15,
        help="number of timed frames (default: 15)",
    )
    ap.add_argument(
        "--warmup",
        type=int,
        default=3,
        help="number of discarded warmup frames (default: 3)",
    )
    ap.add_argument(
        "--steps",
        type=int,
        default=DEFAULT_STEPS,
        help="Qwen inference steps (default: 40)",
    )
    ap.add_argument(
        "--true-cfg",
        type=float,
        default=DEFAULT_TRUE_CFG,
        help="Qwen true_cfg_scale (default: 4.0)",
    )
    ap.add_argument(
        "--guidance",
        type=float,
        default=DEFAULT_GUIDANCE,
        help="Qwen guidance_scale (default: 1.0)",
    )
    ap.add_argument(
        "--local-files-only",
        action="store_true",
        default=True,
        help="Force loading strictly from local cache (default: True)",
    )
    ap.add_argument(
        "--online",
        dest="local_files_only",
        action="store_false",
        help="Allow online network requests",
    )
    ap.add_argument(
        "--model-id",
        default=MODEL_ID,
        help=f"HF model ID or local path (default: {MODEL_ID})",
    )
    ap.add_argument(
        "--dump",
        default=None,
        metavar="DIR",
        help="save input/output images and diagnostic panels here",
    )
    ap.add_argument(
        "--out",
        default=None,
        help="write timing/results JSON here",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=0,
        help="base random seed; frame index is added to it",
    )

    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    info = device_info(device)

    print("=" * 70)
    print(f"DEVICE: {info['name']} ({device})")

    if device == "cuda":
        print(
            f"        {info['total_mem_gb']} GB, "
            f"CC {info['capability']}, CUDA {info['cuda']}"
        )
    else:
        print("        WARNING: CPU inference will be extremely slow.")

    print(f"torch {info['torch']}")
    print(f"Model ID: {args.model_id} (local_files_only={args.local_files_only})")
    print("=" * 70)

    if args.dump:
        dump_dir = Path(args.dump)
        dump_dir.mkdir(parents=True, exist_ok=True)
    else:
        dump_dir = None

    comp = Compositor()
    geom = load_spatial_geometry()
    renderer = QwenRenderer(
        device=device,
        num_inference_steps=args.steps,
        true_cfg_scale=args.true_cfg,
        guidance_scale=args.guidance,
        local_files_only=args.local_files_only,
        model_id=args.model_id,
    )

    print("Initializing Perceptual Evaluator (LPIPS)...")
    perceptual_eval = PerceptualEvaluator(device=device)
    print(f"Perceptual Evaluator ready: {perceptual_eval.backend}")

    print("Initializing CLIP-IQA Evaluator...")
    clip_eval = CLIPIQAEvaluator(device=device)
    print(f"CLIP-IQA Evaluator ready: {clip_eval.backend}")

    # Exactly the same action sequence length as benchmark.py:
    # warmup frames + timed frames.
    keys = scripted_walk(args.frames + args.warmup)

    mdp = HospitalMDP()

    results = {
        "model": MODEL_ID,
        "device": info,
        "frames": args.frames,
        "warmup": args.warmup,
        "steps": args.steps,
        "true_cfg_scale": args.true_cfg,
        "guidance_scale": args.guidance,
        "frames_detail": [],
    }

    timed_times = []
    timed_records = []
    ssims = []
    lpipss = []

    i = 0

    for original_key in keys:
        # Same action execution and blocked-action fallback as benchmark.py.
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

        # IMPORTANT: this is the current/pre-action frame, reconstructed
        # exactly from the MDP state, not the previous Qwen output.
        clean_in = build_clean_input(comp, mdp, effects, act_id)

        # Ground-truth post-action simulator frame
        target_img = comp.frame(mdp.px, mdp.py, mdp.ints)

        prompt = make_prompt(comp, effects)

        # EXACT spatial conditioning used by benchmark.py:
        # build_heatmap(geometry, effects, device)
        #
        # benchmark.py feeds this as a custom tensor to the trained denoiser.
        # Qwen cannot consume that tensor directly, so we convert the exact
        # 2-channel heatmap to an RGB image and provide it as a second image.
        spatial_conditioning, heatmap = build_spatial_conditioning(
            effects,
            geom,
            clean_in.size,
        )

        if device == "cuda":
            torch.cuda.synchronize()

        t0 = time.perf_counter()

        output = renderer.render(
            clean_in,
            spatial_conditioning,
            prompt,
            seed=args.seed + i,
        )

        if device == "cuda":
            torch.cuda.synchronize()

        elapsed = time.perf_counter() - t0

        is_warmup = i < args.warmup

        # Compute SSIM and LPIPS against ground-truth target frame
        # Compute SSIM, LPIPS, and CLIP-IQA against ground-truth target frame
        ssim_val = compute_ssim(output, target_img, device=device)
        lpips_val = perceptual_eval.compute_lpips(output, target_img)
        clip_pred = clip_eval.compute_clip_iqa(output)
        clip_gt = clip_eval.compute_clip_iqa(target_img)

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
            "ssim": round(ssim_val, 4),
            "lpips": round(lpips_val, 4),
            "clip_iqa_pred": round(clip_pred, 4),
            "clip_iqa_gt": round(clip_gt, 4),
        }

        results["frames_detail"].append(frame_info)

        if not is_warmup:
            timed_times.append(elapsed)
            ssims.append(ssim_val)
            lpipss.append(lpips_val)
            timed_records.append({
                "frame": i,
                "action_name": act_name,
                "key_used": key_used,
                "elapsed_ms": round(elapsed * 1000.0, 2),
                "ssim": round(ssim_val, 4),
                "lpips": round(lpips_val, 4),
                "clip_iqa_pred": round(clip_pred, 4),
                "clip_iqa_gt": round(clip_gt, 4),
            })

        if dump_dir is not None:
            clean_in.save(dump_dir / f"frame_{i:03d}_input.png")
            spatial_conditioning.save(
                dump_dir / f"frame_{i:03d}_spatial_conditioning.png"
            )
            output.save(dump_dir / f"frame_{i:03d}_output.png")
            target_img.save(dump_dir / f"frame_{i:03d}_target.png")

            save_panel(
                clean_in,
                spatial_conditioning,
                output,
                target_img,
                prompt,
                dump_dir / f"frame_{i:03d}_panel.png",
                metrics={
                    "ssim": ssim_val,
                    "lpips": lpips_val,
                    "clip_iqa_pred": clip_pred,
                    "clip_iqa_gt": clip_gt,
                    "elapsed_ms": elapsed * 1000.0,
                },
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
            f"SSIM={ssim_val:.4f}  LPIPS={lpips_val:.4f}",
            f"SSIM={ssim_val:.4f}  LPIPS={lpips_val:.4f}  "
            f"CLIP-IQA (Pred={clip_pred:.4f} GT={clip_gt:.4f})",
            flush=True,
        )

        i += 1

        if i >= args.frames + args.warmup:
            break

    # 1. Print formatted per-frame evaluation table
    if timed_records:
        print_benchmark_table(timed_records, title="QWEN-IMAGE-EDIT SPATIAL BENCHMARK")

    # 2. Summary stats
    if timed_times:
        vals_ms = np.asarray(timed_times) * 1000.0

        summary = {
            "n_timed": len(timed_times),
            "mean_ms": round(float(vals_ms.mean()), 2),
            "p50_ms": round(float(np.percentile(vals_ms, 50)), 2),
            "p90_ms": round(float(np.percentile(vals_ms, 90)), 2),
            "std_ms": round(float(vals_ms.std()), 2),
            "fps": round(float(1000.0 / vals_ms.mean()), 3),
            "mean_ssim": round(float(np.mean(ssims)), 4),
            "mean_lpips": round(float(np.mean(lpipss)), 4),
            "mean_clip_iqa_pred": round(float(np.mean([r["clip_iqa_pred"] for r in timed_records])), 4),
            "mean_clip_iqa_gt": round(float(np.mean([r["clip_iqa_gt"] for r in timed_records])), 4),
        }

        results["summary"] = summary

        print("=" * 78)
        print(f"Throughput: {summary['fps']:.3f} FPS  |  Latency: {summary['mean_ms']:.1f} ms/frame")
        print(f"Mean SSIM:  {summary['mean_ssim']:.4f}     |  Mean LPIPS: {summary['mean_lpips']:.4f}")
        print(f"Throughput:    {summary['fps']:.3f} FPS  |  Latency: {summary['mean_ms']:.1f} ms/frame")
        print(f"Mean SSIM:     {summary['mean_ssim']:.4f}     |  Mean LPIPS: {summary['mean_lpips']:.4f}")
        print(f"Mean CLIP-IQA: Pred = {summary['mean_clip_iqa_pred']:.4f}  |  GT = {summary['mean_clip_iqa_gt']:.4f}")
        print("=" * 78)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2))
        print(f"-> wrote {args.out}")


if __name__ == "__main__":
    main()