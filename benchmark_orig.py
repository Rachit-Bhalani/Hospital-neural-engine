"""Hospital Neural Engine — latency benchmark (headless, self-contained).

Drives a scripted game walkthrough through the MDP + compositor and times the
world-model render loop end-to-end, with a per-stage breakdown (encode / denoise /
decode / optional upsample). Designed to run identically on GB10 (DGX Spark),
RTX 5000, and A100 so numbers are directly comparable.

Key correctness points for GPU timing:
  * CUDA is async -> we torch.cuda.synchronize() around every timed region.
  * a warmup phase (default 3 frames) is discarded (kernel autotune / cudnn / alloc).
  * per-stage times are measured with the SAME synchronization discipline.

    # full run on whatever GPU is present, sweep denoise steps
    python benchmark.py --steps 10,20,30 --frames 20 --out bench_$(hostname).json

    # quick single-config
    python benchmark.py --steps 20 --frames 10

Compare across machines: run the same command on each box, then diff the JSONs.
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
from PIL import Image, ImageDraw, ImageFont

from latent_wm import load_vae, encode, decode
from rich_wm import make_rich_denoiser, RichFeatures, build_heatmap

# reuse the engine's MDP + Compositor so the workload is the REAL game
from play import HospitalMDP, Compositor, ASSETS, SIGMA, CKPT

from models.diffusion.diffusion_sampler import DiffusionSampler, DiffusionSamplerConfig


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
    """Like engine.Renderer but with per-stage CUDA-synced timing."""
    def __init__(self, device, denoise_steps, upsample=False):
        self.device = device
        self.vae = load_vae(device)
        self.rf = RichFeatures.__new__(RichFeatures)
        self._init_rf()
        self.geom = json.loads((ASSETS / "geometry.json").read_text())
        self.net = make_rich_denoiser(device, 5, len(self.rf.targets),
                                      len(self.rf.hud_keys), cond_channels=512,
                                      sigma_data=SIGMA)
        self.net.load_state_dict(torch.load(CKPT, map_location=device))
        self.net.eval()
        self.sampler = DiffusionSampler(self.net, DiffusionSamplerConfig(
            num_steps_denoising=denoise_steps, sigma_min=2e-3, sigma_max=20,
            rho=7, order=1))
        self.upsampler = None
        if upsample:
            self._init_upsampler()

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


def dump_panel(clean_in, hm, output, caption, path, P=256):
    """Save [ input | heatmap | model output ] with a caption bar."""
    panel = Image.new("RGB", (P * 3 + 16, P + 46), (17, 24, 33))
    d = ImageDraw.Draw(panel)
    d.text((8, 6), caption, (231, 238, 245), _fnt(15))
    tiles = [(clean_in, "composited INPUT", (140, 160, 180)),
             (heatmap_rgb(hm, P), "heatmap (R=from, G=to)", (200, 200, 90)),
             (output, "MODEL OUTPUT", (46, 200, 120))]
    for k, (im, cap, col) in enumerate(tiles):
        x = 8 + k * (P + 4)
        panel.paste(im.convert("RGB").resize((P, P)), (x, 30))
        d.text((x, 30 + P + 2), cap, col, _fnt(12))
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", default="20",
                    help="comma list of denoise-step counts to sweep, e.g. 10,20,30")
    ap.add_argument("--frames", type=int, default=15, help="timed frames per config")
    ap.add_argument("--warmup", type=int, default=3, help="discarded warmup frames")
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
    print("=" * 66)
    print(f"DEVICE: {info['name']}  ({device})")
    if device == "cuda":
        print(f"        {info['total_mem_gb']} GB, CC {info['capability']}, CUDA {info['cuda']}")
    else:
        print("        WARNING: CPU is ~100+ s/frame, benchmark will be very slow.")
    print(f"torch {info['torch']}")
    print("=" * 66)

    comp = Compositor()
    step_list = [int(s) for s in str(args.steps).split(",")]
    stage_keys = ["encode", "denoise", "decode", "upsample", "total"]
    results = {"info": info, "frames": args.frames, "warmup": args.warmup,
               "configs": []}

    keys = scripted_walk(args.frames + args.warmup)

    for nsteps in step_list:
        print(f"\n--- {nsteps} denoise steps ---")
        rend = TimedRenderer(device, nsteps, upsample=args.upsample)
        mdp = HospitalMDP()
        times = []
        i = 0
        for ki, key in enumerate(keys):
            res = mdp.step(key)
            if res is None:                       # blocked move: retry with a wander key
                res = mdp.step("D") or mdp.step("W") or mdp.step("A")
            if res is None:
                continue
            act_id, effects = res
            fx = effects["moved_player"]["from"] if effects.get("moved_player") else [mdp.px, mdp.py]
            clean_in = comp.frame(fx[0], fx[1],
                                  [mdp.ints[0] - (1 if act_id == 4 else 0), mdp.ints[1],
                                   mdp.ints[2], mdp.ints[3] - (1 if act_id == 4 else 0)])
            t = rend.render_timed(clean_in, act_id, effects)
            # visual dump (first config only): input | heatmap | output
            if args.dump and nsteps == step_list[0]:
                dd = Path(args.dump); dd.mkdir(parents=True, exist_ok=True)
                mp = effects.get("moved_player")
                desc = (f"{tuple(mp['from'])}->{tuple(mp['to'])}" if mp
                        else f"treat {effects.get('target', '')}")
                cap = (f"frame {i:02d}  key={key}  action_id={act_id}  {desc}  "
                       f"score={mdp.ints[3]}/8  {t['total']*1000:.0f}ms")
                dump_panel(clean_in, rend.last_heatmap, rend.last_output,
                           cap, dd / f"frame_{i:03d}.png")
            tag = "warmup" if i < args.warmup else "timed "
            print(f"  [{tag}] frame {i:2d}  total={t['total']*1000:6.0f} ms  "
                  f"(enc {t['encode']*1000:4.0f} | den {t['denoise']*1000:5.0f} | "
                  f"dec {t['decode']*1000:4.0f}"
                  + (f" | up {t['upsample']*1000:4.0f}" if args.upsample else "") + ")",
                  flush=True)
            if i >= args.warmup:
                times.append(t)
            i += 1
            if i >= args.frames + args.warmup:
                break

        summ = summarize(times, stage_keys)
        summ["denoise_steps"] = nsteps
        summ["n_timed"] = len(times)
        results["configs"].append(summ)
        print(f"  => mean {summ['total']['mean_ms']} ms/frame "
              f"(p90 {summ['total']['p90_ms']})  ~{summ['fps']} fps")

        del rend
        if device == "cuda":
            torch.cuda.empty_cache()

    print("\n" + "=" * 66)
    print(f"{'steps':>6} {'total(ms)':>10} {'enc':>6} {'denoise':>9} {'dec':>6} {'fps':>6}")
    for c in results["configs"]:
        print(f"{c['denoise_steps']:>6} {c['total']['mean_ms']:>10} "
              f"{c['encode']['mean_ms']:>6} {c['denoise']['mean_ms']:>9} "
              f"{c['decode']['mean_ms']:>6} {c['fps']:>6}")
    print("=" * 66)

    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2))
        print(f"-> wrote {args.out}")


if __name__ == "__main__":
    main()
