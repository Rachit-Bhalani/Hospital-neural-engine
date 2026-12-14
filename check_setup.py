"""Pre-flight check: run this FIRST. Verifies the environment and that all model
files are present and real (not Git-LFS stubs). Exits non-zero on any problem.

    python check_setup.py
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ok = True


def say(good, msg):
    global ok
    print(f"  [{'OK ' if good else 'FAIL'}] {msg}")
    if not good:
        ok = False


print("Hospital Neural Engine — setup check")
print("-" * 50)

# 1) python deps
for mod in ["torch", "diffusers", "numpy", "PIL", "safetensors"]:
    try:
        __import__(mod)
        say(True, f"import {mod}")
    except Exception as e:
        say(False, f"import {mod}  ->  {e}")
try:
    import pygame  # noqa
    say(True, "import pygame (needed only for play.py)")
except Exception:
    print("  [warn] pygame missing — benchmark.py/infer still work, play.py won't")

# 2) GPU
try:
    import torch
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        say(True, f"CUDA GPU: {p.name}  ({p.total_memory/1e9:.0f} GB, "
                  f"CC {p.major}.{p.minor}, CUDA {torch.version.cuda})")
    else:
        print("  [warn] no CUDA GPU — will run on CPU (~100+ s/frame, impractical)")
except Exception as e:
    say(False, f"torch CUDA check: {e}")

# 3) diffusers has the Qwen VAE class
try:
    from diffusers import AutoencoderKLQwenImage  # noqa
    say(True, "diffusers has AutoencoderKLQwenImage")
except Exception as e:
    say(False, f"AutoencoderKLQwenImage missing (upgrade diffusers): {e}")

# 4) required files present and NOT lfs stubs
def real_file(p, min_bytes):
    if not p.exists():
        return False, "missing"
    sz = p.stat().st_size
    head = p.read_bytes()[:60] if sz < 500 else b""
    if head.startswith(b"version https://git-lfs"):
        return False, "Git-LFS STUB (run: git lfs pull, or copy the real file)"
    if sz < min_bytes:
        return False, f"too small ({sz} bytes)"
    return True, f"{sz/1e6:.0f} MB" if sz > 1e6 else f"{sz} bytes"

checks = [
    (HERE / "model" / "denoiser_final.pt", 1e7),
    (HERE / "model" / "qwen_vae" / "diffusion_pytorch_model.safetensors", 1e7),
    (HERE / "model" / "qwen_vae" / "config.json", 50),
    (HERE / "assets" / "state_ref.png", 1000),
    (HERE / "assets" / "themed_ground.png", 1000),
    (HERE / "assets" / "geometry.json", 20),
    (HERE / "assets" / "transitions.jsonl", 100),
    (HERE / "assets" / "meta.json", 10),
]
for p, mn in checks:
    good, note = real_file(p, mn)
    say(good, f"{p.relative_to(HERE)}  ({note})")

print("-" * 50)
if ok:
    print("ALL GOOD. Next:")
    print("  python benchmark.py --steps 10,20,30 --frames 15 --out bench_$(hostname).json --dump frames")
    print("  python play.py            # interactive game (needs a display)")
    sys.exit(0)
else:
    print("PROBLEMS above must be fixed before running. See README.md.")
    sys.exit(1)
