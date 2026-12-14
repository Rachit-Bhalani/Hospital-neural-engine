# Hospital Neural Engine — self-contained bundle

A diffusion **world model** that acts as the rendering engine for a small grid
game ("hospital"). Given the **current frame + an action**, it renders the
**next frame** on the GPU. The game logic (MDP), the input-frame compositor, the
model weights, and the VAE are **all bundled here** — no downloads, no external
repo, runs fully offline.

**Purpose of this bundle:** benchmark render latency of the same model on
different GPUs (GB10 / RTX 5000 / A100).

```
hospital_neural_engine/
├── README.md            <- you are here
├── requirements.txt     <- Python deps (install torch matched to your CUDA first!)
├── check_setup.py       <- RUN THIS FIRST: verifies env + files
├── benchmark.py         <- latency benchmark (the main tool)
├── play.py              <- interactive pygame game (optional, needs a display)
├── model/
│   ├── denoiser_final.pt              <- the trained world model (67.9M params)
│   ├── qwen_vae/                      <- bundled Qwen-Image VAE (encode/decode)
│   ├── latent_wm.py  rich_wm.py  composite_frame.py   <- model code
│   └── diamond_src/                   <- bundled DIAMOND diffusion code
└── assets/              <- sprites, ground, HUD, geometry, game transitions
```

---

## Quick start

```bash
# 1. (recommended) fresh virtualenv
python -m venv .venv && source .venv/bin/activate

# 2. install torch MATCHED TO YOUR GPU's CUDA (see requirements.txt header), e.g.
pip install torch --index-url https://download.pytorch.org/whl/cu121   # A100 / RTX 5000
# then the rest:
pip install -r requirements.txt

# 3. verify everything is present and importable
python check_setup.py

# 4. run the benchmark (writes a JSON named after the host)
python benchmark.py --steps 10,20,30 --frames 15 --out bench_$(hostname).json --dump frames
```

That's it. To compare GPUs: run step 4 on each machine, then compare the JSONs
(and the `frames/` panels to confirm output quality is identical).

---

## How a frame is rendered (what goes IN, what comes OUT)

Every rendered frame is a single `(current_frame, action) -> next_frame` step:

1. **Game state -> input frame.** The MDP holds the player cell + HUD counters.
   The **compositor** draws a clean input frame: sprites at their grid cells +
   the HUD strip. (The model is never fed its own previous output, so there is
   no drift — this is *teacher forcing*.)
2. **Conditioning.** Two signals are built from the action:
   - a **heatmap** — two Gaussian blobs on the 128×128 latent grid: one at the
     cell the player **leaves**, one at the cell it **moves to** (concatenated to
     the latent);
   - a **structured vector** — `action` (MoveUp/…/TreatPatient), `target` object,
     and HUD `delta` (embedded, added to the model's conditioning).
3. **Render.** Encode the input frame with the VAE → the denoiser predicts the
   next latent (conditioned on heatmap + vector) → the VAE decodes it to a
   1024px frame.

The `--dump frames` flag saves, per frame, a panel:
`[ composited INPUT | heatmap (Red=from, Green=to) | MODEL OUTPUT ]`
so you can **see** the action, the where-conditioning, and the result line up.

---

## benchmark.py — the main tool

```bash
python benchmark.py [--steps 10,20,30] [--frames 15] [--warmup 3] \
                    [--dump DIR] [--out results.json] [--upsample]
```

- `--steps`   comma list of denoise-step counts to sweep (fewer = faster, main lever).
- `--frames`  timed frames per config (after warmup).
- `--warmup`  discarded warmup frames (kernel autotune / allocation).
- `--dump DIR` save the input|heatmap|output panels (first steps-config only).
- `--out`     write a JSON with device info + per-stage timings.

It drives a **real scripted game walkthrough** (moves + treats) and times each
stage separately. GPU timing is done correctly: `torch.cuda.synchronize()` around
every timed region, warmup discarded. Example output:

```
 steps  total(ms)    enc   denoise    dec    fps
    10     1357      383     361      613   0.74
    20     1712      384     714      614   0.58
    30     2068      384    1068      615   0.48
```

`encode` and `decode` (the VAE) are ~constant; **only `denoise` scales with steps.**
On GB10 a full 30-step frame is ~2.1 s; A100 (much higher memory bandwidth) is
expected to be several times faster.

### Reference numbers (NVIDIA GB10 / DGX Spark)
| denoise steps | ms / frame | fps  |
|--------------:|-----------:|-----:|
| 10            | 1357       | 0.74 |
| 20            | 1712       | 0.58 |
| 30            | 2068       | 0.48 |

Per-frame breakdown (GB10): encode ~384 ms, decode ~614 ms, denoise 360/716/1068 ms
at 10/20/30 steps. The bottleneck is memory bandwidth, not FLOPs.

---

## play.py — interactive game (optional)

Needs a display (won't work over plain SSH without X-forwarding). Not required
for benchmarking.

```bash
python play.py
#   arrow keys = move,  space = treat patient,  R = reset,  Esc = quit
```

---

## Troubleshooting

- **`UnidentifiedImageError` / a file is 131 bytes** — that file is a Git-LFS
  stub, not the real data. `check_setup.py` flags these. Fix: get the real files
  (`git lfs pull` in the source repo, or re-copy this whole folder). A correctly
  packaged bundle has NO stubs.
- **`cannot import name 'AutoencoderKLQwenImage'`** — your `diffusers` is too old.
  `pip install -U diffusers` (or the git version from requirements.txt).
- **CUDA out of memory** — unlikely (needs ~2–3 GB), but lower `--frames`, or it
  may be another process on the GPU.
- **CPU only** — it runs, but at ~100+ s/frame. Use a CUDA GPU.
- **First run is slow / tries to reach the internet** — set `HF_HUB_OFFLINE=1`.
  The VAE loads from the bundled `model/qwen_vae`, so no download is needed.
