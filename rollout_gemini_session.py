#!/usr/bin/env python3
"""Multi-Turn Autoregressive Rollout using Gemini Stateful Session.

Maintains a single continuous Gemini session via `previous_interaction_id`:
1. Turn 0:
   - Feeds the full YAML domain spec, RDDL instance, and architectural reference.
   - Generates the initial ground-truth game frame S_0.
   - Captures `session_id = interaction.id`.
2. Turn t > 0:
   - For each action a_t, feeds the state transition (s_t -> s_{t+1}), action name,
     and movement/HUD instructions.
   - Chains to the previous turn using `previous_interaction_id=session_id`.
   - Gemini retains full conversational memory (rules, previous frames, and entity identities).
   - Saves predicted frame S_{t+1} and updates `session_id = interaction.id`.

Usage:
  export GEMINI_API_KEY="AIzaSy..."
  python rollout_gemini_session.py --actions "MoveRight,MoveUp,TreatPatient,MoveRight,TreatPatient"
"""

import argparse
import base64
import json
import os
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple
import yaml
from PIL import Image

try:
    from google import genai
    from google.genai.types import HttpOptions, HttpRetryOptions
except ImportError:
    print("[Error] 'google-genai' is not installed. Run: pip install -U google-genai")
    sys.exit(1)

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
SOURCE = ASSETS / "source"


# ==============================================================================
# 1. Hospital MDP Tracker
# ==============================================================================
class HospitalMDPTracker:
    """Tracks deterministic state transitions (px, py, ints)."""

    def __init__(self, cols: int = 4, rows: int = 4):
        self.cols = cols
        self.rows = rows
        self.reset()

    def reset(self):
        self.px = 1
        self.py = 1
        # ints = [patients_treated, staff_energy, resource_stock, total_score]
        self.ints = [0, 0, 0, 0]
        self.treated_patients = set()

    def step(self, action_name: str) -> Tuple[Tuple[int, int], Tuple[int, int], str]:
        """Applies action and returns (from_pos, to_pos, effect_description)."""
        act = action_name.strip()
        from_pos = (self.px, self.py)

        if act == "MoveUp" or act == "W":
            if self.py < self.rows:
                self.py += 1
            effect = f"Doctor moved Up from {from_pos} to ({self.px}, {self.py})"
        elif act == "MoveDown" or act == "S":
            if self.py > 1:
                self.py -= 1
            effect = f"Doctor moved Down from {from_pos} to ({self.px}, {self.py})"
        elif act == "MoveLeft" or act == "A":
            if self.px > 1:
                self.px -= 1
            effect = f"Doctor moved Left from {from_pos} to ({self.px}, {self.py})"
        elif act == "MoveRight" or act == "D":
            if self.px < self.cols:
                self.px += 1
            effect = f"Doctor moved Right from {from_pos} to ({self.px}, {self.py})"
        elif act.startswith("TreatPatient") or act == "Space":
            target = "patient_1" if (self.px, self.py) == (2, 2) else ("patient_2" if (self.px, self.py) == (3, 2) else "none")
            if target != "none" and target not in self.treated_patients:
                self.treated_patients.add(target)
                self.ints[0] += 1  # patient_treated
                self.ints[3] += 1  # total_score
                effect = f"Doctor treated {target} at ({self.px}, {self.py}). Score updated to {self.ints[3]}/8"
            else:
                effect = f"TreatPatient action at ({self.px}, {self.py}) (no untreated patient here)"
        else:
            effect = f"Action {act} executed"

        to_pos = (self.px, self.py)
        return from_pos, to_pos, effect

    @property
    def hud_text(self) -> str:
        return f"PATIENTS: {self.ints[0]}/2 | STAFF ENERGY: {self.ints[1]}/3 | RESOURCES: {self.ints[2]}/5 | SCORE: {self.ints[3]}/8"


# ==============================================================================
# 2. Multi-Turn Session Orchestrator
# ==============================================================================
def run_gemini_stateful_rollout(
    action_sequence: List[str],
    out_dir: Path,
    api_key: str,
    model: str = "gemini-nano-banana-2.1",
):
    out_dir.mkdir(parents=True, exist_ok=True)
    # Configure 1 attempt so it fails fast and prints the exact API message instead of hanging in retry sleep
    retry_opts = HttpRetryOptions(attempts=1)
    client = genai.Client(api_key=api_key, http_options=HttpOptions(retry_options=retry_opts))
    mdp = HospitalMDPTracker()

    yaml_p = SOURCE / "hospital.yaml"
    rddl_p = SOURCE / "hospital_instance.rddl"
    ref_image_p = ASSETS / "themed_ground.png"
    if not ref_image_p.exists():
        ref_image_p = ASSETS / "state_ref.png"

    with open(yaml_p, "r") as f:
        game_yaml = yaml.safe_load(f)

    domain_prompts = {item["name"]: item["image_prompt"] for item in game_yaml.get("domain", [])}
    doctor_desc = domain_prompts.get("player_admin", "the doctor in a tailored royal blue two-piece medical suit with a white shirt and stethoscope")

    print("=" * 80)
    print("STARTING MULTI-TURN GEMINI WORLD MODEL ROLLOUT")
    print(f"Model:            {model}")
    print(f"Session Storage:  Stateful via previous_interaction_id")
    print(f"Action Sequence:  {action_sequence}")
    print(f"Output Directory: {out_dir}")
    print("=" * 80)

    # --------------------------------------------------------------------------
    # TURN 0: Initialize Environment & Generate Frame S_0
    # --------------------------------------------------------------------------
    print("\n--- [Turn 0: Initial State S_0] ---")
    initial_prompt = (
        f"You are the visual physics engine for a hospital video game titled 'Hospital Heroes'.\n\n"
        f"GAME SPECIFICATIONS & RULES:\n"
        f"• Layout: 4x4 grid of isometric rooms and corridors (512x592 pixels).\n"
        f"• Visual Perspective: 3D isometric cutaway hospital with turquoise ceramic and cream tile floors, matching the reference architecture.\n"
        f"• Top HUD: First 48 pixels height must render a dark medical HUD displaying: '{mdp.hud_text}'.\n\n"
        f"INITIAL ENTITY PLACEMENTS (t=0):\n"
        f"1. Doctor (Player): Located in cell (1, 1) — {doctor_desc}.\n"
        f"2. Patient 1: Located in cell (2, 2) — {domain_prompts.get('patient_1', 'elderly patient resting in a wheelchair')}.\n"
        f"3. Patient 2: Located in cell (3, 2) — {domain_prompts.get('patient_2', 'child patient resting in a pediatric bed')}.\n"
        f"4. Staff: Surgeon in cell (2, 3), Nurse in cell (3, 3).\n"
        f"5. Supply Room: Storage shelves in cell (4, 4).\n\n"
        f"Generate the exact starting game frame S_0."
    )

    t0_inputs = [{"type": "text", "text": initial_prompt}]
    if ref_image_p.exists():
        with open(ref_image_p, "rb") as f:
            ref_bytes = f.read()
        t0_inputs.append({
            "type": "image",
            "data": base64.b64encode(ref_bytes).decode("utf-8"),
            "mime_type": "image/png",
        })

    t0 = time.time()
    interaction = client.interactions.create(
        model=model,
        input=t0_inputs,
    )
    latency = time.time() - t0

    frame_0_p = out_dir / "step_000_initial.png"
    if interaction.output_image and interaction.output_image.data:
        frame_0_p.write_bytes(base64.b64decode(interaction.output_image.data))
        print(f"[✓] Initial frame generated in {latency:.2f}s -> {frame_0_p.name}")
    else:
        print("[!] Error generating initial frame.")
        sys.exit(1)

    session_id = interaction.id
    print(f"Session established! Interaction ID: {session_id}")

    saved_frames = [frame_0_p]

    # --------------------------------------------------------------------------
    # TURNS 1..N: Sequential Action Steps (Chained via previous_interaction_id)
    # --------------------------------------------------------------------------
    for step_idx, action_name in enumerate(action_sequence, 1):
        from_pos, to_pos, effect = mdp.step(action_name)
        print(f"\n--- [Turn {step_idx}/{len(action_sequence)}: Action '{action_name}'] ---")
        print(f"  Transition: {from_pos} -> {to_pos} | {effect}")
        print(f"  HUD Status: {mdp.hud_text}")

        # Construct concise edit instruction referencing existing context
        if action_name.startswith("Move"):
            step_prompt = (
                f"The player took action: {action_name}.\n"
                f"Update the previous hospital image to generate the next consecutive game frame:\n"
                f"1. In departure cell {from_pos}: Completely remove the doctor and cleanly restore the original patterned floor tiles.\n"
                f"2. In destination cell {to_pos}: Place {doctor_desc} standing naturally on the floor tiles in 3D isometric perspective, casting realistic contact shadows.\n"
                f"3. All other hospital entities (the patient in wheelchair at (2,2), the pediatric bed at (3,2), other staff, and walls) remain completely identical and untouched.\n"
                f"4. Maintain the top 48px HUD displaying: '{mdp.hud_text}'."
            )
        elif action_name.startswith("TreatPatient"):
            step_prompt = (
                f"The player took action: {action_name}.\n"
                f"Update the previous hospital image to generate the next consecutive game frame:\n"
                f"1. In cell {to_pos}: The doctor leans forward to consult and check the patient, holding their medical chart clipboard in a realistic medical checkup interaction.\n"
                f"2. In the top 48px HUD banner: Update the score to reflect the successful checkup: '{mdp.hud_text}'.\n"
                f"3. All other hospital rooms and entities remain completely identical and untouched."
            )
        else:
            step_prompt = (
                f"The player took action: {action_name}.\n"
                f"Update the previous hospital image accordingly. Ensure all other rooms remain unchanged. "
                f"HUD: '{mdp.hud_text}'."
            )

        t_start = time.time()
        # Chained call using previous_interaction_id
        interaction = client.interactions.create(
            model=model,
            input=step_prompt,
            previous_interaction_id=session_id,  # <--- Full context preserved on server!
        )
        t_elapsed = time.time() - t_start

        out_frame_p = out_dir / f"step_{step_idx:03d}_{action_name}.png"
        if interaction.output_image and interaction.output_image.data:
            out_frame_p.write_bytes(base64.b64decode(interaction.output_image.data))
            print(f"[✓] Frame generated in {t_elapsed:.2f}s -> {out_frame_p.name}")
            saved_frames.append(out_frame_p)
            session_id = interaction.id  # Update session pointer to latest interaction
        else:
            print(f"[!] Warning: No image returned for step {step_idx}")

    # --------------------------------------------------------------------------
    # Create Side-by-Side Trajectory Montage
    # --------------------------------------------------------------------------
    if saved_frames:
        tw, th = 240, 278
        montage = Image.new("RGB", (tw * len(saved_frames), th + 40), color=(20, 24, 30))
        from PIL import ImageDraw
        draw = ImageDraw.Draw(montage)

        for idx, fp in enumerate(saved_frames):
            im = Image.open(fp).resize((tw, th), Image.Resampling.LANCZOS)
            montage.paste(im, (idx * tw, 35))
            label = "S0: Initial" if idx == 0 else f"S{idx}: {action_sequence[idx-1]}"
            draw.text((idx * tw + 20, 10), label, fill=(255, 255, 255))

        montage_path = out_dir / "gemini_rollout_montage.png"
        montage.save(montage_path)
        print(f"\n[✓] Saved complete rollout montage to: {montage_path}")

    print("\n" + "=" * 80)
    print("ROLLOUT COMPLETE!")
    print(f"Total steps generated: {len(saved_frames) - 1}")
    print(f"Outputs stored in:     {out_dir}")
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(description="Multi-Turn Gemini World Model Rollout")
    parser.add_argument(
        "--actions",
        type=str,
        default="MoveRight,MoveUp,TreatPatient,MoveRight,TreatPatient",
        help="Comma-separated action sequence",
    )
    parser.add_argument("--out", type=str, default="runs/gemini_rollout", help="Output directory")
    parser.add_argument("--model", type=str, default="gemini-nano-banana-2.1", help="Gemini image model")
    args = parser.parse_args()

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("\n" + "=" * 80)
        print("[!] GEMINI_API_KEY environment variable is not set.")
        print("Please export your API key before running:")
        print("    export GEMINI_API_KEY=\"AIzaSy...\"")
        print("    python rollout_gemini_session.py")
        print("=" * 80 + "\n")
        sys.exit(1)

    actions = [a.strip() for a in args.actions.split(",") if a.strip()]
    run_gemini_stateful_rollout(
        action_sequence=actions,
        out_dir=ROOT / args.out,
        api_key=api_key,
        model=args.model,
    )


if __name__ == "__main__":
    main()
