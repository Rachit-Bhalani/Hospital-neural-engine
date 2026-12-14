#!/usr/bin/env python3
"""Generate Hospital Game Initial Frame via Gemini API (SDK: google-genai).

Reads:
  - assets/source/hospital.yaml (domain entities and prompts)
  - assets/source/hospital_instance.rddl (grid positions and initial state)
  - assets/themed_ground.png (reference isometric background)
  - assets/geometry.json (image resolution and cell geometry)

Calls:
  - Gemini Nano Banana 2.1 (gemini-nano-banana-2.1) via the official google-genai SDK.

Outputs:
  - assets/initial_frame_gemini.png

Usage:
  export GEMINI_API_KEY="your_api_key_here"
  python generate_initial_frame_gemini.py
"""

import base64
import json
import os
import sys
from pathlib import Path
import yaml
from PIL import Image

try:
    from google import genai
    from google.genai.types import HttpOptions, HttpRetryOptions
except ImportError:
    print("[Error] 'google-genai' is not installed. Please run: pip install -U google-genai")
    sys.exit(1)

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
SOURCE = ASSETS / "source"


def build_generation_prompt(yaml_path: Path, rddl_path: Path, geom_path: Path) -> str:
    """Extracts game semantic specification and builds the Gemini image prompt."""
    with open(yaml_path, "r") as f:
        game_yaml = yaml.safe_load(f)

    rddl_text = rddl_path.read_text()
    geom = json.loads(geom_path.read_text()) if geom_path.exists() else {"grid": [4, 4]}

    cols, rows = geom.get("grid", [4, 4])
    topic = game_yaml.get("topic", "Hospital Heroes")
    env_desc = game_yaml.get("environment_description", "")

    # Extract character image prompts from YAML
    domain_prompts = {item["name"]: item["image_prompt"] for item in game_yaml.get("domain", [])}

    # Entity initial placements
    entities_text = (
        f"1. In bottom-left room (1, 1): The player administrator — {domain_prompts.get('player_admin', 'a hospital administrator in a professional royal blue suit')}.\n"
        f"2. In room (2, 2): Patient 1 — {domain_prompts.get('patient_1', 'an elderly patient resting in a wheelchair')}.\n"
        f"3. In room (3, 2): Patient 2 — {domain_prompts.get('patient_2', 'a child patient resting comfortably in a pediatric hospital bed')}.\n"
        f"4. In room (2, 3): Doctor — {domain_prompts.get('doctor', 'a surgeon in medical attire standing by an examination station')}.\n"
        f"5. In room (3, 3): Nurse — {domain_prompts.get('nurse', 'a compassionate nurse at a nursing station')}.\n"
        f"6. In top-right room (4, 4): Supply Room — {domain_prompts.get('supply_room', 'a well-stocked storage room with medical supplies')}.\n"
    )

    prompt = (
        f"Create the initial gameplay frame for a video game titled '{topic}'.\n\n"
        f"ENVIRONMENT & ART STYLE:\n"
        f"• Perspective: 3D isometric cutaway view of a single-floor modern hospital layout partitioned into a {cols}x{rows} grid of rooms and corridors.\n"
        f"• Visual Atmosphere: {env_desc}\n"
        f"• Dimensions: 512 pixels wide by 592 pixels high.\n"
        f"• Floor & Architecture: Use the accompanying reference image as the architectural base. Keep the turquoise ceramic and cream patterned floor tiles, white medical walls, and hospital room doorways consistent.\n\n"
        f"HUD OVERLAY (TOP OF SCREEN):\n"
        f"• At the very top (first 48 pixels height), render a clean, high-contrast dark medical telemetry HUD status banner.\n"
        f"• Text displayed on the HUD: 'PATIENTS: 0/2 | STAFF ENERGY: 0/3 | RESOURCES: 0/5 | SCORE: 0/8'.\n\n"
        f"CHARACTER & OBJECT PLACEMENTS (AT INITIAL STATE T=0):\n"
        f"{entities_text}\n"
        f"Ensure all characters stand naturally on the floor tiles with subtle contact shadows in realistic 3D isometric perspective. "
        f"Maintain a clean, professional medical aesthetic without clutter or distortion."
    )
    return prompt


def main():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("\n" + "=" * 80)
        print("[!] GEMINI_API_KEY environment variable is not set.")
        print("Please export your API key before running:")
        print("    export GEMINI_API_KEY=\"AIzaSy...\"")
        print("    python generate_initial_frame_gemini.py")
        print("=" * 80 + "\n")
        sys.exit(1)

    yaml_p = SOURCE / "hospital.yaml"
    rddl_p = SOURCE / "hospital_instance.rddl"
    geom_p = ASSETS / "geometry.json"
    ref_image_p = ASSETS / "themed_ground.png"
    if not ref_image_p.exists():
        ref_image_p = ASSETS / "state_ref.png"

    out_p = ASSETS / "initial_frame_gemini.png"

    print("Building generation prompt from game specifications...")
    prompt = build_generation_prompt(yaml_p, rddl_p, geom_p)

    print("\n--- Prompt Prepared ---")
    print(prompt[:300] + "...\n")

    retry_opts = HttpRetryOptions(attempts=1)
    client = genai.Client(api_key=api_key, http_options=HttpOptions(retry_options=retry_opts))

    # Prepare multimodal input (text prompt + reference image)
    inputs = [{"type": "text", "text": prompt}]
    if ref_image_p.exists():
        print(f"Attaching reference image: {ref_image_p.name}")
        with open(ref_image_p, "rb") as f:
            ref_bytes = f.read()
        inputs.append({
            "type": "image",
            "data": base64.b64encode(ref_bytes).decode("utf-8"),
            "mime_type": "image/png",
        })

    print("Calling Gemini Image Generation (gemini-nano-banana-2.1)...")
    interaction = client.interactions.create(
        model="gemini-nano-banana-2.1",
        input=inputs,
    )

    if interaction.output_image and interaction.output_image.data:
        image_data = base64.b64decode(interaction.output_image.data)
        out_p.write_bytes(image_data)
        print(f"[✓] Successfully generated and saved initial frame to: {out_p}")
    else:
        print("[!] No image returned in output. Interaction response:")
        print(interaction)


if __name__ == "__main__":
    main()
