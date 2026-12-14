#!/usr/bin/env python3
"""Evaluator for Diffusion Anti-Hallucination Experiments."""

import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent

def evaluate_exp_dir(exp_dir: Path):
    if not exp_dir.exists():
        print(f"Directory {exp_dir} does not exist yet.")
        return False

    summary_file = exp_dir / "experiment_summary.json"
    if summary_file.exists():
        data = json.loads(summary_file.read_text())
        print(f"=== Experiment Summary for {exp_dir.name} ===")
        print(f"Timestamp: {data.get('timestamp')}")
        print(f"Steps: {data.get('steps')} | CFG: {data.get('cfg_scale')}")
        print("-" * 75)
        print(f"{'Step':<6} {'Action':<26} {'From':<8} {'To':<8} {'From-MAE':<10} {'To-MAE':<10} {'Static-MAE':<10}")
        print("-" * 75)
        for r in data.get("results", []):
            print(f"{r['step']:<6} {r['action']:<26} {str(r['from_pos']):<8} {str(r['to_pos']):<8} {r['from_mae']:<10.2f} {r['to_mae']:<10.2f} {r['avg_static_mae']:<10.2f}")
        print("-" * 75)
        return True

    # Check for individual frame files
    frames = sorted(list(exp_dir.glob("step_*_frame.png")))
    print(f"Found {len(frames)} generated frames in {exp_dir.name}")
    return len(frames) > 0

if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "neural_diffusion_exp1"
    evaluate_exp_dir(target)

