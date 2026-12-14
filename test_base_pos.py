import os
import torch
from PIL import Image, ImageDraw
from diffusers import QwenImageEditPlusPipeline

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Loading pipeline on {device}...")

pipeline = QwenImageEditPlusPipeline.from_pretrained(
    "Qwen/Qwen-Image-Edit-2511",
    torch_dtype=torch.bfloat16,
    trust_remote_code=True,
)
pipeline.to(device)

out_dir = "test_base_pos_output"
os.makedirs(out_dir, exist_ok=True)

# Load initial frame
init_frame = Image.open("assets/state_ref.png").convert("RGB")
w, h = init_frame.size

# --- TEST 1: Red Bounding Box on Target Cell (2, 1) ---
# Cell (2, 1): x in [130, 250], y in [485, 585]
marked_frame = init_frame.copy()
draw = ImageDraw.Draw(marked_frame)
draw.rectangle([130, 485, 250, 585], outline=(255, 0, 0), width=4)
marked_frame.save(f"{out_dir}/input_test1_redbox.png")

prompt1 = (
    "In Picture 1, inside the red bounding box, add the healthcare worker in a blue suit walking right with natural contact shadows on the floor. "
    "In the bottom-left corner, remove the person and restore the clean patterned tile floor. "
    "Remove the red bounding box outline in the final output. "
    "Keep all other characters, hospital beds, equipment, and background completely intact and unchanged."
)

print("Running Test 1 (Red Box)...")
generator = torch.Generator(device=device).manual_seed(42)
res1 = pipeline(
    image=marked_frame,
    prompt=prompt1,
    negative_prompt=" ",
    generator=generator,
    true_cfg_scale=1.5,
    num_inference_steps=25,
    guidance_scale=1.0,
    num_images_per_prompt=1,
).images[0]
res1.save(f"{out_dir}/output_test1_redbox.png")

# --- TEST 2: Clear Landmark Instruction ---
prompt2 = (
    "In Picture 1, move the healthcare worker from the bottom-left corner tile to the adjacent tile immediately to its right "
    "(the second square from the left on the bottom row, directly below the wheelchair patient). "
    "Position the character standing naturally in isometric perspective with realistic floor contact shadows. "
    "In the bottom-left corner, remove the person and restore the clean hospital floor tiles. "
    "Keep all other characters, hospital beds, equipment, and background in Picture 1 completely intact and unchanged."
)

print("Running Test 2 (Landmark Description)...")
generator = torch.Generator(device=device).manual_seed(42)
res2 = pipeline(
    image=init_frame,
    prompt=prompt2,
    negative_prompt=" ",
    generator=generator,
    true_cfg_scale=1.5,
    num_inference_steps=25,
    guidance_scale=1.0,
    num_images_per_prompt=1,
).images[0]
res2.save(f"{out_dir}/output_test2_landmark.png")

print("All tests completed successfully!")
