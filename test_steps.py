
from transformers import CLIPModel, CLIPProcessor
model_name = "openai/clip-vit-base-patch32"
print("Testing 2a (safetensors)...")
try:
    m = CLIPModel.from_pretrained(model_name, use_safetensors=True, local_files_only=True)
    print("2a (safetensors) SUCCEEDED")
except Exception as e:
    print("2a (safetensors) FAILED:", type(e), e)

print("Testing 2a (fallback)...")
try:
    m = CLIPModel.from_pretrained(model_name, local_files_only=True)
    print("2a (fallback) SUCCEEDED")
except Exception as e:
    print("2a (fallback) FAILED:", type(e), e)

print("Testing processor...")
try:
    p = CLIPProcessor.from_pretrained(model_name, local_files_only=True)
    print("Processor SUCCEEDED")
except Exception as e:
    print("Processor FAILED:", type(e), e)

