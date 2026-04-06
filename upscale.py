import cv2
import torch
import os

from basicsr.archs.rrdbnet_arch import RRDBNet
from realesrgan import RealESRGANer
from gfpgan import GFPGANer

# ===== CONFIG =====
INPUT_IMAGE = "input.png"   # 👈 change to your file (png/jpg/jpeg)
OUTPUT_IMAGE = "output.png"

USE_GPU = torch.cuda.is_available()

# ==================

# 🔍 Check file exists
if not os.path.exists(INPUT_IMAGE):
    raise ValueError(f"❌ File not found: {INPUT_IMAGE}")

print("🧠 Loading models...")

# ===== RealESRGAN (main upscaler) =====
model = RRDBNet(
    num_in_ch=3,
    num_out_ch=3,
    num_feat=64,
    num_block=23,
    num_grow_ch=32,
    scale=4
)

upsampler = RealESRGANer(
    scale=4,
    model_path="RealESRGAN_x4plus.pth",
    model=model,
    tile=0,          # ⚡ faster + avoids memory crash
    tile_pad=10,
    pre_pad=0,
    half=USE_GPU
)

# ===== GFPGAN (face enhancement) =====
face_enhancer = GFPGANer(
    model_path="GFPGANv1.4.pth",
    upscale=4,
    arch='clean',
    channel_multiplier=2,
    bg_upsampler=upsampler
)

print("🚀 Processing image...")

# Read image (PNG/JPG supported automatically)
img = cv2.imread(INPUT_IMAGE, cv2.IMREAD_COLOR)

if img is None:
    raise ValueError("❌ Failed to read image. Check format or path!")

# Enhance image
cropped_faces, restored_faces, output = face_enhancer.enhance(
    img,
    has_aligned=False,
    only_center_face=False,
    paste_back=True
)

# Save output
cv2.imwrite(OUTPUT_IMAGE, output)

print(f"✅ DONE! Output saved as: {OUTPUT_IMAGE}")