import os
os.environ["PYTORCH_JIT"] = "0"

import torch
from torchvision import transforms
from PIL import Image
import torch.nn.functional as F

from image_proc import refine_foreground

# ========= 目录 =========
INPUT_DIR = r"D:\Repo\BiRefNet\input"
OUTPUT_DIR = r"D:\Repo\BiRefNet\output"
WEIGHT_PATH = r"D:\Repo\BiRefNet\weights\BiRefNet-general-epoch_244.pth"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ========= 设备 =========
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

# ========= 模型 =========
from models.birefnet import BiRefNet

model = BiRefNet(bb_pretrained=False)
ckpt = torch.load(WEIGHT_PATH, map_location="cpu")
if "state_dict" in ckpt:
    ckpt = ckpt["state_dict"]

model.load_state_dict(ckpt, strict=False)
model.to(device).eval()

# ========= 预处理 =========
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])
to_mask_image = transforms.ToPILImage()

# ========= 查找图片 =========
img_files = [
    f for f in os.listdir(INPUT_DIR)
    if f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp'))
]

if not img_files:
    raise FileNotFoundError(f"No image found in {INPUT_DIR}")

for img_name in img_files:
    img_path = os.path.join(INPUT_DIR, img_name)
    print("Processing:", img_name)

    orig_img = Image.open(img_path).convert("RGB")
    orig_w, orig_h = orig_img.size

    # 小图先放大再分割，推理尺寸对齐到 32 像素，输出尺寸仍与原图一致。
    scale = max(1.0, 256 / max(orig_img.size))
    inference_size = tuple(((round(length * scale) + 31) // 32) * 32 for length in orig_img.size)
    inference_img = orig_img
    if inference_size != orig_img.size:
        inference_img = orig_img.resize(inference_size, Image.Resampling.BILINEAR)
    input_tensor = transform(inference_img).unsqueeze(0).to(device)

    with torch.no_grad():
        pred = model(input_tensor)[-1]
        pred = torch.sigmoid(pred)

    pred = F.interpolate(
        pred,
        size=(orig_h, orig_w),
        mode="bilinear",
        align_corners=False
    )

    # 用原始软遮罩估计前景颜色，去除半透明边缘混入的背景色。
    mask = pred.squeeze(0).cpu()
    foreground = refine_foreground(orig_img, to_mask_image(mask), device="cpu")

    # 清掉低置信度的浅雾，保留中间透明度的抗锯齿过渡。
    alpha_min, alpha_max = 0.07, 0.96
    alpha = ((mask - alpha_min) / (alpha_max - alpha_min)).clamp(0, 1)
    foreground.putalpha(to_mask_image(alpha))

    save_path = os.path.join(OUTPUT_DIR, os.path.splitext(img_name)[0] + ".png")
    foreground.save(save_path)

print("✅ All images processed.")