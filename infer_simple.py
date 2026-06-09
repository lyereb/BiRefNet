import os
os.environ["PYTORCH_JIT"] = "0"

import torch
from torchvision import transforms
from PIL import Image
import torch.nn.functional as F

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

    input_tensor = transform(orig_img).unsqueeze(0).to(device)

    with torch.no_grad():
        pred = model(input_tensor)[-1]
        pred = torch.sigmoid(pred)

    pred = F.interpolate(
        pred,
        size=(orig_h, orig_w),
        mode="bilinear",
        align_corners=False
    )

    mask = transforms.ToPILImage()(pred.squeeze(0).cpu())

    rgba = orig_img.convert("RGBA")
    rgba.putalpha(mask)

    save_path = os.path.join(OUTPUT_DIR, os.path.splitext(img_name)[0] + ".png")
    rgba.save(save_path)

print("✅ All images processed.")