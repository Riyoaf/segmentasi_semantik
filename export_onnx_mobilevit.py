import os
import torch
from train_transformer import UNetMobileViT, BASE_DIR

print("=== PROGRAM EKSPOR MOBILEVIT KE ONNX ===")

MODEL_PATH = os.path.join(BASE_DIR, 'best_model_mobilevit.pth')
ONNX_PATH = os.path.join(BASE_DIR, 'best_model_mobilevit.onnx')

print("[INFO] Membangun Arsitektur U-Net MobileViT...")
model = UNetMobileViT(num_classes=3)

if os.path.exists(MODEL_PATH):
    print(f"[INFO] Memuat Bobot Model dari {MODEL_PATH}...")
    model.load_state_dict(torch.load(MODEL_PATH, map_location='cpu'))
else:
    print(f"[ERROR] File bobot {MODEL_PATH} tidak ditemukan!")
    exit()

model.eval()

dummy_input = torch.randn(1, 3, 512, 512)
print(f"[INFO] Sedang mengekspor ke {ONNX_PATH}...")

torch.onnx.export(
    model,
    dummy_input,
    ONNX_PATH,
    export_params=True,
    opset_version=17,
    do_constant_folding=True,
    input_names=['input'],
    output_names=['output']
)

print("[OK] Ekspor ONNX berhasil!")
