import os
import torch
from train_model_pytorch_tversky import UNetMobileNetV2, BASE_DIR

print("=== PROGRAM EKSPOR PYTORCH KE ONNX ===")

# 1. Tentukan Path
MODEL_PATH = os.path.join(BASE_DIR, 'best_model_unet_tversky.pth')
ONNX_PATH = os.path.join(BASE_DIR, 'best_model_unet_tversky.onnx')

print("[INFO] Membangun Arsitektur U-Net MobileNetV2...")
# 2. Inisialisasi Model (CPU mode sudah cukup untuk ekspor)
model = UNetMobileNetV2(num_classes=3)

print(f"[INFO] Memuat Bobot Model dari {MODEL_PATH}...")
if not os.path.exists(MODEL_PATH):
    print(f"[ERROR] Model {MODEL_PATH} tidak ditemukan!")
    exit(1)

model.load_state_dict(torch.load(MODEL_PATH, map_location='cpu', weights_only=True))
model.eval()

# 3. Buat Dummy Input (Tiruan Gambar untuk tracing model)
# Ingat: Model kita dilatih pada gambar 512x512, jadi input statisnya harus 512x512
print("[INFO] Membuat Dummy Input (1, 3, 512, 512)...")
dummy_input = torch.randn(1, 3, 512, 512)

# 4. Ekspor ke ONNX
print(f"[INFO] Sedang mengekspor ke {ONNX_PATH}...")
torch.onnx.export(
    model,                      # Model PyTorch
    dummy_input,                # Input Dummy
    ONNX_PATH,                  # Lokasi penyimpanan ONNX
    export_params=True,         # Simpan bobot di dalam file model
    opset_version=11,           # Versi operasi standar yang aman
    do_constant_folding=True,   # Optimasi (gabungkan konstanta matematika)
    input_names=['input'],      # Nama input layer (Penting untuk Android)
    output_names=['output'],    # Nama output layer
)

print("[OK] Ekspor ONNX berhasil!")
print("Tahap selanjutnya: Mengonversi file ONNX ke TFLite...")
