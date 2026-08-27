import os
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt

# Import komponen dari script training EfficientViT
from train_efficientvit import UNetEfficientViT, device, IMG_SIZE, COLOR_TANAMAN, COLOR_GULMA, BASE_DIR

# Konfigurasi Path
TEST_IMG_DIR = os.path.join(BASE_DIR, 'test', 'images')
TEST_MASK_DIR = os.path.join(BASE_DIR, 'test', 'masks')
MODEL_PATH = os.path.join(BASE_DIR, 'best_cross_efficientvit.pth')

# Buat folder khusus untuk menyimpan hasil gambar prediksi EfficientViT
OUTPUT_DIR = os.path.join(BASE_DIR, 'hasil_prediksi_visual_efficientvit_cross')
os.makedirs(OUTPUT_DIR, exist_ok=True)

def decode_mask(mask_class):
    """
    Fungsi untuk menerjemahkan angka tebakan model (0, 1, 2) 
    kembali menjadi warna RGB agar bisa dilihat oleh manusia.
    """
    h, w = mask_class.shape
    mask_rgb = np.zeros((h, w, 3), dtype=np.uint8)
    
    # Beri warna sesuai kelas
    mask_rgb[mask_class == 1] = COLOR_TANAMAN # Kelas 1 (Hijau)
    mask_rgb[mask_class == 2] = COLOR_GULMA   # Kelas 2 (Pink/Merah)
    # Background (Kelas 0) dibiarkan warna hitam (0,0,0)
    
    return mask_rgb

def predict_and_visualize(model, image_path, mask_path=None, save_name="result.png"):
    # 1. BACA GAMBAR ASLI
    img_bgr = cv2.imread(image_path)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    
    # Pastikan ukuran 512x512
    if img_rgb.shape[:2] != IMG_SIZE:
        img_rgb = cv2.resize(img_rgb, IMG_SIZE, interpolation=cv2.INTER_LINEAR)
        
    # Normalisasi data agar sama persis seperti saat training
    img_for_tensor = img_rgb.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img_for_tensor = (img_for_tensor - mean) / std
    
    # Ubah format array menjadi Tensor (1, Channel, Height, Width) untuk PyTorch
    input_tensor = torch.tensor(np.transpose(img_for_tensor, (2, 0, 1))).unsqueeze(0).to(device)
    
    # 2. PROSES PREDIKSI MENGGUNAKAN MODEL
    model.eval()
    with torch.no_grad():
        output = model(input_tensor)
        
    # Ambil nilai probabilitas tertinggi sebagai kelas jawaban (0, 1, atau 2)
    pred_mask = torch.argmax(output, dim=1).squeeze(0).cpu().numpy()
    
    # 3. WARNAI HASIL PREDIKSI
    pred_rgb = decode_mask(pred_mask)
    
    # 4. BUAT GAMBAR OVERLAY (Gabungan foto asli + hasil prediksi transparan)
    # 0.7 = 70% opacity foto asli, 0.5 = 50% opacity mask warna
    overlay = cv2.addWeighted(img_rgb, 0.7, pred_rgb, 0.5, 0)
    
    # 5. GAMBAR GRAFIK UNTUK DILIHAT
    has_mask = mask_path is not None and os.path.exists(mask_path)
    num_plots = 4 if has_mask else 3
    
    # Atur resolusi dan ukuran gambar laporan
    plt.figure(figsize=(16, 5))
    
    # Kotak 1: Gambar Asli
    plt.subplot(1, num_plots, 1)
    plt.title("1. Foto Asli", fontsize=14)
    plt.imshow(img_rgb)
    plt.axis('off')
    
    # Kotak 2: Mask Asli (Ground Truth - jika ada)
    if has_mask:
        gt_bgr = cv2.imread(mask_path)
        gt_rgb = cv2.cvtColor(gt_bgr, cv2.COLOR_BGR2RGB)
        if gt_rgb.shape[:2] != IMG_SIZE:
            gt_rgb = cv2.resize(gt_rgb, IMG_SIZE, interpolation=cv2.INTER_NEAREST)
        plt.subplot(1, num_plots, 2)
        plt.title("2. Ground Truth", fontsize=14)
        plt.imshow(gt_rgb)
        plt.axis('off')
        
    # Kotak 3: Hasil Prediksi Model
    plt.subplot(1, num_plots, 3 if has_mask else 2)
    plt.title("3. HasilPrediksi", fontsize=14)
    plt.imshow(pred_rgb)
    plt.axis('off')
    
    # Kotak 4: Hasil Overlay (Gabungan)
    plt.subplot(1, num_plots, 4 if has_mask else 3)
    plt.title("4. Overlay", fontsize=14)
    plt.imshow(overlay)
    plt.axis('off')
    
    plt.tight_layout()
    
    # Simpan hasil ke komputer
    save_path = os.path.join(OUTPUT_DIR, save_name)
    plt.savefig(save_path, bbox_inches='tight', dpi=150)
    print(f"[OK] Tersimpan -> {save_name}")
    plt.close()

if __name__ == "__main__":
    print(f"=== PROGRAM PREDIKSI VISUAL GULMA ===")
    print("[INFO] Mengaktifkan Model U-Net...")
    
    # Bangun kerangka model U-Net EfficientViT
    model = UNetEfficientViT(num_classes=3).to(device)
    
    # Masukkan "otak" model yang sudah pintar hasil training semalam
    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        print(f"[INFO] Otak AI berhasil dimuat dari {MODEL_PATH}")
    else:
        print(f"[ERROR] File bobot {MODEL_PATH} tidak ditemukan!")
        exit()
        
    # Ambil 5 gambar tes secara acak
    test_files = [f for f in os.listdir(TEST_IMG_DIR) if f.endswith(('.jpg', '.png'))]
    if len(test_files) == 0:
        print("[ERROR] Tidak ada gambar di folder test!")
        exit()
        
    import random
    random.shuffle(test_files)
    sample_files = test_files[:10] # Mengambil 30 gambar acak
    
    print(f"\n[INFO] Mulai menggambar prediksi untuk {len(sample_files)} gambar acak...\n")
    for idx, file in enumerate(sample_files):
        img_path = os.path.join(TEST_IMG_DIR, file)
        
        # Cari file mask yang bernama sama (.png)
        base_name = os.path.splitext(file)[0]
        mask_path = os.path.join(TEST_MASK_DIR, base_name + '.png')
        
        save_name = f"hasil_test_{idx+1}_{base_name}.jpg"
        predict_and_visualize(model, img_path, mask_path, save_name)
        
    print(f"\n[SELESAI] Silakan cek gambar hasilnya di folder:")
    print(f" -> {OUTPUT_DIR}")
