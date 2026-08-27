import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Kita gunakan ai_edge_litert (Pustaka TFLite ringan buatan Google) 
# agar terhindar dari error Protobuf / TensorFlow yang berat di Windows.
try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    try:
        import tensorflow as tf
        Interpreter = tf.lite.Interpreter
    except ImportError:
        print("[ERROR] Tolong jalankan: pip install ai-edge-litert")
        exit()

# Konfigurasi Path
BASE_DIR = r"c:\Users\ACER\Documents\KULIAH\TA (SKRIPSI)\segmentasi"
TEST_IMG_DIR = os.path.join(BASE_DIR, 'dataset_split_512', 'test', 'images')

# Ambil file TFLite dari folder saved_model
TFLITE_MODEL_PATH = os.path.join(BASE_DIR, 'saved_model', 'best_model_unet_float32.tflite')

# Folder untuk menyimpan hasil gambar tes TFLite
OUTPUT_DIR = os.path.join(BASE_DIR, 'dataset_split_512', 'hasil_prediksi_tflite')
os.makedirs(OUTPUT_DIR, exist_ok=True)

IMG_SIZE = (512, 512)
COLOR_TANAMAN = np.array([61, 245, 61])
COLOR_GULMA = np.array([250, 50, 83])

def decode_mask(mask_class):
    """ Menerjemahkan output AI kembali ke warna RGB """
    h, w = mask_class.shape
    mask_rgb = np.zeros((h, w, 3), dtype=np.uint8)
    mask_rgb[mask_class == 1] = COLOR_TANAMAN
    mask_rgb[mask_class == 2] = COLOR_GULMA
    return mask_rgb

def predict_tflite():
    print(f"[INFO] Memuat model TFLite dari:\n -> {TFLITE_MODEL_PATH}")
    if not os.path.exists(TFLITE_MODEL_PATH):
        print("[ERROR] File TFLite tidak ditemukan!")
        return

    # Inisialisasi Otak TFLite
    interpreter = Interpreter(model_path=TFLITE_MODEL_PATH)
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    input_shape = input_details[0]['shape']
    print(f"[INFO] Format Input yang diminta Android: {input_shape}")
    
    # Ambil 5 gambar tes secara acak
    test_files = [f for f in os.listdir(TEST_IMG_DIR) if f.endswith(('.jpg', '.png'))]
    import random
    random.shuffle(test_files)
    sample_files = test_files[:5]
    
    print("\n[INFO] Mulai mendeteksi menggunakan format Android (TFLite)...")
    for idx, file in enumerate(sample_files):
        img_path = os.path.join(TEST_IMG_DIR, file)
        
        # 1. Baca dan Resize Gambar
        img_bgr = cv2.imread(img_path)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        
        if img_rgb.shape[:2] != IMG_SIZE:
            img_rgb = cv2.resize(img_rgb, IMG_SIZE, interpolation=cv2.INTER_LINEAR)
            
        # 2. Normalisasi Gambar (Sama seperti saat training)
        img_for_tensor = img_rgb.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        img_for_tensor = (img_for_tensor - mean) / std
        
        # 3. Sesuaikan urutan dimensi untuk TFLite (NCHW vs NHWC)
        if input_shape[1] == 3:
            # Jika formatnya (1, 3, 512, 512)
            input_tensor = np.transpose(img_for_tensor, (2, 0, 1))
            input_tensor = np.expand_dims(input_tensor, axis=0)
        else:
            # Jika formatnya (1, 512, 512, 3) -> Format Asli Android
            input_tensor = np.expand_dims(img_for_tensor, axis=0)
            
        # 4. Lakukan Eksekusi (Inference)
        interpreter.set_tensor(input_details[0]['index'], input_tensor)
        interpreter.invoke()
        output = interpreter.get_tensor(output_details[0]['index'])
        
        # 5. Terjemahkan Output
        if output.shape[1] == 3: # Format NCHW
            pred_mask = np.argmax(output, axis=1).squeeze(0)
        else: # Format NHWC
            pred_mask = np.argmax(output, axis=-1).squeeze(0)
            
        # 6. Gambar Hasilnya
        pred_rgb = decode_mask(pred_mask)
        overlay = cv2.addWeighted(img_rgb, 0.7, pred_rgb, 0.5, 0)
        
        plt.figure(figsize=(10, 5))
        plt.subplot(1, 2, 1)
        plt.title("Kamera Asli")
        plt.imshow(img_rgb)
        plt.axis('off')
        
        plt.subplot(1, 2, 2)
        plt.title("Hasil Deteksi TFLite")
        plt.imshow(overlay)
        plt.axis('off')
        
        plt.tight_layout()
        save_name = f"tflite_test_{idx+1}_{os.path.splitext(file)[0]}.jpg"
        save_path = os.path.join(OUTPUT_DIR, save_name)
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        plt.close()
        print(f"[OK] {save_name} tersimpan.")

    print(f"\n[SELESAI] Hasil tes TFLite bisa dilihat di:\n -> {OUTPUT_DIR}")

if __name__ == '__main__':
    predict_tflite()
