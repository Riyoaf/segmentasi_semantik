import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support, accuracy_score
from torch.utils.data import DataLoader

from train_model_pytorch_tversky import UNetMobileNetV2, SegmentationDataset, device, BASE_DIR, TEST_IMG_DIR, TEST_MASK_DIR, BATCH_SIZE

def run_evaluation():
    print("[INFO] Menginisialisasi Dataset & DataLoader PyTorch...")
    test_dataset = SegmentationDataset(TEST_IMG_DIR, TEST_MASK_DIR)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    print("[INFO] Memuat Model UNET MobileNetV2 + CE/Tverky...")
    model = UNetMobileNetV2(num_classes=3).to(device)
    
    checkpoint_path = os.path.join(BASE_DIR, 'best_model_unet_tversky.pth')
    if os.path.exists(checkpoint_path):
        model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=False))
        print(f"[INFO] Bobot model berhasil dimuat dari {checkpoint_path}")
    else:
        print("[ERROR] Model tidak ditemukan!")
        return

    model.eval()
    
    # Matriks progresif untuk menghemat RAM
    cm = np.zeros((3, 3), dtype=np.int64)
    
    print("\n[INFO] Menjalankan Prediksi pada Data Test...")
    with torch.no_grad():
        for i, (images, masks) in enumerate(test_loader):
            print(f"\rMemproses batch uji {i+1}/{len(test_loader)}", end="")
            images = images.to(device)
            outputs = model(images)
            preds = torch.argmax(outputs, dim=1).cpu().numpy().flatten()
            labels = masks.numpy().flatten()
            
            # Hitung confusion matrix per batch lalu tambahkan
            cm += confusion_matrix(labels, preds, labels=[0, 1, 2])
            
    print("\n\nSedang menghitung metrik evaluasi pada seluruh data uji...\n")
    
    target_names = ['Background', 'Tanaman', 'Gulma']
    
    # Hitung TP, FP, FN dari Confusion Matrix secara manual
    TP = np.diag(cm)
    FP = cm.sum(axis=0) - TP
    FN = cm.sum(axis=1) - TP
    
    with np.errstate(divide='ignore', invalid='ignore'):
        precision = np.where((TP + FP) == 0, 0, TP / (TP + FP))
        recall = np.where((TP + FN) == 0, 0, TP / (TP + FN))
        f1 = np.where((precision + recall) == 0, 0, 2 * (precision * recall) / (precision + recall))
    
    support = cm.sum(axis=1)
    global_acc = np.sum(TP) / np.sum(cm)
    
    # Hitung IoU
    ious = []
    for i in range(3):
        intersection = TP[i]
        union = np.sum(cm[i, :]) + np.sum(cm[:, i]) - intersection
        iou = intersection / float(max(union, 1))
        ious.append(iou)
        
    mean_iou = np.mean(ious)
    macro_f1 = np.mean(f1)
    
    # --- PRINT DETAILED REPORT ---
    print("=======================================================================")
    print("DETAILED CLASSIFICATION REPORT & IoU")
    print("=======================================================================")
    print(f"{'Kelas':>15} {'IoU':>8} {'Precision':>9} {'Recall':>8} {'F1-Score':>8} {'Support (Pixel)':>15}")
    
    for i in range(3):
        print(f"{target_names[i]:>15} {ious[i]:8.4f} {precision[i]:9.4f} {recall[i]:8.4f} {f1[i]:8.4f} {support[i]:15.1f}")
        
    print("-" * 71)
    print(f"Global Accuracy  : {global_acc:.4f}")
    print(f"Mean IoU (mIoU)  : {mean_iou:.4f}")
    print(f"Macro F1-Score   : {macro_f1:.4f}")
    print("=======================================================================\n")
    
    print("Menampilkan Confusion Matrix...")
    
    # Hitung Persentase (Normalized Confusion Matrix) untuk pewarnaan yang adil
    row_sums = cm.sum(axis=1)[:, np.newaxis]
    row_sums[row_sums == 0] = 1 # Hindari pembagian dengan nol
    cm_normalized = cm.astype('float') / row_sums
    
    # Buat teks kustom: "Persentase\n(Jumlah Aktual)"
    annot_data = np.empty_like(cm, dtype=object)
    for i in range(3):
        for j in range(3):
            annot_data[i, j] = f"{cm_normalized[i, j]:.2%}\n({cm[i, j]:,})"
            
    plt.figure(figsize=(9, 7))
    
    # Gunakan cm_normalized sebagai dasar warna (agar kelas kecil tetap terlihat warnanya)
    # Gunakan annot_data sebagai teks yang ditampilkan
    sns.heatmap(cm_normalized, annot=annot_data, fmt="", cmap="Blues", 
                xticklabels=target_names, yticklabels=target_names,
                vmin=0.0, vmax=1.0) # Skala warna dari 0% hingga 100%
    
    plt.title('Confusion Matrix (UNET MobileV2 + CE,Tverky)', fontsize=14)
    plt.ylabel('Label Sebenarnya (Ground Truth)', fontsize=12)
    plt.xlabel('Prediksi Model', fontsize=12)
    
    cm_path = os.path.join(BASE_DIR, 'confusion_matrix_result_unet_tversky.png')
    plt.savefig(cm_path, bbox_inches='tight', dpi=150)
    print(f"[OK] Gambar Confusion Matrix tersimpan di: {cm_path}")
    plt.close()

if __name__ == "__main__":
    run_evaluation()
