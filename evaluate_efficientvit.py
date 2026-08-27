import os
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support, accuracy_score
from torch.utils.data import Dataset, DataLoader

# Import arsitektur dari train_efficientvit
from train_efficientvit import UNetEfficientViT, device, BASE_DIR, TEST_IMG_DIR, TEST_MASK_DIR, BATCH_SIZE, COLOR_TANAMAN, COLOR_GULMA

class StandaloneTestDataset(Dataset):
    def __init__(self, img_dir, mask_dir):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.img_files = sorted([f for f in os.listdir(img_dir) if f.endswith(('.jpg', '.png'))])
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __len__(self):
        return len(self.img_files)
        
    def map_mask_to_classes(self, mask):
        out = np.zeros((mask.shape[0], mask.shape[1]), dtype=np.int64)
        dist_tanaman = np.linalg.norm(mask - COLOR_TANAMAN, axis=-1)
        dist_gulma = np.linalg.norm(mask - COLOR_GULMA, axis=-1)
        
        threshold = 30
        mask_tanaman = dist_tanaman < threshold
        mask_gulma = dist_gulma < threshold
        
        out[mask_tanaman] = 1
        out[mask_gulma] = 2
        return out

    def __getitem__(self, idx):
        file = self.img_files[idx]
        img_path = os.path.join(self.img_dir, file)
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        base_name = os.path.splitext(file)[0]
        mask_path = os.path.join(self.mask_dir, base_name + '.png')
        mask = cv2.imread(mask_path)
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2RGB)
        
        # PAKSA RESIZE KE 512x512 agar 100% sejajar dengan train_efficientvit.py
        img = cv2.resize(img, (512, 512), interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask, (512, 512), interpolation=cv2.INTER_NEAREST)
                
        img = img.astype(np.float32) / 255.0
        img = (img - self.mean) / self.std
        img = np.transpose(img, (2, 0, 1))
        
        mask_encoded = self.map_mask_to_classes(mask)
        return torch.tensor(img, dtype=torch.float32), torch.tensor(mask_encoded, dtype=torch.long)

def run_evaluation():
    print("[INFO] Menginisialisasi Dataset & DataLoader Khusus EfficientViT (512x512)...")
    test_dataset = StandaloneTestDataset(TEST_IMG_DIR, TEST_MASK_DIR)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    print("[INFO] Membangun Model U-Net + EfficientViT...")
    model = UNetEfficientViT(num_classes=3).to(device)
    
    checkpoint_path = os.path.join(BASE_DIR, 'best_model_efficientvit.pth')
    if os.path.exists(checkpoint_path):
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        print(f"[INFO] Bobot model berhasil dimuat dari {checkpoint_path}")
    else:
        print(f"[ERROR] File bobot {checkpoint_path} tidak ditemukan!")
        return

    model.eval()
    cm = np.zeros((3, 3), dtype=np.int64)
    
    print("\n[INFO] Menjalankan Prediksi pada Data Test...")
    with torch.no_grad():
        for i, (images, masks) in enumerate(test_loader):
            print(f"\rMemproses batch uji {i+1}/{len(test_loader)}", end="")
            images = images.to(device)
            outputs = model(images)
            preds = torch.argmax(outputs, dim=1).cpu().numpy().flatten()
            labels = masks.numpy().flatten()
            
            cm += confusion_matrix(labels, preds, labels=[0, 1, 2])
            
    print("\n\nSedang menghitung metrik evaluasi EfficientViT...\n")
    
    target_names = ['Background', 'Tanaman', 'Gulma']
    
    TP = np.diag(cm)
    FP = cm.sum(axis=0) - TP
    FN = cm.sum(axis=1) - TP
    
    with np.errstate(divide='ignore', invalid='ignore'):
        precision = np.where((TP + FP) == 0, 0, TP / (TP + FP))
        recall = np.where((TP + FN) == 0, 0, TP / (TP + FN))
        f1 = np.where((precision + recall) == 0, 0, 2 * (precision * recall) / (precision + recall))
    
    support = cm.sum(axis=1)
    global_acc = np.sum(TP) / np.sum(cm)
    
    ious = []
    for i in range(3):
        intersection = TP[i]
        union = np.sum(cm[i, :]) + np.sum(cm[:, i]) - intersection
        iou = intersection / float(max(union, 1))
        ious.append(iou)
        
    mean_iou = np.mean(ious)
    macro_f1 = np.mean(f1)
    
    print("=======================================================================")
    print("DETAILED CLASSIFICATION REPORT & IoU (EfficientViT Transformer)")
    print("=======================================================================")
    print(f"{'Kelas':>15} {'IoU':>8} {'Precision':>9} {'Recall':>8} {'F1-Score':>8} {'Support (Pixel)':>15}")
    
    for i in range(3):
        print(f"{target_names[i]:>15} {ious[i]:8.4f} {precision[i]:9.4f} {recall[i]:8.4f} {f1[i]:8.4f} {support[i]:15.1f}")
        
    print("-" * 71)
    print(f"Global Accuracy  : {global_acc:.4f}")
    print(f"Mean IoU (mIoU)  : {mean_iou:.4f}")
    print(f"Macro F1-Score   : {macro_f1:.4f}")
    print("=======================================================================\n")
    
    # Simpan Gambar Confusion Matrix
    row_sums = cm.sum(axis=1)[:, np.newaxis]
    row_sums[row_sums == 0] = 1
    cm_normalized = cm.astype('float') / row_sums
    
    annot_data = np.empty_like(cm, dtype=object)
    for i in range(3):
        for j in range(3):
            annot_data[i, j] = f"{cm_normalized[i, j]:.2%}\n({cm[i, j]:,})"
            
    plt.figure(figsize=(9, 7))
    sns.heatmap(cm_normalized, annot=annot_data, fmt="", cmap="Blues", 
                xticklabels=target_names, yticklabels=target_names,
                vmin=0.0, vmax=1.0)
    
    plt.title('Confusion Matrix (EfficientViT Transformer)', fontsize=14)
    plt.ylabel('Label Sebenarnya (Ground Truth)', fontsize=12)
    plt.xlabel('Prediksi Model', fontsize=12)
    
    cm_path = os.path.join(BASE_DIR, 'confusion_matrix_result_efficientvit.png')
    plt.savefig(cm_path, bbox_inches='tight', dpi=150)
    print(f"[OK] Gambar Confusion Matrix tersimpan di: {cm_path}")
    plt.close()

if __name__ == "__main__":
    run_evaluation()
