import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import time

# ==========================================
# Cek Ketersediaan GPU (PyTorch)
# ==========================================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if torch.cuda.is_available():
    print(f"[INFO] Ditemukan GPU: {torch.cuda.get_device_name(0)}. Akselerasi Aktif!")
else:
    print("[WARNING] Tidak ditemukan GPU CUDA. Menggunakan CPU (Sangat lambat).")

# ==========================================
# KONFIGURASI UMUM
# ==========================================
IMG_SIZE = (512, 512)
BATCH_SIZE = 4
EPOCHS = 30
NUM_CLASSES = 3

BASE_DIR = r"c:\Users\ACER\Documents\KULIAH\TA (SKRIPSI)\segmentasi\dataset_split_512"
TRAIN_IMG_DIR = os.path.join(BASE_DIR, 'train', 'images')
TRAIN_MASK_DIR = os.path.join(BASE_DIR, 'train', 'masks')
VAL_IMG_DIR = os.path.join(BASE_DIR, 'val', 'images')
VAL_MASK_DIR = os.path.join(BASE_DIR, 'val', 'masks')
TEST_IMG_DIR = os.path.join(BASE_DIR, 'test', 'images')
TEST_MASK_DIR = os.path.join(BASE_DIR, 'test', 'masks')

COLOR_TANAMAN = np.array([61, 245, 61])
COLOR_GULMA = np.array([250, 50, 83])

# ==========================================
# DATASET (PYTORCH)
# ==========================================
class SegmentationDataset(Dataset):
    def __init__(self, img_dir, mask_dir, is_train=False):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.is_train = is_train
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
        
        # PERBAIKAN FATAL: Paksa resize ke 512x512 karena data uji berukuran 2048x2048
        img = cv2.resize(img, (512, 512), interpolation=cv2.INTER_AREA)
        
        base_name = os.path.splitext(file)[0]
        mask_path = os.path.join(self.mask_dir, base_name + '.png')
        mask = cv2.imread(mask_path)
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2RGB)
        
        mask = cv2.resize(mask, (512, 512), interpolation=cv2.INTER_NEAREST)
        
        # AUGMENTASI DATA (Hanya saat Training)
        if self.is_train:
            if np.random.rand() > 0.5:
                img = np.fliplr(img).copy()
                mask = np.fliplr(mask).copy()
            if np.random.rand() > 0.5:
                img = np.flipud(img).copy()
                mask = np.flipud(mask).copy()
                
        img = img.astype(np.float32) / 255.0
        img = (img - self.mean) / self.std
        img = np.transpose(img, (2, 0, 1))
        
        mask_encoded = self.map_mask_to_classes(mask)
        return torch.tensor(img, dtype=torch.float32), torch.tensor(mask_encoded, dtype=torch.long)

# ==========================================
# ARSITEKTUR U-NET (MOBILENETV2 BACKBONE)
# ==========================================
class DecoderBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv1 = nn.Conv2d(out_channels + skip_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu2 = nn.ReLU(inplace=True)

    def forward(self, x, skip):
        x = self.up(x)
        if skip is not None:
            import torch.nn.functional as F
            diffY = skip.size()[2] - x.size()[2]
            diffX = skip.size()[3] - x.size()[3]
            x = F.pad(x, [diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2])
            x = torch.cat([x, skip], dim=1)
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu1(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu2(x)
        return x

class UNetMobileNetV2(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()
        self.encoder = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1).features
        self.dec1 = DecoderBlock(1280, 96, 256)
        self.dec2 = DecoderBlock(256, 32, 128)
        self.dec3 = DecoderBlock(128, 24, 64)
        self.dec4 = DecoderBlock(64, 16, 32)
        
        self.final_up = nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2)
        self.final_conv = nn.Conv2d(16, num_classes, kernel_size=1)
        
    def forward(self, x):
        features = []
        for i, module in enumerate(self.encoder):
            x = module(x)
            if i in [1, 3, 6, 13]: 
                features.append(x)
                
        d1 = self.dec1(x, features[3])
        d2 = self.dec2(d1, features[2])
        d3 = self.dec3(d2, features[1])
        d4 = self.dec4(d3, features[0])
        
        out = self.final_up(d4)
        out = self.final_conv(out)
        return out

# ==========================================
# TVERSKY LOSS + CROSS ENTROPY
# ==========================================
class TverskyLoss(nn.Module):
    def __init__(self, alpha=0.3, beta=0.7, smooth=1.0):
        super().__init__()
        # alpha menahan False Positives, beta sangat menghukum False Negatives
        # Semakin tinggi beta, model dipaksa memperbesar recall/tebakan.
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth

    def forward(self, inputs, targets):
        inputs = torch.softmax(inputs, dim=1)
        targets_one_hot = torch.nn.functional.one_hot(targets, num_classes=3).permute(0, 3, 1, 2).float()
        
        TP = (inputs * targets_one_hot).sum(dim=(2, 3))
        FP = ((1 - targets_one_hot) * inputs).sum(dim=(2, 3))
        FN = (targets_one_hot * (1 - inputs)).sum(dim=(2, 3))
        
        Tversky = (TP + self.smooth) / (TP + self.alpha * FP + self.beta * FN + self.smooth)
        
        # Bobot untuk kelas Gulma (index 2) diperberat
        weights = torch.tensor([0.2, 1.0, 3.0], device=inputs.device)
        return ((1 - Tversky) * weights).mean()

class CombinedLoss(nn.Module):
    def __init__(self, ce_weights):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(weight=ce_weights)
        self.tversky = TverskyLoss(alpha=0.3, beta=0.7)

    def forward(self, inputs, targets):
        return self.ce(inputs, targets) + self.tversky(inputs, targets)

# ==========================================
# TRAINING LOOP MANUAL
# ==========================================
def calculate_iou(preds, labels, num_classes=3):
    preds = torch.argmax(preds, dim=1)
    ious = []
    for cls in range(num_classes):
        pred_inds = preds == cls
        target_inds = labels == cls
        intersection = (pred_inds[target_inds]).long().sum().item()
        union = pred_inds.long().sum().item() + target_inds.long().sum().item() - intersection
        if union == 0:
            ious.append(float('nan'))
        else:
            ious.append(float(intersection) / float(max(union, 1)))
    return np.nanmean(ious)

def train_model():
    print("[INFO] Menginisialisasi Dataset & DataLoader PyTorch (Dengan Augmentasi)...")
    train_dataset = SegmentationDataset(TRAIN_IMG_DIR, TRAIN_MASK_DIR, is_train=True)
    val_dataset = SegmentationDataset(VAL_IMG_DIR, VAL_MASK_DIR, is_train=False)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    print("[INFO] Membangun Model U-Net + MobileNetV2 (PyTorch)...")
    model = UNetMobileNetV2(num_classes=NUM_CLASSES).to(device)
    
    # PENAJAMAN FOKUS GULMA:
    # Mengembalikan bobot ke settingan emas yang terbukti stabil untuk meredam zig-zag
    class_weights = torch.tensor([0.5, 1.0, 2.0], dtype=torch.float32).to(device)
    criterion = CombinedLoss(ce_weights=class_weights)
    
    # Menurunkan Learning Rate secara drastis dari 1e-3 ke 1e-4 agar update bobot lebih halus
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3, verbose=True)
    
    best_val_loss = float('inf')
    checkpoint_path = os.path.join(BASE_DIR, 'best_model_unet_tversky.pth')
    
    patience_counter = 0
    patience_limit = 7
    
    history_train_loss = []
    history_val_loss = []
    history_train_iou = []
    history_val_iou = []

    print("\n[INFO] Memulai Proses Training (CrossEntropy + Tversky Loss)...")
    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0
        train_iou = 0.0
        start_time = time.time()
        
        for batch_idx, (images, masks) in enumerate(train_loader):
            images = images.to(device)
            masks = masks.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            train_iou += calculate_iou(outputs, masks, NUM_CLASSES)
            
            if (batch_idx + 1) % 5 == 0:
                print(f"\rEpoch [{epoch+1}/{EPOCHS}] Batch [{batch_idx+1}/{len(train_loader)}] Loss: {loss.item():.4f}", end="")
                
        train_loss /= len(train_loader)
        train_iou /= len(train_loader)
        
        model.eval()
        val_loss = 0.0
        val_iou = 0.0
        with torch.no_grad():
            for images, masks in val_loader:
                images = images.to(device)
                masks = masks.to(device)
                outputs = model(images)
                loss = criterion(outputs, masks)
                val_loss += loss.item()
                val_iou += calculate_iou(outputs, masks, NUM_CLASSES)
                
        val_loss /= len(val_loader)
        val_iou /= len(val_loader)
        
        epoch_time = time.time() - start_time
        print(f"\nEpoch [{epoch+1}/{EPOCHS}] Selesai dalam {epoch_time:.0f} detik")
        print(f"Train Loss: {train_loss:.4f} | Train IoU: {train_iou:.4f} | Val Loss: {val_loss:.4f} | Val IoU: {val_iou:.4f}")
        
        scheduler.step(val_loss)
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), checkpoint_path)
            print(f" -> Model lebih baik ditemukan! Tersimpan di {checkpoint_path}")
            patience_counter = 0
        else:
            patience_counter += 1
            print(f" -> Tidak ada peningkatan. Kesempatan Early Stopping: {patience_counter}/{patience_limit}")
            
        if patience_counter >= patience_limit:
            print("[INFO] Early Stopping dipicu! Model sudah tidak bisa belajar lagi. Menghentikan training.")
            break
            
        history_train_loss.append(train_loss)
        history_val_loss.append(val_loss)
        history_train_iou.append(train_iou)
        history_val_iou.append(val_iou)
            
    print("\n[INFO] Training Selesai. Membuat grafik riwayat pelatihan...")
    
    # Plotting Grafik Loss dan IoU
    epochs_range = range(1, len(history_train_loss) + 1)
    
    plt.figure(figsize=(14, 5))
    
    # Grafik Loss
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, history_train_loss, label='Train Loss', color='blue', marker='o')
    plt.plot(epochs_range, history_val_loss, label='Validation Loss', color='red', marker='x')
    plt.title('Grafik Pergerakan Loss (Makin Turun Makin Baik)')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    
    # Grafik IoU / Akurasi Area
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, history_train_iou, label='Train IoU', color='green', marker='o')
    plt.plot(epochs_range, history_val_iou, label='Validation IoU', color='orange', marker='x')
    plt.title('Grafik Pergerakan mIoU (Makin Naik Makin Baik)')
    plt.xlabel('Epoch')
    plt.ylabel('mIoU')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    
    plt.tight_layout()
    history_path = os.path.join(BASE_DIR, 'training_history_unet_tversky.png')
    plt.savefig(history_path, dpi=150)
    plt.close()
    
    print(f"[OK] Grafik Riwayat Pelatihan berhasil disimpan di: {history_path}")
    
    return model

# ==========================================
# EVALUASI & REPORT
# ==========================================
def evaluate_model(model):
    print("\n[INFO] Menjalankan Prediksi pada Data Test untuk Laporan Akhir...")
    test_dataset = SegmentationDataset(TEST_IMG_DIR, TEST_MASK_DIR)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    model.eval()
    cm = np.zeros((3, 3), dtype=np.int64)
    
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
    
    TP = np.diag(cm)
    FP = cm.sum(axis=0) - TP
    FN = cm.sum(axis=1) - TP
    
    with np.errstate(divide='ignore', invalid='ignore'):
        precision = np.nan_to_num(TP / (TP + FP))
        recall = np.nan_to_num(TP / (TP + FN))
        f1 = np.nan_to_num(2 * (precision * recall) / (precision + recall))
        
    support = cm.sum(axis=1)
    global_acc = TP.sum() / cm.sum()
    
    ious = []
    for i in range(3):
        intersection = cm[i, i]
        union = np.sum(cm[i, :]) + np.sum(cm[:, i]) - intersection
        iou = intersection / float(max(union, 1))
        ious.append(iou)
        
    mean_iou = np.mean(ious)
    macro_f1 = np.mean(f1)
    
    print("=======================================================================")
    print("DETAILED CLASSIFICATION REPORT (CE + TVERSKY LOSS)")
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
    
    row_sums = cm.sum(axis=1)[:, np.newaxis]
    row_sums[row_sums == 0] = 1 
    cm_normalized = cm.astype('float') / row_sums
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm_normalized, annot=True, fmt=".2%", cmap="Blues", 
                xticklabels=target_names, yticklabels=target_names)
    
    plt.title('Confusion Matrix (CE + Tversky)', fontsize=14)
    plt.ylabel('Label Sebenarnya (Ground Truth)', fontsize=12)
    plt.xlabel('Prediksi Model', fontsize=12)
    
    cm_path = os.path.join(BASE_DIR, 'confusion_matrix_unet_tversky.png')
    plt.savefig(cm_path, bbox_inches='tight', dpi=150)
    print(f"[OK] Gambar Confusion Matrix tersimpan di: {cm_path}")
    plt.close()

if __name__ == '__main__':
    print("=== PROGRAM PELATIHAN SEGMENTASI PYTORCH (GPU/CUDA) ===")
    
    # 1. Jalankan Training (Sekarang menggunakan Tversky Loss)
    model = train_model()
    
    # 2. Setelah selesai, langsung muat dan jalankan evaluasi komprehensif
    checkpoint_path = os.path.join(BASE_DIR, 'best_model_unet_tversky.pth')
    if os.path.exists(checkpoint_path):
        print(f"\n[INFO] Memuat Model Terbaik dari {checkpoint_path} untuk dievaluasi...")
        # weights_only=True direkomendasikan untuk keamanan PyTorch versi baru
        model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
        
    evaluate_model(model)
