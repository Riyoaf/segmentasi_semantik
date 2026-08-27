import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv2D, Conv2DTranspose, concatenate, BatchNormalization
from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau, EarlyStopping
from sklearn.metrics import classification_report, confusion_matrix

# Cek Ketersediaan GPU
physical_devices = tf.config.list_physical_devices('GPU')
if physical_devices:
    print(f"[INFO] Ditemukan {len(physical_devices)} GPU. GPU siap digunakan untuk akselerasi!")
    # Mencegah TensorFlow memakai semua memori VRAM sekaligus
    for device in physical_devices:
        try:
            tf.config.experimental.set_memory_growth(device, True)
        except:
            pass
else:
    print("[WARNING] Tidak ditemukan GPU. Proses training akan berjalan di CPU dan mungkin sangat lambat.")

# ==========================================
# KONFIGURASI UMUM
# ==========================================
IMG_SIZE = (512, 512)
BATCH_SIZE = 4       # Diatur ke 4 karena VRAM 6GB agar tidak Out of Memory
EPOCHS = 30
NUM_CLASSES = 3      # 0: Background, 1: Tanaman, 2: Gulma

BASE_DIR = r"c:\Users\ACER\Documents\KULIAH\TA (SKRIPSI)\segmentasi\dataset_split_512"
TRAIN_IMG_DIR = os.path.join(BASE_DIR, 'train', 'images')
TRAIN_MASK_DIR = os.path.join(BASE_DIR, 'train', 'masks')
VAL_IMG_DIR = os.path.join(BASE_DIR, 'val', 'images')
VAL_MASK_DIR = os.path.join(BASE_DIR, 'val', 'masks')
TEST_IMG_DIR = os.path.join(BASE_DIR, 'test', 'images')
TEST_MASK_DIR = os.path.join(BASE_DIR, 'test', 'masks')

# Warna Target (RGB) Sesuai Konfirmasi
COLOR_TANAMAN = np.array([61, 245, 61])
COLOR_GULMA = np.array([250, 50, 83])

# ==========================================
# DATA GENERATOR (CUSTOM SEQUENCE)
# ==========================================
class SegmentationDataGenerator(tf.keras.utils.Sequence):
    def __init__(self, img_dir, mask_dir, batch_size, img_size, is_training=True, **kwargs):
        super().__init__(**kwargs)
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.batch_size = batch_size
        self.img_size = img_size
        self.is_training = is_training
        
        # Hanya gunakan file yang memiliki ekstensi valid
        self.img_files = sorted([f for f in os.listdir(img_dir) if f.endswith(('.jpg', '.png'))])
        
        # Konstanta Normalisasi ImageNet
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        
    def __len__(self):
        return int(np.ceil(len(self.img_files) / float(self.batch_size)))
    
    def on_epoch_end(self):
        if self.is_training:
            np.random.shuffle(self.img_files)
            
    def map_mask_to_classes(self, mask):
        # mask berformat RGB
        # Inisialisasi semua sebagai Background (0)
        out = np.zeros((mask.shape[0], mask.shape[1]), dtype=np.int32)
        
        # Hitung jarak Euclidean ke warna target
        dist_tanaman = np.linalg.norm(mask - COLOR_TANAMAN, axis=-1)
        dist_gulma = np.linalg.norm(mask - COLOR_GULMA, axis=-1)
        
        # Batas toleransi perbedaan warna (antisipasi noise piksel)
        threshold = 30
        
        mask_tanaman = dist_tanaman < threshold
        mask_gulma = dist_gulma < threshold
        
        # Tetapkan kelas (Jika bentrok, prioritas ke gulma atau biarkan saja karena biasanya tidak bentrok)
        out[mask_tanaman] = 1
        out[mask_gulma] = 2
        
        # Konversi ke format One-Hot Encoding: bentuk (512, 512, 3)
        out_one_hot = tf.keras.utils.to_categorical(out, num_classes=NUM_CLASSES)
        return out_one_hot

    def __getitem__(self, idx):
        batch_files = self.img_files[idx * self.batch_size : (idx + 1) * self.batch_size]
        
        batch_x = []
        batch_y = []
        
        for file in batch_files:
            # Load Image
            img_path = os.path.join(self.img_dir, file)
            img = cv2.imread(img_path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) # Wajib RGB
            
            # Normalisasi ImageNet (Manual)
            img = img.astype(np.float32) / 255.0
            img = (img - self.mean) / self.std
            
            # Load Mask
            base_name = os.path.splitext(file)[0]
            mask_path = os.path.join(self.mask_dir, base_name + '.png')
            mask = cv2.imread(mask_path)
            if mask is None:
                continue # Jika mask tidak ada, lewati
            mask = cv2.cvtColor(mask, cv2.COLOR_BGR2RGB)
            
            # Konversi warna mask menjadi ID kelas
            mask_encoded = self.map_mask_to_classes(mask)
            
            batch_x.append(img)
            batch_y.append(mask_encoded)
            
        return np.array(batch_x, dtype=np.float32), np.array(batch_y, dtype=np.float32)

# ==========================================
# ARSITEKTUR U-NET DENGAN MOBILENETV2
# ==========================================
def build_unet_mobilenetv2(input_shape=(512, 512, 3), num_classes=3):
    inputs = Input(shape=input_shape)
    
    # Encoder: MobileNetV2 Pre-trained on ImageNet
    encoder = MobileNetV2(input_tensor=inputs, weights="imagenet", include_top=False, alpha=1.0)
    
    # Ambil output layer dari berbagai ukuran untuk Skip-Connections
    # 512x512
    s1 = encoder.layers[0].output
    # 256x256
    s2 = encoder.get_layer("block_1_expand_relu").output
    # 128x128
    s3 = encoder.get_layer("block_3_expand_relu").output
    # 64x64
    s4 = encoder.get_layer("block_6_expand_relu").output
    # 32x32 (Bridge)
    b1 = encoder.get_layer("block_13_expand_relu").output
    
    # Decoder Block
    def decoder_block(x, skip, filters):
        x = Conv2DTranspose(filters, (2, 2), strides=(2, 2), padding="same")(x)
        if skip is not None:
            x = concatenate([x, skip])
        x = Conv2D(filters, (3, 3), padding="same", activation="relu")(x)
        x = BatchNormalization()(x)
        x = Conv2D(filters, (3, 3), padding="same", activation="relu")(x)
        x = BatchNormalization()(x)
        return x

    d1 = decoder_block(b1, s4, 256) # 64x64
    d2 = decoder_block(d1, s3, 128) # 128x128
    d3 = decoder_block(d2, s2, 64)  # 256x256
    d4 = decoder_block(d3, s1, 32)  # 512x512
    
    # Layer Output akhir
    outputs = Conv2D(num_classes, (1, 1), padding="same", activation="softmax", dtype=tf.float32)(d4)
    
    model = Model(inputs, outputs, name="UNet_MobileNetV2")
    return model

# ==========================================
# METRIK TAMBAHAN (Mean IoU Dasar)
# ==========================================
def custom_iou(y_true, y_pred):
    y_pred = tf.argmax(y_pred, axis=-1)
    y_true = tf.argmax(y_true, axis=-1)
    
    # Menghitung IoU (Abaikan Background kelas 0, fokus ke Tanaman dan Gulma)
    # Ini adalah aproksimasi cepat untuk monitoring training
    intersection = tf.reduce_sum(tf.cast(y_true == y_pred, tf.float32))
    union = tf.reduce_sum(tf.cast(y_true >= 0, tf.float32))
    return intersection / (union + tf.keras.backend.epsilon())

# ==========================================
# EVALUASI & REPORT
# ==========================================
def evaluate_model(model, test_gen):
    print("\n[INFO] Menjalankan Prediksi pada Data Test untuk Metrik Lengkap...")
    y_true_all = []
    y_pred_all = []
    
    # Progress bar iterasi manual
    import sys
    total_batches = len(test_gen)
    for i in range(total_batches):
        sys.stdout.write(f"\rMemproses batch uji {i+1}/{total_batches}")
        sys.stdout.flush()
        
        x, y_true = test_gen[i]
        y_pred = model.predict(x, verbose=0)
        
        # Argmax: konversi (batch, 512, 512, 3) -> (batch, 512, 512)
        y_true_cls = np.argmax(y_true, axis=-1).flatten()
        y_pred_cls = np.argmax(y_pred, axis=-1).flatten()
        
        y_true_all.append(y_true_cls)
        y_pred_all.append(y_pred_cls)
        
    print() # Newline
    y_true_all = np.concatenate(y_true_all)
    y_pred_all = np.concatenate(y_pred_all)
    
    target_names = ['Background (0)', 'Tanaman (1)', 'Gulma (2)']
    
    print("\n=======================================================")
    print("                 CLASSIFICATION REPORT                 ")
    print("=======================================================")
    print(classification_report(y_true_all, y_pred_all, target_names=target_names))
    
    print("\n=======================================================")
    print("                   CONFUSION MATRIX                    ")
    print("=======================================================")
    print(confusion_matrix(y_true_all, y_pred_all))

# ==========================================
# FUNGSI UTAMA (TRAINING)
# ==========================================
if __name__ == '__main__':
    print("[INFO] Menginisialisasi Data Generator...")
    train_gen = SegmentationDataGenerator(TRAIN_IMG_DIR, TRAIN_MASK_DIR, BATCH_SIZE, IMG_SIZE, is_training=True)
    val_gen = SegmentationDataGenerator(VAL_IMG_DIR, VAL_MASK_DIR, BATCH_SIZE, IMG_SIZE, is_training=False)
    test_gen = SegmentationDataGenerator(TEST_IMG_DIR, TEST_MASK_DIR, BATCH_SIZE, IMG_SIZE, is_training=False)
    
    print("[INFO] Membangun Model U-Net + MobileNetV2...")
    model = build_unet_mobilenetv2(input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3), num_classes=NUM_CLASSES)
    
    # Compile Model
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss='categorical_crossentropy',
        metrics=['accuracy', custom_iou]
    )
    
    # Callbacks
    # 1. ReduceLROnPlateau: Mengurangi LR jika loss validasi tidak turun
    lr_scheduler = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6, verbose=1)
    
    # 2. ModelCheckpoint: Simpan model terbaik
    checkpoint_path = os.path.join(BASE_DIR, 'best_unet_model.keras')
    checkpoint = ModelCheckpoint(checkpoint_path, monitor='val_loss', save_best_only=True, verbose=1)
    
    # 3. EarlyStopping: Berhenti otomatis jika model tidak belajar lagi
    early_stop = EarlyStopping(monitor='val_loss', patience=7, restore_best_weights=True, verbose=1)
    
    print("\n[INFO] Memulai Proses Training...")
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
        callbacks=[checkpoint, lr_scheduler, early_stop],
        workers=1,
        use_multiprocessing=False
    )
    
    print(f"\n[INFO] Training Selesai! Model terbaik tersimpan di: {checkpoint_path}")
    
    # Lakukan Evaluasi Akhir (Classification Report & Confusion Matrix)
    evaluate_model(model, test_gen)
