import os
import cv2
import albumentations as A
from tqdm import tqdm

# --- KONFIGURASI PATH ---
BASE_DIR = r"c:\Users\ACER\Documents\KULIAH\TA (SKRIPSI)\segmentasi"
IMAGE_DIR = os.path.join(BASE_DIR, "foto asli")
MASK_DIR = os.path.join(BASE_DIR, "masks")

OUT_IMAGE_DIR = os.path.join(BASE_DIR, "foto_asli_augmented")
OUT_MASK_DIR = os.path.join(BASE_DIR, "masks_augmented")

os.makedirs(OUT_IMAGE_DIR, exist_ok=True)
os.makedirs(OUT_MASK_DIR, exist_ok=True)

# --- DEFINISI AUGMENTASI ---
# Menggunakan Albumentations
# mask_interpolation=cv2.INTER_NEAREST memastikan warna mask tidak berubah saat dirotasi/zoom
transform = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.Rotate(limit=45, interpolation=cv2.INTER_LINEAR, mask_interpolation=cv2.INTER_NEAREST, border_mode=cv2.BORDER_CONSTANT, value=0, mask_value=0, p=0.7),
    A.ShiftScaleRotate(shift_limit=0, scale_limit=0.2, rotate_limit=0, interpolation=cv2.INTER_LINEAR, mask_interpolation=cv2.INTER_NEAREST, border_mode=cv2.BORDER_CONSTANT, value=0, mask_value=0, p=0.7),
    A.RandomBrightnessContrast(brightness_limit=0.0, contrast_limit=0.3, p=0.5),
])

def augment_dataset():
    images = sorted(os.listdir(IMAGE_DIR))
    masks = sorted(os.listdir(MASK_DIR))

    assert len(images) == len(masks), "Jumlah gambar dan mask tidak sama!"

    print(f"Ditemukan {len(images)} pasang data. Memulai augmentasi...")

    augmented_count = 0

    for img_name in tqdm(images, total=len(images)):
        # Asumsikan mask namanya sama dengan gambar
        mask_name = img_name
        
        img_path = os.path.join(IMAGE_DIR, img_name)
        mask_path = os.path.join(MASK_DIR, mask_name)

        if not os.path.exists(mask_path):
            print(f"Mask tidak ditemukan untuk: {img_name}")
            continue

        image = cv2.imread(img_path)
        if image is None:
            continue
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) 
        
        # Load mask secara berwarna (TIDAK grayscale)
        mask = cv2.imread(mask_path)
        if mask is None:
            continue
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2RGB)

        # Simpan data aslinya ke folder output agar semua kumpul
        cv2.imwrite(os.path.join(OUT_IMAGE_DIR, img_name), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        cv2.imwrite(os.path.join(OUT_MASK_DIR, mask_name), cv2.cvtColor(mask, cv2.COLOR_RGB2BGR))

        # Hasilkan 3 variasi augmentasi untuk setiap gambar
        num_variations = 3
        for i in range(num_variations):
            augmented = transform(image=image, mask=mask)
            aug_image = augmented['image']
            aug_mask = augmented['mask']

            # Nama file baru
            base_name = os.path.splitext(img_name)[0]
            ext = os.path.splitext(img_name)[1]
            aug_img_name = f"{base_name}_aug_{i}{ext}"
            aug_mask_name = f"{base_name}_aug_{i}.png" # Mask selalu direkomendasikan PNG

            cv2.imwrite(os.path.join(OUT_IMAGE_DIR, aug_img_name), cv2.cvtColor(aug_image, cv2.COLOR_RGB2BGR))
            cv2.imwrite(os.path.join(OUT_MASK_DIR, aug_mask_name), cv2.cvtColor(aug_mask, cv2.COLOR_RGB2BGR))
            augmented_count += 1

    print("\n--- RINGKASAN ---")
    print(f"Data asli: {len(images)}")
    print(f"Data tambahan dari augmentasi: {augmented_count}")
    print(f"Total data sekarang: {len(images) + augmented_count}")

if __name__ == "__main__":
    augment_dataset()
