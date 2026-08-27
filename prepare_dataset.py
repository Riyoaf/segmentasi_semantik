import os
import cv2
from tqdm import tqdm

def resize_dataset(image_dir, mask_dir, output_image_dir, output_mask_dir, target_size=(512, 512)):
    """
    Fungsi untuk meresize foto asli dan mask ke resolusi target (default 512x512)
    tanpa melakukan split data.
    """
    # Buat direktori output baru untuk foto dan mask hasil resize jika belum ada
    os.makedirs(output_image_dir, exist_ok=True)
    os.makedirs(output_mask_dir, exist_ok=True)

    # Dapatkan semua file gambar dari folder foto asli
    if not os.path.exists(image_dir):
        print(f"Error: Folder input foto tidak ditemukan di {image_dir}")
        return

    image_files = sorted([f for f in os.listdir(image_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    
    print(f"Ditemukan {len(image_files)} file gambar di folder input.")
    print(f"Mulai meresize foto dan mask ke ukuran {target_size}...\n")

    valid_count = 0
    for img_file in tqdm(image_files, desc="Progress Resize", unit="file"):
        name_only = os.path.splitext(img_file)[0]
        
        # Cari mask dalam format yang sesuai (.png, .jpg, atau nama yang sama persis)
        mask_png = name_only + '.png'
        mask_jpg = name_only + '.jpg'
        
        if os.path.exists(os.path.join(mask_dir, img_file)):
            mask_file = img_file
        elif os.path.exists(os.path.join(mask_dir, mask_png)):
            mask_file = mask_png
        elif os.path.exists(os.path.join(mask_dir, mask_jpg)):
            mask_file = mask_jpg
        else:
            print(f"\nWarning: Mask untuk {img_file} tidak ditemukan di {mask_dir}. File dilewati.")
            continue

        img_path = os.path.join(image_dir, img_file)
        mask_path = os.path.join(mask_dir, mask_file)

        # Baca file citra asli dan mask
        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        mask = cv2.imread(mask_path, cv2.IMREAD_COLOR)

        if img is None or mask is None:
            print(f"\nError saat membaca file: {img_file} atau mask-nya. Dilewati.")
            continue

        # PROSES RESIZE
        # Foto asli menggunakan interpolasi LINEAR agar halus
        img_resized = cv2.resize(img, target_size, interpolation=cv2.INTER_LINEAR)
        
        # MASK WAJIB menggunakan NEAREST NEIGHBOR agar warna/ID kelas piksel tidak tercampur di tepi
        mask_resized = cv2.resize(mask, target_size, interpolation=cv2.INTER_NEAREST)

        # Tentukan path simpan (foto simpan sebagai .jpg, mask simpan sebagai .png lossless)
        out_img_path = os.path.join(output_image_dir, name_only + '.jpg')
        out_mask_path = os.path.join(output_mask_dir, name_only + '.png')

        cv2.imwrite(out_img_path, img_resized)
        cv2.imwrite(out_mask_path, mask_resized)
        
        valid_count += 1

    print(f"\nProses resize selesai! Berhasil meresize {valid_count} pasangan gambar & mask.")
    print(f"  - Foto hasil resize disimpan di : {output_image_dir}")
    print(f"  - Mask hasil resize disimpan di : {output_mask_dir}")

if __name__ == "__main__":
    # Konfigurasi path
    base_path = r"C:\Users\ACER\Documents\KULIAH\dataset 512"
    
    # Path folder sumber resolusi awal (2048)
    # Cek otomatis penamaan folder 'foto asli' atau 'foto_asli'
    image_dir = os.path.join(base_path, "foto asli")
    if not os.path.exists(image_dir) and os.path.exists(os.path.join(base_path, "foto_asli")):
        image_dir = os.path.join(base_path, "foto_asli")
        
    mask_dir = os.path.join(base_path, "masks")
    
    # Path folder baru untuk hasil resize 512
    output_image_dir = os.path.join(base_path, "foto_asli_512")
    output_mask_dir = os.path.join(base_path, "masks_512")
    
    # Jalankan program resize
    resize_dataset(
        image_dir=image_dir, 
        mask_dir=mask_dir, 
        output_image_dir=output_image_dir, 
        output_mask_dir=output_mask_dir, 
        target_size=(512, 512)
    )

