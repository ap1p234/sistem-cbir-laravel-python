import cv2
import numpy as np

def ekstrak_fitur(nama_file):
    gambar = cv2.imread(nama_file)
    if gambar is None:
        print(f"Gagal membaca: {nama_file} (pastikan nama file dan ekstensinya benar)")
        exit()
    gambar = cv2.resize(gambar, (256, 256))
    hsv = cv2.cvtColor(gambar, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 8], [0, 180, 0, 256, 0, 256])
    fitur = hist.flatten()
    return fitur / fitur.sum()

def cosine_similarity(a, b):
    # (A . B) / (|A| x |B|)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

# Daftar 3 skenario pengujian pasangan gambar
pasangan_uji = [
    ("Pasangan 1 (Mirip)", "senja1.jpg", "senja2.jpg"),
    ("Pasangan 2 (Agak Mirip)", "babygoat.jpg", "goat & babygoat.jpg"),
    ("Pasangan 3 (Berbeda)", "hutan1.jpg", "laut1.jpg"),
]

print("=" * 65)
print("HASIL PENGUJIAN KEMIRIPAN 3 PASANGAN GAMBAR (COSINE SIMILARITY)")
print("=" * 65)

for kategori, file1, file2 in pasangan_uji:
    fitur1 = ekstrak_fitur(file1)
    fitur2 = ekstrak_fitur(file2)
    skor = cosine_similarity(fitur1, fitur2)
    print(f"{kategori:<25} | {file1} vs {file2}")
    print(f"{'':<25} | Skor: {skor:.4f} ({skor * 100:.2f}%)")
    print("-" * 65)