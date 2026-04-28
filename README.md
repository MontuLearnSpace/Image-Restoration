***Rizki Farhan Nabil - 5024221046

***Penjelasan pipeline restorasi yang digunakan (teknik apa, kenapa dipilih, urutan):
- Denoising: 
    Median Filter → untuk salt & pepper
    Gaussian Filter → untuk Gaussian noise
- Histogram Equalization → untuk contrast
- Sharpening → untuk blur

***Perbandingan visual sebelum vs sesudah (screenshot/embed gambar): 
- tercantum pada file input/test_image_lena_noisy.png dan output/output.png

***Analisis singkat — apa yang berhasil, apa yang bisa ditingkatkan
- Dari yang sudah dilakukan, semakin tinggi median semakin sedikit salt and pepper, lalu dari Histogram Equalization memperkuat cahaya di topi, lalu dari sharpening mempertajam gambar dari segi rambut dan topi.

Cara menjalankan program:
1. setup Numpy, OpenCV-Python, dan Matplotlib: "pip install numpy opencv-python matplotlib"
2. masuk ke terminal ke folder MP1-IMAGE-RESTORATION
3. jalankan program: "python restoration.py"

