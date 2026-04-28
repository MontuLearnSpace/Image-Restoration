import numpy as np
import cv2
import matplotlib.pyplot as plt

# =========================
# UTIL
# =========================
def pad_image(img, k):
    pad = k // 2
    return np.pad(img, ((pad, pad), (pad, pad)), mode='reflect')

# =========================
# MEDIAN FILTER (Manual)
# =========================
def median_filter(img, k=5):
    h, w = img.shape
    padded = pad_image(img, k)
    result = np.zeros_like(img)

    for i in range(h):
        for j in range(w):
            window = padded[i:i+k, j:j+k]
            result[i, j] = np.median(window)

    return result

# =========================
# GAUSSIAN KERNEL
# =========================
def gaussian_kernel(k=3, sigma=1.0):
    ax = np.linspace(-(k//2), k//2, k)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    kernel /= np.sum(kernel)
    return kernel

# =========================
# CONVOLUTION (Manual)
# =========================
def convolve(img, kernel):
    h, w = img.shape
    k = kernel.shape[0]
    padded = pad_image(img, k)
    result = np.zeros_like(img, dtype=np.float32)

    for i in range(h):
        for j in range(w):
            window = padded[i:i+k, j:j+k]
            result[i, j] = np.sum(window * kernel)

    return result

# =========================
# HISTOGRAM EQUALIZATION (Manual)
# =========================
def histogram_equalization(img):
    hist = np.zeros(256)

    for pixel in img.flatten():
        hist[pixel] += 1

    hist = hist / np.sum(hist)

    cdf = np.cumsum(hist)

    # FIX NORMALISASI
    if (cdf.max() - cdf.min()) != 0:
        cdf = (cdf - cdf.min()) / (cdf.max() - cdf.min())

    new_img = np.zeros_like(img)

    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            new_img[i, j] = int(cdf[img[i, j]] * 255)

    return new_img

# =========================
# SHARPENING (Manual)
# =========================
def sharpening(img):
    kernel = np.array([
        [0, -0.5, 0],
        [-0.5, 3, -0.5],
        [0, -0.5, 0]
    ])

    sharp = convolve(img, kernel)
    sharp = np.clip(sharp, 0, 255)

    return sharp.astype(np.uint8)

# =========================
# MAIN PIPELINE (RGB VERSION)
# =========================
def restore_image(input_path, output_path):

    # 🔥 LOAD RGB
    img = cv2.imread(input_path)
    print("Original loaded")

    # split channel (BGR)
    channels = cv2.split(img)

    restored_channels = []

    for idx, ch in enumerate(channels):
        print(f"Processing channel {idx}")

        # 1. Median (hapus salt-pepper)
        m = median_filter(ch, 5)

        # 2. Gaussian (hapus gaussian noise)
        g = convolve(m, gaussian_kernel(5, 1.5))
        g = np.clip(g, 0, 255).astype(np.uint8)

        # 3. Histogram Equalization (contrast)
        h = histogram_equalization(g)

        # 🔥 OPTIONAL biar gak over-contrast
        h = (0.8 * g + 0.2 * h).astype(np.uint8)

        # 4. Sharpen
        s = sharpening(h)

        restored_channels.append(s)

    # gabung channel
    final = cv2.merge(restored_channels)

    # save
    cv2.imwrite(output_path, final)
    print("Restoration done")

    # =========================
    # VISUALISASI
    # =========================
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    final_rgb = cv2.cvtColor(final, cv2.COLOR_BGR2RGB)

    plt.figure(figsize=(10,5))
    plt.subplot(1,2,1)
    plt.title("Original")
    plt.imshow(img_rgb)
    plt.axis("off")

    plt.subplot(1,2,2)
    plt.title("Restored")
    plt.imshow(final_rgb)
    plt.axis("off")

    plt.show()

# =========================
# RUN
# =========================
if __name__ == "__main__":
    restore_image(
        "input/test_image_lena_noisy.png",
        "output/output.png"
    )