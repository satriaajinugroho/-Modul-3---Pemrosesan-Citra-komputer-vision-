"""
Mini Instagram App - Alternatif Instagram Sederhana

Fitur:
(a) filter brightness/contrast manual
(b) filter sepia/vintage menggunakan LUT
(c) filter sketch menggunakan edge detection + blending
(d) filter cartoon menggunakan bilateral + edge
(e) filter HDR menggunakan CLAHE
(f) filter blur artistik (bokeh simulasi) dengan Gaussian
(g) preview semua filter
(h) export dengan watermark

Cara pakai:
- Jalankan: python mini_instagram_app.py [--camera [--device N]]
- Jika --camera: gunakan webcam, tekan 'c' untuk capture
- Jika tidak: gunakan gambar default
- Kontrol: 0-7 pilih filter, s=simpan, q=keluar
- Trackbar untuk brightness/contrast
"""

import cv2
import numpy as np
import os
import argparse

# Setup paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PRAKTIKUM_DIR = os.path.join(SCRIPT_DIR, "praktikum")
IMAGE_DIR = os.path.join(PRAKTIKUM_DIR, "image")
OUTPUT_DIR = os.path.join(PRAKTIKUM_DIR, "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

DEFAULT_IMAGE = os.path.join(IMAGE_DIR, "kota.jpg")

# Argument parser
parser = argparse.ArgumentParser(description="Mini Instagram App")
parser.add_argument("--camera", action="store_true", help="Gunakan webcam sebagai input")
parser.add_argument("--device", type=int, default=0, help="Nomor device kamera (default: 0)")
args = parser.parse_args()

# Utility functions
def add_watermark(image, text="@mini_instagram", pos=(10, 30), scale=1.0, color=(255, 255, 255), alpha=0.7):
    out = image.copy()
    overlay = out.copy()
    cv2.putText(overlay, text, (pos[0], pos[1]), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)
    cv2.addWeighted(overlay, alpha, out, 1 - alpha, 0, out)
    return out

def sepia_filter(img):
    sepia_matrix = np.array([[0.272, 0.534, 0.131],
                             [0.349, 0.686, 0.168],
                             [0.393, 0.769, 0.189]])
    out = cv2.transform(img, sepia_matrix)
    out = np.clip(out, 0, 255).astype(np.uint8)
    return out

def vintage_filter(img):
    img_float = img.astype(np.float32) / 255.0
    gamma = 0.85
    img_float = np.power(img_float, gamma)
    img_float = cv2.addWeighted(img_float, 0.8, np.zeros_like(img_float), 0, 0.2)
    img_float = np.clip(img_float * 255.0, 0, 255).astype(np.uint8)
    return sepia_filter(img_float)

def sketch_filter(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 60, 150)
    edges_inv = cv2.bitwise_not(edges)
    sketch = cv2.cvtColor(edges_inv, cv2.COLOR_GRAY2BGR)
    return sketch

def cartoon_filter(img):
    img_small = cv2.pyrDown(img)
    for _ in range(2):
        img_small = cv2.bilateralFilter(img_small, d=9, sigmaColor=75, sigmaSpace=75)
    img_bilateral = cv2.pyrUp(img_small)
    if img_bilateral.shape != img.shape:
        img_bilateral = cv2.resize(img_bilateral, (img.shape[1], img.shape[0]))

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.medianBlur(gray, 7)
    edges = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 2)
    edges = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    cartoon = cv2.bitwise_and(img_bilateral, edges)
    return cartoon

def hdr_clahe_filter(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    l_clahe = clahe.apply(l)
    lab_clahe = cv2.merge((l_clahe, a, b))
    out = cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2BGR)
    return out

def bokeh_blur_filter(img):
    blurred = cv2.GaussianBlur(img, (0, 0), sigmaX=15, sigmaY=15)
    mask = np.zeros_like(img[:, :, 0], dtype=np.float32)
    h, w = mask.shape
    cv2.circle(mask, (w // 2, h // 2), min(h, w) // 3, 1.0, -1, cv2.LINE_AA)
    dist = cv2.GaussianBlur(mask, (31, 31), sigmaX=0)
    alpha = cv2.merge([dist, dist, dist])
    alpha = cv2.normalize(alpha, None, 0, 1, cv2.NORM_MINMAX)
    out = (img.astype(np.float32) * alpha + blurred.astype(np.float32) * (1.0 - alpha)).astype(np.uint8)
    return out

def brightness_contrast_filter(img, alpha=1.0, beta=0):
    return cv2.convertScaleAbs(img, alpha=alpha, beta=beta)

# Filter map
filters = {
    0: ("Original", lambda img: img),
    1: ("Brightness/Contrast", lambda img: brightness_contrast_filter(img, params["alpha"], params["beta"])),
    2: ("Sepia", sepia_filter),
    3: ("Vintage", vintage_filter),
    4: ("Sketch", sketch_filter),
    5: ("Cartoon", cartoon_filter),
    6: ("HDR CLAHE", hdr_clahe_filter),
    7: ("Bokeh Blur", bokeh_blur_filter),
}

current_filter = 0
params = {"alpha": 1.0, "beta": 0}

def on_alpha_trackbar(val):
    params["alpha"] = max(0.1, val / 50.0)

def on_beta_trackbar(val):
    params["beta"] = val - 100

if __name__ == "__main__":
    # Load image or capture from camera
    orig = None
    if args.camera:
        current_device = args.device
        cap = cv2.VideoCapture(current_device)
        if not cap.isOpened():
            print(f"Error: Tidak dapat membuka kamera device {current_device}.")
            exit(1)
        print(f"Mode kamera (device {current_device}): Tekan 'c' untuk capture, 'd' untuk switch device, 'q' untuk keluar.")
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Gagal menangkap frame.")
                break
            # Tambahkan teks device di frame
            frame_with_text = frame.copy()
            cv2.putText(frame_with_text, f"Device: {current_device} | c=capture, d=switch device, q=quit", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow("Camera - Press 'c' to capture", frame_with_text)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("c"):
                orig = frame.copy()
                print("Frame captured, entering filter mode.")
                break
            elif key == ord("d"):
                cap.release()
                current_device = (current_device + 1) % 10  # Cycle through 0-9
                cap = cv2.VideoCapture(current_device)
                if not cap.isOpened():
                    print(f"Device {current_device} tidak tersedia, mencoba device berikutnya.")
                    current_device = (current_device + 1) % 10
                    cap = cv2.VideoCapture(current_device)
                    if not cap.isOpened():
                        print(f"Device {current_device} juga tidak tersedia. Keluar.")
                        break
                print(f"Switched to device {current_device}.")
            elif key >= ord('0') and key <= ord('9'):
                selected_device = key - ord('0')
                cap.release()
                current_device = selected_device
                cap = cv2.VideoCapture(current_device)
                if not cap.isOpened():
                    print(f"Device {current_device} tidak tersedia.")
                else:
                    print(f"Switched to device {current_device}.")
            elif key == ord("q") or key == 27:
                cap.release()
                cv2.destroyAllWindows()
                exit(0)
        cap.release()
        cv2.destroyAllWindows()
    else:
        if not os.path.isfile(DEFAULT_IMAGE):
            print(f"Error: Gambar default tidak ditemukan: {DEFAULT_IMAGE}")
            exit(1)
        orig = cv2.imread(DEFAULT_IMAGE)
        if orig is None:
            print(f"Error: Gagal memuat gambar: {DEFAULT_IMAGE}")
            exit(1)

    WINDOW_NAME = "Mini Instagram App"

    # Setup window and trackbars
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, 980, 640)
    cv2.createTrackbar("Alpha x0.02", WINDOW_NAME, 50, 200, on_alpha_trackbar)
    cv2.createTrackbar("Beta-100", WINDOW_NAME, 100, 200, on_beta_trackbar)

    print("=== Mini Instagram App ===")
    print("Tekan angka 0-7 untuk pilih filter:")
    for k, v in filters.items():
        print(f"  {k}: {v[0]}")
    print("s=simpan, q=keluar")

    # Main loop
    while True:
        title, func = filters[current_filter]
        frame = func(orig)

        frame = add_watermark(frame, text=f"{title} | α={params['alpha']:.2f} β={params['beta']:.0f}")
        cv2.putText(frame, "Tekan 0-7 filter, s simpan, q keluar", (10, frame.shape[0] - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.imshow(WINDOW_NAME, frame)

        key = cv2.waitKey(30) & 0xFF
        if key == ord("q") or key == 27:
            break
        if key == ord("s"):
            fname = f"mini_instagram_{title.lower().replace(' ', '_')}.jpg"
            path = os.path.join(OUTPUT_DIR, fname)
            cv2.imwrite(path, frame)
            print(f"[SAVED] {path}")

        if key == ord("k"):
            print("Masuk mode kamera (tekan c untuk capture, q untuk batal).")
            cap2 = cv2.VideoCapture(args.device)
            if not cap2.isOpened():
                print(f"Error: Tidak dapat membuka kamera device {args.device}.")
            else:
                while True:
                    ret2, frame2 = cap2.read()
                    if not ret2:
                        print("Error: Gagal menangkap frame kamera.")
                        break
                    cv2.imshow("Camera Mode - press c to capture, q to cancel", frame2)
                    k2 = cv2.waitKey(1) & 0xFF
                    if k2 == ord("c"):
                        orig = frame2.copy()
                        print("Frame kamera berhasil di-capture.")
                        break
                    if k2 == ord("q") or k2 == 27:
                        print("Batal mode kamera.")
                        break
                cap2.release()
                cv2.destroyWindow("Camera Mode - press c to capture, q to cancel")

        if ord("0") <= key <= ord("7"):
            current_filter = key - ord("0")

    cv2.destroyAllWindows()
    print("Selesai.")