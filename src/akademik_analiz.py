from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

ROOT = Path(__file__).resolve().parent.parent
ORNEKLER_DIR = ROOT / "data" / "ornekler"
CIKTI_DIR = ROOT / "data" / "cikti"
CIKTI_DIR.mkdir(parents=True, exist_ok=True)


def urun_ic_maskesi(frame_bgr):
    """4 köşeden arka planı siler, ahşap kasa kenarlarını kırpar."""
    h, w = frame_bgr.shape[:2]
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    k = max(8, int(min(h, w) * 0.06))
    koseler = [
        lab[:k, :k].reshape(-1, 3),
        lab[:k, w - k :].reshape(-1, 3),
        lab[h - k :, :k].reshape(-1, 3),
        lab[h - k :, w - k :].reshape(-1, 3),
    ]
    arka_plan = np.median(np.vstack(koseler), axis=0)
    fark = np.linalg.norm(lab - arka_plan, axis=2)
    yayilim = np.percentile(np.linalg.norm(np.vstack(koseler) - arka_plan, axis=1), 90)
    esik = min(45.0, max(20.0, float(yayilim) * 2.0))

    bg_mask = (fark > esik).astype(np.uint8) * 255
    bg_mask = cv2.morphologyEx(bg_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    bg_mask = cv2.morphologyEx(bg_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))

    konturlar, _ = cv2.findContours(bg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    ic_mask = np.zeros((h, w), dtype=np.uint8)
    if konturlar:
        x, y, bw, bh = cv2.boundingRect(max(konturlar, key=cv2.contourArea))
        x1, x2 = min(max(x + int(bw * 0.16), 0), w - 1), max(min(x + bw - int(bw * 0.16), w), 1)
        y1, y2 = min(max(y + int(bh * 0.18), 0), h - 1), max(min(y + bh - int(bh * 0.22), h), 1)
        ic_mask[y1:y2, x1:x2] = 255
    else:
        ic_mask[int(h * 0.2) : int(h * 0.8), int(w * 0.2) : int(w * 0.8)] = 255

    return bg_mask, ic_mask


def leke_hesapla(frame_bgr, ic_mask):
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    h_c, s_c, v_c = cv2.split(hsv)
    l_c, a_c, _ = cv2.split(lab)
    urun_bool = ic_mask > 0

    yesil = (h_c >= 35) & (h_c <= 85) & (s_c > 65) & (v_c > 55)
    curuk = ((h_c >= 5) & (h_c <= 28) & (v_c < 125) & (s_c > 35) & (a_c > 125)) | ((v_c < 55) & (l_c < 65))
    kuf = (s_c < 65) & (v_c > 75) & (v_c < 225) & (l_c > 80)

    ham_leke = ((curuk | kuf) & (~yesil) & urun_bool).astype(np.uint8) * 255
    temiz = cv2.morphologyEx(ham_leke, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    temiz = cv2.morphologyEx(temiz, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))

    konturlar, _ = cv2.findContours(temiz, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    final_leke = np.zeros_like(temiz)
    min_alan = max(140, int(np.count_nonzero(urun_bool) * 0.01))
    for cnt in konturlar:
        if cv2.contourArea(cnt) >= min_alan:
            cv2.drawContours(final_leke, [cnt], -1, 255, thickness=cv2.FILLED)

    oran = (np.count_nonzero(final_leke > 0) / max(np.count_nonzero(urun_bool), 1)) * 100.0
    return ham_leke, final_leke, oran


def pipeline_seridi_olustur(taze_bgr, curuk_bgr, cikti_yolu: Path):
    """1. Orijinal -> 2. Arka Plan Maske -> 3. ROI -> 4. Ham Esik -> 5. Morfoloji -> 6. Isi Haritasi."""
    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 6, figsize=(18, 6.2))
    fig.patch.set_facecolor("#141418")

    satirlar = [("TAZE KASA (kasa1)", taze_bgr), ("CURUK KASA (kasa5)", curuk_bgr)]
    basliklar = [
        "1. Orijinal",
        "2. Lab Arka Plan Maske",
        "3. ROI (Kasa Ici)",
        "4. Ham Leke Esigi",
        "5. Morfoloji (OPEN/CLOSE)",
        "6. Isi Haritasi & Sonuc",
    ]

    for r, (etiket, bgr) in enumerate(satirlar):
        bg_mask, ic_mask = urun_ic_maskesi(bgr)
        ham_leke, final_leke, oran = leke_hesapla(bgr, ic_mask)

        roi_gorsel = cv2.bitwise_and(bgr, bgr, mask=ic_mask)
        yogunluk = cv2.GaussianBlur(final_leke.astype(np.float32), (45, 45), 0)
        yogunluk = cv2.normalize(yogunluk, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        heat = cv2.applyColorMap(yogunluk, cv2.COLORMAP_JET)
        heat[ic_mask == 0] = (20, 20, 24)

        adimlar = [
            cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
            bg_mask,
            cv2.cvtColor(roi_gorsel, cv2.COLOR_BGR2RGB),
            ham_leke,
            final_leke,
            cv2.cvtColor(heat, cv2.COLOR_BGR2RGB),
        ]

        for c, img in enumerate(adimlar):
            ax = axes[r, c]
            if img.ndim == 2:
                ax.imshow(img, cmap="gray")
            else:
                ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(basliklar[c], fontsize=10, fontweight="bold", color="#f0f0f0", pad=6)
            if c == 0:
                ax.set_ylabel(f"{etiket}\nLeke: %{oran:.1f}", fontsize=10, fontweight="bold", color="#e0e0e0")

    fig.suptitle("Adim Adim Goruntu Isleme Hatti (Pipeline Strip)", fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(cikti_yolu, dpi=150)
    plt.close(fig)
    print(f"[OK] Pipeline seridi: {cikti_yolu}")


def histogram_clahe_olustur(bgr, cikti_yolu: Path):
    """Ham L kanali ile CLAHE uygulanmis L kanalinin goruntu ve histogram kiyaslamasi."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ham, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    l_clahe = clahe.apply(l_ham)
    bgr_clahe = cv2.cvtColor(cv2.merge([l_clahe, a, b]), cv2.COLOR_LAB2BGR)

    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2))
    fig.patch.set_facecolor("#141418")

    axes[0, 0].imshow(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title("Ham Goruntu (Orijinal)", fontsize=11, fontweight="bold")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(cv2.cvtColor(bgr_clahe, cv2.COLOR_BGR2RGB))
    axes[0, 1].set_title("CLAHE Sonrasi (Kontrast Iyilestirme)", fontsize=11, fontweight="bold")
    axes[0, 1].axis("off")

    axes[1, 0].hist(l_ham.ravel(), bins=256, range=(0, 256), color="#3498db", alpha=0.85)
    axes[1, 0].set_title("Orijinal L-Kanali Histogrami", fontsize=10, fontweight="bold")
    axes[1, 0].set_xlim(0, 255)
    axes[1, 0].grid(alpha=0.2)

    axes[1, 1].hist(l_clahe.ravel(), bins=256, range=(0, 256), color="#2ecc71", alpha=0.85)
    axes[1, 1].set_title("CLAHE L-Kanali Histogrami", fontsize=10, fontweight="bold")
    axes[1, 1].set_xlim(0, 255)
    axes[1, 1].grid(alpha=0.2)

    fig.suptitle("Parlaklik Kanali (Lab-L) Histogram ve CLAHE Karsilastirmasi", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(cikti_yolu, dpi=150)
    plt.close(fig)
    print(f"[OK] Histogram/CLAHE grafigi: {cikti_yolu}")


def gurultu_psnr_testi(bgr, cikti_yolu: Path):
    """Sentetik Gaussian + Tuz-Biber gurultusunde filtreleri PSNR & SSIM ile kiyaslar."""
    temiz_gri = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    rng = np.random.default_rng(42)

    # Tuz-Biber (Salt & Pepper) %3 + hafif Gaussian gurultu
    gurultulu = temiz_gri.astype(np.float32) + rng.normal(0, 12, temiz_gri.shape)
    gurultulu = np.clip(gurultulu, 0, 255).astype(np.uint8)
    sp_mask = rng.random(temiz_gri.shape)
    gurultulu[sp_mask < 0.015] = 0
    gurultulu[sp_mask > 0.985] = 255

    filtreler = [
        ("Gurultulu (Referans)", gurultulu),
        ("Gaussian Blur (5x5)", cv2.GaussianBlur(gurultulu, (5, 5), 0)),
        ("Median Filter (5x5)", cv2.medianBlur(gurultulu, 5)),
        ("Bilateral Filter", cv2.bilateralFilter(gurultulu, 9, 75, 75)),
    ]

    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.4))
    fig.patch.set_facecolor("#141418")

    for ax, (ad, img) in zip(axes, filtreler):
        psnr_val = peak_signal_noise_ratio(temiz_gri, img, data_range=255)
        ssim_val = structural_similarity(temiz_gri, img, data_range=255)
        ax.imshow(img, cmap="gray")
        ax.set_title(f"{ad}\nPSNR: {psnr_val:.2f} dB | SSIM: {ssim_val:.3f}", fontsize=9.5, fontweight="bold", pad=6)
        ax.axis("off")

    fig.suptitle("Gurultu Dayaniklilik ve Uzamsal Filtre Karsilastirmasi (PSNR / SSIM)", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(cikti_yolu, dpi=150)
    plt.close(fig)
    print(f"[OK] Gurultu/PSNR testi: {cikti_yolu}")


def kenar_burusukluk_analizi(taze_bgr, curuk_bgr, cikti_yolu: Path):
    """Canny kenar haritasi ve Laplacian Variance (yuzey burusuklugu) kiyaslamasi."""
    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2))
    fig.patch.set_facecolor("#141418")

    ornekler = [("TAZE KASA (kasa1)", taze_bgr, "#2ecc71"), ("CURUK KASA (kasa5)", curuk_bgr, "#e74c3c")]
    for r, (etiket, bgr, renk) in enumerate(ornekler):
        gri = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        _, ic_mask = urun_ic_maskesi(bgr)
        canny = cv2.Canny(gri, 80, 180)
        canny_roi = cv2.bitwise_and(canny, canny, mask=ic_mask)

        lap_var = float(cv2.Laplacian(gri[ic_mask > 0], cv2.CV_64F).var())
        kenar_yogunluk = (np.count_nonzero(canny_roi > 0) / max(np.count_nonzero(ic_mask > 0), 1)) * 100.0

        axes[r, 0].imshow(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        axes[r, 0].set_title(f"{etiket} - Orijinal", fontsize=10.5, fontweight="bold", color=renk)
        axes[r, 0].axis("off")

        axes[r, 1].imshow(canny_roi, cmap="gray")
        axes[r, 1].set_title(
            f"Canny Kenar Haritasi (ROI)\nLaplacian Var: {lap_var:.1f} | Kenar Yog.: %{kenar_yogunluk:.2f}",
            fontsize=10,
            fontweight="bold",
            color=renk,
        )
        axes[r, 1].axis("off")

    fig.suptitle("Yuzey Burusukluk ve Kenar Analizi (Canny + Laplacian Variance)", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(cikti_yolu, dpi=150)
    plt.close(fig)
    print(f"[OK] Kenar/burusukluk analizi: {cikti_yolu}")


def main():
    taze_yol = ORNEKLER_DIR / "kasa1.jpeg"
    curuk_yol = ORNEKLER_DIR / "kasa5.jpeg"
    if not taze_yol.exists() or not curuk_yol.exists():
        raise FileNotFoundError("data/ornekler icinde kasa1.jpeg ve kasa5.jpeg bulunamadi!")

    taze = cv2.resize(cv2.imread(str(taze_yol)), (640, 480))
    curuk = cv2.resize(cv2.imread(str(curuk_yol)), (640, 480))

    print("--- AKADEMIK GORUNTU ISLEME ANALIZLERI BASLIYOR ---")
    pipeline_seridi_olustur(taze, curuk, CIKTI_DIR / "pipeline_adimlari.png")
    histogram_clahe_olustur(curuk, CIKTI_DIR / "histogram_clahe.png")
    gurultu_psnr_testi(taze, CIKTI_DIR / "gurultu_psnr_testi.png")
    kenar_burusukluk_analizi(taze, curuk, CIKTI_DIR / "kenar_burusukluk.png")
    print("\nTum akademik grafikler data/cikti/ klasorune kaydedildi!")


if __name__ == "__main__":
    main()