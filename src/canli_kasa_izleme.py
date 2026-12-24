import csv
import time
from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import numpy as np
from skimage.feature import graycomatrix, graycoprops

ROOT = Path(__file__).resolve().parent.parent
ORNEKLER_DIR = ROOT / "data" / "ornekler"
CIKTI_DIR = ROOT / "data" / "cikti"
CIKTI_DIR.mkdir(parents=True, exist_ok=True)


def urun_ic_maskesi_olustur(frame_bgr, webcam_modu=False):
    """
    Test setinde 4 köşeden arka planı ayırır ve ahşap kasa kenarlarını kırpar.
    Webcam modunda kamera kadrajının merkezini ROI olarak kullanır.
    """
    h, w = frame_bgr.shape[:2]
    if webcam_modu:
        ic_maske = np.zeros((h, w), dtype=np.uint8)
        ic_maske[int(h * 0.12) : int(h * 0.88), int(w * 0.15) : int(w * 0.85)] = 255
        return ic_maske

    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    k = max(8, int(min(h, w) * 0.06))
    koseler = [
        lab[:k, :k].reshape(-1, 3),
        lab[:k, w - k :].reshape(-1, 3),
        lab[h - k :, :k].reshape(-1, 3),
        lab[h - k :, w - k :].reshape(-1, 3),
    ]
    arka_plan_pikselleri = np.vstack(koseler)
    arka_plan_rengi = np.median(arka_plan_pikselleri, axis=0)

    fark = np.linalg.norm(lab - arka_plan_rengi, axis=2)
    kose_yayilimi = np.percentile(
        np.linalg.norm(arka_plan_pikselleri - arka_plan_rengi, axis=1), 90
    )
    esik = min(45.0, max(20.0, float(kose_yayilimi) * 2.0))

    mask = (fark > esik).astype(np.uint8) * 255
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)

    konturlar, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not konturlar:
        ic_maske = np.zeros((h, w), dtype=np.uint8)
        ic_maske[int(h * 0.2) : int(h * 0.8), int(w * 0.2) : int(w * 0.8)] = 255
        return ic_maske

    en_buyuk = max(konturlar, key=cv2.contourArea)
    x, y, bw, bh = cv2.boundingRect(en_buyuk)

    pad_x = int(bw * 0.16)
    pad_y_ust = int(bh * 0.18)
    pad_y_alt = int(bh * 0.22)

    x1 = min(max(x + pad_x, 0), w - 1)
    x2 = max(min(x + bw - pad_x, w), x1 + 1)
    y1 = min(max(y + pad_y_ust, 0), h - 1)
    y2 = max(min(y + bh - pad_y_alt, h), y1 + 1)

    ic_maske = np.zeros((h, w), dtype=np.uint8)
    ic_maske[y1:y2, x1:x2] = 255
    return ic_maske


def kare_analiz_et(frame_bgr, baslik="KASA ANALIZI", webcam_modu=False):
    """Analizi yapar ve 2x2 koyu temalı teknik dashboard üretir."""
    t0 = time.perf_counter()

    lab_f = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

    h_chan, s_chan, v_chan = cv2.split(hsv)
    l_chan, a_chan, b_chan = cv2.split(lab_f)

    mask = urun_ic_maskesi_olustur(frame_bgr, webcam_modu=webcam_modu)
    urun_bool = mask > 0
    urun_alani = max(int(np.count_nonzero(urun_bool)), 1)

    yesil_yaprak = (h_chan >= 35) & (h_chan <= 85) & (s_chan > 65) & (v_chan > 55)

    curuk_kahve_siyah = (
        (h_chan >= 5) & (h_chan <= 28) & (v_chan < 125) & (s_chan > 35) & (a_chan > 125)
    ) | ((v_chan < 55) & (l_chan < 65))

    kuf = (s_chan < 65) & (v_chan > 75) & (v_chan < 225) & (l_chan > 80)

    leke_bool = (curuk_kahve_siyah | kuf) & (~yesil_yaprak) & urun_bool

    leke_u8 = leke_bool.astype(np.uint8) * 255
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    leke_u8 = cv2.morphologyEx(leke_u8, cv2.MORPH_OPEN, k_open)
    leke_u8 = cv2.morphologyEx(leke_u8, cv2.MORPH_CLOSE, k_close)

    leke_konturlar, _ = cv2.findContours(
        leke_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    temiz_leke = np.zeros_like(leke_u8)
    min_leke_alani = max(140, int(urun_alani * 0.01))
    for cnt in leke_konturlar:
        if cv2.contourArea(cnt) >= min_leke_alani:
            cv2.drawContours(temiz_leke, [cnt], -1, 255, thickness=cv2.FILLED)

    leke_bool = temiz_leke > 0
    leke_orani = (int(np.count_nonzero(leke_bool)) / urun_alani) * 100.0

    glcm = graycomatrix(
        gray, distances=[1], angles=[0], levels=256, symmetric=True, normed=True
    )
    homojenlik = float(graycoprops(glcm, "homogeneity")[0, 0])
    kontrast = float(graycoprops(glcm, "contrast")[0, 0])

    skor = max(0.0, min(100.0, 100.0 - (leke_orani * 2.0) - ((1.0 - homojenlik) * 10.0)))

    if leke_orani < 12.0 and skor >= 70.0:
        durum = "TAZE"
        renk = (80, 220, 120)
    elif leke_orani < 25.0 and skor >= 45.0:
        durum = "LEKELI / RISKLI"
        renk = (0, 175, 255)
    else:
        durum = "CURUK / BOZULMUS"
        renk = (60, 70, 245)

    sure_ms = (time.perf_counter() - t0) * 1000.0

    pw, ph = 400, 300

    p_orj = frame_bgr.copy()
    konturlar, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(p_orj, konturlar, -1, renk, 3)
    bindirme = p_orj.copy()
    bindirme[leke_bool] = (0, 0, 235)
    p_orj = cv2.addWeighted(bindirme, 0.35, p_orj, 0.65, 0)
    p_orj = cv2.resize(p_orj, (pw, ph))
    cv2.rectangle(p_orj, (0, 0), (pw, 28), (18, 18, 22), -1)
    cv2.putText(p_orj, "1. ROI VE LEKE BINDIRME", (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1)

    p_mask = np.zeros_like(frame_bgr)
    cv2.drawContours(p_mask, konturlar, -1, (90, 90, 95), 2)
    p_mask[leke_bool] = (60, 70, 245)
    p_mask = cv2.resize(p_mask, (pw, ph))
    cv2.rectangle(p_mask, (0, 0), (pw, 28), (18, 18, 22), -1)
    cv2.putText(p_mask, "2. CURUK / KUF MASKESI", (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1)

    yogunluk = cv2.GaussianBlur(temiz_leke.astype(np.float32), (45, 45), 0)
    yogunluk = cv2.normalize(yogunluk, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    p_heat = cv2.applyColorMap(yogunluk, cv2.COLORMAP_JET)
    p_heat[~urun_bool] = (20, 20, 24)
    p_heat = cv2.resize(p_heat, (pw, ph))
    cv2.rectangle(p_heat, (0, 0), (pw, 28), (18, 18, 22), -1)
    cv2.putText(p_heat, "3. LEKE YOGUNLUK ISI HARITASI", (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1)

    p_kart = np.full((ph, pw, 3), (24, 24, 28), dtype=np.uint8)
    cv2.rectangle(p_kart, (0, 0), (pw, 28), (18, 18, 22), -1)
    cv2.putText(p_kart, f"4. METRIK KARTI  |  {baslik}", (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 235), 1)

    cv2.rectangle(p_kart, (20, 46), (pw - 20, 88), renk, -1)
    cv2.putText(p_kart, durum, (34, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (15, 15, 15), 2)

    cv2.putText(p_kart, f"Tazelik Skoru: {skor:.1f} / 100", (20, 122), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (240, 240, 240), 1)
    bar_w = pw - 40
    cv2.rectangle(p_kart, (20, 134), (20 + bar_w, 154), (55, 55, 62), -1)
    dolu_w = int(bar_w * (skor / 100.0))
    cv2.rectangle(p_kart, (20, 134), (20 + dolu_w, 154), renk, -1)

    satirlar = [
        f"Leke / Kuf Orani : %{leke_orani:.1f}",
        f"GLCM Homojenlik  : {homojenlik:.3f}",
        f"GLCM Kontrast    : {kontrast:.1f}",
        f"Islem Suresi     : {sure_ms:.1f} ms",
    ]
    y_pos = 190
    for s in satirlar:
        cv2.putText(p_kart, s, (20, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (210, 210, 215), 1)
        y_pos += 26

    if webcam_modu:
        cv2.putText(p_kart, "[s]: Kaydet   [q]: Cikis", (20, ph - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (140, 140, 150), 1)

    ust = np.hstack([p_orj, p_mask])
    alt = np.hstack([p_heat, p_kart])
    dashboard = np.vstack([ust, alt])

    cv2.line(dashboard, (pw, 0), (pw, ph * 2), (60, 60, 68), 2)
    cv2.line(dashboard, (0, ph), (pw * 2, ph), (60, 60, 68), 2)

    metrikler = {
        "dosya": baslik,
        "skor": round(skor, 1),
        "leke_orani": round(leke_orani, 1),
        "homojenlik": round(homojenlik, 3),
        "kontrast": round(kontrast, 1),
        "sure_ms": round(sure_ms, 1),
        "durum": durum,
    }
    return dashboard, metrikler


def rapor_kaydet(tum_metrikler, csv_yolu: Path):
    alanlar = ["dosya", "skor", "leke_orani", "homojenlik", "kontrast", "sure_ms", "durum"]
    with open(csv_yolu, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=alanlar)
        writer.writeheader()
        writer.writerows(tum_metrikler)
    print(f"[BILGI] CSV raporu kaydedildi: {csv_yolu}")


def esik_grafigi_olustur(tum_metrikler, cikti_yolu: Path):
    isimler = [m["dosya"].replace(".jpeg", "").replace(".jpg", "") for m in tum_metrikler]
    lekeler = [m["leke_orani"] for m in tum_metrikler]
    renkler = ["#2ecc71" if m["durum"] == "TAZE" else "#e74c3c" for m in tum_metrikler]

    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(9, 4.8))
    fig.patch.set_facecolor("#18181c")
    ax.set_facecolor("#18181c")

    bars = ax.bar(isimler, lekeler, color=renkler, width=0.58, edgecolor="#2c2c34")
    ax.axhline(12.0, color="#f39c12", linestyle="--", linewidth=2, label="Karar Esigi (%12 Leke)")

    for bar, val in zip(bars, lekeler):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 1.5,
            f"%{val:.1f}",
            ha="center",
            va="bottom",
            fontsize=9,
            color="#f0f0f0",
            fontweight="bold",
        )

    ax.set_title("Kasa Bazli Leke Orani ve Karar Esigi Analizi", fontsize=13, fontweight="bold", pad=12)
    ax.set_ylabel("Leke / Kuf Orani (%)")
    ax.set_ylim(0, max(lekeler) + 14)
    ax.grid(axis="y", color="#2d2d36", linestyle=":", linewidth=0.8)
    ax.legend(facecolor="#24242c", edgecolor="#3a3a45")

    plt.tight_layout()
    plt.savefig(cikti_yolu, dpi=150)
    plt.close(fig)
    print(f"[BILGI] Esik analiz grafigi kaydedildi: {cikti_yolu}")


def ozet_gorsel_kaydet(dashboardlar, cikti_yolu: Path):
    sutun = 2
    satir = int(np.ceil(len(dashboardlar) / sutun))
    hucre_w, hucre_h = 640, 480
    tuval = np.full((satir * hucre_h, sutun * hucre_w, 3), 18, dtype=np.uint8)

    for idx, img in enumerate(dashboardlar):
        r = idx // sutun
        c = idx % sutun
        resized = cv2.resize(img, (hucre_w, hucre_h))
        tuval[r * hucre_h : (r + 1) * hucre_h, c * hucre_w : (c + 1) * hucre_w] = resized

    cv2.imwrite(str(cikti_yolu), tuval)
    print(f"[BILGI] Toplu dashboard gorseli kaydedildi: {cikti_yolu}")


def test_seti_calistir():
    gorseller = sorted(
        p for p in ORNEKLER_DIR.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )
    if not gorseller:
        raise FileNotFoundError(f"Gorsel bulunamadi: {ORNEKLER_DIR}")

    print("\n--- TEST SETI DASHBOARD MODU ---")
    print("Sonraki kasa: herhangi bir tus | Cikis: 'q'\n")

    dashboardlar = []
    tum_metrikler = []

    for p in gorseller:
        img = cv2.imread(str(p))
        if img is None:
            continue
        frame = cv2.resize(img, (640, 480))
        dashboard, metrik = kare_analiz_et(frame, baslik=p.name, webcam_modu=False)
        dashboardlar.append(dashboard)
        tum_metrikler.append(metrik)

        print(
            f"{metrik['dosya']:<12} | Skor: {metrik['skor']:5.1f}/100 | "
            f"Leke: %{metrik['leke_orani']:5.1f} | {metrik['sure_ms']:5.1f} ms | {metrik['durum']}"
        )

        cv2.imshow("Kasa Tazelik Analiz Dashboard (Sonraki: tus | Cikis: q)", dashboard)
        tus = cv2.waitKey(0) & 0xFF
        if tus == ord("q"):
            break

    cv2.destroyAllWindows()

    if tum_metrikler:
        rapor_kaydet(tum_metrikler, CIKTI_DIR / "rapor.csv")
        esik_grafigi_olustur(tum_metrikler, CIKTI_DIR / "esik_analizi.png")
    if dashboardlar:
        ozet_gorsel_kaydet(dashboardlar, CIKTI_DIR / "kasa_test_sonuclari.png")


def webcam_calistir():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[HATA] Webcam acilamadi! Kamera baglantisini kontrol et.")
        return

    print("\n--- CANLI WEBCAM MODU ---")
    print("Ekran goruntusu kaydet: 's' | Cikis: 'q'\n")
    kayit_no = 1

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (640, 480))
        dashboard, _ = kare_analiz_et(frame, baslik="CANLI KAMERA", webcam_modu=True)
        cv2.imshow("Canli Webcam - Kasa Tazelik Dashboard (s: Kaydet | q: Cikis)", dashboard)

        tus = cv2.waitKey(1) & 0xFF
        if tus == ord("q"):
            break
        elif tus == ord("s"):
            cikti = CIKTI_DIR / f"webcam_ekran_{kayit_no}.png"
            cv2.imwrite(str(cikti), dashboard)
            print(f"[BILGI] Webcam dashboard kaydedildi: {cikti}")
            kayit_no += 1

    cap.release()
    cv2.destroyAllWindows()


def main():
    print("=========================================")
    print("   KASA TAZELIK VE LEKE ANALIZ SISTEMI")
    print("=========================================")
    print("1 - Test Seti Dashboard (kasa1-8 + Rapor)")
    print("2 - Canli Webcam Modu")
    print("=========================================")
    secim = input("Seciminiz (1/2): ").strip()

    if secim == "2":
        webcam_calistir()
    else:
        test_seti_calistir()


if __name__ == "__main__":
    main()