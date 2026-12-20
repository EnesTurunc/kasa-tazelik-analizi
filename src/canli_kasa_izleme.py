from pathlib import Path
import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops

ROOT = Path(__file__).resolve().parent.parent
ORNEKLER_DIR = ROOT / "data" / "ornekler"
CIKTI_DIR = ROOT / "data" / "cikti"
CIKTI_DIR.mkdir(parents=True, exist_ok=True)


def urun_ic_maskesi_olustur(frame_bgr):
    """
    1) 4 köşeden beyaz/sade arka planı ayırarak kasa sınırını bulur.
    2) Ahşap kasa kenarlarını dışarıda bırakmak için kasanın sadece iç kısmını (meyve ROI) seçer.
    """
    h, w = frame_bgr.shape[:2]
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

    # En büyük dış kontur = kasa
    konturlar, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not konturlar:
        ic_maske = np.zeros((h, w), dtype=np.uint8)
        ic_maske[int(h * 0.2) : int(h * 0.8), int(w * 0.2) : int(w * 0.8)] = 255
        return ic_maske

    en_buyuk = max(konturlar, key=cv2.contourArea)
    x, y, bw, bh = cv2.boundingRect(en_buyuk)

    # Ahşap kasa duvarlarını ve köşelerini kesip sadece meyvelerin olduğu iç alanı al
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


def kare_analiz_et(frame_bgr):
    """Kasa içi meyve bölgesinde çürük kahverengi/siyah ve küf tespiti yapar."""
    lab_f = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

    h_chan, s_chan, v_chan = cv2.split(hsv)
    l_chan, a_chan, b_chan = cv2.split(lab_f)

    mask = urun_ic_maskesi_olustur(frame_bgr)
    urun_bool = mask > 0
    urun_alani = max(int(np.count_nonzero(urun_bool)), 1)

    # 1) Sağlıklı canlı yeşil yaprakları koru (mandalina/elma yaprağı leke sayılmasın)
    yesil_yaprak = (h_chan >= 35) & (h_chan <= 85) & (s_chan > 65) & (v_chan > 55)

    # 2) Koyu kahverengi / siyah çürüme ve ezilme
    curuk_kahve_siyah = (
        (h_chan >= 5) & (h_chan <= 28) & (v_chan < 125) & (s_chan > 35) & (a_chan > 125)
    ) | ((v_chan < 55) & (l_chan < 65))

    # 3) Küf tespiti (gri / soluk beyaz / mat yeşilimsi küf tabakası)
    kuf = (s_chan < 65) & (v_chan > 75) & (v_chan < 225) & (l_chan > 80)

    leke_bool = (curuk_kahve_siyah | kuf) & (~yesil_yaprak) & urun_bool

    # Gürültü ve çok ince gölge çizgilerini temizle
    leke_u8 = leke_bool.astype(np.uint8) * 255
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    leke_u8 = cv2.morphologyEx(leke_u8, cv2.MORPH_OPEN, k_open)
    leke_u8 = cv2.morphologyEx(leke_u8, cv2.MORPH_CLOSE, k_close)

    # Sadece belirgin bitişik çürük/küf lekelerini say
    leke_konturlar, _ = cv2.findContours(leke_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    temiz_leke = np.zeros_like(leke_u8)
    min_leke_alani = max(140, int(urun_alani * 0.01))
    for cnt in leke_konturlar:
        if cv2.contourArea(cnt) >= min_leke_alani:
            cv2.drawContours(temiz_leke, [cnt], -1, 255, thickness=cv2.FILLED)

    leke_bool = temiz_leke > 0
    leke_orani = (int(np.count_nonzero(leke_bool)) / urun_alani) * 100.0

    # GLCM Homojenlik
    glcm = graycomatrix(gray, distances=[1], angles=[0], levels=256, symmetric=True, normed=True)
    homojenlik = float(graycoprops(glcm, "homogeneity")[0, 0])

   # Tazelik skoru (0-100)
    skor = max(0.0, min(100.0, 100.0 - (leke_orani * 2.0) - ((1.0 - homojenlik) * 10.0)))

    # Karar kuralı
    if leke_orani < 12.0 and skor >= 70.0:
        durum = "TAZE"
        renk = (46, 204, 113)   # Yeşil (BGR)
    elif leke_orani < 25.0 and skor >= 45.0:
        durum = "LEKELI / RISKLI"
        renk = (0, 165, 255)    # Turuncu (BGR)
    else:
        durum = "CURUK / BOZULMUS"
        renk = (0, 0, 255)      # Kırmızı (BGR)

    # Görselleştirme
    cizim = frame_bgr.copy()
    konturlar, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(cizim, konturlar, -1, renk, 2)
    cizim[leke_bool] = (0, 0, 235)

    cv2.rectangle(cizim, (0, 0), (cizim.shape[1], 66), (20, 20, 20), -1)
    cv2.putText(
        cizim,
        f"Skor: {skor:.1f}/100 | Leke: %{leke_orani:.1f}",
        (12, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (255, 255, 255),
        2,
    )
    cv2.putText(
        cizim,
        f"Durum: {durum}",
        (12, 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        renk,
        2,
    )

    return cizim, skor, durum, leke_orani


def ozet_gorsel_kaydet(sonuc_gorselleri, cikti_yolu: Path):
    sutun = 4
    satir = int(np.ceil(len(sonuc_gorselleri) / sutun))
    hucre_w, hucre_h = 360, 270
    tuval = np.full((satir * hucre_h, sutun * hucre_w, 3), 245, dtype=np.uint8)

    for idx, img in enumerate(sonuc_gorselleri):
        r = idx // sutun
        c = idx % sutun
        resized = cv2.resize(img, (hucre_w, hucre_h))
        tuval[r * hucre_h : (r + 1) * hucre_h, c * hucre_w : (c + 1) * hucre_w] = resized

    cv2.imwrite(str(cikti_yolu), tuval)
    print(f"\n[BİLGİ] Toplu karşılaştırma görseli kaydedildi: {cikti_yolu}")


def main():
    gorseller = sorted(
        p for p in ORNEKLER_DIR.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )
    if not gorseller:
        raise FileNotFoundError(f"Görsel bulunamadı: {ORNEKLER_DIR}")

    print("--- KASA TAZELIK VE LEKE ANALIZI ---")
    print("İlerlemek için herhangi bir tuşa, çıkmak için 'q' tuşuna bas.\n")

    ozet_gorseller = []
    for p in gorseller:
        img = cv2.imread(str(p))
        if img is None:
            continue
        frame = cv2.resize(img, (640, 480))
        cizim, skor, durum, leke_orani = kare_analiz_et(frame)
        ozet_gorseller.append(cizim)

        print(f"{p.name:<12} | Skor: {skor:5.1f}/100 | Leke: %{leke_orani:5.1f} | Durum: {durum}")

        cv2.imshow("Kasa Tazelik ve Leke Analizi (Sonraki: herhangi tus | Cikis: q)", cizim)
        tus = cv2.waitKey(0) & 0xFF
        if tus == ord("q"):
            break

    cv2.destroyAllWindows()
    if ozet_gorseller:
        ozet_gorsel_kaydet(ozet_gorseller, CIKTI_DIR / "kasa_test_sonuclari.png")


if __name__ == "__main__":
    main()