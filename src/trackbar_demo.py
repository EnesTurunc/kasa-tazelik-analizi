from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ORNEKLER_DIR = ROOT / "data" / "ornekler"


def bos(_):
    pass


def urun_ic_maskesi(frame_bgr):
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
    return ic_mask


def main():
    gorsel_yolu = ORNEKLER_DIR / "kasa5.jpeg"
    if not gorsel_yolu.exists():
        raise FileNotFoundError(f"Gorsel bulunamadi: {gorsel_yolu}")

    frame = cv2.resize(cv2.imread(str(gorsel_yolu)), (640, 480))
    ic_mask = urun_ic_maskesi(frame)
    urun_bool = ic_mask > 0
    urun_alani = max(int(np.count_nonzero(urun_bool)), 1)

    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    h_c, s_c, v_c = cv2.split(hsv)
    l_c, a_c, _ = cv2.split(lab)
    yesil = (h_c >= 35) & (h_c <= 85) & (s_c > 65) & (v_c > 55)

    pencere = "Canli Esik Ayar Demosu (Cikis: q)"
    cv2.namedWindow(pencere)
    cv2.createTrackbar("Koyu Leke (V)", pencere, 125, 220, bos)
    cv2.createTrackbar("Kuf Doyg. (S)", pencere, 65, 160, bos)
    cv2.createTrackbar("Min Alan (px)", pencere, 140, 1500, bos)

    while True:
        v_esik = cv2.getTrackbarPos("Koyu Leke (V)", pencere)
        s_kuf = cv2.getTrackbarPos("Kuf Doyg. (S)", pencere)
        min_alan = max(10, cv2.getTrackbarPos("Min Alan (px)", pencere))

        curuk = ((h_c >= 5) & (h_c <= 28) & (v_c < v_esik) & (s_c > 35) & (a_c > 125)) | ((v_c < 55) & (l_c < 65))
        kuf = (s_c < s_kuf) & (v_c > 75) & (v_c < 225) & (l_c > 80)

        leke = ((curuk | kuf) & (~yesil) & urun_bool).astype(np.uint8) * 255
        leke = cv2.morphologyEx(leke, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        leke = cv2.morphologyEx(leke, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))

        konturlar, _ = cv2.findContours(leke, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        temiz = np.zeros_like(leke)
        for cnt in konturlar:
            if cv2.contourArea(cnt) >= min_alan:
                cv2.drawContours(temiz, [cnt], -1, 255, thickness=cv2.FILLED)

        oran = (int(np.count_nonzero(temiz > 0)) / urun_alani) * 100.0
        sol = frame.copy()
        sol[temiz > 0] = (0, 0, 235)
        cv2.rectangle(sol, (0, 0), (640, 38), (20, 20, 24), -1)
        cv2.putText(
            sol,
            f"Canli Leke Orani: %{oran:.1f}  |  V<{v_esik}  S<{s_kuf}  MinAlan:{min_alan}",
            (12, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 255, 255),
            1,
        )

        cv2.imshow(pencere, sol)
        if (cv2.waitKey(30) & 0xFF) == ord("q"):
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()