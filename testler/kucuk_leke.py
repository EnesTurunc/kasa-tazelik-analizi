"""Telefonla cekilen portakaldaki kucuk lekeyi 9 kosulda ve taze portakallarda yanlis alarmi sinar.

Yerel verileri kullanir: data/kayitlar (3, 4, 6 lekeli; 2, 5 lekesiz) ve data/veri_seti/taze_portakal.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from tazelik_motoru import TazelikMotoru, isaretle  # noqa: E402


def gamma(g):
    return lambda i: (255 * (i / 255.0) ** g).astype("uint8")


def renk(b, r):
    return lambda i: (i * np.array([b, 1, r])).clip(0, 255).astype("uint8")


def uzak(i):
    h, w = i.shape[:2]
    q = cv2.resize(i, None, fx=0.65, fy=0.65, interpolation=cv2.INTER_AREA)
    return cv2.copyMakeBorder(q, 0, h - q.shape[0], 0, w - q.shape[1], cv2.BORDER_REPLICATE)


KOSUL = {"ham": lambda i: i, "koyu": gamma(1.4), "acik": gamma(0.75), "sari": renk(0.8, 1.08), "mavi": renk(1.15, 0.9),
         "bulanik": lambda i: cv2.GaussianBlur(i, (0, 0), 1.5), "uzak": uzak, "donuk": lambda i: cv2.rotate(i, 0),
         "jpg45": lambda i: cv2.imdecode(cv2.imencode(".jpg", i, [1, 45])[1], 1)}


def main():
    motor, resim = TazelikMotoru(), []
    for n in (3, 4, 6, 2, 5):
        img = cv2.imread(str(ROOT / f"data/kayitlar/{n}.jpg"))
        if img is None:
            continue
        satir = []
        for ad, f in KOSUL.items():
            s, g = motor.analiz(f(img), ayrintili=True)
            satir.append(f"{ad}:{s['durum']}{'*' if any(u['kucuk_leke'] for u in s['urunler']) else ''}")
            if ad == "ham":
                resim.append(isaretle(g["orijinal"], s, g.get("leke")))
        print(n, "lekeli " if n in (3, 4, 6) else "lekesiz", *satir)
    taze = [motor.analiz(cv2.imread(str(p))) for p in sorted((ROOT / "data/veri_seti/taze_portakal").glob("*.jpg"))]
    if taze:
        print(f"taze portakal: {len(taze)}, kucuk leke alarmi: {sum(any(u['kucuk_leke'] for u in s['urunler']) for s in taze)},",
              {d: sum(s["durum"] == d for s in taze) for d in ("TAZE", "RISKLI", "CURUK", "URUN_YOK")})
    if len(sys.argv) > 1 and resim:
        cv2.imwrite(sys.argv[1], np.hstack(resim))


if __name__ == "__main__":
    main()
