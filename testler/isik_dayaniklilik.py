"""8 ornek kasayi farkli (yapay) isik kosullarinda dener.

Not: Kurallar gelistirilirken bu 8 fotograf goruldu; bu yuzden bu test
"isiga dayaniklilik" testidir, genel dogruluk olcumu degildir.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from tazelik_motoru import TazelikMotoru, boyutla, isaretle  # noqa: E402


def gamma(g):
    return lambda i: (255 * (i / 255.0) ** g).astype("uint8")


def renk(b, r):
    return lambda i: (i * np.array([b, 1, r])).clip(0, 255).astype("uint8")


def yakin(i):
    h, w = i.shape[:2]
    return i[h // 4: 3 * h // 4, w // 4: 3 * w // 4]


KOSULLAR = {"orijinal": lambda i: i, "karanlik": gamma(1.6), "cok_karanlik": gamma(2.2), "parlak": gamma(0.6),
            "sari": renk(0.7, 1.1), "mavi": renk(1.15, 0.8), "yakin": yakin}


def main():
    motor = TazelikMotoru()
    dogru = dict.fromkeys(KOSULLAR, 0)
    paneller, sureler = [], []
    print("kasa", *KOSULLAR, sep="\t")
    for n in range(1, 9):
        img = boyutla(cv2.imread(str(ROOT / "data" / "ornekler" / f"kasa{n}.jpeg")), 1280)
        satir = []
        for ad, f in KOSULLAR.items():
            s, g = motor.analiz(f(img), ayrintili=True)
            ok = s["durum"] == ("TAZE" if n <= 4 else "CURUK")
            dogru[ad] += ok
            sureler.append(s["sure_ms"])
            satir.append(f"{s['curuk_orani']}{'' if ok else ' !' + s['durum'][:6]}")
            if ad == "orijinal":
                paneller.append(  # sol: isaretli, sag: meyve maskesi
                    np.hstack([isaretle(g["orijinal"], s, g["leke"]), np.where(g["urun"][..., None], g["duzeltilmis"], 0)]))
        print(n, *satir, sep="\t")
    print("dogru", *[f"{v}/8" for v in dogru.values()], sep="\t")
    print(f"ortanca sure: {np.median(sureler):.0f} ms")
    for ad, im in {"gri": np.full((480, 640, 3), 128, "uint8"), "beyaz": np.full((480, 640, 3), 250, "uint8"),
                   "siyah": np.zeros((480, 640, 3), "uint8")}.items():
        print(ad, motor.analiz(im)["durum"])
    from skimage import data
    for ad in ("astronaut", "coffee", "chelsea", "rocket"):
        s = motor.analiz(cv2.cvtColor(getattr(data, ad)(), cv2.COLOR_RGB2BGR))
        print("urunsuz", ad, s["durum"], [(u["ad"], u["guven"]) for u in s["urunler"]])
    if len(sys.argv) > 1:
        cv2.imwrite(sys.argv[1], np.vstack([cv2.resize(p, None, fx=0.6, fy=0.6) for p in paneller]))


if __name__ == "__main__":
    main()
