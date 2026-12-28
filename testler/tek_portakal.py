"""Tek portakali farkli renk zeminlere koyup karari sinar (yapay birlestirme).

Portakallar kasa3 (taze) ve kasa7 (kuflu) fotograflarindan kesilir; bu gercek
telefon cekiminin yerini tutmaz, zemin renginin karari bozup bozmadigini gosterir.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from tazelik_motoru import TazelikMotoru, isaretle  # noqa: E402

# (dosya, merkez x, merkez y, yaricap) 2304x1728 orijinalde
ORNEKLER = {"taze_a": (3, 740, 880, 166), "taze_b": (3, 1330, 1090, 174), "taze_c": (3, 1570, 866, 164),
            "kuflu_a": (7, 635, 1040, 132), "kuflu_b": (7, 1280, 1135, 136), "kuflu_c": (7, 1630, 535, 130),
            "az_kuflu": (7, 1885, 850, 126)}
ZEMIN = {"beyaz": (240, 240, 240), "siyah": (25, 25, 25), "gri": (128, 128, 128), "mavi": (190, 90, 30), "acik_mavi": (235, 205, 165),
         "yesil": (60, 140, 40), "kirmizi": (40, 40, 190), "sari": (60, 210, 240), "turuncu": (40, 130, 235), "pembe": (200, 180, 245),
         "mor": (140, 50, 110), "kahve": (45, 75, 115), "bej": (175, 205, 225)}


def sahne(ornek, renk, cap=300):
    no, x, y, r = ORNEKLER[ornek]
    im = cv2.imread(str(ROOT / "data" / "ornekler" / f"kasa{no}.jpeg"))
    p = cv2.resize(im[y - r:y + r, x - r:x + r], (cap, cap), interpolation=cv2.INTER_AREA)
    yy, xx = np.mgrid[0:480, 0:640]
    isik = 1.05 - 0.2 * np.hypot(xx - 200, yy - 120) / 600
    golge = 1 - 0.35 * np.exp(-(((xx - 345) / (cap * .55)) ** 2 + ((yy - 240 - cap * .4) / (cap * .22)) ** 2))
    zemin = np.array(renk, np.float32) * (isik * golge)[..., None] + np.random.default_rng(3).normal(0, 3, (480, 640, 1))
    m = np.zeros((cap, cap), np.float32)
    cv2.circle(m, (cap // 2, cap // 2), int(cap * .47), 1, -1)
    m = cv2.GaussianBlur(m, (0, 0), 2)[..., None]
    y0, x0 = 240 - cap // 2, 320 - cap // 2
    zemin[y0:y0 + cap, x0:x0 + cap] = zemin[y0:y0 + cap, x0:x0 + cap] * (1 - m) + p * m
    return zemin.clip(0, 255).astype(np.uint8)


def main():
    motor = TazelikMotoru()
    paneller, dogru, toplam = [], 0, 0
    print("zemin".ljust(10), *[o.ljust(14) for o in ORNEKLER])
    for z, renk in ZEMIN.items():
        satir, sira = [], []
        for o in ORNEKLER:
            s, g = motor.analiz(sahne(o, renk), ayrintili=True)
            ok = s["durum"] in (("TAZE",) if o.startswith("taze") else ("CURUK", "RISKLI"))
            dogru += ok
            toplam += 1
            satir.append(f"{'' if ok else '!'}{s['durum'][:8]} {s['curuk_orani']}".ljust(14))
            sira.append(cv2.resize(isaretle(g["orijinal"], s, g.get("leke")), (180, 135)))
        paneller.append(np.hstack(sira))
        print(z.ljust(10), *satir)
    print(f"dogru: {dogru}/{toplam}")
    if len(sys.argv) > 1:
        cv2.imwrite(sys.argv[1], np.vstack(paneller))


if __name__ == "__main__":
    main()
