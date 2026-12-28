"""Tum sistemi (urun bulma + goruntu isleme + model) gorulmemis fotograflarda calistirir.

Kullanim: python egitim/sistem_olc.py <dogrulama|test> <parca> <parca_sayisi>
"""
import csv
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from tazelik_motoru import TazelikMotoru  # noqa: E402


def main():
    kume, parca, adet = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    klasor = ROOT / "data/veri_seti" / kume
    motor = TazelikMotoru()
    with open(ROOT / f"data/veri_seti/sonuc_{kume}_{parca}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dosya", "durum", "oran", "p", "urun"])
        for yol in sorted(klasor.glob("*.jpg"))[parca::adet]:
            s = motor.analiz(cv2.imread(str(yol)))
            u = s["urunler"]
            p = max((x["model_olasilik"] for x in u), default="")
            w.writerow([yol.name, s["durum"], s["curuk_orani"], p, len(u)])


if __name__ == "__main__":
    main()
