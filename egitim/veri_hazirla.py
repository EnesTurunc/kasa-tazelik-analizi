"""Parquet dosyalarindan kucuk egitim goruntuleri uretir (canli sistemle ayni kirpma ve isik duzeltme).

Kullanim: python egitim/veri_hazirla.py <parca 0-3>   (dort parca ayni anda calisabilir)
"""
import csv
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from tazelik_motoru import TazelikMotoru, boyutla, isik_duzelt  # noqa: E402

HAM, CIKTI = ROOT / "data/veri_seti/ham", ROOT / "data/veri_seti/islenmis"


def main():
    CIKTI.mkdir(parents=True, exist_ok=True)
    motor = TazelikMotoru(model_yolu="yok")
    parca = int(sys.argv[1])
    satirlar, no = [], parca * 10000

    def coz(b):
        im = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_REDUCED_COLOR_2)
        return None if im is None else boyutla(im)

    with ThreadPoolExecutor(3) as havuz:
        for dosya in [sorted(HAM.glob("*.parquet"))[parca]]:
            for parti in pq.ParquetFile(dosya).iter_batches(batch_size=32):
                d = parti.to_pydict()
                resimler = havuz.map(coz, [x["bytes"] for x in d["image"]])
                for im, etiket, tur, ham in zip(resimler, d["label"], d["fruit_type"], d["image"]):
                    no += 1
                    if im is None:
                        continue
                    h, w = im.shape[:2]
                    kutular = motor.urunleri_bul(im)
                    disi = np.ones((h, w), bool)
                    for k in kutular:
                        x1, y1, x2, y2 = k["kutu"]
                        disi[y1:y2, x1:x2] = False
                    if kutular:
                        im = isik_duzelt(im, disi)
                        x1, y1, x2, y2 = max((k["kutu"] for k in kutular), key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
                        kirp = im[y1:y2, x1:x2]
                    else:
                        kirp = im
                    for ad, g in (("tam", im), ("kirp", kirp)):
                        cv2.imwrite(str(CIKTI / f"{no:05d}_{ad}.jpg"), cv2.resize(g, (192, 192), interpolation=cv2.INTER_AREA))
                    satirlar.append([no, tur, etiket, ham.get("path") or "", int(bool(kutular))])
            print(dosya.name, no, flush=True)
    with open(CIKTI / f"liste_{parca}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["no", "tur", "curuk", "ad", "kutu_var"])
        w.writerows(satirlar)


if __name__ == "__main__":
    main()
