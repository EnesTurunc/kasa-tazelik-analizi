"""Dogrulama ve test fotograflarini (egitimde gorulmeyenler) 640 px olarak kaydeder: <parca 0-3>."""
import csv
import sys

import cv2
import numpy as np
import pyarrow.parquet as pq
from egit import VERI, bol, re


def main():
    parca, satirlar = int(sys.argv[1]), []
    for r in csv.DictReader(open(VERI / f"islenmis/liste_{parca}.csv", encoding="utf-8")):
        satirlar.append({"no": int(r["no"]), "tur": r["tur"], "curuk": r["curuk"] == "1",
                         "sira": int(re.search(r"\((\d+)\)", r["ad"]).group(1))})
    # Her tur/etiket grubu tek parcada oldugundan bolme egitimdekiyle aynidir.
    _, dog, tst = bol(satirlar)
    test = {s["no"]: (s, ad) for ad, k in (("dogrulama", dog), ("test", tst)) for s in k}
    for ad in ("dogrulama", "test"):
        (VERI / ad).mkdir(exist_ok=True)
    no = parca * 10000
    for parti in pq.ParquetFile(sorted((VERI / "ham").glob("*.parquet"))[parca]).iter_batches(batch_size=16):
        for d in parti.column("image").to_pylist():
            no += 1
            if no in test:
                im = cv2.imdecode(np.frombuffer(d["bytes"], np.uint8), cv2.IMREAD_REDUCED_COLOR_2)
                k = 640 / max(im.shape[:2])
                s, ad = test[no]
                cv2.imwrite(str(VERI / f"{ad}/{s['tur']}_{int(s['curuk'])}_{no:05d}.jpg"),
                            cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 93])


if __name__ == "__main__":
    main()
