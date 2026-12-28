"""sistem_olc.py ciktilarini ozetler: <dogrulama|test>"""
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

V = Path(__file__).resolve().parent.parent / "data/veri_seti"
tur = defaultdict(Counter)
for yol in V.glob(f"sonuc_{sys.argv[1]}_*.csv"):
    for r in csv.DictReader(open(yol, encoding="utf-8")):
        ad, etiket, _ = r["dosya"].split("_")
        for k in (ad, "TOPLAM"):
            tur[k]["curuk" if etiket == "1" else "taze", r["durum"]] += 1
D = ["TAZE", "RISKLI", "CURUK", "EMIN_DEGIL", "URUN_YOK"]
print("tur".ljust(13), "gercek", *[d.rjust(10) for d in D])
for k in sorted(tur, key=lambda k: (k == "TOPLAM", k)):
    for e in ("taze", "curuk"):
        print(k.ljust(13), e.ljust(6), *[str(tur[k][e, d]).rjust(10) for d in D])
