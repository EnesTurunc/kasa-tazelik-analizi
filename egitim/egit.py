"""Taze/curuk siniflandiricisini egitir ve egitimde hic gorulmemis fotograflarda olcer.

Ayni meyvenin art arda cekilmis kareleri hem egitime hem teste dusmesin diye
bolme rastgele degil, her sinifin ardisik bloklariyla yapilir; ayrica birbirinin
kopyasina cok benzeyen egitim kareleri atilir.
"""
import csv
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from tazelik_modeli import BOY, ORT, STD, ag_olustur, hazirla  # noqa: E402

VERI = ROOT / "data/veri_seti"
rng = np.random.default_rng(11)
torch.manual_seed(11)


def ozet(im):
    g = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (17, 16), interpolation=cv2.INTER_AREA)
    return (g[:, 1:] > g[:, :-1]).ravel()


def bol(satirlar):
    gruplar = defaultdict(list)
    for s in satirlar:
        gruplar[s["tur"], s["curuk"]].append(s)
    e, d, t = [], [], []
    for g in gruplar.values():
        g.sort(key=lambda s: s["sira"])  # cekim sirasi (dosya adi sirasi 1, 10, 100 diye gider)
        n = len(g)
        e += g[: int(n * 0.7)]
        d += g[int(n * 0.7): int(n * 0.8)]
        t += g[int(n * 0.8):]
    return e, d, t


def cogalt(im):
    """Canli cekim kosullari: isik, renk, bulaniklik, gurultu, kadraj ve donme."""
    h, w = im.shape[:2]
    olcek = rng.uniform(0.95, 1.35)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-180, 180) if rng.random() < 0.5 else rng.uniform(-20, 20), olcek)
    M[:, 2] += rng.uniform(-0.08, 0.08, 2) * w
    im = cv2.warpAffine(im, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)
    if rng.random() < 0.5:
        im = im[:, ::-1]
    f = im.astype(np.float32) / 255
    f = np.power(f, rng.uniform(0.6, 1.6)) * rng.uniform(0.88, 1.12, 3).astype(np.float32)
    f = f.clip(0, 1)
    if rng.random() < 0.3:
        f = cv2.GaussianBlur(f, (0, 0), rng.uniform(0.5, 1.8))
    if rng.random() < 0.3:
        f = f + rng.normal(0, rng.uniform(0.01, 0.04), f.shape).astype(np.float32)
    return (f.clip(0, 1) * 255).astype(np.uint8)


def tahmin(ag, x):
    ag.eval()
    with torch.inference_mode():
        return torch.cat([ag(p).squeeze(1) for p in x.split(128)])


def olc(p, y):
    k = p >= 0.5
    return {"dogruluk": round(float((k == y).mean()), 4), "curugu_yakalama": round(float(k[y].mean()), 4),
            "tazeyi_tanima": round(float((~k[~y]).mean()), 4), "adet": int(len(y))}


def main():
    donem = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    satirlar = [{"no": int(r["no"]), "tur": r["tur"], "curuk": r["curuk"] == "1",
                 "sira": int(re.search(r"\((\d+)\)", r["ad"]).group(1))}
                for yol in sorted((VERI / "islenmis").glob("liste_*.csv")) for r in csv.DictReader(open(yol, encoding="utf-8"))]
    egit, dog, test = bol(satirlar)

    def oku(s, ad):
        return cv2.imread(str(VERI / f"islenmis/{s['no']:05d}_{ad}.jpg"))

    kontrol = np.stack([ozet(oku(s, "tam")) for s in dog + test])
    temiz = [s for s in egit if (kontrol != ozet(oku(s, "tam"))).sum(1).min() > 20]
    print(f"egitim {len(temiz)} (benzer oldugu icin atilan {len(egit) - len(temiz)}), dogrulama {len(dog)}, test {len(test)}", flush=True)

    resim = [(oku(s, ad), s["curuk"]) for s in temiz for ad in ("tam", "kirp")]
    kume = {ad: (torch.from_numpy(np.stack([hazirla(oku(s, "kirp")) for s in k])), np.array([s["curuk"] for s in k]))
            for ad, k in (("dog", dog), ("test", test))}

    ag = ag_olustur()
    hazir = torch.load(VERI / "mobilenet_v3_small-047dcff4.pth", weights_only=True)
    ag.load_state_dict({k: v for k, v in hazir.items() if not k.startswith("classifier.3")}, strict=False)
    opt = torch.optim.AdamW([{"params": ag.features.parameters(), "lr": 4e-4}, {"params": ag.classifier.parameters(), "lr": 1.5e-3}], weight_decay=0.02)
    parti, adim = 48, len(resim) // 48
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, [4e-4, 1.5e-3], total_steps=donem * adim)
    kayip = nn.BCEWithLogitsLoss()
    en_iyi, durum = 1e9, None
    for d in range(donem):
        t0, top = time.time(), 0.0
        ag.train()
        sira = rng.permutation(len(resim))
        for i in range(adim):
            sec = sira[i * parti:(i + 1) * parti]
            x = torch.from_numpy(np.stack([hazirla(cogalt(resim[j][0])) for j in sec]))
            y = torch.tensor([float(resim[j][1]) for j in sec]) * 0.94 + 0.03
            opt.zero_grad()
            k = kayip(ag(x).squeeze(1), y)
            k.backward()
            opt.step()
            plan.step()
            top += k.item()
        z = tahmin(ag, kume["dog"][0])
        dk = kayip(z, torch.from_numpy(kume["dog"][1]).float()).item()
        print(f"donem {d + 1}/{donem} kayip {top / adim:.3f} dogrulama {dk:.3f} {olc(torch.sigmoid(z).numpy(), kume['dog'][1])} {time.time() - t0:.0f} sn", flush=True)
        if dk < en_iyi:
            en_iyi, durum = dk, {k: v.clone() for k, v in ag.state_dict().items()}
    ag.load_state_dict(durum)

    # Olasiliklarin asiri kendinden emin olmamasi icin sicaklik ayari (dogrulama kumesinde).
    z, y = tahmin(ag, kume["dog"][0]), torch.from_numpy(kume["dog"][1]).float()
    T = min(np.arange(0.6, 4.01, 0.1), key=lambda t: kayip(z / t, y).item())
    p = torch.sigmoid(tahmin(ag, kume["test"][0]) / T).numpy()
    yt = kume["test"][1]
    sonuc = {"test": olc(p, yt), "sicaklik": round(float(T), 2), "tur": {}}
    turler = np.array([s["tur"] for s in test])
    for t in sorted(set(turler)):
        sonuc["tur"][t] = olc(p[turler == t], yt[turler == t])
    print(json.dumps(sonuc, indent=1))
    (ROOT / "models").mkdir(exist_ok=True)
    torch.save({"agirlik": durum, "sicaklik": float(T)}, ROOT / "models/tazelik_modeli.pt")
    (ROOT / "models/olcum.json").write_text(json.dumps(sonuc, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
