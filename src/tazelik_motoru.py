"""Kasa tazelik motoru: meyveyi bul -> isigi duzelt -> meyveyi ayir -> curugu olc.

Kararlar dosya adina veya kadrajdaki konuma degil, tek tek bulunan meyvelerin
yuzeyine bakilarak verilir. Web sitesi ve testler ayni motoru kullanir.
"""
import threading
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
YOLO_YOLU = ROOT / "notebooks" / "yolov8n.pt"
MODEL_YOLU = ROOT / "models" / "tazelik_modeli.pt"

GENISLIK = 640
# COCO siniflari. Kuflu/curuk meyveler cogunlukla "donut" olarak bulunuyor;
# etiketi degil yalnizca konumu kullandigimiz icin bu sorun degil.
URUN_SINIFLARI = {46: "Muz", 47: "Elma", 49: "Portakal", 50: "Brokoli", 51: "Havuc", 54: None}
GUVEN_ESIGI = 0.06  # tek bir kutu icin
SAHNE_GUVENI = 0.15  # sahnede urun var diyebilmek icin en iyi kutunun guveni

RISK_ORANI = 10.0
TURUNCU_RISK = 5.0
CURUK_ORANI = 20.0
KESIN_CURUK = 45.0  # bu kadar genis alanda model ne derse desin curuktur


def boyutla(bgr, genislik=GENISLIK):
    """En-boy oranini bozmadan kucultur."""
    h, w = bgr.shape[:2]
    olcek = genislik / max(h, w)
    interp = cv2.INTER_AREA if olcek < 1 else cv2.INTER_LINEAR
    return cv2.resize(bgr, (max(1, round(w * olcek)), max(1, round(h * olcek))), interpolation=interp)


def isik_duzelt(bgr, urun_disi):
    """Beyaz dengesi (urun disindaki notr yuzeylerden) ve pozlama duzeltmesi."""
    f = bgr.astype(np.float32) / 255.0
    parlak = f.max(axis=2)
    ust = float(np.percentile(parlak, 98))
    if ust < 0.05:
        return bgr
    doygunluk = 1.0 - f.min(axis=2) / np.maximum(parlak, 1e-3)
    notr = urun_disi & (parlak > 0.55 * ust) & (parlak < 0.995) & (doygunluk < 0.16)
    # Pastel zemin (acik mavi, pembe) isik rengi sanilmasin diye sinirlar dar tutuldu.
    # Referans olacak kadar notr alan yoksa renge dokunma: tahmini duzeltme zarar verir.
    if np.count_nonzero(notr) > 0.03 * notr.size:
        ref = np.median(f[notr], axis=0)
        kazanc = np.clip(ref.mean() / np.maximum(ref, 1e-3), 0.88, 1.14)
        f = np.clip(f * kazanc, 0, 1)
    return (f * 255).astype(np.uint8)


def urun_pozlamasi(bgr, urun):
    """Los goruntude meyvenin en aydinlik kismini referans alip parlakligi yukseltir.

    Ust sinir var: tamamen kararmis urun, aydinlatilarak saglikli gosterilmemeli.
    """
    if not urun.any():
        return bgr
    f = bgr.astype(np.float32) / 255.0
    ref = float(np.percentile(f.max(axis=2)[urun], 90))
    gamma = np.clip(np.log(0.80) / np.log(np.clip(ref, 0.05, 0.95)), 0.5, 1.0)
    return (np.power(f, gamma) * 255).astype(np.uint8)


def algilama_icin_aydinlat(bgr):
    """Karanlik karede YOLO'nun urunleri bulabilmesi icin ortalama parlakligi yukseltir."""
    ort = float(bgr.max(axis=2).mean()) / 255.0
    if not 0.04 < ort < 0.5:
        return bgr
    gamma = max(0.45, np.log(0.55) / np.log(ort))
    return cv2.LUT(bgr, (np.power(np.arange(256) / 255.0, gamma) * 255).astype(np.uint8))


def kutulari_temizle(kutular):
    """Kasanin tamamini kaplayan kutulari (icinde 3+ baska kutu olan) atar."""
    sonuc = []
    for i, k in enumerate(kutular):
        x1, y1, x2, y2 = k["kutu"]
        icerde = 0
        for j, d in enumerate(kutular):
            a1, b1, a2, b2 = d["kutu"]
            mx, my = (a1 + a2) / 2, (b1 + b2) / 2
            alan_orani = ((a2 - a1) * (b2 - b1)) / max((x2 - x1) * (y2 - y1), 1)
            if i != j and x1 < mx < x2 and y1 < my < y2 and alan_orani < 0.45:
                icerde += 1
        if icerde < 3:
            sonuc.append(k)
    return sonuc


def urun_maskesi(bgr, kutular):
    """GrabCut ile meyve yuzeyini tahta, zemin ve golgeden ayirir."""
    h, w = bgr.shape[:2]
    olcek = 256 / max(h, w)
    kucuk = cv2.resize(bgr, None, fx=olcek, fy=olcek, interpolation=cv2.INTER_AREA)
    m = np.full(kucuk.shape[:2], cv2.GC_BGD, np.uint8)
    for k in kutular:
        x1, y1, x2, y2 = (int(v * olcek) for v in k["kutu"])
        bolge = m[y1:y2, x1:x2]
        bolge[bolge == cv2.GC_BGD] = cv2.GC_PR_BGD
    for k in kutular:
        x1, y1, x2, y2 = (v * olcek for v in k["kutu"])
        merkez = (int((x1 + x2) / 2), int((y1 + y2) / 2))
        cv2.ellipse(m, merkez, (max(1, int((x2 - x1) * 0.44)), max(1, int((y2 - y1) * 0.44))), 0, 0, 360, cv2.GC_PR_FGD, -1)
    elips = m == cv2.GC_PR_FGD
    try:
        cv2.setRNGSeed(7)
        cv2.grabCut(kucuk, m, None, np.zeros((1, 65)), np.zeros((1, 65)), 2, cv2.GC_INIT_WITH_MASK)
        on = (m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD)
    except cv2.error:
        on = elips
    # GrabCut curuk bolgeleri "arka plan" sanabilir: elipsin ic kismi her zaman urundur.
    ic, dis = np.zeros_like(m), np.zeros_like(m)
    for k in kutular:
        x1, y1, x2, y2 = (v * olcek for v in k["kutu"])
        if k["sinif"] not in (47, 49, 54):  # muz vb. yuvarlak degil: elips siniri uygulanmaz
            dis[int(y1):int(np.ceil(y2)), int(x1):int(np.ceil(x2))] = 1
            if k["sinif"] == 46:
                continue
        else:  # kutu koselerindeki parmak ve zemin disarida kalsin
            cv2.ellipse(dis, (int((x1 + x2) / 2), int((y1 + y2) / 2)),
                        (int(np.ceil((x2 - x1) * 0.51)), int(np.ceil((y2 - y1) * 0.51))), 0, 0, 360, 1, -1)
        cv2.ellipse(ic, (int((x1 + x2) / 2), int((y1 + y2) / 2)),
                    (max(1, int((x2 - x1) * 0.36)), max(1, int((y2 - y1) * 0.36))), 0, 0, 360, 1, -1)
    on = ((on & (dis > 0)) | (ic > 0)).astype(np.uint8)
    return cv2.resize(on, (w, h), interpolation=cv2.INTER_NEAREST) > 0


def curuk_maskesi(bgr, urun, kutular):
    """Lab uzayinda kahverengi curuk, gri/beyaz kuf ve siyah doku."""
    yumusak = cv2.bilateralFilter(bgr, 5, 35, 5)
    lab = cv2.cvtColor(yumusak.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    L, a, b = cv2.split(lab)
    kroma = np.hypot(a, b)
    ton = np.degrees(np.arctan2(b, a)) % 360

    kahve = (ton > 25) & (ton < 88) & (L < 54) & (kroma < 36) & (kroma > 7)
    kuf = (kroma < 17) & (L > 32) & (L < 84)
    siyah = (L < 20) & (kroma < 16)
    yaprak = (ton > 105) & (ton < 175) & (L < 55) & (kroma > 14)

    # Turuncu/kirmizi meyvede yesilimsi mat yuzey yaprak degil kuftur. Yesil elma ve
    # armutta ayni renk sagliklidir; bu yuzden her meyvenin kendi baskin rengine bakilir.
    yesil_kuf = np.zeros_like(urun)
    # Parlama da beyaz kuf de renksizdir: parlama kucuk, kuf ise meyvenin genis bir kismidir.
    beyaz = ((L >= 82) & (kroma < 22) & urun).astype(np.uint8)
    n, etiket, ist, _ = cv2.connectedComponentsWithStats(beyaz)
    beyaz_kuf = np.zeros_like(urun)
    for k in kutular:
        x1, y1, x2, y2 = k["kutu"]
        d = np.s_[y1:y2, x1:x2]
        canli = urun[d] & (kroma[d] > 40)
        alan = max(int(np.count_nonzero(urun[d])), 1)
        # Canli rengi kalmamis meyvede (tamami kuflu) baskin renk aranmaz.
        baskin = float(np.median(ton[d][canli])) if np.count_nonzero(canli) > 0.05 * alan else None
        k["turuncu"] = baskin is not None and baskin < 76
        # Muz, elma vb. taninanlar haric; kuflu portakali YOLO "donut" sayabiliyor ya da taniyamiyor.
        k["portakal"] = baskin is not None and 50 < baskin < 76 and k["sinif"] in (49, 54, None)
        if k["turuncu"] or np.count_nonzero(canli) <= 0.05 * alan:
            yesil_kuf[d] |= (ton[d] > 84) & (ton[d] < 220) & (L[d] > 35) & (kroma[d] < 34)
        if k["turuncu"]:  # saglikli turuncu kabuk cok doygundur; soluk bolge kuftur
            yesil_kuf[d] |= (kroma[d] < 28) & (L[d] > 35)
        icerdeki = np.unique(etiket[d][beyaz[d] > 0])
        genis = [i for i in icerdeki if ist[i, cv2.CC_STAT_AREA] > 0.05 * alan]
        if genis:
            beyaz_kuf[d] |= np.isin(etiket[d], genis)
    kuf |= yesil_kuf | beyaz_kuf
    yaprak &= ~yesil_kuf
    parlama = cv2.dilate(((beyaz > 0) & ~beyaz_kuf).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    # Meyve kenari ve meyveler arasi golge de koyudur: ince kenar seridini disarida birak.
    ic = cv2.erode(urun.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    ham = (kahve | (kuf & ~parlama) | siyah) & ~yaprak & ic

    el = cv2.getStructuringElement
    m = cv2.morphologyEx(ham.astype(np.uint8), cv2.MORPH_OPEN, el(cv2.MORPH_ELLIPSE, (5, 5)))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, el(cv2.MORPH_ELLIPSE, (7, 7)))
    n, etiket, ist, _ = cv2.connectedComponentsWithStats(m)
    tut = ist[:, cv2.CC_STAT_AREA] >= 60
    tut[0] = False
    return (tut[etiket] | yerel_lekeler(bgr, urun, kutular)) & urun


def yerel_lekeler(bgr, urun, kutular):
    """Kabuktaki kucuk kuru/soluk lekeler: her nokta kendi cevresiyle karsilastirilir.

    Renk doygunlugu cevresine gore dusen, derli toplu bolgeler aranir. Parlama
    cevresinden daha aydinlik, sap deligi cok daha koyu, golge ise ince uzundur.
    """
    sonuc = np.zeros_like(urun)
    for k in kutular:
        k["kucuk_leke"] = False
        x1, y1, x2, y2 = k["kutu"]
        d = np.s_[y1:y2, x1:x2]
        u = urun[d]
        boy = min(x2 - x1, y2 - y1)
        alan = int(np.count_nonzero(u))
        if boy < 60 or alan < 1500:  # bu kadar kucuk urunde ayrinti guvenilir degil
            continue
        L, a, b = cv2.split(cv2.cvtColor(bgr[d].astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB))
        kroma = np.hypot(a, b)
        if np.median(kroma[u]) < 35:  # canli rengi olmayan yuzeyde soluk leke aranmaz
            continue
        ton = np.degrees(np.arctan2(b, a)) % 360
        cekirdek = min(int(boy * 0.3) | 1, 151)

        def sapma(kanal):
            dolu = np.where(u, kanal, np.median(kanal[u])).clip(0, 255).astype(np.uint8)
            cevre = np.maximum(cv2.medianBlur(dolu, cekirdek).astype(np.float32), 1)
            return cv2.GaussianBlur(kanal / cevre - 1, (0, 0), max(1.0, boy * 0.012))

        solma, isik = -sapma(kroma), sapma(L)
        ic = cv2.erode(u.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=max(2, int(boy * 0.05)),
                       borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
        if not ic.any():
            continue
        doku = 1.48 * float(np.median(np.abs(solma[ic] - np.median(solma[ic]))))  # kabugun kendi oynakligi
        n, etiket, ist, _ = cv2.connectedComponentsWithStats((ic & (solma > 0.10) & (isik < 0.05)).astype(np.uint8))
        for i in range(1, n):
            en, boyu, piksel = ist[i, cv2.CC_STAT_WIDTH], ist[i, cv2.CC_STAT_HEIGHT], ist[i, cv2.CC_STAT_AREA]
            if piksel < max(25, 0.002 * alan) or piksel < 0.5 * en * boyu or max(en, boyu) > 0.35 * boy:
                continue
            q = etiket == i
            if solma[q].max() >= max(0.24, 6 * doku) and -0.10 < isik[q].mean() < 0.01 and np.median(ton[q]) < 90:
                k["kucuk_leke"] = True
                sonuc[d] |= q
    return sonuc


def merkez_kutusu(bgr, kutular):
    """Tek urun modu: ortadaki urunu secer; YOLO tanimadiysa kilavuz daireyi kullanir."""
    h, w = bgr.shape[:2]
    ortadaki = [k for k in kutular if k["kutu"][0] < w / 2 < k["kutu"][2] and k["kutu"][1] < h / 2 < k["kutu"][3]]
    if ortadaki:
        return [max(ortadaki, key=lambda k: k["guven"])]
    r = int(min(h, w) * 0.33)
    cx, cy = w // 2, h // 2
    lab = cv2.cvtColor(bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    uzaklik = np.hypot(*np.meshgrid(np.arange(w) - cx, np.arange(h) - cy))
    fark = np.linalg.norm(np.median(lab[uzaklik < r * 0.6], axis=0) - np.median(lab[uzaklik > r * 1.25], axis=0))
    if fark < 14:  # daire icindeki yuzey zeminle ayni: ortada urun yok
        return []
    return [{"kutu": (cx - r, cy - r, cx + r, cy + r), "sinif": None, "guven": 0.0}]


def durum_belirle(oran, p, portakal, kucuk_leke):
    """Olculen curuk alani ile modelin olasiligini birlestirir.

    Esikler dogrulama fotograflarinda secildi. Model burusma ve yumusamada guclu;
    olcum ise kuf ve tamamen kararmada (modelin az gordugu durumlar) guclu.
    """
    if p is None:  # model dosyasi yoksa yalnizca olcum
        if oran >= CURUK_ORANI:
            return "CURUK"
        return "RISKLI" if kucuk_leke or oran >= (TURUNCU_RISK if portakal else RISK_ORANI) else "TAZE"
    if p >= 0.6 or oran >= KESIN_CURUK or (oran >= CURUK_ORANI and (portakal or p >= 0.3)):
        return "CURUK"
    if p >= 0.4 or oran >= 30 or (portakal and oran >= TURUNCU_RISK) or kucuk_leke:
        return "RISKLI"
    return "TAZE"


SKOR_ARALIGI = {"TAZE": (70.0, 100.0), "RISKLI": (40.0, 69.0), "CURUK": (0.0, 39.0)}


def skor_hesapla(oran, p, durum):
    """0-100 tazelik skoru; her zaman verilen kararla ayni aralikta kalir."""
    olcum = min(100.0, 2.0 * oran)
    risk = olcum if p is None else 0.4 * olcum + 60.0 * p
    alt, ust = SKOR_ARALIGI[durum]
    return min(ust, max(alt, 100.0 - risk))


class TazelikMotoru:
    def __init__(self, yolo_yolu=YOLO_YOLU, model_yolu=MODEL_YOLU):
        import torch
        from ultralytics import YOLO

        self.torch = torch
        self.cihaz = 0 if torch.cuda.is_available() else "cpu"
        self.yolo = YOLO(str(yolo_yolu))
        self.kilit = threading.Lock()  # YOLO nesnesi es zamanli cagriya uygun degil
        self.siniflandirici = None
        if Path(model_yolu).exists():
            from tazelik_modeli import Siniflandirici

            self.siniflandirici = Siniflandirici(model_yolu)

    def urunleri_bul(self, bgr):
        # Ilk denemede bulunamazsa daha yuksek cozunurlukte bir kez daha bak.
        return self._yolo(bgr, 640) or self._yolo(bgr, 960)

    def _yolo(self, bgr, boyut):
        with self.kilit:
            r = self.yolo.predict(algilama_icin_aydinlat(bgr), conf=GUVEN_ESIGI, iou=0.5, agnostic_nms=True,
                                  classes=list(URUN_SINIFLARI), imgsz=boyut, device=self.cihaz, verbose=False)[0]
        h, w = bgr.shape[:2]
        kutular = []
        for xyxy, sinif, guven in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
            x1, y1, x2, y2 = (int(round(v)) for v in xyxy)
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
            if min(x2 - x1, y2 - y1) >= 14:
                kutular.append({"kutu": (x1, y1, x2, y2), "sinif": int(sinif), "guven": float(guven)})
        if not kutular or max(k["guven"] for k in kutular) < SAHNE_GUVENI:
            return []
        # Net bir urun varken cok zayif adaylar cogunlukla arka plandir (perde, el, desen).
        en_iyi = max(k["guven"] for k in kutular)
        if en_iyi >= 0.8:
            kutular = [k for k in kutular if k["guven"] >= 0.25 * en_iyi]
        return kutulari_temizle(kutular)

    def analiz(self, bgr, ayrintili=False, tek_urun=False):
        t0 = time.perf_counter()
        bgr = boyutla(bgr)
        h, w = bgr.shape[:2]
        gri = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        uyarilar = []
        if float(np.percentile(gri, 95)) < 60:
            uyarilar.append("Ortam cok karanlik, isigi artirin.")
        elif float(np.mean(gri > 250)) > 0.45:
            uyarilar.append("Goruntu fazla parlak, isigi azaltin.")

        isik_kotu = bool(uyarilar)
        kutular = self.urunleri_bul(bgr)
        if tek_urun:
            kutular = merkez_kutusu(bgr, kutular)
        sonuc = {"genislik": w, "yukseklik": h, "urunler": [], "lekeler": [], "uyarilar": uyarilar}
        if not kutular:
            sonuc.update(durum="URUN_YOK", skor=None, curuk_orani=None)
            sonuc["sure_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            return (sonuc, {"orijinal": bgr}) if ayrintili else sonuc

        disi = np.ones((h, w), bool)
        for k in kutular:
            x1, y1, x2, y2 = k["kutu"]
            disi[y1:y2, x1:x2] = False
        duz = isik_duzelt(bgr, disi)
        urun = urun_maskesi(duz, kutular)
        model_girdisi = duz  # model egitimde pozlama adimi olmadan goruntu gordu
        duz = urun_pozlamasi(duz, urun)
        leke = curuk_maskesi(duz, urun, kutular)

        bx1, by1 = min(k["kutu"][0] for k in kutular), min(k["kutu"][1] for k in kutular)
        bx2, by2 = max(k["kutu"][2] for k in kutular), max(k["kutu"][3] for k in kutular)
        if cv2.Laplacian(gri[by1:by2, bx1:bx2], cv2.CV_64F).var() < 8:
            uyarilar.append("Goruntu bulanik, kamerayi sabit tutun.")

        olasiliklar = [None] * len(kutular)
        if self.siniflandirici is not None:
            olasiliklar = self.siniflandirici.tahmin([model_girdisi[k["kutu"][1]:k["kutu"][3], k["kutu"][0]:k["kutu"][2]] for k in kutular])

        toplam = agirlikli = skor = 0.0
        for k, p in zip(kutular, olasiliklar):
            x1, y1, x2, y2 = k["kutu"]
            alan = int(np.count_nonzero(urun[y1:y2, x1:x2]))
            if alan < 80:
                continue
            oran = 100.0 * np.count_nonzero(leke[y1:y2, x1:x2]) / alan
            # Muzda kucuk benek olagandir, tek basina risk sayilmaz.
            durum = durum_belirle(oran, p, k.get("portakal", False), k["kucuk_leke"] and k["sinif"] != 46)
            sonuc["urunler"].append({
                "kutu": [x1, y1, x2, y2], "ad": URUN_SINIFLARI.get(k["sinif"]), "guven": round(k["guven"], 2),
                "curuk_orani": round(float(oran), 1), "model_olasilik": None if p is None else round(p, 3),
                "durum": durum,
                "kucuk_leke": bool(k["kucuk_leke"]),
            })
            toplam += alan
            agirlikli += alan * oran
            skor += alan * skor_hesapla(oran, p, durum)

        n = len(sonuc["urunler"])
        if n == 0:
            sonuc.update(durum="URUN_YOK", skor=None, curuk_orani=None)
        else:
            oran = agirlikli / toplam
            say = {d: sum(u["durum"] == d for u in sonuc["urunler"]) for d in ("TAZE", "RISKLI", "CURUK")}
            # Dolu kasada yalnizca kucuk lekesi olan urunler kasanin kararini degistirmez.
            kucuk = sum(u["durum"] == "RISKLI" and u["kucuk_leke"] and u["curuk_orani"] < TURUNCU_RISK
                        for u in sonuc["urunler"]) if n >= 4 else 0
            if say["CURUK"] / n >= 0.35 or oran >= KESIN_CURUK:
                durum = "CURUK"
            elif say["CURUK"] or (say["RISKLI"] - kucuk) / n > 0.25:
                durum = "RISKLI"
            else:
                durum = "TAZE"
            alt, ust = SKOR_ARALIGI[durum]
            skor = round(min(ust, max(alt, skor / toplam)), 1)
            if isik_kotu:
                durum = "EMIN_DEGIL"
            sonuc.update(durum=durum, curuk_orani=round(oran, 1), sayim=say,
                         skor=skor)

        kont, _ = cv2.findContours(leke.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        sonuc["lekeler"] = [cv2.approxPolyDP(c, 1.2, True).reshape(-1, 2).tolist() for c in kont if len(c) >= 3]
        sonuc["sure_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        if ayrintili:
            return sonuc, {"orijinal": bgr, "duzeltilmis": duz, "urun": urun, "leke": leke}
        return sonuc


RENKLER = {"TAZE": (96, 190, 60), "RISKLI": (30, 160, 240), "CURUK": (60, 60, 225), "EMIN_DEGIL": (170, 170, 170)}


def isaretle(bgr, sonuc, leke=None):
    out = bgr.copy()
    if leke is not None:
        kat = out.copy()
        kat[leke] = (40, 40, 230)
        out = cv2.addWeighted(kat, 0.5, out, 0.5, 0)
    for u in sonuc["urunler"]:
        x1, y1, x2, y2 = u["kutu"]
        cv2.rectangle(out, (x1, y1), (x2, y2), RENKLER[u["durum"]], 2)
        cv2.putText(out, f"%{u['curuk_orani']:.0f}", (x1 + 3, y1 + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 2)
        cv2.putText(out, f"%{u['curuk_orani']:.0f}", (x1 + 3, y1 + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 1)
    return out
