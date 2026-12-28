"""Kasa Tazelik web sunucusu. Calistirma: python web/sunucu.py [--ac]

Bilgisayar: http://localhost:8000
Telefon:    https://<yerel-ip>:8443 (ayni Wi-Fi; giris yalnizca QR'daki anahtarla)
"""
import asyncio
import base64
import csv
import io
import ipaddress
import secrets
import socket
import sqlite3
import sys
import webbrowser
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from tazelik_motoru import TazelikMotoru, isaretle  # noqa: E402

KAYIT_DIR = ROOT / "data" / "kayitlar"
KAYIT_DIR.mkdir(parents=True, exist_ok=True)
DB = KAYIT_DIR / "kayitlar.db"
AZAMI_BOYUT = 20 * 1024 * 1024
ALANLAR = ["id", "zaman", "kaynak", "durum", "skor", "curuk_orani", "urun_sayisi", "curuk_urun"]


def baglan():
    return closing(sqlite3.connect(DB))


with baglan() as c, c:
    c.execute("CREATE TABLE IF NOT EXISTS kayit (id INTEGER PRIMARY KEY, zaman TEXT, kaynak TEXT, durum TEXT,"
              " skor REAL, curuk_orani REAL, urun_sayisi INTEGER, curuk_urun INTEGER)")

motor = TazelikMotoru()
motor.analiz(np.full((480, 640, 3), 128, np.uint8))  # modeli isit: ilk kare beklemesin
app = FastAPI(title="Kasa Tazelik", docs_url=None, redoc_url=None, openapi_url=None)

HTTP_PORT, HTTPS_PORT = 8000, 8443
ANAHTAR = secrets.token_urlsafe(18)  # her acilista yenilenir
CEREZ = "tazelik_giris"


def bu_bilgisayar(request: Request):
    return request.client is not None and request.client.host in {"127.0.0.1", "::1"}


@app.middleware("http")
async def giris_kontrol(request: Request, call_next):
    """Agdaki diger cihazlar ancak QR'daki anahtarla girebilir."""
    if bu_bilgisayar(request) or secrets.compare_digest(request.cookies.get(CEREZ, "").encode(), ANAHTAR.encode()):
        return await call_next(request)
    if request.url.path == "/giris" and secrets.compare_digest(request.query_params.get("k", "").encode(), ANAHTAR.encode()):
        y = RedirectResponse("/", status_code=303)
        y.set_cookie(CEREZ, ANAHTAR, httponly=True, secure=True, samesite="lax", max_age=12 * 3600)
        return y
    return HTMLResponse("<meta charset=utf-8><meta name=viewport content='width=device-width'>"
                        "<p style='font:18px sans-serif;padding:24px'>Giriş için bilgisayardaki QR kodu okutun.</p>", 401)


def yerel_ip():
    """Wi-Fi/ev agi adresi; bulunamazsa None."""
    adaylar = []
    with closing(socket.socket(socket.AF_INET, socket.SOCK_DGRAM)) as s:
        try:
            s.connect(("192.0.2.1", 9))  # UDP: paket gonderilmez, yalnizca cikis arayuzu secilir
            adaylar.append(s.getsockname()[0])
        except OSError:
            pass
    adaylar += socket.gethostbyname_ex(socket.gethostname())[2]
    ozel = [a for a in adaylar if ipaddress.ip_address(a).is_private and not a.startswith(("127.", "169.254."))]
    return next((a for a in ozel if a.startswith("192.168.")), ozel[0] if ozel else None)


def sertifika_hazirla(ip):
    """Telefon kamerasi HTTPS ister: bu bilgisayara ozel, kendinden imzali sertifika."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

    klasor = ROOT / "data" / "sertifika"
    klasor.mkdir(parents=True, exist_ok=True)
    crt, key = klasor / f"{ip}.crt", klasor / f"{ip}.key"
    simdi = datetime.now(timezone.utc)
    if crt.exists() and key.exists():
        if x509.load_pem_x509_certificate(crt.read_bytes()).not_valid_after_utc > simdi + timedelta(days=2):
            return crt, key
    k = ec.generate_private_key(ec.SECP256R1())
    ad = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Kasa Tazelik")])
    c = (x509.CertificateBuilder().subject_name(ad).issuer_name(ad).public_key(k.public_key())
         .serial_number(x509.random_serial_number()).not_valid_before(simdi - timedelta(days=1))
         .not_valid_after(simdi + timedelta(days=365))
         .add_extension(x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address(ip))]), False)
         .add_extension(x509.BasicConstraints(ca=False, path_length=None), True)
         .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), False)
         .sign(k, hashes.SHA256()))
    key.write_bytes(k.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    crt.write_bytes(c.public_bytes(serialization.Encoding.PEM))
    return crt, key


@app.get("/api/telefon")
def telefon(request: Request):
    if not bu_bilgisayar(request):
        raise HTTPException(403, "QR yalnızca bilgisayarda gösterilir.")
    if not app.state.ip:
        raise HTTPException(503, "Wi-Fi bağlantısı bulunamadı. Ağa bağlanıp programı yeniden açın.")
    import segno

    url = f"https://{app.state.ip}:{HTTPS_PORT}/giris?k={ANAHTAR}"
    return {"qr": segno.make(url, error="m").svg_data_uri(scale=6, border=3), "adres": f"{app.state.ip}:{HTTPS_PORT}"}


async def goruntu_oku(request: Request):
    parcalar, toplam = [], 0
    async for p in request.stream():
        toplam += len(p)
        if toplam > AZAMI_BOYUT:
            raise HTTPException(413, "Dosya 20 MB sınırını aşıyor.")
        parcalar.append(p)
    ham = np.frombuffer(b"".join(parcalar), np.uint8)
    img = await run_in_threadpool(cv2.imdecode, ham, cv2.IMREAD_COLOR) if ham.size else None
    if img is None:
        raise HTTPException(400, "Görüntü okunamadı. JPG, PNG veya WEBP yükleyin.")
    return img


def veri_url(img):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


def adimlar(sonuc, g):
    """Goruntu isleme adimlarini derste gosterilebilecek sirayla dondurur."""
    liste = [("Orijinal", g["orijinal"])]
    if "leke" in g:
        leke = g["leke"].astype(np.uint8) * 255
        isi = cv2.GaussianBlur(leke, (0, 0), 14)
        isi = cv2.applyColorMap(isi, cv2.COLORMAP_JET)
        isi = np.where(g["urun"][..., None], cv2.addWeighted(isi, 0.6, g["duzeltilmis"], 0.4, 0), 24).astype(np.uint8)
        liste += [
            ("Işık düzeltme", g["duzeltilmis"]),
            ("Meyve maskesi", np.where(g["urun"][..., None], g["duzeltilmis"], 24).astype(np.uint8)),
            ("Çürük maskesi", cv2.cvtColor(leke, cv2.COLOR_GRAY2BGR)),
            ("Isı haritası", isi),
            ("Sonuç", isaretle(g["orijinal"], sonuc, g["leke"])),
        ]
    return [{"ad": ad, "resim": veri_url(img)} for ad, img in liste]


@app.get("/api/durum")
def durum():
    return {"model": motor.siniflandirici is not None}


@app.post("/api/canli")
async def canli(request: Request, tek: bool = False):
    return await run_in_threadpool(motor.analiz, await goruntu_oku(request), False, tek)


def _ayrintili(img, tek):
    sonuc, g = motor.analiz(img, True, tek)
    sonuc["adimlar"] = adimlar(sonuc, g)
    return sonuc


@app.post("/api/foto")
async def foto(request: Request, tek: bool = False):
    return await run_in_threadpool(_ayrintili, await goruntu_oku(request), tek)


def _kaydet(img, kaynak, tek):
    s, g = motor.analiz(img, True, tek)
    if s["durum"] == "URUN_YOK":
        raise HTTPException(422, "Görüntüde ürün bulunamadı, kaydedilmedi.")
    with baglan() as c, c:
        kid = c.execute(
            "INSERT INTO kayit (zaman, kaynak, durum, skor, curuk_orani, urun_sayisi, curuk_urun) VALUES (?,?,?,?,?,?,?)",
            (datetime.now().isoformat(timespec="seconds"), kaynak, s["durum"], s["skor"], s["curuk_orani"],
             len(s["urunler"]), s["sayim"]["CURUK"])).lastrowid
    ok, buf = cv2.imencode(".jpg", isaretle(g["orijinal"], s, g["leke"]))
    (KAYIT_DIR / f"{kid}.jpg").write_bytes(buf.tobytes())
    return {"id": kid, "durum": s["durum"]}


@app.post("/api/kayit")
async def kaydet(request: Request, kaynak: str = "foto", tek: bool = False):
    if kaynak not in {"foto", "canli"}:
        raise HTTPException(400, "Geçersiz kaynak.")
    return await run_in_threadpool(_kaydet, await goruntu_oku(request), kaynak, tek)


def kayitlari_oku():
    with baglan() as c:
        return [dict(zip(ALANLAR, r)) for r in c.execute(f"SELECT {','.join(ALANLAR)} FROM kayit ORDER BY id DESC")]


@app.get("/api/kayit")
def gecmis():
    return kayitlari_oku()


@app.get("/api/kayit/{kid}/resim")
def kayit_resmi(kid: int):
    yol = KAYIT_DIR / f"{kid}.jpg"
    if not yol.exists():
        raise HTTPException(404, "Kayıt bulunamadı.")
    return Response(yol.read_bytes(), media_type="image/jpeg")


@app.delete("/api/kayit/{kid}")
def sil(kid: int):
    with baglan() as c, c:
        if not c.execute("DELETE FROM kayit WHERE id=?", (kid,)).rowcount:
            raise HTTPException(404, "Kayıt bulunamadı.")
    (KAYIT_DIR / f"{kid}.jpg").unlink(missing_ok=True)
    return {"silindi": kid}


@app.get("/api/rapor.csv")
def rapor():
    f = io.StringIO()
    w = csv.DictWriter(f, ALANLAR)
    w.writeheader()
    w.writerows(kayitlari_oku())
    return Response("\ufeff" + f.getvalue(), media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": "attachment; filename=tazelik-raporu.csv"})


app.mount("/ornekler", StaticFiles(directory=ROOT / "data" / "ornekler"))
app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True))


async def calistir(ac):
    import uvicorn

    ip = app.state.ip = yerel_ip()
    ayar = {"log_level": "warning", "proxy_headers": False}
    sunucular = [uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=HTTP_PORT, **ayar))]
    if ip:
        crt, key = sertifika_hazirla(ip)
        sunucular.append(uvicorn.Server(uvicorn.Config(app, host=ip, port=HTTPS_PORT, ssl_certfile=str(crt), ssl_keyfile=str(key), **ayar)))
    print(f"\n  Bilgisayar: http://localhost:{HTTP_PORT}")
    print(f"  Telefon:    sitedeki 'Telefonla bağlan' QR kodunu okutun ({ip}:{HTTPS_PORT})" if ip else "  Telefon:    Wi-Fi bulunamadı, telefon bağlantısı kapalı")
    print("  Kapatmak için bu pencereyi kapatın.\n", flush=True)
    isler = [asyncio.create_task(s.serve()) for s in sunucular]
    if ac:
        while not sunucular[0].started and not isler[0].done():
            await asyncio.sleep(0.1)
        webbrowser.open(f"http://localhost:{HTTP_PORT}/#telefon")
    # Biri kapaninca digerini de kapat (Ctrl+C).
    await asyncio.wait(isler, return_when=asyncio.FIRST_COMPLETED)
    for s in sunucular:
        s.should_exit = True
    await asyncio.gather(*isler, return_exceptions=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    asyncio.run(calistir("--ac" in sys.argv))
