# Kasa Tazelik ve Israf Azaltma Analiz Sistemi

Dijital Goruntu Cozumleme dersi kapsaminda gelistirilen bu proje; manav, market ve hal kasalarindaki meyve-sebzelerin yuzey bozulmalarini, renk sapmalarini ve doku degisimlerini erken asamada tespit ederek gida israfini azaltmayi amaclar.

![Web sitesinde curuk elma kasasi analizi](docs/site.jpg)

## Ornek Sonuclar
8 ornek kasa, web sitesindeki analiz motorunun ciktisi (kirmizi alan: curuk/kuf):

![8 kasanin analiz sonucu](docs/kasalar.png)

Goruntu isleme adimlari:

![Orijinal, isik duzeltme, meyve maskesi, curuk maskesi, sonuc](docs/adimlar.png)

## Kullanilan Yontemler ve Mimari
1. **On Isleme ve Aydinlatma Dengeleme:** RGB -> Lab / HSV renk uzayi donusumleri ve Lab uzayinin parlaklik (L) kanalina uygulanan CLAHE algoritmasi ile ortam isigi farkliliklarinin normalize edilmesi.
2. **Segmentasyon ve Klasik Kusur Analizi:** Doygunluk (S) kanali uzerinde Otsu esikleme, morfolojik acma/kapama (Open/Close), Black-Hat morfolojik filtresi ve GLCM doku metrikleri (kontrast ve homojenlik).
3. **Hibrit Yapay Zeka Degerlendirmesi:** YOLOv8 nesne tespiti ile goruntudeki urunlerin saptanmasi ve klasik renk/doku metrikleriyle birlestirilerek 0-100 Hibrit Tazelik Skoru uretilmesi.
4. **Karar Destek ve Sunum Arayuzu:** ipywidgets tabanli etkilesimli kasa inceleme paneli (TAZE, ERKEN RISKLI, BOZULMAYA YAKIN).

## Kurulum ve Calistirma
- pip install -r requirements.txt
- jupyter notebook notebooks/01_goruntu_isleme_ve_kusur.ipynb

## Web Sitesi ve Canli Tarama
- Baslatma: `python web/sunucu.py --ac` (veya masaustundeki `Kasa Tazelik.bat`)
- Bilgisayar: http://localhost:8000
- Telefon: ayni Wi-Fi'da sitedeki "Telefonla baglan" QR kodu okutulur. Kamera HTTPS istedigi icin sertifika bu bilgisayarda uretilir; tarayici bir kez uyari gosterir.
- `src/tazelik_motoru.py`: YOLOv8 ile urun konumu -> isik duzeltme -> GrabCut ile meyve maskesi -> Lab uzayinda curuk/kuf -> meyve basina oran.

## Testler
- `python testler/isik_dayaniklilik.py`: 8 kasa, 7 isik/kadraj kosulu
- `python testler/tek_portakal.py`: tek portakal, 13 zemin rengi (yapay birlestirme)
- `python testler/kucuk_leke.py`: kucuk kabuk lekesi, 9 cekim kosulu (yerel kayitlari kullanir)

Isik kurallari bu 8 fotografa bakilarak gelistirildi; bu testler genel dogruluk olcumu degildir.

## Egitilmis Model
- MobileNetV3-Small; 3.200 fotografin %70'i egitim, %10'u dogrulama, %20'si test (cekim sirasina gore bloklar halinde).
- Yalniz model, gorulmemis 640 fotograf: %95 dogruluk (`models/olcum.json`).
- Sira: `egitim/veri_hazirla.py 0..3` -> `egitim/egit.py` -> `egitim/test_kumesi_cikar.py 0..3` -> `egitim/sistem_olc.py test 0 1` -> `egitim/ozetle.py test`
- Tum sistem ayni 640 fotografta: 320 curukten 268'i CURUK, 9'u TAZE; 320 tazeden 191'i TAZE, 60'i RISKLI, 45'i CURUK; kalani bulunamadi/emin degil.
- Zayif: nar, uzum, cilek ve cok benekli muz. Armut ve sebze egitim verisinde yok.
- Veri: Sultana, Jahan, Uddin (2022), "Fresh and Rotten Fruits Dataset for Machine-Based Evaluation of Fruit Quality", Mendeley Data V1, doi:10.17632/bdd69gyhv8.1, CC BY 4.0 (Hugging Face: Project-AgML kopyasi; kucultulup kirpildi).
