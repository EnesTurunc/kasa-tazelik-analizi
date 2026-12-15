# Kasa Tazelik ve Israf Azaltma Analiz Sistemi

Dijital Goruntu Cozumleme dersi kapsaminda gelistirilen bu proje; manav, market ve hal kasalarindaki meyve-sebzelerin yuzey bozulmalarini, renk sapmalarini ve doku degisimlerini erken asamada tespit ederek gida israfini azaltmayi amaclar.

## Kullanilan Yontemler ve Mimari
1. **On Isleme ve Aydinlatma Dengeleme:** RGB -> Lab / HSV renk uzayi donusumleri ve Lab uzayinin parlaklik (L) kanalina uygulanan CLAHE algoritmasi ile ortam isigi farkliliklarinin normalize edilmesi.
2. **Segmentasyon ve Klasik Kusur Analizi:** Doygunluk (S) kanali uzerinde Otsu esikleme, morfolojik acma/kapama (Open/Close), Black-Hat morfolojik filtresi ve GLCM doku metrikleri (kontrast ve homojenlik).
3. **Hibrit Yapay Zeka Degerlendirmesi:** YOLOv8 nesne tespiti ile goruntudeki urunlerin saptanmasi ve klasik renk/doku metrikleriyle birlestirilerek 0-100 Hibrit Tazelik Skoru uretilmesi.
4. **Karar Destek ve Sunum Arayuzu:** ipywidgets tabanli etkilesimli kasa inceleme paneli (TAZE, ERKEN RISKLI, BOZULMAYA YAKIN).

## Kurulum ve Calistirma
- pip install -r requirements.txt
- jupyter notebook notebooks/01_goruntu_isleme_ve_kusur.ipynb
