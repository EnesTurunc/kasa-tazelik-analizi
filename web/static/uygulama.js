const $ = (id) => document.getElementById(id);
const AD = { TAZE: "Taze", RISKLI: "Riskli", CURUK: "Çürük", EMIN_DEGIL: "Emin değilim", URUN_YOK: "Ürün bulunamadı" };
const ACIKLAMA = {
  TAZE: "Görünen yüzeyde belirgin çürük yok.",
  RISKLI: "Bozulma başlamış olabilir. Ürünleri elle kontrol edin.",
  CURUK: "Belirgin çürük veya küf var. Çürük ürünleri ayırın.",
  EMIN_DEGIL: "Kesin karar için yaklaşın veya ışığı düzeltin.",
  URUN_YOK: "Meyveyi kadraja alın. Tek meyve için Tek ürün seçeneğini açıp daireye yerleştirin.",
};
const UYARI = {
  "Ortam cok karanlik, isigi artirin.": "Ortam çok karanlık, ışığı artırın.",
  "Goruntu fazla parlak, isigi azaltin.": "Görüntü fazla parlak, ışığı azaltın.",
  "Goruntu bulanik, kamerayi sabit tutun.": "Görüntü bulanık, kamerayı sabit tutun.",
};
const RENK = { TAZE: "#3fbf60", RISKLI: "#f0a01e", CURUK: "#e5392f" };
const yuzde = (v) => "%" + v.toLocaleString("tr-TR", { maximumFractionDigits: 1 });

function bildir(metin) {
  const b = $("bildirim");
  b.textContent = metin; b.hidden = false;
  clearTimeout(bildir.t); bildir.t = setTimeout(() => (b.hidden = true), 4000);
}

async function istek(url, secenek) {
  let y;
  try { y = await fetch(url, secenek); } catch { throw new Error("Sunucuya ulaşılamıyor. Programın açık olduğunu kontrol edin."); }
  if (!y.ok) throw new Error((await y.json().catch(() => ({}))).detail || "Beklenmeyen bir hata oluştu.");
  return y.json();
}

function el(etiket, metin, sinif) {
  const e = document.createElement(etiket);
  if (metin != null) e.textContent = metin;
  if (sinif) e.className = sinif;
  return e;
}

function sonucGoster(kutu, s) {
  kutu.replaceChildren();
  if (!s) { kutu.append(el("div", "Sonuç bekleniyor", "karar URUN_YOK"), el("p", "Tarama başlayınca karar burada görünür.", "aciklama")); return; }
  kutu.append(el("div", AD[s.durum], "karar " + s.durum), el("p", s.durum === "RISKLI" && s.urunler.length === 1 && s.urunler[0].kucuk_leke ? "Küçük bir leke bulundu. Lekeli yeri elle kontrol edin." : ACIKLAMA[s.durum], "aciklama"));
  if (s.skor != null) {
    const o = el("div", null, "olcek " + s.durum), i = el("i");
    i.style.width = s.skor + "%"; o.append(i); kutu.append(o);
    const dl = el("dl"), say = s.sayim;
    for (const [a, b] of [["Tazelik skoru", s.skor.toLocaleString("tr-TR") + " / 100"], ["Çürük alan", yuzde(s.curuk_orani)],
      ["Taze ürün", say.TAZE], ["Riskli ürün", say.RISKLI], ["Çürük ürün", say.CURUK], ["İşlem süresi", Math.round(s.sure_ms) + " ms"]])
      dl.append(el("dt", a), el("dd", b));
    if (s.urunler.length === 1 && s.urunler[0].model_olasilik != null)
      dl.append(el("dt", "Modelin çürük olasılığı"), el("dd", yuzde(Math.round(s.urunler[0].model_olasilik * 100))));
    kutu.append(dl);
  }
  for (const u of s.uyarilar) kutu.append(el("p", UYARI[u] || u, "uyari"));
}

/* --- Canlı tarama --- */
let akis = null, gecmisKare = [], sonKare = null;
const video = $("video"), katman = $("katman"), tuval = document.createElement("canvas");

// Tek karelik hatalar sonucu değiştirmesin: son 1,5 saniyenin çoğunluğu ve ortancası.
// Süreye bağlı olduğu için yavaş bilgisayarda eski kasanın kararı ekranda kalmaz.
function yumusat(s) {
  const an = performance.now(), onceki = gecmisKare.at(-1);
  // Üst üste iki kare eskisinden çok farklıysa kasa değişmiştir: geçmişi unut.
  if (onceki?.farkli && Math.abs((s.curuk_orani ?? 0) - (onceki.s.curuk_orani ?? 0)) < 12) gecmisKare = [{ ...onceki, farkli: false }];
  const eski = gecmisKare.at(-1)?.s;
  gecmisKare.push({ an, s, farkli: !!eski && Math.abs((s.curuk_orani ?? 0) - (eski.curuk_orani ?? 0)) >= 12 });
  gecmisKare = gecmisKare.filter((k) => an - k.an < 1500).slice(-7);
  const kareler = gecmisKare.map((k) => k.s), oy = {};
  for (const k of kareler) oy[k.durum] = (oy[k.durum] || 0) + 1;
  const [durum, n] = Object.entries(oy).sort((a, b) => b[1] - a[1])[0];
  const karar = kareler.length <= 2 ? s.durum : n / kareler.length > 0.5 ? durum : "EMIN_DEGIL";
  const dolu = kareler.filter((k) => k.skor != null);
  if (karar === "URUN_YOK" || !dolu.length) return { ...s, durum: "URUN_YOK", skor: null };
  // Skor, alan ve sayılar aynı kareden gelsin diye ortanca kare bütün olarak alınır.
  const uygun = dolu.filter((k) => k.durum === karar);
  const sirali = (uygun.length ? uygun : dolu).sort((a, b) => a.curuk_orani - b.curuk_orani);
  const orta = sirali[sirali.length >> 1];
  return { ...s, durum: karar, skor: orta.skor, curuk_orani: orta.curuk_orani, sayim: orta.sayim };
}

function katmanCiz(s) {
  katman.width = s.genislik; katman.height = s.yukseklik;
  const c = katman.getContext("2d");
  c.fillStyle = "rgba(229,57,47,.45)"; c.strokeStyle = "#e5392f"; c.lineWidth = 1;
  for (const p of s.lekeler) { c.beginPath(); p.forEach(([x, y], i) => (i ? c.lineTo(x, y) : c.moveTo(x, y))); c.closePath(); c.fill(); c.stroke(); }
  if ($("tekUrun").checked) {
    c.setLineDash([8, 6]); c.strokeStyle = "#fff"; c.lineWidth = 2; c.beginPath();
    c.arc(s.genislik / 2, s.yukseklik / 2, Math.min(s.genislik, s.yukseklik) * 0.33, 0, Math.PI * 2); c.stroke(); c.setLineDash([]);
  }
  c.lineWidth = 2; c.font = "600 12px Segoe UI, sans-serif";
  for (const u of s.urunler) {
    const [x1, y1, x2, y2] = u.kutu, t = yuzde(Math.round(u.curuk_orani));
    c.strokeStyle = RENK[u.durum]; c.strokeRect(x1, y1, x2 - x1, y2 - y1);
    c.fillStyle = "rgba(0,0,0,.65)"; c.fillRect(x1, y1, c.measureText(t).width + 8, 17);
    c.fillStyle = "#fff"; c.fillText(t, x1 + 4, y1 + 13);
  }
}

function kareAl() {
  const o = Math.min(1, 960 / Math.max(video.videoWidth, video.videoHeight));
  tuval.width = Math.round(video.videoWidth * o); tuval.height = Math.round(video.videoHeight * o);
  tuval.getContext("2d").drawImage(video, 0, 0, tuval.width, tuval.height);
  return new Promise((r) => tuval.toBlob(r, "image/jpeg", 0.88));
}

async function dongu(benim) {
  while (akis === benim) {
    try {
      if (document.hidden || $("canli").hidden || !video.videoWidth) { await new Promise((r) => setTimeout(r, 250)); continue; }
      const kare = await kareAl();
      const s = await istek("/api/canli?tek=" + $("tekUrun").checked, { method: "POST", body: kare });
      if (akis !== benim) return;
      sonKare = kare; katmanCiz(s); sonucGoster($("canliSonuc"), yumusat(s));
      $("canliKaydet").disabled = s.durum === "URUN_YOK";
    } catch (e) { bildir(e.message); await new Promise((r) => setTimeout(r, 2000)); }
  }
}

function kameraKapat() {
  akis?.getTracks().forEach((t) => t.stop());
  akis = null; video.srcObject = null; gecmisKare = [];
  katman.getContext("2d").clearRect(0, 0, katman.width, katman.height);
  $("kameraBos").hidden = false; $("kameraDugme").textContent = "Kamerayı aç"; $("canliKaydet").disabled = true;
}

async function kameraAc(id) {
  kameraKapat();
  if (!navigator.mediaDevices) return bildir("Kamera yalnızca localhost veya HTTPS adresinde çalışır.");
  try {
    const yeni = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, ...(id ? { deviceId: { exact: id } } : { facingMode: { ideal: "environment" } }) }, audio: false });
    akis = yeni; video.srcObject = yeni; await video.play();
    $("kameraBos").hidden = true; $("kameraDugme").textContent = "Kamerayı kapat";
    const liste = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput");
    const secili = yeni.getVideoTracks()[0].getSettings().deviceId;
    $("kameraSec").replaceChildren(...liste.map((d, i) => { const o = el("option", d.label || "Kamera " + (i + 1)); o.value = d.deviceId; o.selected = d.deviceId === secili; return o; }));
    $("kameraSec").hidden = liste.length < 2;
    dongu(yeni);
  } catch (e) {
    kameraKapat();
    bildir({ NotAllowedError: "Kamera izni verilmedi. Tarayıcının adres çubuğundan izin verin.", NotFoundError: "Bağlı kamera bulunamadı.",
      NotReadableError: "Kamerayı başka bir program kullanıyor." }[e.name] || "Kamera açılamadı: " + e.message);
  }
}
$("kameraDugme").onclick = () => (akis ? kameraKapat() : kameraAc());
$("kameraSec").onchange = (e) => kameraAc(e.target.value);

/* --- Fotoğraf --- */
let foto = null, sira = 0;
async function fotoAnaliz(blob) {
  const benim = ++sira;
  $("fotoKaydet").disabled = true; $("fotoBos").hidden = false; $("fotoBos").textContent = "Analiz ediliyor…"; $("fotoResim").hidden = true;
  foto = blob;
  try {
    const s = await istek("/api/foto?tek=" + $("tekFoto").checked, { method: "POST", body: blob });
    if (benim !== sira) return;
    $("fotoResim").src = s.adimlar.at(-1).resim; $("fotoResim").hidden = false; $("fotoBos").hidden = true;
    sonucGoster($("fotoSonuc"), s);
    $("adimBaslik").hidden = false;
    $("adimlar").replaceChildren(...s.adimlar.map((a, i) => {
      const f = el("figure"), r = el("img"); r.src = a.resim; r.alt = a.ad; f.append(r, el("figcaption", `${i + 1}. ${a.ad}`)); return f; }));
    $("fotoKaydet").disabled = s.durum === "URUN_YOK";
  } catch (e) { if (benim === sira) { $("fotoBos").textContent = e.message; } }
}
$("dosya").onchange = (e) => { if (e.target.files[0]) fotoAnaliz(e.target.files[0]); e.target.value = ""; };
for (const t of ["dragover", "dragleave", "drop"]) $("birak").addEventListener(t, (e) => {
  e.preventDefault(); $("birak").classList.toggle("uzerinde", t === "dragover");
  if (t === "drop" && e.dataTransfer.files[0]) fotoAnaliz(e.dataTransfer.files[0]);
});
for (let n = 1; n <= 8; n++) {
  const b = el("button"), r = el("img"); r.src = `/ornekler/kasa${n}.jpeg`; r.alt = `Kasa ${n}`; r.loading = "lazy"; b.append(r);
  b.onclick = async () => fotoAnaliz(await (await fetch(r.src)).blob());
  $("ornekler").append(b);
}

/* --- Kayıtlar --- */
async function kaydet(blob, kaynak) {
  try { await istek("/api/kayit?kaynak=" + kaynak, { method: "POST", body: blob }); bildir("Kaydedildi."); } catch (e) { bildir(e.message); }
}
$("canliKaydet").onclick = () => sonKare && kaydet(sonKare, "canli&tek=" + $("tekUrun").checked);
$("tekUrun").onchange = () => (gecmisKare = []);
$("fotoKaydet").onclick = () => foto && kaydet(foto, "foto&tek=" + $("tekFoto").checked);
$("tekFoto").onchange = () => foto && fotoAnaliz(foto);

async function gecmisYukle() {
  try {
    const liste = await istek("/api/kayit");
    $("kayitYok").hidden = liste.length > 0;
    $("satirlar").replaceChildren(...liste.map((k) => {
      const tr = el("tr"), r = el("img"), td = el("td"), sil = el("button", "Sil"), son = el("td");
      r.src = `/api/kayit/${k.id}/resim`; r.alt = `Kayıt ${k.id}`; td.append(r);
      sil.onclick = async () => { if (!confirm("Bu kayıt kalıcı olarak silinsin mi?")) return;
        try { await istek("/api/kayit/" + k.id, { method: "DELETE" }); gecmisYukle(); } catch (e) { bildir(e.message); } };
      son.append(sil);
      tr.append(td, el("td", new Date(k.zaman).toLocaleString("tr-TR")), el("td", k.kaynak === "canli" ? "Canlı" : "Fotoğraf"),
        el("td", AD[k.durum], k.durum), el("td", k.skor.toLocaleString("tr-TR")), el("td", yuzde(k.curuk_orani)), el("td", `${k.curuk_urun} / ${k.urun_sayisi}`), son);
      return tr;
    }));
  } catch (e) { bildir(e.message); }
}

/* --- Telefon bağlantısı (yalnızca bilgisayarda) --- */
async function telefonGoster() {
  try {
    const t = await istek("/api/telefon");
    $("qr").src = t.qr; $("qrAdres").textContent = t.adres;
    if (!$("telefonPencere").open) $("telefonPencere").showModal();
  } catch (e) { bildir(e.message); }
}
$("telefonDugme").onclick = telefonGoster;
if (location.hostname === "localhost" || location.hostname === "127.0.0.1") {
  $("telefonDugme").hidden = false;
  if (location.hash === "#telefon") telefonGoster();
}

const sekmeler = [...document.querySelectorAll("[data-sekme]")];
for (const b of sekmeler) b.onclick = () => {
  for (const d of sekmeler) { d.setAttribute("aria-selected", d === b); $(d.dataset.sekme).hidden = d !== b; }
  if (b.dataset.sekme === "gecmis") gecmisYukle();
};
sonucGoster($("canliSonuc")); sonucGoster($("fotoSonuc"));
