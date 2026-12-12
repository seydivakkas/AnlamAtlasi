---
name: webgpu-wgsl-engineering
description: S04 — AnlamAtlası WebGPU ve WGSL çizim motoru mühendisliği (F31, F32). GPU buffer yönetimi, WBOIT, pan/zoom, picking, kutu/lasso seçim, FPS ve Plotly/WebGL geri dönüş garantisi.
---

# S04 — webgpu-wgsl-engineering

## Amaç

`anlamatlasi/frontend/webgpu.html` ve `anlamatlasi/advanced_ui.py` üzerindeki WebGPU/WGSL çizim motorunu yalnızca statik önizleme olmaktan çıkarıp yüksek nokta sayısında akıcı, tam etkileşimli ve kaynak sızıntısız bir bilimsel scatter/atlas motoruna dönüştürmek.

## Tetiklenme Koşulları

- `F31` (WebGPU çizim motoru) veya `F32` (Order-Independent Transparency — WBOIT) üzerinde değişiklik yapılırken.
- `anlamatlasi/frontend/webgpu.html`, `anlamatlasi/advanced.py` veya `anlamatlasi/advanced_ui.py` düzenlenirken.
- WebGPU cihaz kaybı (`device.lost`), bellek/VRAM yaşam döngüsü veya WebGL/Plotly geri dönüş davranışı incelenirken.

## İlgili Kaynak Dosyaları

- `anlamatlasi/frontend/webgpu.html` — Mevcut WGSL `vs`, `ordinary`, `weighted` (WBOIT) ve `composite` shader'ları, `accum`/`reveal` (`rgba16float`) render hedefleri ve `pagehide` temizliği.
- `anlamatlasi/advanced.py` — `gpu_payload()` (koordinat normalizasyonu, nokta boyutu, opaklık, RGB renk paketi).
- `anlamatlasi/advanced_ui.py` — `render_gpu()` (`streamlit.components.v1.html` ile payload enjeksiyonu).
- `anlamatlasi/atlas_ui.py` — `Çizim motoru` seçicisi (`Plotly / WebGL` vs `WebGPU / WGSL`).
- `tests/test_advanced.py` ve `tests/test_advanced_ui.py`.

## Uygulanacak Yöntemler

1. **WGSL & Pipeline güvenliği:** Tüm GPU kaynakları (`GPUBuffer`, `GPUTexture`, `GPUDevice`) boyut değişiminde ve `pagehide`/unmount anında `.destroy()` ile serbest bırakılmalı; `uncapturederror` ve `device.lost` dinleyicileri Türkçe durum bildirimi vermelidir.
2. **WBOIT doğruluğu (F32):** Çizim sırası ters çevrildiğinde (`reverse`) WBOIT sonucu sıra-bağımsız kalmalı; `accum` (additive blend) ve `reveal` (`zero` / `one-minus-src`) kanalları sıfıra bölünme korumasıyla (`max(v.a, 1e-5)`) birleştirilmelidir.
3. **Tam etkileşim hedefi (D04):**
   - Kamera uniform buffer (`scale`, `offset`, `viewport`) ile akıcı pan ve imleç-merkezli zoom.
   - Uzamsal indeks (grid/quadtree) veya GPU ID picking pass ile hover tooltip, tekil tıklama, dikdörtgen (box) ve serbest (lasso) seçim.
   - Kategori renkleri, nokta boyutu (`visual.size`), opaklık (`visual.opacity`) ve gerçek ölçülmüş FPS göstergesi.
   - Seçilen `row_id` listesinin Streamlit/React köprüsüne aktarılması.
4. **Güvenli geri dönüş:** `navigator.gpu` veya `requestAdapter()` yoksa uygulama çökmemeli; kullanıcıya açık Türkçe mesajla `Plotly / WebGL` motoruna geçiş sunulmalıdır.

## Yasaklar

- Sahte FPS veya sabit performans değeri göstermek.
- Harici CDN'den WebGPU kütüphanesi/shader indirmek.
- `Plotly / WebGL` alternatif çizim motorunu kaldırmak veya bozmak.
- GPU buffer/texture sızıntısına yol açan yeniden oluşturma döngüleri bırakmak.

## Kabul Kriterleri

- WebGPU destekleyen Microsoft Edge üzerinde WBOIT açıkken çizim sırası ters çevrildiğinde görsel tutarlılık korunur.
- WebGPU olmayan ortamda net Türkçe hata/geri dönüş mesajı görünür ve `Plotly / WebGL` sorunsuz çalışır.
- `tests/test_advanced.py` ve `tests/test_advanced_ui.py` geçer; tarayıcı konsolunda yakalanmamış WebGPU/JS hatası oluşmaz.

## Doğrulama Komutları

```powershell
.venv\Scripts\python.exe -m unittest tests.test_advanced tests.test_advanced_ui -v
```
