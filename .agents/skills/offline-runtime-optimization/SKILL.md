---
name: offline-runtime-optimization
description: S08 — Çevrimdışı çalışma garantisi, yerel donanım/CUDA/VRAM izleme, önbellekleme, yerel stdio MCP sunucusu ve Windows/RTX 4070 çalışma zamanı optimizasyonu (F34, F45).
---

# S08 — offline-runtime-optimization

## Amaç

AnlamAtlası'nın Windows 10/11 üzerinde tamamen yerel ve çevrimdışı çalışmasını, gerçek donanım telemetrisini (`CPU`, `RAM`, `Process RSS`, `RTX 4070 CUDA/VRAM`) doğru ölçmesini, yerel stdio MCP sunucusunu (`F34`) güvenli çalıştırmasını ve büyük veri setlerinde bellek/zaman performansını optimize etmesini sağlamak.

## Tetiklenme Koşulları

- `F34` (Yerel MCP entegrasyonu) veya `F45` (Donanım ve performans izleme) üzerinde çalışılırken.
- `anlamatlasi/performance.py`, `anlamatlasi/performance_ui.py`, `anlamatlasi/mcp_server.py`, `anlamatlasi/mcp_client.py` veya `anlamatlasi/config.py` düzenlenirken.
- Çevrimdışı çalışma denetimi, Python/PyTorch/CUDA uyumluluk kontrolü veya darboğaz analizi yapılırken.

## İlgili Kaynak Dosyaları

- `anlamatlasi/config.py` — `Config(offline=True)` zorunluluğu.
- `anlamatlasi/performance.py` — `record()`, `history()`, `clear_history()`, `timed()`, `hardware_snapshot()` (`psutil` + `torch.cuda`).
- `anlamatlasi/performance_ui.py` — `render_performance()` (gerçek zamanlı donanım ve işlem geçmişi ekranı).
- `anlamatlasi/mcp_server.py` ve `anlamatlasi/mcp_client.py` — `FastMCP("AnlamAtlasi")` (`transport="stdio"`, `compare_vectors`, `vector_statistics`).
- `anlamatlasi/embedding.py` — Atomik `.npy` disk önbelleği (`tempfile` + `os.replace`), `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`.
- `requirements-ui.txt`, `requirements-projection.txt`, `requirements-model.txt`, `requirements-mcp.txt`.
- `tests/test_performance.py`, `tests/test_performance_ui.py`, `tests/test_advanced.py`.

## Uygulanacak Yöntemler

1. **Gerçek donanım telemetrisi:** `hardware_snapshot()` yalnızca sistemden gerçek ölçülen değerleri döndürmelidir; hedef bilgisayar özelliklerini (i7 / 32 GB / RTX 4070 8 GB) sabit metin veya sahte ölçüm olarak asla gösterme.
2. **Önbellekleme ve kaynak temizliği:** Embedding `.npy` önbelleğini SHA-256 anahtarıyla (model parmak izi + cihaz + dtype + sürüm + metinler) tut; her ağır GPU işlemi sonrası `torch.cuda.empty_cache()` ile VRAM'i serbest bırak.
3. **Yerel MCP güvenliği (F34):** `mcp_server.py` yalnızca `stdio` transport kullanmalı; ağ portu açmamalı, keyfi dosya sistemi erişimi sunmamalı ve tüm vektör girdilerini 2048 boyut/norm sözleşmesiyle doğrulamalıdır.
4. **Sıfır harici ağ trafiği:** Streamlit, Plotly (`include_plotlyjs` yerel), HTML dışa aktarma (`persistence.chart_html`) ve özel bileşenlerde internet bağlantısı gerektiren CDN veya telemetri çağrısı bırakma.
5. **İzole ortam:** Windows üzerinde `.venv` sanal ortamını (tercihen Python 3.12) kullan; PyTorch/CUDA, Streamlit, UMAP ve MCP sürüm uyumluluğunu doğrula.

## Yasaklar

- Hedef donanım bilgilerini ölçülmüş gerçek değerler gibi göstermek.
- Harici API, bulut telemetrisi veya ağ dinleyen (HTTP/0.0.0.0) MCP sunucusu açmak.
- Kullanıcı verilerini makine dışına göndermek.

## Kabul Kriterleri

- `Config(offline=False)` çağrısı `ValueError` fırlatır.
- `hardware_snapshot()` gerçek CPU, RAM, RSS ve CUDA durumunu hatasız döndürür.
- Yerel MCP `stdio` bağlantısı (`mcp_client.py` ↔ `mcp_server.py`) testlerden geçer.
- `tests/test_performance.py` ve `tests/test_performance_ui.py` tamamen geçer.

## Doğrulama Komutları

```powershell
.venv\Scripts\python.exe -m unittest tests.test_performance tests.test_performance_ui -v
.venv\Scripts\python.exe -c "from anlamatlasi.performance import hardware_snapshot; import json; print(json.dumps(hardware_snapshot(), indent=2, ensure_ascii=False))"
```
