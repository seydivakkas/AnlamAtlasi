# AGENTS.md — AnlamAtlası Agent Skills ve Geliştirme Kuralları

Bu belge, AnlamAtlası deposunda çalışan kodlama ajanlarının (Antigravity, Claude Code, Codex vb.) proje bazlı skill altyapısını nasıl seçip kullanacağını ve değişmez proje kurallarını tanımlar.

## 1. Skill Formatı ve Kurulum Dizini

- **Dizin:** `.agents/skills/<skill-adı>/SKILL.md`
- **Format:** YAML frontmatter (`name`, `description`) + yapılandırılmış Markdown gövdesi.
- **Toplam kurulu skill:** 10 AnlamAtlası özel skill'i (`S01–S10`) + 10 denetlenmiş açık kaynak skill.

## 2. Seçici Skill Yükleme Kuralı (Zorunlu)

**Bütün skill'leri her görevde yükleme.** Her görevde yalnızca görevle doğrudan ilişkili **en fazla 2–4 skill** etkinleştir.

### Görev Türüne Göre Skill Seçim Matrisi

| Görev Türü | Öncelikli Özel Skill'ler | Destekleyici Üçüncü Taraf Skill'ler |
|---|---|---|
| Çoklu modül planlama, kapsam, PR veya faz yönetimi | `anlamatlasi-orchestrator` (S01) | `verification-before-completion` |
| Apple Embedding Atlas eşdeğerliği (`F22`, `F23`, `F25`, `F31`, `F46`) | `embedding-atlas-parity` (S02), `linked-dashboard-engineering` (S05) | `test-driven-development` |
| Profesyonel bilimsel arayüz tasarımı ve görsel iyileştirme | `scientific-dashboard-design` (S03), `ui-placement-review` (S10) | `ui-ux-pro-max`, `frontend-design`, `web-design-guidelines` |
| WebGPU / WGSL shader, WBOIT, GPU picking ve FPS (`F31`, `F32`) | `webgpu-wgsl-engineering` (S04) | `systematic-debugging` |
| Bağlantılı grafikler, AND/OR çapraz filtreleme, dinamik dashboard (`F22–F25`, `F46`) | `linked-dashboard-engineering` (S05) | `test-driven-development` |
| Bilge-embedding-1B çıkarım, benzerlik, Türkçe dil deneyleri (`F08–F10`, `F35–F44`) | `bilge-embedding-engineering` (S06) | `test-driven-development` |
| Streamlit durum köprüsü veya özel React/TS bileşeni | `streamlit-react-integration` (S07) | `vercel-react-best-practices` |
| Çevrimdışı çalışma, donanım/CUDA telemetrisi, yerel MCP (`F34`, `F45`) | `offline-runtime-optimization` (S08) | `mcp-builder` |
| 46 özellik × 9 kapı (414 kabul noktası) denetimi ve test paketi | `feature-acceptance-audit` (S09) | `verification-before-completion` |
| Gerçek tarayıcı (Playwright / Edge) arayüz yerleşim ve akış incelemesi | `ui-placement-review` (S10) | `playwright`, `webapp-testing` |
| Hata ayıklama ve kök neden analizi | İlgili alan skill'i (`S02–S08`) | `systematic-debugging` |

## 3. Özel Skill Kataloğu (S01–S10)

| Kod | Skill Adı | Dosya |
|---|---|---|
| S01 | `anlamatlasi-orchestrator` | `.agents/skills/anlamatlasi-orchestrator/SKILL.md` |
| S02 | `embedding-atlas-parity` | `.agents/skills/embedding-atlas-parity/SKILL.md` |
| S03 | `scientific-dashboard-design` | `.agents/skills/scientific-dashboard-design/SKILL.md` |
| S04 | `webgpu-wgsl-engineering` | `.agents/skills/webgpu-wgsl-engineering/SKILL.md` |
| S05 | `linked-dashboard-engineering` | `.agents/skills/linked-dashboard-engineering/SKILL.md` |
| S06 | `bilge-embedding-engineering` | `.agents/skills/bilge-embedding-engineering/SKILL.md` |
| S07 | `streamlit-react-integration` | `.agents/skills/streamlit-react-integration/SKILL.md` |
| S08 | `offline-runtime-optimization` | `.agents/skills/offline-runtime-optimization/SKILL.md` |
| S09 | `feature-acceptance-audit` | `.agents/skills/feature-acceptance-audit/SKILL.md` |
| S10 | `ui-placement-review` | `.agents/skills/ui-placement-review/SKILL.md` |

## 4. Üçüncü Taraf Skill'ler — Lisans ve Güvenlik Denetimi

Tüm üçüncü taraf skill'ler doğrudan sparse-checkout ile kopyalanmış, hiçbir dış kurulum betiği otomatik çalıştırılmamıştır:

| Skill | Kaynak Depo | Lisans | Çalıştırılabilir Betik / Güvenlik Notu |
|---|---|---|---|
| `ui-ux-pro-max` | `nextlevelbuilder/ui-ux-pro-max-skill` | MIT | Yerel Python arama/tasarım betikleri (`scripts/*.py`); yalnızca yerel CSV verisi okur, ağ çağrısı yapmaz. |
| `frontend-design` | `anthropics/skills` | Apache-2.0 | Betik yok (yalnızca `SKILL.md`). |
| `webapp-testing` | `anthropics/skills` | Apache-2.0 | `scripts/with_server.py` yerel sunucu başlatma yardımcısı; çalıştırmadan önce parametreleri kontrol et. |
| `mcp-builder` | `anthropics/skills` | Apache-2.0 | `scripts/connections.py`, `evaluation.py`; yalnızca yerel stdio MCP testi için inceleyerek kullan. |
| `playwright` | `openai/skills` | Apache-2.0 | `scripts/playwright_cli.sh` içinde `npx --yes` bulunur; **otomatik çalıştırma**, mevcut Playwright MCP veya yerel Python Playwright kullan. |
| `vercel-react-best-practices` | `vercel-labs/agent-skills` | MIT | Betik yok (yalnızca `SKILL.md` ve `rules/*.md`). |
| `web-design-guidelines` | `vercel-labs/agent-skills` | MIT | Betik yok; kurallar `references/command.md` içinde çevrimdışı paketlidir (ağdan çekme). |
| `systematic-debugging` | `obra/superpowers` | MIT | `find-polluter.sh` yerel test bisection betiği; otomatik çalıştırma. |
| `test-driven-development` | `obra/superpowers` | MIT | Betik yok. |
| `verification-before-completion` | `obra/superpowers` | MIT | Betik yok. |

## 5. Değişmez Proje Kuralları

1. **Sabit Kapsam:** `F01–F46` (46 özellik) ve `414` kabul noktası (`registry/features.json`, `registry/acceptance.g01.json`) korunur. Hiçbir özellik kaldırılamaz veya sahte arayüzle değiştirilemez.
2. **Dil ve Çalışma Alanları:** Uygulama arayüzü %100 Türkçedir. Altı ana çalışma alanı (`Anlam Atlası`, `Veri Stüdyosu`, `Benzerlik Laboratuvarı`, `İzdüşüm Laboratuvarı`, `Türkçe Dil Laboratuvarı`, `Sistem ve Performans`) korunur.
3. **Çevrimdışı Çalışma:** `Config.offline = True`. Ücretli API, harici LLM servisi, harici CDN veya telemetri yasaktır.
4. **Model Sözleşmesi:** Yalnızca yerel TÜBİTAK BİLGEM `Bilge-embedding-1B` (2048 boyut, L2-normalize). Model ağırlıkları GitHub'a yüklenmez; sahte embedding veya sahte donanım/performans ölçümü üretilmez. Gerçek model ağırlığı yoksa ilgili testler `DEFERRED` işaretlenir.
5. **Onay ve Değişiklik Disiplini:** Kullanıcı onayı olmadan kapsamlı tasarım veya mimari değişiklik yapılmaz ve `main` dalına merge edilmez.
