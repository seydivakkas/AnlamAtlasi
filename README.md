# AnlamAtlası
Türkçe anlamsal embedding araştırma laboratuvarı.

**Durum:** M00 foundation. Model entegrasyonu ve F01–F45 henüz uygulanmadı.

- [Sabit kapsam](docs/SCOPE.md)
- [45 özellik](registry/features.json)
- [M00 görevleri](registry/tasks.json)

Python 3.12 ile depo kökünde:
```bash
python -m anlamatlasi
python -m unittest discover -s tests -v
```
M00 üçüncü taraf Python bağımlılığı gerektirmez. Model ağırlıkları depoya eklenmez. CI Ubuntu ve Windows üzerinde altyapıyı doğrular. Gerçek model kabulü sonraki fazlardadır.
