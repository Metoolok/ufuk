# UFUK: Deniz Gözetleme ve Karanlık Gemi Tespit Sistemi

AIS ve uydu radarını (SAR) karşılaştırarak incelenmesi gereken gemileri
gerekçesiyle gösteren bir karar destek sistemi. Son kararı insan verir.

## Durum
- [x] Aşama 0: Veri hazırlığı
- [ ] Aşama 1: Gemi takibi

## Veri hazırlığı
Tek komut: `python -m ufuk.prepare 2025-02-10`

| 10 Şubat 2025 | Ham | Temiz |
|---|---|---|
| Satır | 14.942.303 | 8.650.514 |
| Boyut | 2.708 MB (CSV) | 109 MB (Parquet) |

Kural: Anlamsız kayıt silinir, şüpheli kayıt silinmez.

Veri kaynağı: Danish Maritime Authority, geçmiş AIS verisi.