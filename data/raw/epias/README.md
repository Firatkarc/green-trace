# EPİAŞ Şeffaflık Platformu 2025 Veri İndirme Rehberi

Bu klasöre (`data/raw/epias/`) **2025 yılı (01.01.2025 – 31.12.2025)** için EPİAŞ Şeffaflık Platformu'ndan indirilecek saatlik **Üretim** ve **Tüketim** dosyalarını koyacağız.

## Adım Adım İndirme Talimatı

1. Tarayıcıdan [https://seffaflik.epias.com.tr](https://seffaflik.epias.com.tr) adresine gidin.
2. **Gerçek Zamanlı Üretim Verisi:**
   - Menüden **Elektrik → Üretim → Gerçekleştirilen Üretim → Gerçek Zamanlı Üretim** sayfasını açın.
   - Tarih aralığını **01.01.2025 – 31.12.2025** seçin ve **Sorgula** deyin.
   - Sağ üstteki dışa aktarma butonundan **CSV** veya **Excel (XLSX)** olarak indirin.
   - İndirilen dosyayı bu klasöre şu isimle kaydedin: `gercek_zamanli_uretim_2025.csv` (veya `.xlsx`).
3. **Gerçek Zamanlı Tüketim Verisi:**
   - Menüden **Elektrik → Tüketim → Gerçekleşen Tüketim → Gerçek Zamanlı Tüketim** sayfasını açın.
   - Tarih aralığını **01.01.2025 – 31.12.2025** seçin ve **Sorgula** deyin.
   - **CSV** veya **Excel (XLSX)** olarak dışa aktarın.
   - İndirilen dosyayı bu klasöre şu isimle kaydedin: `gercek_zamanli_tuketim_2025.csv` (veya `.xlsx`).

> **Not (Tarih Aralığı Sınırı Olursa):**  
> EPİAŞ tek seferde 1 yıllık indirmeye izin vermezse (örneğin en fazla 3 veya 6 ay sınırına takılırsanız), veriyi bölerek indirebilirsiniz (örn. `uretim_2025_q1.xlsx`, `uretim_2025_q2.xlsx`...).  
> `src/epias_loader.py` modülü bu klasördeki tüm üretim/tüketim dosyalarını otomatik olarak birleştirip tekrar eden saatleri temizleyecektir.
