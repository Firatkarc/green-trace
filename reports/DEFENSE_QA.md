# GREEN TRACE — Hoca Sınavı & Sözlü Savunma Rehberi

Bu proje sadece **2 kısa Python dosyasından** oluşur:
- **Tüm veri madenciliği kodu (140 satır):** [model.py](file:///c:/Users/User/Desktop/New%20folder/green-trace/model.py) — hocanın *"kodunu göster/anlat"* soruları için çalışmanız gereken tek dosya budur.
- **Web arayüzü (120 satır):** [app.py](file:///c:/Users/User/Desktop/New%20folder/green-trace/app.py) — sadece `model.py`'yi çağırır (`python -m streamlit run app.py`).

---

## Tek Bakışta Sonuç Özeti (8.760 Saat, 11 Temiz Özellik, %80/%20 Stratified Split & 5-Katlı CV)

| Görev | Model | Test Doğruluk | Test Hata | Macro-F1 | ROC-AUC | 5-Katlı CV |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **2 Sınıf (`Düşük` vs `Yüksek Karbon`, eşik `440,1 gCO₂/kWh`)** | `Gaussian Naive Bayes` | `%84,30` | `%15,70` | `0,8503` (F1) | `0,9302` | `%83,94` |
| **2 Sınıf (`Düşük` vs `Yüksek Karbon`, eşik `440,1 gCO₂/kWh`)** | **`Logistic Regression`** | **`%97,55`** | **`%2,45`** | **`0,9756`** (F1) | **`0,9979`** | **`%97,05`** |
| **4 Sınıf (`Çok Temiz / Temiz / Kirli / Çok Kirli`)** | `Gaussian Naive Bayes` | `%62,44` | `%37,56` | `0,6052` | — | `%62,90` |
| **4 Sınıf (`Çok Temiz / Temiz / Kirli / Çok Kirli`)** | **`Logistic Regression`** | **`%92,41`** | **`%7,59`** | **`0,9240`** | — | **`%92,32`** |

---

## Sık Sorulabilecek Hoca Soruları

1. **Neden Logistic Regression, Naive Bayes'ten çok daha düşük hata verdi (`%2,45` vs. `%15,70`; 4 sınıfta `%7,59` vs. `%37,56`)?**  
   - **Koşullu Bağımsızlık Varsayımı İhlali:** Naive Bayes özelliklerin birbirinden bağımsız olduğunu varsayar. Oysa güneş ışınımı ↔ güneş üretimi, rüzgar hızı ↔ rüzgar üretimi ve saat ↔ talep birbiriyle doğrudan ilişkilidir.  
   - **Normal (Gaussian) Dağılım İhlali:** Güneş ışınımı ve üretimi geceleri sıfır olduğu için çan eğrisi dağılımına uymaz.  
   - **Ortak Doğrusal Denge:** Şebeke karbon yoğunluğu temelde `Talep - (Güneş + Rüzgar + Hidro)` dengesine bağlıdır. Logistic Regression bu doğrusal birleşimi ortak ağırlıklarla (`+consumption_mwh`, `-total_solar_mwh`, `-wind`, `-hydro_mwh`) doğrudan öğrendiği için hatayı dramatik biçimde düşürür.

2. **Modelde veri sızıntısı (data leakage) var mı?**  
   Hayır. Hedef değişken (`carbon_intensity`) kömür ve doğal gaz üretiminden hesaplandığı için **hiçbir fosil yakıt sütunu girdi olarak kullanılmamıştır**; yalnızca yenilenebilir üretim (`total_solar_mwh`, `wind`, `hydro_mwh`), talep (`consumption_mwh`), hava durumu ve saat/ay bilgisi verilmiştir.

3. **Neden Logistic Regression'da `StandardScaler` kullandınız, Naive Bayes'te kullanmadınız?**  
   `consumption_mwh` 21.000–59.500 bandındayken `hour_sin` `-1..+1` aralığındadır. Ölçekleme olmadan Logistic Regression'ın gradyan optimizasyonu büyük sayılar tarafından bozulur. Gaussian Naive Bayes ise her özelliğin kendi ortalama ve varyansını ayrı hesapladığından ölçekten bağımsızdır.

4. **Kütüphane güncellenirse veya yeni yıl verisi gelirse kodunuz nasıl etkilenir?**  
   Bağımlılıklar `requirements.txt` + `.venv` içinde izole edilmiştir; sınıf eşikleri (`median` ve `qcut`) sabit kodlanmayıp veriden dinamik hesaplandığı için yeni yıl verisi (örn. 2026) geldiğinde model kendini otomatik uyarlar.

5. **Sunum Slaytı Yazım Düzeltmeleri (`GREEN TRACE_261212_224406.pdf`):**  
   Sayfa 1: `Porblemlerinin` → `Problemlerinin` • Sayfa 8: `Karon` → `Karbon`, `kaynakarına` → `kaynaklarına` • Sayfa 9: `Şefffalık` → `Şeffaflık` • Sayfa 11: `aonuçlara` → `sonuçlara`
