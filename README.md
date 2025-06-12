# 🚀 Kripto Para Fiyat Tahmin Uygulaması

Makine öğrenmesi ve derin öğrenme (LSTM) ile kripto para fiyatlarını tahmin eden, modern ve interaktif bir Streamlit uygulaması.

## Özellikler

- **Gerçek zamanlı veri**: Binance ve Yahoo Finance API entegrasyonu
- **LSTM tabanlı fiyat tahmini**
- **Teknik indikatörler**: RSI, MACD, Bollinger Bands
- **Kapsamlı görselleştirme**: Fiyat, hacim, teknik analiz ve tahmin grafikleri
- **Model performans metrikleri**: RMSE, MAPE, R², yön doğruluğu
- **Kullanıcı dostu arayüz**: Streamlit ile kolay kullanım

---

## Kurulum

1. Gerekli paketleri yükleyin:
   ```bash
   pip install -r requirements.txt
   ```
2. Uygulamayı başlatın:
   ```bash
   streamlit run app.py
   ```

---

## Kullanım

1. **Kripto para seçin** (Bitcoin, Ethereum, vb.)
2. **Tarih aralığı** ve **model parametrelerini** ayarlayın
3. **Tahmin Yap** butonuna tıklayın
4. Sonuçları ve performans metriklerini inceleyin

---

## Ekran Görüntüsü

> 📸 Buraya kendi ekran görüntünüzü ekleyebilirsiniz!

---

## Teknik Detaylar

- **Model**: LSTM (Long Short-Term Memory)
- **Girdi Özellikleri**: Kapanış fiyatı, hacim, RSI, MACD, Bollinger Bands
- **Veri Kaynağı**: Binance API (öncelikli), Yahoo Finance (yedek)
- **Normalizasyon**: MinMaxScaler
- **Eğitim/Test oranı**: %80 / %20

---

## Model Performans Metrikleri

- **RMSE**: Kök Ortalama Kare Hatası
- **MAPE**: Ortalama Yüzde Hata
- **R² Skoru**: Doğruluk
- **Yön Tahmini Doğruluğu**: Fiyat yönü tahmin başarısı

---

## Uyarı

> Bu uygulama **yatırım tavsiyesi değildir**. Sadece eğitim ve demo amaçlıdır. Kripto para piyasaları yüksek risk içerir.

---

## Katkı ve Lisans

- Katkıda bulunmak için pull request gönderebilirsiniz.
- [MIT Lisansı](LICENSE)

---

**Geliştirici:** [Cihan Şahin](https://github.com/Cihaansaahin)
