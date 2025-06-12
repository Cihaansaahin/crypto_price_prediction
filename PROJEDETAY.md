# Kripto Para Fiyat Tahmin Projesi

Bu proje, makine öğrenmesi kullanarak kripto para fiyatlarını tahmin eden bir uygulamadır. LSTM (Long Short-Term Memory) ağları kullanarak geçmiş fiyat verilerine dayalı tahminler yapar.

## Özellikler

- Binance API üzerinden gerçek zamanlı kripto para verisi çekme
- Yedek kaynak olarak Yahoo Finance API desteği
- LSTM modeli ile fiyat tahmini
- Teknik indikatörler (RSI, MACD, Bollinger Bands)
- Interaktif web arayüzü
- Detaylı performans metrikleri ve görselleştirmeler

## Veri Kaynakları

Bu uygulama statik bir veri seti kullanmaz. Bunun yerine:

1. **Binance API**: Ana veri kaynağı olarak Binance API kullanılır
   - Gerçek zamanlı fiyat verileri
   - Yüksek doğrulukta OHLCV (Open, High, Low, Close, Volume) verileri
   - API limitleri dahilinde ücretsiz kullanım

2. **Yahoo Finance (Yedek)**: Binance'e erişilemediği durumlarda
   - Alternatif veri kaynağı
   - Geniş tarih aralığı desteği

## Kurulum

1. Gerekli paketleri yükleyin:
```bash
pip install -r requirements.txt
```

2. Uygulamayı çalıştırın:
```bash
streamlit run app.py
```

## Kullanılan Teknolojiler

- Python
- TensorFlow
- Streamlit
- Pandas
- yfinance
- scikit-learn

## Kullanım

1. Uygulamayı çalıştırdıktan sonra, tarayıcıda aşağıdaki adımları takip edin:
   - Bir kripto para seçin (örneğin Bitcoin)
   - Tarih aralığı seçin (en az 90 gün önerilir)
   - Geçmiş gün sayısını ayarlayın (model eğitimi için kullanılacak)
   - Tahmin gün sayısını belirleyin
   - "Tahmin Yap" butonuna tıklayın

2. Model performans metrikleri:
   - RMSE (Hata Oranı)
   - Yön Tahmini Doğruluğu
   - R² Skoru
   - MAPE (Ortalama Yüzde Hata)

## Teknik Detaylar

- Model: LSTM (Long Short-Term Memory) neural network
- Özellikler: 
  - Kapanış Fiyatı
  - İşlem Hacmi
  - RSI (Relative Strength Index)
  - MACD (Moving Average Convergence Divergence)
  - Bollinger Bands
- Normalizasyon: MinMaxScaler
- Train/Test Split: %80/%20

## Not

Bu uygulama akademik ve eğitim amaçlıdır. Gerçek yatırım kararları için kullanılmamalıdır. Kripto para piyasaları yüksek risk içerir.