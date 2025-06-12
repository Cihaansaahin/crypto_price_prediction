Kripto Para Fiyat Tahmin Projesi
Bu proje, makine öğrenmesi kullanarak kripto para fiyatlarını tahmin eden bir uygulamadır. LSTM (Long Short-Term Memory) ağları kullanarak geçmiş fiyat verilerine dayalı tahminler yapar.

Özellikler
•	Binance API üzerinden gerçek zamanlı kripto para verisi çekme
•	Yedek kaynak olarak Yahoo Finance API desteği
•	LSTM modeli ile fiyat tahmini
•	Teknik indikatörler (RSI, MACD, Bollinger Bands)
•	Interaktif web arayüzü
•	Detaylı performans metrikleri ve görselleştirmeler

Veri Kaynakları
Bu uygulama statik bir veri seti kullanmaz. Bunun yerine:
1.	Binance API: Ana veri kaynağı olarak Binance API kullanılır
o	Gerçek zamanlı fiyat verileri
o	Yüksek doğrulukta OHLCV (Open, High, Low, Close, Volume) verileri
o	API limitleri dahilinde ücretsiz kullanım

2.	Yahoo Finance (Yedek): Binance'e erişilemediği durumlarda
o	Alternatif veri kaynağı
o	Geniş tarih aralığı desteği

Kurulum
1.	Gerekli paketleri yükleyin:
pip install -r requirements.txt
2.	Uygulamayı çalıştırın:
streamlit run app.py

Kullanılan Teknolojiler
•	Python
•	TensorFlow
•	Streamlit
•	Pandas
•	yfinance
•	scikit-learn

Kullanım
1.	Uygulamayı çalıştırdıktan sonra, tarayıcıda aşağıdaki adımları takip edin:
o	Bir kripto para seçin (örneğin Bitcoin)
o	Tarih aralığı seçin (en az 90 gün önerilir)
o	Geçmiş gün sayısını ayarlayın (model eğitimi için kullanılacak)
o	Tahmin gün sayısını belirleyin
o	"Tahmin Yap" butonuna tıklayın

2.	Model performans metrikleri:
o	RMSE (Hata Oranı)
o	Yön Tahmini Doğruluğu
o	R² Skoru
o	MAPE (Ortalama Yüzde Hata)

Teknik Detaylar
•	Model: LSTM (Long Short-Term Memory) neural network
•	Özellikler:
o	Kapanış Fiyatı
o	İşlem Hacmi
o	RSI (Relative Strength Index)
o	MACD (Moving Average Convergence Divergence)
o	Bollinger Bands
•	Normalizasyon: MinMaxScaler
•	Train/Test Split: %80/%20


