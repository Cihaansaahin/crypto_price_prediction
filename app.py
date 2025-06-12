import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
import matplotlib.pyplot as plt
import seaborn as sns
from utils import get_crypto_data, prepare_data, create_model, train_model, predict_future, calculate_metrics, save_model, load_model

def get_relative_time_tr(date):
    now = datetime.now()
    diff = now - pd.to_datetime(date)
    
    seconds = diff.total_seconds()
    minutes = seconds // 60
    hours = minutes // 60
    days = diff.days
    
    if days > 30:
        months = days // 30
        if months > 12:
            years = months // 12
            return f"{int(years)} yıl önce"
        return f"{int(months)} ay önce"
    elif days > 0:
        return f"{int(days)} gün önce"
    elif hours > 0:
        return f"{int(hours)} saat önce"
    elif minutes > 0:
        return f"{int(minutes)} dakika önce"
    else:
        return "Az önce"

st.title("🚀 Kripto Para Fiyat Tahmin Uygulaması")

# Sidebar - Ayarlar
st.sidebar.header("📊 Ayarlar")

# Kripto para seçimi
crypto_options = {
    "Bitcoin": "BTC-USD",
    "Ethereum": "ETH-USD",
    "Binance Coin": "BNB-USD",
    "Cardano": "ADA-USD",
    "Solana": "SOL-USD"
}

selected_crypto = st.sidebar.selectbox("🪙 Kripto Para Seçin", list(crypto_options.keys()))

# Tarih aralığı seçimi
st.sidebar.subheader("📅 Tarih Aralığı")
end_date = datetime.now()
start_date = end_date - timedelta(days=365)
date_range = st.sidebar.date_input(
    "Tarih Aralığı Seçin",
    [start_date, end_date],
    min_value=end_date - timedelta(days=365*2),
    max_value=end_date
)

# Model parametreleri
st.sidebar.subheader("🔧 Model Parametreleri")
sequence_length = st.sidebar.slider(
    "📈 Geçmiş Gün Sayısı",
    min_value=30,
    max_value=100,
    value=60,
    help="Model kaç günlük geçmiş veriyi kullanarak tahmin yapacak"
)

future_days = st.sidebar.slider(
    "🔮 Tahmin Günü Sayısı",
    min_value=1,
    max_value=30,
    value=7,
    help="Kaç gün ilerisini tahmin etmek istiyorsunuz"
)

# Ana panel
if len(date_range) == 2:
    start_date, end_date = date_range
    if start_date >= end_date:
        st.error("⚠️ Başlangıç tarihi, bitiş tarihinden sonra olamaz!")
        st.stop()

    try:
        with st.spinner("💫 Veriler yükleniyor..."):
            # Veriyi çek
            symbol = crypto_options[selected_crypto]
            data = get_crypto_data(symbol, start_date, end_date)

            if data.empty:
                st.error("❌ Veri çekilemedi. Lütfen internet bağlantınızı kontrol edin ve tekrar deneyin.")
                st.stop()

            if len(data) < sequence_length:
                st.error(f"❌ Yeterli veri yok. En az {sequence_length} günlük veri gerekli.")
                st.stop()

        # Veriyi görselleştir
        st.subheader("📈 Fiyat ve Hacim Analizi")
        
        # Fiyat ve Hacim grafikleri için iki sekme oluştur
        price_tab, volume_tab, technical_tab = st.tabs(["📊 Fiyat", "📈 Hacim", "🔍 Teknik Göstergeler"])
        
        with price_tab:
            # Mum grafiği (Candlestick)
            fig = plt.figure(figsize=(12, 6))
            
            # Yükseliş günleri
            up = data[data['Close'] >= data['Open']]
            # Düşüş günleri
            down = data[data['Close'] < data['Open']]
            
            # Mum çubukları
            plt.bar(up.index, up['Close']-up['Open'], width=0.8, bottom=up['Open'], color='green', alpha=0.5)
            plt.bar(up.index, up['High']-up['Close'], width=0.3, bottom=up['Close'], color='green', alpha=0.5)
            plt.bar(up.index, up['Low']-up['Open'], width=0.3, bottom=up['Open'], color='green', alpha=0.5)
            
            plt.bar(down.index, down['Close']-down['Open'], width=0.8, bottom=down['Open'], color='red', alpha=0.5)
            plt.bar(down.index, down['High']-down['Open'], width=0.3, bottom=down['Open'], color='red', alpha=0.5)
            plt.bar(down.index, down['Low']-down['Close'], width=0.3, bottom=down['Close'], color='red', alpha=0.5)
            
            plt.title(f"{selected_crypto} Mum Grafiği")
            plt.xlabel("Tarih")
            plt.ylabel("Fiyat (USD)")
            plt.xticks(rotation=45)
            st.pyplot(fig)
            
            # Fiyat istatistikleri
            st.subheader("📊 Fiyat İstatistikleri")
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("En Yüksek", f"${data['High'].max():.2f}")
            with col2:
                st.metric("En Düşük", f"${data['Low'].min():.2f}")
            with col3:
                daily_return = (data['Close'].pct_change() * 100).iloc[-1]
                st.metric("Günlük Değişim", f"{daily_return:.2f}%")
            with col4:
                volatility = (data['Close'].pct_change().std() * 100)
                st.metric("Volatilite", f"{volatility:.2f}%")
        
        with volume_tab:
            # Hacim grafiği
            fig = plt.figure(figsize=(12, 6))
            plt.fill_between(data.index, data['Volume'], color='blue', alpha=0.3)
            plt.plot(data.index, data['Volume'].rolling(window=20).mean(), color='red', label='20 Günlük Ortalama')
            plt.title(f"{selected_crypto} İşlem Hacmi")
            plt.xlabel("Tarih")
            plt.ylabel("Hacim (USD)")
            plt.legend()
            plt.xticks(rotation=45)
            st.pyplot(fig)
            
            # Hacim istatistikleri
            st.subheader("📊 Hacim İstatistikleri")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Ortalama Hacim", f"${data['Volume'].mean():.2f}")
            with col2:
                st.metric("En Yüksek Hacim", f"${data['Volume'].max():.2f}")
            with col3:
                volume_change = ((data['Volume'].iloc[-1] / data['Volume'].iloc[-2] - 1) * 100)
                st.metric("Hacim Değişimi", f"{volume_change:.2f}%")
        
        with technical_tab:
            # RSI Grafiği
            fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 12))
            
            # RSI
            ax1.plot(data.index, data['RSI'], color='purple')
            ax1.axhline(y=70, color='r', linestyle='--', alpha=0.5)
            ax1.axhline(y=30, color='g', linestyle='--', alpha=0.5)
            ax1.fill_between(data.index, data['RSI'], 70, where=(data['RSI']>=70), color='r', alpha=0.3)
            ax1.fill_between(data.index, data['RSI'], 30, where=(data['RSI']<=30), color='g', alpha=0.3)
            ax1.set_title("RSI (Göreceli Güç Endeksi)")
            ax1.set_ylabel("RSI")
            
            # MACD
            ax2.plot(data.index, data['MACD'], label='MACD', color='blue')
            ax2.plot(data.index, data['MACD'].rolling(window=9).mean(), label='Sinyal', color='orange')
            ax2.legend()
            ax2.set_title("MACD (Hareketli Ortalama Yakınsama/Iraksama)")
            
            # Bollinger Bands
            ax3.plot(data.index, data['Close'], label='Fiyat', color='blue')
            ax3.plot(data.index, data['BB_high'], label='Üst Bant', color='red', linestyle='--')
            ax3.plot(data.index, data['BB_low'], label='Alt Bant', color='green', linestyle='--')
            ax3.fill_between(data.index, data['BB_high'], data['BB_low'], alpha=0.1)
            ax3.legend()
            ax3.set_title("Bollinger Bantları")
            
            plt.tight_layout()
            st.pyplot(fig)
            
            # Teknik gösterge sinyalleri
            st.subheader("🎯 Teknik Analiz Sinyalleri")
            
            # RSI Sinyali
            current_rsi = data['RSI'].iloc[-1]
            if current_rsi > 70:
                rsi_signal = "💢 Aşırı Alım"
            elif current_rsi < 30:
                rsi_signal = "✨ Aşırı Satım"
            else:
                rsi_signal = "➖ Nötr"
            
            # MACD Sinyali
            current_macd = data['MACD'].iloc[-1]
            macd_signal = data['MACD'].rolling(window=9).mean().iloc[-1]
            if current_macd > macd_signal:
                macd_signal_text = "📈 Alış Sinyali"
            else:
                macd_signal_text = "📉 Satış Sinyali"
            
            # Bollinger Sinyali
            current_price = data['Close'].iloc[-1]
            bb_high = data['BB_high'].iloc[-1]
            bb_low = data['BB_low'].iloc[-1]
            
            if current_price > bb_high:
                bb_signal = "💢 Aşırı Alım"
            elif current_price < bb_low:
                bb_signal = "✨ Aşırı Satım"
            else:
                bb_signal = "➖ Nötr"
            
            # Sinyalleri göster
            col1, col2, col3 = st.columns(3)
            col1.metric("RSI Sinyali", rsi_signal)
            col2.metric("MACD Sinyali", macd_signal_text)
            col3.metric("Bollinger Sinyali", bb_signal)

        # Teknik indikatörler
        st.subheader("📊 Anlık Teknik Göstergeler")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric(
                "RSI",
                f"{data['RSI'].iloc[-1]:.2f}",
                f"{data['RSI'].iloc[-1] - data['RSI'].iloc[-2]:.2f}"
            )
        
        with col2:
            st.metric(
                "MACD",
                f"{data['MACD'].iloc[-1]:.2f}",
                f"{data['MACD'].iloc[-1] - data['MACD'].iloc[-2]:.2f}"
            )
        
        with col3:
            current_price = data['Close'].iloc[-1]
            bb_position = (current_price - data['BB_low'].iloc[-1]) / (data['BB_high'].iloc[-1] - data['BB_low'].iloc[-1])
            st.metric(
                "Bollinger Bands Pozisyonu",
                f"{bb_position:.2%}",
                f"{bb_position - 0.5:.2%}"
            )

        if st.button("🔮 Tahmin Yap", help="Modeli eğit ve tahmin yap"):
            try:
                with st.spinner("🧠 Model eğitiliyor..."):
                    # Veriyi hazırla
                    scaler = MinMaxScaler()
                    scaled_data = scaler.fit_transform(data['Close'].values.reshape(-1, 1))

                    X, y = [], []
                    for i in range(sequence_length, len(scaled_data)):
                        X.append(scaled_data[i-sequence_length:i])
                        y.append(scaled_data[i])

                    X = np.array(X)
                    y = np.array(y)

                    # Veriyi eğitim ve test olarak ayır
                    train_size = int(len(X) * 0.8)
                    X_train, X_test = X[:train_size], X[train_size:]
                    y_train, y_test = y[:train_size], y[train_size:]

                    # Kaydedilmiş modeli yükle veya yeni model oluştur
                    model = load_model(symbol)
                    
                    if model is None:
                        # Model oluştur
                        model = Sequential([
                            LSTM(50, return_sequences=True, input_shape=(sequence_length, 1)),
                            Dropout(0.2),
                            LSTM(50, return_sequences=False),
                            Dropout(0.2),
                            Dense(1)
                        ])

                        model.compile(optimizer='adam', loss='mse')

                    # Modeli eğit
                    history = model.fit(
                        X_train, y_train,
                        epochs=100,
                        batch_size=32,
                        validation_split=0.1,
                        verbose=0
                    )
                    
                    # Modeli kaydet
                    save_model(model, symbol)

                st.success("✅ Model başarıyla eğitildi!")

                # Tahminler
                train_predict = model.predict(X_train)
                test_predict = model.predict(X_test)

                # Tahminleri orijinal ölçeğe dönüştür
                train_predict = scaler.inverse_transform(train_predict)
                y_train_inv = scaler.inverse_transform(y_train.reshape(-1, 1))
                test_predict = scaler.inverse_transform(test_predict)
                y_test_inv = scaler.inverse_transform(y_test.reshape(-1, 1))

                # Performans metrikleri
                train_rmse = np.sqrt(np.mean((y_train_inv - train_predict) ** 2))
                test_rmse = np.sqrt(np.mean((y_test_inv - test_predict) ** 2))

                st.subheader("Model Performansı")
                col1, col2 = st.columns(2)
                col1.metric("Eğitim RMSE", f"${train_rmse:.2f}")
                col2.metric("Test RMSE", f"${test_rmse:.2f}")

                # Gelecek tahminleri
                last_sequence = scaled_data[-sequence_length:]
                future_predictions = []

                for _ in range(future_days):
                    next_pred = model.predict(last_sequence.reshape(1, sequence_length, 1))
                    future_predictions.append(next_pred[0, 0])
                    last_sequence = np.roll(last_sequence, -1)
                    last_sequence[-1] = next_pred

                future_predictions = scaler.inverse_transform(np.array(future_predictions).reshape(-1, 1))

                # Tahmin grafiği
                st.subheader("Tahmin Grafiği")
                fig = plt.figure(figsize=(12, 6))
                plt.plot(data.index[-60:], data['Close'].values[-60:], label='Gerçek Fiyat')
                
                future_dates = pd.date_range(start=data.index[-1], periods=future_days + 1)[1:]
                plt.plot(future_dates, future_predictions, label='Tahmin', linestyle='--')
                
                plt.title(f"{selected_crypto} Fiyat Tahmini")
                plt.xlabel("Tarih")
                plt.ylabel("Fiyat (USD)")
                plt.legend()
                st.pyplot(fig)

                # Tahmin değerlerini tablo olarak göster
                st.subheader("Tahmin Değerleri")
                forecast_df = pd.DataFrame({
                    'Tarih': future_dates,
                    'Göreceli Zaman': [get_relative_time_tr(date) for date in future_dates],
                    'Tahmin Edilen Fiyat': future_predictions.flatten()
                })
                forecast_df.set_index('Tarih', inplace=True)
                st.dataframe(forecast_df)

                # Model Performans Metrikleri sekmesi ekle
                metrics_tab = st.tabs(["📊 Model Performansı"])[0]
                with metrics_tab:
                    st.subheader("📈 Model Performans Metrikleri")
                    
                    # Metrikler için kolonlar oluştur
                    col1, col2 = st.columns(2)
                    
                    # Test verisi üzerindeki performans metriklerini hesapla
                    from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_percentage_error
                    import numpy as np
                    
                    # Model tahminlerini al
                    y_pred = model.predict(X_test)
                    y_pred = scaler.inverse_transform(y_pred.reshape(-1, 1)).flatten()
                    y_true = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
                    
                    # Metrikleri hesapla
                    r2 = r2_score(y_true, y_pred)
                    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
                    mape = mean_absolute_percentage_error(y_true, y_pred) * 100
                    
                    # Yön tahmini doğruluğu
                    y_true_direction = np.diff(y_true) > 0
                    y_pred_direction = np.diff(y_pred) > 0
                    direction_accuracy = np.mean(y_true_direction == y_pred_direction) * 100
                    
                    with col1:
                        # R² ve RMSE metriklerini göster
                        st.metric(
                            label="R² Skoru",
                            value=f"{r2:.4f}",
                            delta=f"{'Mükemmel' if r2 > 0.9 else 'İyi' if r2 > 0.7 else 'Orta' if r2 > 0.5 else 'Zayıf'}"
                        )
                        st.metric(
                            label="RMSE (Hata Oranı)",
                            value=f"${rmse:.2f}",
                            delta=f"Fiyat Sapması"
                        )
                    
                    with col2:
                        # MAPE ve Yön Doğruluğu metriklerini göster
                        st.metric(
                            label="MAPE (Ortalama Yüzde Hata)",
                            value=f"%{mape:.2f}",
                            delta=f"{'Düşük' if mape < 10 else 'Orta' if mape < 20 else 'Yüksek'} Hata"
                        )
                        st.metric(
                            label="Yön Tahmini Doğruluğu",
                            value=f"%{direction_accuracy:.2f}",
                            delta=f"{'Çok İyi' if direction_accuracy > 70 else 'İyi' if direction_accuracy > 60 else 'Orta' if direction_accuracy > 50 else 'Zayıf'}"
                        )
                    
                    # Tahmin vs Gerçek Değer grafiği
                    st.subheader("🎯 Tahmin vs Gerçek Değer Karşılaştırması")
                    fig = plt.figure(figsize=(12, 6))
                    plt.plot(y_true, label='Gerçek Değer', color='blue')
                    plt.plot(y_pred, label='Tahmin', color='red', linestyle='--')
                    plt.title("Model Tahmin Performansı")
                    plt.xlabel("Zaman")
                    plt.ylabel("Fiyat (USD)")
                    plt.legend()
                    st.pyplot(fig)
                    
                    # Hata Dağılımı grafiği
                    st.subheader("📊 Hata Dağılımı")
                    errors = y_true - y_pred
                    fig = plt.figure(figsize=(12, 6))
                    plt.hist(errors, bins=50, color='blue', alpha=0.7)
                    plt.title("Tahmin Hatalarının Dağılımı")
                    plt.xlabel("Hata Miktarı (USD)")
                    plt.ylabel("Frekans")
                    st.pyplot(fig)

            except Exception as e:
                st.error(f"❌ Bir hata oluştu: {str(e)}")
                st.stop()

    except Exception as e:
        st.error(f"❌ Bir hata oluştu: {str(e)}")
        st.stop()

else:
    st.info("ℹ️ Lütfen tarih aralığı seçin ve 'Tahmin Yap' butonuna tıklayın.") 