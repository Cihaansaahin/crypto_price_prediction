import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
import ta
from binance.client import Client
from datetime import datetime, timedelta
import os

# Binance API istemcisini başlat (API anahtarı olmadan da çalışır)
client = Client()

def get_crypto_data(symbol, start_date, end_date):
    """Kripto para verilerini Binance'den çek ve teknik indikatörleri ekle"""
    try:
        # Symbol formatını düzelt (BTC-USD -> BTCUSDT)
        binance_symbol = symbol.replace('-USD', 'USDT')
        
        # Unix timestamp'e çevir
        start_ts = int(datetime.strptime(str(start_date), '%Y-%m-%d').timestamp() * 1000)
        end_ts = int(datetime.strptime(str(end_date), '%Y-%m-%d').timestamp() * 1000)
        
        # Veriyi çek
        klines = client.get_historical_klines(
            binance_symbol,
            Client.KLINE_INTERVAL_1DAY,
            start_ts,
            end_ts
        )
        
        # DataFrame'e çevir
        df = pd.DataFrame(klines, columns=[
            'timestamp', 'Open', 'High', 'Low', 'Close', 'Volume',
            'close_time', 'quote_volume', 'trades', 'taker_buy_base',
            'taker_buy_quote', 'ignore'
        ])
        
        # Veri tiplerini düzelt
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
        df.set_index('timestamp', inplace=True)
        
        # Sayısal sütunları float'a çevir
        numeric_columns = ['Open', 'High', 'Low', 'Close', 'Volume']
        df[numeric_columns] = df[numeric_columns].astype(float)
        
        if len(df) < 30:
            raise ValueError("Yeterli veri yok. En az 30 günlük veri gerekli.")
        
        # Teknik indikatörleri ekle
        df['RSI'] = ta.momentum.RSIIndicator(df['Close'], window=14).rsi()
        df['MACD'] = ta.trend.MACD(df['Close']).macd()
        df['BB_high'] = ta.volatility.BollingerBands(df['Close'], window=20).bollinger_hband()
        df['BB_low'] = ta.volatility.BollingerBands(df['Close'], window=20).bollinger_lband()
        
        # NaN değerleri doldur
        df = df.fillna(method='ffill').fillna(method='bfill')
        
        return df
    except Exception as e:
        print(f"Veri çekme hatası: {str(e)}")
        # Yfinance'i yedek olarak kullan
        try:
            ticker = yf.Ticker(symbol)
            data = ticker.history(start=start_date, end=end_date, interval='1d')
            if len(data) >= 30:
                # Teknik indikatörleri ekle
                data['RSI'] = ta.momentum.RSIIndicator(data['Close'], window=14).rsi()
                data['MACD'] = ta.trend.MACD(data['Close']).macd()
                data['BB_high'] = ta.volatility.BollingerBands(data['Close'], window=20).bollinger_hband()
                data['BB_low'] = ta.volatility.BollingerBands(data['Close'], window=20).bollinger_lband()
                data = data.fillna(method='ffill').fillna(method='bfill')
                return data
        except:
            pass
        return pd.DataFrame()

def prepare_data(data, sequence_length=60):
    """Veriyi LSTM modeli için hazırla"""
    try:
        if len(data) < sequence_length:
            raise ValueError(f"Yetersiz veri. En az {sequence_length} gün gerekli.")
            
        # Kullanılacak özellikler
        features = ['Close', 'Volume', 'RSI', 'MACD', 'BB_high', 'BB_low']
        
        # Teknik indikatörleri ekle (eğer yoksa)
        if 'RSI' not in data.columns:
            data['RSI'] = ta.momentum.RSIIndicator(data['Close'], window=14).rsi()
        if 'MACD' not in data.columns:
            data['MACD'] = ta.trend.MACD(data['Close']).macd()
        if 'BB_high' not in data.columns:
            bb = ta.volatility.BollingerBands(data['Close'], window=20)
            data['BB_high'] = bb.bollinger_hband()
            data['BB_low'] = bb.bollinger_lband()
            
        # NaN değerleri doldur
        data = data.fillna(method='ffill').fillna(method='bfill')
        
        dataset = data[features].values
        
        # Veriyi ölçeklendir
        scalers = {}
        scaled_data = np.zeros_like(dataset, dtype=np.float32)
        for i, feature in enumerate(features):
            scalers[feature] = MinMaxScaler(feature_range=(0, 1))
            scaled_data[:, i] = scalers[feature].fit_transform(dataset[:, i].reshape(-1, 1)).ravel()
        
        # Sequence'leri oluştur
        X, y = [], []
        for i in range(len(scaled_data) - sequence_length):
            X.append(scaled_data[i:(i + sequence_length)])
            y.append(scaled_data[i + sequence_length, 0])  # 0: Close price
        
        X = np.array(X, dtype=np.float32)
        y = np.array(y, dtype=np.float32)
        
        if len(X) == 0 or len(y) == 0:
            raise ValueError("Veri hazırlama başarısız: Yetersiz veri")
        
        return X, y, scalers
    except Exception as e:
        print(f"Veri hazırlama hatası: {str(e)}")
        return np.array([]), np.array([]), {}

def create_model(sequence_length, n_features):
    """LSTM modelini oluştur"""
    model = Sequential([
        LSTM(128, return_sequences=True, input_shape=(sequence_length, n_features)),
        Dropout(0.2),
        LSTM(64, return_sequences=False),
        Dropout(0.2),
        Dense(32, activation='relu'),
        Dense(1)
    ])
    
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return model

def train_model(model, X, y, epochs=50, batch_size=32, validation_split=0.2):
    """Modeli eğit"""
    history = model.fit(
        X, y,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=validation_split,
        verbose=0,
        shuffle=False
    )
    return history

def predict_future(model, last_sequence, scalers, prediction_days):
    """Gelecek tahminleri yap"""
    try:
        future_predictions = []
        current_sequence = last_sequence.copy()
        
        for _ in range(prediction_days):
            # Tahmin yap
            current_pred = model.predict(current_sequence.reshape(1, *current_sequence.shape), verbose=0)
            future_predictions.append(current_pred[0, 0])
            
            # Sequence'i güncelle
            next_sequence = current_sequence.copy()
            next_sequence = np.roll(next_sequence, -1, axis=0)
            next_sequence[-1] = current_pred
            current_sequence = next_sequence
        
        # Tahminleri orijinal ölçeğe dönüştür
        future_predictions = np.array(future_predictions).reshape(-1, 1)
        future_predictions = scalers['Close'].inverse_transform(future_predictions)
        
        return future_predictions.flatten()
    except Exception as e:
        print(f"Tahmin hatası: {str(e)}")
        return np.array([])

def calculate_metrics(y_true, y_pred):
    """Model performans metriklerini hesapla"""
    try:
        if len(y_true) != len(y_pred):
            # Boyutları eşitle
            min_len = min(len(y_true), len(y_pred))
            y_true = y_true[:min_len]
            y_pred = y_pred[:min_len]
        
        # Temel metrikler
        mse = np.mean((y_true - y_pred) ** 2)
        rmse = np.sqrt(mse)
        mae = np.mean(np.abs(y_true - y_pred))
        
        # Yüzdesel hata
        mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
        
        # Yön tahmini doğruluğu
        y_true_direction = np.diff(y_true) > 0
        y_pred_direction = np.diff(y_pred) > 0
        direction_accuracy = np.mean(y_true_direction == y_pred_direction) * 100
        
        return {
            'MSE': mse,
            'RMSE': rmse,
            'MAE': mae,
            'MAPE': mape,
            'Direction Accuracy': direction_accuracy
        }
    except Exception as e:
        print(f"Metrik hesaplama hatası: {str(e)}")
        return {}

def save_crypto_data(symbol, start_date, end_date, filename=None):
    """Kripto para verilerini kaydet"""
    try:
        # Veriyi çek
        data = get_crypto_data(symbol, start_date, end_date)
        
        if data.empty:
            raise ValueError("Veri çekilemedi")
            
        # Dosya adını oluştur
        if filename is None:
            filename = f"data/{symbol.replace('-', '_')}_{start_date}_{end_date}.csv"
            
        # Dizini oluştur
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        
        # CSV olarak kaydet
        data.to_csv(filename)
        print(f"Veri başarıyla kaydedildi: {filename}")
        return filename
    except Exception as e:
        print(f"Veri kaydetme hatası: {str(e)}")
        return None

def save_model(model, symbol, model_dir='data/models'):
    """Eğitilmiş modeli kaydet"""
    try:
        # Dizini oluştur
        os.makedirs(model_dir, exist_ok=True)
        
        # Model dosya yolu
        model_path = os.path.join(model_dir, f"{symbol.replace('-', '_')}_model")
        
        # Modeli kaydet
        model.save(model_path)
        print(f"Model başarıyla kaydedildi: {model_path}")
        return model_path
    except Exception as e:
        print(f"Model kaydetme hatası: {str(e)}")
        return None

def load_model(symbol, model_dir='data/models'):
    """Kaydedilmiş modeli yükle"""
    try:
        # Model dosya yolu
        model_path = os.path.join(model_dir, f"{symbol.replace('-', '_')}_model")
        
        # Modeli yükle
        if os.path.exists(model_path):
            model = tf.keras.models.load_model(model_path)
            print(f"Model başarıyla yüklendi: {model_path}")
            return model
        else:
            raise FileNotFoundError(f"Model bulunamadı: {model_path}")
    except Exception as e:
        print(f"Model yükleme hatası: {str(e)}")
        return None